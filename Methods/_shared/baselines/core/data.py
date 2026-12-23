"""
数据集加载 - 支持 CSV 格式的分类与回归数据集。

从 CSV 文件加载数据集，自动检测任务类型（分类/回归），
并划分为训练/测试集。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.base import BaseEstimator, TransformerMixin

from baselines.core.utils import get_logger

log = get_logger()


class _OutlierClipper(BaseEstimator, TransformerMixin):
    """基于 IQR 的异常值裁剪器。

    在训练集上计算 IQR 边界，对训练集和测试集进行裁剪，
    防止极端值影响模型训练。仅在数值列上使用。
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X: np.ndarray, y: None = None) -> _OutlierClipper:
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.lower_bounds_, self.upper_bounds_)


def can_stratify(y, test_size: float = 0.2) -> bool:
    """判断 ``train_test_split(stratify=y)`` 是否可行。

    sklearn 的分层切分有两个硬性要求：

    1. 每个类别至少 2 个样本（否则无法同时分到训练/测试两侧）；
    2. 请求的测试集（以及训练集）样本数不少于类别数。

    对于“稀有类只有 1 条”或“类别数多于测试集样本数”的数据集，
    继续传 ``stratify=y`` 会让 ``train_test_split`` 直接抛异常。
    此函数用于在调用前判断，不可行时调用方应回退为普通随机切分。

    参数
    ----------
    y : array-like
        目标标签。
    test_size : float
        测试集比例。

    返回
    -------
    bool
        ``True`` 表示可以安全地分层切分。
    """
    y = np.asarray(y)
    if y.size < 2:
        return False
    # 用 pandas 统计类别数：标签可能是 int/str 混合的 object 数组，
    # numpy 的排序式 unique 会因类型不可比较而报错。
    counts = pd.Series(y).value_counts().to_numpy()
    n_classes = len(counts)
    if n_classes < 2 or counts.min() < 2:
        return False
    n_test = int(np.floor(len(y) * test_size))
    n_train = len(y) - n_test
    return n_test >= n_classes and n_train >= n_classes


def _take_rows(data, mask: np.ndarray):
    """按布尔掩码取行，同时兼容 pandas 与 numpy。"""
    return data.loc[mask] if hasattr(data, "loc") else data[mask]


def split_train_test(
    X,
    y,
    test_size: float,
    random_state: int,
    task_type: str,
    *,
    context: str = "split",
):
    """切分训练/测试集，并保证测试标签在训练集中出现过。

    普通分类数据集直接使用 ``train_test_split(stratify=y)``。但当某些
    类别只有 1 条样本时，sklearn 无法分层（``can_stratify`` 为 False），
    直接随机切分可能把这个唯一标签分进测试集，随后 ``LabelEncoder``
    只在训练集上 fit，测试集就会出现“previously unseen labels”错误。

    这里的处理策略：

    1. 分层可行时，保持原来的分层切分；
    2. 存在单样本类别时，把这些稀有类全部划入训练集，其余样本按
       调整后的测试比例继续分层切分；
    3. 仍不可行时回退普通随机切分，并记录警告。

    对回归任务等价于原来的随机切分。

    参数
    ----------
    X, y :
        特征与目标；支持 pandas 或 numpy。
    test_size : float
        测试集比例。
    random_state : int
        随机种子。
    task_type : str
        ``"classification"`` / ``"regression"``。
    context : str
        日志中的切分场景说明（外层切分、内层验证切分等）。

    返回
    -------
    X_train, X_test, y_train, y_test
        与 ``train_test_split`` 的返回顺序一致。
    """
    if task_type != "classification":
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state,
        )

    y_arr = np.asarray(y)
    if can_stratify(y, test_size):
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y,
        )

    y_series = pd.Series(y_arr)
    label_counts = y_series.value_counts()
    counts = label_counts.to_numpy()
    rare_labels = label_counts.index[counts < 2]
    if len(rare_labels):
        rare_mask = y_series.isin(rare_labels).to_numpy()
        common_mask = ~rare_mask
        n_total = len(y_arr)
        n_common = int(common_mask.sum())
        # 测试集目标大小仍按全量数据计算；稀有类固定留在训练侧。
        n_test_target = int(np.floor(n_total * test_size))
        n_test_target = min(n_test_target, n_common - 1)
        if n_test_target > 0:
            # 把全量目标测试行数换算到“非稀有类”子集上。
            adjusted_test_size = n_test_target / n_common
            y_common = _take_rows(y, common_mask)
            if can_stratify(y_common, adjusted_test_size):
                X_common = _take_rows(X, common_mask)
                X_common_train, X_test, y_common_train, y_test = train_test_split(
                    X_common, y_common, test_size=adjusted_test_size,
                    random_state=random_state, stratify=y_common,
                )
                X_rare = _take_rows(X, rare_mask)
                y_rare = _take_rows(y, rare_mask)
                if isinstance(X, pd.DataFrame):
                    X_train = pd.concat([X_rare, X_common_train], axis=0)
                    y_train = pd.concat([y_rare, y_common_train], axis=0)
                else:
                    X_train = np.concatenate([X_rare, X_common_train], axis=0)
                    y_train = np.concatenate([y_rare, y_common_train], axis=0)
                log.warning(
                    "%s: %d 个单样本类别全部划入训练集；其余 %d 条按分层切分"
                    "（test=%.4f, 目标测试行数=%d）",
                    context, len(rare_labels), n_common,
                    adjusted_test_size, n_test_target,
                )
                return X_train, X_test, y_train, y_test

    log.warning(
        "%s: 分层切分不可行（n=%d, n_classes=%d, min_class=%d, "
        "test_size=%.2f），回退随机切分；测试集可能出现训练集未见标签",
        context, len(y_arr), len(label_counts),
        int(counts.min()) if len(counts) else 0, test_size,
    )
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state,
    )


def detect_task_type(y: np.ndarray) -> str:
    """根据目标值自动检测任务类型。

    规则：
      - 整数目标且唯一值 ≤ 20 → ``classification``
      - 目标为 bool 类型 → ``classification``
      - 目标为 object/string 类型 → ``classification``
      - 其余情况 → ``regression``

    参数
    ----------
    y : np.ndarray
        目标值数组。

    返回
    -------
    str
        ``"classification"`` 或 ``"regression"``。
    """
    y = np.asarray(y)
    if y.dtype == np.bool_ or y.dtype == object:
        return "classification"
    if np.issubdtype(y.dtype, np.integer):
        n_unique = len(np.unique(y))
        if n_unique <= 100:
            return "classification"
        return "regression"
    # 浮点目标：检查唯一值数量
    n_unique = len(np.unique(y))
    if n_unique <= 10:
        return "classification"
    return "regression"


def resolve_task_type(
    csv_path: str,
    task_type: Optional[str] = None,
    target_col: Optional[str] = None,
) -> str:
    """分析 CSV 数据集的任务类型（分类/回归）。

    如果显式指定了 ``task_type`` 则直接返回；
    否则自动读取 CSV 最后一列推断任务类型。

    参数
    ----------
    csv_path : str
        CSV 文件路径。
    task_type : str 或 None
        可指定 ``"classification"`` 或 ``"regression"``。
        为空或 None 时从 CSV 自动推断。
    target_col : str 或 None
        目标列名，为 None 时使用最后一列。

    返回
    -------
    str
        ``"classification"`` 或 ``"regression"``。
    """
    # 用户显式指定 → 直接返回
    if task_type and str(task_type).strip():
        validated = str(task_type).strip().lower()
        if validated in ("classification", "regression"):
            return validated
        log.warning("Unrecognized task_type=%r, ignoring and auto-detecting", task_type)

    # 自动推断
    try:
        df = pd.read_csv(csv_path, nrows=50000)
    except Exception as exc:
        raise ValueError(f"Cannot read CSV for task detection: {csv_path}") from exc

    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")

    if target_col is None:
        target_col = df.columns[-1]

    if target_col not in df.columns:
        raise KeyError(
            f"Target column {target_col!r} not found in {list(df.columns)}"
        )

    y = df[target_col].dropna()
    if y.empty:
        raise ValueError(f"Target column {target_col!r} has no valid values")

    # ── 判定逻辑 ──
    # 字符串 / 布尔 → 分类
    if pd.api.types.is_object_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"

    n_unique = y.nunique()

    # 整数类型：少量唯一值 → 分类，否则回归
    if pd.api.types.is_integer_dtype(y):
        return "classification" if n_unique <= 20 else "regression"

    # 浮点类型：少量唯一值（≤10）→ 分类（如二分类 0.0/1.0），否则回归
    return "classification" if n_unique <= 10 else "regression"


def _detect_categorical_columns(df: pd.DataFrame) -> list[str]:
    """检测应进行独热编码的类别特征列。

    规则：
      - ``object`` / ``string`` / ``category`` dtype → 类别特征
      - 低基数数值列（唯一值 ≤ 10）→ 类别特征（如二值标记 0/1 等）
    """
    cat_cols = []
    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_object_dtype(dtype) or \
           pd.api.types.is_string_dtype(dtype) or \
           isinstance(dtype, pd.CategoricalDtype):
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(dtype):
            n_unique = df[col].nunique(dropna=False)
            if n_unique <= 10:
                cat_cols.append(col)
    return cat_cols


def feature_layout(X: pd.DataFrame) -> dict[str, object]:
    """Return the train-fitted feature layout used by the global preprocessor.

    ``preprocess_train_test`` writes numeric columns first (in original column
    order), followed by ordinal-encoded categorical columns.  The returned
    ``numeric_feature_count`` is therefore the exact leading slice on which
    model-adaptive preprocessing (MFAP) may apply IQR clipping.
    """
    cat_cols = _detect_categorical_columns(X)
    num_cols = [c for c in X.columns if c not in cat_cols]
    return {
        "n_features": len(X.columns),
        "numeric_feature_count": len(num_cols),
        "numeric_columns": list(num_cols),
        "categorical_columns": list(cat_cols),
    }


def _build_preprocessor(X: pd.DataFrame):
    """Model-agnostic global preprocessing: imputation + ordinal encoding.

    IQR outlier clipping is intentionally **not** performed here.  It is a
    model-family-dependent operation and is applied in the model-adaptation
    stage (see ``baselines.core.mfap`` and ``trainer.train_model``).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.pipeline import Pipeline

    cat_cols = _detect_categorical_columns(X)
    num_cols = [c for c in X.columns if c not in cat_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop") if transformers else None


def _transform_targets(y_train, y_test, task_type: str):
    y_train_arr = np.asarray(y_train)
    y_test_arr = np.asarray(y_test)
    # 分类标签统一编码为 0..K-1：数值标签（如 1..5）也需编码，
    # 否则 XGBoost 等要求连续整数标签的实现会直接报错，
    # roc_auc / log_loss 等概率类指标也要求标签从 0 起。
    if task_type == "classification":
        from sklearn.preprocessing import LabelEncoder
        encoder = LabelEncoder().fit(y_train_arr)
        return encoder.transform(y_train_arr), encoder.transform(y_test_arr)
    if task_type == "regression":
        return y_train_arr.astype(float), y_test_arr.astype(float)
    return y_train_arr, y_test_arr


def preprocess_train_test(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series, task_type: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit model-agnostic preprocessing on training rows, then transform held-out rows.

    Shared stage only: missing-value imputation + ordinal encoding.  Model-family
    dependent IQR clipping is deliberately deferred to the model-adaptation
    layer (MFAP, ``baselines.core.mfap`` / ``trainer.train_model``), where the
    candidate model family is known.  ``feature_layout`` records the numeric
    feature boundary in the resulting array.
    """
    preprocessor = _build_preprocessor(X_train)
    if preprocessor is None:
        train_x, test_x = X_train.values, X_test.values
    else:
        train_x = preprocessor.fit_transform(X_train)
        test_x = preprocessor.transform(X_test)
    train_y, test_y = _transform_targets(y_train, y_test, task_type)
    return train_x, train_y, test_x, test_y


def _restore_string_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """把 pandas 3 的 ``str`` dtype 还原成 object。

    pandas 3 默认把文本列读成 ``str`` dtype；sklearn 1.8 的
    ``SimpleImputer(strategy="most_frequent")`` 在“文本 + bool/数值”混合
    的列块上会尝试整体转 float，遇到字符串直接报错（实测
    online-shoppers：``could not convert string to float: 'May'``）。
    pandas 2 时代这些列是 object，预处理一直可用；这里显式还原，避免
    因 pandas 版本升级改变既有预处理行为。
    """
    for column in df.columns:
        dtype = df[column].dtype
        if (pd.api.types.is_string_dtype(dtype)
                and not pd.api.types.is_object_dtype(dtype)):
            df[column] = df[column].astype(object)
    return df


def _deduplicate_frame(df: pd.DataFrame, context: str,
                       audit: Optional[dict] = None) -> pd.DataFrame:
    """Drop exact duplicate rows before splitting.

    The benchmark has several datasets with byte-identical duplicate rows; a
    random split can put the same row into train/dev and test.  Dropping exact
    duplicates before the split prevents this leakage.  The raw CSV hash stays
    unchanged; the number removed is written to the run audit.
    """
    n_before = int(len(df))
    deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
    n_after = int(len(deduped))
    n_removed = n_before - n_after
    if n_removed:
        log.info("Deduplicated %s: removed %d exact duplicate rows (%d -> %d)",
                 context, n_removed, n_before, n_after)
    else:
        log.info("Deduplicated %s: no exact duplicate rows (%d rows)",
                 context, n_before)
    if audit is not None:
        audit.update({
            "n_rows_before_dedup": n_before,
            "n_rows_after_dedup": n_after,
            "n_duplicates_removed": n_removed,
            "dedup_context": context,
        })
    return deduped


def load_csv_raw_dataset(
    csv_path: str, seed: int = 42, test_size: float = 0.3,
    target_col: Optional[str] = "target", drop_cols: Optional[list[str]] = None,
    task_type: Optional[str] = None,
    audit: Optional[dict] = None,
):
    """Load and split raw frames; preprocessing is deliberately deferred.

    ``audit`` is an optional mutable dict; when provided it receives
    ``n_rows_before_dedup / n_rows_after_dedup / n_duplicates_removed``.
    """
    df = _restore_string_dtypes(pd.read_csv(csv_path))
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = _deduplicate_frame(df, f"raw dataset {csv_path}", audit)
    if target_col is None:
        target_col = df.columns[-1]
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found. Available: {list(df.columns)}")
    y, X = df[target_col], df.drop(columns=[target_col])
    task_type = detect_task_type(y.values) if task_type in (None, "auto") else task_type

    return (*split_train_test(
        X, y, test_size=test_size, random_state=seed,
        task_type=task_type, context=f"outer split: {csv_path}",
    ), task_type)


def preprocess_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """预处理完整数据集：缺失值填充 → 异常值裁剪 → 序数编码 → 标签编码。

    仅用于独立训练数据；有留出集时应使用 preprocess_train_test，在训练行上 fit。
    类别特征使用序数编码（OrdinalEncoder），列数保持不变，仅将字符串替换为整数编号。
    数值列仅做缺失值填充和 IQR 异常值裁剪，不做标准化，保留原始数值分布。

    参数
    ----------
    X : pd.DataFrame
        特征数据。
    y : pd.Series
        目标数据。
    task_type : str
        ``"classification"`` 或 ``"regression"``。

    返回
    -------
    X_processed : np.ndarray
    y_processed : np.ndarray
    """
    preprocessor = _build_preprocessor(X)
    X_processed = preprocessor.fit_transform(X) if preprocessor is not None else X.values
    y_processed, _ = _transform_targets(y, y, task_type)
    return X_processed, y_processed


def load_csv_dataset(
    csv_path: str,
    fold_index: int = 0,
    n_fold: int = 5,
    test_size: float = 0.3,
    seed: int = 42,
    target_col: Optional[str] = "target",
    drop_cols: Optional[list[str]] = None,
    task_type: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """加载 CSV 数据集并划分为训练/测试集。

    ``task_type`` 参数：
      - ``"classification"`` — 强制分类模式
      - ``"regression"`` — 强制回归模式
      - ``None / "auto"`` — 自动检测

    处理流程：
      读取 CSV → 丢弃非特征列 → 分离 X/y → 检测任务类型
      → 原始训练/测试拆分 → 仅训练集拟合填充、裁剪、序数编码与目标编码

    参数
    ----------
    csv_path : str
        CSV 文件路径。
    fold_index : int
        用于训练/测试拆分的随机种子偏移。
    n_fold : int
        总折数（作为随机种子的修正值以保证可重复性）。
    test_size : float
        保留为测试集的数据比例。
    seed : int
        训练/测试拆分的随机种子。
    target_col : str
        目标列的名称。
    drop_cols : list of str 或 None
        需要丢弃的额外列（例如字符串标签列）。
    task_type : str 或 None
        任务类型。为 None/"auto" 时自动检测。

    返回
    -------
    X_train, y_train, X_test, y_test, task_type : np.ndarray, np.ndarray, np.ndarray, np.ndarray, str
    """
    # ── 读取 CSV ──
    df = _restore_string_dtypes(pd.read_csv(csv_path))
    log.info("Loaded CSV: %s  shape=%s", csv_path, df.shape)

    # ── 丢弃非特征列（先于目标列检测，确保 auto-select 拿到正确的最后一列）──
    if drop_cols:
        cols_to_drop = [c for c in drop_cols if c in df.columns]
        if cols_to_drop:
            log.info("Dropping columns: %s", cols_to_drop)
            df = df.drop(columns=cols_to_drop)
    df = _deduplicate_frame(df, f"dataset {csv_path}")

    # ── 目标列自动降级 ──
    if target_col is None:
        target_col = df.columns[-1]
        log.info("Target col not specified, auto-selected last column: '%s'", target_col)
    elif target_col not in df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # ── 分离特征与目标（保持 DataFrame/Series 以保留列名与类型）──
    y = df[target_col]
    X = df.drop(columns=[target_col])

    # ── 检测任务类型 ──
    if task_type is None or task_type == "auto":
        task_type = detect_task_type(y.values)
    log.info("Task type: %s", task_type)

    if task_type == "classification":
        n_unique = len(np.unique(y))
        log.info("Classification target: %d classes, %d samples", n_unique, len(y))
    else:
        log.info("Regression target: range=[%.4f, %.4f], %d samples",
                 float(y.min()), float(y.max()), len(y))

    # ── 训练/测试拆分（必须先于预处理，避免验证/测试泄漏）──
    # 分类任务优先分层；单样本类别固定留在训练集，避免测试集
    # 出现 LabelEncoder 未见过的标签。
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = split_train_test(
        X, y,
        test_size=test_size,
        random_state=seed + fold_index,
        task_type=task_type,
        context="load_csv_dataset split",
    )
    X_train, y_train, X_test, y_test = preprocess_train_test(
        X_train_raw, y_train_raw, X_test_raw, y_test_raw, task_type,
    )

    log.info(
        "Split -> X_train=%s X_test=%s  task=%s",
        X_train.shape, X_test.shape, task_type,
    )
    return X_train, y_train, X_test, y_test, task_type
