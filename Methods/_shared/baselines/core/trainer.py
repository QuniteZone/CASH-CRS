"""
模型训练流程 - 训练和评估搜索空间中任意模型配置的单一函数入口。

支持分类和回归双任务：
  - 分类：accuracy、f1、roc_auc、log_loss 等
  - 回归：mse、rmse、mae、r2 等
"""

from __future__ import annotations

import time
import traceback
from typing import Any, Optional

import logging
import warnings

import numpy as np
from ConfigSpace import Configuration
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.exceptions import (
    ConvergenceWarning,
    DataConversionWarning,
    FitFailedWarning,
    UndefinedMetricWarning,
)

from baselines.core.metrics import get_metric
from baselines.core.models import build_model_from_config
from baselines.core.types import ExperimentConfig, RunJob, RunValue
from baselines.core.mfap import (
    TREE_MODEL_FAMILIES as _TREE_MODEL_FAMILIES,
    apply_mfap_clipping,
)
from baselines.core.utils import enable_numpy_reproduce, get_logger

log = get_logger()

# ── Suppress third-party library noise during HPO training ──
warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', category=DataConversionWarning)
warnings.filterwarnings('ignore', category=FitFailedWarning)
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

logging.getLogger('lightgbm').setLevel(logging.ERROR)
logging.getLogger('xgboost').setLevel(logging.ERROR)
logging.getLogger('baselines.core.models').setLevel(logging.ERROR)


# 标准化后极端 z-score 的裁剪阈值。libsvm 在极端数值下可能产生
# 非有限的对偶系数；裁剪到 ±1000 个标准差既保留信息又避免溢出。
_SCALED_CLIP = 1e3


class _TrialSkipped(Exception):
    """在当前数据上数学上无法成立的 trial。

    例如某类只有 1 条训练样本时，QDA 无法估计协方差。
    这类 trial 直接记为 CRASHED 并给出简短原因，避免打印整段 traceback。
    """


def _class_count_stats(y) -> tuple[int, int]:
    """返回标签 *y* 的 ``(类别数, 最小类别样本数)``。"""
    y = np.asarray(y)
    if y.size == 0:
        return 0, 0
    _, counts = np.unique(y, return_counts=True)
    return int(len(counts)), int(counts.min())


def _early_stopping_enabled(choice: str, model_params: dict, n_train: int) -> bool:
    """判断 *choice* 是否真的会切出内部验证集。"""
    if choice == "gradient_boosting":
        mode = model_params.get("n_iter_no_change_mode")
        if mode is not None:
            return str(mode) in ("value", "fraction")
        patience = model_params.get("n_iter_no_change")
        return patience is not None and str(patience).lower() not in ("none", "")

    if choice == "hist_gradient_boosting":
        es = model_params.get("early_stopping", "auto")
        if isinstance(es, str):
            key = es.strip().lower()
            if key == "auto":
                # sklearn 语义：auto → n_samples > 10000 时启用早停。
                return n_train > 10000
            return key in ("true", "1", "yes")
        return bool(es)

    if choice in ("mlp", "sgd"):
        es = model_params.get("early_stopping", False)
        if isinstance(es, str):
            # MLP 的 "valid" 才会切验证集；"train" 只依据训练损失。
            return es.strip().lower() in ("valid", "true", "1", "yes")
        return bool(es)

    return False


def _disable_early_stopping(choice: str, model_params: dict) -> None:
    """关闭早停，确保模型不会再尝试内部 stratified split。"""
    if choice == "gradient_boosting":
        model_params["n_iter_no_change"] = None
        model_params.pop("n_iter_no_change_mode", None)
    else:
        model_params["early_stopping"] = False


def _adapt_early_stopping(
    choice: str,
    model_params: dict,
    y_train,
    task_type: str,
    dataset: str = "",
) -> dict:
    """内部验证集不可行时关闭早停，避免无谓的 fit 失败。

    ``GradientBoosting*``、``HistGradientBoosting*``、``MLP*``、``SGD*``
    在早停时会内部调用 ``train_test_split(..., stratify=y)``。若某类只有
    1 条样本，或验证切片小于类别数，sklearn 会在 ``fit`` 前直接抛异常。
    这里主动关闭早停，保留一个有效模型，并在日志中记录参数适配。
    """
    if task_type != "classification" or y_train is None:
        return model_params

    n_classes, min_count = _class_count_stats(y_train)
    n_train = len(np.asarray(y_train))
    if n_classes < 2 or not _early_stopping_enabled(choice, model_params, n_train):
        return model_params

    validation_fraction = float(model_params.get("validation_fraction", 0.1) or 0.1)
    n_val = int(np.floor(n_train * validation_fraction))

    if min_count < 2 or n_val < n_classes or (n_train - n_val) < n_classes:
        _disable_early_stopping(choice, model_params)
        log.warning(
            "%s: early stopping disabled (infeasible internal split) | "
            "dataset=%s | n_train=%d | n_classes=%d | min_class=%d | "
            "validation_fraction=%.3f",
            choice, dataset or "unknown", n_train, n_classes,
            min_count, validation_fraction,
        )
    return model_params


def preprocess_for_model(
    choice: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    model_params: dict[str, Any],
    y_train: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    task_type: str = "classification",
    dataset: str = "",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]:
    """根据算法特性对数据和参数进行前置适配，确保不同算法都能兼容运行。

    某些算法对数据有硬性要求（如 MultinomialNB 要求非负输入），
    某些算法对参数有硬性约束（如 KNN 的 n_neighbors 不能 >= 总样本数），
    此函数在 ``model.fit()`` 之前主动适配，避免 trial 浪费。

    当前支持：
    - ``multinomial_nb`` / ``bernoulli_nb``：输入平移至非负
    - ``libsvm_svc`` / ``liblinear_svc`` / ``sgd`` / ``mlp``
      ``k_nearest_neighbors`` / ``passive_aggressive``：标准化（StandardScaler）
    - ``k_nearest_neighbors``：n_neighbors 上限修正

    参数
    ----------
    choice : str
        模型名称。
    X_train : np.ndarray
        训练特征。
    X_test : np.ndarray
        测试特征。
    model_params : dict
        模型超参数字典（会被就地修改）。
    y_train : np.ndarray, optional
        训练标签（保留接口以备未来扩展）。
    y_test : np.ndarray, optional
        测试标签（保留接口以备未来扩展）。
    task_type : str
        ``"classification"`` 或 ``"regression"``。
    dataset : str
        数据集名称，仅用于日志定位。

    返回
    -------
    tuple[np.ndarray, np.ndarray, dict, Optional[np.ndarray], Optional[np.ndarray]]
        预处理后的 (X_train, X_test, model_params, y_train, y_test)。
    """
    # ══════════════════════════════════════════
    #  数据预处理
    # ══════════════════════════════════════════

    # ── 朴素贝叶斯：要求非负输入 ──
    # 逐列平移（而非全局平移）：只把负值列抬到 0，避免某一列的极端
    # 负值（曾观测到 1.2e8）把所有特征整体推到一个巨大偏移上，
    # 破坏 NB 的计数/概率语义。
    if choice in ("multinomial_nb", "bernoulli_nb"):
        X_train = np.nan_to_num(
            np.asarray(X_train, dtype=float), nan=0.0, posinf=0.0, neginf=0.0,
        )
        X_test = np.nan_to_num(
            np.asarray(X_test, dtype=float), nan=0.0, posinf=0.0, neginf=0.0,
        )
        col_min = np.minimum(X_train.min(axis=0), 0.0)
        if np.any(col_min < 0):
            max_shift = float(-col_min.min())
            X_train = X_train - col_min
            X_test = X_test - col_min
            log.info(
                "%s requires non-negative input — per-column shift applied | "
                "dataset=%s | max_shift=%.4g",
                choice, dataset or "unknown", max_shift,
            )

    # ── 对特征尺度敏感的模型：清洗 + 标准化 + 极端值裁剪 ──
    if choice in (
        "libsvm_svc",
        "liblinear_svc",
        "sgd",
        "mlp",
        "k_nearest_neighbors",
        "passive_aggressive",
    ):
        from sklearn.preprocessing import StandardScaler

        # 先消除 NaN/Inf，避免 StandardScaler 把缺失/无穷放大成
        # 非有限 z-score；libsvm 曾因此在拟合时产生非有限对偶系数。
        X_train = np.nan_to_num(
            np.asarray(X_train, dtype=float), nan=0.0, posinf=0.0, neginf=0.0,
        )
        X_test = np.nan_to_num(
            np.asarray(X_test, dtype=float), nan=0.0, posinf=0.0, neginf=0.0,
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if choice == "libsvm_svc":
            n_clipped = int(np.count_nonzero(np.abs(X_train) > _SCALED_CLIP))
            if n_clipped:
                log.info(
                    "libsvm_svc: clipping %d extreme standardized values to ±%.0f | "
                    "dataset=%s",
                    n_clipped, _SCALED_CLIP, dataset or "unknown",
                )
            X_train = np.clip(X_train, -_SCALED_CLIP, _SCALED_CLIP)
            X_test = np.clip(X_test, -_SCALED_CLIP, _SCALED_CLIP)

    # ══════════════════════════════════════════
    #  参数修正
    # ══════════════════════════════════════════

    # ── KNN：n_neighbors 不能 >= 总样本数 ──
    if choice == "k_nearest_neighbors" and "n_neighbors" in model_params:
        n_neighbors = int(model_params["n_neighbors"])
        if n_neighbors >= X_train.shape[0]:
            corrected = max(1, X_train.shape[0] - 1)
            log.info(
                "k_nearest_neighbors: n_neighbors=%d capped to %d (n_samples=%d) | "
                "dataset=%s",
                n_neighbors, corrected, X_train.shape[0], dataset or "unknown",
            )
            model_params["n_neighbors"] = corrected

    # ── 早停模型：内部验证集不可行时关闭早停 ──
    _adapt_early_stopping(choice, model_params, y_train, task_type, dataset)

    return X_train, X_test, model_params, y_train, y_test


def train_model(run_job: RunJob) -> RunValue:
    """训练单个模型配置并返回所有评估指标。

    ``RunValue.default`` 始终是**最小化损失**，与任务类型无关：
      - 分类：1 - accuracy（或 roc_auc、f1 等）
      - 回归：mse（或 mae、1 - r2 等）

    参数
    ----------
    run_job : RunJob
        包含数据、配置、任务类型和实验元数据。

    返回
    -------
    RunValue
    """
    choice = "unknown"
    model_params = {}
    _exp_config = getattr(run_job, "exp_config", None)
    dataset = (getattr(_exp_config, "dataset", "") or "unknown") if _exp_config else "unknown"
    try:
        enable_numpy_reproduce(run_job.seed)

        # ── 解析配置 ──
        choice = run_job.config.get("__choice__", "random_forest")
        model_params = _extract_model_params(run_job.config, choice)

        # ── 算法前置适配（数据 + 参数）──
        method_options = ((getattr(_exp_config, "method_options", None) or {})
                          if _exp_config is not None else {})
        raw_X_train, raw_X_test = run_job.X_train, run_job.X_test
        raw_X_train, raw_X_test, mfap_info = apply_mfap_clipping(
            raw_X_train,
            raw_X_test,
            choice=choice,
            variant=method_options.get("preprocess_variant", "default"),
            clip_factor=method_options.get("clip_factor", 1.5),
            numeric_feature_count=getattr(run_job, "numeric_feature_count", None),
        )
        if mfap_info.get("clipped"):
            log.debug(
                "MFAP clipping applied | choice=%s policy=%s features=%s/%s",
                choice, mfap_info.get("policy"),
                mfap_info.get("clipped_feature_count"),
                raw_X_train.shape[1],
            )
        X_train, X_test, model_params, y_train, y_test = preprocess_for_model(
            choice,
            raw_X_train, raw_X_test,
            model_params,
            run_job.y_train, run_job.y_test,
            task_type=run_job.task_type,
            dataset=dataset,
        )

        # ── 类别分布统计（用于日志与 QDA 可行性判断）──
        if run_job.task_type == "classification":
            n_classes, min_class_count = _class_count_stats(y_train)
        else:
            n_classes, min_class_count = None, None

        log.info(
            "Training %-25s | dataset=%s | X_train=%s | n_classes=%s | "
            "min_class=%s | seed=%d | task=%s",
            choice, dataset, X_train.shape, n_classes, min_class_count,
            run_job.seed, run_job.task_type,
        )

        # ── QDA：某类只有 1 条样本时协方差不可估计 → 直接跳过 ──
        if (run_job.task_type == "classification" and choice == "qda"
                and min_class_count is not None and min_class_count < 2):
            raise _TrialSkipped(
                f"qda skipped: smallest class has {min_class_count} training "
                f"sample(s) (need >= 2) | n_classes={n_classes} | "
                f"dataset={dataset}"
            )

        # ── 构建与训练 ──
        _start = time.time()
        n_features = X_train.shape[1]
        model = build_model_from_config(
            choice, model_params, run_job.seed,
            task_type=run_job.task_type,
            n_features=n_features,
            n_classes=n_classes,
        )
        model.fit(X_train, y_train)

        # ── 预测 ──
        y_pred = model.predict(X_test)

        _elapsed = round(time.time() - _start, 4)

        # ── 按任务类型计算指标 ──
        if run_job.task_type == "regression":
            return _compute_regression_metrics(
                y_test, y_pred, _elapsed,
            )
        else:
            y_proba = _safe_predict_proba(model, X_test)
            return _compute_classification_metrics(
                y_test, y_pred, y_proba, run_job.metric, _elapsed,
            )

    except _TrialSkipped as e:
        # 可预期的“数学上不可行”trial：单行 warning，不打印 traceback。
        log.warning("Trial skipped: %s | choice=%s | seed=%d | task=%s",
                    e, choice, run_job.seed, run_job.task_type)
        return RunValue(
            default=float("inf"),
            elapsed_seconds=0.0,
            error_msg=str(e),
            status="CRASHED",
        )
    except Exception as e:
        log.error("Training failed: %s | dataset=%s | choice=%s | seed=%d | task=%s",
                  e, dataset, choice, run_job.seed, run_job.task_type)
        log.debug("Model params: %s", model_params)
        traceback.print_exc()
        return RunValue(
            default=float("inf"),
            elapsed_seconds=0.0,
            error_msg=traceback.format_exc(),
            status="CRASHED",
        )


def predict_with_config(config, X_train, y_train, X_test, y_test,
                        task_type: str, seed: int, dataset: str = "",
                        method_options: Optional[dict] = None,
                        numeric_feature_count: Optional[int] = None):
    """用与 ``train_model`` 相同的预处理/建模路径训练并返回测试预测。

    专供最终选择阶段的配对检验：对 floor / best 两个配置分别重训一次，
    在同一验证集上得到逐样本预测，再做 McNemar / 配对 t。不写历史、
    不改变搜索状态。
    """
    choice = config.get("__choice__", "random_forest")
    model_params = _extract_model_params(config, choice)
    opts = dict(method_options or {})
    X_train, X_test, _mfap_info = apply_mfap_clipping(
        X_train, X_test, choice=choice,
        variant=opts.get("preprocess_variant", "default"),
        clip_factor=opts.get("clip_factor", 1.5),
        numeric_feature_count=numeric_feature_count,
    )
    X_train, X_test, model_params, y_train, y_test = preprocess_for_model(
        choice, X_train, X_test, model_params, y_train, y_test,
        task_type=task_type, dataset=dataset,
    )
    n_classes = (_class_count_stats(y_train)[0]
                 if task_type == "classification" else None)
    model = build_model_from_config(
        choice, model_params, seed, task_type=task_type,
        n_features=X_train.shape[1], n_classes=n_classes,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test), y_test


# ──────────────────────────────────────────────
#  分类指标计算
# ──────────────────────────────────────────────

def _compute_classification_metrics(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    metric: str,
    elapsed: float,
) -> RunValue:
    """计算所有分类评估指标。"""
    # 平均方式必须基于 y_test 与 y_pred 的**并集**：若测试集缺少某类而模型
    # 仍预测出该类（极端稀有类切分下常见），仅看 y_test 会误判为二分类并触发
    # "Target is multiclass but average='binary'"。
    _labels = np.unique(np.concatenate([
        np.asarray(y_test).ravel(), np.asarray(y_pred).ravel(),
    ]))
    if len(_labels) > 2 or len(_labels) < 2:
        _avg, _metric_kwargs = "macro", {}
    else:
        # 二分类：显式指定 pos_label，兼容非 {0,1} 的标签取值。
        _avg, _metric_kwargs = "binary", {"pos_label": _labels[-1], "zero_division": 0}
    _f1 = f1_score(y_test, y_pred, average=_avg, **_metric_kwargs)
    _precision = precision_score(y_test, y_pred, average=_avg, **_metric_kwargs)
    _recall = recall_score(y_test, y_pred, average=_avg, **_metric_kwargs)
    _accuracy = accuracy_score(y_test, y_pred)

    # 概率依赖的指标（可能不可用，如 SGD with hinge loss）
    _roc_auc = 0.0
    _log_loss_val = float("inf")
    if y_proba is not None:
        # 注意 _safe_predict_proba 对二分类返回 1-D（正类概率），多分类返回 2-D。
        y_test_arr = np.asarray(y_test).ravel()
        proba = np.asarray(y_proba)
        proba_ncols = proba.shape[1] if proba.ndim == 2 else 2

        # log_loss：显式给出完整标签序列。测试集缺少某一类时，probabilities
        # 仍按训练集的全部类别展开，不给 labels 会抛 "y_true and y_pred
        # contain different number of classes"。
        try:
            if proba.ndim == 1:
                _log_loss_val = log_loss(y_test_arr, proba)
            else:
                _log_loss_val = log_loss(
                    y_test_arr, proba, labels=np.arange(proba_ncols),
                )
        except Exception as exc:
            # 属可预期回退（目标指标 accuracy 不受影响），单行记录即可，
            # 不再打印整段 traceback 污染日志。
            log.warning("log_loss 计算失败，回退默认值: %s", exc)

        # roc_auc：按 y_test 中实际出现的类别逐类做 one-vs-rest，再 macro
        # 平均。不能把 proba 按 present 列切片后仍传 multi_class='ovr'
        # （sklearn 会要求概率在各类上求和为 1），也不能直接传
        # multi_class（测试集缺类时会抛异常并静默回退为 0）。
        try:
            if proba.ndim == 1:
                _roc_auc = roc_auc_score(y_test_arr, proba)
            else:
                _aucs = []
                for _cls in np.unique(y_test_arr):
                    try:
                        _cls_idx = int(_cls)
                    except (TypeError, ValueError):
                        continue
                    if not (0 <= _cls_idx < proba_ncols):
                        continue
                    _binary = (y_test_arr == _cls).astype(int)
                    if _binary.min() == _binary.max():
                        # 该类在测试集中只出现一种取值，AUC 无定义。
                        continue
                    _aucs.append(roc_auc_score(_binary, proba[:, _cls_idx]))
                _roc_auc = float(np.mean(_aucs)) if _aucs else 0.0
        except Exception as exc:
            log.warning("roc_auc 计算失败，回退默认值: %s", exc)

    # 最小化损失
    _default = get_metric(metric).compute_loss(y_test, y_pred, y_proba)

    return RunValue(
        default=round(_default, 6),
        f1=round(_f1, 4),
        precision=round(_precision, 4),
        recall=round(_recall, 4),
        roc_auc=round(_roc_auc, 4),
        log_loss=round(_log_loss_val, 4),
        accuracy=round(_accuracy, 4),
        elapsed_seconds=elapsed,
    )


# ──────────────────────────────────────────────
#  回归指标计算
# ──────────────────────────────────────────────

def _compute_regression_metrics(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    elapsed: float,
) -> RunValue:
    """计算所有回归评估指标。"""
    # 检查预测值是否有效（NaN 或 Inf → 视为训练失败）
    if not np.all(np.isfinite(y_pred)):
        log.warning("Predictions contain NaN or Inf, treating as failed trial")
        return RunValue(default=float("inf"), elapsed_seconds=elapsed, error_msg="NaN/Inf predictions", status="CRASHED")

    _mse = mean_squared_error(y_test, y_pred)
    _rmse = float(np.sqrt(_mse))
    _mae = mean_absolute_error(y_test, y_pred)
    _r2 = r2_score(y_test, y_pred)

    # 检查指标是否有效
    if not np.isfinite(_mse):
        return RunValue(default=float("inf"), elapsed_seconds=elapsed, error_msg="Non-finite MSE", status="CRASHED")

    # 默认损失使用 MSE（越低越好）
    _default = _mse

    return RunValue(
        default=round(_default, 6),
        mse=round(_mse, 6),
        rmse=round(_rmse, 6),
        mae=round(_mae, 6),
        r2=round(_r2, 6),
        elapsed_seconds=elapsed,
    )


# ──────────────────────────────────────────────
#  辅助函数
# ──────────────────────────────────────────────

def _extract_model_params(config: Configuration, choice: str) -> dict:
    """提取属于所选模型的超参数。

    搜索空间将参数编码为 ``{choice}__{param}``（或 ``{choice}:{param}``），
    此函数去除前缀以获取纯参数名称。
    """
    params = {}
    for delim in ("__", ":"):
        prefix = f"{choice}{delim}"
        for key in config:
            if key == "__choice__":
                continue
            if key.startswith(prefix):
                param_name = key[len(prefix):]
                params[param_name] = config[key]
    return params


def _stable_sigmoid(scores: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid，避免 ``exp(-x)`` 在极端分数下溢出。"""
    scores = np.nan_to_num(
        np.asarray(scores, dtype=float),
        nan=0.0, posinf=_SCALED_CLIP, neginf=-_SCALED_CLIP,
    )
    out = np.empty_like(scores)
    positive = scores >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-scores[positive]))
    exp_neg = np.exp(scores[~positive])
    out[~positive] = exp_neg / (1.0 + exp_neg)
    return out


def _safe_predict_proba(
    model, X: np.ndarray,
) -> Optional[np.ndarray]:
    """获取概率预测，失败时优雅降级。

    返回 ``None`` 表示无法获取有效概率，由调用方处理。
    """
    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X), dtype=float)
            proba = np.nan_to_num(proba, nan=0.0, posinf=1.0, neginf=0.0)

            if proba.ndim == 1:
                return np.clip(proba, 0.0, 1.0)

            if proba.shape[1] == 2:
                return np.clip(proba[:, 1], 0.0, 1.0)

            # 多分类：消除非有限值后按行归一化，保证 log_loss 可用。
            row_sums = proba.sum(axis=1, keepdims=True)
            bad = row_sums <= 1e-12
            if np.any(bad):
                proba[bad.ravel()] = 1.0 / proba.shape[1]
            else:
                proba = proba / row_sums
            return proba
        except Exception:
            log.warning("predict_proba failed, falling back to decision_function", exc_info=True)

    if hasattr(model, "decision_function"):
        try:
            scores = np.asarray(model.decision_function(X), dtype=float)
            # 用 scores.ndim 判断分类模式（避免 y_pred 不完整导致分支错误）
            # ndim==1 → 二分类（单条边界）→ sigmoid
            # ndim==2 → 多分类 OVR（每条类别一条边界）→ softmax
            if scores.ndim == 1:
                # 二分类：与上面的 predict_proba 分支保持同一约定（1-D 正类概率），
                # 否则下游 roc_auc_score / log_loss 会因 (n, 2) 报错。
                return _stable_sigmoid(scores)
            else:
                scores = np.nan_to_num(
                    scores, nan=0.0,
                    posinf=_SCALED_CLIP, neginf=-_SCALED_CLIP,
                )
                exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
                proba = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
                if np.all(np.isfinite(proba)):
                    return proba
        except Exception:
            log.warning("decision_function also failed, returning None", exc_info=True)
    return None
