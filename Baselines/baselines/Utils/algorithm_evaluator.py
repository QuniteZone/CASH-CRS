"""
algorithm_evaluator.py — 模型评估工具

提供统一的模型评估流程：数据预处理、模型实例化、多次 train_test_split 评估、GPU OOM 自动降级。
从 3_run_configs.py 迁移而来，保持逻辑完全一致。
"""
import math
import time
import copy
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, balanced_accuracy_score, average_precision_score,
    log_loss, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler

from Utils.algorithm_registry import get_registry, instantiate_model, get_device
from Utils.config_loader import load_config, get_config_value

logger = logging.getLogger(__name__)

EVAL_SEEDS = [42, 7, 15]
EVAL_TEST_SIZE = 0.2

# 配置缓存
_CONFIG_CACHE = None
_MAX_ROWS_CACHE = None
_MAX_COLS_CACHE = None


def _get_timeout_sec(config=None):
    global _CONFIG_CACHE
    if config is not None:
        return config.get("evaluation", {}).get("timeout_minutes", 60) * 60
    if _CONFIG_CACHE is None:
        _CONFIG_CACHE = load_config()
    return _CONFIG_CACHE.get("evaluation", {}).get("timeout_minutes", 60) * 60


def _get_max_rows(config=None):
    global _MAX_ROWS_CACHE
    if config is not None:
        return config.get("evaluation", {}).get("max_rows", None)
    if _MAX_ROWS_CACHE is None:
        _MAX_ROWS_CACHE = load_config().get("evaluation", {}).get("max_rows", None)
    return _MAX_ROWS_CACHE


def _get_max_cols(config=None):
    global _MAX_COLS_CACHE
    if config is not None:
        return config.get("evaluation", {}).get("max_cols", None)
    if _MAX_COLS_CACHE is None:
        _MAX_COLS_CACHE = load_config().get("evaluation", {}).get("max_cols", None)
    return _MAX_COLS_CACHE


def _can_stratify(y, test_size):
    """判断 sklearn 的分层切分是否可行（每类≥2，且两侧都≥类别数）。"""
    y = np.asarray(y)
    if y.size < 2:
        return False
    _, counts = np.unique(y, return_counts=True)
    n_classes = len(counts)
    if n_classes < 2 or counts.min() < 2:
        return False
    n_test = int(np.floor(len(y) * test_size))
    n_train = len(y) - n_test
    return n_test >= n_classes and n_train >= n_classes


def _class_count_stats(y):
    """返回 ``(类别数, 最小类别样本数)``。"""
    y = np.asarray(y)
    if y.size == 0:
        return 0, 0
    _, counts = np.unique(y, return_counts=True)
    return int(len(counts)), int(counts.min())


def _make_non_negative(X_train, X_test):
    """逐列平移，使训练集每列最小值为 0（NB 要求非负输入）。"""
    if isinstance(X_train, pd.DataFrame):
        col_min = X_train.min(axis=0).clip(upper=0)
        return X_train - col_min, X_test - col_min
    X_train = np.nan_to_num(
        np.asarray(X_train, dtype=float), nan=0.0, posinf=0.0, neginf=0.0,
    )
    X_test = np.nan_to_num(
        np.asarray(X_test, dtype=float), nan=0.0, posinf=0.0, neginf=0.0,
    )
    col_min = np.minimum(X_train.min(axis=0), 0.0)
    return X_train - col_min, X_test - col_min


def _adapt_model_for_class_distribution(model, y_train):
    """在 ``fit`` 前处理稀有类导致的不可行配置。

    - QDA：某类只有 1 条样本时协方差不可估计，抛出明确异常（由调用方记录）。
    - GB / HGB / MLP / SGD：内部早停验证集不可行时关闭早停。
    """
    name = type(model).__name__
    n_classes, min_count = _class_count_stats(y_train)
    n_train = len(np.asarray(y_train))

    if name == "QuadraticDiscriminantAnalysis" and min_count < 2:
        raise ValueError(
            f"qda requires >= 2 samples per class; "
            f"smallest class has {min_count}"
        )

    if name == "GradientBoostingClassifier":
        early_on = getattr(model, "n_iter_no_change", None) is not None
    elif name == "HistGradientBoostingClassifier":
        es = getattr(model, "early_stopping", "auto")
        if isinstance(es, str):
            key = es.strip().lower()
            early_on = (n_train > 10000) if key == "auto" else key in ("true", "1", "yes")
        else:
            early_on = bool(es)
    elif name in ("MLPClassifier", "SGDClassifier"):
        es = getattr(model, "early_stopping", False)
        early_on = (es.strip().lower() in ("valid", "true", "1", "yes")
                    if isinstance(es, str) else bool(es))
    else:
        return

    if not early_on:
        return

    vf = float(getattr(model, "validation_fraction", 0.1) or 0.1)
    n_val = int(np.floor(n_train * vf))
    if min_count < 2 or n_val < n_classes or (n_train - n_val) < n_classes:
        if name == "GradientBoostingClassifier":
            model.n_iter_no_change = None
        else:
            model.early_stopping = False
        logger.warning(
            "  %s: 内部验证集不可行，已关闭早停 (n_train=%d, n_classes=%d, "
            "min_class=%d, validation_fraction=%.3f)",
            name, n_train, n_classes, min_count, vf,
        )


def preprocess_data(df, is_classification):
    """预处理 DataFrame，返回 (X, y) 用于模型评估。"""
    max_rows = _get_max_rows()
    if max_rows is not None and len(df) > max_rows:
        orig_n = len(df)
        if is_classification:
            target_col = df.columns[-1]
            y_temp = df[target_col]
            class_counts = y_temp.value_counts()
            n_holdout = len(df) - max_rows
            if class_counts.min() >= 2 and n_holdout >= len(class_counts):
                df, _ = train_test_split(
                    df, train_size=max_rows,
                    random_state=42, stratify=y_temp,
                )
                df = df.reset_index(drop=True)
            else:
                df = df.sample(n=max_rows, random_state=42)
                logger.warning(
                    "  分层采样不可用（某类<2样本或留出集<类别数），回退随机采样"
                )
        else:
            df = df.sample(n=max_rows, random_state=42)
        logger.warning("  downsampled rows: %d → %d (%.1f%%)",
                       orig_n, max_rows, max_rows / orig_n * 100)

    target_col = df.columns[-1]
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()

    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            mean_val = X[col].mean()
            X[col] = X[col].fillna(mean_val if not pd.isna(mean_val) else 0)
        else:
            mode_val = X[col].mode()
            X[col] = X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown")
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if not pd.api.types.is_numeric_dtype(y):
        mode_val = y.mode()
        y = y.fillna(mode_val[0] if not mode_val.empty else "Unknown")
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    elif is_classification:
        mode_val = y.mode()
        y = y.fillna(mode_val[0] if not mode_val.empty else "Unknown")
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    else:
        mean_val = y.mean()
        y = y.fillna(mean_val if not pd.isna(mean_val) else 0)

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    if not pd.api.types.is_numeric_dtype(y):
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str).fillna("Unknown")), index=y.index)
    else:
        y = y.replace([np.inf, -np.inf], np.nan)
        y = y.fillna(y.mean() if not pd.isna(y.mean()) else 0)

    _num_cols = X.select_dtypes(include=["number"]).columns
    if len(_num_cols) > 0:
        _scaler = StandardScaler()
        X[_num_cols] = _scaler.fit_transform(X[_num_cols].astype(float))

    _max_cols_val = _get_max_cols()
    if _max_cols_val is not None and X.shape[1] > _max_cols_val:
        from sklearn.decomposition import PCA
        _n_components = min(_max_cols_val, X.shape[0])
        if _n_components < X.shape[1]:
            _orig_n = X.shape[1]
            _pca = PCA(n_components=_n_components, random_state=42)
            X_reduced = _pca.fit_transform(X)
            _var_ratio = _pca.explained_variance_ratio_.sum()
            X = pd.DataFrame(X_reduced, index=X.index)
            logger.warning("  PCA降维: %d → %d (保留方差 %.1f%%)",
                           _orig_n, _n_components, _var_ratio * 100)
        else:
            logger.info("  跳过PCA: n_samples=%d <= max_cols=%d", X.shape[0], _max_cols_val)

    return X, y


# ===================================================================
# Metric 名称 → 评估函数映射
# ===================================================================
_CLF_METRIC_FN = {
    "accuracy": lambda y, p, _: accuracy_score(y, p),
    "f1": lambda y, p, _: f1_score(y, p, average='macro'),
    # PMLB 用 macrof1，ExploringOne 用 f1_macro — 与 f1 同为 macro F1。
    # 若不显式登记，它们会落入"未知指标"分支，静默变成 macro F1，
    # 数值碰巧一致但无法区分"有意别名"和"未知指标"。
    "f1_macro": lambda y, p, _: f1_score(y, p, average='macro'),
    "macrof1": lambda y, p, _: f1_score(y, p, average='macro'),
    "f1_score": lambda y, p, _: f1_score(y, p, average='macro'),
    "precision": lambda y, p, _: precision_score(y, p, average='macro', zero_division=0),
    "recall": lambda y, p, _: recall_score(y, p, average='macro', zero_division=0),
    "balanced_accuracy": lambda y, p, _: balanced_accuracy_score(y, p),
    "balanced": lambda y, p, _: balanced_accuracy_score(y, p),
    # roc_auc / average_precision / log_loss 需要 predict_proba，由调用方传 proba
}


def _macro_ovr_score(score_fn, y_true, y_prob, classes):
    """
    多分类 OVR macro 平均。

    只对 y_test 中实际出现的类别求平均：train_test_split 后某些小类
    可能完全落在训练集，若把该列一起送进 sklearn 会触发
    "Only one class present in y_true"，使整个指标评估失败。

    Parameters
    ----------
    score_fn : callable(y_bin, prob_col) -> float
    y_true : array-like
    y_prob : np.ndarray, shape (n_samples, n_classes)
    classes : array-like
        model.classes_，列顺序与 y_prob 一致
    """
    y_arr = np.asarray(y_true)
    values = []
    for idx, cls in enumerate(classes):
        y_bin = (y_arr == cls).astype(int)
        if y_bin.min() == y_bin.max():
            continue  # 该类别在测试集中缺失，跳过而不是判为 0
        values.append(float(score_fn(y_bin, y_prob[:, idx])))
    if not values:
        raise ValueError("多分类 OVR 评估失败：测试集中没有任何可用类别")
    return float(np.mean(values))

_REGR_METRIC_FN = {
    "r2": lambda y, p, _: r2_score(y, p),
    "neg_rmse": lambda y, p, _: -np.sqrt(mean_squared_error(y, p)),
    "neg_mae": lambda y, p, _: -mean_absolute_error(y, p),
}


def _compute_clf_score(model, X_test, y_test, y_pred, metric_name):
    """根据 metric_name 计算分类得分，支持 predict_proba 指标。"""
    if metric_name is None:
        return f1_score(y_test, y_pred, average='macro')

    key = metric_name.lower().replace("-", "_").strip()

    # 常规 y_pred 指标
    if key in _CLF_METRIC_FN:
        return _CLF_METRIC_FN[key](y_test, y_pred, None)

    # 需要 predict_proba 的指标
    #
    # 这些分支以前在异常时 `return f1_score(..., average="macro")`，会把
    # roc_auc / log_loss 静默替换成 macro F1（实测 94/115 个 roc_auc 组、
    # 全部 94 个 neg_log_loss 组被污染）。现在改为抛异常：evaluate_model
    # 会把该 seed 记为失败（None），最终若全部失败则该指标不产出
    # difficulty_score，而不是伪造一个不同指标的值。
    if key in ("roc_auc", "auc"):
        y_prob = model.predict_proba(X_test)
        classes = np.asarray(model.classes_)
        if y_prob.shape[1] == 2:
            return roc_auc_score(y_test, y_prob[:, 1])
        if y_prob.shape[1] != len(classes):
            raise ValueError(
                f"roc_auc: y_prob 列数 {y_prob.shape[1]} 与类别数 {len(classes)} 不一致"
            )
        return _macro_ovr_score(roc_auc_score, y_test, y_prob, classes)

    if key == "average_precision":
        y_prob = model.predict_proba(X_test)
        classes = np.asarray(model.classes_)
        if y_prob.shape[1] == 2:
            return average_precision_score(y_test, y_prob[:, 1])
        if y_prob.shape[1] != len(classes):
            raise ValueError(
                f"average_precision: y_prob 列数 {y_prob.shape[1]} "
                f"与类别数 {len(classes)} 不一致"
            )
        # 旧实现固定取 y_prob[:, 1]，多分类时实际只算了"类别 1 vs 其余"
        return _macro_ovr_score(average_precision_score, y_test, y_prob, classes)

    if key in ("neg_log_loss", "log_loss", "log"):
        y_prob = model.predict_proba(X_test)
        # 关键修复：train_test_split 后测试集可能缺少某个类别，
        # 导致 y_prob 列数（如 4）大于 y_test 实际类别数（如 3）。
        # 必须显式传入 labels=model.classes_ 才能对齐多分类概率列。
        nll = log_loss(y_test, y_prob, labels=np.asarray(model.classes_))
        if key == "neg_log_loss":
            # 源数据 TabRepo 的 neg_log_loss 已取负，越大越好
            return round(-nll, 6)
        # 'log'（AutoSklearn）/ 'log_loss' 是正的损失值，越小越好；
        # _pipeline_common.is_lower_better 会据此做极性对齐。
        return round(nll, 6)

    raise ValueError(f"未知分类指标: '{metric_name}'，拒绝静默回退到 macro F1")


def _compute_regr_score(y_test, y_pred, y_train, metric_name):
    """根据 metric_name 计算回归得分，统一为"越大越好"方向。"""
    if metric_name is not None:
        key = metric_name.lower().replace("-", "_").strip()
        if key in _REGR_METRIC_FN:
            score = _REGR_METRIC_FN[key](y_test, y_pred, None)
            # 返回原始值，不做 clamp；归一化由 2.1 统一处理
            return round(score, 6)
        # 已知指标名但评估器不支持时，以前会落到下面的
        # "1 - MAE/baseline_MAE" 默认公式，导致 2.0 计算出的
        # difficulty_score 与配置记录使用的指标完全不同。现在显式报错。
        raise ValueError(f"未知回归指标: '{metric_name}'，拒绝回退到默认 MAE 得分")

    # metric_name 为空（基线实验等调用方）→ 保留原来的默认公式
    mae = mean_absolute_error(y_test, y_pred)
    baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), y_train.mean()))
    if baseline_mae > 1e-10:
        score = 1.0 - mae / baseline_mae
    elif mae < 1e-10 and mae > 0:
        score = 1.0
    else:
        score = 0
    return max(0.0, score)


def evaluate_model(model, X, y, is_classification, seeds=None, test_size=0.2,
                   _suppress_log=False, metric_name=None):
    """对模型进行多次 train_test_split 评估。"""
    if seeds is None:
        seeds = EVAL_SEEDS

    scores = []
    errors = []
    total_time = 0.0

    # 分层抽样可行性：所有类别至少 2 条，且训练/测试两侧都不少于类别数。
    _use_stratify = bool(is_classification and _can_stratify(y, test_size))
    if is_classification and not _use_stratify:
        _, _counts = np.unique(np.asarray(y), return_counts=True)
        logger.warning(
            "  分层拆分不可行 (n=%d, n_classes=%d, min_class=%d)，降级为随机拆分",
            len(y), len(_counts), int(_counts.min()),
        )

    for _, seed in enumerate(seeds):
        try:
            t0 = time.time()
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size,
                random_state=seed,
                stratify=y if _use_stratify else None,
            )
            if isinstance(X_train, pd.DataFrame):
                if X_train.isna().any().any() or np.isinf(X_train.values).any():
                    logger.warning("  evaluate_model: X_train contains NaN/inf (seed %d), cleaning", seed)
                    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
                if y_train.isna().any() or np.isinf(y_train.values).any():
                    logger.warning("  evaluate_model: y_train contains NaN/inf (seed %d), cleaning", seed)
                    y_train = y_train.replace([np.inf, -np.inf], np.nan).fillna(
                        y_train.mean() if not pd.isna(y_train.mean()) else 0)

            m = copy.deepcopy(model)
            _adapt_model_for_class_distribution(m, y_train)
            if type(m).__name__ in ("BernoulliNB", "MultinomialNB"):
                # 逐列平移训练/测试两侧，而不是只裁剪训练集。
                X_train, X_test = _make_non_negative(X_train, X_test)
                if getattr(m, "alpha", 1.0) == 0.0:
                    m.alpha = 1e-10
            m.fit(X_train, y_train)
            y_pred = m.predict(X_test)
            total_time += time.time() - t0

            y_pred_arr = np.asarray(y_pred)
            if np.isnan(y_pred_arr).any() or np.isinf(y_pred_arr).any():
                errors.append(f"seed_{seed}: NaN/inf in predictions")
                scores.append(0.0)
                continue

            if is_classification:
                # 必须用已拟合的深拷贝 m；传原始 model 会让 predict_proba
                # 指标（roc_auc / log_loss）静默回退为 macro F1。
                score = _compute_clf_score(m, X_test, y_test, y_pred, metric_name)
            else:
                score = _compute_regr_score(y_test, y_pred, y_train, metric_name)
            score = 0.0 if (math.isnan(score) or math.isinf(score)) else score
            scores.append(round(score, 6))
        except Exception as e:
            scores.append(None)
            errors.append(f"seed_{seed}: {str(e)[:200]}")

    valid = [s for s in scores if s is not None]
    if not valid:
        if not _suppress_log:
            logger.warning("  evaluate_model 全部失败: %s", "; ".join(errors))
        return {"status": "failed", "error": "all evaluations failed", "errors": errors}

    result = {"status": "completed"}
    for i, s in enumerate(scores):
        result[f"score_{i + 1}"] = s if s is not None else 0.0
    result["avg_score"] = round(float(np.mean(valid)), 6)
    result["std_score"] = round(float(np.std(valid)), 6) if len(valid) > 1 else 0.0
    result["training_time_s"] = round(total_time, 2)
    if errors:
        result["errors"] = errors
        logger.warning("  evaluate_model 部分失败: %s", "; ".join(errors))
    return result


def _is_gpu_oom_error(result):
    """判断 evaluate_model 的失败结果是否为 GPU OOM。"""
    for err in result.get("errors", []):
        err_lower = err.lower()
        if "out of memory" in err_lower or "cudaerrormemoryallocation" in err_lower:
            return True
    error_str = result.get("error", "")
    if "out of memory" in error_str.lower() or "cudaerrormemoryallocation" in error_str.lower():
        return True
    return False


def evaluate_single_config(args, timeout=None):
    """评估单个 (dataset, config) 对。

    args 支持两种格式：
      1. (csv_path, algo_name, hyperparams, is_classification, config_id, seeds, test_size)
         格式1：内部读取 CSV 并预处理
      2. (X, y, algo_name, hyperparams, is_classification, config_id, seeds, test_size)
         格式2：已预处理好的数据，直接训练
    """
    first = args[0]
    if isinstance(first, str) and first.endswith(".csv"):
        csv_path, algo_name, hyperparams, is_classification, config_id = args[:5]
        seeds = args[5] if len(args) > 5 else None
        test_size = args[6] if len(args) > 6 else 0.2
        try:
            df = pd.read_csv(csv_path)
            X, y = preprocess_data(df, is_classification)
        except Exception as e:
            return config_id, {"status": "failed", "config_id": config_id, "error": str(e)[:300]}
    else:
        X, y, algo_name, hyperparams, is_classification, config_id = args[:6]
        seeds = args[6] if len(args) > 6 else None
        test_size = args[7] if len(args) > 7 else 0.2

    try:
        model = instantiate_model(algo_name, hyperparams, is_classification, n_features=X.shape[1])
        if model is None:
            return config_id, {"status": "failed", "error": f"cannot instantiate model for algorithm={algo_name}"}

        if type(model).__name__ in ("MultinomialNB", "BernoulliNB"):
            if isinstance(X, pd.DataFrame):
                X = X - X.min(axis=0).clip(upper=0)
            else:
                X = np.asarray(X, dtype=float)
                X = X - np.minimum(X.min(axis=0), 0.0)

        result = evaluate_model(model, X, y, is_classification, seeds=seeds, test_size=test_size, _suppress_log=True)

        _, _alias_map = get_registry()
        _canonical_algo = _alias_map.get(algo_name, algo_name)
        if (result.get("status") == "failed"
                and _canonical_algo in ("xgboost", "catboost")
                and _is_gpu_oom_error(result)):
            logger.warning("  GPU OOM for %s, retrying with CPU...", config_id)
            from Utils.algorithm_registry import set_device
            _old_device = get_device()
            set_device("cpu")
            try:
                model_cpu = instantiate_model(algo_name, hyperparams, is_classification, n_features=X.shape[1])
            finally:
                set_device(_old_device)
            if model_cpu is not None:
                result = evaluate_model(model_cpu, X, y, is_classification, seeds=seeds, test_size=test_size)
                result["gpu_oom_fallback"] = True
        elif result.get("status") == "failed":
            for err in result.get("errors", []):
                logger.warning("  %s %s", config_id, err[:200])

        result["config_id"] = config_id
        result["algorithm"] = algo_name
        return config_id, result

    except Exception as e:
        return config_id, {"status": "failed", "config_id": config_id, "error": str(e)[:300]}
