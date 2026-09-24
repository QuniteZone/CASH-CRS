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


def preprocess_for_model(
    choice: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    model_params: dict[str, Any],
    y_train: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    task_type: str = "classification",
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

    返回
    -------
    tuple[np.ndarray, np.ndarray, dict, Optional[np.ndarray], Optional[np.ndarray]]
        预处理后的 (X_train, X_test, model_params, y_train, y_test)。
    """
    del task_type  # 保留参数以备未来扩展，目前暂未使用

    # ══════════════════════════════════════════
    #  数据预处理
    # ══════════════════════════════════════════

    # ── 朴素贝叶斯：要求非负输入 ──
    if choice in ("multinomial_nb", "bernoulli_nb"):
        X_min = X_train.min()
        if X_min < 0:
            shift = -X_min
            log.info(
                "%s requires non-negative input — shifting X by %.4f",
                choice, shift,
            )
            X_train = X_train + shift
            X_test = X_test + shift

    # ── 对特征尺度敏感的模型：标准化 ──
    if choice in (
        "libsvm_svc",
        "liblinear_svc",
        "sgd",
        "mlp",
        "k_nearest_neighbors",
        "passive_aggressive",
    ):
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    # ══════════════════════════════════════════
    #  参数修正
    # ══════════════════════════════════════════

    # ── KNN：n_neighbors 不能 >= 总样本数 ──
    if choice == "k_nearest_neighbors" and "n_neighbors" in model_params:
        n_neighbors = int(model_params["n_neighbors"])
        if n_neighbors >= X_train.shape[0]:
            corrected = max(1, X_train.shape[0] - 1)
            log.info(
                "k_nearest_neighbors: n_neighbors=%d capped to %d (n_samples=%d)",
                n_neighbors, corrected, X_train.shape[0],
            )
            model_params["n_neighbors"] = corrected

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
    try:
        enable_numpy_reproduce(run_job.seed)

        # ── 解析配置 ──
        choice = run_job.config.get("__choice__", "random_forest")
        model_params = _extract_model_params(run_job.config, choice)

        log.info(
            "Training %-25s | X_train=%s | seed=%d | task=%s",
            choice, run_job.X_train.shape, run_job.seed, run_job.task_type,
        )

        # ── 算法前置适配（数据 + 参数）──
        X_train, X_test, model_params, y_train, y_test = preprocess_for_model(
            choice,
            run_job.X_train, run_job.X_test,
            model_params,
            run_job.y_train, run_job.y_test,
            task_type=run_job.task_type,
        )

        # ── 构建与训练 ──
        _start = time.time()
        n_features = X_train.shape[1]
        n_classes = len(np.unique(y_train)) if run_job.task_type == "classification" else None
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

    except Exception as e:
        log.error("Training failed: %s | choice=%s | seed=%d | task=%s",
                  e, choice, run_job.seed, run_job.task_type)
        log.debug("Model params: %s", model_params)
        traceback.print_exc()
        return RunValue(
            default=float("inf"),
            elapsed_seconds=0.0,
            error_msg=traceback.format_exc(),
            status="CRASHED",
        )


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
    n_classes = len(np.unique(y_test))
    avg = "macro" if n_classes > 2 else "binary"
    _f1 = f1_score(y_test, y_pred, average=avg)
    _precision = precision_score(y_test, y_pred, average=avg)
    _recall = recall_score(y_test, y_pred, average=avg)
    _accuracy = accuracy_score(y_test, y_pred)

    # 概率依赖的指标（可能不可用，如 SGD with hinge loss）
    _roc_auc = 0.0
    _log_loss_val = float("inf")
    if y_proba is not None:
        try:
            if n_classes > 2:
                _roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
            else:
                _roc_auc = roc_auc_score(y_test, y_proba)
            _log_loss_val = log_loss(y_test, y_proba)
        except Exception:
            log.warning("Probability-based metrics failed, falling back", exc_info=True)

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


def _safe_predict_proba(
    model, X: np.ndarray,
) -> Optional[np.ndarray]:
    """获取概率预测，失败时优雅降级。

    返回 ``None`` 表示无法获取有效概率，由调用方处理。
    """
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            return proba[:, 1] if proba.shape[1] == 2 else proba
        except Exception:
            log.warning("predict_proba failed, falling back to decision_function", exc_info=True)
    if hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(X)
            # 用 scores.ndim 判断分类模式（避免 y_pred 不完整导致分支错误）
            # ndim==1 → 二分类（单条边界）→ sigmoid
            # ndim==2 → 多分类 OVR（每条类别一条边界）→ softmax
            if scores.ndim == 1:
                # 二分类：与上面的 predict_proba 分支保持同一约定（1-D 正类概率），
                # 否则下游 roc_auc_score / log_loss 会因 (n, 2) 报错。
                return 1.0 / (1.0 + np.exp(-scores))
            else:
                exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
                proba = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
                if np.all(np.isfinite(proba)):
                    return proba
        except Exception:
            log.warning("decision_function also failed, returning None", exc_info=True)
    return None
