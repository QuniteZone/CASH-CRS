"""
评估指标计算 - 分类与回归指标及损失转换逻辑。
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Callable, Optional

import numpy as np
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


# ──────────────────────────────────────────────
#  评估指标注册表
# ──────────────────────────────────────────────

class MetricType(str, enum.Enum):
    # ── 分类指标 ──
    ROC_AUC = "roc_auc"
    F1 = "f1"
    ACCURACY = "accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    LOG_LOSS = "log_loss"
    # ── 回归指标 ──
    MSE = "mse"
    RMSE = "rmse"
    MAE = "mae"
    R2 = "r2"


@dataclasses.dataclass
class MetricInfo:
    """描述一个指标：如何计算以及如何转换为损失值。"""
    name: str
    fn: Callable
    higher_is_better: bool
    requires_proba: bool = False  # 是否需要概率预测

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray,
                     y_proba: Optional[np.ndarray] = None) -> float:
        """计算该指标的最小化损失。

        对于"越高越好"的指标（accuracy、f1、r2 等），
        loss = 1 - metric_value（分类）或 -metric_value（回归 R2）。
        对于"越低越好"的指标（log_loss、mse 等），
        loss = metric_value 直接使用。
        """
        # ── 需要概率的指标 ──
        if self.name == "log_loss":
            if y_proba is not None:
                return float(self.fn(y_true, y_proba))
            return float("inf")
        if self.name == "roc_auc":
            if y_proba is not None:
                n_classes = len(np.unique(y_true))
                if n_classes > 2:
                    val = float(roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro'))
                else:
                    val = float(self.fn(y_true, y_proba))
                return 1.0 - val
            return 1.0  # loss=1.0 when probabilities unavailable

        # ── 基于预测值的指标 ──
        val = float(self.fn(y_true, y_pred))

        if self.higher_is_better:
            return 1.0 - val  # accuracy, f1, recall, precision, r2
        else:
            return val  # log_loss, mse, rmse, mae


# 分类指标
_CLASSIFICATION_METRICS: dict[str, MetricInfo] = {
    "roc_auc": MetricInfo("roc_auc", roc_auc_score, higher_is_better=True, requires_proba=True),
    "f1": MetricInfo("f1", f1_score, higher_is_better=True),
    "accuracy": MetricInfo("accuracy", accuracy_score, higher_is_better=True),
    "precision": MetricInfo("precision", precision_score, higher_is_better=True),
    "recall": MetricInfo("recall", recall_score, higher_is_better=True),
    "log_loss": MetricInfo("log_loss", log_loss, higher_is_better=False, requires_proba=True),
}

# 回归指标
_REGRESSION_METRICS: dict[str, MetricInfo] = {
    "mse": MetricInfo("mse", mean_squared_error, higher_is_better=False),
    "rmse": MetricInfo("rmse", lambda y, p: float(np.sqrt(mean_squared_error(y, p))),
                       higher_is_better=False),
    "mae": MetricInfo("mae", mean_absolute_error, higher_is_better=False),
    "r2": MetricInfo("r2", r2_score, higher_is_better=True),
}

# 合并注册表（所有指标）
_METRICS: dict[str, MetricInfo] = {}
_METRICS.update(_CLASSIFICATION_METRICS)
_METRICS.update(_REGRESSION_METRICS)


def get_metric(name: str) -> MetricInfo:
    """根据名称查找评估指标。"""
    if name not in _METRICS:
        raise ValueError(
            f"Unknown metric '{name}'. "
            f"Available classification: {list(_CLASSIFICATION_METRICS.keys())} | "
            f"Available regression: {list(_REGRESSION_METRICS.keys())}"
        )
    return _METRICS[name]


def get_metrics_for_task(task_type: str) -> list[str]:
    """返回指定任务类型可用的指标列表。"""
    if task_type == "classification":
        return list(_CLASSIFICATION_METRICS.keys())
    elif task_type == "regression":
        return list(_REGRESSION_METRICS.keys())
    return list(_METRICS.keys())


def all_metric_names() -> list[str]:
    return list(_METRICS.keys())
