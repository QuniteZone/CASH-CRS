"""
核心数据类型 - 定义框架中使用的所有基础数据结构。
"""

from __future__ import annotations

import dataclasses
import typing
from typing import Optional, Union, List, Dict, Any

import numpy as np
from ConfigSpace import Configuration, ConfigurationSpace


# ── Trial 级别类型（HPO ask/tell 协议）──

@dataclasses.dataclass
class TrialInfo:
    """待评估 trial 的信息（'ask' 的结果）。"""
    config: Configuration
    seed: int = 0
    budget: float = 0.0
    instance: Optional[str] = None


@dataclasses.dataclass
class TrialValue:
    """评估 trial 的结果（'tell' 的输入）。"""
    cost: float
    time: float = 0.0
    status: str = "SUCCESS"
    starttime: float = 0.0
    endtime: float = 0.0
    additional_info: Optional[Dict[str, Any]] = None


# ── 实验配置 ──

@dataclasses.dataclass
class ExperimentConfig:
    """单个实验运行的配置。"""

    # ── 数据集 ──
    dataset: str = ""  # 数据集名称
    folds: int = 5  # 折数
    fold_index: int = 0

    # ── 可重复性 ──
    random_state: int = 42  # 随机种子

    # ── 评估指标 ──
    metric: str = "roc_auc"

    # ── 任务类型（auto/None=自动检测）──
    task_type: Optional[str] = "auto"

    # ── HPO 方法 ──
    hpo_method: str = "RS"

    # ── HPO 预算 ──
    max_iterations: int = 50

    # AC versioned assets root (CURRENT) or direct version directory.
    ac_assets_path: Optional[str] = None
    # 允许评估集出现在 AC 资产训练数据中。默认拒绝（提示数据泄漏）；
    # 仅在明确做冒烟测试时开启，此时结果不能当作留出评估分数。
    allow_target_overlap: bool = False

    # ── BO 特定参数 ──
    bo_n_warmup: int = 20 # 预热样本数，初始随机配置数（仅 GP 后端）
    bo_kappa: float = 2.576 # UCB 探索-利用权衡系数

    # ── CSV 加载 ──
    csv_path: Optional[str] = None
    csv_drop_cols: Optional[list[str]] = None
    csv_target_col: Optional[str] = "target"

    # ── 数据划分（外层 dev/test，内层 train/validation）──
    # 默认 0.2 / 0.25 => 最终 60/20/20。
    test_size: float = 0.2
    validation_size: float = 0.25

    # ── 搜索空间裁剪（空/None 表示不限制）──
    search_space_include: Optional[list[str]] = None
    search_space_exclude: Optional[list[str]] = None

    # ── 方法级参数（来自 Config/methods/*.yaml 的 method_options）──
    # 各 HPO 方法按自己的 schema 读取；未知键由工厂忽略。
    method_options: Dict[str, Any] = dataclasses.field(default_factory=dict)

    # ── 其他 ──
    debug: bool = False
    config_file_name: Optional[str] = None

    def get_id(self) -> str:
        """返回当前配置的唯一标识（MD5）。"""
        import hashlib, json
        raw = json.dumps(dataclasses.asdict(self), sort_keys=True, default=str)
        return hashlib.md5(raw.encode()).hexdigest()[:12]



# ── RunJob / RunValue（训练流程）──

@dataclasses.dataclass
class RunJob:
    """单个模型训练任务。"""
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    metric: str
    config: Configuration
    cs: ConfigurationSpace
    seed: int
    exp_config: ExperimentConfig
    task_type: str = "classification"
    # Number of leading transformed columns derived from numeric input columns
    # (see baselines.core.data.feature_layout). MFAP uses it to clip only the
    # numeric feature block; None means "unknown / legacy caller".
    numeric_feature_count: Optional[int] = None

    def __post_init__(self):
        assert self.X_train.shape[0] == self.y_train.shape[0]
        assert self.X_test.shape[0] == self.y_test.shape[0]


@dataclasses.dataclass
class RunValue:
    """单个配置的训练结果。

    ``default`` 始终是**最小化损失**（例如 1 - roc_auc 或 mse），
    因此与 SMAC / BO / HB 兼容。
    """
    default: float           # 需要最小化的损失
    # ── 分类指标 ──
    f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    roc_auc: float = 0.0
    log_loss: float = 0.0
    accuracy: float = 0.0
    # ── 回归指标 ──
    mse: float = 0.0
    rmse: float = 0.0
    mae: float = 0.0
    r2: float = 0.0
    # ── 通用 ──
    elapsed_seconds: float = 0.0
    error_msg: str = ""
    status: str = "SUCCESS"

    def __post_init__(self):
        if self.status != "SUCCESS" or self.error_msg or not np.isfinite(self.default):
            if not self.error_msg:
                self.error_msg = (f"Non-finite objective: {self.default}"
                                  if not np.isfinite(self.default) else "Trial failed")
            self.status = "CRASHED"
            self.default = float("inf")


# ── 步骤 / 计时器 ──

class Steps:
    DATA_PROCESSING = "data_processing"
    OPTIMIZATION = "optimization"


class StopWatch:
    """简单的经过时间跟踪器。"""
    def __init__(self):
        import time
        self._start = time.time()
        self._steps: Dict[str, float] = {}

    def start(self, step: str):
        import time
        self._steps[step] = time.time()

    def stop(self, step: str):
        if step in self._steps:
            import time
            elapsed = time.time() - self._steps[step]
            self._steps[step + "_elapsed"] = elapsed

    def elapsed(self, step: Optional[str] = None) -> float:
        import time
        if step is None:
            return time.time() - self._start
        if step + "_elapsed" in self._steps:
            return self._steps[step + "_elapsed"]
        if step in self._steps:
            return time.time() - self._steps[step]
        return 0.0

    def wall_elapsed(self, step: str) -> float:
        return self.elapsed(step)
