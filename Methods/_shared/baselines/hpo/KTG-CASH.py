"""KTG-CASH：知识地形引导的生成式 CASH。

底本：``Methods/_shared/baselines/hpo/KT-CASH.py``（第一阶段检索推荐队列
原样继承）。与 KT-CASH 的区别只在第二阶段：

* KT-CASH 用离线**规则表**给出单参数动作，LLM 在候选表里选 id；
* KTG-CASH 用离线**地形块**（节点 + 邻域边 + 参数依赖）给 LLM 提供上下文，
  LLM **生成完整候选配置**，确定性代码负责实例化、校验与去重。

预算（``max_iterations = 50``）::

    初始阶段  n_initial = 10   直接评估检索队列的前 10 条（同族≤2、来源尽量不同）
    轮次阶段  n_rounds  = 10   每轮 4 条：第 1 轮 3 同族 + 1 探索；
                               第 2 轮起 2 同族 + 1 跨族 + 1 探索
                               （分类任务把 1 条同族换成粗粒度移动）

失败试次计入预算；LLM 调用失败默认中止（``on_llm_failure: abort``），消融
可设 ``degrade``。单条候选非法时先用同一激活块的地形兜底，绝不随机顶替。

依赖边界
--------
* 只引用 ``baselines.core`` 与 ``baselines.hpo.KT-CASH``（复用第一阶段代码）
  以及 ``baselines.hpo.KTG-CASH`` 包；不引用 ``DATA/Storage``。
* 地形库、``families.yaml``、``intervals.yaml``、族级 JSON 都是数据文件，
  按路径读取；缺失直接报错。
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Optional

from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    NormalFloatHyperparameter,
    NormalIntegerHyperparameter,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.core.historical_config import validate_configuration

# 模块名含连字符，不能用 import 语句，只能按名字动态导入。
KTCASH = import_module("baselines.hpo.KT-CASH").KTCASH

ROOT = Path(__file__).resolve().parents[4]

_KTG_MODULES = ("schema", "landscape", "prompt", "generate", "instantiate",
                "taskledger")


def _path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def _json_safe(value):
    import numpy as np

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    return value


def _positive(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass
class KTGCASH(KTCASH):
    """KT-CASH 的检索第一阶段 + 地形引导生成第二阶段。"""

    # ── 地形与生成设置（全部可选，缺省读 YAML）──
    landscape_db_path: object = None
    families_path: object = None
    intervals_path: object = None
    family_prior_path: object = None
    family_dependence_path: object = None
    shrinkage_lambda: Optional[float] = None
    on_llm_failure: Optional[str] = None
    repair_attempts: Optional[int] = None
    composite_k: Optional[int] = None
    n_candidates_per_round: Optional[int] = None
    # ── 第二阶段策略（v2 队列阶梯）──
    policy: Optional[str] = None
    n_queue_per_round: Optional[int] = None
    n_perturb_per_round: Optional[int] = None
    n_terrain_per_round: Optional[int] = None
    perturb_scale: Optional[float] = None
    queue_limit: Optional[int] = None
    edge_first: Optional[bool] = None
    scale_first: Optional[bool] = None
    enable_recombine: Optional[bool] = None
    # ── 第二阶段策略（v4：覆盖收敛 + 联合算子深挖）──
    coverage_evals: Optional[int] = None
    coverage_family_cap: Optional[int] = None
    exploit_families: Optional[int] = None
    enable_joint: Optional[bool] = None
    joint_after_scale: Optional[bool] = None
    joint_order: Optional[str] = None
    # ── v5：全族覆盖（方案 1）──
    # 打开后，覆盖阶段不再只在**检索队列里出现过的族**之间轮转，而是对任务
    # 全部可用族各给一次入口：队列里有该族的未评估配置就用它（保留检索
    # 证据），没有就用该族的 ConfigSpace 默认配置合成一条。初始 10 条已经
    # 覆盖过的族跳过。依据：回归 16 个数据集上 AMG 平均试到 17.7 个族
    # （最大族占比 29%），P7' 只有 5.9 个族（最大族占比 78%）；P7' 在
    # beijing-pm25 / delays_zurich / parkinsons 上从未试到 AMG 最优的
    # hist_gradient_boosting——族根本没被看到，LLM 再强也提不出来。
    coverage_all_families: Optional[bool] = None
    # ── v5：最终选择去偏（方案 2）──
    # argmin：原口径，直接取验证损失最小的配置（runner 的 (loss, secondary)）。
    # support：在“验证损失落在容差带内”的候选里，选配置数最多的族，再由
    #   runner 在该族内用 (loss, log_loss/mae) 打破平局。用来抑制单点幸运
    #   配置与并列抖动（ova-breast 的 1.5→4.0 名次退步就是并列抖动）。
    selection_rule: Optional[str] = None
    # support 规则的容差带：tol = best + band × (median − best)。
    selection_band: Optional[float] = None
    # ── v5：队列耐心（自适应切分）──
    # 0/None = 关闭，队列按 n_queue_per_round 一直取到预算耗尽（v4.3 行为）。
    # K>0：连续 K 条队列评估都没刷新全局最优，就永久关闭队列，把剩余预算
    # 全部转给局部算子。阈值来自 v4.3@50 的 35 条轨迹回放：
    # 拿到最终最优前连续未刷新数的中位是 8、75% 分位 16、最大 31，
    # 所以 16 是“不误伤深队列数据集”的最小安全值。
    queue_patience: Optional[int] = None
    # ── v6：LLM 自由提议（FREE，AMG 式）──
    # 在深挖阶段插入 ``n_free`` 条“让 LLM 直接写完整配置”的候选：提示词里
    # 给出允许族的完整参数区间、最近 6 次试验的配置+损失、以及若干条历史
    # 数据集配置。与地形策略的区别是**不做块/节点约束**，与 AMG 的区别是
    # 候选族由知识库证据收窄（``free_families``），且不需要枚举全部族。
    # 0 = 关闭。提议失败（解析/构建/校验/重复）时该名额退回确定性算子，
    # 不消耗评估预算，也不用随机配置顶替。
    n_free: Optional[int] = None
    # FREE 只在“已验证最好”的前 k 个族里提议；0 = 全部任务可用族。
    free_families: Optional[int] = None
    # FREE 是否排在深挖算子之前：True = LLM 优先（本臂设计），失败才回退。
    free_first: Optional[bool] = None
    # FREE 的采样温度；与地形策略的 temperature 分开，默认 0.8（AMG 口径）。
    free_temperature: Optional[float] = None
    # ── v5：把“深化哪个族”的决策权交给 LLM ──
    # 关闭时保持 v4 行为（same_family 锚定当前全局最优所在族，跨族只用
    # 一个 sticky 族，LLM 的 family 字段被强制覆写）。打开后：
    #   1. 历史里加入 family_leaderboard（每族 n / best / median / last3）；
    #   2. LLM 用 same_family_choice 指定下一轮深化哪个族，可逐轮切换；
    #   3. 候选的 family 字段不再被覆写，跨族候选可每轮选不同族。
    llm_family_choice: Optional[bool] = None

    # 各族的“训练量放大”参数：(参数名, 倍数, 下限)。只放大计数参数——树数量、
    # 迭代轮数、最大迭代——不改变模型结构或其他超参数。
    _SCALE_PLANS = {
        "random_forest": (("n_estimators", 3.0, 300),),
        "extra_trees": (("n_estimators", 3.0, 300),),
        "gradient_boosting": (("n_estimators", 3.0, 300),),
        "adaboost": (("n_estimators", 3.0, 200),),
        "lightgbm": (("n_estimators", 3.0, 300),),
        "xgboost": (("n_estimators", 3.0, 300),),
        "catboost": (("iterations", 3.0, 300),),
        "mlp": (("max_iter", 4.0, 400),),
        "linear_model": (("max_iter", 3.0, 3000),),
        "liblinear_svc": (("max_iter", 3.0, 3000),),
        "sgd": (("max_iter", 3.0, 3000),),
        "passive_aggressive": (("max_iter", 3.0, 3000),),
        "libsvm_svc": (("max_iter", 3.0, 6000),),
    }

    # v4 联合算子：每次同时改动一组**互相自洽**的参数，表达“低学习率 ×
    # 高容量”这类跨数据集通用的容量先验（AMG 的 LLM 每次给出的正是这种
    # 自洽组合：lr 0.006–0.03 配 2000 次迭代、depth 9、l2 5）。
    #
    # 结构：族 → 算子 → 3 档强度，每档是一串 (参数名, 变换, 数值)。
    #   CAPACITY：树数↑ × 学习率↓（单改其中一项会破坏自洽性）
    #   DEPTH   ：深度/叶子数↑
    #   REG     ：正则化方向（树模型里等价于叶子粒度）
    # 变换只做乘法/加法，并对超参数的 [lower, upper] 裁剪；算不出新值时
    # 该档整档跳过，绝不写入非法值。
    _JOINT_PLANS = {
        "gradient_boosting": {
            "CAPACITY": (
                (("n_estimators", "mul", 2.0), ("learning_rate", "mul", 0.5)),
                (("n_estimators", "mul", 1.5), ("learning_rate", "mul", 0.667)),
                (("n_estimators", "mul", 4.0), ("learning_rate", "mul", 0.25)),
            ),
            "DEPTH": (
                (("max_depth", "add", 1),),
                (("max_depth", "add", 2),),
                (("min_samples_leaf", "mul", 0.5),),
            ),
            "REG": (
                (("min_samples_leaf", "mul", 2.0),),
                (("min_samples_split", "mul", 2.0),),
                (("min_impurity_decrease", "mul", 3.0),),
            ),
        },
        "adaboost": {
            "CAPACITY": (
                (("n_estimators", "mul", 2.0), ("learning_rate", "mul", 0.5)),
                (("n_estimators", "mul", 1.5), ("learning_rate", "mul", 0.667)),
                (("n_estimators", "mul", 4.0), ("learning_rate", "mul", 0.25)),
            ),
            "DEPTH": (
                (("max_depth", "add", 1),),
                (("max_depth", "add", 2),),
            ),
        },
        "lightgbm": {
            "CAPACITY": (
                (("n_estimators", "mul", 2.0), ("learning_rate", "mul", 0.5)),
                (("n_estimators", "mul", 1.5), ("learning_rate", "mul", 0.667)),
                (("n_estimators", "mul", 4.0), ("learning_rate", "mul", 0.25)),
            ),
            # LightGBM 的 max_depth=-1 表示不限深，改深度没有意义；用叶子
            # 数表达“更深”。
            "DEPTH": (
                (("num_leaves", "mul", 2.0),),
                (("num_leaves", "mul", 1.5),),
                (("num_leaves", "mul", 4.0),),
            ),
            "REG": (
                (("min_child_samples", "mul", 0.5),),
                (("min_child_samples", "mul", 2.0),),
                (("reg_lambda", "mul", 3.0),),
            ),
        },
        "xgboost": {
            "CAPACITY": (
                (("n_estimators", "mul", 2.0), ("learning_rate", "mul", 0.5)),
                (("n_estimators", "mul", 1.5), ("learning_rate", "mul", 0.667)),
                (("n_estimators", "mul", 4.0), ("learning_rate", "mul", 0.25)),
            ),
            "DEPTH": (
                (("max_depth", "add", 1),),
                (("max_depth", "add", 2),),
                (("min_child_weight", "mul", 0.5),),
            ),
            "REG": (
                (("reg_lambda", "mul", 3.0),),
                (("reg_lambda", "mul", 0.333),),
                (("reg_alpha", "mul", 3.0),),
            ),
        },
        "catboost": {
            "CAPACITY": (
                (("iterations", "mul", 2.0), ("learning_rate", "mul", 0.5)),
                (("iterations", "mul", 1.5), ("learning_rate", "mul", 0.667)),
                (("iterations", "mul", 4.0), ("learning_rate", "mul", 0.25)),
            ),
            "DEPTH": (
                (("depth", "add", 1),),
                (("depth", "add", 2),),
                (("depth", "add", -1),),
            ),
            "REG": (
                (("l2_leaf_reg", "mul", 3.0),),
                (("l2_leaf_reg", "mul", 0.333),),
                (("l2_leaf_reg", "mul", 10.0),),
            ),
        },
        "hist_gradient_boosting": {
            "CAPACITY": (
                (("max_iter", "mul", 2.0), ("learning_rate", "mul", 0.5)),
                (("max_iter", "mul", 1.5), ("learning_rate", "mul", 0.667)),
                (("max_iter", "mul", 4.0), ("learning_rate", "mul", 0.25)),
            ),
            "DEPTH": (
                (("max_leaf_nodes", "mul", 2.0),),
                (("max_leaf_nodes", "mul", 1.5),),
                (("max_leaf_nodes", "mul", 4.0),),
            ),
            "REG": (
                (("min_samples_leaf", "mul", 0.5),),
                (("min_samples_leaf", "mul", 2.0),),
                (("l2_regularization", "mul", 3.0),),
            ),
        },
        "random_forest": {
            # bagging 没有学习率：容量只由树数与深度决定。
            "CAPACITY": (
                (("n_estimators", "mul", 2.0),),
                (("n_estimators", "mul", 1.5),),
                (("n_estimators", "mul", 4.0),),
            ),
            "DEPTH": (
                (("max_depth", "add", 1),),
                (("max_depth", "add", 2),),
                (("max_depth", "add", 4),),
            ),
            "REG": (
                (("min_samples_leaf", "mul", 0.5),),
                (("min_samples_split", "mul", 0.5),),
                (("min_samples_leaf", "mul", 2.0),),
            ),
        },
        "extra_trees": {
            "CAPACITY": (
                (("n_estimators", "mul", 2.0),),
                (("n_estimators", "mul", 1.5),),
                (("n_estimators", "mul", 4.0),),
            ),
            "DEPTH": (
                (("max_depth", "add", 1),),
                (("max_depth", "add", 2),),
                (("max_depth", "add", 4),),
            ),
            "REG": (
                (("min_samples_leaf", "mul", 0.5),),
                (("min_samples_split", "mul", 0.5),),
                (("min_samples_leaf", "mul", 2.0),),
            ),
        },
        "mlp": {
            "CAPACITY": (
                (("num_nodes_per_layer", "mul", 2.0), ("max_iter", "mul", 2.0)),
                (("num_nodes_per_layer", "mul", 1.5), ("max_iter", "mul", 2.0)),
                (("num_nodes_per_layer", "mul", 4.0), ("max_iter", "mul", 2.0)),
            ),
            "REG": (
                (("alpha", "mul", 3.0),),
                (("alpha", "mul", 0.333),),
                (("num_nodes_per_layer", "mul", 0.5),),
            ),
        },
    }

    _JOINT_ORDER = ("CAPACITY", "DEPTH", "REG")
    _EXPLOIT_ACTIONS = frozenset({"CAPACITY", "DEPTH", "REG", "SCALE",
                                  "PERTURB", "RECOMBINE", "EDGE"})

    # ── 运行期状态 ──
    _ladder_queue_pos: int = field(default=0, init=False, repr=False)
    _perturb_counter: int = field(default=0, init=False, repr=False)
    _perturb_exhausted: set = field(default_factory=set, init=False, repr=False)
    _perturb_base_slot: object = field(default=None, init=False, repr=False)
    _recombine_tried: set = field(default_factory=set, init=False, repr=False)
    _edge_tried: set = field(default_factory=set, init=False, repr=False)
    _scale_tried: set = field(default_factory=set, init=False, repr=False)
    _joint_tried: set = field(default_factory=set, init=False, repr=False)
    _coverage_served: int = field(default=0, init=False, repr=False)
    _coverage_order: list = field(default_factory=list, init=False, repr=False)
    # v5 覆盖计划：每项 {"kind": "queue", "index": i} 或
    # {"kind": "family", "family": f}。_coverage_order 只保留其中的队列下标，
    # 以维持 v4 的审计口径。
    _coverage_plan: list = field(default_factory=list, init=False, repr=False)
    _coverage_pos: int = field(default=0, init=False, repr=False)
    _ladder_stats: dict = field(default_factory=dict, init=False, repr=False)
    # v5 队列耐心：连续多少条队列评估没刷新全局最优，以及队列是否已关闭。
    _queue_stale: int = field(default=0, init=False, repr=False)
    _queue_closed: bool = field(default=False, init=False, repr=False)
    _local_improved: bool = field(default=False, init=False, repr=False)
    # v6 FREE：已经发起过多少次自由提议（成功与否都计数，避免重复烧 API），
    # 以及每次提议的结果（accepted/rejected/invalid_config/duplicate/error）。
    _free_served: int = field(default=0, init=False, repr=False)
    _free_log: list = field(default_factory=list, init=False, repr=False)
    _landscape: object = field(default=None, init=False, repr=False)
    _task_ledger: object = field(default=None, init=False, repr=False)
    _initial_indices: list = field(default_factory=list, init=False, repr=False)
    _queue_sources: list = field(default_factory=list, init=False, repr=False)
    _ranked_sources: dict = field(default_factory=dict, init=False, repr=False)
    _lineage_by_slot: dict = field(default_factory=dict, init=False, repr=False)
    _activated_by_id: dict = field(default_factory=dict, init=False, repr=False)
    _activation_log: list = field(default_factory=list, init=False, repr=False)
    _pre_specified_family: Optional[str] = field(default=None, init=False, repr=False)
    _next_same_family: Optional[str] = field(default=None, init=False, repr=False)
    _last_same_family: Optional[str] = field(default=None, init=False, repr=False)
    _same_family_streak: int = field(default=0, init=False, repr=False)
    _family_choice_misses: int = field(default=0, init=False, repr=False)
    _current_activated: dict = field(default_factory=dict, init=False, repr=False)
    _stage2_audit: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        for name in ("shrinkage_lambda",):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))
                                      or not math.isfinite(float(value))
                                      or float(value) < 0):
                raise ValueError(f"{name} must be a non-negative finite number")
        if self.on_llm_failure is not None:
            if str(self.on_llm_failure).lower() not in {"abort", "degrade"}:
                raise ValueError("on_llm_failure must be 'abort' or 'degrade'")
        if self.repair_attempts is not None and (
                isinstance(self.repair_attempts, bool)
                or not isinstance(self.repair_attempts, int)
                or self.repair_attempts < 0):
            raise ValueError("repair_attempts must be a non-negative integer")
        if self.composite_k is not None:
            _positive("composite_k", self.composite_k)
        if self.policy is not None and str(self.policy).strip().lower() not in {
                "terrain", "queue_ladder"}:
            raise ValueError("policy must be 'terrain' or 'queue_ladder'")
        for name in ("n_queue_per_round", "n_perturb_per_round",
                     "n_terrain_per_round"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, int)
                                      or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("coverage_evals", "coverage_family_cap", "exploit_families"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, int)
                                      or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        if self.queue_limit is not None:
            _positive("queue_limit", self.queue_limit)
        if self.perturb_scale is not None:
            value = float(self.perturb_scale)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("perturb_scale must be a positive finite number")
        for name in ("landscape_db_path", "families_path", "intervals_path",
                     "family_prior_path", "family_dependence_path"):
            value = getattr(self, name)
            if value is not None and (
                    not isinstance(value, (str, Path)) or not str(value)):
                raise ValueError(f"{name} must be a nonempty path")

    # ══════════════════════════════════════════════════════════════════
    #  第二阶段设置
    # ══════════════════════════════════════════════════════════════════
    def _stage2_settings(self):
        raw = dict((self._resolved_config or {}).get("second_stage") or {})
        if not isinstance(raw, Mapping):
            raise ValueError("second_stage must be a mapping")

        def pick(attr, key, default):
            value = getattr(self, attr)
            return raw.get(key, default) if value is None else value

        budget = int(getattr(self.exp_config, "max_iterations", 50) or 50)
        n_initial = max(0, min(int(pick("n_initial", "n_initial", 10)), budget))

        policy = str(pick("policy", "policy", "terrain")).strip().lower()
        if policy not in {"terrain", "queue_ladder"}:
            raise ValueError("policy must be 'terrain' or 'queue_ladder'")
        if policy == "queue_ladder":
            n_queue = int(pick("n_queue_per_round", "n_queue_per_round", 4))
            n_perturb = int(pick("n_perturb_per_round", "n_perturb_per_round", 1))
            n_terrain = int(pick("n_terrain_per_round", "n_terrain_per_round", 0))
            for name, value in (("n_queue_per_round", n_queue),
                                ("n_perturb_per_round", n_perturb),
                                ("n_terrain_per_round", n_terrain)):
                if value < 0:
                    raise ValueError(f"{name} must be non-negative")
            if n_queue + n_perturb + n_terrain <= 0:
                raise ValueError(
                    "queue_ladder 策略至少需要一个每轮名额")
            default_round = n_queue + n_perturb + n_terrain
        else:
            n_queue = n_perturb = n_terrain = 0
            default_round = 4
        n_candidates = int(pick("n_candidates_per_round",
                                "n_candidates_per_round", default_round))
        if n_candidates <= 0:
            raise ValueError("n_candidates_per_round must be positive")

        on_failure = str(pick("on_llm_failure", "on_llm_failure", "abort")).lower()
        if on_failure not in {"abort", "degrade"}:
            raise ValueError("on_llm_failure must be 'abort' or 'degrade'")
        model = pick("llm_model", "llm_model", None)
        temperature = float(pick("temperature", "temperature", 0.2))
        max_tokens = int(pick("max_tokens", "max_tokens", 4096))
        llm_seed = self.llm_seed if self.llm_seed is not None else raw.get("llm_seed")
        require_llm = bool(pick("require_llm", "require_llm", True))
        save_prompt = bool(pick("save_prompt", "save_prompt", True))
        prompt_dir = pick("prompt_dir", "prompt_dir", None)
        repair_attempts = int(pick("repair_attempts", "repair_attempts", 1))

        landscape_db = _path(pick(
            "landscape_db_path", "landscape_db_path",
            "DATA/Knowledge/ktg_cash/v1/blocks.holdout.db"))
        families = _path(pick(
            "families_path", "families_path",
            "DATA/Knowledge/ktg_cash/families.yaml"))
        intervals = _path(pick(
            "intervals_path", "intervals_path",
            "DATA/Knowledge/ktg_cash/intervals.yaml"))
        prior = _path(pick(
            "family_prior_path", "family_prior_path",
            "DATA/Knowledge/ktg_cash/v1/family_prior.json"))
        dependence = _path(pick(
            "family_dependence_path", "family_dependence_path",
            "DATA/Knowledge/ktg_cash/v1/family_dependence.json"))
        queue_limit = pick("queue_limit", "queue_limit", None)
        queue_limit = None if queue_limit is None else int(queue_limit)
        # 局部搜索的算子优先级：地形边优先（知识引导）还是随机扰动优先。
        # 只有 queue_ladder 策略会用到；消融时可在 YAML/--set 里关闭。
        edge_first = bool(pick("edge_first", "edge_first", False))
        # 树数量放大：bagging 族（RF/ET）把 n_estimators 放大到 ≥300 只会
        # 降低方差，内层验证单调不增，测试集也几乎不会变差，是低风险的
        # 局部改进方向。
        scale_first = bool(pick("scale_first", "scale_first", True))
        # 单点重组：从同族前 5 名“借”一个参数值。v2 的 35 数据集上它被
        # 选为最优 4 次、其中 3 次测试集变差（cpu_act −3.85%、houses_537
        # −1.10%、beijing −0.24%），方差明显高于“训练量放大”。默认关闭，
        # 保留作消融（第二字段名沿用旧诊断键）。
        enable_recombine = bool(pick("enable_recombine", "enable_recombine", False))
        # ── v4：预算形状 ──
        # coverage_evals：初始 10 条之后还要做多少次**队列覆盖**。0 表示
        #   沿用 v3 行为（每轮 4 条队列直到队列耗尽）。
        # coverage_family_cap：覆盖阶段每个算法族最多评估多少条（含初始
        #   10 条）。0 表示不限制。
        # exploit_families：深挖阶段只在“验证分最好的 N 个族”之间轮换；
        #   0 表示不限制（等价于只看当前全局最优所在的族）。
        coverage_evals = int(pick("coverage_evals", "coverage_evals", 0))
        coverage_family_cap = int(pick("coverage_family_cap",
                                       "coverage_family_cap", 0))
        exploit_families = int(pick("exploit_families", "exploit_families", 0))
        # coverage_all_families：v5 全族覆盖（方案 1）。覆盖阶段对任务全部
        # 可用族各给一个入口，而不是只在检索队列出现过的族之间轮转。
        coverage_all_families = bool(pick("coverage_all_families",
                                          "coverage_all_families", False))
        if coverage_all_families and coverage_evals <= 0:
            raise ValueError(
                "coverage_all_families 需要同时设置 coverage_evals>0")
        # selection_rule：v5 最终选择去偏（方案 2）。argmin = 原口径；
        # support = 容差带内选“配置数最多的族”，族内再按 loss 挑。
        selection_rule = str(pick("selection_rule", "selection_rule",
                                  "argmin")).strip().lower()
        if selection_rule not in {"argmin", "support"}:
            raise ValueError(
                f"selection_rule 只能是 argmin 或 support，当前 {selection_rule!r}")
        selection_band = float(pick("selection_band", "selection_band", 0.02))
        if not 0.0 <= selection_band <= 1.0:
            raise ValueError("selection_band 必须落在 [0, 1]")
        enable_joint = bool(pick("enable_joint", "enable_joint", False))
        # joint_after_scale：联合算子与“训练量放大”谁先试。默认联合算子优先
        # （v4 口径）；设 true 时先做 v3 已验证有效的训练量放大，只在放大
        # 名额用尽后才试联合算子——这是 v3 的严格超集，用于归因。
        joint_after_scale = bool(pick("joint_after_scale", "joint_after_scale",
                                      False))
        # joint_order：三个联合算子尝试的先后顺序（逗号分隔，如
        # "DEPTH,REG,CAPACITY"）。默认 CAPACITY→DEPTH→REG（v4 口径）。三档
        # 乘法/加法移动互不重叠，改变顺序只改变“每个深挖名额先拿谁试”，
        # 是最小的单变量消融入口。
        joint_order = str(pick("joint_order", "joint_order",
                               "CAPACITY,DEPTH,REG")).replace(" ", "")
        # llm_family_choice：把“本轮深化哪个族”交给 LLM（见字段注释）。
        llm_family_choice = bool(pick("llm_family_choice",
                                      "llm_family_choice", False))
        if llm_family_choice and policy != "terrain":
            raise ValueError(
                "llm_family_choice 只在 policy='terrain' 下生效；"
                "queue_ladder 的族由队列与算子决定")
        # queue_patience：连续 K 条队列没刷新最优就关闭队列（v5 自适应切分）。
        queue_patience = int(pick("queue_patience", "queue_patience", 0) or 0)
        if queue_patience < 0:
            raise ValueError("queue_patience 不能为负（0 表示关闭）")
        if queue_patience and policy != "queue_ladder":
            raise ValueError("queue_patience 只在 policy='queue_ladder' 下生效")
        # n_free：深挖阶段让 LLM 直接写完整配置（v6，AMG 式自由提议）。
        n_free = int(pick("n_free", "n_free", 0) or 0)
        free_families = int(pick("free_families", "free_families", 0) or 0)
        free_first = bool(pick("free_first", "free_first", True))
        free_temperature = float(pick("free_temperature", "free_temperature", 0.8))
        if n_free < 0 or free_families < 0:
            raise ValueError("n_free / free_families 不能为负")
        if n_free and policy != "queue_ladder":
            raise ValueError("n_free 只在 policy='queue_ladder' 下生效")
        if n_free > budget:
            raise ValueError(f"n_free={n_free} 超过总预算 {budget}")
        if not 0.0 <= free_temperature <= 2.0:
            raise ValueError("free_temperature 必须落在 [0, 2]")
        joint_tokens = tuple(token for token in joint_order.split(",") if token)
        if enable_joint and (set(joint_tokens) != {"CAPACITY", "DEPTH", "REG"}
                             or len(joint_tokens) != 3):
            raise ValueError(
                "joint_order 必须恰好包含 CAPACITY/DEPTH/REG 各一次，"
                f"当前为 {joint_order!r}")
        if (coverage_evals or coverage_family_cap or exploit_families) < 0:
            raise ValueError("second_stage 的 v4 预算参数不能为负")
        if coverage_family_cap and not coverage_evals:
            raise ValueError(
                "coverage_family_cap 需要同时设置 coverage_evals>0 才生效")
        if enable_joint and exploit_families <= 0:
            # 联合算子必须配合“收敛到 N 个族”使用，否则等于把 v3 的 8 次
            # 局部名额换成 8 次联合算子，深挖深度没有变化。
            raise ValueError(
                "enable_joint 需要 exploit_families>0（深挖阶段必须有明确的族收敛）")

        return {
            "budget": budget,
            "n_initial": n_initial,
            "policy": policy,
            "n_queue_per_round": n_queue,
            "n_perturb_per_round": n_perturb,
            "n_terrain_per_round": n_terrain,
            "edge_first": edge_first,
            "scale_first": scale_first,
            "enable_recombine": enable_recombine,
            "coverage_evals": coverage_evals,
            "coverage_family_cap": coverage_family_cap,
            "coverage_all_families": coverage_all_families,
            "selection_rule": selection_rule,
            "selection_band": selection_band,
            "exploit_families": exploit_families,
            "enable_joint": enable_joint,
            "joint_after_scale": joint_after_scale,
            "joint_order": joint_tokens,
            "queue_patience": queue_patience,
            "n_free": n_free,
            "free_families": free_families,
            "free_first": free_first,
            "free_temperature": free_temperature,
            "llm_family_choice": llm_family_choice,
            "perturb_scale": float(pick("perturb_scale", "perturb_scale", 0.5)),
            "queue_limit": queue_limit,
            "n_candidates_per_round": n_candidates,
            "n_rounds": int(math.ceil(max(0, budget - n_initial) / n_candidates)),
            "landscape_db_path": landscape_db,
            "families_path": families,
            "intervals_path": intervals,
            "family_prior_path": prior,
            "family_dependence_path": dependence,
            "shrinkage_lambda": float(pick("shrinkage_lambda", "shrinkage_lambda", 3.0)),
            "composite_k": int(pick("composite_k", "composite_k", 3)),
            "on_llm_failure": on_failure,
            "repair_attempts": repair_attempts,
            "llm_model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "llm_seed": llm_seed,
            "require_llm": require_llm,
            "save_prompt": save_prompt,
            "prompt_dir": prompt_dir,
        }

    @staticmethod
    def _stage2_modules():
        return {name: import_module(f"baselines.hpo.KTG-CASH.{name}")
                for name in _KTG_MODULES}

    # ══════════════════════════════════════════════════════════════════
    #  初始化
    # ══════════════════════════════════════════════════════════════════
    def _ensure_stage2(self):
        if self._stage2_ready:
            return
        settings = self._stage2_settings()
        modules = self._stage2_modules()

        landscape_module = modules["landscape"]
        self._landscape = landscape_module.Landscape.load(
            self.exp_config.task_type,
            db_path=settings["landscape_db_path"],
            families_path=settings["families_path"],
            intervals_path=settings["intervals_path"],
            prior_path=settings["family_prior_path"],
            dependence_path=settings["family_dependence_path"],
        )
        self._landscape.composite_k = settings["composite_k"]
        self._task_ledger = modules["taskledger"].TaskLedger(
            shrinkage=settings["shrinkage_lambda"])

        llm_diagnostics = modules["generate"].configure(
            model=settings["llm_model"],
            temperature=settings["temperature"],
            max_tokens=settings["max_tokens"],
            repair_attempts=settings["repair_attempts"],
            save_prompt=settings["save_prompt"],
            prompt_dir=settings["prompt_dir"],
        )
        needs_llm = (settings["policy"] != "queue_ladder"
                     or settings["n_terrain_per_round"] > 0
                     or int(settings.get("n_free") or 0) > 0)
        if settings["require_llm"] and needs_llm and not llm_diagnostics.get("api_key_set"):
            raise RuntimeError(
                "KTG-CASH 配置为 require_llm=true，但没有找到 LLM API key；"
                "可用环境变量: " + ", ".join(llm_diagnostics.get("candidates") or []))

        # 队列来源：recommended_configs 的 queue_index 与 _queue 一一对应。
        entries = (self.recommendation or {}).get("recommended_configs") or []
        source_by_index = {}
        for entry in entries:
            try:
                source_by_index[int(entry.get("queue_index"))] = entry.get("dataset_name")
            except (TypeError, ValueError):
                continue
        self._queue_sources = [source_by_index.get(index)
                               for index in range(len(self._queue))]
        self._ranked_sources = {}
        for rank, entry in enumerate(
                (self.recommendation or {}).get("selected_datasets") or []):
            name = entry.get("name")
            if name:
                self._ranked_sources[str(name)] = (rank, float(entry.get("s_sim") or 0.0))

        self._initial_indices = self._select_initial(settings["n_initial"])
        if int(settings.get("coverage_evals") or 0) > 0:
            self._coverage_plan = self._build_coverage_plan(
                int(settings["coverage_evals"]),
                int(settings.get("coverage_family_cap") or 0),
                bool(settings.get("coverage_all_families")))
            self._coverage_order = [item["index"]
                                    for item in self._coverage_plan
                                    if item.get("kind") == "queue"]
        self._stage2_options = settings
        self._stage2_audit = {
            "stage": "knowledge_terrain_guided_cash",
            "status": "active",
            "policy": settings["policy"],
            "round_plan": {
                "queue": settings["n_queue_per_round"],
                "perturb": settings["n_perturb_per_round"],
                "terrain": settings["n_terrain_per_round"],
            },
            "perturb_scale": settings["perturb_scale"],
            "scale_first": settings["scale_first"],
            "edge_first": settings["edge_first"],
            "enable_recombine": settings["enable_recombine"],
            "coverage_evals": settings["coverage_evals"],
            "coverage_family_cap": settings["coverage_family_cap"],
            "exploit_families": settings["exploit_families"],
            "enable_joint": settings["enable_joint"],
            "joint_after_scale": settings["joint_after_scale"],
            "joint_order": list(settings["joint_order"]),
            "queue_patience": settings.get("queue_patience", 0),
            "n_free": settings.get("n_free", 0),
            "free_families": settings.get("free_families", 0),
            "free_first": settings.get("free_first", True),
            "free_temperature": settings.get("free_temperature", 0.8),
            "queue_limit": settings["queue_limit"],
            "budget": settings["budget"],
            "n_initial": settings["n_initial"],
            "n_rounds": settings["n_rounds"],
            "n_candidates_per_round": settings["n_candidates_per_round"],
            "budget_split": {
                "initial": settings["n_initial"],
                "coverage": settings["coverage_evals"],
                "exploit": max(0, settings["budget"] - settings["n_initial"]
                               - settings["coverage_evals"]),
            },
            "landscape": {
                "db": str(settings["landscape_db_path"]),
                "families": str(settings["families_path"]),
                "intervals": str(settings["intervals_path"]),
                "manifest": self._landscape.meta,
                "n_families": len(self._landscape.families),
                "n_prior_rows": len(self._landscape.family_prior),
                "n_dependence_rows": len(self._landscape.dependence),
            },
            "initial_selection": {
                "n_requested": settings["n_initial"],
                "n_selected": len(self._initial_indices),
                "queue_indices": self._initial_indices,
                "families": [self._family(self._queue[index])
                             for index in self._initial_indices],
                "sources": [self._queue_sources[index]
                            for index in self._initial_indices],
            },
            "coverage_plan": {
                "n_slots": len(self._coverage_plan),
                "queue_indices": list(self._coverage_order),
                "families": [self._plan_family(item)
                             for item in self._coverage_plan],
                "synthesized": [item["family"] for item in self._coverage_plan
                                if item.get("kind") == "family"],
                "all_families": bool(settings.get("coverage_all_families")),
                "n_task_families": len(self._configspace_families()),
            },
            "shrinkage_lambda": settings["shrinkage_lambda"],
            "composite_k": settings["composite_k"],
            "on_llm_failure": settings["on_llm_failure"],
            "llm": llm_diagnostics,
            "note": ("terrain：检索队列只提供初始 10 条，其余预算由地形块上下文 + "
                     "LLM 生成；queue_ladder：初始 10 条之后按队列顺序续取全部"
                     "未评估配置，再用局部扰动/重组在历史最优上做单参数搜索。"),
        }
        self._stage2_ready = True
        self._update_stage2_diagnostics()

    def _select_initial(self, count: int) -> list[int]:
        """初始 10 条：同族≤2、来源尽量不同，并列按 queue_index 升序。"""
        chosen: list[int] = []
        if count <= 0:
            return chosen
        # 逐级放宽：先追求族与来源都不同，凑不满再放宽族上限，最后不限。
        passes = ({"family": 2, "source": 1}, {"family": 2, "source": 2},
                  {"family": 3, "source": 2}, {"family": 4, "source": 3},
                  {"family": 99, "source": 99})
        for caps in passes:
            family_count: Counter = Counter()
            source_count: Counter = Counter()
            for index in chosen:
                family_count[self._family(self._queue[index])] += 1
                source_count[self._queue_sources[index]] += 1
            for index, config in enumerate(self._queue):
                if len(chosen) >= count:
                    return chosen
                if index in chosen:
                    continue
                family = self._family(config)
                source = self._queue_sources[index]
                if family_count[family] >= caps["family"]:
                    continue
                if source is not None and source_count[source] >= caps["source"]:
                    continue
                chosen.append(index)
                family_count[family] += 1
                if source is not None:
                    source_count[source] += 1
        return sorted(chosen[:count])

    # ══════════════════════════════════════════════════════════════════
    #  队列填充
    # ══════════════════════════════════════════════════════════════════
    def _fill_pending(self):
        options = self._stage2_options
        if not self._pending and self._served < int(options["n_initial"]):
            while (self._served + len(self._pending) < int(options["n_initial"])
                   and self._queue_cursor < len(self._initial_indices)):
                index = self._initial_indices[self._queue_cursor]
                self._queue_cursor += 1
                config = self._queue[index]
                fingerprint = self._fingerprint(config)
                if fingerprint in self._evaluated:
                    continue
                family = self._family(config)
                source = self._queue_sources[index]
                lineage = None
                if source and self._landscape.has_block(source, family):
                    lineage = f"{source}|{family}"
                candidate = self._make_candidate(
                    "INITIAL", family, config,
                    note=f"CRS 推荐队列 #{index}（来源 {source}）")
                candidate["source_dataset"] = source
                candidate["lineage_block"] = lineage
                candidate["lineage_family"] = family
                self._pending.append(candidate)

        remaining = int(self.exp_config.max_iterations) - self._served
        if remaining <= 0:
            return
        if not self._pending:
            self._start_round(min(int(options["n_candidates_per_round"]), remaining))
        while self._pending and len(self._pending) > remaining:
            self._pending.pop()
        if self._pending:
            return

        # 逻辑上到不了这里：_start_round 内部已有地形兜底。保留最后一道
        # 随机补位，保证预算与其它方法一致；审计会记录 fallback_reason。
        used = set(self._evaluated) | {item["fingerprint"] for item in self._pending}
        while len(self._pending) < min(remaining,
                                       int(options["n_candidates_per_round"])):
            try:
                config = dict(self.cs.sample_configuration())
            except Exception:  # noqa: BLE001
                break
            fingerprint = self._fingerprint(config)
            if fingerprint in used:
                continue
            used.add(fingerprint)
            candidate = self._make_candidate(
                "EXPLORE", self._family(config), config,
                note="generate 完全失败后的随机补位")
            candidate["fallback_reason"] = "random_budget_fill"
            self._pending.append(candidate)

    # ══════════════════════════════════════════════════════════════════
    #  一轮生成
    # ══════════════════════════════════════════════════════════════════
    def _current_reference(self):
        best = self._best
        if best.get("config") is not None:
            return best
        return self._reference_candidate()

    def _activate_family(self, family: str) -> dict:
        candidates = []
        seen = set()
        for index, config in enumerate(self._queue):
            if self._family(config) != family:
                continue
            source = self._queue_sources[index]
            if not source or source in seen:
                continue
            seen.add(source)
            rank, sim = self._ranked_sources.get(source, (10_000 + index, 0.0))
            candidates.append((source, rank, sim))
        for name, (rank, sim) in self._ranked_sources.items():
            if name not in seen:
                candidates.append((name, rank, sim))
        main_dataset = None
        reference = self._current_reference()
        if reference and reference.get("slot") is not None:
            lineage = self._lineage_by_slot.get(reference["slot"])
            if lineage and lineage.endswith(f"|{family}"):
                main_dataset = lineage.rsplit("|", 1)[0]
        activated = self._landscape.activate(
            family, candidates, main_dataset=main_dataset)
        self._activated_by_id[activated["landscape_id"]] = activated
        if not any(entry.get("landscape_id") == activated["landscape_id"]
                   for entry in self._activation_log):
            self._activation_log.append({
                "family": family,
                "landscape_id": activated["landscape_id"],
                "composite": activated.get("composite"),
                "prior_only": activated.get("prior_only"),
                "main_dataset": activated.get("main_dataset"),
                "sources": activated.get("sources"),
                "forced_by_lineage": bool(main_dataset),
            })
        return activated

    def _block_context(self, activated: dict, role: str,
                       current_config: Optional[Mapping[str, Any]] = None) -> dict:
        view = self._task_ledger.annotate(activated)
        family = view["family"]
        current_key = None
        if current_config is not None:
            current_key = self._landscape.combo_from_config(view, current_config)
        key, distance = self._landscape.nearest_node(view, current_key)
        if key is None:
            return {"landscape_id": view["landscape_id"], "family": family,
                    "role": role, "nodes": {}, "edges": [], "sources": [],
                    "composite": view.get("composite", False),
                    "prior_only": view.get("prior_only", False),
                    "online_updated": view.get("online_updated", False)}
        node = view["nodes"][key]
        # 让 LLM 看到“这个块里哪些节点/编辑已经试过”，否则它会在同一
        # 底座节点上重复同一方向，生成的大半候选都因指纹重复被丢弃。
        tested = self._task_ledger.tested_nodes(view["landscape_id"])
        recent = []
        for entry in reversed(self._served_candidates):
            if entry.get("lineage_block") != view["landscape_id"]:
                continue
            detail = entry.get("detail") or {}
            edits = detail.get("edits") or []
            if not edits:
                continue
            recent.append({
                "slot": entry.get("slot"), "cost": entry.get("cost"),
                "base_node": detail.get("base_node"), "edits": edits[:4],
            })
            if len(recent) >= 6:
                break
        return {
            "landscape_id": view["landscape_id"], "family": family, "role": role,
            "composite": view.get("composite", False),
            "prior_only": view.get("prior_only", False),
            "online_updated": view.get("online_updated", False),
            "sources": (view.get("sources") or [])[:3],
            "nodes": {key: node},
            "edges": view["edges"],
            "current_node": {
                "node": key,
                "combo": node["combo"],
                "n_records": node["n_records"],
                "mean_z": round(float(node["mean_z"]), 4),
                "percentile": node.get("percentile"),
                "online_n": node.get("online_n", 0),
                "online_mode": node.get("online_mode"),
                "distance_to_requested": distance,
            },
            "neighborhood": self._landscape.neighborhood(view, key),
            "untested_nodes": self._landscape.untested_nodes(view, key),
            "dependence": self._landscape.dependence_for(
                family, self._landscape.active_params(family)),
            "current_combo": key,
            "tested_nodes": tested[-12:],
            "recent_edits": recent,
        }

    def _start_round(self, need: int):
        modules = self._stage2_modules()
        schema = modules["schema"]
        options = self._stage2_options
        if str(options.get("policy") or "terrain") == "queue_ladder":
            self._start_round_ladder(need)
            return
        self._round_index += 1
        round_index = self._round_index

        plan = dict(schema.ROUND_PLAN["first" if round_index == 1 else "later"])
        # 名额随剩余预算收窄（正常 50 预算下每轮恰好 4 条）。
        while sum(plan.values()) > need:
            for key in ("cross_family", "same_family", "explore"):
                if plan[key] > 0 and sum(plan.values()) > need:
                    plan[key] -= 1
        expected_modes = {
            "same_family": int(plan["same_family"]),
            "cross_family": int(plan["cross_family"]),
            "explore": int(plan["explore"]),
        }
        classification = str(self.exp_config.task_type) == "classification"

        reference = self._current_reference()
        current_config = dict(reference["config"]) if reference else None
        family_choice = bool(options.get("llm_family_choice"))
        if family_choice:
            same_family = self._choose_same_family(current_config)
            if same_family == self._last_same_family:
                self._same_family_streak += 1
            else:
                self._same_family_streak = 1
                self._last_same_family = same_family
        else:
            same_family = (self._family(current_config) if current_config else None)
            if not same_family or not self._landscape.task_ok(same_family):
                same_family = next(iter(self._landscape.families_for_task()), None)
        if not same_family:
            raise RuntimeError(
                f"KTG-CASH: 任务 {self.exp_config.task_type} 没有任何可用算法族")

        same_block = self._activate_family(same_family)
        same_context = self._block_context(same_block, "same_family", current_config)
        same_combo = same_context.get("current_combo")

        cross_family = self._pre_specified_family
        if expected_modes["cross_family"] and (
                not cross_family or cross_family == same_family
                or not self._landscape.task_ok(cross_family)):
            cross_family = self._fallback_cross_family(same_family)
        cross_block = None
        cross_context = None
        if expected_modes["cross_family"]:
            cross_block = self._activate_family(cross_family)
            cross_context = self._block_context(cross_block, "cross_family", None)

        context = {
            "task": {
                "dataset": self.exp_config.dataset or self.exp_config.csv_path,
                "task_type": self.exp_config.task_type,
                "metric": self.exp_config.metric,
                "n_features": (int(self.raw_training_data[0].shape[1])
                               if self.raw_training_data is not None else None),
            },
            "budget": {
                "max_iterations": int(self.exp_config.max_iterations),
                "served": self._served,
                "round": round_index,
                "candidates_needed": sum(expected_modes.values()),
            },
            "history": self._history_context(),
            "pre_specified_family": cross_family,
            "blocks": [same_context] + ([cross_context] if cross_context else []),
        }
        if family_choice:
            context["family_choice_enabled"] = True
            context["same_family_family"] = same_family
        result = modules["generate"].generate_round(
            context, round_index, expected_modes,
            classification=classification,
            seed=options.get("llm_seed"),
            prompt_name=f"dataset_{_safe_name(self.exp_config.dataset)}_round_{round_index:02d}",
        )
        record = {
            "round": round_index,
            "expected_modes": expected_modes,
            "pre_specified_family": cross_family,
            "same_family": same_family,
            "same_landscape": same_block["landscape_id"],
            "cross_landscape": (cross_block["landscape_id"] if cross_block else None),
            "same_family_streak": self._same_family_streak,
            "llm_mode": result.get("mode"),
            "llm_error": result.get("error"),
            "attempts": result.get("attempts"),
            "candidates": [],
        }
        if result.get("error"):
            self._llm_log.append(record)
            if options["on_llm_failure"] == "abort":
                raise RuntimeError(f"KTG-CASH 第 {round_index} 轮 LLM 生成失败: "
                                   f"{result['error']}")

        self._pre_specified_family = (
            (result.get("next_family") or {}).get("family")
            or self._pre_specified_family)
        if family_choice:
            payload = result.get("payload") or {}
            raw_choice = payload.get("same_family_choice") if isinstance(payload, Mapping) else None
            picked = ""
            if isinstance(raw_choice, Mapping):
                picked = str(raw_choice.get("family") or "").strip()
            if picked and self._landscape.task_ok(picked):
                self._next_same_family = picked
                self._family_choice_misses = 0
            else:
                self._family_choice_misses += 1
                if self._family_choice_misses >= 2:
                    # 连续两轮没给出可用选择：交回族排行榜，不让锚定悄悄复活。
                    self._next_same_family = None
                    self._family_choice_misses = 1
            record["same_family_choice"] = self._next_same_family
            record["family_leaderboard"] = self._family_leaderboard()

        used = set(self._evaluated) | {item["fingerprint"] for item in self._pending}
        generated = []
        # v5：打开 llm_family_choice 后，候选自报的族不再被强制覆写，改由
        # 各自的族块实例化；combo_cache 避免同一族在一轮内重复激活。
        honor_family = family_choice
        combo_cache: dict[str, Optional[str]] = {}
        for candidate in result.get("candidates") or []:
            family = candidate.family
            if not honor_family and candidate.mode == "cross_family" and cross_family:
                if family != cross_family:
                    candidate.hypothesis = (candidate.hypothesis
                                            + f" [family_override {family}->{cross_family}]")[:300]
                    family = cross_family
                    candidate.family = family
            elif not honor_family and candidate.mode.startswith("same_family"):
                if family != same_family:
                    candidate.hypothesis = (candidate.hypothesis
                                            + f" [family_override {family}->{same_family}]")[:300]
                    family = same_family
                    candidate.family = family
            if not self._landscape.task_ok(family):
                record["candidates"].append({"mode": candidate.mode,
                                             "family": family,
                                             "error": "family_not_supported"})
                continue
            if family == same_family:
                activated, current_combo = same_block, same_combo
            else:
                activated = self._activation(family)
                current_combo = None
                if honor_family and candidate.mode.startswith("same_family"):
                    if family not in combo_cache:
                        combo_cache[family] = self._block_context(
                            activated, "same_family",
                            current_config).get("current_combo")
                    current_combo = combo_cache[family]
            config, detail = modules["instantiate"].instantiate(
                candidate, activated, self._landscape, self.cs,
                evaluated=used, current_combo=current_combo)
            if config is None:
                fallback_config, fallback_detail = modules["instantiate"].deterministic_fallback(
                    activated, self._landscape, self.cs, current_combo, used)
                record["candidates"].append({
                    "mode": candidate.mode, "family": family,
                    "error": detail.get("error"),
                    "fallback": fallback_detail.get("source", "none"),
                })
                if fallback_config is None:
                    continue
                config, detail = fallback_config, fallback_detail
                detail["fallback_reason"] = "llm_candidate_invalid"
            fingerprint = self._fingerprint(config)
            if fingerprint in used:
                record["candidates"].append({"mode": candidate.mode,
                                             "family": family,
                                             "error": "duplicate_config"})
                continue
            used.add(fingerprint)
            entry = self._make_candidate(
                candidate.mode.upper(), family, config,
                note=(candidate.hypothesis or candidate.question or "")[:200],
                detail={
                    "edits": [[edit.param, edit.source_bucket, edit.target_bucket,
                               edit.reference] for edit in candidate.edits],
                    "notes": detail.get("notes") or [],
                    "base_node": detail.get("base_node"),
                    "distance": detail.get("distance"),
                    "substituted": detail.get("substituted") or [],
                    "fallback_reason": detail.get("fallback_reason"),
                    "landscape_id": activated["landscape_id"],
                    "question": candidate.question,
                })
            entry["lineage_block"] = activated["landscape_id"]
            entry["lineage_family"] = family
            entry["source_dataset"] = activated.get("main_dataset")
            generated.append(entry)
            record["candidates"].append({
                "slot": entry["slot"], "mode": candidate.mode, "family": family,
                "landscape_id": activated["landscape_id"],
                "base_node": detail.get("base_node"),
                "n_changed": detail.get("n_changed"),
                "configuration": config,
            })
        # 某条候选连地形兜底都失败时，用可用边补足本轮名额。同族块先试，
        # 同族块耗尽后借用本轮跨族块，避免“一轮只产出 1 条”把轮数拉长。
        targets = [(same_block, same_family, same_combo)]
        if cross_block is not None and cross_context:
            targets.append((cross_block, cross_family,
                            cross_context.get("current_combo")))
        while (len(generated) < sum(expected_modes.values())
               and len(self._pending) + len(generated) < sum(expected_modes.values())):
            filled = False
            for block, family, combo in targets:
                config, detail = modules["instantiate"].deterministic_fallback(
                    block, self._landscape, self.cs, combo, used)
                if config is None:
                    continue
                used.add(self._fingerprint(config))
                entry = self._make_candidate(
                    "EXPLORE", family, config,
                    note="候选不足时的地形兜底",
                    detail={"fallback_reason": "terrain_budget_fill",
                            "landscape_id": block["landscape_id"]})
                entry["lineage_block"] = block["landscape_id"]
                entry["lineage_family"] = family
                generated.append(entry)
                filled = True
                break
            if not filled:
                break
        self._pending.extend(generated)
        self._current_activated = {same_family: same_block}
        if cross_block is not None:
            self._current_activated[cross_family] = cross_block
        record["pending"] = len(generated)
        self._round_log.append(record)

    # ══════════════════════════════════════════════════════════════════
    #  v2：队列阶梯 + 局部搜索
    # ══════════════════════════════════════════════════════════════════
    def _start_round_ladder(self, need: int):
        """一轮候选 = 队列覆盖 + 深挖算子 +（可选）地形兜底。

        ``coverage_evals = 0``（v3 口径）：先按 queue_index 续取
        ``n_queue_per_round`` 条队列，再用 ``n_perturb_per_round`` 个局部名额
        做单参数改进，剩余名额继续队列 → 局部 → 地形。

        ``coverage_evals > 0``（v4 口径）：队列只用来**覆盖族**——总共只取
        ``coverage_evals`` 条，且每个族最多 ``coverage_family_cap`` 条；覆盖
        预算用完后剩余名额全部进入深挖阶段：在验证分最好的
        ``exploit_families`` 个族之间轮换，用 CAPACITY/DEPTH/REG/SCALE 等
        算子在其族内最优上做**多参数联合**移动。
        """
        self._round_index += 1
        round_index = self._round_index
        options = self._stage2_options
        used = set(self._evaluated) | {item["fingerprint"] for item in self._pending}
        generated: list[dict] = []
        record = {
            "round": round_index,
            "policy": "queue_ladder",
            "expected_modes": {"queue": 0, "scale": 0, "edge": 0,
                               "perturb": 0, "recombine": 0, "terrain": 0,
                               "capacity": 0, "depth": 0, "reg": 0},
            "candidates": [],
            "pending": 0,
        }

        def accept(entry, action):
            entry["action"] = action
            generated.append(entry)
            used.add(entry["fingerprint"])
            key = action.lower()
            record["expected_modes"][key] = record["expected_modes"].get(key, 0) + 1
            record["candidates"].append({
                "slot": entry["slot"], "action": action,
                "family": entry.get("family"),
                "detail": entry.get("detail"),
                "configuration": entry["config"],
            })

        coverage_budget = int(options.get("coverage_evals") or 0)
        coverage_left = coverage_budget - self._coverage_served

        def pull_queue():
            # v5 耐心：队列连续 K 条没刷新最优后永久关闭，剩余预算转给局部算子。
            if self._queue_closed:
                return None
            if coverage_budget > 0:
                if self._coverage_served >= coverage_budget:
                    return None
                entry = self._next_coverage_candidate(used)
                if entry is not None:
                    self._coverage_served += 1
                return entry
            entry = self._next_queue_candidate(used)
            if entry is None:
                self._queue_closed = True
            return entry

        quota_queue = min(int(options["n_queue_per_round"]), need)
        if coverage_budget > 0:
            quota_queue = min(quota_queue, max(0, coverage_left))
        for _ in range(quota_queue):
            entry = pull_queue()
            if entry is None:
                break
            accept(entry, "QUEUE")

        # 深挖名额的算子顺序：
        #   v4 联合算子（CAPACITY→DEPTH→REG，多参数自洽移动）
        #   → 训练量放大（低方差）→ 地形边（可选，知识引导）→ 单参数扰动
        #   → 单点重组（默认关闭，v2 实测方差过大）
        # 联合算子放在最前面是因为它们表达的是候选族**内部**最稀缺的
        # 那种移动：AMG 的赢家几乎都是 lr↓ × 迭代↑ × 深度↑ 同时发生。
        joint_order = []
        if options.get("enable_joint", False):
            joint_names = tuple(options.get("joint_order")
                                or ("CAPACITY", "DEPTH", "REG"))
            joint_order = [
                (name, lambda pool, kind=name: self._joint_candidate(kind, pool))
                for name in joint_names
            ]
        knowledge_order = []
        if options.get("scale_first", True):
            knowledge_order.append(("SCALE", self._scale_candidate))
        if options.get("edge_first", False):
            knowledge_order.insert(0, ("EDGE", self._edge_candidate))
        perturb = ("PERTURB", self._perturb_candidate)
        recombine = ("RECOMBINE", self._recombine_candidate)

        # v6 FREE：LLM 直接写完整配置。FREE 排在算子表的哪一端由
        # ``free_first`` 决定；无论排在哪里，它都只在 n_free 名额内生效，
        # 失败（非法配置/重复/族越界）时返回 None，交给后面的确定性算子——
        # 不会像 AMG 那样用随机配置顶替。
        free_order = []
        if int(options.get("n_free") or 0) > 0:
            # 绑定本轮已生成的候选：同一轮里连发 FREE 时，LLM 能看到本轮
            # 前面几条还没评估的提议，不至于 5 次调用给出同一个点。
            free_order = [("FREE", lambda pool, batch=generated:
                           self._free_candidate(pool, batch))]

        joint_after_scale = bool(options.get("joint_after_scale", False))

        def operator_order(index):
            order = (list(knowledge_order) + list(joint_order)
                     if joint_after_scale
                     else list(joint_order) + list(knowledge_order))
            if free_order:
                if options.get("free_first", True):
                    order = list(free_order) + order
                else:
                    order = order + list(free_order)
            if options.get("enable_recombine", False):
                prefer_perturb = (round_index + index) % 2 == 1
                return order + ([perturb, recombine] if prefer_perturb
                                else [recombine, perturb])
            return order + [perturb]

        single_order = (knowledge_order + [perturb]
                        if not options.get("enable_recombine", False)
                        else knowledge_order + [perturb, recombine])
        if free_order:
            single_order = (list(free_order) + single_order
                            if options.get("free_first", True)
                            else single_order + list(free_order))

        quota_exploit = min(int(options["n_perturb_per_round"]),
                            need - len(generated))
        if coverage_budget > 0:
            # v4：覆盖名额之外的预算全部给深挖，不按 n_perturb_per_round 截断。
            quota_exploit = max(0, need - len(generated))
        for index in range(max(0, quota_exploit)):
            order = operator_order(index)
            entry, action = None, None
            for name, operator in order:
                entry = operator(used)
                if entry is not None:
                    action = name
                    break
            if entry is None:
                entry = self._terrain_candidate(used)
                action = "TERRAIN"
            if entry is None:
                break
            accept(entry, action)

        # 剩余名额：先覆盖队列，再深挖，最后地形兜底。
        while len(generated) < need:
            entry = pull_queue()
            action = "QUEUE" if entry is not None else None
            if entry is None:
                fallback_order = (single_order + joint_order if joint_after_scale
                                  else joint_order + single_order)
                for name, operator in fallback_order:
                    entry = operator(used)
                    if entry is not None:
                        action = name
                        break
            if entry is None:
                entry = self._terrain_candidate(used)
                action = "TERRAIN" if entry is not None else None
            if entry is None:
                break
            accept(entry, action)

        self._pending.extend(generated)
        record["pending"] = len(generated)
        record["phase"] = ("coverage" if coverage_budget > 0
                           and self._coverage_served < coverage_budget
                           else "exploit")
        self._round_log.append(record)
        self._ladder_stats["rounds"] = self._ladder_stats.get("rounds", 0) + 1
        self._ladder_stats["coverage_served"] = self._coverage_served
        self._update_stage2_diagnostics()

    def _build_coverage_order(self, budget: int, cap: int) -> list:
        """v4 覆盖阶段的队列顺序：**按族轮转**，而不是按 queue_index 顺推。

        队列按融合分数排序，容量主导的配方会把 extra_trees / random_forest
        堆在前面；如果按原顺序截断前 N 条，迟到队列尾部但在本数据集上更
        强的族（obesity 的 extra_trees 在 #37）就完全看不到——试点实测
        因此把 98.33% 丢到 96.41%。

        这里对每个族取其队列里最靠前的若干条（族内仍按融合分排序），
        再按“各族第 1 名 → 各族第 2 名 → …”轮转，最多 ``budget`` 条、
        每族最多 ``cap`` 条。族覆盖因此是有保证的，而族内仍只取融合分
        最高的那几条。
        """
        if budget <= 0:
            return []
        if cap <= 0:
            cap = budget
        initial = set(self._initial_indices)
        by_family: dict[str, list[int]] = {}
        for index, config in enumerate(self._queue):
            if index in initial:
                continue
            by_family.setdefault(self._family(config), []).append(index)
        order: list[int] = []
        rank = 0
        while len(order) < budget and rank < cap:
            added = False
            for indices in by_family.values():
                if rank >= len(indices) or rank >= cap:
                    continue
                order.append(indices[rank])
                added = True
                if len(order) >= budget:
                    break
            if not added:
                break
            rank += 1
        return order

    def _build_coverage_plan(self, budget: int, cap: int,
                             all_families: bool = False) -> list:
        """覆盖计划：队列槽 +（v5）合成族槽。

        ``all_families=False`` 时与原 v4 完全等价（只是把下标包成 dict），
        因此旧的 ``_coverage_order`` 口径与测试不受影响。
        """
        order = self._build_coverage_order(budget, cap)
        plan = [{"kind": "queue", "index": index} for index in order]
        if not all_families:
            return plan
        return self._full_family_plan(budget, plan)

    def _full_family_plan(self, budget: int, plan: list) -> list:
        """v5：把任务**全部可用族**都排进覆盖计划的第一圈。

        队列里没有的族无法靠轮转到达（见 ``_build_coverage_order`` 的说明），
        这正是 P7' 在 beijing-pm25 / delays_zurich / parkinsons 上从未试到
        hist_gradient_boosting 的结构性原因。这里对每个尚未被初始 10 条覆盖
        的族补一个入口：队列里有该族配置就用检索配置（保留检索证据），没有
        就用 ConfigSpace 默认配置合成一条。补完后再接队列原有的轮转尾部，
        保证队列里排名靠前的族仍能拿到第二、第三条。
        """
        initial_families = {self._family(self._queue[index])
                            for index in self._initial_indices}
        by_family: dict[str, list] = {}
        for item in plan:
            by_family.setdefault(self._plan_family(item), []).append(item)
        head: list[dict] = []
        tail: list[dict] = []
        for family, items in by_family.items():
            queue_items = [item for item in items if item.get("kind") == "queue"]
            if family in initial_families:
                tail.extend(queue_items)
            else:
                head.append(queue_items[0])
                tail.extend(queue_items[1:])
        missing = self._configspace_families() - set(by_family)
        for family in self._missing_family_order(missing, initial_families):
            head.append({"kind": "family", "family": family})
        return (head + tail)[:budget]

    def _missing_family_order(self, families, initial_families) -> list:
        """检索队列里没有的族：按知识先验的证据广度（n_datasets）降序。

        证据越广的族越可能在本数据集上可用；同分按族名升序，保证可复现。
        """
        evidence: dict[str, int] = {}
        for family in families:
            if family in initial_families:
                continue
            rows = self._landscape.prior_rows(family)
            evidence[family] = max(
                (int(row.get("n_datasets") or 0) for row in rows), default=0)
        return sorted(evidence, key=lambda name: (-evidence[name], name))

    def _plan_family(self, item) -> str:
        """覆盖计划项的族名。"""
        if item.get("kind") == "family":
            return item["family"]
        return self._family(self._queue[item["index"]])

    def _synthesized_family_candidate(self, family, used, modules):
        """为一个检索队列里不存在的族合成入口配置（族默认值 + 校验）。"""
        if family not in self._configspace_families():
            return None
        builder = getattr(modules["instantiate"], "family_default", None)
        config = builder(family, self.cs) if builder is not None else None
        if not config:
            return None
        if self._family(config) != family:
            return None
        fingerprint = self._fingerprint(config)
        if fingerprint in used:
            return None
        entry = self._make_candidate(
            "QUEUE", family, config,
            note=f"全族覆盖：{family} 不在检索队列中，用族默认配置合成入口")
        entry.update({
            "source_dataset": None,
            "lineage_block": None,
            "lineage_family": family,
            "queue_index": None,
            "synthesized_family": True,
            "ladder_action": "QUEUE",
        })
        return entry

    def _next_coverage_candidate(self, used):
        """按覆盖计划取下一个配置（族轮转；v5 可含合成族入口）。"""
        modules = None
        while self._coverage_pos < len(self._coverage_plan):
            item = self._coverage_plan[self._coverage_pos]
            self._coverage_pos += 1
            if item.get("kind") == "family":
                if modules is None:
                    modules = self._stage2_modules()
                entry = self._synthesized_family_candidate(
                    item["family"], used, modules)
                if entry is not None:
                    return entry
                continue
            index = item["index"]
            config = dict(self._queue[index])
            fingerprint = self._fingerprint(config)
            if fingerprint in used:
                continue
            family = self._family(config)
            source = self._queue_sources[index]
            lineage = (f"{source}|{family}"
                       if source and self._landscape.has_block(source, family)
                       else None)
            entry = self._make_candidate(
                "QUEUE", family, config,
                note=f"覆盖队列 #{index}（来源 {source}）")
            entry.update({
                "source_dataset": source,
                "lineage_block": lineage,
                "lineage_family": family,
                "queue_index": index,
                "ladder_action": "QUEUE",
            })
            return entry
        return None

    def _next_queue_candidate(self, used):
        """按 queue_index 顺序取队列中尚未评估的配置（v3 口径，不重排）。"""
        limit = self._stage2_options.get("queue_limit")
        while self._ladder_queue_pos < len(self._queue):
            index = self._ladder_queue_pos
            self._ladder_queue_pos += 1
            if limit is not None and index >= int(limit):
                return None
            config = dict(self._queue[index])
            fingerprint = self._fingerprint(config)
            if fingerprint in used:
                continue
            family = self._family(config)
            source = self._queue_sources[index]
            lineage = (f"{source}|{family}"
                       if source and self._landscape.has_block(source, family)
                       else None)
            entry = self._make_candidate(
                "QUEUE", family, config,
                note=f"队列续取 #{index}（来源 {source}）")
            entry.update({
                "source_dataset": source,
                "lineage_block": lineage,
                "lineage_family": family,
                "queue_index": index,
                "ladder_action": "QUEUE",
            })
            return entry
        return None

    def _local_param_names(self, config):
        """可做单参数局部改动的参数名。

        排除 ``__choice__`` 与 ``*_mode`` 开关：后者是条件参数的开关，
        改动它会连带增删其它参数，不属于“只改一个参数”。
        """
        return {name for name in config
                if name != "__choice__" and name in self.cs
                and not name.endswith("_mode")}

    def _executable(self, base, changes):
        """在合法基配置上改若干参数，返回校验后的可执行配置。"""
        values = {hp.name: hp.default_value for hp in self.cs.values()}
        values.update(dict(base))
        values.update(changes)
        executable = deactivate_inactive_hyperparameters(values, self.cs)
        validate_configuration(executable)
        return dict(executable)

    def _perturb_rng(self):
        self._perturb_counter += 1
        return random.Random(
            int(self.exp_config.random_state or 0) * 1_000_003
            + self._perturb_counter * 7_919
            + self._round_index)

    def _reset_perturb_if_new_base(self, reference=None):
        if reference is None:
            reference = self._local_reference()
        slot = (reference or {}).get("slot")
        if slot != self._perturb_base_slot:
            self._perturb_base_slot = slot
            self._perturb_exhausted.clear()
            self._recombine_tried.clear()

    # ── 深挖阶段的参考配置与联合算子 ──────────────────────────────

    def _local_reference(self):
        """深挖算子的父配置。

        ``exploit_families > 0`` 时用 ``_exploit_reference()``：在验证分最好的
        N 个族之间按已用深挖次数配平；否则沿用 v3 口径（当前全局最优）。
        """
        if int((self._stage2_options or {}).get("exploit_families") or 0) > 0:
            return self._exploit_reference()
        return self._current_reference()

    def _exploit_reference(self):
        """返回“族内最优”里最值得继续投入的那个族的代表配置。

        族排名只看各族**已评估**配置中的最优验证分（与 CASH-CRS 的选择
        口径一致：只看内层验证集）。在排名前 ``exploit_families`` 的族之间
        按已用深挖次数配平，避免把 28 次深挖全压在一个可能只是验证噪声
        领先的族上。
        """
        limit = int(self._stage2_options.get("exploit_families") or 0)
        best_by_family: dict[str, dict] = {}
        for entry in self._served_candidates:
            if entry.get("cost") is None:
                continue
            family = entry.get("family") or self._family(entry.get("config") or {})
            if not family:
                continue
            best = best_by_family.get(family)
            if best is None or float(entry["cost"]) < float(best["cost"]):
                best_by_family[family] = entry
        if not best_by_family:
            return self._current_reference()
        ranked = sorted(best_by_family.values(), key=lambda item: float(item["cost"]))
        pool = ranked[:limit] if limit > 0 else ranked
        counts = Counter(entry.get("family") for entry in self._served_candidates
                         if entry.get("action") in self._EXPLOIT_ACTIONS)
        chosen = min(pool, key=lambda item: (
            counts.get(item.get("family") or self._family(item.get("config") or {}), 0),
            float(item["cost"])))
        family = chosen.get("family") or self._family(chosen.get("config") or {})
        return {"slot": chosen.get("slot"), "config": dict(chosen["config"]),
                "family": family, "cost": chosen.get("cost")}

    def _apply_transform(self, hp, value, op, amount):
        """把 (op, amount) 作用到超参数 ``hp`` 的一个取值上。

        返回裁剪到 ``[lower, upper]`` 后的新值；无法产生新值时返回 None
        （调用方据此跳过该档，而不是写入非法配置）。
        """
        if value is None or isinstance(hp, Constant):
            return None
        if isinstance(hp, (UniformFloatHyperparameter, NormalFloatHyperparameter)):
            lower, upper = float(hp.lower), float(hp.upper)
            current = float(value)
            if op == "mul":
                target = current * float(amount)
            elif op == "div":
                target = current / float(amount) if amount else current
            else:
                target = current + float(amount)
            target = min(upper, max(lower, target))
            q = getattr(hp, "q", None)
            if q:
                target = min(upper, max(lower, round(target / q) * q))
            return None if abs(target - current) <= 1e-12 else float(target)
        if isinstance(hp, (UniformIntegerHyperparameter, NormalIntegerHyperparameter)):
            lower, upper = int(hp.lower), int(hp.upper)
            current = int(round(float(value)))
            if op == "mul":
                target = current * float(amount)
            elif op == "div":
                target = current / float(amount) if amount else current
            else:
                target = current + float(amount)
            target = int(round(min(upper, max(lower, target))))
            return None if target == current else target
        return None

    def _joint_candidate(self, kind, used):
        """联合算子：一次改动一组自洽参数（见 ``_JOINT_PLANS``）。

        三档强度依次尝试；同一 (父配置, 族, 算子, 档位) 只试一次。父配置
        变化（族内出现新的最优）后自动重新开放全部档位，因此沿
        “学习率再减半、迭代数再翻倍”的方向可以连续走多步。
        """
        reference = self._local_reference()
        if not reference or reference.get("config") is None:
            return None
        base = dict(reference["config"])
        family = self._family(base)
        plan = (self._JOINT_PLANS.get(family) or {}).get(kind)
        if not plan:
            return None
        for level, pairs in enumerate(plan):
            marker = (reference.get("slot"), family, kind, level)
            if marker in self._joint_tried:
                continue
            changes: dict[str, Any] = {}
            feasible = True
            for param, op, amount in pairs:
                name = f"{family}__{param}"
                if name not in self.cs or name not in base:
                    feasible = False
                    break
                target = self._apply_transform(self.cs[name], base.get(name),
                                               op, amount)
                if target is None:
                    # 联合移动必须整组生效：学习率减半而迭代数已经到上界
                    # 会变成“只降学习率”的欠拟合方向，整档跳过更稳妥。
                    feasible = False
                    break
                changes[name] = target
                guard = f"{family}__{param}_mode"
                if guard in self.cs and base.get(guard) not in (None, "value"):
                    # max_depth / max_leaf_nodes 是条件参数，改了值还必须
                    # 把 _mode 打开，否则 deactivate 会把改动丢掉。
                    changes[guard] = "value"
            changed = [name for name in changes if not name.endswith("_mode")]
            if not feasible or not changed:
                self._joint_tried.add(marker)
                continue
            try:
                executable = self._executable(base, changes)
            except Exception:  # noqa: BLE001 - 非法改动直接跳过
                self._joint_tried.add(marker)
                continue
            if self._family(executable) != family:
                self._joint_tried.add(marker)
                continue
            fingerprint = self._fingerprint(executable)
            if fingerprint in used:
                self._joint_tried.add(marker)
                continue
            self._joint_tried.add(marker)
            moved = ", ".join(
                f"{name.split('__', 1)[-1]} {base.get(name)}->{changes[name]}"
                for name in sorted(changes))
            entry = self._make_candidate(
                kind, family, executable,
                parent=reference if reference.get("slot") else None,
                note=f"联合算子 {kind} L{level}: {moved}",
                detail={"operator": kind.lower(), "level": level,
                        "param": changed[0], "changed": sorted(changes),
                        "from": {name: base.get(name) for name in changes},
                        "to": dict(changes)})
            entry["lineage_family"] = family
            entry["ladder_action"] = kind
            return entry
        return None

    # ── v6：LLM 自由提议（FREE）────────────────────────────────────
    def _configspace_families(self) -> set:
        # ``__choice__`` 本身含 "__"，split 后会得到空前缀，必须剔除；
        # 否则全族覆盖会去合成一个不存在的 "" 族。
        return {name.split("__", 1)[0] for name in self.cs.keys()
                if "__" in name} - {""}

    def _free_family_pool(self) -> list:
        """FREE 的候选族。

        ``free_families > 0``：只取“已验证配置里最好的前 k 个族”——族选择
        是知识库相对 LLM 的唯一结构性优势，AMG 要花 20 次评估枚举才能收敛
        到这里。``free_families = 0``：先按已有最好分排列，再补上尚未评估
        的任务可用族（P7'' 消融用，等价于让 LLM 自己在全空间里找族）。
        """
        limit = int((self._stage2_options or {}).get("free_families") or 0)
        best: dict[str, float] = {}
        for entry in self._served_candidates:
            cost = entry.get("cost")
            if cost is None:
                continue
            family = entry.get("family") or self._family(entry.get("config") or {})
            if not family:
                continue
            if family not in best or float(cost) < best[family]:
                best[family] = float(cost)
        available = self._configspace_families()
        ranked = [family for family, _ in sorted(best.items(), key=lambda kv: kv[1])
                  if family in available]
        if limit > 0:
            return ranked[:limit]
        rest = [family for family in self._landscape.families_for_task()
                if family in available and family not in ranked]
        return ranked + rest

    def _free_param_space(self, family: str) -> list:
        """把某族的超参数渲染成“名字: 类型 区间/取值”的可读行。"""
        prefix = f"{family}__"
        rows = []
        for name in self.cs.keys():
            if not name.startswith(prefix) or name.endswith("_mode"):
                continue
            hp = self.cs[name]
            short = name[len(prefix):]
            if isinstance(hp, (UniformFloatHyperparameter,
                               NormalFloatHyperparameter)):
                log = " (log)" if getattr(hp, "log", False) else ""
                rows.append(f"{short}: float [{hp.lower}, {hp.upper}]{log}")
            elif isinstance(hp, (UniformIntegerHyperparameter,
                                 NormalIntegerHyperparameter)):
                rows.append(f"{short}: int [{hp.lower}, {hp.upper}]")
            elif isinstance(hp, CategoricalHyperparameter):
                values = [str(choice) for choice in hp.choices
                          if choice is not None]
                rows.append(f"{short}: one of {values}")
            elif isinstance(hp, OrdinalHyperparameter):
                rows.append(f"{short}: one of {[str(v) for v in hp.sequence]}")
            elif isinstance(hp, Constant):
                rows.append(f"{short}: fixed {hp.value}")
        return rows

    def _unprefixed(self, family: str, config: Mapping[str, Any]) -> dict:
        """去掉族前缀，并丢掉 ``*_mode`` 开关。

        开关是共享搜索空间的内部表达（``max_depth_mode`` / ``max_features_mode``
        …），不是可调超参数；渲染给 LLM 只会制造噪声，也会诱导它把这些键
        写回输出。参数空间那一栏本来就不列它们，这里保持一致。
        """
        prefix = f"{family}__"
        return {name[len(prefix):]: value for name, value in config.items()
                if name.startswith(prefix)
                and not name[len(prefix):].endswith("_mode")}

    def _free_meta(self) -> dict:
        """训练分区的轻量元特征；只读 ``raw_training_data``，不做在线估计。"""
        meta = {
            "data_name": self.exp_config.dataset,
            "task_type": self.exp_config.task_type,
            "metric": self.exp_config.metric,
        }
        data = self.raw_training_data
        if data is None:
            return meta
        try:
            X, y = data
            meta["n_train"] = int(X.shape[0])
            meta["n_features"] = int(X.shape[1])
        except Exception:  # noqa: BLE001 - 元特征缺失不影响提议
            return meta
        try:
            import numpy as np  # 仅此处需要，避免把 numpy 变成模块级依赖
            target = np.asarray(y).reshape(-1)
            if str(self.exp_config.task_type) == "regression":
                meta.update(target_mean=float(target.mean()),
                            target_std=float(target.std()),
                            target_min=float(target.min()),
                            target_max=float(target.max()))
            else:
                _, counts = np.unique(target, return_counts=True)
                meta.update(n_classes=int(len(counts)),
                            max_class_share=float(counts.max() / counts.sum()))
        except Exception:  # noqa: BLE001
            pass
        return meta

    def _free_context(self, in_flight: Optional[list] = None) -> dict:
        families = self._free_family_pool()
        n_by_family: Counter = Counter()
        best_by_family: dict[str, float] = {}
        for entry in self._served_candidates:
            cost = entry.get("cost")
            family = entry.get("family")
            if not family:
                continue
            n_by_family[family] += 1
            if cost is None:
                continue
            if family not in best_by_family or float(cost) < best_by_family[family]:
                best_by_family[family] = float(cost)
        family_rows = [{
            "family": family,
            "n_evals": n_by_family.get(family, 0),
            "best_cost": (round(best_by_family[family], 6)
                          if family in best_by_family else None),
            "params": self._free_param_space(family),
        } for family in families]

        recent = []
        for entry in self._served_candidates[-6:]:
            if entry.get("cost") is None:
                continue
            family = entry.get("family")
            recent.append({
                "slot": entry.get("slot"), "action": entry.get("action"),
                "family": family, "cost": round(float(entry["cost"]), 6),
                "hyperparameters": self._unprefixed(family,
                                                    entry.get("config") or {}),
            })
        # 同一轮里可能连发多条 FREE（覆盖阶段结束后每轮有 5 个深挖名额），
        # 这几条在生成时都还没有评估结果。把“本轮已提出、待评估”的配置也
        # 写进上下文，否则 5 次调用看到的东西完全一样，容易给出同一个点。
        # ``in_flight`` 是本轮已生成但还没进 self._pending 的那批候选。
        pending = []
        for entry in list(self._pending[-5:]) + list(in_flight or [])[-5:]:
            family = entry.get("family")
            pending.append({
                "slot": entry.get("slot"), "action": entry.get("action"),
                "family": family, "cost": None,
                "hyperparameters": self._unprefixed(family,
                                                    entry.get("config") or {}),
            })

        kb_entries = [entry for entry in self._served_candidates
                      if entry.get("action") in ("INITIAL", "QUEUE")
                      and entry.get("cost") is not None]
        examples = []
        for entry in sorted(kb_entries, key=lambda item: float(item["cost"]))[:4]:
            family = entry.get("family")
            examples.append({
                "family": family, "cost": round(float(entry["cost"]), 6),
                "source_dataset": entry.get("source_dataset"),
                "hyperparameters": self._unprefixed(family,
                                                    entry.get("config") or {}),
            })

        best = self._best or {}
        best_family = best.get("family")
        return {
            "task": {
                "dataset": self.exp_config.dataset or self.exp_config.csv_path,
                "task_type": self.exp_config.task_type,
                "metric": self.exp_config.metric,
            },
            "meta": self._free_meta(),
            "families": family_rows,
            "recent": recent,
            "pending": pending,
            "examples": examples,
            # 统一用不带族前缀的参数名，和输出契约要求的口径一致。
            "best": ({"family": best_family,
                      "cost": best.get("cost"),
                      "hyperparameters": self._unprefixed(
                          best_family or "", best.get("config") or {})}
                     if best.get("config") is not None else None),
            "evaluated": self._served,
            "budget": int(self.exp_config.max_iterations),
        }

    def _coerce_free_value(self, hp, value):
        """把 LLM 给的值转成 ConfigSpace 合法值；无法合法化时返回 None。

        与 ``_apply_transform`` 的区别：这里做的是**裁剪**（LLM 给 0 或超界
        时收敛到区间端点），而不是放弃整条提议。类别参数只接受精确匹配
        （含布尔/字符串的等价写法），绝不按“最近值”替换。
        """
        if isinstance(hp, Constant):
            return hp.value
        if isinstance(hp, (UniformFloatHyperparameter,
                           NormalFloatHyperparameter)):
            if isinstance(value, bool) or value is None:
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number):
                return None
            if getattr(hp, "log", False) and number <= 0:
                return None
            number = min(float(hp.upper), max(float(hp.lower), number))
            q = getattr(hp, "q", None)
            if q:
                number = min(float(hp.upper), max(float(hp.lower),
                                                  round(number / q) * q))
            return float(number)
        if isinstance(hp, (UniformIntegerHyperparameter,
                           NormalIntegerHyperparameter)):
            if isinstance(value, bool) or value is None:
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number):
                return None
            return int(round(min(float(hp.upper),
                                 max(float(hp.lower), number))))
        if isinstance(hp, CategoricalHyperparameter):
            for choice in hp.choices:
                if choice == value:
                    return choice
                if str(choice) == str(value):
                    return choice
            return None
        if isinstance(hp, OrdinalHyperparameter):
            for choice in hp.sequence:
                if choice == value or str(choice) == str(value):
                    return choice
            return None
        return None

    def _guard_value(self, name: str) -> Any:
        """条件参数的开关取值。

        共享搜索空间里两个受保护参数各用一套口径：``max_features`` 只有
        ``fraction`` 模式（数值本身就是 0–1 的分数），其余
        （max_depth / max_leaf_nodes / gamma / batch_size / n_iter_no_change）
        用 ``value`` 模式。写错开关会让 deactivate 把改动悄悄丢掉，所以
        先按开关的合法取值挑一个，挑不到就整条作废。
        """
        guard_name = f"{name}_mode"
        if guard_name not in self.cs:
            return None
        choices = [str(choice)
                   for choice in getattr(self.cs[guard_name], "choices", ())]
        if "fraction" in choices:
            return "value" if "value" in choices else "fraction"
        if "value" in choices:
            return "value"
        return False  # 无法表达 → 由调用方作废

    def _build_free_config(self, family: str, hyperparameters: Mapping[str, Any]):
        """把 ``{"n_estimators": 800, ...}`` 构造成可执行配置；失败返回 None。"""
        prefix = f"{family}__"
        values = {hp.name: hp.default_value for hp in self.cs.values()}
        values["__choice__"] = family
        for short, raw in hyperparameters.items():
            name = prefix + str(short)
            if name not in self.cs:
                return None
            coerced = self._coerce_free_value(self.cs[name], raw)
            if coerced is None:
                return None
            guard = self._guard_value(name)
            if guard is False:
                return None
            if guard is not None:
                values[f"{name}_mode"] = guard
            values[name] = coerced
        try:
            executable = deactivate_inactive_hyperparameters(values, self.cs)
            validate_configuration(executable)
        except Exception:  # noqa: BLE001 - 非法组合直接作废
            return None
        # 关掉的条件参数会被 deactivate 删掉；如果 LLM 明明写了某个参数、
        # 但它最终不在可执行配置里，说明它被静默丢弃了——宁可作废这条提议，
        # 也不要评估一条“看起来改了、其实没改”的配置。
        executable = dict(executable)
        for short in hyperparameters:
            name = prefix + str(short)
            if name not in executable:
                return None
        return executable

    def _free_candidate(self, used, in_flight: Optional[list] = None):
        """FREE：让 LLM 直接写一条完整配置；失败返回 None 交回确定性算子。"""
        options = self._stage2_options or {}
        limit = int(options.get("n_free") or 0)
        if limit <= 0 or self._free_served >= limit:
            return None
        self._free_served += 1
        call_index = self._free_served
        context = self._free_context(in_flight)
        allowed = [row["family"] for row in context["families"]]
        if not allowed:
            self._free_log.append({"call": call_index, "status": "no_family"})
            return None
        entry_log: dict[str, Any] = {"call": call_index, "status": "error"}
        self._free_log.append(entry_log)
        try:
            result = self._stage2_modules()["generate"].generate_free(
                context, call_index,
                temperature=options.get("free_temperature", 0.8),
                seed=options.get("llm_seed"))
        except Exception as exc:  # noqa: BLE001 - LLM 层异常不中断运行
            entry_log.update(status="exception",
                             error=f"{type(exc).__name__}: {exc}")
            return None
        payload = dict(result.get("payload") or {})
        family = str(payload.get("family") or "").strip()
        entry_log.update(family=family, error=result.get("error"),
                         allowed=allowed, mode=result.get("mode"))
        if result.get("error"):
            entry_log["status"] = "llm_error"
            return None
        if family not in allowed:
            entry_log["status"] = "family_not_allowed"
            return None
        hyperparameters = payload.get("hyperparameters") or {}
        config = self._build_free_config(family, hyperparameters)
        if config is None:
            entry_log["status"] = "invalid_config"
            entry_log["proposed"] = dict(hyperparameters)
            return None
        if self._family(config) != family:
            entry_log["status"] = "family_mismatch"
            return None
        fingerprint = self._fingerprint(config)
        if fingerprint in used:
            entry_log["status"] = "duplicate"
            return None
        # 机制指标：LLM 相对**当前最优**真正改动了几个参数。只统计它
        # 亲自写出来的参数（未写的参数取默认值，不算“改动”），族切换
        # 记 1 次。这个数字是判断“是不是又在单参数微调”的直接证据。
        reference = self._best or {}
        ref_config = reference.get("config") or {}
        prefix = f"{family}__"
        moved = [str(short) for short in hyperparameters
                 if _json_safe(ref_config.get(prefix + str(short)))
                 != _json_safe(config.get(prefix + str(short)))]
        switched = bool(ref_config) and ref_config.get("__choice__") != family
        n_changed = len(moved) + (1 if switched else 0)
        entry_log.update(status="accepted", n_changed=n_changed,
                         requested=len(hyperparameters), moved=moved,
                         family_switch=switched)
        entry = self._make_candidate(
            "FREE", family, config,
            note=(f"LLM 自由提议 #{call_index}（族 {family}，"
                  f"相对当前最优改动 {n_changed} 个参数）"),
            detail={"call": call_index, "n_changed": n_changed,
                    "moved": moved, "family_switch": switched,
                    "requested": len(hyperparameters),
                    "llm_mode": result.get("mode"),
                    "proposed": dict(hyperparameters)})
        entry["lineage_family"] = family
        entry["ladder_action"] = "FREE"
        return entry

    def _scale_candidate(self, used):
        """沿“训练更充分”方向做单参数放大（低方差方向）。

        历史知识库里的配置常见“容量偏小”的取值：bagging 只种几十棵树、
        boosting 只迭代 100 轮、MLP 只跑 81 个 epoch。把这类计数参数放大
        通常只会降低优化/蒙特卡洛误差，内层验证和测试集都很少变差，因此
        放在局部算子最前面（``scale_first``）。

        每个族只放大一个“训练轮数”参数；同一基配置上的同一参数只试一次。
        """
        reference = self._local_reference()
        plan = self._SCALE_PLANS.get(self._family(
            (reference or {}).get("config") or {}))
        if not plan:
            return None
        if not reference or reference.get("config") is None:
            return None
        base = dict(reference["config"])
        family = self._family(base)
        for param, multiplier, floor in plan:
            name = f"{family}__{param}"
            if name not in self.cs or name not in base:
                continue
            marker = (reference.get("slot"), name)
            if marker in self._scale_tried:
                continue
            hp = self.cs[name]
            current = int(round(float(base.get(name) or hp.default_value)))
            target = min(int(hp.upper),
                         max(int(round(current * multiplier)), floor))
            if target <= current:
                continue
            try:
                executable = self._executable(base, {name: target})
            except Exception:  # noqa: BLE001 - 非法改动直接跳过
                continue
            fingerprint = self._fingerprint(executable)
            if fingerprint in used:
                continue
            self._scale_tried.add(marker)
            entry = self._make_candidate(
                "SCALE", family, executable,
                parent=reference if reference.get("slot") else None,
                note=f"训练量放大 {name}: {current} -> {target}",
                detail={"param": name, "from": current, "to": target,
                        "operator": "scale"})
            entry["lineage_family"] = family
            entry["ladder_action"] = "SCALE"
            return entry
        return None

    def _perturb_candidate(self, used):
        """在历史最优配置上做单参数扰动（每参数每个基配置只试一次）。"""
        reference = self._local_reference()
        self._reset_perturb_if_new_base(reference)
        if not reference or reference.get("config") is None:
            return None
        base = dict(reference["config"])
        family = self._family(base)
        names = [name for name in base if name in self._local_param_names(base)]
        rng = self._perturb_rng()
        rng.shuffle(names)
        for name in names:
            if name in self._perturb_exhausted:
                continue
            value = base.get(name)
            mutated = self._mutate_value(self.cs[name], value, rng)
            if mutated is None or mutated == value:
                continue
            try:
                executable = self._executable(base, {name: mutated})
            except Exception:  # noqa: BLE001 - 非法改动直接跳过
                continue
            fingerprint = self._fingerprint(executable)
            if fingerprint in used:
                continue
            self._perturb_exhausted.add(name)
            entry = self._make_candidate(
                "PERTURB", family, executable,
                parent=reference if reference.get("slot") else None,
                note=f"局部扰动 {name}: {value} -> {mutated}",
                detail={"param": name, "from": value, "to": mutated,
                        "operator": "perturb"})
            entry["lineage_family"] = family
            entry["ladder_action"] = "PERTURB"
            return entry
        return None

    def _recombine_candidate(self, used):
        """把其它已评估配置的单个参数值并入历史最优配置（单点重组）。"""
        reference = self._local_reference()
        self._reset_perturb_if_new_base(reference)
        if not reference or reference.get("config") is None:
            return None
        base = dict(reference["config"])
        family = self._family(base)
        donors = []
        for entry in self._served_candidates:
            if entry.get("cost") is None or entry.get("slot") == reference.get("slot"):
                continue
            config = entry.get("config") or {}
            if self._family(config) != family:
                continue
            donors.append((float(entry["cost"]), entry["slot"], config))
        if not donors:
            return None
        donors.sort(key=lambda item: item[0])
        for _, donor_slot, donor in donors[:5]:
            names = [name for name in donor
                     if name in self._local_param_names(donor)
                     and name in base and donor[name] != base.get(name)]
            for name in names:
                key = (donor_slot, name)
                if key in self._recombine_tried:
                    continue
                try:
                    executable = self._executable(base, {name: donor[name]})
                except Exception:  # noqa: BLE001
                    continue
                fingerprint = self._fingerprint(executable)
                if fingerprint in used:
                    continue
                self._recombine_tried.add(key)
                entry = self._make_candidate(
                    "RECOMBINE", family, executable,
                    parent=reference if reference.get("slot") else None,
                    note=f"重组 {name}: {base.get(name)} -> {donor[name]}（来自 {donor_slot}）",
                    detail={"param": name, "from": base.get(name),
                            "to": donor[name], "donor_slot": donor_slot,
                            "operator": "recombine"})
                entry["lineage_family"] = family
                entry["ladder_action"] = "RECOMBINE"
                return entry
        return None

    def _edge_candidate(self, used):
        """沿地形块邻域边做单参数移动（知识引导的局部算子）。

        把历史最优配置落到激活块的节点上，取该节点出边中**期望下降**
        （Δz < 0）且可用的边，按“符号一致率 → |Δz|”排序，把目标桶的代表
        值写回当前配置。只改这条边涉及的参数（及其守卫开关），因此仍然是
        单参数移动；与随机扰动相比，方向来自其它数据集上的实测落差。
        """
        reference = self._local_reference()
        if not reference or reference.get("config") is None:
            return None
        base = dict(reference["config"])
        family = self._family(base)
        if not family or not self._landscape.task_ok(family):
            return None
        block = self._activate_family(family)
        context = self._block_context(block, "same_family", base)
        node_key = (context.get("current_node") or {}).get("node")
        if not node_key:
            return None
        combo = (context.get("current_node") or {}).get("combo") or {}
        if not combo:
            return None
        landscape_id = context.get("landscape_id")
        modules = self._stage2_modules()

        candidates = []
        for edge in context.get("edges") or []:
            if edge.get("src") != node_key or not edge.get("usable"):
                continue
            dz = float(edge.get("dz") or 0.0)
            if dz >= 0:
                continue
            candidates.append(edge)
        candidates.sort(key=lambda edge: (float(edge.get("sign_agreement") or 0.0),
                                          -float(edge.get("dz") or 0.0)))

        for edge in candidates:
            marker = (landscape_id, edge.get("edge_id"), reference.get("slot"))
            if marker in self._edge_tried:
                continue
            target = self._target_node(block, family, edge.get("dst"))
            if target is None:
                continue
            config, notes = modules["instantiate"].apply_combo(
                family, target["combo"], base, self._landscape, self.cs)
            if config is None:
                continue
            # 只取这条边真正改变的那个参数（以及它的守卫开关）。apply_combo
            # 会把组合里的每个参数都改写成桶代表值，若不裁剪，同一桶内的
            # 数值也会被顺手改掉，就不是“单参数移动”了。
            dst_combo = target["combo"]
            edge_params = [name for name in dst_combo
                           if combo.get(name) != dst_combo.get(name)]
            keys = []
            for name in edge_params:
                keys.append(f"{family}__{name}")
                spec = self._landscape.spec(family, name) or {}
                guard = spec.get("guard")
                if guard and str(spec.get("kind")) == "mixed":
                    keys.append(f"{family}__{guard.get('param')}")
            changes = {name: config[name] for name in keys
                       if name in config and base.get(name) != config.get(name)}
            if not changes:
                continue
            try:
                executable = self._executable(base, changes)
            except Exception:  # noqa: BLE001 - 非法改动直接跳过
                continue
            if self._family(executable) != family:
                continue
            fingerprint = self._fingerprint(executable)
            if fingerprint in used:
                continue
            self._edge_tried.add(marker)
            changed = [name for name in changes if not name.endswith("_mode")]
            param = changed[0] if changed else next(iter(changes))
            try:
                dz = float(edge.get("dz"))
            except (TypeError, ValueError):
                dz = None
            entry = self._make_candidate(
                "EDGE", family, executable,
                parent=reference if reference.get("slot") else None,
                note=(f"地形边 {param}: {base.get(param)} -> {changes.get(param)}"
                      f"（{edge.get('param')}"
                      + (f", Δz={dz:+.3f}" if dz is not None else "")
                      + f", 一致率 {float(edge.get('sign_agreement') or 0):.2f}）"),
                detail={"param": param, "from": base.get(param),
                        "to": changes.get(param), "operator": "edge",
                        "changed": sorted(changes),
                        "edge_param": edge.get("param"), "dz": dz,
                        "sign_agreement": edge.get("sign_agreement"),
                        "n_sources": edge.get("n_sources"),
                        "landscape_id": landscape_id,
                        "base_node": node_key, "target_node": edge.get("dst"),
                        "notes": notes})
            entry["lineage_block"] = landscape_id
            entry["lineage_family"] = family
            entry["ladder_action"] = "EDGE"
            return entry
        return None

    def _target_node(self, block, family, key):
        """激活块里按节点键取目标节点；键缺失时按桶编码重建组合。"""
        nodes = (block or {}).get("nodes") or {}
        node = nodes.get(key)
        if node is not None:
            return node
        params = sorted(self._landscape.active_params(family))
        text = str(key or "")
        if not text or len(text.split(",")) != len(params):
            return None
        return {"combo": dict(zip(params, text.split(","))),
                "n_records": 0, "mean_z": 0.0, "percentile": None}

    def _terrain_candidate(self, used):
        """不用 LLM 的地形边兜底：沿最优族的地形块生成一个近邻组合。"""
        modules = self._stage2_modules()
        reference = self._current_reference()
        base = dict(reference["config"]) if reference else None
        family = self._family(base) if base else None
        if not family or not self._landscape.task_ok(family):
            family = next(iter(self._landscape.families_for_task()), None)
        if not family:
            return None
        block = self._activate_family(family)
        config, detail = modules["instantiate"].deterministic_fallback(
            block, self._landscape, self.cs, None, used)
        if config is None:
            return None
        entry = self._make_candidate(
            "TERRAIN", family, config,
            note="地形边兜底",
            detail={"operator": "terrain", "base_node": detail.get("base_node"),
                    "landscape_id": block["landscape_id"]})
        entry["lineage_block"] = block["landscape_id"]
        entry["lineage_family"] = family
        entry["ladder_action"] = "TERRAIN"
        return entry

    def _mutate_value(self, hp, value, rng, scale=None):
        """按超参数类型生成一个“只改这一项”的新值；无可用改动时返回 None。"""
        if scale is None:
            scale = float(self._stage2_options.get("perturb_scale", 0.5))
        if isinstance(hp, Constant):
            return None
        if isinstance(hp, (UniformFloatHyperparameter, NormalFloatHyperparameter)):
            lower, upper = float(hp.lower), float(hp.upper)
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                return None
            current = float(value if value is not None else hp.default_value)
            if current > 0 and lower > 0:
                candidate = current * math.exp(rng.gauss(0.0, scale))
            else:
                candidate = current + rng.gauss(0.0, scale * (upper - lower))
            candidate = min(upper, max(lower, candidate))
            q = getattr(hp, "q", None)
            if q:
                candidate = round(candidate / q) * q
                candidate = min(upper, max(lower, candidate))
            return None if abs(candidate - current) < 1e-12 else float(candidate)
        if isinstance(hp, (UniformIntegerHyperparameter, NormalIntegerHyperparameter)):
            lower, upper = int(hp.lower), int(hp.upper)
            if lower >= upper:
                return None
            current = int(round(float(value if value is not None else hp.default_value)))
            if current > 0 and lower > 0:
                candidate = current * math.exp(rng.gauss(0.0, scale))
            else:
                candidate = current + rng.gauss(0.0, max(1.0, scale * (upper - lower)))
            candidate = int(round(min(upper, max(lower, candidate))))
            if candidate == current:
                step = 1 if rng.random() < 0.5 else -1
                candidate = min(upper, max(lower, current + step))
            return None if candidate == current else candidate
        if isinstance(hp, OrdinalHyperparameter):
            sequence = list(hp.sequence)
            try:
                position = sequence.index(value)
            except ValueError:
                return None
            options = [item for item in sequence
                       if (item < value) == (rng.random() < 0.5)] or sequence
            options = [item for item in options if item != value]
            return options[rng.randrange(len(options))] if options else None
        if isinstance(hp, CategoricalHyperparameter):
            choices = [choice for choice in hp.choices if choice != value]
            if not choices or rng.random() < 0.5:
                return None
            return choices[rng.randrange(len(choices))]
        return None

    def _activation(self, family: str) -> dict:
        if family in self._current_activated:
            return self._current_activated[family]
        return self._activate_family(family)

    def _fallback_cross_family(self, same_family: str) -> str:
        options = [family for family in self._landscape.families_for_task()
                   if family != same_family]
        if not options:
            return same_family
        attempts = self._family_attempts
        options.sort(key=lambda family: (attempts.get(family, 0), family))
        return options[0]

    # v5：族排行榜的小样本收缩强度与同族连用上限。
    _LEADERBOARD_SHRINK = 3.0
    _SAME_FAMILY_MAX_STREAK = 3

    def _family_leaderboard(self) -> list[dict]:
        """按族汇总已验证结果，供 LLM 做族仲裁。

        ``cost`` 是内层验证损失（越小越好）。``score`` 用全局均值做收缩，
        避免“只试过 1 次就领先”的小样本噪声压过“试了 10 次且稳定”的族。
        """
        buckets: dict[str, dict] = {}
        for entry in self._served_candidates:
            family = entry.get("family") or self._family(entry.get("config") or {})
            if not family:
                continue
            bucket = buckets.setdefault(family, {"n": 0, "costs": [], "failed": 0})
            bucket["n"] += 1
            cost = entry.get("cost")
            if cost is None or not math.isfinite(float(cost)):
                bucket["failed"] += 1
                continue
            bucket["costs"].append(float(cost))
        all_costs = [cost for bucket in buckets.values() for cost in bucket["costs"]]
        if not all_costs:
            return []
        global_mean = sum(all_costs) / len(all_costs)
        rows = []
        for family, bucket in buckets.items():
            costs = bucket["costs"]
            if not costs:
                rows.append({"family": family, "n": bucket["n"], "n_valid": 0,
                             "n_failed": bucket["failed"], "best_cost": None,
                             "median_cost": None, "last_costs": [], "score": None})
                continue
            k = self._LEADERBOARD_SHRINK
            ordered = sorted(costs)
            rows.append({
                "family": family, "n": bucket["n"],
                "n_valid": len(costs), "n_failed": bucket["failed"],
                "best_cost": round(min(costs), 6),
                "median_cost": round(ordered[len(ordered) // 2], 6),
                "last_costs": [round(value, 6) for value in costs[-3:]],
                "score": round((sum(costs) + k * global_mean)
                               / (len(costs) + k), 6),
            })
        rows.sort(key=lambda row: (row["score"] is None,
                                   row["score"] if row["score"] is not None
                                   else math.inf, row["family"]))
        return rows

    def _choose_same_family(self, current_config) -> Optional[str]:
        """v5：决定本轮 ``same_family`` 深化哪个族。

        顺序：LLM 上一轮指定的族（需对当前任务合法）→ 族排行榜第一名。
        同一个族连续深化超过 ``_SAME_FAMILY_MAX_STREAK`` 轮时强制换到排行榜
        里第一个不同的合法族，避免“首轮选中某个族后十轮不动”。
        """
        legal = [family for family in self._landscape.families_for_task()
                 if self._landscape.task_ok(family)]
        if not legal:
            return None
        ranked = [row["family"] for row in self._family_leaderboard()
                  if row["family"] in legal and row.get("score") is not None]
        if not ranked:
            seed = self._family(current_config) if current_config else None
            ranked = [seed] if seed in legal else list(legal)
        if self._same_family_streak >= self._SAME_FAMILY_MAX_STREAK:
            for family in ranked:
                if family != self._last_same_family:
                    self._next_same_family = None
                    return family
        wanted = self._next_same_family
        if wanted in legal:
            return wanted
        return ranked[0]

    def _history_context(self) -> dict:
        best = self._best or {}
        recent = [{key: entry.get(key) for key in
                   ("slot", "action", "family", "cost", "note")}
                  for entry in self._served_candidates[-6:]]
        context = {
            "best_cost": best.get("cost"),
            "best_family": best.get("family"),
            "best_config": best.get("config"),
            "family_attempts": dict(sorted(self._family_attempts.items())),
            "recent_trials": recent,
            "task_layer": self._task_ledger.summary() if self._task_ledger else None,
        }
        if bool((self._stage2_options or {}).get("llm_family_choice")):
            context["family_leaderboard"] = self._family_leaderboard()
            context["same_family_current"] = self._last_same_family
        return context

    # ══════════════════════════════════════════════════════════════════
    #  tell：在线任务层
    # ══════════════════════════════════════════════════════════════════
    def tell(self, info, value, save: bool = True) -> None:
        candidate = self._inflight
        self._inflight = None
        if candidate is None:
            return
        cost = getattr(value, "cost", None)
        status = str(getattr(value, "status", "SUCCESS") or "SUCCESS").upper()
        valid = (isinstance(cost, (int, float)) and not isinstance(cost, bool)
                 and math.isfinite(float(cost)) and status == "SUCCESS")
        block_id = candidate.get("lineage_block")
        node = None
        if block_id:
            activated = self._activated_by_id.get(block_id)
            if activated is None and block_id.startswith("composite|"):
                # 复合块 id 里含来源列表；按族重新激活一次即可复现。
                family = candidate.get("lineage_family")
                activated = self._activate_family(family) if family else None
            if activated is not None:
                node = self._landscape.combo_from_config(
                    activated, dict(candidate["config"]))
                if node is None or node not in activated["nodes"]:
                    node, _ = self._landscape.nearest_node(activated, node)
        self._lineage_by_slot[candidate["slot"]] = block_id

        if self._task_ledger is not None:
            self._task_ledger.add(
                float(cost) if valid else None, block_id=block_id, node=node,
                family=candidate.get("family", ""), slot=candidate["slot"],
                config=dict(candidate["config"]), status=status)

        improved = False
        if valid:
            cost = float(cost)
            self._cost_by_slot[candidate["slot"]] = cost
            if cost < self._best.get("cost", math.inf):
                improved = True
                self._best = {"slot": candidate["slot"], "cost": cost,
                              "config": dict(candidate["config"]),
                              "family": candidate["family"],
                              "lineage_block": block_id, "node": node}
        # v5 队列耐心：只看**队列条目**是否刷新最优——局部算子赢了不代表队列
        # 还有信息量，所以只有 QUEUE 动作的改进才重置计数。
        # 关闭还需要第二个条件：局部流至少改进过一次。v4.3@50 的 35 条轨迹里
        # 11 个数据集（obesity/cpu_act/house_16H/qsar-oral…）局部流一次都没赢过，
        # 对它们关掉队列等于直接放弃唯一的收益来源。
        patience = int((self._stage2_options or {}).get("queue_patience") or 0)
        if patience and not self._queue_closed:
            action = str(candidate.get("action", "")).upper()
            if action == "QUEUE":
                if improved:
                    self._queue_stale = 0
                else:
                    self._queue_stale += 1
            elif improved and action != "INITIAL":
                self._local_improved = True
            if self._queue_stale >= patience and self._local_improved:
                self._queue_closed = True
        self._evaluated.add(candidate["fingerprint"])
        family = candidate["family"]
        self._family_attempts[family] = self._family_attempts.get(family, 0) + 1
        self._family_tried.add(family)
        self._served_candidates.append({
            "slot": candidate["slot"], "action": candidate["action"],
            "family": family, "rule_id": candidate.get("rule_id"),
            "parent_slot": candidate.get("parent_slot"),
            "cost": float(cost) if valid else None,
            "status": status, "round": candidate["round"],
            "note": candidate.get("note", ""), "config": dict(candidate["config"]),
            "detail": dict(candidate.get("detail") or {}),
            # FREE 的示例块要写出“这条配置来自哪个源数据集”，队列条目在
            # _next_queue_candidate 里带上了 source_dataset，其余为 None。
            "source_dataset": candidate.get("source_dataset"),
            "lineage_block": block_id, "node": node,
        })
        self._update_stage2_diagnostics()

    # ══════════════════════════════════════════════════════════════════
    #  审计
    # ══════════════════════════════════════════════════════════════════
    def _update_stage2_diagnostics(self):
        if not self._stage2_ready:
            return
        actions = Counter(entry["action"] for entry in self._served_candidates)
        audit = dict(getattr(self, "_stage2_audit", {}))
        audit.update({
            "progress": {
                "served": self._served,
                "budget": int(self.exp_config.max_iterations),
                "rounds_started": self._round_index,
                "pending": len(self._pending),
                "queue_position": self._ladder_queue_pos,
                "queue_size": len(self._queue),
                "coverage_served": self._coverage_served,
                "coverage_position": self._coverage_pos,
                "coverage_plan": len(self._coverage_plan),
                "coverage_synthesized": sum(
                    1 for item in self._coverage_plan
                    if item.get("kind") == "family"),
                "policy": (self._stage2_options or {}).get("policy", "terrain"),
                "queue_stale": self._queue_stale,
                "queue_closed": self._queue_closed,
                "local_improved": self._local_improved,
                "free_served": self._free_served,
                "free_quota": int((self._stage2_options or {}).get("n_free") or 0),
                "ladder_stats": dict(self._ladder_stats),
            },
            # FREE 的成败全部记账：接受率是判断“LLM 自由提议是否真的能
            # 产出可执行配置”的唯一证据，不能只看最终分数。
            "free_log": list(self._free_log),
            "free_status": dict(Counter(row.get("status", "unknown")
                                        for row in self._free_log)),
            "free_changed": [row.get("n_changed") for row in self._free_log
                             if row.get("status") == "accepted"],
            "action_counts": dict(actions),
            "n_unique_configs": len(self._evaluated),
            "best": ({key: self._best.get(key) for key in
                      ("slot", "cost", "family", "config", "lineage_block", "node")}
                     if self._best else None),
            "task_layer": (self._task_ledger.summary()
                           if self._task_ledger is not None else None),
            # llm_calls 是“发起过几轮生成”，不是调用失败的次数；失败轮
            # 在降级模式下同样会进入 _round_log（带 llm_error），中止模式
            # 则直接抛错，不会再产出审计。
            "llm_calls": len(self._round_log),
            "llm_failures": sum(1 for record in self._round_log
                                if record.get("llm_error")),
            "pre_specified_family": self._pre_specified_family,
            "activations": list(self._activation_log),
            "rounds": list(self._round_log),
            "round_stats": [{
                "round": record.get("round"),
                "phase": record.get("phase"),
                "expected": sum((record.get("expected_modes") or {}).values()),
                "modes": dict(record.get("expected_modes") or {}),
                "pending": record.get("pending"),
                "llm_mode": record.get("llm_mode"),
                "llm_error": record.get("llm_error"),
            } for record in self._round_log],
            "family_attempts": dict(sorted(self._family_attempts.items())),
            "trials": [{key: entry.get(key) for key in
                        ("slot", "action", "family", "cost", "status", "round",
                         "note", "lineage_block", "node")}
                       for entry in self._served_candidates],
        })
        safe = _json_safe(audit)
        self.diagnostics["second_stage_config_optimization"] = safe
        self.diagnostics["second_stage"] = safe
        if isinstance(getattr(self, "recommendation", None), dict):
            self.recommendation["second_stage_config_optimization"] = safe

    # ── v5：最终选择去偏（方案 2）────────────────────────────────────
    def selection_hint(self) -> Optional[dict]:
        """把“最终该在哪个族里选”交给 runner，而不是直接指定一个配置。

        优化器只拿到主指标（accuracy / MSE），看不到 runner 用于打破平局的
        log_loss / MAE，所以这里只输出**族约束**，由 runner 在该族内沿用原有
        的 (loss, secondary) 口径挑点。这样既不改变其它方法的行为，也不会
        引入“同分但次级指标更差”的选择。

        ``selection_rule=argmin``（默认）返回 None，完全退回原口径。
        """
        self._ensure_stage2()
        options = self._stage2_options or {}
        if str(options.get("selection_rule") or "argmin") != "support":
            return None
        trials: list[tuple[float, str]] = []
        for entry in self._served_candidates:
            cost = entry.get("cost")
            if cost is None or not math.isfinite(float(cost)):
                continue
            family = entry.get("family") or self._family(entry.get("config") or {})
            if family:
                trials.append((float(cost), family))
        if not trials:
            return None
        costs = sorted(cost for cost, _ in trials)
        best = costs[0]
        median = costs[len(costs) // 2]
        band = float(options.get("selection_band", 0.02))
        # 容差带以“中位代价 − 最优代价”为标尺，因此对 MSE、accuracy 误差、
        # MAE 这类量纲不同的主指标都成立；全并列时 tol == best。
        tol = best + band * max(0.0, median - best)
        support: dict[str, int] = {}
        best_by_family: dict[str, float] = {}
        for cost, family in trials:
            if cost > tol:
                continue
            support[family] = support.get(family, 0) + 1
            best_by_family[family] = min(
                best_by_family.get(family, math.inf), cost)
        if not support:
            return None
        ranked = sorted(support, key=lambda name: (-support[name],
                                                   best_by_family[name], name))
        family = ranked[0]
        return {
            "rule": "support",
            "family": family,
            "support": dict(sorted(support.items(), key=lambda kv: (-kv[1], kv[0]))),
            "best": best,
            "median": median,
            "tol": tol,
            "n_in_band": sum(support.values()),
            "n_trials": len(trials),
        }


def _safe_name(value: Any) -> str:
    text = str(value or "dataset")
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in text)[-60:]
