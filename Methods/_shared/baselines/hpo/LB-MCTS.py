"""LB-MCTS —— Tree-Structured Synergy of LLMs and BO for Efficient CASH.

论文：Xu et al., "Tree-Structured Synergy of Large Language Models and Bayesian
Optimization for Efficient CASH", NeurIPS 2026 (arXiv:2601.12355)。
官方实现：NeurIPS supplementary ``LB-MCTS_codes/`` 中的 ``LLMMABOptimizer``。

本文件是**在本项目统一 ask/tell 协议下的复现**，不是官方 mindware 代码的移植：
- 搜索空间使用 ``baselines/core/search_space.py`` 的统一 ConfigurationSpace
  （``__choice__`` + ``<algo>__<hp>``），而不是 mindware 的 ``algorithm`` +
  ``<algo>:<hp>``；
- 评估、切分、选优、落盘全部由 ``evaluation/runner.py`` 负责，本类只做提案；
- LLM 调用复用 ``baselines/core/llm_client.call_llm``，空间描述 / 输出校验复用
  ``baselines/hpo/llm_cash.py`` 的 ``describe_search_space`` /
  ``build_models_skeleton`` / ``build_configuration``。

相对论文的必要适配（论文的方法假设与项目基准不同，报告中必须如实说明）：

1. **每算法 warmup 数**：论文默认 3/算法；本项目分类 22 / 回归 18 个算法、
   预算 100/300。若照搬 3/算法，100 次预算会被 warmup 吃掉 60% 以上。本实现
   默认 ``n_warmup_per_algo=1``，并支持 ``warmup_policy="coverage"``：先保证每个
   被根节点选中的算法至少有 1 个初始配置，再进入 PUCT 分配。设为 3 即可得到
   论文的 warmup 强度（但只建议在 8 算法/300 次设置下使用）。
2. **回溯奖励**：按论文公式 ``r = [y_new - y_best]^+ / |y_best|``，而不是官方
   代码里的离散 1.0/0.1/0.01 奖励。
3. **p_BO**：按论文 ``max(eps, (tau+1)/2)``，用 5 折 CV 的 Kendall tau；官方
   代码用的是 pairwise concordance 且没有 eps 下界。
4. **代理模型**：每算法独立 GP + EI；类别维采用序数编码（与项目 ``bo.py``
   一致），不是论文的 Hamming 核。小样本下序数编码更稳，但这是与论文的差异。
5. **无 rollout**：与论文一致，playout 就是 runner 的真实评估，不做模拟。

可用 ``alternative_mode`` 做消融：``adaptive`` / ``fixed_0.5`` / ``pure_bo`` /
``pure_llm``；``use_stm`` / ``use_reflection`` 可关闭。
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from typing import Any, Optional

import numpy as np
from scipy.stats import kendalltau, norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Hyperparameter, Kernel, Matern
from sklearn.model_selection import KFold

from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    ConfigurationSpace,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from baselines.core.llm_client import LLMClientError, call_llm, extract_json
from baselines.core.search_space import build_search_space
from baselines.core.types import TrialInfo, TrialValue
from baselines.core.utils import get_logger
from baselines.hpo.base import HPO
from baselines.hpo.llm_cash import (
    build_configuration,
    build_models_skeleton,
    describe_search_space,
    is_tunable,
)

log = get_logger()

# ── 模块级 LLM 配置（与 AMG / LLM-CASH 相同的套路）──
LLM_API_KEY = ""
LLM_BASE_URL = ""
LLM_MODEL = ""
LLM_TEMPERATURE = 0.8
# deepseek-flash 是推理模型：512 token 可能全被 reasoning 吃掉，content 为空。
# 2048 是实测能稳定返回 JSON 的下限附近；若仍为空，_propose_llm 会再放大重试。
LLM_MAX_TOKENS = 16384
LLM_TIMEOUT = 300
LLM_MAX_RETRIES = 3


def configure(
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: Optional[int] = None,
    max_retries: Optional[int] = None,
) -> None:
    """由 ``core.config.configure_llm_module`` 调用；只写非空值。"""
    global LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE
    global LLM_MAX_TOKENS, LLM_TIMEOUT, LLM_MAX_RETRIES
    if api_key:
        LLM_API_KEY = str(api_key)
    if base_url:
        LLM_BASE_URL = str(base_url)
    if model:
        LLM_MODEL = str(model)
    if temperature is not None:
        LLM_TEMPERATURE = float(temperature)
    if max_tokens is not None:
        LLM_MAX_TOKENS = int(max_tokens)
    if timeout is not None:
        LLM_TIMEOUT = int(timeout)
    if max_retries is not None:
        LLM_MAX_RETRIES = int(max_retries)


# 论文 Table 1 的 8 个算法（映射到本项目 registry 的名字）。
# 分类用 linear_model（= LogisticRegression），回归用 ridge（= Ridge）；
# 其余 6 个共用。
_PAPER_CLS_ALGOS = (
    "catboost", "gradient_boosting", "lightgbm", "xgboost",
    "adaboost", "random_forest", "linear_model", "extra_trees",
)
_PAPER_RGS_ALGOS = (
    "catboost", "gradient_boosting", "lightgbm", "xgboost",
    "adaboost", "random_forest", "ridge", "extra_trees",
)


# ══════════════════════════════════════════════════════════════════════════
#  树节点
# ══════════════════════════════════════════════════════════════════════════


class _Node:
    """CASH 树节点。

    Algo 节点（``config is None``）是根的子节点；HP 节点是 Algo 节点的后代。
    每个节点保存论文要求的 N / R / y_best，另外记录 LLM 展开状态。
    """

    __slots__ = (
        "node_id", "algo", "parent", "config", "perf", "strategy", "proposer",
        "reflection", "children", "visits", "value", "best", "explored",
        "exploited", "warmups",
    )

    def __init__(
        self,
        node_id: int,
        algo: str,
        parent: Optional["_Node"] = None,
        config: Optional[Configuration] = None,
        perf: float = -math.inf,
        strategy: str = "",
        proposer: str = "",
    ):
        self.node_id = node_id
        self.algo = algo
        self.parent = parent
        self.config = config
        self.perf = float(perf)
        self.strategy = strategy
        self.proposer = proposer
        self.reflection = ""
        self.children: list["_Node"] = []
        self.visits = 0
        self.value = 0.0
        self.best = -math.inf
        self.explored = 0
        self.exploited = 0
        self.warmups = 0

    # 便于日志/审计
    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.node_id,
            "algo": self.algo,
            "perf": None if not math.isfinite(self.perf) else self.perf,
            "strategy": self.strategy,
            "proposer": self.proposer,
            "visits": self.visits,
            "value": self.value,
            "best": None if not math.isfinite(self.best) else self.best,
            "children": len(self.children),
        }


# ══════════════════════════════════════════════════════════════════════════
#  每算法编码器
# ══════════════════════════════════════════════════════════════════════════


class _AlgoEncoder:
    """把一个算法的活跃超参数编码成定长向量。

    ``transform(..., mixed=False)``：数值 [0,1] + 类别序数 [0,1]，用于默认的
    Matern 代理；``transform(..., mixed=True)``：数值 [0,1] + 类别**整数索引**，
    供论文的 Matérn × Hamming 混合核使用。
    """

    def __init__(self, cs: ConfigurationSpace, algo: str):
        self.prefix = algo + "__"
        self.hps = [
            hp for hp in cs.values()
            if hp.name.startswith(self.prefix) and is_tunable(hp)
        ]
        self.hps.sort(key=lambda hp: hp.name)
        self.algo = algo
        self.num_hps = [hp for hp in self.hps if self._is_numeric(hp)]
        self.cat_hps = [hp for hp in self.hps if hasattr(hp, "choices")]
        self.n_num = len(self.num_hps)
        self.n_cat = len(self.cat_hps)

    @property
    def dim(self) -> int:
        return max(1, len(self.hps))

    @staticmethod
    def _is_numeric(hp) -> bool:
        return hasattr(hp, "lower") and hasattr(hp, "upper")

    def transform(self, configs, mixed: bool = False) -> np.ndarray:
        if isinstance(configs, Configuration):
            configs = [configs]
        if mixed:
            rows = [self._one_mixed(cfg) for cfg in configs]
            if not rows:
                return np.empty((0, max(1, self.n_num + self.n_cat)))
            return np.asarray(rows, dtype=float)
        rows = [self._one(cfg) for cfg in configs]
        if not rows:
            return np.empty((0, self.dim))
        return np.asarray(rows, dtype=float).reshape(len(rows), self.dim)

    def _one(self, config: Configuration) -> list[float]:
        values = dict(config)
        row: list[float] = []
        for hp in self.hps:
            value = values.get(hp.name, hp.default_value)
            row.append(self._encode(hp, value))
        return row or [0.0]

    def _one_mixed(self, config: Configuration) -> list[float]:
        """数值维在前、类别维（整数索引）在后，顺序与 _MixedKernel 一致。"""
        values = dict(config)
        row: list[float] = []
        for hp in self.num_hps:
            row.append(self._encode(hp, values.get(hp.name, hp.default_value)))
        for hp in self.cat_hps:
            row.append(self._encode_cat(hp, values.get(hp.name, hp.default_value)))
        return row or [0.0]

    @staticmethod
    def _encode_cat(hp, value) -> float:
        choices = list(hp.choices)
        if len(choices) <= 1:
            return 0.0
        return float(next(
            (i for i, choice in enumerate(choices)
             if choice == value or str(choice) == str(value)),
            0,
        ))

    @staticmethod
    def _encode(hp, value) -> float:
        if hasattr(hp, "choices"):
            choices = list(hp.choices)
            count = len(choices)
            if count <= 1:
                return 0.0
            idx = next(
                (i for i, choice in enumerate(choices)
                 if choice == value or str(choice) == str(value)),
                0,
            )
            return float(idx) / float(count - 1)
        if hasattr(hp, "lower") and hasattr(hp, "upper"):
            lower, upper = float(hp.lower), float(hp.upper)
            if upper <= lower:
                return 0.0
            try:
                v = float(value)
            except (TypeError, ValueError):
                v = float(hp.default_value)
            if getattr(hp, "log", False) and lower > 0 and v > 0:
                return float(np.clip(
                    (math.log(v) - math.log(lower)) /
                    (math.log(upper) - math.log(lower)), 0.0, 1.0))
            return float(np.clip((v - lower) / (upper - lower), 0.0, 1.0))
        return 0.0


# ══════════════════════════════════════════════════════════════════════════
#  论文混合核：Matérn-5/2（连续）× Hamming（类别）
# ══════════════════════════════════════════════════════════════════════════


class _MixedKernel(Kernel):
    """Matérn-5/2（前 n_num 维）× Hamming（后 n_cat 维）的乘积核。

    两个 length_scale 都是可优化超参数；实现 ``eval_gradient``，让 sklearn
    的 GP 用 L-BFGS 拟合核参数（对应论文用 OpenBox 拟合 Hamming/Matern 核）。
    类别维输入是整数索引矩阵，Hamming 距离取“不匹配列的比例”。
    """

    def __init__(self, n_num: int, n_cat: int, nu: float = 2.5,
                 matern_length_scale: float = 1.0,
                 hamming_length_scale: float = 1.0,
                 length_scale_bounds=(1e-2, 1e3)):
        self.n_num = int(n_num)
        self.n_cat = int(n_cat)
        self.nu = float(nu)
        self.matern_length_scale = float(matern_length_scale)
        self.hamming_length_scale = float(hamming_length_scale)
        self.length_scale_bounds = length_scale_bounds

    # sklearn Kernel 的 clone/get_params/theta 依赖构造函数签名的属性
    def get_params(self, deep=True):
        return {
            "n_num": self.n_num,
            "n_cat": self.n_cat,
            "nu": self.nu,
            "matern_length_scale": self.matern_length_scale,
            "hamming_length_scale": self.hamming_length_scale,
            "length_scale_bounds": self.length_scale_bounds,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    @property
    def hyperparameters(self):
        return [
            Hyperparameter("matern_length_scale", "numeric",
                           self.length_scale_bounds),
            Hyperparameter("hamming_length_scale", "numeric",
                           self.length_scale_bounds),
        ]

    def __call__(self, X, Y=None, eval_gradient=False):
        Y_was_none = Y is None
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Y = X if Y is None else np.atleast_2d(np.asarray(Y, dtype=float))
        n, m = X.shape[0], Y.shape[0]
        Xn, Xc = X[:, :self.n_num], X[:, self.n_num:]
        Yn, Yc = Y[:, :self.n_num], Y[:, self.n_num:]

        if self.n_num > 0:
            matern = Matern(
                length_scale=self.matern_length_scale, nu=self.nu,
                length_scale_bounds=self.length_scale_bounds)
            if eval_gradient:
                # sklearn 的 Matern 只支持 Y=None 时的梯度；GP 拟合正是这样调用。
                Km, dKm = matern(
                    Xn, None if Y_was_none else Yn, eval_gradient=True)
                dKm = dKm[..., 0]
            else:
                Km = matern(Xn, Yn)
                dKm = np.zeros((n, m))
        else:
            Km = np.ones((n, m))
            dKm = np.zeros((n, m))

        if self.n_cat > 0:
            distance = np.mean(
                Xc[:, None, :] != Yc[None, :, :], axis=2, dtype=float)
            scale = max(self.hamming_length_scale, 1e-12)
            Kh = np.exp(-distance / scale)
            dKh = Kh * distance / scale if eval_gradient else np.zeros((n, m))
        else:
            Kh = np.ones((n, m))
            dKh = np.zeros((n, m))

        K = Km * Kh
        if not eval_gradient:
            return K
        # 两个超参的顺序与 self.hyperparameters 一致：
        # [log matern_length_scale, log hamming_length_scale]
        grad = np.stack([dKm * Kh, Km * dKh], axis=-1)
        return K, grad

    def diag(self, X):
        return np.ones(np.atleast_2d(X).shape[0])

    def is_stationary(self):
        return False


# ══════════════════════════════════════════════════════════════════════════
#  主类
# ══════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class LBMCTS(HPO):
    """LB-MCTS 的 ask/tell 实现。"""

    # ── 算法参数 ──
    fidelity: str = "adapted"                # adapted / paper
    n_warmup_per_algo: int = 1
    warmup_policy: str = "coverage"          # coverage / lazy / none
    c_puct: float = 1.414
    n_candidates: int = 32
    local_ratio: float = 0.5
    use_llm: bool = True
    use_reflection: bool = True
    use_stm: bool = True
    stm_top_k: int = 5
    stm_similarity: str = "gp_kernel"        # gp_kernel / euclidean
    kernel_mode: str = "mixed"               # mixed / ordinal
    hamming_length_scale: float = 1.0
    leaf_policy: str = "paper"               # paper / deepest
    paper_algorithm_filter: bool = False
    p_bo_eps: float = 0.05
    p_bo_update_every: int = 5
    alternative_mode: str = "adaptive"       # adaptive / fixed_0.5 / pure_bo / pure_llm
    gp_alpha: float = 1.0e-3
    gp_n_restarts: int = 1
    use_algo_prior: bool = True
    prior_samples: int = 8
    temperature: float = LLM_TEMPERATURE
    max_tokens: int = LLM_MAX_TOKENS
    timeout: int = LLM_TIMEOUT
    max_retries: int = LLM_MAX_RETRIES
    model: str = ""
    api_base: str = ""
    training_data: Any = None

    # ── 运行时状态（dataclass 字段，便于日志；不参与构造）──
    _rng: Any = dataclasses.field(default=None, repr=False, compare=False)
    _algos: list = dataclasses.field(default_factory=list, repr=False, compare=False)
    _algo_nodes: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    _sub_cs: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    _encoders: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    _obs: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    _p_bo: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    _episodes: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    _pending: Optional[dict] = dataclasses.field(default=None, repr=False, compare=False)
    _gp_cache: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)
    _perf_values: list = dataclasses.field(default_factory=list, repr=False, compare=False)
    _perf_min: float = dataclasses.field(default=math.inf, repr=False, compare=False)
    _perf_max: float = dataclasses.field(default=-math.inf, repr=False, compare=False)
    _total_visits: int = dataclasses.field(default=0, repr=False, compare=False)
    _node_counter: int = dataclasses.field(default=0, repr=False, compare=False)
    _llm_calls: int = dataclasses.field(default=0, repr=False, compare=False)
    _llm_failures: int = dataclasses.field(default=0, repr=False, compare=False)
    _llm_available: bool = dataclasses.field(default=False, repr=False, compare=False)
    _api_key: str = dataclasses.field(default="", repr=False, compare=False)
    _model: str = dataclasses.field(default="", repr=False, compare=False)
    _api_base: str = dataclasses.field(default="", repr=False, compare=False)
    _columns_cache: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)

    # ── 初始化 ──────────────────────────────────────────────────────────

    def __post_init__(self):
        self.alternative_mode = str(self.alternative_mode).lower()
        if self.alternative_mode not in {"adaptive", "fixed_0.5", "pure_bo", "pure_llm"}:
            raise ValueError(
                f"Unknown alternative_mode={self.alternative_mode!r}; "
                "use adaptive / fixed_0.5 / pure_bo / pure_llm")
        self.warmup_policy = str(self.warmup_policy).lower()
        if self.warmup_policy not in {"coverage", "lazy", "none"}:
            raise ValueError(
                f"Unknown warmup_policy={self.warmup_policy!r}; "
                "use coverage / lazy / none")
        if self.warmup_policy == "none":
            self.n_warmup_per_algo = 0

        self.fidelity = str(self.fidelity).lower()
        if self.fidelity not in {"adapted", "paper"}:
            raise ValueError(
                f"Unknown fidelity={self.fidelity!r}; use adapted / paper")
        self.kernel_mode = str(self.kernel_mode).lower()
        if self.kernel_mode not in {"ordinal", "mixed"}:
            raise ValueError(
                f"Unknown kernel_mode={self.kernel_mode!r}; use ordinal / mixed")
        self.stm_similarity = str(self.stm_similarity).lower()
        if self.stm_similarity not in {"euclidean", "gp_kernel"}:
            raise ValueError(
                f"Unknown stm_similarity={self.stm_similarity!r}; "
                "use euclidean / gp_kernel")
        self.leaf_policy = str(self.leaf_policy).lower()
        if self.leaf_policy not in {"deepest", "paper"}:
            raise ValueError(
                f"Unknown leaf_policy={self.leaf_policy!r}; use deepest / paper")

        # fidelity=paper：确保四个实现组件走论文口径，并把 warmup 提到 3。
        # **不改变算法集**：主表/验证默认都在本项目 22/18 空间上跑；
        # 只有显式设置 paper_algorithm_filter=true 才过滤到论文 8 算法。
        if self.fidelity == "paper":
            self.kernel_mode = "mixed"
            self.stm_similarity = "gp_kernel"
            self.use_algo_prior = True
            self.leaf_policy = "paper"
            self.n_warmup_per_algo = max(int(self.n_warmup_per_algo), 3)

        self._rng = np.random.RandomState(int(self.exp_config.random_state))
        choices = self.cs["__choice__"].choices
        self._algos = [str(c) for c in choices]
        if self.paper_algorithm_filter:
            if str(self.exp_config.task_type) == "regression":
                allowed = _PAPER_RGS_ALGOS
            else:
                allowed = _PAPER_CLS_ALGOS
            filtered = [algo for algo in self._algos if algo in allowed]
            if filtered:
                self._algos = filtered
            else:
                log.warning(
                    "LB-MCTS: paper_algorithm_filter 未匹配到任何算法；"
                    "保留完整空间。当前算法: %s", self._algos)
        self._algo_nodes = {
            algo: _Node(node_id=self._next_id(), algo=algo)
            for algo in self._algos
        }
        self._obs = {algo: [] for algo in self._algos}
        self._p_bo = {algo: float(self.p_bo_eps) for algo in self._algos}
        self._episodes = {algo: [] for algo in self._algos}

        opts = dict(self.exp_config.method_options or {})
        self.temperature = float(opts.get("temperature", self.temperature))
        self.max_tokens = int(opts.get("max_tokens", self.max_tokens))
        self.timeout = int(opts.get("timeout", self.timeout))
        self.max_retries = int(opts.get("max_retries", self.max_retries))
        self.model = str(self.model or opts.get("model") or LLM_MODEL or "")
        self.api_base = str(self.api_base or opts.get("api_base") or LLM_BASE_URL or "")

        key = (
            LLM_API_KEY
            or os.environ.get("LB_MCTS_API_KEY", "")
            or os.environ.get("DEEPSEEK_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
        )
        self._api_key = key
        self._model = self.model
        self._api_base = self.api_base
        self._llm_available = bool(self.use_llm and key and self._model)
        if self.use_llm and not self._llm_available:
            log.warning(
                "LB-MCTS: 未检测到可用 LLM（model=%r, key_set=%s）；"
                "将退化为纯 BO/随机提案。设置 DEEPSEEK_API_KEY 或 "
                "LB_MCTS_API_KEY 可启用 LLM。",
                self._model, bool(key))

        log.info(
            "LB-MCTS init: algos=%d, budget=%d, n_warmup=%d, warmup_policy=%s, "
            "mode=%s, llm=%s, stm=%s, reflection=%s",
            len(self._algos), self.exp_config.max_iterations,
            self.n_warmup_per_algo, self.warmup_policy,
            self.alternative_mode, self._llm_available,
            self.use_stm, self.use_reflection)

    def _next_id(self) -> int:
        self._node_counter += 1
        return self._node_counter

    # ── 空间/编码 ──────────────────────────────────────────────────────

    def _sub_space(self, algo: str) -> Optional[ConfigurationSpace]:
        if algo not in self._sub_cs:
            try:
                self._sub_cs[algo] = build_search_space(
                    include=[algo],
                    seed=self.history.seed,
                    task_type=self.exp_config.task_type,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("LB-MCTS: 构建 %s 子空间失败: %s", algo, exc)
                self._sub_cs[algo] = None
        return self._sub_cs[algo]

    def _encoder(self, algo: str) -> _AlgoEncoder:
        if algo not in self._encoders:
            self._encoders[algo] = _AlgoEncoder(self.cs, algo)
        return self._encoders[algo]

    def _columns(self, algo: str) -> list[str]:
        if algo not in self._columns_cache:
            skeleton = build_models_skeleton(self.cs, [algo])
            self._columns_cache[algo] = list(
                skeleton["models"][algo]["columns"])
        return list(self._columns_cache[algo])

    def _suffix(self, algo: str, config: Configuration) -> dict[str, Any]:
        prefix = algo + "__"
        return {
            key[len(prefix):]: value
            for key, value in dict(config).items()
            if key.startswith(prefix)
        }

    def _to_global(self, algo: str, values: dict[str, Any]) -> Optional[Configuration]:
        """把 ``{hp_suffix: value}`` 构造成统一空间中的 Configuration。"""
        columns = self._columns(algo)
        row = [values.get(column) for column in columns]
        try:
            config, _status, _rejected = build_configuration(
                self.cs, algo, columns, row)
        except Exception:  # noqa: BLE001
            config = None
        if config is not None:
            return config
        try:
            return Configuration(self.cs, values={
                "__choice__": algo,
                **{f"{algo}__{key}": value for key, value in values.items()},
            })
        except Exception:  # noqa: BLE001
            return None

    def _random_config(self, algo: str) -> Configuration:
        sub = self._sub_space(algo)
        if sub is not None:
            try:
                cfg = sub.sample_configuration()
                try:
                    return Configuration(self.cs, values=dict(cfg))
                except Exception:  # noqa: BLE001
                    converted = self._to_global(algo, self._suffix(algo, cfg))
                    if converted is not None:
                        return converted
            except Exception as exc:  # noqa: BLE001
                log.debug("LB-MCTS: 子空间采样失败 (%s): %s", algo, exc)
        # 最后兜底：全局空间拒绝采样
        for _ in range(1000):
            cfg = self.cs.sample_configuration()
            if str(cfg.get("__choice__")) == algo:
                return cfg
        return self.cs.sample_configuration()

    # ── GP / EI ────────────────────────────────────────────────────────

    def _new_gp(self, algo: str) -> GaussianProcessRegressor:
        encoder = self._encoder(algo)
        if self.kernel_mode == "mixed" and (encoder.n_num + encoder.n_cat) > 0:
            kernel = _MixedKernel(
                n_num=encoder.n_num, n_cat=encoder.n_cat, nu=2.5,
                hamming_length_scale=self.hamming_length_scale)
            # 已实现 eval_gradient，sklearn 会像论文一样拟合两个 length_scale。
            return GaussianProcessRegressor(
                kernel=kernel,
                alpha=float(self.gp_alpha),
                normalize_y=True,
                n_restarts_optimizer=max(0, int(self.gp_n_restarts)),
                random_state=int(self.exp_config.random_state),
            )
        return GaussianProcessRegressor(
            kernel=Matern(nu=2.5),
            alpha=float(self.gp_alpha),
            normalize_y=True,
            n_restarts_optimizer=max(0, int(self.gp_n_restarts)),
            random_state=int(self.exp_config.random_state),
        )

    def _fit_gp(self, algo: str):
        obs = self._obs.get(algo) or []
        n = len(obs)
        cached = self._gp_cache.get(algo)
        if cached is not None and cached[0] == n:
            return cached[1], cached[2], cached[3]
        if n < 2:
            self._gp_cache[algo] = (n, None, None, None)
            return None, None, None
        configs = [item[0] for item in obs]
        y = np.asarray([item[1] for item in obs], dtype=float)
        if not np.all(np.isfinite(y)) or np.ptp(y) <= 1e-12:
            self._gp_cache[algo] = (n, None, None, None)
            return None, None, None
        try:
            X = self._encoder(algo).transform(
                configs, mixed=self.kernel_mode == "mixed")
            gp = self._new_gp(algo).fit(X, y)
        except Exception as exc:  # noqa: BLE001
            log.debug("LB-MCTS: %s GP 拟合失败: %s", algo, exc)
            self._gp_cache[algo] = (n, None, None, None)
            return None, None, None
        self._gp_cache[algo] = (n, gp, y, X)
        return gp, y, X

    def _all_hp_nodes(self, algo: str) -> list[_Node]:
        """返回该算法子树中所有带配置的 HP 节点（论文的局部采样基座池）。"""
        out: list[_Node] = []
        stack = list(self._algo_nodes[algo].children)
        while stack:
            node = stack.pop()
            if node.config is not None:
                out.append(node)
            stack.extend(node.children)
        return out

    def _ei_candidates(
        self, algo: str, base: Optional[_Node] = None,
    ) -> Optional[tuple[Configuration, _Node]]:
        """构造随机 + 多基座局部候选池，用 EI 选一个，并返回其父节点。

        论文的 BO 局部采样把**每个 HP 节点**都当作 basic configuration；
        只从一个基座扰动会让树退化成一条链。这里从子树中随机抽多个基座，
        每个各扰动一次，保证 BO 也能产生分支。
        """
        gp, y, _ = self._fit_gp(algo)
        candidates: list[Configuration] = []
        parents: list[_Node] = []
        n_total = max(2, int(self.n_candidates))
        n_local = int(round(
            n_total * float(np.clip(self.local_ratio, 0, 1))))
        algo_node = self._algo_nodes[algo]

        if base is not None and base.config is not None and n_local > 0:
            cfg = self._local_config(algo, base.config)
            if cfg is not None:
                candidates.append(cfg)
                parents.append(base)

        nodes = self._all_hp_nodes(algo)
        remaining_local = max(0, n_local - len(candidates))
        if nodes and remaining_local > 0:
            k = min(len(nodes), remaining_local)
            chosen = self._rng.choice(len(nodes), size=k, replace=False)
            for idx in np.atleast_1d(chosen):
                node = nodes[int(idx)]
                cfg = self._local_config(algo, node.config)
                if cfg is not None:
                    candidates.append(cfg)
                    parents.append(node)

        while len(candidates) < n_total:
            candidates.append(self._random_config(algo))
            parents.append(algo_node)
        if not candidates:
            return None

        if gp is None or y is None or len(y) < 2:
            idx = int(self._rng.randint(len(candidates)))
            return candidates[idx], parents[idx]

        try:
            Xc = self._encoder(algo).transform(
                candidates, mixed=self.kernel_mode == "mixed")
            mu, std = gp.predict(Xc, return_std=True)
        except Exception:  # noqa: BLE001
            return None
        mu = np.asarray(mu, dtype=float).ravel()
        std = np.asarray(std, dtype=float).ravel()
        if not np.any(np.isfinite(mu)):
            return None
        best = float(np.max(y))
        sigma = np.where(np.isfinite(std) & (std > 1e-12), std, 1e-12)
        z = (mu - best) / sigma
        ei = (mu - best) * norm.cdf(z) + sigma * norm.pdf(z)
        ei = np.where(np.isfinite(ei), ei, -math.inf)
        if not np.any(np.isfinite(ei)):
            return None
        idx = int(np.nanargmax(ei))
        return candidates[idx], parents[idx]

    def _local_config(self, algo: str, base: Configuration) -> Optional[Configuration]:
        values = dict(base)
        encoder = self._encoder(algo)
        tunable = encoder.hps
        if not tunable:
            return None
        k = int(self._rng.randint(1, min(3, len(tunable)) + 1))
        picked = self._rng.choice(len(tunable), size=k, replace=False)
        for idx in np.atleast_1d(picked):
            hp = tunable[int(idx)]
            current = values.get(hp.name, hp.default_value)
            if hasattr(hp, "choices"):
                choices = [c for c in hp.choices
                           if c != current and str(c) != str(current)]
                if choices:
                    values[hp.name] = choices[int(self._rng.randint(len(choices)))]
                continue
            if not (hasattr(hp, "lower") and hasattr(hp, "upper")):
                continue
            lower, upper = float(hp.lower), float(hp.upper)
            if upper <= lower:
                continue
            current_norm = encoder._encode(hp, current)
            delta = float(self._rng.uniform(-0.20, 0.20))
            target = float(np.clip(current_norm + delta, 0.0, 1.0))
            if getattr(hp, "log", False) and lower > 0:
                value = math.exp(math.log(lower) + target * (math.log(upper) - math.log(lower)))
            else:
                value = lower + target * (upper - lower)
            if isinstance(hp, UniformIntegerHyperparameter):
                value = int(round(value))
            elif isinstance(hp, UniformFloatHyperparameter):
                value = float(value)
            values[hp.name] = value
        try:
            return Configuration(self.cs, values=values)
        except Exception:  # noqa: BLE001
            suffix = {
                key[len(algo) + 2:]: value
                for key, value in values.items()
                if key.startswith(algo + "__")
            }
            return self._to_global(algo, suffix)

    # ── 树选择 ────────────────────────────────────────────────────────

    def _norm_best(self, node: _Node) -> float:
        if not math.isfinite(node.best):
            return 0.0
        span = self._perf_max - self._perf_min
        if not math.isfinite(span) or span <= 1e-12:
            return 0.5
        return float(np.clip((node.best - self._perf_min) / span, 0.0, 1.0))

    def _q(self, node: _Node) -> float:
        if node.visits <= 0:
            return 0.0
        best = self._norm_best(node)
        improve = max(0.0, node.value / node.visits)
        return float(best * (1.0 + improve))

    def _puct(self, node: _Node, parent_visits: int, prior: float) -> float:
        bonus = float(self.c_puct) * float(prior) * math.sqrt(max(1, parent_visits))
        return self._q(node) + bonus / (1.0 + node.visits)

    def _algo_prior(self) -> dict[str, float]:
        if not self.use_algo_prior:
            return {algo: 1.0 / len(self._algos) for algo in self._algos}
        means: dict[str, Optional[float]] = {}
        for algo in self._algos:
            gp, y, _ = self._fit_gp(algo)
            if gp is None:
                means[algo] = None
                continue
            try:
                sub = self._sub_space(algo)
                if sub is None:
                    means[algo] = None
                    continue
                n = max(1, int(self.prior_samples))
                sampled = sub.sample_configuration(size=n)
                sampled = sampled if isinstance(sampled, list) else [sampled]
                global_cfgs = []
                for cfg in sampled:
                    try:
                        global_cfgs.append(Configuration(self.cs, values=dict(cfg)))
                    except Exception:  # noqa: BLE001
                        continue
                if not global_cfgs:
                    means[algo] = None
                    continue
                X = self._encoder(algo).transform(
                    global_cfgs, mixed=self.kernel_mode == "mixed")
                mu = np.asarray(gp.predict(X), dtype=float).ravel()
                means[algo] = float(np.mean(mu)) if np.any(np.isfinite(mu)) else None
            except Exception:  # noqa: BLE001
                means[algo] = None
        finite = {a: m for a, m in means.items() if m is not None and math.isfinite(m)}
        if not finite:
            return {algo: 1.0 / len(self._algos) for algo in self._algos}
        values = np.asarray(list(finite.values()), dtype=float)
        # 数值稳定 softmax
        values = values - np.max(values)
        exp = np.exp(np.clip(values, -50, 50))
        total = float(np.sum(exp)) or 1.0
        prior = {algo: 1e-6 for algo in self._algos}
        for algo, value in zip(finite.keys(), exp / total):
            prior[algo] = float(value)
        norm = sum(prior.values()) or 1.0
        return {algo: value / norm for algo, value in prior.items()}

    def _select_algo(self) -> str:
        # 覆盖式 warmup：先保证每个算法至少被选中一次
        if self.warmup_policy == "coverage" and self.n_warmup_per_algo > 0:
            pending = [
                algo for algo in self._algos
                if self._algo_nodes[algo].warmups < self.n_warmup_per_algo
            ]
            if pending:
                prior = 1.0 / len(pending)
                scores = {
                    algo: self._puct(self._algo_nodes[algo], self._total_visits, prior)
                    + 1e-9 * self._rng.rand()
                    for algo in pending
                }
                return max(scores, key=scores.get)
        prior = self._algo_prior()
        scores = {
            algo: self._puct(self._algo_nodes[algo], self._total_visits, prior[algo])
            + 1e-9 * self._rng.rand()
            for algo in self._algos
        }
        return max(scores, key=scores.get)

    def _select_hp(self, algo: str, for_llm: bool = True) -> Optional[_Node]:
        """从 Algo 节点沿 HP 子树逐层 PUCT 下行，返回一个叶子节点。

        论文的 LLM 提案器是“递归应用 PUCT 直到未完全扩展的节点”；如果只
        在 Algo 的直接子节点里选，轨迹深度最多 2 层，学不到多步精化。这里
        按层下行，既保留 PUCT 的探索-利用，也让树真正长成轨迹树。
        """
        algo_node = self._algo_nodes[algo]
        current = algo_node
        if not current.children:
            return None
        guard = 0
        while guard < 10000:
            # 论文语义：LLM 只在“尚未完全扩展”的 HP 节点上扩展
            # （EXPLORATION / EXPLOITATION 至少缺一个）；已完全扩展的节点
            # 继续向下选。
            if (for_llm and self.leaf_policy == "paper"
                    and current is not algo_node
                    and current.config is not None
                    and (current.explored == 0 or current.exploited == 0)):
                return current
            if not current.children:
                return current
            prior = 1.0 / len(current.children)
            scores = {
                child.node_id: self._puct(child, current.visits, prior)
                + 1e-9 * self._rng.rand()
                for child in current.children
            }
            winner = max(scores, key=scores.get)
            current = next(
                child for child in current.children if child.node_id == winner)
            guard += 1
        return current

    def _choose_proposer(self, algo: str) -> str:
        if not self._llm_available:
            return "bo"
        if self.alternative_mode == "pure_bo":
            return "bo"
        if self.alternative_mode == "pure_llm":
            return "llm"
        if self.alternative_mode == "fixed_0.5":
            return "bo" if self._rng.rand() < 0.5 else "llm"
        return "bo" if self._rng.rand() < self._p_bo[algo] else "llm"

    @staticmethod
    def _directive(base: _Node) -> str:
        if base.explored <= 0:
            return "EXPLORATION"
        if base.exploited <= 0:
            return "EXPLOITATION"
        return "EXPLORATION" if base.explored <= base.exploited else "EXPLOITATION"

    # ── LLM 提案 ──────────────────────────────────────────────────────

    def _task_summary(self) -> str:
        n_samples = n_features = "?"
        if self.training_data is not None:
            try:
                X, y = self.training_data
                n_samples = len(y)
                n_features = int(getattr(X, "shape", [0, 0])[1])
            except Exception:  # noqa: BLE001
                pass
        return (
            f"dataset={self.exp_config.dataset}; "
            f"task_type={self.exp_config.task_type}; "
            f"metric={self.exp_config.metric}; "
            f"n_samples={n_samples}; n_features={n_features}")

    def _memory_text(self, algo: str, base: Optional[_Node]) -> str:
        if not self.use_stm:
            return "No historical trials available."
        episodes = self._episodes.get(algo) or []
        if not episodes:
            return "No historical trials available."
        encoder = self._encoder(algo)
        mixed = self.kernel_mode == "mixed"
        base_config = base.config if base is not None else None
        sims = [0.0] * len(episodes)

        def _euclidean_sims() -> list[float]:
            values = [0.0] * len(episodes)
            if base_config is None:
                return values
            try:
                base_vec = encoder.transform(base_config, mixed=mixed)[0]
            except Exception:  # noqa: BLE001
                return values
            for i, episode in enumerate(episodes):
                parent = episode.get("parent_config")
                if parent is None:
                    continue
                try:
                    vec = encoder.transform(parent, mixed=mixed)[0]
                    dist = float(np.linalg.norm(vec - base_vec))
                    values[i] = 1.0 / (1.0 + dist)
                except Exception:  # noqa: BLE001
                    values[i] = 0.0
            return values

        if base_config is not None and self.stm_similarity == "gp_kernel":
            gp, _y, _X = self._fit_gp(algo)
            if gp is None:
                sims = _euclidean_sims()
            else:
                valid = [
                    i for i, episode in enumerate(episodes)
                    if episode.get("parent_config") is not None
                ]
                if valid:
                    try:
                        Xp = encoder.transform(
                            [episodes[i]["parent_config"] for i in valid],
                            mixed=mixed)
                        Xb = encoder.transform([base_config], mixed=mixed)
                        values = np.asarray(
                            gp.kernel_(Xp, Xb), dtype=float).reshape(len(valid), -1)
                        for j, i in enumerate(valid):
                            sims[i] = float(np.clip(values[j, 0], 0.0, 1.0))
                    except Exception:  # noqa: BLE001
                        sims = _euclidean_sims()
        else:
            sims = _euclidean_sims()

        scored: list[dict[str, Any]] = []
        for episode, sim in zip(episodes, sims):
            item = dict(episode)
            item["sim"] = float(sim)
            scored.append(item)
        # Pareto：相似度与子配置性能都不被支配
        pareto: list[dict[str, Any]] = []
        for item in sorted(scored, key=lambda x: x["perf"], reverse=True):
            if any(other["sim"] >= item["sim"] and other["perf"] >= item["perf"]
                   for other in pareto):
                continue
            pareto.append(item)
        selected = pareto[: max(1, int(self.stm_top_k))]

        lines = ["## Informative historical trials"]
        for idx, item in enumerate(selected, 1):
            parent = self._suffix(algo, item["parent_config"]) if item.get("parent_config") is not None else None
            child = self._suffix(algo, item["config"])
            lines.append(f"### Trial {idx} ({item.get('proposer', 'unknown')})")
            if parent is not None:
                lines.append(
                    f"- parent: {json.dumps(parent, ensure_ascii=False, default=str)} "
                    f"perf={item.get('parent_perf')}")
            lines.append(
                f"- child: {json.dumps(child, ensure_ascii=False, default=str)} "
                f"perf={item.get('perf')}")
            reflection = str(item.get("reflection") or "").strip()
            if reflection:
                lines.append(f"- reflection: {reflection[:400]}")
        # 祖先轨迹（local memory）
        if base is not None:
            chain: list[_Node] = []
            current: Optional[_Node] = base
            while current is not None and current.parent is not None:
                chain.append(current)
                current = current.parent
            chain.reverse()
            if chain:
                lines.append("## Optimization trajectory (ancestors)")
                for node in chain[-5:]:
                    if node.config is None:
                        continue
                    lines.append(
                        f"- {json.dumps(self._suffix(algo, node.config), ensure_ascii=False, default=str)} "
                        f"perf={None if not math.isfinite(node.perf) else node.perf}")
        return "\n".join(lines)

    @staticmethod
    def _directive_text(directive: str) -> str:
        if directive == "WARMUP":
            return (
                "Propose a promising configuration from scratch. Focus on a "
                "configuration that is distinct from previous attempts while "
                "still likely to perform well.")
        if directive == "EXPLORATION":
            return (
                "Modify the basic configuration to explore new areas of the "
                "hyperparameter space. Make bold adjustments that introduce "
                "diversity and may uncover better regions.")
        return (
            "Refine and optimize the basic configuration to achieve peak "
            "performance. Make minor, incremental adjustments guided by "
            "successful historical trials.")

    def _prompt(self, algo: str, base: Optional[_Node], directive: str) -> str:
        columns = self._columns(algo)
        base_values = None
        if base is not None and base.config is not None:
            base_values = self._suffix(algo, base.config)
        parts = [
            "# Task",
            "Solve the Combined Algorithm Selection and Hyperparameter "
            "optimization (CASH) problem for the provided dataset.",
            self._task_summary(),
            f"Algorithm '{algo}' has been selected. Propose ONE complete "
            f"hyperparameter configuration for it.",
            "",
            "# Search space",
            describe_search_space(self.cs, [algo]),
            "",
            "# Basic configuration to build upon",
            json.dumps(base_values, ensure_ascii=False, default=str)
            if base_values is not None else "(none; this is an initialization)",
            "",
            "# Selective Tuning Memory",
            self._memory_text(algo, base),
            "",
            "# Directive",
            f"Your current strategic goal is {directive}. "
            + self._directive_text(directive),
            "",
            "# Required output",
            "Output a short rationale followed by one valid JSON object.",
            "Allowed parameter names (use exactly these keys, without the "
            f"'{algo}__' prefix): {json.dumps(columns, ensure_ascii=False)}",
            "Thought: <your reasoning>",
            "Action: {<parameter>: <value>, ...}",
        ]
        return "\n".join(parts)

    def _system_prompt(self) -> str:
        return (
            "You are an expert AutoML strategist. Your current role is "
            "Hyperparameter Tuner in a Combined Algorithm Selection and "
            "Hyperparameter optimization (CASH) task. You must respect the "
            "provided search space and output exactly one configuration.")

    def _parse_llm_config(self, algo: str, text: str) -> Optional[Configuration]:
        try:
            payload = extract_json(text)
        except Exception:  # noqa: BLE001
            payload = None
        if isinstance(payload, list):
            payload = payload[0] if payload else None
        if not isinstance(payload, dict):
            return None
        # 兼容 {"Action": {...}} / {"action": {...}} / LLM-CASH 的 models 结构
        for key in ("Action", "action", "configuration", "config"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                payload = nested
                break
        models = payload.get("models")
        if isinstance(models, dict) and isinstance(models.get(algo), dict):
            spec = models[algo]
            values = spec.get("values")
            columns = spec.get("columns") or self._columns(algo)
            if isinstance(values, list) and values and isinstance(values[0], list):
                payload = dict(zip(columns, values[0]))
        # 去掉前缀/算法名
        normalized: dict[str, Any] = {}
        for key, value in payload.items():
            if not isinstance(key, str):
                continue
            name = key
            for prefix in (algo + "__", algo + ":"):
                if name.startswith(prefix):
                    name = name[len(prefix):]
            if name in {"algorithm", "__choice__", "name", "model"}:
                continue
            normalized[name] = value
        if not normalized:
            return None
        allowed = set(self._columns(algo))
        if not (set(normalized) & allowed):
            return None
        return self._to_global(algo, normalized)

    def _propose_llm(
        self, algo: str, base: Optional[_Node], directive: str,
    ) -> tuple[Optional[Configuration], str]:
        if not self._llm_available:
            return None, ""
        prompt = self._prompt(algo, base, directive)
        text = ""
        try:
            text = call_llm(
                prompt,
                model=self._model,
                system_prompt=self._system_prompt(),
                api_key=self._api_key,
                base_url=self._api_base,
                temperature=float(self.temperature),
                max_tokens=int(self.max_tokens),
                timeout=int(self.timeout),
                max_retries=int(self.max_retries),
            )
            self._llm_calls += 1
        except LLMClientError as exc:
            self._llm_failures += 1
            log.warning("LB-MCTS: LLM 提案失败 (%s): %s", algo, exc)
            return None, ""
        except Exception as exc:  # noqa: BLE001
            self._llm_failures += 1
            log.warning("LB-MCTS: LLM 提案异常 (%s): %s", algo, exc)
            return None, ""

        # 推理模型的 reasoning 可能耗尽 max_tokens，导致 content 为空。
        if not text.strip():
            self._llm_failures += 1
            log.warning(
                "LB-MCTS: %s 的 LLM 回复为空（max_tokens=%d）；"
                "改用 %d 并只要求 JSON 重试一次",
                algo, int(self.max_tokens), max(4096, int(self.max_tokens)))
            retry_prompt = (
                prompt
                + "\n\n# Retry\nReturn ONLY the JSON object on the Action line. "
                  "Do not include any other text.")
            try:
                text = call_llm(
                    retry_prompt,
                    model=self._model,
                    system_prompt="You output exactly one JSON object.",
                    api_key=self._api_key,
                    base_url=self._api_base,
                    temperature=float(self.temperature),
                    max_tokens=max(4096, int(self.max_tokens)),
                    timeout=int(self.timeout),
                    max_retries=int(self.max_retries),
                )
                self._llm_calls += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("LB-MCTS: LLM 空回复重试失败 (%s): %s", algo, exc)
                return None, ""
            if not text.strip():
                return None, ""

        config = self._parse_llm_config(algo, text)
        if config is None:
            self._llm_failures += 1
            log.info("LB-MCTS: LLM 输出无法解析为合法配置，回退 BO/随机；"
                     "raw=%r", text[:500])
        thought = text.split("Action:", 1)[0].strip()[:800]
        return config, thought

    def _reflect(
        self,
        algo: str,
        base: Optional[_Node],
        config: Configuration,
        perf: float,
        strategy: str,
        thought: str,
    ) -> str:
        if strategy == "warmup":
            return "Warmup configuration."
        base_config = base.config if base is not None else None
        base_perf = base.perf if base is not None else -math.inf
        if (self.use_reflection and self._llm_available
                and base is not None and base_config is not None
                and math.isfinite(perf)):
            prompt = "\n".join([
                "# Task",
                self._task_summary(),
                f"Algorithm '{algo}' trial.",
                "Basic configuration: "
                + json.dumps(self._suffix(algo, base_config), ensure_ascii=False, default=str)
                + f" perf={base_perf}",
                "Resulting configuration: "
                + json.dumps(self._suffix(algo, config), ensure_ascii=False, default=str)
                + f" perf={perf}",
                "Original rationale: " + (thought or "(none)"),
                "# Required output",
                "In 2-4 sentences, explain what helped or hurt and what to "
                "adjust in future trials. Start with 'Reflection:'.",
            ])
            try:
                text = call_llm(
                    prompt,
                    model=self._model,
                    system_prompt=(
                        "You are an expert AutoML strategist acting as "
                        "Performance Analyst. Be quantitative and reusable."),
                    api_key=self._api_key,
                    base_url=self._api_base,
                    temperature=float(self.temperature),
                    max_tokens=min(4096, int(self.max_tokens)),
                    timeout=int(self.timeout),
                    max_retries=int(self.max_retries),
                )
                self._llm_calls += 1
                cleaned = text.strip()
                if cleaned:
                    return cleaned[:800]
            except Exception as exc:  # noqa: BLE001
                self._llm_failures += 1
                log.debug("LB-MCTS: LLM 反思失败: %s", exc)
        # 程序化反思
        if base_config is None:
            return f"Initial performance: {perf:.6f}."
        try:
            before = self._suffix(algo, base_config)
            after = self._suffix(algo, config)
            changed = [
                f"{key}: {before.get(key)} -> {value}"
                for key, value in after.items()
                if before.get(key) != value
            ][:6]
        except Exception:  # noqa: BLE001
            changed = []
        direction = "improved" if perf >= base_perf else "declined"
        detail = (" Changed parameters: " + ", ".join(changed) + ".") if changed else ""
        return f"Performance {direction} from {base_perf:.6f} to {perf:.6f}.{detail}"

    # ── p_BO ──────────────────────────────────────────────────────────

    def _update_p_bo(self, algo: str) -> None:
        obs = self._obs.get(algo) or []
        n = len(obs)
        if n < max(5, int(self.p_bo_update_every)):
            return
        if n % max(1, int(self.p_bo_update_every)) != 0:
            return
        y = np.asarray([item[1] for item in obs], dtype=float)
        if not np.all(np.isfinite(y)) or np.ptp(y) <= 1e-12:
            return
        try:
            X = self._encoder(algo).transform(
                [item[0] for item in obs], mixed=self.kernel_mode == "mixed")
            k = min(5, n)
            folds = KFold(n_splits=k, shuffle=True,
                          random_state=int(self.exp_config.random_state))
            pred = np.empty(n, dtype=float)
            for train_idx, val_idx in folds.split(X):
                gp = self._new_gp(algo).fit(X[train_idx], y[train_idx])
                pred[val_idx] = np.asarray(gp.predict(X[val_idx]), dtype=float).ravel()
            tau, _ = kendalltau(pred, y)
            if tau is None or not np.isfinite(tau):
                return
            p = max(float(self.p_bo_eps), (float(tau) + 1.0) / 2.0)
            self._p_bo[algo] = float(np.clip(p, self.p_bo_eps, 1.0))
            log.info("LB-MCTS: %s p_BO -> %.3f (tau=%.3f, n=%d)",
                     algo, self._p_bo[algo], float(tau), n)
        except Exception as exc:  # noqa: BLE001
            log.debug("LB-MCTS: %s p_BO 更新失败: %s", algo, exc)

    # ── ask / tell ────────────────────────────────────────────────────

    def ask(self) -> TrialInfo:
        if self._pending is not None:
            raise RuntimeError("LB-MCTS ask() called twice without tell()")
        algo = self._select_algo()
        algo_node = self._algo_nodes[algo]
        proposer = "random"
        strategy = ""
        parent: _Node = algo_node
        base: Optional[_Node] = None
        directive = ""
        thought = ""
        config: Optional[Configuration] = None

        if algo_node.warmups < int(self.n_warmup_per_algo):
            directive = "WARMUP"
            if self._llm_available:
                config, thought = self._propose_llm(algo, None, directive)
            if config is not None:
                proposer = "llm"
            else:
                config = self._random_config(algo)
                proposer = "random"
            strategy = "warmup"
            parent = algo_node
        else:
            proposer = self._choose_proposer(algo)
            if proposer == "bo":
                # BO 的局部采样从多个 HP 基座各扰动一次，选中的候选
                # 挂到它自己的基座下；这样树会分支，而不是一条链。
                picked = self._ei_candidates(algo, None)
                if picked is None:
                    config = self._random_config(algo)
                    parent = algo_node
                    base = None
                else:
                    config, parent = picked
                    base = (parent if parent is not algo_node
                            and parent.config is not None else None)
                strategy = "bo_local" if base is not None else "bo_random"
            else:
                base = self._select_hp(algo, for_llm=True)
                if base is None:
                    directive = "WARMUP"
                    config, thought = self._propose_llm(algo, None, directive)
                    strategy = "warmup"
                    parent = algo_node
                else:
                    directive = self._directive(base)
                    config, thought = self._propose_llm(algo, base, directive)
                    strategy = ("llm_explore" if directive == "EXPLORATION"
                                else "llm_exploit")
                    parent = base
                if config is None:
                    # LLM 失败：回退 BO/随机，保持预算不浪费
                    proposer = "bo"
                    picked = self._ei_candidates(algo, base)
                    if picked is None:
                        config = self._random_config(algo)
                        parent = algo_node
                        base = None
                    else:
                        config, parent = picked
                        base = (parent if parent is not algo_node
                                and parent.config is not None else None)
                    strategy = "bo_local" if base is not None else "bo_random"
                    directive = ""

        if config is None:
            config = self._random_config(algo)
            proposer = "random"
            strategy = strategy or "random"
            parent = parent or algo_node

        self._pending = {
            "algo": algo,
            "strategy": strategy,
            "proposer": proposer,
            "directive": directive,
            "parent": parent,
            "base": base,
            "thought": thought,
            "asked_at": len(self.history.targets) if self.history is not None else 0,
        }
        return TrialInfo(config=config, seed=int(self.exp_config.random_state))

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        pending = self._pending
        if pending is None:
            log.warning("LB-MCTS tell() without ask(); ignored")
            return
        self._pending = None
        algo = str(pending["algo"])
        strategy = str(pending["strategy"])
        base: Optional[_Node] = pending.get("base")
        parent: _Node = pending["parent"] or self._algo_nodes[algo]
        config = info.config
        ok = value.status == "SUCCESS" and math.isfinite(float(value.cost))
        perf = -float(value.cost) if ok else -math.inf

        node = _Node(
            node_id=self._next_id(), algo=algo, parent=parent,
            config=config, perf=perf, strategy=strategy,
            proposer=str(pending["proposer"]))
        parent.children.append(node)

        if strategy == "warmup":
            self._algo_nodes[algo].warmups += 1
        if strategy == "llm_explore" and base is not None:
            base.explored += 1
        elif strategy == "llm_exploit" and base is not None:
            base.exploited += 1

        self._backprop(node, perf)

        if ok:
            self._obs[algo].append((config, perf))
            self._perf_values.append(perf)
            self._perf_min = min(self._perf_min, perf)
            self._perf_max = max(self._perf_max, perf)
        else:
            log.info("LB-MCTS: trial failed for %s (%s); node kept with -inf",
                     algo, value.additional_info or value.status)

        reflection = self._reflect(
            algo, base, config, perf, strategy,
            str(pending.get("thought") or ""))
        node.reflection = reflection
        self._episodes[algo].append({
            "parent_config": base.config if base is not None else None,
            "parent_perf": base.perf if base is not None else -math.inf,
            "config": config,
            "perf": perf,
            "reflection": reflection,
            "strategy": strategy,
            "proposer": pending["proposer"],
        })

        if ok:
            self._update_p_bo(algo)

        log.info(
            "LB-MCTS trial %d | algo=%s strategy=%s proposer=%s perf=%s | "
            "algo_visits=%d p_BO=%.3f",
            self._total_visits, algo, strategy, pending["proposer"],
            ("-inf" if not math.isfinite(perf) else f"{perf:.6f}"),
            self._algo_nodes[algo].visits, self._p_bo[algo])

    def _backprop(self, node: _Node, perf: float) -> None:
        """按论文的逐节点相对改进奖励回溯：r_s = [y - y_best_s]^+ / |y_best_s|。"""
        current = node
        while current is not None:
            reward = 0.0
            if (math.isfinite(perf) and math.isfinite(current.best)
                    and perf > current.best):
                denom = abs(current.best) if abs(current.best) > 1e-12 else 1.0
                reward = (perf - current.best) / denom
            current.visits += 1
            current.value += reward
            if math.isfinite(perf):
                current.best = max(current.best, perf)
            current = current.parent
        self._total_visits += 1

    # ── 诊断 ──────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        return {
            "llm_available": self._llm_available,
            "llm_calls": self._llm_calls,
            "llm_failures": self._llm_failures,
            "total_visits": self._total_visits,
            "p_bo": {algo: round(value, 4) for algo, value in self._p_bo.items()},
            "warmups": {
                algo: self._algo_nodes[algo].warmups for algo in self._algos
            },
            "algo_visits": {
                algo: self._algo_nodes[algo].visits for algo in self._algos
            },
            "episodes": {
                algo: len(items) for algo, items in self._episodes.items()
                if items
            },
            "tree_size": self._node_counter,
            "perf_range": [
                None if not math.isfinite(self._perf_min) else self._perf_min,
                None if not math.isfinite(self._perf_max) else self._perf_max,
            ],
        }
