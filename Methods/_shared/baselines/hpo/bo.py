"""
贝叶斯优化 (BO)。

两种后端：

* ``backend="gp"``（默认）：高斯过程代理 + UCB 采集，适合小空间/调试；
* ``backend="smac"``：SMAC3 的随机森林代理 + 期望改进，适合本项目这种
  带条件、上百个超参数的空间。100 trial 的正式实验应使用 SMAC 后端。

默认仍为 ``gp``，以保持既有单元测试和单方法调试的向后兼容性；实验计划
通过 ``method_options.backend=smac`` 显式启用 SMAC。
"""

from __future__ import annotations

import dataclasses
import tempfile
from typing import Any, Optional

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from baselines.core.types import TrialInfo, TrialValue
from baselines.core.utils import derive_dataset_seed
from baselines.hpo.base import HPO


class _ConfigurationEncoder:
    """Compact encoding for conditional CASH spaces.

    Encoding *every* hyperparameter one-hot (the old implementation) produced
    ~440 features for 30--50 observations: the GP only saw noise.  This encoder
    keeps one slot per model selector plus two slots for each hyperparameter of
    the *selected* model, so the feature count stays around 40 and a small
    observation set remains usable.
    """

    def __init__(self, cs):
        self._cs = cs
        self._choices = [str(choice) for choice in cs["__choice__"].choices]
        self._choice_index = {name: i for i, name in enumerate(self._choices)}
        self._model_hps: dict[str, list] = {}
        for model in self._choices:
            prefix = model + "__"
            hps = [hp for hp in cs.values() if hp.name.startswith(prefix)]
            hps.sort(key=lambda hp: hp.name)
            self._model_hps[model] = hps
        self._max_hps = max((len(hps) for hps in self._model_hps.values()), default=0)
        self._feature_size = len(self._choices) + 2 * self._max_hps

    def transform(self, configs) -> np.ndarray:
        if isinstance(configs, Configuration):
            configs = [configs]
        rows = [self._transform_one(config) for config in configs]
        return np.asarray(rows, dtype=float).reshape(len(rows), self._feature_size)

    def _transform_one(self, config: Configuration) -> list[float]:
        values = dict(config)
        model = str(values.get("__choice__", ""))
        if model not in self._choice_index:
            model = self._choices[0] if self._choices else ""
        features = [0.0] * len(self._choices)
        if model in self._choice_index:
            features[self._choice_index[model]] = 1.0
        try:
            active = set(self._cs.get_active_hyperparameters(config))
        except Exception:  # pragma: no cover - ConfigSpace API guard
            active = set(values)

        hps = self._model_hps.get(model, [])
        for slot in range(self._max_hps):
            if slot >= len(hps):
                features.extend([0.0, 0.0])
                continue
            hp = hps[slot]
            if hp.name not in active:
                features.extend([0.0, 0.0])
                continue
            features.append(self._encode_value(hp, values[hp.name]))
            features.append(1.0)
        return features

    @staticmethod
    def _encode_value(hp, value) -> float:
        if isinstance(hp, CategoricalHyperparameter):
            count = len(hp.choices)
            if count <= 1:
                return 0.0
            index = next(
                (i for i, choice in enumerate(hp.choices)
                 if choice == value or str(choice) == str(value)),
                0,
            )
            return index / (count - 1)
        if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
            lower, upper = float(hp.lower), float(hp.upper)
            if upper <= lower:
                return 0.0
            if getattr(hp, "log", False) and lower > 0:
                normalized = ((np.log(float(value)) - np.log(lower))
                              / (np.log(upper) - np.log(lower)))
            else:
                normalized = (float(value) - lower) / (upper - lower)
            return float(np.clip(normalized, 0.0, 1.0))
        return 0.0


@dataclasses.dataclass
class BayesianOptimization(HPO):
    """贝叶斯优化。

    ``backend="smac"`` 时使用 SMAC3；``backend="gp"`` 时使用
    ``n_warmup`` 个随机配置初始化高斯过程，然后切换到 UCB 采集。
    """

    backend: str = "gp"
    n_warmup: int = 20
    kappa: float = 2.576                    # UCB 探索-利用权衡系数
    n_candidate_samples: int = 2000         # 采集优化的候选样本数
    gp_kernel_nu: float = 2.5               # Matern 核平滑度
    gp_alpha: float = 1e-3                  # GP 噪声项（离散验证损失不是无噪声的）
    gp_n_restarts_optimizer: int = 2        # 核超参数重启次数

    _gp: Optional[GaussianProcessRegressor] = None
    _encoder: Optional[_ConfigurationEncoder] = None
    _warmup_configs: list = dataclasses.field(default_factory=list)
    _warmup_idx: int = 0
    _smac: Any = None
    _smac_info: Any = None
    _smac_seed: int = 0

    def __post_init__(self):
        self.backend = str(self.backend).lower()
        if self.backend not in {"gp", "smac"}:
            raise ValueError(f"Unknown BO backend: {self.backend!r}; use 'gp' or 'smac'")
        if self.backend == "smac":
            self._init_smac()
            return

        self._gp = GaussianProcessRegressor(
            kernel=Matern(nu=self.gp_kernel_nu),
            alpha=self.gp_alpha,
            normalize_y=True,
            n_restarts_optimizer=self.gp_n_restarts_optimizer,
            random_state=self.exp_config.random_state,
        )
        self._encoder = _ConfigurationEncoder(self.cs)
        if self.n_warmup > 0:
            sampled = self.cs.sample_configuration(size=self.n_warmup)
            self._warmup_configs = sampled if isinstance(sampled, list) else [sampled]
        else:
            self._warmup_configs = []
        self._warmup_idx = 0

    def _init_smac(self):
        from smac import HyperparameterOptimizationFacade, Scenario

        seed = derive_dataset_seed(self.exp_config.random_state, self.exp_config.dataset)
        self._smac_seed = seed
        output_dir = tempfile.mkdtemp(prefix="smac_bo_")
        scenario = Scenario(
            self.cs,
            deterministic=True,
            n_trials=max(1, int(self.exp_config.max_iterations)),
            seed=seed,
            output_directory=output_dir,
        )
        # smac>=2.1 在 __init__ 里就要求 target_function 可调用（会立刻包成
        # TargetFunctionRunner），传 None 会直接 TypeError。我们只用 ask/tell
        # 由外层训练器评估配置，SMAC 侧不执行任何目标函数；这里给一个会在
        # 被调用时立刻报错的占位函数，确保误调用不会被静默忽略。
        def _unused_target(config, seed=0):
            raise RuntimeError(
                "SMAC 后端按 ask/tell 使用，不应调用 target_function"
            )

        self._smac = HyperparameterOptimizationFacade(
            scenario, _unused_target, overwrite=True, logging_level=False,
        )

    def ask(self) -> TrialInfo:
        if self._smac is not None:
            raw = self._smac.ask()
            self._smac_info = raw
            return TrialInfo(
                config=raw.config, seed=self._smac_seed,
                budget=float(getattr(raw, "budget", 0.0) or 0.0),
            )

        # ── 预热阶段: 返回预先采样的配置 ──
        if self._warmup_idx < len(self._warmup_configs):
            config = self._warmup_configs[self._warmup_idx]
            self._warmup_idx += 1
            return TrialInfo(config=config, seed=self.exp_config.random_state)

        # ── 优化阶段: GP + UCB ──
        config = self._optimize()
        return TrialInfo(config=config, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """GP 后端通过 history 学习；SMAC 后端需要把观测传回 facade。"""
        if self._smac is None:
            return
        if self._smac_info is None:
            raise RuntimeError("SMAC ask/tell called out of order")
        from smac.runhistory import TrialValue as SmacTrialValue
        from smac.runhistory.enumerations import StatusType

        ok = value.status == "SUCCESS" and np.isfinite(value.cost)
        self._smac.tell(self._smac_info, SmacTrialValue(
            cost=float(value.cost) if ok else 1e12,
            time=float(value.time or 0.0),
            status=StatusType.SUCCESS if ok else StatusType.CRASHED,
        ))
        self._smac_info = None

    # ──────────────────────────────────────────
    #  内部方法
    # ──────────────────────────────────────────

    def _optimize(self):
        """在观测数据上拟合 GP，然后通过 UCB 选出最佳候选。"""
        if self._encoder is None or self._gp is None:
            return self.cs.sample_configuration()

        configs = list(self.history.configs)
        targets_all = list(self.history.targets)
        targets = np.asarray([target.default for target in targets_all], dtype=float)
        valid_mask = np.asarray([
            target.status == "SUCCESS" and np.isfinite(target.default)
            for target in targets_all
        ], dtype=bool)
        configs = [config for config, valid in zip(configs, valid_mask) if valid]
        targets = targets[valid_mask]

        if len(targets) < 2:
            return self.cs.sample_configuration()

        train_x = self._encoder.transform(configs)
        candidates = self.cs.sample_configuration(size=self.n_candidate_samples)
        candidates = candidates if isinstance(candidates, list) else [candidates]
        if not candidates:
            return self.cs.sample_configuration()
        candidate_x = self._encoder.transform(candidates)

        try:
            # 取负 y 是因为 UCB 在此假设最大化；原始目标仍是最小化损失。
            self._gp.fit(train_x, -targets)
            mu, std = self._gp.predict(candidate_x, return_std=True)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return self.cs.sample_configuration()

        acq = mu + self.kappa * std
        if not np.any(np.isfinite(acq)):
            return self.cs.sample_configuration()
        return candidates[int(np.nanargmax(acq))]
