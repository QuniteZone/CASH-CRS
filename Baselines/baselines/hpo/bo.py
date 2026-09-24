"""
贝叶斯优化 (BO)。

高斯过程代理模型 + UCB 采集函数。

"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    Constant,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from ConfigSpace.hyperparameters import Hyperparameter

from baselines.hpo.base import HPO
from baselines.core.types import TrialInfo, TrialValue




class _ConfigurationEncoder:
    """Encode ConfigSpace configurations into finite GP features."""

    def __init__(self, cs):
        self._specs: list[tuple[Hyperparameter, str, Any]] = []
        self._feature_size = 0
        for hp in cs.get_hyperparameters():
            if isinstance(hp, CategoricalHyperparameter):
                width = len(hp.choices)
                self._specs.append((hp, "categorical", width))
                self._feature_size += width + 1
            elif isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
                self._specs.append((hp, "numeric", None))
                self._feature_size += 2
            else:
                self._specs.append((hp, "constant", None))
                self._feature_size += 2

    def transform(self, configs: list[Configuration]) -> np.ndarray:
        rows = [self._transform_one(config) for config in configs]
        return np.asarray(rows, dtype=float).reshape(len(rows), self._feature_size)

    def _transform_one(self, config: Configuration) -> list[float]:
        values = dict(config)
        features: list[float] = []
        for hp, kind, width in self._specs:
            if hp.name not in values:
                features.extend([0.0] * (width if kind == "categorical" else 1))
                features.append(0.0)
                continue

            value = values[hp.name]
            if kind == "categorical":
                one_hot = [0.0] * width
                index = next(
                    (i for i, choice in enumerate(hp.choices)
                     if choice == value or str(choice) == str(value)),
                    None,
                )
                if index is None:
                    raise ValueError(f"Unknown value {value!r} for {hp.name}")
                one_hot[index] = 1.0
                features.extend(one_hot)
            elif kind == "numeric":
                span = float(hp.upper - hp.lower)
                normalized = 0.5 if span == 0 else (float(value) - hp.lower) / span
                features.append(normalized)
            else:
                features.append(0.0)
            features.append(1.0)
        return features


@dataclasses.dataclass
class BayesianOptimization(HPO):
    """基于高斯过程代理和 UCB 采集的贝叶斯优化。

    使用 ``n_warmup`` 个随机配置初始化 GP，然后切换到基于 UCB 的采集。
    """

    n_warmup: int = 30
    kappa: float = 2.576                    # UCB 探索-利用权衡系数
    n_candidate_samples: int = 10000        # 采集优化的候选样本数

    _gp: Optional[GaussianProcessRegressor] = None
    _encoder: Optional[_ConfigurationEncoder] = None
    _warmup_configs: list = dataclasses.field(default_factory=list)
    _warmup_idx: int = 0

    def __post_init__(self):
        self._gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5),
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=self.exp_config.random_state,
        )
        self._encoder = _ConfigurationEncoder(self.cs)
        if self.n_warmup > 0:
            sampled = self.cs.sample_configuration(size=self.n_warmup)
            self._warmup_configs = sampled if isinstance(sampled, list) else [sampled]
        else:
            self._warmup_configs = []
        self._warmup_idx = 0

    def ask(self) -> TrialInfo:
        # ── 预热阶段: 返回预先采样的配置 ──
        if self._warmup_idx < len(self._warmup_configs):
            config = self._warmup_configs[self._warmup_idx]
            self._warmup_idx += 1
            return TrialInfo(config=config, seed=self.exp_config.random_state)

        # ── 优化阶段: GP + UCB ──
        config = self._optimize()
        return TrialInfo(config=config, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """BO 通过 history 对象从结果中学习。"""
        # 所有学习都在 ask() 中通过 history 完成，此处无需额外操作。
        pass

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
