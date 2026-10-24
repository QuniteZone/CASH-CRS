"""
Hyperband (HB) - 基于连续减半的多臂赌博机方法，使用 SMAC3 的 HyperbandFacade。
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Optional

from ConfigSpace import ConfigurationSpace

from baselines.hpo.base import HPO
from baselines.core.types import TrialInfo, TrialValue


@dataclasses.dataclass
class Hyperband(HPO):
    """通过 SMAC3 的 ``HyperbandFacade`` 实现 Hyperband。

    使用连续减半算法管理不同配置间的预算分配。需要 ``smac`` 包。
    """

    # 以下参数均可由 Config/methods/hb.yaml 的 method_options 覆盖。
    n_trials: int = 1
    deterministic: bool = True
    min_budget: int = 10
    max_budget: int = 100
    output_dir: Optional[str] = None
    n_configs: Optional[int] = None
    n_configs_per_hyperparameter: int = 10
    max_ratio: float = 0.25

    _optimizer: Optional["HyperbandFacade"] = None  # noqa: F821

    def __post_init__(self):
        from smac import Scenario, HyperbandFacade
        from smac.initial_design import RandomInitialDesign

        def _dummy_train(config=None, seed=None, budget=None):
            """占位函数 — 实际训练在主循环中完成。"""
            pass

        # 未显式配置时，SMAC 运行产物统一放到 Methods/_results/ 下。
        output_directory = self.output_dir or os.path.join(
            Path(__file__).resolve().parents[3], "_results", "outputs", "smac3"
        )
        scenario = Scenario(
            self.cs,
            deterministic=self.deterministic,
            n_trials=self.n_trials,
            min_budget=self.min_budget,
            max_budget=self.max_budget,
            seed=self.exp_config.random_state,
            output_directory=output_directory,
        )

        initial_design = RandomInitialDesign(
            scenario,
            n_configs=self.n_configs,
            n_configs_per_hyperparameter=self.n_configs_per_hyperparameter,
            max_ratio=self.max_ratio,
            additional_configs=None,
            seed=self.exp_config.random_state,
        )

        intensifier = HyperbandFacade.get_intensifier(scenario)

        self._optimizer = HyperbandFacade(
            scenario,
            _dummy_train,
            intensifier=intensifier,
            initial_design=initial_design,
            overwrite=True,
            logging_level=False,
        )

    def ask(self) -> TrialInfo:
        """从 SMAC 的 Hyperband 获取下一个配置。"""
        raw = self._optimizer.ask()
        return TrialInfo(
            config=raw.config,
            seed=raw.seed if hasattr(raw, "seed") else self.exp_config.random_state,
            budget=raw.budget if hasattr(raw, "budget") else 0.0,
        )

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """将最后一次评估的结果告知 SMAC。"""
        from smac.runhistory import TrialInfo as SmacTrialInfo
        from smac.runhistory import TrialValue as SmacTrialValue

        smac_info = SmacTrialInfo(
            config=info.config,
            seed=info.seed,
            budget=info.budget,
        )
        smac_value = SmacTrialValue(
            cost=value.cost,
            time=value.time,
        )
        self._optimizer.tell(smac_info, smac_value, save=save)
