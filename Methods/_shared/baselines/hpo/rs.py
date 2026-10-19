"""
随机搜索 (RS) - 从搜索空间中随机采样配置，无需任何学习。
"""

from __future__ import annotations

import dataclasses

from baselines.hpo.base import HPO
from baselines.core.types import TrialInfo, TrialValue


@dataclasses.dataclass
class RandomSearch(HPO):
    """随机搜索基线。

    每次 ``ask()`` 调用时直接从搜索空间随机采样一个配置。
    """

    def ask(self) -> TrialInfo: # type: ignore
        """从搜索空间中随机采样一个配置。"""
        config = self.cs.sample_configuration()
        return TrialInfo(config=config, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """随机搜索不从结果中学习 — 空操作。[反馈学习，但rs不需要实现]"""
        pass
