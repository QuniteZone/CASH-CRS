"""
HPO 抽象基类 - 定义所有 HPO 方法必须实现的 ask/tell 接口。
"""

from __future__ import annotations

import abc
import dataclasses

from ConfigSpace import ConfigurationSpace

from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue
from baselines.core.history import TrialHistory


@dataclasses.dataclass
class HPO(abc.ABC):
    """所有 HPO 方法的抽象基类。

    每个方法实现 **ask/tell** 协议:
        config = optimizer.ask()      # 提议下一个配置
        value  = train(config)        # 评估该配置
        optimizer.tell(info, value)   # 反馈结果
    """

    history: TrialHistory
    cs: ConfigurationSpace
    exp_config: ExperimentConfig

    @abc.abstractmethod
    def ask(self) -> TrialInfo:
        """提议下一个待评估的配置。"""
        ...

    @abc.abstractmethod
    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """将评估结果反馈给优化器。"""
        ...
