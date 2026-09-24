"""
GA-HPO — 带剪枝策略的遗传算法超参数优化。

对应论文 Section 3.5: GA-HPO + Potential Priority + Fast-forward Initialization。

算法流程:
  1. 种群初始化 (Fast-forward Init + 随机采样)
  2. 评估 (外部: ask/tell)
  3. 进化 (选择 → 交叉 → 变异 → 精英保留)
  4. 重复直到代数上限
"""

from __future__ import annotations

import copy
import logging
import random
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    ConfigurationSpace,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from ..config import GAConfig

log = logging.getLogger(__name__)


@dataclass
class Individual:
    """GA 个体。"""
    config: Configuration
    fitness: Optional[float] = None  # Fscore, 越大越好


class GAHPO:
    """遗传算法超参数优化器。

    支持:
    - 带 Fast-forward Init 的种群初始化
    - 锦标赛选择
    - 均匀交叉 + 多项式变异
    - 精英保留
    - 窄化搜索空间 (Potential Priority)
    """

    def __init__(
        self,
        cs: ConfigurationSpace,
        ga_config: GAConfig = GAConfig(),
        seed: int = 42,
    ):
        self.cs = cs
        self.cfg = ga_config
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

        self.population: list[Individual] = []
        self.generation = 0
        self._is_initialized = False
        self._evaluated_count = 0  # 当前代已评估的个体数

    # ──────────────────────────────────────────────
    #  初始化种群
    # ──────────────────────────────────────────────

    def initialize_population(
        self,
        init_config: Optional[dict[str, Any]] = None,
    ) -> list[Configuration]:
        """初始化 GA 种群。

        使用 Fast-forward Initialization:
        - init_config_ratio 比例从历史配置附近采样
        - 其余随机采样

        Returns
        -------
        list[Configuration]
            待评估的配置列表。
        """
        pop_size = self.cfg.population_size
        population = []

        # Fast-forward 初始化部分
        if init_config is not None and self.cfg.init_from_history_ratio > 0:
            n_init = int(pop_size * self.cfg.init_from_history_ratio)
            for _ in range(n_init):
                config = self._config_from_dict_with_noise(init_config)
                population.append(config)

        # 随机填充剩余
        n_random = pop_size - len(population)
        for _ in range(n_random):
            config = self.cs.sample_configuration()
            population.append(config)

        self.population = [Individual(config=cfg) for cfg in population]
        self.generation = 0
        self._is_initialized = True
        self._evaluated_count = 0

        log.info(
            "GA population initialized: %d individuals (init_from_history=%d, random=%d)",
            pop_size, n_init if init_config else 0, n_random,
        )
        return [ind.config for ind in self.population]

    # ──────────────────────────────────────────────
    #  进化到下一代
    # ──────────────────────────────────────────────

    def evolve(self) -> list[Configuration]:
        """进化到下一代。

        必须在所有当前代个体评估完成后调用。

        Returns
        -------
        list[Configuration]
            新一代的配置列表。
        """
        if not self._is_initialized:
            raise RuntimeError("Population not initialized")

        # 提取 fitness
        fitness_values = [ind.fitness for ind in self.population]
        valid_fitness = [f for f in fitness_values if f is not None]

        if len(valid_fitness) < len(self.population):
            log.warning(
                "Evolving before all individuals evaluated (%d/%d have fitness)",
                len(valid_fitness), len(self.population),
            )

        # 精英保留
        n_elite = max(1, int(self.cfg.population_size * self.cfg.elite_ratio))
        elite_indices = self._tournament_selection_indices(
            fitness_values, n_elite, tournament_size=self.cfg.population_size,
        )
        elites = [copy.deepcopy(self.population[idx]) for idx in elite_indices]

        # 生成 offspring
        offspring = []
        while len(offspring) < self.cfg.population_size - n_elite:
            # 选择父母
            parent1_idx = self._tournament_select(fitness_values)
            parent2_idx = self._tournament_select(fitness_values)
            parent1 = self.population[parent1_idx].config
            parent2 = self.population[parent2_idx].config

            # 交叉
            child1, child2 = self._crossover(parent1, parent2)

            # 变异
            child1 = self._mutate(child1)
            child2 = self._mutate(child2)

            offspring.append(Individual(config=child1))
            if len(offspring) < self.cfg.population_size - n_elite:
                offspring.append(Individual(config=child2))

        # 新种群 = 精英 + offspring
        self.population = elites + offspring[:self.cfg.population_size - n_elite]
        self.generation += 1
        self._evaluated_count = 0

        log.info(
            "GA generation %d: population size=%d, elites=%d",
            self.generation, len(self.population), n_elite,
        )
        return [ind.config for ind in self.population]

    # ──────────────────────────────────────────────
    #  Ask/Tell 集成
    # ──────────────────────────────────────────────

    def get_next_config(self) -> Optional[Configuration]:
        """返回下一个待评估的配置 (用于 ask)。"""
        if not self._is_initialized:
            return None

        if self._evaluated_count >= len(self.population):
            # 当前代已全部评估
            return None

        config = self.population[self._evaluated_count].config
        return config

    def report_fitness(self, fitness: float) -> None:
        """报告评估结果 (用于 tell)。"""
        if self._evaluated_count < len(self.population):
            self.population[self._evaluated_count].fitness = fitness
            self._evaluated_count += 1

    def is_generation_complete(self) -> bool:
        """当前代是否已全部评估。"""
        return self._evaluated_count >= len(self.population)

    def get_best_config(self) -> Optional[Configuration]:
        """返回当前种群中的最优配置。"""
        valid = [ind for ind in self.population if ind.fitness is not None]
        if not valid:
            return None
        best = max(valid, key=lambda x: x.fitness)
        return best.config

    def get_best_fitness(self) -> float:
        """返回当前种群中的最优 fitness。"""
        valid = [ind.fitness for ind in self.population if ind.fitness is not None]
        return max(valid) if valid else -float("inf")

    # ──────────────────────────────────────────────
    #  GA 算子
    # ──────────────────────────────────────────────

    def _tournament_select(self, fitness_values: list) -> int:
        """锦标赛选择。"""
        return self._tournament_selection_indices(
            fitness_values, 1, self.cfg.tournament_size,
        )[0]

    def _tournament_selection_indices(
        self, fitness_values: list,
        n_select: int,
        tournament_size: int,
    ) -> list[int]:
        """锦标赛选择 (返回索引)。"""
        valid_indices = [i for i, f in enumerate(fitness_values) if f is not None]
        if not valid_indices:
            return random.sample(range(len(fitness_values)), min(n_select, len(fitness_values)))

        selected = []
        for _ in range(n_select):
            candidates = random.sample(
                valid_indices,
                min(tournament_size, len(valid_indices)),
            )
            # fitness 越大越好
            best = max(candidates, key=lambda i: fitness_values[i])
            selected.append(best)
        return selected

    def _crossover(
        self,
        parent1: Configuration,
        parent2: Configuration,
    ) -> tuple[Configuration, Configuration]:
        """均匀交叉。"""
        if random.random() > self.cfg.crossover_prob:
            return copy.deepcopy(parent1), copy.deepcopy(parent2)

        values1 = dict(parent1)
        values2 = dict(parent2)

        for key in values1:
            if key == "__choice__":
                continue
            if random.random() < 0.5:
                values1[key], values2[key] = values2[key], values1[key]

        try:
            child1 = Configuration(self.cs, values=values1)
        except Exception:
            child1 = copy.deepcopy(parent1)

        try:
            child2 = Configuration(self.cs, values=values2)
        except Exception:
            child2 = copy.deepcopy(parent2)

        return child1, child2

    def _mutate(self, config: Configuration) -> Configuration:
        """多项式变异 (对数值 HP) + 随机重采样 (对类别 HP)。"""
        if random.random() > self.cfg.mutation_prob:
            return config

        values = dict(config)

        for hp in self.cs.get_hyperparameters():
            hp_name = hp.name
            if hp_name == "__choice__":
                continue

            if random.random() > 0.3:  # 每个 HP 30% 概率变异
                continue

            if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
                # 多项式变异
                old_val = values.get(hp_name)
                if old_val is None:
                    continue
                if isinstance(hp, UniformIntegerHyperparameter):
                    old_val = int(old_val)
                lower = hp.lower
                upper = hp.upper
                eta = 20.0  # 分布指数

                delta = random.random()
                if delta < 0.5:
                    bl = (old_val - lower) / (upper - lower)
                    b = 2 * delta + (1 - 2 * delta) * (1 - bl) ** (eta + 1)
                    b = b ** (1.0 / (eta + 1)) - 1
                    new_val = old_val + b * (upper - lower)
                else:
                    br = (upper - old_val) / (upper - lower)
                    b = 2 * (1 - delta) + 2 * (delta - 0.5) * (1 - br) ** (eta + 1)
                    b = 1 - b ** (1.0 / (eta + 1))
                    new_val = old_val + b * (upper - lower)

                new_val = max(lower, min(upper, new_val))

                if isinstance(hp, UniformIntegerHyperparameter):
                    values[hp_name] = int(round(new_val))
                else:
                    values[hp_name] = float(new_val)

            elif isinstance(hp, CategoricalHyperparameter):
                # 类别 HP: 随机跳到另一个值
                choices = list(hp.choices)
                if len(choices) > 1:
                    old_val = values.get(hp_name)
                    new_choices = [c for c in choices if str(c) != str(old_val)]
                    if new_choices:
                        values[hp_name] = random.choice(new_choices)

        try:
            return Configuration(self.cs, values=values)
        except Exception:
            return config

    # ──────────────────────────────────────────────
    #  辅助
    # ──────────────────────────────────────────────

    def _config_from_dict_with_noise(
        self,
        config_dict: dict,
        noise_scale: float = 0.1,
    ) -> Configuration:
        """从字典创建配置，对数值 HP 添加小噪声。"""
        values = {}
        for hp in self.cs.get_hyperparameters():
            hp_name = hp.name
            if hp_name == "__choice__":
                if "__choice__" in config_dict:
                    values[hp_name] = config_dict[hp_name]
                continue

            # 尝试匹配 (可能带前缀或不带)
            val = None
            for key in config_dict:
                if key.endswith(hp_name) or hp_name.endswith(key):
                    val = config_dict[key]
                    break

            if val is None:
                if hasattr(hp, "default_value"):
                    val = hp.default_value
                continue

            if isinstance(hp, UniformFloatHyperparameter):
                try:
                    val = float(val)
                    noise = random.uniform(-1, 1) * noise_scale * (hp.upper - hp.lower)
                    val = max(hp.lower, min(hp.upper, val + noise))
                except (ValueError, TypeError):
                    val = hp.default_value
            elif isinstance(hp, UniformIntegerHyperparameter):
                try:
                    val = int(round(float(val)))
                    noise = random.randint(-max(1, int(noise_scale * (hp.upper - hp.lower))),
                                            max(1, int(noise_scale * (hp.upper - hp.lower))))
                    val = max(int(hp.lower), min(int(hp.upper), val + noise))
                except (ValueError, TypeError):
                    val = hp.default_value
            elif isinstance(hp, CategoricalHyperparameter):
                str_val = str(val)
                match = [c for c in hp.choices if str(c) == str_val]
                if match:
                    val = match[0]
                else:
                    val = hp.default_value

            values[hp_name] = val

        try:
            return Configuration(self.cs, values=values)
        except Exception:
            return self.cs.sample_configuration()
