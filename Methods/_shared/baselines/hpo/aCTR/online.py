"""
AutoCTR — 在线阶段完整实现 (HPO ask/tell 子类)。

对应 ac.py 的 AutoCASH 模式，包含 AutoCTR 在线推理所需的全部逻辑：
  1. MetaPredictor 封装 (加载预训练模型)
  2. 离散搜索空间访问
  3. UCB Bandit
  4. 交替优化 (DEmb 微调)
  5. AutoCTR HPO 子类 (ask/tell)

用法 (框架集成):
  from baselines.hpo import load_hpo_method
  optimizer = load_hpo_method("aCTR", history=history, cs=cs, exp_config=exp_config)
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from ConfigSpace import Configuration, ConfigurationSpace

# ── 确保 baselines 包可导入 ──
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))                    # aCTR/
_HPO_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))                  # hpo/
_BASE_DIR = os.path.abspath(os.path.join(_HPO_DIR, ".."))                  # baselines/
for p in [_BASE_DIR, _HPO_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from baselines.hpo.base import HPO
from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue
from baselines.hpo.aCTR.discrete_search_space import (
    SOLUTIONS,
    CONFIG_TO_ID,
    MODEL_NAMES,
    DISCRETE_SPACE,
    N_SOLUTIONS,
    sample_random_config as dss_sample_random,
)
from baselines.hpo.aCTR.meta_predictor import MetaPredictor

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
#  路径与配置
# ══════════════════════════════════════════════════════════════

AUTOCTR_DIR = _THIS_DIR

# 预训练组件路径
META_PREDICTOR_PT = os.path.join(AUTOCTR_DIR, "meta_predictor.pt")
META_FULL_JSON = os.path.join(AUTOCTR_DIR, "meta_full.json")
DATASET_ID_MAP = os.path.join(AUTOCTR_DIR, "dataset_id_map.json")

# 默认参数
_DEFAULT_EMBEDDING_SIZE = 32
_DEFAULT_EPSILON = 0.3
_DEFAULT_FINETUNE_INTERVAL = 10
_DEFAULT_FINETUNE_EPOCHS = 5
_DEFAULT_SAMPLE_NUM = 100
_DEFAULT_TOPK = 50
_DEFAULT_NEWINFO_BATCH = 32
_DEFAULT_TOTAL_MODEL_NUMS = 32
_DEFAULT_NEWINFO_MODEL_NUMS = 5


# ══════════════════════════════════════════════════════════════
#  AutoCTR — HPO 子类 (ask/tell)
# ══════════════════════════════════════════════════════════════

@dataclasses.dataclass
class AutoCTR(HPO):
    """AutoCTR: 元学习 CASH — 交替优化 + UCB 搜索。

    核心流程 (首次 ask 时懒加载):
      1. 加载预训练 MetaPredictor + dataset_id_map
      2. 加载离散搜索空间
      3. 初始化 UCB bandit 和 NewInfo 缓存
      4. 每 ask() 时: MetaPredictor 预测 → UCB 选 → 返回配置
      5. 每 tell() 时: 积累 NewInfo → 更新 UCB → 定期微调 DEmb

    预训练组件 (默认路径: baselines/hpo/aCTR/):
      - meta_predictor.pt  — 预训练 MetaPredictor 权重
      - meta_full.json     — 预训练元数据
      - dataset_id_map.json — 数据集名 → ID 映射
    """

    # ── AutoCTR 参数 ──
    embedding_size: int = _DEFAULT_EMBEDDING_SIZE
    epsilon: float = _DEFAULT_EPSILON               # epsilon-greedy
    finetune_interval: int = _DEFAULT_FINETUNE_INTERVAL
    finetune_epochs: int = _DEFAULT_FINETUNE_EPOCHS
    sample_num: int = _DEFAULT_SAMPLE_NUM
    topk: int = _DEFAULT_TOPK
    newinfo_batch: int = _DEFAULT_NEWINFO_BATCH
    total_model_nums: int = _DEFAULT_TOTAL_MODEL_NUMS
    newinfo_model_nums: int = _DEFAULT_NEWINFO_MODEL_NUMS

    # ── 内部状态 ──
    _initialized: bool = False
    _meta_predictor: Any = None
    _dataset_id_map: dict = field(default_factory=dict)
    _discrete_space: dict = field(default_factory=dict)
    _model_names: list = field(default_factory=list)
    _NewInfo: list = field(default_factory=list)
    _evaluated_solutions: set = field(default_factory=set)
    _Num_ucb: list = field(default_factory=list)
    _Reward_ucb: list = field(default_factory=list)
    _epoch: int = 0
    _pending_solution_id: int = -1
    _pending_config_key: str = ""
    _search_budget: int = 0
    _device: str = "cpu"

    # 离散搜索空间 (延迟导入)
    _solutions_list: list = field(default_factory=list)
    _config_to_id: dict = field(default_factory=dict)

    # ══════════════════════════════════════════════
    #  Ask / Tell
    # ══════════════════════════════════════════════

    def ask(self) -> TrialInfo:
        """返回下一个待评估配置。

        AutoCTR 搜索流程:
          1. 定期微调 DEmb (用已积累的 NewInfo)
          2. epsilon-greedy 选择策略:
             - ε: 随机探索 (get_random_solution)
             - 1-ε: 利用 MetaPredictor 预测 (get_best_solution)
          3. 返回对应的 Configuration
        """
        self._ensure_ready()

        # ── 定期微调 DEmb ──
        if self._epoch >= self.finetune_interval and len(self._NewInfo) > 0:
            self._train_new_dataset()

        # ── epsilon-greedy 选解 ──
        arm_ucb = self._get_ucb_scores()

        if self._meta_predictor is None:
            log.warning("aCTR: MetaPredictor not available, fallback to random")
            solution_id = self._get_fallback_random_solution()
        elif random.random() < self.epsilon:
            log.info("aCTR: random exploration")
            solution_id = self._get_random_solution(arm_ucb)
        else:
            log.info("aCTR: best solution selection")
            solution_id = self._get_best_solution(arm_ucb)

        self._pending_solution_id = solution_id

        # 转换为 Configuration
        model_name, hp_dict = self._solution_id_to_config(solution_id)
        config = self._hp_dict_to_config(model_name, hp_dict)

        log.info(
            "aCTR ask[%d/%d]: model=%s, solution_id=%d",
            self._epoch + 1, self._search_budget, model_name, solution_id,
        )

        return TrialInfo(config=config, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """接收评估结果，更新内部状态。

        流程:
          1. 更新 NewInfo
          2. 更新 UCB bandit 分数
          3. 增加 epoch 计数
        """
        if self._pending_solution_id < 0:
            return

        auc = -value.cost  # 框架最小化 → 取负为 AUC
        logloss = 0.0
        if value.additional_info and "log_loss" in value.additional_info:
            logloss = value.additional_info["log_loss"]

        solution_id = self._pending_solution_id
        self._NewInfo.append([solution_id, auc, min(logloss, 1)])
        if solution_id not in self._evaluated_solutions:
            self._evaluated_solutions.add(solution_id)

        # 更新 UCB
        model_name = self._get_model_from_solution(solution_id)
        if model_name in self._model_names:
            idx = self._model_names.index(model_name)
            old_n = self._Num_ucb[idx]
            self._Reward_ucb[idx] = (
                self._Reward_ucb[idx] * old_n + auc
            ) / (old_n + 1)
            self._Num_ucb[idx] += 1
            log.info(
                "aCTR tell: model=%s, auc=%.4f, UCB_N=%d, UCB_R=%.4f",
                model_name, auc, self._Num_ucb[idx], self._Reward_ucb[idx],
            )

        self._epoch += 1
        self._pending_solution_id = -1

        log.info(
            "aCTR tell[%d/%d]: solution=%d, auc=%.4f, logloss=%.4f",
            self._epoch, self._search_budget, solution_id, auc, logloss,
        )

    # ══════════════════════════════════════════════
    #  懒加载初始化
    # ══════════════════════════════════════════════

    def _ensure_ready(self):
        if self._initialized:
            return

        self._search_budget = self.exp_config.max_iterations
        log.info("aCTR: initializing with budget=%d", self._search_budget)

        # 设备
        self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        log.info("aCTR: device=%s", self._device)

        # 加载离散搜索空间
        self._solutions_list = SOLUTIONS
        self._config_to_id = CONFIG_TO_ID
        self._model_names = MODEL_NAMES
        self._discrete_space = DISCRETE_SPACE
        self._n_solutions = N_SOLUTIONS

        log.info(
            "aCTR: discrete space loaded, %d solutions across %d models",
            self._n_solutions, len(self._model_names),
        )

        # 加载 MetaPredictor
        self._meta_predictor = self._load_meta_predictor()

        # 加载 dataset_id_map
        self._dataset_id_map = self._load_dataset_id_map()

        # 初始化 UCB
        n_models = len(self._model_names)
        self._Num_ucb = [0] * n_models
        self._Reward_ucb = [0.0] * n_models

        self._initialized = True
        log.info("aCTR: ready, %d models, budget=%d", n_models, self._search_budget)

    # ══════════════════════════════════════════════
    #  搜索核心逻辑
    # ══════════════════════════════════════════════

    def _get_fallback_random_solution(self) -> int:
        """MetaPredictor 不可用时的纯随机回退。"""
        _, _, sid = self._sample_random_config()
        return sid

    def _train_new_dataset(self):
        """交替优化 Step 1: 微调 DEmb (用 NewInfo)。

        对应 alg_autocash_new.py train_new_dataset().
        """
        if not self._NewInfo:
            return

        log.info(
            "aCTR: fine-tuning DEmb with %d NewInfo records",
            len(self._NewInfo),
        )

        # 构造 list of (solution_id, auc, logloss)
        new_info_list = [(sid, auc, ll) for sid, auc, ll in self._NewInfo]

        self._meta_predictor.fine_tune_demb(
            new_info_list,
            epochs=self.finetune_epochs,
            batch_size=min(self.newinfo_batch, len(new_info_list)),
        )

    def _get_best_solution(self, arm_ucb: list[float]) -> int:
        """利用 MetaPredictor 预测，选最优解。

        对应 alg_autocash_new.py get_best_solution().
        """
        if self._meta_predictor is None:
            return self._get_fallback_random_solution()

        newinfo_top = sorted(
            self._NewInfo, key=lambda x: x[1], reverse=True,
        )[:self.newinfo_model_nums]

        # 从 NewInfo top 和随机采样构建候选集
        si_candidates = [item[0] for item in newinfo_top]

        # 补充随机候选到 total_model_nums
        while len(si_candidates) < self.total_model_nums:
            _, _, sid = self._sample_random_config()
            if sid not in si_candidates:
                si_candidates.append(sid)

        # MetaPredictor 预测
        dataset_id = self._get_target_dataset_id()
        predictions = self._meta_predictor.predict_solutions(
            dataset_id, si_candidates,
        )

        # 按 predicted auc 排序取 top-k
        pred_auc = predictions[:, 0]
        topk_indices = np.argsort(pred_auc)[-self.topk:][::-1]
        topk_solutions = [si_candidates[i] for i in topk_indices]

        # 去重模型后 UCB 选
        topk_models = []
        topk_filtered = []
        for sid in topk_solutions:
            model_name = self._get_model_from_solution(sid)
            if model_name not in topk_models:
                topk_models.append(model_name)
                topk_filtered.append(sid)

        # UCB 加权采样
        ucb_weights = []
        for model_name in topk_models:
            if model_name in self._model_names:
                idx = self._model_names.index(model_name)
                ucb_weights.append(arm_ucb[idx])
            else:
                ucb_weights.append(0.0)

        ucb_weights = np.array(ucb_weights)
        ucb_weights = ucb_weights / (ucb_weights.sum() + 1e-8)

        try:
            chosen_idx = np.random.choice(
                len(topk_filtered), p=ucb_weights,
            )
        except ValueError:
            chosen_idx = random.randrange(len(topk_filtered))

        log.info(
            "  best_solution: topk=%d → model=%s (ucb=%.4f)",
            len(topk_filtered), topk_models[chosen_idx],
            ucb_weights[chosen_idx] if chosen_idx < len(ucb_weights) else 0,
        )
        return topk_filtered[chosen_idx]

    def _get_random_solution(self, arm_ucb: list[float]) -> int:
        """随机探索 + UCB 模型选择。

        对应 alg_autocash_new.py get_random_solution().
        """
        if self._meta_predictor is None:
            return self._get_fallback_random_solution()

        # UCB 最大模型 + UCB 随机模型
        max_ucb_idx = int(np.argmax(arm_ucb))
        try:
            rand_idx = np.random.choice(
                len(self._model_names), p=self._softmax(arm_ucb),
            )
        except (ValueError, ZeroDivisionError):
            rand_idx = random.randrange(len(self._model_names))

        selected_models = [self._model_names[max_ucb_idx], self._model_names[rand_idx]]

        # 每个模型采样 16 个候选
        si_candidates = []
        for i in range(32):
            model_name = selected_models[i % 2]
            _, _, sid = self._sample_random_config(model_name)
            si_candidates.append(sid)

        # MetaPredictor 预测 top-20
        dataset_id = self._get_target_dataset_id()
        predictions = self._meta_predictor.predict_solutions(
            dataset_id, si_candidates,
        )
        pred_auc = predictions[:, 0]
        topk_indices = np.argsort(pred_auc)[-20:][::-1]
        topk_solutions = [si_candidates[i] for i in topk_indices]

        # 随机从中选一个
        if random.random() < 0.5:
            chosen = random.choice(topk_solutions[:10])
        else:
            chosen = random.choice(topk_solutions)

        return chosen

    def _get_ucb_scores(self) -> list[float]:
        """计算 UCB 多臂赌博机分数。

        对应 alg_autocash_new.py get_ucb_score().
        """
        scores = []
        runcount = self._search_budget
        for i in range(len(self._Num_ucb)):
            exploration = math.sqrt(
                math.log(self._epoch + 1) / (self._Num_ucb[i] + 1e-8),
            )
            decay = (runcount - self._epoch) / max(runcount, 1)
            ucb = self._Reward_ucb[i] + exploration * decay
            scores.append(ucb)
        return scores

    # ══════════════════════════════════════════════
    #  辅助方法
    # ══════════════════════════════════════════════

    def _get_target_dataset_id(self) -> int:
        """返回当前目标数据集的 ID (用于 MetaPredictor 预测/微调)。"""
        ds_name = self.exp_config.dataset
        if ds_name in self._dataset_id_map:
            return self._dataset_id_map[ds_name]
        # 新数据集: 用 ID = n_datasets (预训练时未见过的)
        return max(self._dataset_id_map.values(), default=0) + 1

    def _get_model_from_solution(self, solution_id: int) -> str:
        """从 solution_id 获取模型名称。"""
        if 0 <= solution_id < len(self._solutions_list):
            return self._solutions_list[solution_id][0]
        return self._model_names[0]

    def _solution_id_to_config(self, solution_id: int) -> tuple[str, dict]:
        """将 solution_id → (model_name, hp_dict)。"""
        if 0 <= solution_id < len(self._solutions_list):
            return self._solutions_list[solution_id]
        # 回退
        return self._model_names[0], {}

    def _hp_dict_to_config(
        self, model_name: str, hp_dict: dict,
    ) -> Configuration:
        """将 (model_name, hp_dict) 转换为框架 Configuration。

        从 cs.default_configuration 开始，覆盖我们关注的 HP。
        """
        default = dict(self.cs.get_default_configuration())
        default["__choice__"] = model_name
        prefix = f"{model_name}__"
        for hp_name, hp_value in hp_dict.items():
            default[f"{prefix}{hp_name}"] = hp_value

        try:
            return Configuration(self.cs, values=default)
        except Exception as e:
            log.warning(
                "Config creation failed for %s: %s, falling back to default",
                model_name, e,
            )
            return self.cs.get_default_configuration()

    def _sample_random_config(
        self, model_name: str | None = None,
    ) -> tuple[str, dict, int]:
        """从离散搜索空间随机采样。"""
        rng = random.Random()
        if model_name is not None:
            space = DISCRETE_SPACE.get(model_name, {})
            hp_dict = {k: rng.choice(v) for k, v in space.items()}
            key = json.dumps({"m": model_name, **hp_dict}, sort_keys=True)
            sid = CONFIG_TO_ID.get(key, -1)
            return model_name, hp_dict, sid
        else:
            return dss_sample_random()

    def _softmax(self, x: list[float]) -> np.ndarray:
        """稳定 softmax。"""
        x_arr = np.array(x, dtype=np.float64)
        x_arr = x_arr - x_arr.max()
        exp_x = np.exp(x_arr)
        return exp_x / (exp_x.sum() + 1e-8)

    # ══════════════════════════════════════════════
    #  预训练组件加载
    # ══════════════════════════════════════════════

    def _load_meta_predictor(self):
        """加载预训练 MetaPredictor。

        若模型不存在，尝试从 meta_full.json 即时预训练。
        """
        pt_path = Path(META_PREDICTOR_PT)
        if pt_path.exists():
            try:
                model = MetaPredictor.load(str(pt_path), device=self._device)
                log.info("MetaPredictor loaded from %s", pt_path)
                return model
            except Exception as e:
                log.warning("Failed to load MetaPredictor: %s", e)

        # 尝试即时训练
        log.warning("meta_predictor.pt not found, attempting to train from meta_full.json")
        return self._train_from_meta_json()

    def _train_from_meta_json(self):
        """从 meta_full.json 训练 MetaPredictor (应急路径)。"""
        json_path = Path(META_FULL_JSON)
        if not json_path.exists():
            log.error("meta_full.json not found, cannot train MetaPredictor")
            log.error("Run aCTR/phase1/build_meta_database.py first.")
            return None

        try:
            with open(META_FULL_JSON, "r") as f:
                meta_info = json.load(f)
            n_datasets = max(r[0] for r in meta_info) + 1
            n_solutions = max(r[1] for r in meta_info) + 1

            model = MetaPredictor(
                n_datasets=max(n_datasets, 10),
                n_solutions=max(n_solutions, self._n_solutions),
                em_size=self.embedding_size,
                device=self._device,
            )
            model.load_meta_data(str(json_path))
            model.fit(epochs=30)
            pt_path = Path(META_PREDICTOR_PT)
            model.save(str(pt_path))
            log.info("MetaPredictor trained and saved to %s", pt_path)
            return model
        except Exception as e:
            log.error("Failed to train MetaPredictor: %s", e)
            return None

    def _load_dataset_id_map(self) -> dict:
        """加载 dataset_id 映射。"""
        map_path = Path(DATASET_ID_MAP)
        if map_path.exists():
            try:
                with open(map_path, "r") as f:
                    d = json.load(f)
                log.info("Dataset ID map loaded: %d entries", len(d))
                return d
            except Exception as e:
                log.warning("Failed to load dataset_id_map: %s", e)
        return {}

    # ══════════════════════════════════════════════
    #  属性
    # ══════════════════════════════════════════════

    @property
    def best_fitness(self) -> float:
        """当前最优 fitness (AUC)。"""
        if not self._Reward_ucb:
            return 0.0
        return max(self._Reward_ucb)
