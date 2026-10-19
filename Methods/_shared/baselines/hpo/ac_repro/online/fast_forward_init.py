"""
Fast-forward Initialization — 利用历史配置初始化 GA 种群。

对应论文 Section 3.5.2: Fast-forward Initialization 策略。

核心思路:
  对新任务，找元特征最相似的历史任务，用该历史任务上最优算法
  的已调优超参数配置来初始化 GA 种群，跳过从随机到优良的进化过程。

理论基础:
  定义 δ-k-邻域 N(λ₀, δ, k)。目标是从经验库中找到 λ₁ 使得
  N(λ₁, k, δ) 与 N(λ_new, k, δ) 重叠最大。
  简化实现: 用元特征向量 L2 距离找最相似的历史数据集。
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..config import META_DIR, META_FEATURE_NAMES

log = logging.getLogger(__name__)


class FastForwardInit:
    """Fast-forward Initialization: 从相似历史任务获取初始配置。

    用法:
      ffi = FastForwardInit()
      ffi.load_meta_features("meta_datas/meta_features.csv")
      ffi.load_all_data("meta_datas/all_data.pkl")

      # 对新数据集:
      init_config = ffi.get_initial_config(
          new_meta_vector, predicted_algorithm, new_dataset_name
      )
    """

    def __init__(self):
        # {dataset_name: np.array(7-dim)} — 所有历史数据集的元特征
        self._meta_features: dict[str, np.ndarray] = {}

        # {"dataset:::model": [config_dict, ...]} — 历史配置
        self._all_data: dict[str, list[dict]] = {}

    # ──────────────────────────────────────────────
    #  加载数据
    # ──────────────────────────────────────────────

    def load_meta_features_from_csv(self, csv_path: Path) -> "FastForwardInit":
        """从 CSV 加载元特征。

        CSV 应包含 dataset 列和 mf0, mf2, ..., mf13 列。
        格式与 sota/auto_cash/auto_cash_meta_data.csv 兼容。
        """
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            ds_name = row["dataset"]
            vec = np.array(
                [float(row[name]) for name in META_FEATURE_NAMES],
                dtype=np.float64,
            )
            self._meta_features[ds_name] = vec
        log.info("Loaded meta-features for %d datasets", len(self._meta_features))
        return self

    def load_meta_features_from_dict(
        self, meta_dict: dict[str, np.ndarray]
    ) -> "FastForwardInit":
        """从字典加载元特征。"""
        self._meta_features.update(meta_dict)
        return self

    def load_all_data(self, pkl_path: Path) -> "FastForwardInit":
        """从 pickle 加载历史配置数据。"""
        with open(pkl_path, "rb") as f:
            self._all_data = pickle.load(f)
        log.info("Loaded all_data with %d keys", len(self._all_data))
        return self

    # ──────────────────────────────────────────────
    #  查找最相似数据集
    # ──────────────────────────────────────────────

    def find_most_similar_dataset(
        self,
        target_meta: np.ndarray,
        exclude: Optional[list[str]] = None,
    ) -> tuple[Optional[str], float]:
        """找元特征最相似的历史数据集。

        使用 L2 距离 (论文: 元特征向量的 L2 距离)。

        Parameters
        ----------
        target_meta : np.ndarray, shape (7,)
            目标数据集的元特征向量。
        exclude : list[str], optional
            要排除的数据集名称列表 (如目标数据集自身)。

        Returns
        -------
        (dataset_name, l2_distance) 或 (None, inf)
        """
        if not self._meta_features:
            return None, float("inf")

        best_name = None
        best_dist = float("inf")

        for ds_name, ds_meta in self._meta_features.items():
            if exclude and ds_name in exclude:
                continue
            dist = float(np.linalg.norm(target_meta - ds_meta))
            if dist < best_dist:
                best_dist = dist
                best_name = ds_name

        return best_name, best_dist

    # ──────────────────────────────────────────────
    #  获取初始化配置
    # ──────────────────────────────────────────────

    def get_initial_config(
        self,
        target_meta: np.ndarray,
        predicted_algorithm: str,
        target_dataset_name: Optional[str] = None,
        n_best: int = 1,
    ) -> Optional[dict[str, Any]]:
        """获取 Fast-forward 初始配置。

        流程:
          1. 找与目标任务元特征最相似的历史数据集
          2. 在该数据集的 predicted_algorithm 历史配置中
             找性能最好的配置
          3. 返回该配置作为 GA 初始种群种子

        Parameters
        ----------
        target_meta : np.ndarray
            目标数据集的元特征向量。
        predicted_algorithm : str
            预测的最优算法名称。
        target_dataset_name : str, optional
            目标数据集名称 (用于排除自身)。
        n_best : int
            返回前 n 个最佳配置 (默认 1)。

        Returns
        -------
        dict 或 None
        """
        exclude = [target_dataset_name] if target_dataset_name else None

        # 找最相似数据集
        similar_ds, dist = self.find_most_similar_dataset(target_meta, exclude)
        if similar_ds is None:
            log.warning("No similar dataset found for Fast-forward Init")
            return None

        # 找该数据集上的算法配置
        key = f"{similar_ds}:::{predicted_algorithm}"
        configs = self._all_data.get(key, [])

        if not configs:
            # 尝试反向查找: algorithm:::dataset
            alt_key = f"{predicted_algorithm}:::{similar_ds}"
            configs = self._all_data.get(alt_key, [])

        if not configs:
            log.warning(
                "No historical configs for %s on similar dataset %s",
                predicted_algorithm, similar_ds,
            )
            return None

        # 按 Fscore 排序，取最优
        sorted_configs = sorted(
            configs,
            key=lambda x: float(x.get("label", 0) if x.get("label") is not None else 0),
            reverse=True,
        )

        best_config = sorted_configs[0]
        # 去掉 label
        config_copy = {k: v for k, v in best_config.items() if k != "label"}

        log.info(
            "Fast-forward Init: %s → %s (L2 dist=%.4f), using %s config",
            target_dataset_name or "new", similar_ds, dist, predicted_algorithm,
        )
        return config_copy

    def get_all_configs_for_algorithm(
        self,
        dataset_name: str,
        algorithm: str,
    ) -> list[dict]:
        """获取指定数据集上指定算法的所有历史配置。"""
        key = f"{dataset_name}:::{algorithm}"
        return self._all_data.get(key, [])
