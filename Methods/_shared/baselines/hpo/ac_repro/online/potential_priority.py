"""
Potential Priority — 超参数重要性评估与搜索空间剪枝。

对应论文 Section 3.5.1: Potential Priority 策略。
核心思想: 只保留对性能提升贡献最大的超参数，缩小搜索空间。

方法:
  1. 对 (dataset, algorithm) 对，收集所有历史配置及其性能 (Fscore)
  2. 训练 Random Forest 回归器: 超参数 → Fscore
  3. 提取特征重要性
  4. 保留重要性 > θ = 0.3 × max(importance) 的超参数
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from ..config import META_DIR

log = logging.getLogger(__name__)


class PotentialPriority:
    """Potential Priority: 超参数重要性评估与搜索空间剪枝。

    用法:
      pp = PotentialPriority()
      important_hps = pp.get_important_hps(dataset_name, model_name)

    或预计算所有 (dataset, algorithm) 对:
      pp.compute_all(all_data_dict)
      pp.save("meta_datas/select_features.pkl")
    """

    def __init__(
        self,
        theta_ratio: float = 0.3,
        random_state: int = 42,
        precomputed_path: Optional[Path] = None,
    ):
        self.theta_ratio = theta_ratio
        self.random_state = random_state
        self._data: dict[str, list[str]] = {}  # "dataset:::model" → [important HPs]

        if precomputed_path is not None and precomputed_path.exists():
            self.load(precomputed_path)

    # ──────────────────────────────────────────────
    #  对单个 (dataset, algorithm) 计算重要超参数
    # ──────────────────────────────────────────────

    def compute_for_pair(
        self,
        dataset_name: str,
        model_name: str,
        configs: list[dict[str, Any]],
        performances: list[float],
    ) -> list[str]:
        """计算指定 (dataset, algorithm) 的重要超参数。

        使用 RF 回归计算每个超参数的特征重要性，
        保留重要性 > θ = 0.3 × max(importance) 的超参数。

        Parameters
        ----------
        dataset_name : str
            数据集名称。
        model_name : str
            算法名称。
        configs : list[dict]
            历史超参数配置列表。
        performances : list[float]
            每个配置对应的 Fscore (accuracy × AUC)。

        Returns
        -------
        list[str]
            重要超参数名称列表 (bare name, 无前缀)。
        """
        if len(configs) < 5:
            log.warning(
                "Too few configs for %s:::%s (%d), returning all HPs",
                dataset_name, model_name, len(configs),
            )
            return self._get_all_hp_names(model_name)

        df = pd.DataFrame(configs)

        # 排除非超参数列
        exclude_cols = {"label", "dataset", "model", "fold_index",
                        "random_state", "error_msg"}
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        if len(feature_cols) == 0:
            return []

        # 分离特征和标签
        X = df[feature_cols]
        y = np.array(performances)

        # 处理缺失值
        X = X.fillna(X.mean())

        # 编码分类列
        X_encoded = pd.get_dummies(X, drop_first=True)

        # 训练 RF 回归
        rf = RandomForestRegressor(
            n_estimators=100,
            random_state=self.random_state,
        )
        try:
            rf.fit(X_encoded, y)
        except Exception as e:
            log.warning("RF fit failed for %s:::%s: %s", dataset_name, model_name, e)
            return self._get_all_hp_names(model_name)

        # 提取特征重要性
        importances = rf.feature_importances_

        # 论文阈值: θ = 0.3 × max(importance)
        threshold = self.theta_ratio * importances.max()

        # 保留原始超参数名称 (去掉 get_dummies 产生的后缀)
        important_original = []
        for feat_name, importance in zip(feature_cols, importances[:len(feature_cols)]):
            if importance >= threshold:
                important_original.append(feat_name)

        if not important_original:
            # 若全被过滤，至少保留最重要的一个
            best_idx = int(np.argmax(importances[:len(feature_cols)]))
            important_original = [feature_cols[best_idx]]

        log.info(
            "Potential Priority for %s:::%s: %d/%d HPs retained",
            dataset_name, model_name,
            len(important_original), len(feature_cols),
        )
        return important_original

    # ──────────────────────────────────────────────
    #  批量计算所有 (dataset, algorithm) 对
    # ──────────────────────────────────────────────

    def compute_all(
        self,
        all_data: dict[str, list[dict]],
    ) -> "PotentialPriority":
        """对所有 (dataset, algorithm) 对批量计算 Potential Priority。

        Parameters
        ----------
        all_data : dict
            key 为 "dataset:::model"，value 为 config 字典列表。
            每个 config 字典包含超参数和 'label'(Fscore) 键。
        """
        for key, configs in all_data.items():
            if ":::" not in key:
                continue

            # 解析 key
            dataset_name, model_name = key.split(":::", 1)

            # 提取标签和配置
            performances = []
            clean_configs = []
            for cfg in configs:
                perf = cfg.get("label")
                if perf is not None:
                    performances.append(float(perf))
                    cfg_copy = {k: v for k, v in cfg.items() if k != "label"}
                    clean_configs.append(cfg_copy)

            if len(clean_configs) == 0:
                self._data[key] = []
                continue

            important = self.compute_for_pair(
                dataset_name, model_name,
                clean_configs, performances,
            )
            self._data[key] = important

        log.info("Potential Priority computed for %d pairs", len(self._data))
        return self

    # ──────────────────────────────────────────────
    #  查询
    # ──────────────────────────────────────────────

    def get_important_hps(
        self,
        dataset_name: str,
        model_name: str,
    ) -> Optional[list[str]]:
        """获取指定 (dataset, model) 的重要超参数。"""
        key = f"{dataset_name}:::{model_name}"
        return self._data.get(key)

    def has_pair(self, dataset_name: str, model_name: str) -> bool:
        """检查是否有指定对的数据。"""
        key = f"{dataset_name}:::{model_name}"
        return key in self._data

    # ──────────────────────────────────────────────
    #  持久化
    # ──────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """保存到 pickle 文件。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._data, f)
        log.info("PotentialPriority saved to %s (%d pairs)", path, len(self._data))

    def load(self, path: Path) -> "PotentialPriority":
        """从 pickle 文件加载。"""
        with open(path, "rb") as f:
            self._data = pickle.load(f)
        log.info("PotentialPriority loaded from %s (%d pairs)", path, len(self._data))
        return self

    def get_all_data(self) -> dict[str, list[str]]:
        """返回所有数据。"""
        return self._data

    # ──────────────────────────────────────────────
    #  内部辅助
    # ──────────────────────────────────────────────

    def _get_all_hp_names(self, model_name: str) -> list[str]:
        """获取模型的所有超参数名称。"""
        import sys as _sys
        import os as _os
        _pp_dir = _os.path.dirname(_os.path.abspath(__file__))
        _base = _os.path.abspath(_os.path.join(_pp_dir, "..", "..", "..", ".."))
        if _base not in _sys.path:
            _sys.path.insert(0, _base)
        from baselines.core.search_space import _SUBSPACE_BUILDERS
        builder = _SUBSPACE_BUILDERS.get(model_name)
        if builder is None:
            return []
        cs = builder()
        return [hp.name for hp in cs.get_hyperparameters()]
