"""
RF 元学习器 — 基于元特征预测最优算法。

对应论文 Section 3.4: Random Forest Meta-Learner。
使用 leave-one-out 评估: 对目标数据集，从训练集中排除后预测。

输入: 7 维元特征向量 (mf0, mf2, mf4, mf6, mf7, mf9, mf13)
输出: 最优算法标签 (来自 baselines.core 分类算法池)
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ..config import META_DIR, MODELS_DIR, META_FEATURE_NAMES

log = logging.getLogger(__name__)


class RFMetaLearner:
    """RF 元学习器: 元特征 → 最优算法。

    论文使用 Random Forest 作为元学习器，原因是:
    1. 对元特征之间复杂关系敏感
    2. 分类精度高
    3. 训练成本低
    """

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
        model_path: Optional[Path] = None,
    ):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
        )
        self._is_fitted = False
        self._label_encoder: Optional[dict[int, str]] = None  # id → model_name
        self._label_decoder: Optional[dict[str, int]] = None  # model_name → id

        if model_path is not None and model_path.exists():
            self.load(model_path)

    # ──────────────────────────────────────────────
    #  训练 (全数据)
    # ──────────────────────────────────────────────

    def fit(
        self,
        meta_features: np.ndarray,
        best_algorithms: list[str],
    ) -> "RFMetaLearner":
        """训练元学习器。

        Parameters
        ----------
        meta_features : np.ndarray, shape (n_datasets, 7)
            所有数据集的元特征向量。
        best_algorithms : list[str], len n_datasets
            每个数据集的最优算法名称。
        """
        # 构建标签编码
        unique_labels = sorted(set(best_algorithms))
        self._label_encoder = {i: name for i, name in enumerate(unique_labels)}
        self._label_decoder = {name: i for i, name in enumerate(unique_labels)}

        y_encoded = np.array([self._label_decoder[alg] for alg in best_algorithms])
        self.model.fit(meta_features, y_encoded)
        self._is_fitted = True
        log.info(
            "RFMetaLearner trained: %d samples, %d classes",
            len(meta_features),
            len(unique_labels),
        )
        return self

    # ──────────────────────────────────────────────
    #  预测
    # ──────────────────────────────────────────────

    def predict(self, meta_feature: np.ndarray) -> str:
        """预测最优算法。"""
        if not self._is_fitted:
            raise RuntimeError("RFMetaLearner not fitted yet")
        meta_feature = np.asarray(meta_feature).reshape(1, -1)
        pred_id = self.model.predict(meta_feature)[0]
        return self._label_encoder[pred_id]

    def predict_proba(self, meta_feature: np.ndarray) -> dict[str, float]:
        """预测各算法的概率。"""
        if not self._is_fitted:
            raise RuntimeError("RFMetaLearner not fitted yet")
        meta_feature = np.asarray(meta_feature).reshape(1, -1)
        probs = self.model.predict_proba(meta_feature)[0]
        return {
            self._label_encoder[int(class_id)]: float(prob)
            for class_id, prob in zip(self.model.classes_, probs)
        }

    # ──────────────────────────────────────────────
    #  Leave-One-Out 评估
    # ──────────────────────────────────────────────

    def evaluate_leave_one_out(
        self,
        meta_features: np.ndarray,
        best_algorithms: list[str],
        dataset_names: list[str],
    ) -> dict[str, dict]:
        """Leave-One-Out 评估。

        对每个数据集，用其他所有数据训练，预测该数据集的最优算法。

        Returns
        -------
        dict[str, dict]
            {dataset_name: {"true": ..., "predicted": ..., "correct": bool}}
        """
        n = len(dataset_names)
        results = {}
        correct = 0

        for i in range(n):
            # 训练: 排除第 i 个
            train_mask = np.ones(n, dtype=bool)
            train_mask[i] = False
            X_train = meta_features[train_mask]
            y_train = [best_algorithms[j] for j in range(n) if j != i]

            # 构建 leave-one-out 模型
            loo_model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
            )
            unique_labels = sorted(set(y_train))
            label_encoder_loo = {name: idx for idx, name in enumerate(unique_labels)}
            y_encoded = np.array([label_encoder_loo[alg] for alg in y_train])
            loo_model.fit(X_train, y_encoded)

            # 预测
            x_test = meta_features[i].reshape(1, -1)
            pred_id = loo_model.predict(x_test)[0]
            pred_name = unique_labels[pred_id]
            true_name = best_algorithms[i]

            is_correct = pred_name == true_name
            if is_correct:
                correct += 1

            results[dataset_names[i]] = {
                "true": true_name,
                "predicted": pred_name,
                "correct": is_correct,
            }

        acc = correct / n if n > 0 else 0
        log.info("Leave-One-Out accuracy: %.2f%% (%d/%d)", acc * 100, correct, n)
        return results

    # ──────────────────────────────────────────────
    #  持久化
    # ──────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """保存模型到文件。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "label_encoder": self._label_encoder,
                    "label_decoder": self._label_decoder,
                    "n_estimators": self.n_estimators,
                },
                f,
            )
        log.info("RFMetaLearner saved to %s", path)

    def load(self, path: Path) -> "RFMetaLearner":
        """从文件加载模型。"""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self._label_encoder = data["label_encoder"]
        self._label_decoder = data["label_decoder"]
        self._is_fitted = True
        log.info("RFMetaLearner loaded from %s", path)
        return self
