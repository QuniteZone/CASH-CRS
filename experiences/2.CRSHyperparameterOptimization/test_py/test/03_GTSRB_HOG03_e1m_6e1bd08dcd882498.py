#!/usr/bin/env python3
"""
Timeout 重现 — GTSRB-HOG03_41989 + e1m_6e1bd08dcd882498 (early_stop=off)
=====================================================================
原因: early_stop=off 导致无早停，lr=0.252 偏高但 tol=1e-07 极紧，
      100 棵树几乎全部拟合。

推荐配置 JSON:
{
  "algorithm_type": "gradient_boosting",
  "hyperparams": {
    "early_stop": "off",
    "l2_regularization": 4.621321277297935e-06,
    "learning_rate": 0.2523762215147843,
    "loss": "auto",
    "max_bins": 255.0,
    "max_leaf_nodes": 12.0,
    "min_samples_leaf": 78.0,
    "scoring": "loss",
    "tol": 1e-07,
    "imputation": "mean",
    "rescaling": "none"
  },
  "dataset_name": "dilbert_41163",
  "source_type": "recommendation"
}
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import load_and_preprocess, evaluate
from sklearn.ensemble import GradientBoostingClassifier

# ── 数据 ──
X, y, is_classification = load_and_preprocess("GTSRB-HOG03_41989.csv")
print(f"  分类={is_classification}, 类别数={len(set(y))}")

# ── 模型（仅 GradientBoostingClassifier 有效参数）──
model = GradientBoostingClassifier(
    learning_rate=0.2523762215147843,
    max_leaf_nodes=12,
    min_samples_leaf=78,
    tol=1e-07,
)

# ── 评估 ──
avg_score, scores, errors, total_time = evaluate(model, X, y, is_classification)

print(f"\n{'=' * 50}")
print(f"  平均分数: {avg_score}")
print(f"  各次分数: {scores}")
if errors:
    print(f"  错误: {errors}")
print(f"  总拟合时间: {total_time:.2f}s")
print(f"{'=' * 50}")
