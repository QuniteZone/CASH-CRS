#!/usr/bin/env python3
"""
Timeout 重现 — GTSRB-HOG03_41989 + askl_b7950d5b44b871e1 (early_stop=off)
=====================================================================
原因: early_stop=off 导致无早停，tol=1e-07 过紧，
      GradientBoostingClassifier 跑满 100 棵树，max_leaf_nodes=30。

推荐配置 JSON:
{
  "algorithm_type": "gradient_boosting",
  "hyperparams": {
    "early_stop": "off",
    "l2_regularization": 1.0945814167023392e-10,
    "learning_rate": 0.1104262813626304,
    "loss": "auto",
    "max_bins": 255.0,
    "max_leaf_nodes": 30.0,
    "min_samples_leaf": 22.0,
    "scoring": "loss",
    "tol": 1e-07,
    "categorical_encoding": "one_hot_encoding",
    "category_coalescence": "minority_coalescer",
    "category_coalescence_minority_coalescer_minimum_fraction": 0.0514128163875271,
    "imputation": "mean",
    "rescaling": "standardize"
  },
  "dataset_name": "Run_or_walk_information_40922",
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
    learning_rate=0.1104262813626304,
    max_leaf_nodes=30,
    min_samples_leaf=22,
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
