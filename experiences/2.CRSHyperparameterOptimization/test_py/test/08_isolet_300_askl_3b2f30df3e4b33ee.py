#!/usr/bin/env python3
"""
Timeout 重现 — isolet_300 + askl_3b2f30df3e4b33ee (early_stop=train)
=====================================================================
原因: tol=1e-07 过紧，early_stop=train 映射到 early_stopping=True 但
      梯度提升对 tol 不敏感。n_iter_no_change=17 需要连续 17 轮无改善
      才停止，100 棵树几乎全跑满。高维数据 (618列) 放大每步开销。

推荐配置 JSON:
{
  "algorithm_type": "gradient_boosting",
  "hyperparams": {
    "early_stop": "train",
    "l2_regularization": 2.506856350040198e-06,
    "learning_rate": 0.04634380160611,
    "loss": "auto",
    "max_bins": 255.0,
    "max_leaf_nodes": 11.0,
    "min_samples_leaf": 41.0,
    "n_iter_no_change": 17.0,
    "scoring": "loss",
    "tol": 1e-07,
    "categorical_encoding": "one_hot_encoding",
    "category_coalescence": "minority_coalescer",
    "category_coalescence_minority_coalescer_minimum_fraction": 0.0541026026070188,
    "imputation": "mean",
    "rescaling": "robust_scaler",
    "rescaling_robust_scaler_q_max": 0.7310641872341862,
    "rescaling_robust_scaler_q_min": 0.2836388190241387
  },
  "dataset_name": "har_1478",
  "source_type": "recommendation"
}
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import load_and_preprocess, evaluate
from sklearn.ensemble import GradientBoostingClassifier

# ── 数据 ──
X, y, is_classification = load_and_preprocess("isolet_300.csv")
print(f"  分类={is_classification}, 类别数={len(set(y))}")

# ── 模型（仅 GradientBoostingClassifier 有效参数）──
model = GradientBoostingClassifier(
    learning_rate=0.04634380160611,
    max_leaf_nodes=11,
    min_samples_leaf=41,
    tol=1e-07,
    n_iter_no_change=17,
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
