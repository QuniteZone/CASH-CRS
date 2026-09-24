#!/usr/bin/env python3
"""
Timeout 重现 — isolet_300 + askl_31a285ef47c41b90 (early_stop=train)
=====================================================================
原因: tol=1e-07 过紧，early_stop=train 但 GradientBoostingClassifier 仅支持
      验证集早停，max_leaf_nodes=167 极大，学习率极低 (0.011) 需要更多树。
      高维数据 (618列) 进一步放大每步开销。

推荐配置 JSON:
{
  "algorithm_type": "gradient_boosting",
  "hyperparams": {
    "early_stop": "train",
    "l2_regularization": 1.1748521515551567e-05,
    "learning_rate": 0.0113447775019626,
    "loss": "auto",
    "max_bins": 255.0,
    "max_leaf_nodes": 167.0,
    "min_samples_leaf": 114.0,
    "n_iter_no_change": 20.0,
    "scoring": "loss",
    "tol": 1e-07,
    "categorical_encoding": "one_hot_encoding",
    "category_coalescence": "no_coalescense",
    "imputation": "median",
    "rescaling": "robust_scaler",
    "rescaling_robust_scaler_q_max": 0.9745690101401286,
    "rescaling_robust_scaler_q_min": 0.03003546587879
  },
  "dataset_name": "USPS_41082",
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
    learning_rate=0.0113447775019626,
    max_leaf_nodes=167,
    min_samples_leaf=114,
    tol=1e-07,
    n_iter_no_change=20,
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
