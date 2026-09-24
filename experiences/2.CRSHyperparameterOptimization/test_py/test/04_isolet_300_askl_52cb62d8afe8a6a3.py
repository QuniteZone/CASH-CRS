#!/usr/bin/env python3
"""
Timeout 重现 — isolet_300 + askl_52cb62d8afe8a6a3 (early_stop=valid)
=====================================================================
原因: tol=1e-07 过紧 + early_stop=valid 但 n_iter_no_change=7 不触发，
      GradientBoostingClassifier 跑满 100 棵树。
      高维数据 (618列) 显著放大每棵树的构建时间。

推荐配置 JSON:
{
  "algorithm_type": "gradient_boosting",
  "hyperparams": {
    "early_stop": "valid",
    "l2_regularization": 1e-10,
    "learning_rate": 0.0959005088311496,
    "loss": "auto",
    "max_bins": 255.0,
    "max_leaf_nodes": 9.0,
    "min_samples_leaf": 21.0,
    "n_iter_no_change": 7.0,
    "scoring": "loss",
    "tol": 1e-07,
    "validation_fraction": 0.1,
    "categorical_encoding": "one_hot_encoding",
    "category_coalescence": "no_coalescense",
    "imputation": "most_frequent",
    "rescaling": "quantile_transformer",
    "rescaling_quantile_transformer_n_quantiles": 1246.0,
    "rescaling_quantile_transformer_output_distribution": "normal"
  },
  "dataset_name": "porto-seguro_42206",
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
    learning_rate=0.0959005088311496,
    max_leaf_nodes=9,
    min_samples_leaf=21,
    tol=1e-07,
    n_iter_no_change=7,
    validation_fraction=0.1,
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
