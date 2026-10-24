#!/usr/bin/env python
"""生成 5（相似度权重）× 5（检索广度）的 CASH-CRS 实验计划。

设计要点
--------
* A 轴（5 个）：相似度权重候选，决定“选哪些源数据集”。
* B 轴（5 个）：检索广度，决定“信任多少个最相似源、每个源挖多深”。
  top_k_sim 与 n_push 反向配置，使候选池大小保持同一量级
  （KB 中每个源约 13~20 个配置）：
      top5   : 5  × 12 ≈ 60
      top10  : 10 × 6  ≈ 60
      top25  : 25 × 3  ≈ 75
      top50  : 50 × 2  ≈ 100
      top100 : 100× 2  ≈ 200
* 预算固定 50：队列在评估前就已建好，`--max-iterations` 只截断评估，
  因此 best@k 与预算无关（只要 budget ≥ k）；改变预算只影响 best@50。
  也就是说 5 组“预算”等价于同一批 trial 上的 5 个 best@k，无需单独跑。

用法：
    python experiences/4.Baseline_Comparison_Results/configs/build_5x5_plan.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("cash_crs_5x5_breadth.yaml")

DATASETS = [
    # 10 classification
    "ionosphere_59",
    "scene_312",
    "BachChoralHarmony_4552",
    "meta_stream_intervals.arff_279",
    "analcatdata_lawsuit_450",
    "analcatdata_supreme_728",
    "clean2_40666",
    "thyroid-new_40682",
    "wholesale-customers_1511",
    "default-of-credit-card-clients_42477",
    # 10 regression
    "pol_201",
    "concrete_compressive_strength_44959",
    "seattlecrime6_42496",
    "2dplanes_215",
    "elevators_216",
    "house_16H_574",
    "visualizing_soil_688",
    "superconduct_43174",
    "airfoil_self_noise_44957",
    "forest_fires_44962",
]

# A 轴：相似度权重
CANDIDATES = [
    {
        "key": "rank_ridge",
        "description": "目标内秩 Ridge α=0.01（LOOCV r=+0.322）",
        "mode": "weighted_linear_diff",
        "coeff": "Config/assets/weight_configs/rank_ridge_18th_a001.json",
    },
    {
        "key": "r1_pos",
        "description": "第18次 Ridge-1 符号修正（pipeline 方向 r=+0.304）",
        "mode": "weighted_linear_diff",
        "coeff": "Config/assets/weight_configs/first_Ridge_1_18th_pipeline_pos.json",
    },
    {
        "key": "R1",
        "description": "当前线上最优 CASH-CRS 候选（pipeline 方向 r=+0.036）",
        "mode": "weighted_linear_diff",
        "coeff": "Config/assets/weight_configs/first_Ridge_1.json",
    },
    {
        "key": "BB",
        "description": "黑箱真实评估优化（pipeline 方向 r=-0.051）",
        "mode": "weighted_linear_diff",
        "coeff": "Config/assets/weight_configs/black_box_optimized_real_eval.json",
    },
    {
        "key": "multi_view",
        "description": "原 pipeline 多视图相似度（调参权重）",
        "mode": "multi_view",
        "coeff": None,
    },
]

# B 轴：检索广度（top_k_sim / n_push），候选池同量级
LADDER = [
    ("top5", 5, 12, "只信最相似的 5 个源，每源深挖 12 个配置"),
    ("top10", 10, 6, "窄召回，10 个源 × 6"),
    ("top25", 25, 3, "中等召回，25 个源 × 3"),
    ("top50", 50, 2, "较宽召回，50 个源 × 2"),
    ("top100", 100, 2, "当前默认宽召回，100 个源 × 2"),
]

BUDGET = 50


def build() -> str:
    lines = [
        "# CASH-CRS 5×5 检索矩阵：5 个相似度权重 × 5 档检索广度",
        "# 由 configs/build_5x5_plan.py 生成，请勿手改。",
        "# 预算固定 50；best@k 由 trial 级结果截断得到（budget>=k 时与预算无关）。",
        "",
        "experiment: cash_crs_5x5_breadth_20x50",
        "default_preset: pilot",
        "seeds:",
        "- 42",
        "budget_mode: fixed",
        f"fixed_budget: {BUDGET}",
        "defaults:",
        "  profile: default",
        "  leave_one_out: true",
        "  similarity_decay: 0.1",
        "  timeout_seconds: 7200",
        "datasets:",
        "  pilot:",
    ]
    lines += [f"  - {d}" for d in DATASETS]
    lines += ["  all: []", "candidates:"]
    for a in CANDIDATES:
        for bkey, k, push, bdesc in LADDER:
            name = f"{a['key']}__{bkey}"
            lines.append(f"- name: {name}")
            lines.append(f"  description: \"{a['description']} | {bdesc}\"")
            lines.append("  retrieval:")
            lines.append(f"    top_k_sim: {k}")
            lines.append("    top_k_config: 50")
            lines.append(f"    n_push: {push}")
            lines.append("    algorithm_n_push: null")
            lines.append(f"    similarity_mode: {a['mode']}")
            if a["coeff"]:
                lines.append(f"    similarity_coeff_path: {a['coeff']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = build()
    OUT.write_text(text, encoding="utf-8")
    n_cand = len(CANDIDATES) * len(LADDER)
    print(f"wrote {OUT}")
    print(f"candidates={n_cand} datasets={len(DATASETS)} runs={n_cand * len(DATASETS)}")
