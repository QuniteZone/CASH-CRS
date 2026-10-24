#!/usr/bin/env python
"""汇总所有 CASH-CRS 变体相对五种固定方法的名次，并计算组合上限。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiences/4.Baseline_Comparison_Results/results"
FIXED = ["RS", "BO", "AC", "AMG", "LLM-CASH"]

base = pd.read_csv(RESULTS / "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv")
base = base[(base.kind == "method") & (base.entity.isin(FIXED))]
arms = pd.read_csv(ROOT / "experiences/4.Baseline_Comparison_Results/cash_crs_tuning/all_arms.csv")

rows = []
for _, row in arms.iterrows():
    others = base[base.dataset == row.dataset]
    if others.empty:
        continue
    scores = list(others.score) + [row.score]
    rank = pd.Series(scores).rank(method="average").iloc[-1]
    n_first = int(sum(1 for s in others.score if s > row.score))
    n_tie = int(sum(1 for s in others.score if s == row.score))
    rows.append({**row.to_dict(), "rank": rank,
                 "beaten": n_first, "tied": n_tie,
                 "strict_first": row.score < others.score.min()})
ranked = pd.DataFrame(rows)

print("== 各变体名次（与五种固定方法同表排名，并列取平均）==")
summary = ranked.groupby(["arm", "task_type"]).agg(
    n=("dataset", "size"), firsts=("rank", lambda s: int((s == 1).sum())),
    mean_rank=("rank", lambda s: round(float(s.mean()), 3))).reset_index()
print(summary.pivot(index="arm", columns="task_type",
                    values=["n", "firsts", "mean_rank"]).to_string())

print("\n== 每个数据集的最优变体（组合上限）==")
idx = ranked.groupby(["task_type", "dataset"]).score.idxmin()
best = ranked.loc[idx].sort_values(["task_type", "dataset"])
print(best[["task_type", "dataset", "arm", "score", "rank", "strict_first"]].to_string(index=False))
print("\n组合上限:", best.groupby("task_type").agg(
    datasets=("dataset", "size"), firsts=("rank", lambda s: int((s == 1).sum())),
    strict=("strict_first", "sum")).to_string())

# 组装候选：分类取指定 arm，回归取指定 arm
for cls_arm, reg_arm in [("v9_cls", "v1"), ("v10_cls", "v1"), ("v4_cls", "v1"),
                          ("v13_cls", "v1"), ("v6_cls", "v1")]:
    pick = pd.concat([
        ranked[(ranked.arm == cls_arm) & (ranked.task_type == "classification")],
        ranked[(ranked.arm == reg_arm) & (ranked.task_type == "regression")],
    ])
    if pick.empty:
        continue
    print(f"\n== {cls_arm} + {reg_arm} ==")
    print(pick.groupby("task_type").agg(
        n=("dataset", "size"), firsts=("rank", lambda s: int((s == 1).sum())),
        strict=("strict_first", "sum"),
        mean_rank=("rank", lambda s: round(float(s.mean()), 3))).to_string())

out = ROOT / "experiences/4.Baseline_Comparison_Results/cash_crs_tuning/arm_leaderboard.csv"
ranked.to_csv(out, index=False)
print(f"\nwrote {out}")
