#!/usr/bin/env python
"""把某一 CASH-CRS 变体的结果与固定的其余五种方法合并后重新排名。

v2b 的 `per_dataset.csv` 保存了五种固定方法的逐数据集最优 loss；变体实验
只跑 CASH-CRS，因此它自己的汇总里排名没有意义。本脚本按数据集把变体分数
与五种固定方法放在一起重新排名（loss 越小越好），输出任务内平均排名与
第一名次数，口径与 `aggregate_results.py` 一致。

用法::

    python compare_variants.py --variant fusion_v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiences/4.Baseline_Comparison_Results/results"
BASELINE = RESULTS / "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv"
FIXED = ["RS", "BO", "AC", "AMG", "LLM-CASH"]


def load_baseline():
    frame = pd.read_csv(BASELINE)
    frame = frame[frame.kind == "method"]
    return frame[frame.entity.isin(FIXED)]


def summarize(combined, variant_name):
    """按任务统计【变体自身】每个数据集的名次（不能取合并表的第一行）。"""
    rows = []
    own = combined[combined.entity == "CASH-CRS"]
    for task, group in own.groupby("task_type"):
        ranks = group.groupby("dataset")["rank"].first()
        rows.append({
            "task": task,
            "datasets": len(ranks),
            "mean_rank": round(float(ranks.mean()), 4),
            "firsts": int((ranks == 1).sum()),
            "first_rate": round(float((ranks == 1).mean()), 4),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True,
                        help="变体实验名（results/<name>/aggregate/per_dataset.csv）")
    parser.add_argument("--out", default=None)
    parser.add_argument("--show", action="store_true", help="打印逐数据集明细")
    args = parser.parse_args()

    baseline = load_baseline()
    variant_path = RESULTS / args.variant / "aggregate/per_dataset.csv"
    variant = pd.read_csv(variant_path)
    variant = variant[(variant.kind == "method") & (variant.entity == "CASH-CRS")]
    if variant.empty:
        raise SystemExit(f"{variant_path} 中没有 CASH-CRS 结果")
    if variant.dataset.duplicated().any():
        dup = variant[variant.dataset.duplicated()].dataset.tolist()
        raise SystemExit(f"变体结果包含重复数据集（多个 seed？）：{dup[:5]}")

    baseline_ids = set(baseline.dataset)
    variant_ids = set(variant.dataset)
    missing = sorted(baseline_ids - variant_ids)
    extra = sorted(variant_ids - baseline_ids)
    if missing:
        print(f"[warn] 变体缺少 {len(missing)} 个基线数据集，排名只覆盖交集：{missing[:8]}")

    combined = pd.concat([
        baseline[baseline.dataset.isin(variant_ids)],
        variant[["task_type", "dataset", "score", "elapsed_seconds"]].assign(
            entity="CASH-CRS", kind="method"),
    ], ignore_index=True)
    # 每个数据集内按 loss 升序排名；并列取平均名次。
    combined["rank"] = combined.groupby("dataset")["score"].rank(method="average")

    variant_ranks = combined[combined.entity == "CASH-CRS"].set_index("dataset")
    summary = summarize(combined, args.variant)
    overall = {
        "variant": args.variant,
        "datasets": int(len(variant_ranks)),
        "mean_rank": round(float(variant_ranks["rank"].mean()), 4),
        "firsts": int((variant_ranks["rank"] == 1).sum()),
        "first_rate": round(float((variant_ranks["rank"] == 1).mean()), 4),
        "missing": len(missing),
    }
    print(f"== {args.variant} ==")
    print(summary.to_string(index=False))
    print(pd.Series(overall).to_string())
    if args.show:
        detail = variant_ranks[["task_type", "score", "rank"]].sort_values(
            ["task_type", "rank"])
        # 与基线中“非 CASH-CRS 的最好成绩”比较，便于看差距。
        best_other = (baseline.groupby("dataset")["score"].min().rename("best_other"))
        detail = detail.join(best_other)
        detail["rel_gap"] = (detail.score - detail.best_other) / detail.best_other.abs()
        print("\n逐数据集：")
        print(detail.round(5).to_string())

    out = Path(args.out) if args.out else (
        ROOT / "experiences/4.Baseline_Comparison_Results/cash_crs_tuning" /
        f"compare_{args.variant}.csv")
    summary.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
