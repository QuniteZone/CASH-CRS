#!/usr/bin/env python
"""统计各方法在任务内的 top-1 数据集数（并列算并列，不用平均名次）。

输入是 ``compare_v3_vs_all_methods.py`` 产出的 ``*_wide.csv``：

    python experiences/6.KTG_CASH_Results/analysis/top1_counts.py \
        --wide experiences/6.KTG_CASH_Results/analysis/v42_vs_all/vs_all_wide.csv \
        --focus "KTG-CASH(v4.2)"

输出：
  * 每个方法在分类 / 回归 / 全部的 top-1 数据集数（并列全算）；
  * ``--focus`` 方法在并集 top-1 里只差多少（gap 列）。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", required=True)
    parser.add_argument("--focus", default="KTG-CASH(v4.2)")
    parser.add_argument("--out", default=None, help="可选 CSV 输出路径")
    args = parser.parse_args()

    wide = pd.read_csv(args.wide)
    value_cols = [c for c in wide.columns
                  if c not in ("task_type", "dataset")]
    rows = []
    focus_gaps = []
    for task, block in wide.groupby("task_type"):
        best = block[value_cols].max(axis=1)
        for name in value_cols:
            top1 = (block[name] - best).abs() <= 1e-12
            rows.append({"task_type": task, "entity": name,
                         "n_datasets": int(block[name].notna().sum()),
                         "top1": int((top1 & block[name].notna()).sum())})
        if args.focus in block:
            gap = (best - block[args.focus]).where(block[args.focus].notna())
            for dataset, delta in gap.items():
                focus_gaps.append({"task_type": task,
                                   "dataset": block.loc[dataset, "dataset"],
                                   "gap_to_union_best": float(delta)})
    counts = pd.DataFrame(rows)
    total = (counts.groupby("entity")[["top1"]].sum()
             .rename(columns={"top1": "top1_all"}))
    table = (counts.pivot(index="entity", columns="task_type",
                          values="top1").join(total).reset_index())
    table["focus"] = table["entity"] == args.focus
    table = table.sort_values(["top1_all"], ascending=False)

    print(table.to_string(index=False))
    gaps = (pd.DataFrame(focus_gaps)
            .sort_values("gap_to_union_best", ascending=False))
    print(f"\n{args.focus} 与并集最优的差距（只列 >0 的）：")
    print(gaps[gaps["gap_to_union_best"] > 0].to_string(index=False))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
