#!/usr/bin/env python
"""收集每个变体实验的逐数据集最终分数（取最后一次 attempt 的 *.final.csv.gz）。"""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs"


def best_final(dataset_dir: Path):
    paths = sorted(dataset_dir.glob("seed_42/attempt_*/result/*.final.csv.gz"))
    if not paths:
        return None
    with gzip.open(paths[-1], "rt") as fh:
        row = next(csv.DictReader(fh))
    return {
        "dataset": row["dataset"], "task_type": row["task_type"],
        "score": float(row["score"]), "algorithm": row["algorithm"],
        "validation_score": float(row["validation_score"]),
        "run": paths[-1].parent.parent.parent.name,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="cash_crs_tuning_fusion_")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rows = []
    for exp in sorted(RUNS.glob(f"{args.prefix}*")):
        arm = exp.name[len(args.prefix):]
        # final 是最终配方的正式运行，等于 v9/v1 的组合，不作为对照变体重复统计
        if arm.startswith("final"):
            continue
        for dataset_dir in sorted((exp / "CASH-CRS").glob("*")):
            if not dataset_dir.is_dir():
                continue
            record = best_final(dataset_dir)
            if record is None:
                continue
            record["arm"] = arm
            rows.append(record)
    frame = pd.DataFrame(rows)
    out = Path(args.out) if args.out else (
        ROOT / "experiences/4.Baseline_Comparison_Results/cash_crs_tuning/all_arms.csv")
    frame.to_csv(out, index=False)
    print(f"wrote {out} rows={len(frame)} arms={frame.arm.nunique()}")
    print(frame.groupby(["arm", "task_type"]).size().to_string())


if __name__ == "__main__":
    main()
