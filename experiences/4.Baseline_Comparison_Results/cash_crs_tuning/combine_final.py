#!/usr/bin/env python
"""把分类段与回归段的最终实验汇总成一份整体结果，便于与五种固定方法排名。

分类段来自 ``cash_crs_tuning_fusion_final``（profile=fusion_final 的
classification 覆盖，与 fusion_v9 逐位一致），回归段来自
``cash_crs_tuning_fusion_final_reg``（同一 profile 的 regression 覆盖，
与 fusion_v1 逐位一致）。

用法::

    python combine_final.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiences/4.Baseline_Comparison_Results/results"
CLS = RESULTS / "cash_crs_tuning_fusion_final/aggregate/per_dataset.csv"
REG = RESULTS / "cash_crs_tuning_fusion_final_reg/aggregate/per_dataset.csv"
OUT = RESULTS / "cash_crs_tuning_fusion_final_all/aggregate/per_dataset.csv"


def main():
    parts = []
    for path, task in [(CLS, "classification"), (REG, "regression")]:
        frame = pd.read_csv(path)
        frame = frame[(frame.kind == "method") & (frame.entity == "CASH-CRS")]
        frame = frame[frame.task_type == task]
        parts.append(frame)
    combined = pd.concat(parts, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT, index=False)
    print(combined.groupby("task_type").agg(
        n=("dataset", "size"), mean_score=("score", "mean")).to_string())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
