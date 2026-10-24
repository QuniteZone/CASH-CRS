#!/usr/bin/env python
"""生成新配方 vs 五种固定方法的逐数据集对照表。

分类按 loss（score=1-accuracy）排、回归按 R² 排；名次在“新配方 + 五种固定方法”
之间取平均名次，旧配方不参与。
"""
from __future__ import annotations

import csv
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv"
NEW = ROOT / "results/cash_crs_tuning_fusion_final_all/aggregate/per_dataset.csv"
OUT = Path(__file__).resolve().parent / "new_recipe_vs_baselines.csv"
RUNS = ROOT / "runs"
FIXED = ["RS", "BO", "AC", "AMG", "LLM-CASH"]


def final_algorithms() -> dict[str, str]:
    """数据集 → 最终配置算法（取最后一次 attempt 的 *.final.csv.gz）。"""
    found: dict[str, str] = {}
    for experiment in ("cash_crs_tuning_fusion_final", "cash_crs_tuning_fusion_final_reg"):
        for dataset_dir in (RUNS / experiment / "CASH-CRS").glob("*"):
            paths = sorted(dataset_dir.glob("seed_42/attempt_*/result/*.final.csv.gz"))
            if not paths:
                continue
            with gzip.open(paths[-1], "rt") as fh:
                row = next(csv.DictReader(fh))
            found[row["dataset"]] = row["algorithm"]
    return found


def main() -> None:
    base = pd.read_csv(BASE)
    new = pd.read_csv(NEW)
    base = base[base.kind == "method"]
    new = new[new.kind == "method"]
    algorithms = final_algorithms()
    rows = []
    for task in ("classification", "regression"):
        base_task = base[base.task_type == task]
        new_task = new[new.task_type == task].set_index("dataset")
        for dataset in sorted(new_task.index):
            entity = new_task.loc[dataset]
            others = base_task[base_task.dataset == dataset].set_index("entity")
            others = others[others.index.isin(FIXED)]
            if task == "classification":
                series = pd.concat([others["score"], pd.Series({"CASH-CRS": entity["score"]})])
                rank = series.rank(method="average")
            else:
                series = pd.concat([others["r2"], pd.Series({"CASH-CRS": entity["r2"]})])
                rank = series.rank(ascending=False, method="average")
            rows.append({
                "dataset": dataset,
                "task": task,
                "new_score": entity["score"],
                "accuracy%": entity["accuracy"] * 100 if task == "classification" else None,
                "r2": entity["r2"] if task == "regression" else None,
                "new_rank": rank["CASH-CRS"],
                "best_other": others["score"].min(),
                "strict_first": rank["CASH-CRS"] == 1,
                "tie": rank["CASH-CRS"] % 1 != 0,
                "algorithm": algorithms.get(dataset, ""),
            })
    frame = pd.DataFrame(rows).sort_values(["task", "new_rank", "dataset"])
    frame.to_csv(OUT, index=False)
    print(f"wrote {OUT} rows={len(frame)}")


if __name__ == "__main__":
    main()
