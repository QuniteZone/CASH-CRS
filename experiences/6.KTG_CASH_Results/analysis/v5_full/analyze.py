#!/usr/bin/env python3
"""KTG-CASH v5（P7'@100 + 全族覆盖 + 选择去偏）对照五种基线。

输入
----
* ``experiences/6.KTG_CASH_Results/analysis/p7_overall/per_dataset.csv``
  已有的 5 基线 + P7'@100 / P7''@100 结果
* ``experiences/6.KTG_CASH_Results/runs/ktg_v5_full_34ds_b100/...``
  本次 v5 的最终测试结果（``attempt_*/result/*.final.csv.gz``）

输出（本目录）
--------------
* ``per_dataset_v5.csv``：34 个数据集的完整对照表
* ``rank_summary.csv``：P7'@100 与 v5 的平均名次/名次和/前 2/第一名
* ``delta_vs_p7.csv``：逐数据集的指标与名次变化

名次口径：**任务内**、按主指标降序、并列取平均名次（pandas ``method="average"``）。
回归任务没有 AC，因此该任务的对照列只有 RS/BO/AMG/LLM-CASH + 方法本身。
合并 34 个数据集的均值 = 先按任务算名次，再跨任务平均——不是把两种任务的
指标混在一列里排序。
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "experiences/6.KTG_CASH_Results/analysis/p7_overall/per_dataset.csv"
RUNS = ROOT / "experiences/6.KTG_CASH_Results/runs"
OUT = Path(__file__).resolve().parent

BASELINES_CLS = ["RS", "BO", "AC", "AMG", "LLM-CASH"]
BASELINES_REG = ["RS", "BO", "AMG", "LLM-CASH"]
NEW_COL = "v5"
P7_COL = "P7'@100"


def load_run(dataset: str, task: str) -> dict | None:
    pattern = str(RUNS / "ktg_v5_full_34ds_b100" / "**" / dataset
                  / "seed_42" / "attempt_*" / "result" / "*.final.csv.gz")
    files = glob.glob(pattern, recursive=True)
    if not files:
        return None

    def _attempt_no(path: str) -> int:
        try:
            return int(path.split("attempt_")[-1].split("/")[0])
        except ValueError:
            return -1

    files.sort(key=lambda p: (_attempt_no(p), p))
    for latest in reversed(files):
        df = pd.read_csv(latest, compression="gzip")
        if df.empty:
            continue
        row = df.iloc[0]
        # 基准表 per_dataset.csv 的回归列是 **R²**（不是 MSE），已用 P7' 的
        # final.csv.gz 逐项核对（airfoil: 0.961402 == P7'@100 列）。
        # 两个任务都是「越大越好」，因此名次一律降序、Δ 为正即 v5 更好。
        metric = "accuracy" if task == "classification" else "r2"
        return {
            NEW_COL: float(row[metric]),
            "algorithm_v5": row.get("algorithm"),
            "validation_v5": float(row.get("validation_score", float("nan"))),
            "n_evals_v5": int(row.get("n_evals", 0) or 0),
            "n_unique_v5": int(row.get("n_unique_configs", 0) or 0),
            "file_v5": str(Path(latest).relative_to(ROOT)),
        }
    return None


def rank_columns(task: str) -> list[str]:
    return (BASELINES_CLS if task == "classification" else BASELINES_REG) + [NEW_COL]


def summarize(ranks: pd.Series, values: pd.Series) -> dict:
    return {
        "mean_rank": float(ranks.mean()),
        "rank_sum": float(ranks.sum()),
        "top2": int((ranks <= 2).sum()),
        "firsts": int((ranks <= 1.5).sum()),
        "mean_metric": float(values.mean()),
        "n": int(ranks.notna().sum()),
    }


def main() -> None:
    base = pd.read_csv(BASE)
    rows = []
    missing = []
    for dataset, task in zip(base["dataset"], base["task_type"]):
        result = load_run(str(dataset), str(task))
        if result is None:
            missing.append(dataset)
            rows.append({"dataset": dataset})
        else:
            rows.append({"dataset": dataset, **result})
    columns = [c for c in base.columns if c != "P7''@100"]
    merged = base[columns].merge(pd.DataFrame(rows), on="dataset", how="left")

    # 任务内名次：v5 与 P7' 各自和同一任务内的基线比。
    merged["rank_v5"] = pd.NA
    merged["rank_p7"] = pd.NA
    for task, group in merged.groupby("task_type"):
        cols = rank_columns(task)
        ranks = group[cols].rank(axis=1, ascending=False, method="average")
        merged.loc[group.index, "rank_v5"] = ranks[NEW_COL]
        merged.loc[group.index, "rank_p7"] = ranks[P7_COL]
    merged["delta_metric"] = merged[NEW_COL] - merged[P7_COL]
    merged["delta_rank"] = merged["rank_v5"] - merged["rank_p7"]

    merged.to_csv(OUT / "per_dataset_v5.csv", index=False)
    merged[["task_type", "dataset", P7_COL, NEW_COL, "delta_metric",
            "rank_p7", "rank_v5", "delta_rank", "algorithm_v5",
            "n_evals_v5", "n_unique_v5"]].sort_values(
        ["task_type", "delta_rank"]).to_csv(OUT / "delta_vs_p7.csv", index=False)

    summary_rows = []
    for task, group in merged.groupby("task_type"):
        summary_rows.append({"arm": f"P7'@100 · {task}",
                             **summarize(group["rank_p7"], group[P7_COL])})
        summary_rows.append({"arm": f"v5 · {task}",
                             **summarize(group["rank_v5"], group[NEW_COL])})
    summary_rows.append({"arm": "P7'@100 · all",
                         **summarize(merged["rank_p7"], merged[P7_COL])})
    summary_rows.append({"arm": "v5 · all",
                         **summarize(merged["rank_v5"], merged[NEW_COL])})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "rank_summary.csv", index=False)

    print("=== coverage ===")
    print(f"datasets: {len(merged)}  with v5: {merged[NEW_COL].notna().sum()}")
    if missing:
        print("missing:", ", ".join(str(name) for name in missing))
    print()
    print("=== rank summary（对五种基线；回归无 AC）===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print("=== per-dataset deltas vs P7'（负名次差 = 前进）===")
    cols = ["task_type", "dataset", P7_COL, NEW_COL, "delta_metric",
            "rank_p7", "rank_v5", "delta_rank", "algorithm_v5"]
    print(merged[cols].sort_values(["task_type", "delta_rank"]).to_string(
        index=False, float_format=lambda x: f"{x:.6f}"))
    for task, group in merged.groupby("task_type"):
        wins = int((group["delta_metric"] > 1e-12).sum())
        ties = int((group["delta_metric"].abs() <= 1e-12).sum())
        losses = int((group["delta_metric"] < -1e-12).sum())
        print(f"\n{task} v5 vs P7': win/tie/loss = {wins}/{ties}/{losses}  "
              f"mean Δ = {group['delta_metric'].mean():+.6f}")


if __name__ == "__main__":
    main()
