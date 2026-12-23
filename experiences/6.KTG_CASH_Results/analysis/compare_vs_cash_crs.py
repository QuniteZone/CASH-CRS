#!/usr/bin/env python
"""KTG-CASH v2 与 CASH-CRS 正式结果的逐数据集对比。

读取两份 ``per_dataset.csv``（score 越小越好：分类为 1-accuracy，回归为
MSE），输出：

* ``ktg_v2_vs_cash_crs.csv``：逐数据集的双方得分、差值、相对改进、名次来源；
* 终端汇总：胜/平/负、相对改进中位数、按任务拆分。

用法::

    python experiences/6.KTG_CASH_Results/analysis/compare_vs_cash_crs.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EXPERIENCE = Path(__file__).resolve().parents[1]
PROJECT = EXPERIENCE.parents[1]
DEFAULT_NEW = (EXPERIENCE / "results" / "ktg_cash_v2_35ds"
               / "aggregate" / "per_dataset.csv")
DEFAULT_CASH = (PROJECT / "experiences" / "4.Baseline_Comparison_Results"
                / "results" / "cash_crs_tuning_fusion_final_all"
                / "aggregate" / "per_dataset.csv")


def load(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["kind"] == "method"].copy()
    return frame[["dataset", "task_type", "score", "accuracy", "r2",
                  "n_trials", "best_trial_index", "elapsed_seconds"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", default=str(DEFAULT_NEW))
    parser.add_argument("--cash-crs", default=str(DEFAULT_CASH))
    parser.add_argument("--output", default=str(
        Path(__file__).resolve().parent / "ktg_v2_vs_cash_crs.csv"))
    args = parser.parse_args()

    new = load(Path(args.new)).rename(columns={
        "score": "score_ktg", "accuracy": "accuracy_ktg", "r2": "r2_ktg",
        "n_trials": "n_trials_ktg", "best_trial_index": "best_trial_ktg",
        "elapsed_seconds": "elapsed_ktg"})
    cash = load(Path(args.cash_crs)).rename(columns={
        "score": "score_cash_crs", "accuracy": "accuracy_cash_crs",
        "r2": "r2_cash_crs", "n_trials": "n_trials_cash_crs",
        "best_trial_index": "best_trial_cash_crs",
        "elapsed_seconds": "elapsed_cash_crs"}).drop(columns=["task_type"])
    merged = new.merge(cash, on="dataset", how="inner")
    merged["delta"] = merged["score_cash_crs"] - merged["score_ktg"]
    merged["rel_improvement"] = merged["delta"] / merged["score_cash_crs"]
    merged["outcome"] = "tie"
    merged.loc[merged["rel_improvement"] > 1e-12, "outcome"] = "win"
    merged.loc[merged["rel_improvement"] < -1e-12, "outcome"] = "loss"
    merged = merged.sort_values(["task_type", "dataset"])
    merged.to_csv(args.output, index=False)

    print(f"共同数据集: {len(merged)} / 新结果 {len(new)} / CASH-CRS {len(cash)}")
    print("\n[总体]")
    print(merged["outcome"].value_counts().to_string())
    print(f"相对改进中位数: {merged['rel_improvement'].median():.4%}")
    print(f"平均相对改进  : {merged['rel_improvement'].mean():.4%}")
    print("\n[按任务]")
    for task, group in merged.groupby("task_type"):
        print(f"{task}: 胜 {int((group.outcome == 'win').sum())} / "
              f"平 {int((group.outcome == 'tie').sum())} / "
              f"负 {int((group.outcome == 'loss').sum())} / "
              f"中位改进 {group.rel_improvement.median():.4%}")
    losses = merged[merged.outcome == "loss"]
    if not losses.empty:
        print("\n[负于 CASH-CRS 的数据集]")
        print(losses[["dataset", "score_ktg", "score_cash_crs",
                      "rel_improvement"]].to_string(index=False))
    print(f"\n输出: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
