#!/usr/bin/env python3
"""v4.3@100 分类对照：并入五种基线，重算平均名次。

输入
----
* ``analysis/p7_overall/per_dataset.csv``：已有的 5 基线 + v4.3@50 + P7' 结果
* ``runs/ktg_cash_v43_100_cls18/KTG-CASH/<dataset>/seed_42/attempt_*/result/*.final.csv.gz``
  本次 v4.3@100 的最终测试结果

输出
----
* ``per_dataset_v43_100.csv``：18 个分类数据集的完整对照表
* ``rank_summary.csv``：v4.3@50 与 v4.3@100 的平均名次/前 2/第一名
* ``delta.csv``：逐数据集的 accuracy 与名次变化

名次口径：任务内、按 accuracy 降序、并列取平均名次（pandas ``method="average"``）。
"""
from __future__ import annotations

from pathlib import Path
import glob

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "experiences/6.KTG_CASH_Results/analysis/p7_overall/per_dataset.csv"
RUNS = (ROOT / "experiences/6.KTG_CASH_Results/runs/ktg_cash_v43_100_cls18"
        / "ktg_cash_v43_100/KTG-CASH")
OUT = Path(__file__).resolve().parent

METHODS_50 = ["RS", "BO", "AC", "AMG", "LLM-CASH", "KTG-CASH(v4.3)"]
METHODS_100 = ["RS", "BO", "AC", "AMG", "LLM-CASH", "v4.3@100"]


def load_run(dataset: str) -> dict | None:
    pattern = str(RUNS / dataset / "seed_42" / "attempt_*" / "result" / "*.final.csv.gz")
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    # 取 attempt 编号最大的一个；同 attempt 内取最新文件
    def _attempt_no(path: str) -> int:
        try:
            return int(path.split("attempt_")[-1].split("/")[0])
        except ValueError:
            return -1

    files.sort(key=lambda p: (_attempt_no(p), p))
    latest = files[-1]
    df = pd.read_csv(latest, compression="gzip")
    if df.empty:
        return None
    row = df.iloc[0]
    return {
        "v4.3@100": float(row["accuracy"]),
        "algorithm_100": row.get("algorithm"),
        "n_evals_100": int(row.get("n_evals", 0) or 0),
        "n_unique_100": int(row.get("n_unique_configs", 0) or 0),
        "config_100": row.get("config"),
        "file_100": str(Path(latest).relative_to(ROOT)),
    }


def main() -> None:
    base = pd.read_csv(BASE)
    cls = base[base["task_type"] == "classification"].copy()

    rows = []
    missing = []
    for dataset in cls["dataset"]:
        result = load_run(dataset)
        if result is None:
            missing.append(dataset)
            rows.append({"dataset": dataset})
        else:
            rows.append({"dataset": dataset, **result})
    new = pd.DataFrame(rows)
    merged = cls.merge(new, on="dataset", how="left")

    rank50 = merged[METHODS_50].rank(axis=1, ascending=False, method="average")
    rank100 = merged[METHODS_100].rank(axis=1, ascending=False, method="average")
    merged["rank_50"] = rank50["KTG-CASH(v4.3)"]
    merged["rank_100"] = rank100["v4.3@100"]
    merged["delta_acc"] = merged["v4.3@100"] - merged["KTG-CASH(v4.3)"]
    merged["delta_rank"] = merged["rank_100"] - merged["rank_50"]  # 负数=名次前进

    merged.to_csv(OUT / "per_dataset_v43_100.csv", index=False)
    merged[["dataset", "KTG-CASH(v4.3)", "v4.3@100", "delta_acc",
            "rank_50", "rank_100", "delta_rank", "algorithm_100",
            "n_evals_100", "n_unique_100"]].sort_values("delta_rank").to_csv(
        OUT / "delta.csv", index=False)

    def summary(ranks: pd.Series, values: pd.Series) -> dict:
        return {
            "mean_rank": float(ranks.mean()),
            "rank_sum": float(ranks.sum()),
            "top2": int((ranks <= 2).sum()),
            "firsts": int((ranks <= 1.5).sum()),
            "mean_metric": float(values.mean()),
            "n": int(ranks.notna().sum()),
        }

    rows = [
        {"arm": "v4.3@50", **summary(merged["rank_50"], merged["KTG-CASH(v4.3)"])},
        {"arm": "v4.3@100", **summary(merged["rank_100"], merged["v4.3@100"])},
    ]
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUT / "rank_summary.csv", index=False)

    print("=== coverage ===")
    print(f"datasets: {len(merged)}  with v4.3@100: {merged['v4.3@100'].notna().sum()}")
    if missing:
        print("missing:", ", ".join(missing))
    print()
    print("=== rank summary vs 5 baselines ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print("=== per-dataset deltas (negative rank = improvement) ===")
    cols = ["dataset", "KTG-CASH(v4.3)", "v4.3@100", "delta_acc",
            "rank_50", "rank_100", "delta_rank", "algorithm_100"]
    print(merged[cols].sort_values("delta_rank").to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    wins = int((merged["delta_acc"] > 1e-12).sum())
    ties = int((merged["delta_acc"].abs() <= 1e-12).sum())
    losses = int((merged["delta_acc"] < -1e-12).sum())
    print(f"100 vs 50 accuracy: win/tie/loss = {wins}/{ties}/{losses}")
    print(f"mean delta_acc = {merged['delta_acc'].mean():+.6f}")


if __name__ == "__main__":
    main()
