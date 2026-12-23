#!/usr/bin/env python
"""KTG-CASH v3 与 `4.Baseline_Comparison_Results` 七方法结果逐数据集对比。

数据来源（全部只读既有结果，不重跑任何基线）：

* RS / BO / AC / AMG / LLM-CASH / CASH-CRS(旧)
  ``experiences/4.Baseline_Comparison_Results/results/
    cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv``
* CASH-CRS(新)  ``.../results/cash_crs_tuning_fusion_final_all/aggregate/per_dataset.csv``
* KT-CASH       ``experiences/5.KT_CASH_Results/results/aggregate/per_dataset.csv``
* KTG-CASH(v3)  ``experiences/6.KTG_CASH_Results/runs/ktg_cash_v3_35ds/KTG-CASH/*/seed_42/
    attempt_*/result/*.final.csv.gz``

口径与 4 号文档一致：分类比测试集准确率、回归比测试集 R²，均为**越高越好**；
名次按任务内精确值排序，并列取平均名次；AC 只覆盖分类。

用法::

    python experiences/6.KTG_CASH_Results/analysis/compare_v3_vs_all_methods.py \
        [--table-dir experiences/6.KTG_CASH_Results/analysis/v3_vs_all]
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIENCE = Path(__file__).resolve().parents[1]
PROJECT = EXPERIENCE.parents[1]
BASE = PROJECT / "experiences" / "4.Baseline_Comparison_Results"
KT = PROJECT / "experiences" / "5.KT_CASH_Results"

SOURCES = {
    "六方法": BASE / "results" / "cash_comparison_35ds_v2_b100c50" / "aggregate" / "per_dataset.csv",
    "CASH-CRS(新)": BASE / "results" / "cash_crs_tuning_fusion_final_all" / "aggregate" / "per_dataset.csv",
    "KT-CASH": KT / "results" / "aggregate" / "per_dataset.csv",
}

RENAME = {"CASH-CRS": "CASH-CRS(旧)"}
METHODS = ["RS", "BO", "AC", "AMG", "LLM-CASH", "CASH-CRS(旧)", "CASH-CRS(新)",
           "KT-CASH", "KTG-CASH(v3)"]


def load_ktg(runs: str = "ktg_cash_v3_35ds",
             entity: str = "KTG-CASH(v3)") -> pd.DataFrame:
    rows = []
    pattern = (EXPERIENCE / "runs" / runs / "KTG-CASH" / "*" / "seed_42"
               / "attempt_*" / "result" / "*.final.csv.gz")
    for path in sorted(glob.glob(str(pattern))):
        dataset = path.split("/")[-5]
        with gzip.open(path, "rt") as stream:
            record = list(csv.DictReader(stream))[0]
        rows.append({
            "dataset": dataset,
            "task_type": record["task_type"],
            "entity": entity,
            "accuracy": float(record["accuracy"] or "nan"),
            "r2": float(record["r2"] or "nan"),
            "score": float(record["score"] or "nan"),
            "n_trials": int(float(record["n_evals"])),
            "elapsed_seconds": float(record["elapsed_seconds"] or "nan"),
        })
    return pd.DataFrame(rows)


def load_all(runs: str = "ktg_cash_v3_35ds",
             entity: str = "KTG-CASH(v3)",
             drop: tuple[str, ...] = ()) -> pd.DataFrame:
    """``drop`` 里的方法不参与比较（例如试点时把 v3 换成 v4 做同一口径对照）。"""
    frames = []
    for label, path in SOURCES.items():
        frame = pd.read_csv(path)
        if "kind" in frame:
            frame = frame[frame["kind"] == "method"]
        frame = frame.copy()
        # CASH-CRS 在两份聚合结果里都叫 "CASH-CRS"：旧配方来自六方法主实验，
        # 新配方来自 fusion_final 追加跑。按来源文件区分，不能只按 entity 改名。
        if label == "CASH-CRS(新)":
            frame["entity"] = "CASH-CRS(新)"
        else:
            frame["entity"] = frame["entity"].replace(RENAME)
        keep = ["dataset", "task_type", "entity", "accuracy", "r2", "score",
                "n_trials", "elapsed_seconds"]
        frames.append(frame[[c for c in keep if c in frame]])
    frames.append(load_ktg(runs, entity))
    data = pd.concat(frames, ignore_index=True)
    if drop:
        data = data[~data["entity"].isin(drop)]
    data["value"] = data["accuracy"].where(data["task_type"] == "classification",
                                           data["r2"])
    return data


def rank_within_task(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = []
    for task, block in frame.groupby("task_type"):
        pivot = block.pivot_table(index="dataset", columns="entity", values="value",
                                  aggfunc="first")
        ranks = pivot.rank(axis=1, ascending=False, method="average")
        long = (pivot.stack(future_stack=True).rename("value").to_frame()
                .join(ranks.stack(future_stack=True).rename("rank"))
                .reset_index())
        long["task_type"] = task
        ranked.append(long)
    return pd.concat(ranked, ignore_index=True)


def holm(pvalues: list[float]) -> list[float]:
    """Holm 逐步校正（顺序相同输入，返回校正后 p）。"""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    m, running, adjusted = len(pvalues), 0.0, [0.0] * len(pvalues)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def pairwise(wide: pd.DataFrame, ktg: str) -> pd.DataFrame:
    """KTG 与每个对手的配对胜负/平均差/Wilcoxon（任务内单独统计）。"""
    from scipy.stats import wilcoxon

    rows = []
    for task, block in wide.groupby("task_type"):
        for opponent in [c for c in block.columns
                         if c not in ("task_type", "dataset", ktg)]:
            pair = block[["dataset", ktg, opponent]].dropna()
            if pair.empty:
                continue
            delta = pair[ktg] - pair[opponent]
            wins = int((delta > 0).sum())
            losses = int((delta < 0).sum())
            ties = len(pair) - wins - losses
            try:
                p = float(wilcoxon(delta, zero_method="wilcox").pvalue)
            except ValueError:  # 全零差值
                p = 1.0
            rows.append({"task_type": task, "opponent": opponent,
                         "n": len(pair), "win": wins, "tie": ties,
                         "loss": losses, "mean_delta": float(delta.mean()),
                         "wilcoxon_p": p})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["holm_p"] = holm(frame["wilcoxon_p"].tolist())
        frame = frame.sort_values(["task_type", "wilcoxon_p"])
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir",
                        default=str(EXPERIENCE / "analysis" / "v3_vs_all"))
    parser.add_argument("--ktg-runs", default="ktg_cash_v3_35ds",
                        help="KTG-CASH 的 runs 子目录名")
    parser.add_argument("--ktg-entity", default="KTG-CASH(v3)",
                        help="KTG-CASH 在表里的方法名")
    parser.add_argument("--prefix", default=None,
                        help="输出文件前缀，默认由 --table-dir 目录名决定")
    args = parser.parse_args()
    out = Path(args.table_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or ("v3_vs_all" if args.ktg_runs == "ktg_cash_v3_35ds"
                             else "vs_all")
    methods = [m for m in METHODS if m != "KTG-CASH(v3)"] + [args.ktg_entity]

    data = load_all(args.ktg_runs, args.ktg_entity, drop=("KTG-CASH(v3)",)
                    if args.ktg_entity != "KTG-CASH(v3)" else ())
    ktg_datasets = set(data.loc[data["entity"] == args.ktg_entity, "dataset"])
    data = data[data["dataset"].isin(ktg_datasets)].copy()
    long = rank_within_task(data)
    long = long[long["entity"].isin(methods)]
    long["entity"] = pd.Categorical(long["entity"], methods, ordered=True)
    long = long.sort_values(["task_type", "dataset", "entity"])
    long.to_csv(out / f"{prefix}_long.csv", index=False)

    summary = (long.dropna(subset=["rank"])
               .groupby(["task_type", "entity"], observed=True)
               .agg(n_datasets=("dataset", "nunique"),
                    mean_rank=("rank", "mean"),
                    mean_value=("value", "mean"))
               .reset_index())
    strict = (long.dropna(subset=["rank"])
              .query("rank == 1")
              .groupby(["task_type", "entity"], observed=True)
              .size().rename("strict_first").reset_index())
    summary = summary.merge(strict, on=["task_type", "entity"], how="left")
    summary["strict_first"] = summary["strict_first"].fillna(0).astype(int)
    summary.to_csv(out / f"{prefix}_summary.csv", index=False)

    wide = (long.pivot_table(index=["task_type", "dataset"], columns="entity",
                             values="value", aggfunc="first")
            .reset_index())
    wide.to_csv(out / f"{prefix}_wide.csv", index=False)

    pair = pairwise(wide, args.ktg_entity)
    pair.to_csv(out / f"{prefix}_pairwise.csv", index=False)

    print(f"datasets with {args.ktg_entity}: {len(ktg_datasets)}")
    print(summary.to_string(index=False))
    if not pair.empty:
        print(pair.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
