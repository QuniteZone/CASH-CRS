#!/usr/bin/env python
"""初步验证：多个消融臂在子集上的逐数据集对照。

只读既有结果，不重跑实验。每个臂对应 `runs/<experiment>/KTG-CASH/*/seed_42/
attempt_*/result/*.final.csv.gz`；基线用 `analysis/v43_vs_all/v43_vs_all_wide.csv`
里的 `KTG-CASH(v4.3)`（50 次）与 `AMG` 两列。

用法::

    python experiences/6.KTG_CASH_Results/analysis/validate_arms.py \
        --arm baseline=ktg_cash_v43_35ds \
        --arm P0=ktg_p0_llm_10ds \
        --arm P1=ktg_p1_exploit3_10ds \
        --arm P2=ktg_p2_regdiverse_10ds

输出：逐数据集表 + 每臂相对基线的 胜/平/负、均值差、分任务汇总。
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
WIDE = EXPERIENCE / "analysis" / "v43_vs_all" / "v43_vs_all_wide.csv"
EPS = 1e-12


def load_arm(runs: str) -> pd.DataFrame:
    pattern = (EXPERIENCE / "runs" / runs / "KTG-CASH" / "*" / "seed_42"
               / "attempt_*" / "result" / "*.final.csv.gz")
    rows = []
    for path in sorted(glob.glob(str(pattern))):
        dataset = path.split("/")[-5]
        with gzip.open(path, "rt") as stream:
            record = list(csv.DictReader(stream))[0]
        task = record["task_type"]
        rows.append({
            "dataset": dataset,
            "task_type": task,
            "value": float(record["accuracy"] if task == "classification"
                           else record["r2"]),
            "n_evals": int(float(record["n_evals"])),
            "elapsed": float(record["elapsed_seconds"] or "nan"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", default=[],
                        help="name=runs_dir，可重复")
    parser.add_argument("--wide", default=str(WIDE))
    args = parser.parse_args()

    arms = {}
    for item in args.arm:
        name, runs = item.split("=", 1)
        arms[name] = load_arm(runs)

    wide = pd.read_csv(args.wide)[["task_type", "dataset", "AMG",
                                   "KTG-CASH(v4.3)"]]
    wide = wide.rename(columns={"KTG-CASH(v4.3)": "v43@50"})
    frame = wide.copy()
    for name, table in arms.items():
        frame = frame.merge(
            table.rename(columns={"value": name})[["dataset", name]],
            on="dataset", how="left")

    names = [n for n in arms]
    sub = frame.dropna(subset=names).reset_index(drop=True)
    print(f"共同数据集 {len(sub)} 个：{', '.join(sub.dataset)}")
    missing = frame[frame[names].isna().any(axis=1)].dataset.tolist()
    if missing:
        print(f"缺失/未完成的臂结果：{missing}")

    print("\n=== 逐数据集 ===")
    header = f"{'dataset':36s} {'task':5s} {'v4.3@50':>9s} " + " ".join(
        f"{n:>9s}" for n in names) + f" {'AMG':>9s}"
    print(header)
    for _, row in sub.iterrows():
        cells = " ".join(f"{row[n]:9.4f}" if pd.notna(row[n]) else " " * 9
                         for n in names)
        print(f"{row.dataset:36s} {row.task_type[:5]:5s} {row['v43@50']:9.4f} "
              f"{cells} {row.AMG:9.4f}")

    print("\n=== 相对 v4.3@50 ===")
    print(f"{'arm':6s} {'任务':6s} {'n':>3s} {'胜':>3s} {'平':>3s} {'负':>3s} "
          f"{'均值差':>10s} {'均值':>9s}")
    for name in names:
        for task in ("classification", "regression", "all"):
            block = sub if task == "all" else sub[sub.task_type == task]
            if not len(block):
                continue
            diff = block[name] - block["v43@50"]
            win = int((diff > EPS).sum())
            loss = int((diff < -EPS).sum())
            tie = len(diff) - win - loss
            print(f"{name:6s} {task[:6]:6s} {len(block):3d} {win:3d} {tie:3d} "
                  f"{loss:3d} {diff.mean():+10.5f} {block[name].mean():9.4f}")

    print("\n=== 相对 AMG ===")
    for name in names:
        diff = sub[name] - sub["AMG"]
        win = int((diff > EPS).sum())
        loss = int((diff < -EPS).sum())
        tie = len(diff) - win - loss
        print(f"{name:6s} 胜{win:2d}/平{tie:2d}/负{loss:2d} 均值差{diff.mean():+.5f} "
              f"top1({name}>=AMG) {int((sub[name] >= sub['AMG'] - 1e-4).sum())}/{len(sub)}")
    diff = sub["v43@50"] - sub["AMG"]
    print(f"v43@50 胜{int((diff > EPS).sum()):2d}/平{int((diff.abs() <= EPS).sum()):2d}"
          f"/负{int((diff < -EPS).sum()):2d} 均值差{diff.mean():+.5f}")


if __name__ == "__main__":
    main()
