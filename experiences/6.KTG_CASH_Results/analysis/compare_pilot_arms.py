#!/usr/bin/env python
"""对比 KTG-CASH 各试点分支（v3 / v4 / v4.1）在同一批数据集上的表现。

只读各 runs 目录下的 ``*.final.csv.gz``，不训练、不重跑。口径与
``compare_v3_vs_all_methods.py`` 一致：分类看测试准确率、回归看测试 R²。

用法::

    python experiences/6.KTG_CASH_Results/analysis/compare_pilot_arms.py \
        --arm v3=ktg_cash_v3_35ds \
        --arm v4=ktg_cash_v4_pilot \
        --arm v41=ktg_cash_v41_pilot \
        --datasets house_16H_574 delays_zurich_transport_42495 ...
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
from pathlib import Path

import pandas as pd

EXPERIENCE = Path(__file__).resolve().parents[1]


def load_arm(runs: str) -> pd.DataFrame:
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
            "accuracy": float(record["accuracy"] or "nan"),
            "r2": float(record["r2"] or "nan"),
            "n_evals": int(float(record["n_evals"])),
        })
    frame = pd.DataFrame(rows)
    frame["value"] = frame["accuracy"].where(
        frame["task_type"] == "classification", frame["r2"])
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True,
                        metavar="LABEL=RUNS", help="可重复，例如 v3=ktg_cash_v3_35ds")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="只看这些数据集（默认取所有分支的交集）")
    parser.add_argument("--table-dir", default=str(EXPERIENCE / "analysis"
                                                  / "pilot_arms"))
    args = parser.parse_args()

    arms = {}
    for spec in args.arm:
        label, runs = spec.split("=", 1)
        arms[label] = load_arm(runs)

    common = set.intersection(*(set(frame["dataset"]) for frame in arms.values()))
    if args.datasets:
        common &= set(args.datasets)
    wide = None
    for label, frame in arms.items():
        block = (frame[frame["dataset"].isin(common)]
                 .set_index(["task_type", "dataset"])[["value"]]
                 .rename(columns={"value": label}))
        wide = block if wide is None else wide.join(block, how="outer")
    wide = wide.sort_index()
    labels = list(arms)
    wide["best"] = wide[labels].idxmax(axis=1)
    wide["spread"] = wide[labels].max(axis=1) - wide[labels].min(axis=1)

    out = Path(args.table_dir)
    out.mkdir(parents=True, exist_ok=True)
    wide.reset_index().to_csv(out / "arms_wide.csv", index=False)

    print(f"datasets: {len(common)}")
    print(wide.reset_index().to_string(index=False))
    if len(labels) > 1:
        print("\n胜/平/负（相对第一个分支）：")
        base = labels[0]
        for label in labels[1:]:
            delta = wide[label] - wide[base]
            print(f"  {base} vs {label}: "
                  f"{int((delta > 1e-12).sum())} / {int((delta.abs() <= 1e-12).sum())} "
                  f"/ {int((delta < -1e-12).sum())}  mean_delta={delta.mean():+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
