#!/usr/bin/env python
"""v6 全量跑批的实时进度（只读文件，不碰运行中的进程）。

用法::

    python3 experiences/6.KTG_CASH_Results/analysis/v6_progress.py [--runs NAME]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITER = re.compile(r"Iter (\d+)/(\d+) \| best loss=([0-9.eE+-]+)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="ktg_v6_full_35ds_b100")
    args = parser.parse_args()

    runs = ROOT / "runs" / args.runs / "KTG-CASH"
    rows = []
    for dataset_dir in sorted(runs.glob("*")):
        attempts = sorted(dataset_dir.glob("seed_42/attempt_*"))
        if not attempts:
            rows.append({"dataset": dataset_dir.name, "status": "queued"})
            continue
        attempt = attempts[-1]
        done = attempt / "done.json"
        if done.is_file():
            record = json.loads(done.read_text(encoding="utf-8"))
            rows.append({
                "dataset": dataset_dir.name,
                "status": record.get("status"),
                "seconds": record.get("elapsed_seconds"),
                "error": (record.get("error") or "")[:80],
            })
            continue
        served, budget, loss = None, None, None
        log = attempt / "stdout.log"
        if log.is_file():
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                found = ITER.search(line)
                if found:
                    served, budget, loss = (int(found.group(1)),
                                            int(found.group(2)), found.group(3))
        rows.append({"dataset": dataset_dir.name, "status": "running",
                     "served": served, "budget": budget, "loss": loss})

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    total = len(list(runs.glob("*"))) if runs.is_dir() else 0
    print(f"进度 {sum(1 for r in rows if r['status'] in {'success', 'failed'})}"
          f"/{total} | " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for row in rows:
        if row["status"] == "success":
            print(f"  ✓ {row['dataset']}  {row['seconds']:.0f}s")
        elif row["status"] == "failed":
            print(f"  ✗ {row['dataset']}  {row['error']}")
    for row in rows:
        if row["status"] == "running":
            print(f"  … {row['dataset']}  {row['served']}/{row['budget']}"
                  f"  best={row['loss']}")


if __name__ == "__main__":
    main()
