#!/usr/bin/env python
"""FREE 通道（v6，LLM 直接写完整配置）的机制报告。

回答三个问题，**不看分数也要先能回答**：

1. LLM 每次提议最终落在了哪个状态（accepted / invalid_config / duplicate /
   family_not_allowed / llm_error / exception）——接受率是这条通道能不能用的
   前提；
2. 接受的那些提议相对“当前最优”改了几个参数（``n_changed``）——这是判断
   “LLM 是不是又在做单参数微调”的直接证据；
3. 动作分布是否等于设计的预算形状（10 初始 + 12 覆盖 + 24 FREE + 4 确定性）。

用法::

    python experiences/6.KTG_CASH_Results/analysis/free_channel_report.py \
        --runs ktg_p7_smoke --runs ktg_p7_llm_primary_10ds

分数可以额外用 ``validate_arms.py`` 对照 v4.3 / AMG。
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIENCE = Path(__file__).resolve().parents[1]
DATASET_DIR = "KTG-CASH"


def latest_result(dataset_dir: Path) -> Optional[Path]:
    attempts = sorted(
        (p for p in dataset_dir.glob("seed_*/attempt_*") if p.is_dir()),
        key=lambda p: (p.parent.name, int(p.name.split("_")[-1])))
    for attempt in reversed(attempts):
        files = sorted((attempt / "result").glob("*.recommendation.json"))
        if files:
            return attempt
    return None


def final_value(attempt: Path) -> Optional[float]:
    finals = sorted((attempt / "result").glob("*.final.csv.gz"))
    if not finals:
        return None
    with gzip.open(finals[-1], "rt") as stream:
        row = list(csv.DictReader(stream))[0]
    task = row.get("task_type")
    key = "accuracy" if task == "classification" else "r2"
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def summarize(attempt: Path) -> Dict[str, Any]:
    path = sorted((attempt / "result").glob("*.recommendation.json"))[-1]
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = [
        (payload.get("recommendation") or {}).get("second_stage_config_optimization"),
        (payload.get("diagnostics") or {}).get("second_stage"),
    ]
    stage = next((item for item in candidates
                  if isinstance(item, dict)
                  and ("free_log" in item or "action_counts" in item)), {})
    free_log = list(stage.get("free_log") or [])
    accepted = [row for row in free_log if row.get("status") == "accepted"]
    changed = [int(row.get("n_changed") or 0) for row in accepted]
    requested = [int(row.get("requested") or 0) for row in accepted]
    switched = sum(1 for row in accepted if row.get("family_switch"))
    return {
        "dataset": attempt.parent.parent.name,
        "value": final_value(attempt),
        "actions": dict(stage.get("action_counts") or {}),
        "free_status": dict(stage.get("free_status") or {}),
        "free_served": (stage.get("progress") or {}).get("free_served"),
        "free_quota": (stage.get("progress") or {}).get("free_quota"),
        "n_calls": len(free_log),
        "n_accepted": len(accepted),
        "changed": changed,
        "requested": requested,
        "switched": switched,
        "errors": [row for row in free_log
                   if row.get("status") in {"llm_error", "exception"}],
    }


def fmt_series(values: List[int]) -> str:
    if not values:
        return "—"
    return (f"n={len(values)} min={min(values)} "
            f"median={statistics.median(values):g} max={max(values)} "
            f"≥2={sum(1 for v in values if v >= 2)} "
            f"≥3={sum(1 for v in values if v >= 3)}")


def report(runs: str) -> None:
    root = EXPERIENCE / "runs" / runs / DATASET_DIR
    if not root.is_dir():
        print(f"[skip] {runs}: {root} 不存在")
        return
    rows = []
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        attempt = latest_result(dataset_dir)
        if attempt is None:
            continue
        rows.append(summarize(attempt))
    print(f"\n{'=' * 78}\n{runs}\n{'=' * 78}")
    if not rows:
        print("没有可用的 recommendation.json")
        return
    print(f"{'dataset':<28}{'value':>10}  free(accepted/served)  changed")
    for row in rows:
        value = "—" if row["value"] is None else f"{row['value']:.5f}"
        served = row["free_served"]
        quota = row["free_quota"]
        served_text = f"{served}/{quota}" if quota else str(served)
        print(f"{row['dataset']:<28}{value:>10}  "
              f"accepted={row['n_accepted']:<3} served={served_text:<7} "
              f"{fmt_series(row['changed'])}")
        print(f"    actions: {json.dumps(row['actions'], ensure_ascii=False)}")
        print(f"    free_status: {json.dumps(row['free_status'], ensure_ascii=False)}"
              f"  family_switch={row['switched']}"
              f"  requested_median="
              f"{statistics.median(row['requested']) if row['requested'] else '—'}")
        for error in row["errors"][:3]:
            print(f"    llm_error: {error.get('error')}")
    values = [row["value"] for row in rows if row["value"] is not None]
    if values:
        print(f"\n均值（{len(values)} 数据集）: {sum(values) / len(values):.5f}")
    changed_all = [value for row in rows for value in row["changed"]]
    print(f"n_changed 汇总: {fmt_series(changed_all)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", action="append", required=True,
                        help="runs/ 下的实验目录名，可重复")
    args = parser.parse_args()
    for runs in args.runs:
        report(runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
