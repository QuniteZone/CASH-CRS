#!/usr/bin/env python
"""汇总 KTG-CASH 35 数据集跑批的过程诊断（LLM 轮次、兜底、动作分布）。

每个数据集取最近一次成功的 attempt，从 ``*.recommendation.json`` 的
``diagnostics.second_stage`` 里读取：轮数、每轮候选是否补满、LLM 失败
次数、动作计数、地形块激活与复合块比例、唯一配置数、评估次数。

输出 ``analysis/ktg_diagnostics.csv``，并打印异常清单（有轮次未补满、
LLM 失败、非 50 次评估）。

用法::

    python experiences/6.KTG_CASH_Results/analysis/collect_ktg_diagnostics.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIENCE = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = EXPERIENCE / "runs" / "ktg_cash_35ds"
DEFAULT_OUT = EXPERIENCE / "analysis"

ATTEMPT_RE = re.compile(r"^attempt_(\d+)$")
DATASET_DIR = "KTG-CASH"


def latest_attempt(dataset_dir: Path) -> Optional[Path]:
    attempts = [p for p in dataset_dir.glob("seed_*/attempt_*")
                if p.is_dir() and ATTEMPT_RE.match(p.name)]
    if not attempts:
        return None
    attempts.sort(key=lambda p: (p.parent.name, int(ATTEMPT_RE.match(p.name).group(1))))
    return attempts[-1]


def load_diagnostics(attempt: Path) -> Optional[Dict[str, Any]]:
    files = sorted((attempt / "result").glob("*.recommendation.json"))
    if not files:
        return None
    with files[-1].open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    diagnostics = payload.get("diagnostics") or {}
    stage = diagnostics.get("second_stage") or {}
    return {
        "payload": payload,
        "diagnostics": diagnostics,
        "stage": stage,
        "done": _read_json(attempt / "done.json"),
    }


def _read_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None


def summarize(dataset: str, data: Dict[str, Any]) -> Dict[str, Any]:
    stage = data["stage"]
    diagnostics = data["diagnostics"]
    rounds = stage.get("rounds") or []
    stats = stage.get("round_stats") or rounds
    expected = sum(sum((r.get("expected_modes") or {}).values())
                   for r in rounds) if rounds else 0
    pending = sum(int(r.get("pending") or 0) for r in stats)
    def _expected_of(record: Dict[str, Any]) -> int:
        modes = record.get("expected_modes")
        if isinstance(modes, dict):
            return sum(modes.values())
        value = record.get("expected")
        return int(value) if isinstance(value, (int, float)) else 0

    underfilled = [r.get("round") for r in stats
                   if int(r.get("pending") or 0) < _expected_of(r)]
    actions = stage.get("action_counts") or {}
    trials = stage.get("trials") or []
    statuses = [t.get("status") for t in trials]
    activations = stage.get("activations") or []
    best = stage.get("best") or {}
    return {
        "dataset": dataset,
        "task_type": ((data["done"] or {}).get("tags") or {}).get("task_type"),
        "n_rounds": len(rounds),
        "candidates_expected": expected,
        "candidates_pending": pending,
        "rounds_underfilled": len(underfilled),
        "underfilled_rounds": " ".join(str(r) for r in underfilled),
        "llm_calls": stage.get("llm_calls"),
        "llm_failures": stage.get("llm_failures"),
        "n_evals": len(trials),
        "n_success_trials": sum(1 for s in statuses if s == "SUCCESS"),
        "n_failed_trials": sum(1 for s in statuses if s not in ("SUCCESS", None)),
        "n_unique_configs": stage.get("n_unique_configs"),
        "best_cost": (best or {}).get("cost"),
        "best_slot": (best or {}).get("slot"),
        "initial": actions.get("INITIAL", 0),
        "same_family": actions.get("SAME_FAMILY", 0),
        "same_family_coarse": actions.get("SAME_FAMILY_COARSE", 0),
        "cross_family": actions.get("CROSS_FAMILY", 0),
        "explore": actions.get("EXPLORE", 0),
        "n_activations": len(activations),
        "n_composite_activations": sum(1 for a in activations if a.get("composite")),
        "n_families_touched": len(stage.get("family_attempts") or {}),
        "pre_specified_family": stage.get("pre_specified_family"),
        "metadata_source": diagnostics.get("metadata_source"),
        "fair_isolation_claim": diagnostics.get("fair_isolation_claim"),
        "elapsed_seconds": (data["done"] or {}).get("elapsed_seconds"),
    }


def iter_failed_attempts(run_root: Path) -> Iterator[str]:
    for done in sorted(run_root.glob(f"{DATASET_DIR}/*/seed_*/attempt_*/done.json")):
        payload = _read_json(done)
        if payload and str(payload.get("status", "")).lower() != "success":
            dataset = done.parents[2].name
            yield f"{dataset} :: {done.parent.relative_to(run_root)} ({payload.get('status')})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    run_root = Path(args.runs_dir).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for dataset_dir in sorted((run_root / DATASET_DIR).iterdir()):
        if not dataset_dir.is_dir():
            continue
        attempt = latest_attempt(dataset_dir)
        loaded = load_diagnostics(attempt) if attempt else None
        if not loaded:
            missing.append(dataset_dir.name)
            continue
        rows.append(summarize(dataset_dir.name, loaded))

    table = pd.DataFrame(rows).sort_values("dataset")
    table.to_csv(out / "ktg_diagnostics.csv", index=False)

    print(table[[
        "dataset", "n_rounds", "candidates_pending", "rounds_underfilled",
        "llm_failures", "n_evals", "n_unique_configs", "best_cost",
    ]].to_string(index=False))

    failed = list(iter_failed_attempts(run_root))
    if missing:
        print("\n缺少 recommendation 的数据集:", ", ".join(missing))
    if failed:
        print("\n失败的 attempt:")
        for line in failed:
            print("  ", line)
    problems = table[(table["rounds_underfilled"] > 0)
                     | (table["llm_failures"].fillna(0) > 0)
                     | (table["n_evals"] != 50)]
    if len(problems):
        print("\n需要复核的数据集:")
        print(problems[["dataset", "rounds_underfilled", "llm_failures",
                        "n_evals"]].to_string(index=False))
    print(f"\n输出: {out / 'ktg_diagnostics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
