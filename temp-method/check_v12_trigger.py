#!/usr/bin/env python
"""Read-only checker for the unattended V12 trigger conditions.

Prints a JSON object describing whether:
  * the 3-LLM baseline experiment has finished (PID 1350370 or 270/270), and
  * the five-prototype 10-dataset screening chain (PID 279577) has finished.
Does not start/stop anything or touch running experiments.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
EXP = "paper_30ds_3seeds_b100_qwen4_baselines"
BASELINE_RES = ROOT / "experiences/4.Baseline_Comparison_Results/results" / EXP
BASELINE_RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs" / EXP
PROTO_RES = ROOT / "temp-method/prototype_results"
PROTO_STATUS = PROTO_RES / "validation_status.json"


def _alive(pid: int) -> bool:
    return bool(pid and Path(f"/proc/{pid}").is_dir())


def _read_json(p: Path) -> Dict[str, Any]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _count_baseline_done() -> Dict[str, int]:
    """Count only the 3 LLM baselines (ignore copied RS/BO/AC legacy runs)."""
    counts = {"success": 0, "failed": 0, "timeout": 0, "other": 0}
    if not BASELINE_RUNS.is_dir():
        return counts
    for method_dir in ("AMG", "LLMCASH", "LB-MCTS"):
        root = BASELINE_RUNS / method_dir
        if not root.is_dir():
            continue
        for done in root.glob("*/seed_*/attempt_*/done.json"):
            try:
                status = str(json.loads(done.read_text(encoding="utf-8")).get("status") or "other")
            except Exception:  # noqa: BLE001
                status = "other"
            if status in counts:
                counts[status] += 1
            else:
                counts["other"] += 1
    return counts


def main() -> int:
    runner_pid = 1350370
    chain_pid = 279577
    runner_alive = _alive(runner_pid)
    chain_alive = _alive(chain_pid)
    baseline_status = _read_json(BASELINE_RES / "status.json")
    baseline_counts = _count_baseline_done()
    total_baseline = sum(baseline_counts.values())
    statuses = baseline_status.get("statuses") or {}
    baseline_complete = (
        not runner_alive
        or (total_baseline >= 270)
        or (sum(int(v) for v in statuses.values()) >= 270)
    )
    proto_status = _read_json(PROTO_STATUS)
    proto_phase = proto_status.get("phase")
    proto_results = proto_status.get("results") or {}
    proto_complete = bool(proto_phase == "complete" and not chain_alive)
    if not chain_alive and not proto_complete:
        # Chain crashed or never started; report so caller can inspect.
        proto_exited_incomplete = True
    else:
        proto_exited_incomplete = False
    ready = bool(baseline_complete and (proto_complete or (not chain_alive)))

    payload = {
        "baseline": {
            "experiment": EXP,
            "runner_pid": runner_pid,
            "runner_alive": runner_alive,
            "done_counts_by_done_json": baseline_counts,
            "done_total": total_baseline,
            "status_json_statuses": statuses,
            "status_json_finished_at": baseline_status.get("finished_at"),
            "finished": baseline_complete,
        },
        "prototype_screen": {
            "chain_pid": chain_pid,
            "chain_alive": chain_alive,
            "phase": proto_phase,
            "status_started_at": proto_status.get("started_at"),
            "status_finished_at": proto_status.get("finished_at"),
            "prototype_results_in_status": proto_results,
            "complete": proto_complete,
            "exited_incomplete": proto_exited_incomplete,
        },
        "ready_to_trigger": ready,
        "state_path": str(Path(__file__).resolve().parent / "v12_auto_trigger_state.json"),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
