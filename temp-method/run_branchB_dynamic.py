#!/usr/bin/env python
"""Fill free qwen worker slots with the next branch-B batch dynamically.

The currently running batch (e.g., branchB_batch3) keeps its 30 workers.
This supervisor polls live ``run_prototype.py`` processes and launches jobs
from the next batch (e.g., branchB_batch4) as soon as any slot becomes free,
while keeping total active workers <= --max-total (30).

Credentials: caller injects ANTHROPIC_AUTH_TOKEN via environment; this script
never reads/stores/prints credentials.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from temp_method.common import PROJECT_ROOT  # noqa: E402
from run_branchB_screen import _merged_overrides, _write_json, DEFAULT_DATASETS  # noqa: E402


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _proc_cmdlines():
    proc = Path("/proc")
    if not proc.is_dir():
        return
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if raw:
            yield int(entry.name), raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def _all_prototype_pids() -> set[int]:
    pids = set()
    for pid, cmd in _proc_cmdlines():
        if "run_prototype.py" in cmd and "--prototype" in cmd:
            pids.add(pid)
    return pids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--prev-status", required=True,
                    help="batch_status.json of the currently running batch")
    ap.add_argument("--max-total", type=int, default=30)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--catalog", default=str(PROJECT_ROOT / "Config" / "datasets_benchmark_v3.yaml"))
    ap.add_argument("--profile", default="cash_crs_kamg_v11")
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None,
                    help="nominal batch worker count recorded in status (default from spec)")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_AUTH_TOKEN") and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_AUTH_TOKEN/ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 2
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    variants = list(spec.get("variants") or [])
    if not variants:
        print("ERROR: spec has no variants", file=sys.stderr)
        return 2
    datasets = list(spec.get("datasets") or DEFAULT_DATASETS)
    seed = int(args.seed if args.seed is not None else spec.get("seed", 42))
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "batch_status.json"
    prev_path = Path(args.prev_status)
    nominal_workers = int(args.workers if args.workers is not None else spec.get("workers", 30))

    jobs: List[Dict[str, Any]] = []
    for variant in variants:
        vname = str(variant["name"])
        proto = str(variant.get("prototype") or "v11_config")
        overrides = _merged_overrides(variant)
        for ds in datasets:
            cell = out_root / vname / f"seed_{seed}" / ds / f"seed_{seed}" / "attempt_1"
            jobs.append({
                "key": f"{vname}/{ds}",
                "variant": vname, "prototype": proto, "dataset": ds,
                "seed": seed,
                "result_dir": str(cell / "result"),
                "logs_dir": str(cell / "logs"),
                "prompts_dir": str(cell / "prompts"),
                "log": str(out_root / vname / f"seed_{seed}" / ds / "run.log"),
                "overrides": overrides,
                "status": "queued",
            })
    payload: Dict[str, Any] = {
        "batch_name": spec.get("batch_name", out_root.name),
        "started_at": _now(), "phase": "running",
        "worker_limit": nominal_workers, "max_total_active": args.max_total,
        "seed": seed, "max_iterations": args.max_iterations,
        "variant_names": [str(v["name"]) for v in variants],
        "datasets": datasets, "jobs": {},
    }
    for j in jobs:
        payload["jobs"][j["key"]] = {
            "status": "queued", "variant": j["variant"], "dataset": j["dataset"],
            "log": j["log"],
        }
    _write_json(status_path, payload)
    print(f"[{_now()}] dynamic batch {payload['batch_name']} prepared {len(jobs)} jobs; "
          f"max_total={args.max_total}", flush=True)

    active: Dict[str, Dict[str, Any]] = {}
    pending = list(jobs)
    try:
        while pending or active:
            now = _now()
            # Reap finished jobs.
            for key in list(active):
                item = active[key]
                rc = item["proc"].poll()
                if rc is None:
                    continue
                elapsed = round(time.time() - item["t0"], 2)
                try:
                    item["log_handle"].close()
                except Exception:
                    pass
                status = "success" if rc == 0 else "failed"
                payload["jobs"][key].update({
                    "status": status, "returncode": int(rc),
                    "elapsed_seconds": elapsed, "finished_at": now,
                })
                _write_json(status_path, payload)
                print(f"[{now}] {key}: rc={rc} elapsed={elapsed}s", flush=True)
                active.pop(key, None)

            # Count actual live prototype workers globally (includes previous batch),
            # then fill free slots with pending jobs.
            global_pids = _all_prototype_pids()
            live_total = len(global_pids)
            free = max(0, int(args.max_total) - live_total)
            while free > 0 and pending:
                job = pending.pop(0)
                key = job["key"]
                Path(job["log"]).parent.mkdir(parents=True, exist_ok=True)
                Path(job["result_dir"]).mkdir(parents=True, exist_ok=True)
                cmd = [
                    args.python, "-u", str(HERE / "run_prototype.py"),
                    "--prototype", job["prototype"],
                    "--dataset", job["dataset"],
                    "--seed", str(job["seed"]),
                    "--max-iterations", str(args.max_iterations),
                    "--dataset-catalog", args.catalog,
                    "--profile", args.profile,
                    "--output-dir", job["result_dir"],
                ]
                for item in job["overrides"]:
                    cmd.extend(["--set", item])
                cmd.extend([
                    "--set", f"paths.logs_dir={job['logs_dir']}",
                    "--set", f"paths.prompts_dir={job['prompts_dir']}",
                ])
                env = os.environ.copy()
                env.pop("CUDA_VISIBLE_DEVICES", None)
                env.setdefault("PYTHONNOUSERSITE", "1")
                env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
                env.setdefault("CASH_MODEL_THREADS", "1")
                env.setdefault("CASH_LLM_EXTRA_BODY_JSON",
                               '{"chat_template_kwargs": {"enable_thinking": false}}')
                env["CASH_LLM_USAGE_LOG"] = str(
                    out_root / job["variant"] / f"seed_{job['seed']}" / job["dataset"] / "llm_usage.jsonl"
                )
                env["V12_VARIANT_NAME"] = job["variant"]
                log_handle = open(job["log"], "w", encoding="utf-8")
                t0 = time.time()
                proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env,
                                        stdout=log_handle, stderr=subprocess.STDOUT, text=True)
                payload["jobs"][key].update({
                    "status": "running", "started_at": _now(), "pid": int(proc.pid),
                })
                _write_json(status_path, payload)
                active[key] = {"proc": proc, "t0": t0, "log_handle": log_handle}
                free -= 1
                time.sleep(0.2)
                # Refresh global count after spawn; keep launching based on budget.
                if free > 0 and pending:
                    # Account for the process just spawned.
                    live_total += 1
                    free = max(0, int(args.max_total) - live_total)
            if pending or active:
                time.sleep(max(0.5, float(args.poll)))

        # Finalize
        succ = sum(1 for v in payload["jobs"].values() if v.get("status") == "success")
        fail = sum(1 for v in payload["jobs"].values() if v.get("status") != "success")
        payload["phase"] = "complete"
        payload["finished_at"] = _now()
        payload["success"] = succ
        payload["failed"] = fail
        _write_json(status_path, payload)
        summary = [
            {"variant": v["variant"], "dataset": v["dataset"], "status": v.get("status"),
             "returncode": v.get("returncode"), "elapsed_seconds": v.get("elapsed_seconds"),
             "log": v.get("log")}
            for v in payload["jobs"].values()
        ]
        _write_json(out_root / "batch_summary.json", summary)
        print(f"[{_now()}] dynamic batch complete: {succ} success, {fail} failed", flush=True)
    except Exception as exc:  # noqa: BLE001
        payload["phase"] = "error"
        payload["error"] = str(exc)
        payload["finished_at"] = _now()
        _write_json(status_path, payload)
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
