#!/usr/bin/env python
"""Run a branch-B screen batch: several V11 variants x 10 datasets at up to 30 workers.

The caller must inject ANTHROPIC_AUTH_TOKEN through the environment.  This
script never reads/stores/prints credentials.  It first verifies that the
30-run baseline experiment is not active, then launches subprocesses that use
the existing temp-method/run_prototype.py hook (V11 itself is untouched).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from temp_method.common import PROJECT_ROOT  # noqa: E402

DEFAULT_DATASETS = [
    "online-shoppers",
    "diabetic-retinopathy",
    "support2",
    "scene_312",
    "in-vehicle-coupon",
    "pol_201",
    "elevators_216",
    "socmob_541",
    "airfoil_self_noise_44957",
    "wine-reviews",
]

BASE_OVERRIDES = [
    ("runtime.model_threads", "1"),
    ("method_options.model", "qwen4-35b-a3b"),
    ("method_options.api_base", "http://210.40.16.205:36542/v1"),
    ("method_options.timeout", "600"),
    ("method_options.max_retries", "3"),
    ("method_options.temperature", "0.0"),
    ("second_stage.temperature", "0.0"),
    ("method_options.preprocess_variant", "smart_clip"),
    ("method_options.max_trial_seconds", "900"),
    ("second_stage.n_warm", "30"),
    ("second_stage.n_rounds", "14"),
    ("second_stage.n_candidates_per_round", "5"),
    ("second_stage.prompt_variant", "v9mem"),
    ("second_stage.repair_variant", "full"),
    ("second_stage.max_tokens", "8192"),
    ("second_stage.tried_scope", "llm"),
    ("second_stage.save_prompt", "true"),
]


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


def _baseline_active() -> List[int]:
    pids = []
    for pid, cmd in _proc_cmdlines():
        if "paper_30ds_3seeds_b100_qwen4_baselines" in cmd and "/run.py" in cmd:
            pids.append(pid)
        elif "run_method_comparison.py" in cmd and "paper_30ds_3seeds_b100_qwen4_baselines" in cmd:
            pids.append(pid)
    return pids


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _merged_overrides(variant: Dict[str, Any]) -> List[str]:
    values = dict(BASE_OVERRIDES)
    for key, val in (variant.get("overrides") or {}).items():
        values[str(key)] = str(val)
    # Variant-level api/model convenience overrides.
    if variant.get("api_base"):
        values["method_options.api_base"] = str(variant["api_base"])
    if variant.get("model"):
        values["method_options.model"] = str(variant["model"])
    return [f"{k}={v}" for k, v in values.items()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="batch JSON spec path")
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--catalog", default=str(PROJECT_ROOT / "Config" / "datasets_benchmark_v3.yaml"))
    ap.add_argument("--profile", default="cash_crs_kamg_v11")
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--allow-shared", action="store_true",
                    help="override the active-baseline safety check (normally not used)")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_AUTH_TOKEN") and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_AUTH_TOKEN/ANTHROPIC_API_KEY not set in environment", file=sys.stderr)
        return 2
    active = _baseline_active()
    if active and not args.allow_shared:
        print(f"ERROR: baseline experiment still active (PIDs {active}); refusing to start", file=sys.stderr)
        return 3

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    variants = list(spec.get("variants") or [])
    if not variants:
        print("ERROR: spec has no variants", file=sys.stderr)
        return 2
    datasets = list(spec.get("datasets") or DEFAULT_DATASETS)
    seed = int(args.seed if args.seed is not None else spec.get("seed", 42))
    workers = int(args.workers if args.workers is not None else spec.get("workers", min(30, len(variants) * len(datasets))))
    if workers < 1 or workers > 30:
        ap.error("workers must be between 1 and 30")
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "batch_status.json"
    lock = threading.Lock()

    jobs: List[Dict[str, Any]] = []
    for variant in variants:
        vname = str(variant["name"])
        proto = str(variant.get("prototype") or "v11_config")
        overrides = _merged_overrides(variant)
        for ds in datasets:
            cell = out_root / vname / f"seed_{seed}" / ds / f"seed_{seed}" / "attempt_1"
            result_dir = cell / "result"
            logs_dir = cell / "logs"
            prompts_dir = cell / "prompts"
            log_path = out_root / vname / f"seed_{seed}" / ds / "run.log"
            job = {
                "variant": vname, "prototype": proto, "dataset": ds,
                "seed": seed, "cell": str(cell), "log": str(log_path),
                "result_dir": str(result_dir), "logs_dir": str(logs_dir),
                "prompts_dir": str(prompts_dir), "overrides": overrides,
                "status": "queued", "pid": None,
            }
            jobs.append(job)
    payload: Dict[str, Any] = {
        "batch_name": spec.get("batch_name", out_root.name),
        "started_at": _now(), "phase": "running",
        "worker_limit": workers, "seed": seed, "max_iterations": args.max_iterations,
        "variant_names": [str(v["name"]) for v in variants],
        "datasets": datasets, "jobs": {},
    }
    for job in jobs:
        key = f"{job['variant']}/{job['dataset']}"
        payload["jobs"][key] = {
            "status": "queued", "variant": job["variant"], "dataset": job["dataset"],
            "log": job["log"],
        }
    _write_json(status_path, payload)

    def _run(job: Dict[str, Any]) -> Dict[str, Any]:
        key = f"{job['variant']}/{job['dataset']}"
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
        env.setdefault("CASH_LLM_EXTRA_BODY_JSON", '{"chat_template_kwargs": {"enable_thinking": false}}')
        env["CASH_LLM_USAGE_LOG"] = str(out_root / job["variant"] / f"seed_{job['seed']}" / job["dataset"] / "llm_usage.jsonl")
        env["V12_VARIANT_NAME"] = job["variant"]
        with lock:
            payload["jobs"][key].update({"status": "running", "started_at": _now()})
            _write_json(status_path, payload)
        t0 = time.time()
        with open(job["log"], "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env,
                                    stdout=log, stderr=subprocess.STDOUT, text=True)
            with lock:
                payload["jobs"][key]["pid"] = int(proc.pid)
                _write_json(status_path, payload)
            rc = proc.wait()
        elapsed = round(time.time() - t0, 2)
        status = "success" if rc == 0 else "failed"
        with lock:
            payload["jobs"][key].update({
                "status": status, "returncode": int(rc),
                "elapsed_seconds": elapsed, "finished_at": _now(),
            })
            _write_json(status_path, payload)
            print(f"[{_now()}] {job['variant']} / {job['dataset']}: rc={rc} elapsed={elapsed}s", flush=True)
        return {"variant": job["variant"], "dataset": job["dataset"],
                "status": status, "returncode": int(rc), "elapsed_seconds": elapsed,
                "log": job["log"]}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run, job) for job in jobs]
            results = []
            for fut in concurrent.futures.as_completed(futures):
                try:
                    results.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    results.append({"status": "error", "error": str(exc)})
        _write_json(out_root / "batch_summary.json", results)
        with lock:
            payload["phase"] = "complete"
            payload["finished_at"] = _now()
            payload["success"] = sum(1 for x in results if x.get("status") == "success")
            payload["failed"] = sum(1 for x in results if x.get("status") != "success")
            _write_json(status_path, payload)
        print(f"batch complete: {payload['success']} success, {payload['failed']} failed", flush=True)
    except Exception as exc:  # noqa: BLE001
        with lock:
            payload["phase"] = "error"
            payload["error"] = str(exc)
            payload["finished_at"] = _now()
            _write_json(status_path, payload)
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
