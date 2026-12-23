#!/usr/bin/env python
"""Sequentially run the 10-dataset screen for search prototypes.

This runner does NOT know or store credentials: the caller must inject
ANTHROPIC_AUTH_TOKEN (and CASH_LLM_EXTRA_BODY_JSON) through the environment.
It runs prototypes one at a time with ``--workers`` (default 2) to respect the
shared qwen4 endpoint concurrency budget.

Status is written to temp-method/prototype_results/validation_status.json.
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from temp_method.common import PROJECT_ROOT  # noqa: E402


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _write_status(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prototypes",
                    default="metaprior_cash,policy_cash,calib_cash,opencash")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--api-base", default="http://210.40.16.205:36542/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--output-root-base", default=str(HERE / "prototype_results"))
    args = ap.parse_args()
    if args.workers < 1 or args.workers > 2:
        ap.error("validation chain default is limited to <=2 workers to protect the shared qwen endpoint")
    if not os.environ.get("ANTHROPIC_AUTH_TOKEN") and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: inject ANTHROPIC_AUTH_TOKEN via environment before running", file=sys.stderr)
        return 2
    prototypes = [x.strip() for x in args.prototypes.split(",") if x.strip()]
    base = Path(args.output_root_base)
    base.mkdir(parents=True, exist_ok=True)
    status_path = base / "validation_status.json"
    log_path = base / "validation_chain.log"
    payload = {
        "started_at": _now(), "phase": "starting", "prototypes": prototypes,
        "worker_limit": args.workers, "seed": args.seed,
        "max_iterations": args.max_iterations,
        "current": None, "results": {},
    }
    _write_status(status_path, payload)
    with log_path.open("a", encoding="utf-8") as log:
        def log_line(msg: str) -> None:
            line = f"[{_now()}] {msg}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
        log_line(f"chain start prototypes={prototypes} workers={args.workers}")
        for proto in prototypes:
            out_root = base / proto / f"seed_{args.seed}"
            env = os.environ.copy()
            env["CASH_LLM_USAGE_LOG"] = str(out_root / "llm_usage.jsonl")
            # Conservative single-threaded model training, matching the V11 protocol.
            env.setdefault("CASH_MODEL_THREADS", "1")
            env.setdefault("PYTHONNOUSERSITE", "1")
            env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
            env.pop("CUDA_VISIBLE_DEVICES", None)
            payload["current"] = proto
            payload["phase"] = "running"
            payload["results"].setdefault(proto, {})
            payload["results"][proto].update({"status": "running", "started_at": _now()})
            _write_status(status_path, payload)
            cmd = [
                args.python, "-u", str(HERE / "run_screen10.py"),
                "--prototype", proto,
                "--workers", str(args.workers),
                "--seed", str(args.seed),
                "--max-iterations", str(args.max_iterations),
                "--api-base", args.api_base,
                "--model", args.model,
                "--output-root", str(out_root),
                "--python", args.python,
            ]
            log_line(f"start {proto}: {' '.join(cmd)}")
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env,
                                  stdout=log, stderr=subprocess.STDOUT, text=True)
            elapsed = round(time.time() - t0, 1)
            # Parse screen_summary.json if produced.
            summary = {}
            try:
                summary = json.loads((out_root / "screen_summary.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                summary = {}
            ok = int(sum(1 for r in summary if r.get("status") == "success"))
            failed = int(sum(1 for r in summary if r.get("status") != "success"))
            payload["results"][proto].update({
                "status": "done" if proc.returncode == 0 else "failed",
                "returncode": int(proc.returncode),
                "elapsed_seconds": elapsed,
                "success": ok, "failed": failed,
                "finished_at": _now(),
                "output_root": str(out_root),
            })
            _write_status(status_path, payload)
            log_line(f"done {proto}: rc={proc.returncode} elapsed={elapsed}s "
                     f"success={ok} failed={failed}")
            if proc.returncode != 0:
                # Continue with remaining prototypes, record failure.
                payload["results"][proto]["note"] = "nonzero return code; see logs"
                _write_status(status_path, payload)
        payload["phase"] = "complete"
        payload["current"] = None
        payload["finished_at"] = _now()
        _write_status(status_path, payload)
        log_line("chain complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
