#!/usr/bin/env python
"""Prepare/run the 10-dataset V11-comparison screen for a search prototype.

Defaults are intentionally conservative: ``--workers 2`` so that, while the
current qwen4 deployment is shared with the running 30-worker baseline
experiment (max_num_seqs=32), at most two LLM runs execute concurrently.
Nothing runs with ``--dry-run``.

Example (later, after approval):
  export ANTHROPIC_AUTH_TOKEN=...   # injected via environment, never stored
  python temp-method/run_screen10.py --prototype calib_cash --workers 2 --dry-run
  python temp-method/run_screen10.py --prototype calib_cash --workers 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from temp_method.common import PROJECT_ROOT, ensure_shared_path  # noqa: E402

SCREEN_DATASETS = [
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

QWEN_OVERRIDES = [
    "runtime.model_threads=1",
    "method_options.model=qwen4-35b-a3b",
    "method_options.api_base=http://210.40.16.205:36542/v1",
    "method_options.timeout=600",
    "method_options.max_retries=3",
    "method_options.temperature=0.0",
    "second_stage.temperature=0.0",
    "method_options.preprocess_variant=smart_clip",
    "method_options.max_trial_seconds=900",
    "second_stage.n_warm=30",
    "second_stage.n_rounds=14",
    "second_stage.n_candidates_per_round=5",
    "second_stage.prompt_variant=v9mem",
    "second_stage.repair_variant=full",
    "second_stage.max_tokens=8192",
    "second_stage.tried_scope=llm",
    "second_stage.save_prompt=true",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prototype", required=True,
                    choices=["metaprior_cash", "policy_cash", "calib_cash", "opencash"])
    ap.add_argument("--datasets", default=",".join(SCREEN_DATASETS),
                    help="comma-separated datasets (default: the 10 V11 screen datasets)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2,
                    help="max concurrent LLM runs (default 2; keep <=2 while baseline uses 30/32)")
    ap.add_argument("--allow-high-concurrency", action="store_true",
                    help="explicitly allow --workers > 2 only after confirming the qwen deployment is free")
    ap.add_argument("--api-base", default="http://210.40.16.205:36542/v1",
                    help="qwen OpenAI-compatible endpoint; override when running on another server")
    ap.add_argument("--model", default="qwen4-35b-a3b",
                    help="qwen model name; override when running on another server")
    ap.add_argument("--output-root", default=None,
                    help="default: temp-method/prototype_results/<prototype>/seed_<seed>")
    ap.add_argument("--catalog", default=str(PROJECT_ROOT / "Config" / "datasets_benchmark_v3.yaml"))
    ap.add_argument("--profile", default="cash_crs_kamg_v11")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.workers < 1 or (args.workers > 2 and not args.allow_high_concurrency):
        ap.error("--workers > 2 requires --allow-high-concurrency after confirming the qwen deployment is free")
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not datasets:
        ap.error("empty dataset list")
    out_root = Path(args.output_root) if args.output_root else (
        HERE / "prototype_results" / args.prototype / f"seed_{args.seed}"
    )
    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        if not os.environ.get("ANTHROPIC_AUTH_TOKEN") and not os.environ.get("ANTHROPIC_API_KEY"):
            print("ERROR: ANTHROPIC_AUTH_TOKEN/ANTHROPIC_API_KEY is not set in environment", file=sys.stderr)
            return 2

    def _cmd(ds: str) -> List[str]:
        out_dir = out_root / ds / f"seed_{args.seed}" / "attempt_1"
        result_dir = out_dir / "result"
        logs_dir = out_dir / "logs"
        prompts_dir = out_dir / "prompts"
        cmd = [
            args.python, "-u", str(HERE / "run_prototype.py"),
            "--prototype", args.prototype,
            "--dataset", ds,
            "--seed", str(args.seed),
            "--max-iterations", str(args.max_iterations),
            "--dataset-catalog", args.catalog,
            "--profile", args.profile,
            "--output-dir", str(result_dir),
        ]
        overrides = []
        for item in QWEN_OVERRIDES:
            if item.startswith("method_options.api_base="):
                item = f"method_options.api_base={args.api_base}"
            elif item.startswith("method_options.model="):
                item = f"method_options.model={args.model}"
            overrides.append(item)
        overrides += [
            f"paths.logs_dir={logs_dir}",
            f"paths.prompts_dir={prompts_dir}",
        ]
        for item in overrides:
            cmd.extend(["--set", item])
        return cmd

    def _run(ds: str) -> Dict[str, object]:
        cmd = _cmd(ds)
        out_dir = out_root / ds / f"seed_{args.seed}" / "attempt_1"
        log_path = out_root / ds / f"seed_{args.seed}" / "run.log"
        if args.dry_run:
            print("[DRY-RUN]", " ".join(cmd))
            return {"dataset": ds, "status": "dry_run"}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as stream:
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=stream,
                                  stderr=subprocess.STDOUT, text=True)
        return {"dataset": ds, "status": "success" if proc.returncode == 0 else "failed",
                "returncode": proc.returncode, "elapsed_seconds": round(time.time() - t0, 2),
                "log": str(log_path)}

    results: List[Dict[str, object]] = []
    if args.dry_run:
        for ds in datasets:
            results.append(_run(ds))
        return 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run, ds): ds for ds in datasets}
        for fut in concurrent.futures.as_completed(futures):
            ds = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                row = {"dataset": ds, "status": "error", "error": str(exc)}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    summary_path = out_root / "screen_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
