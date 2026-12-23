#!/usr/bin/env python
"""Supplemental worker pool for scaling an existing experiment run to 20.

It loads the exact RunSpec definitions from the experiment's ``specs.json``
slice (same method/profile/overrides/tags/timeout as the original plan), skips
any spec that already has an attempt directory (so it cannot race an in-flight
run from the original scheduler), and executes the remaining specs through
``common.execute_runs`` while appending to the same ``manifest.jsonl``.

The original scheduler's ``plan.json`` / ``specs.json`` / ``preflight.json``
are not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import common


def _parse_slice(text: str, total: int) -> slice:
    if not text:
        return slice(0, total)
    if ":" not in text:
        raise ValueError(f"非法 --spec-slice: {text!r}，应为 start:end")
    start_s, end_s = text.split(":", 1)
    start = int(start_s) if start_s else 0
    end = int(end_s) if end_s else total
    return slice(start, end)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument(
        "--catalog",
        default=str(common.PROJECT_ROOT / "Config" / "datasets_benchmark_v3.yaml"),
    )
    parser.add_argument("--spec-slice", default="",
                        help="specs.json 的 [start:end) 切片，例如 60:90")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=172800)
    parser.add_argument("--skip-existing", action="store_true",
                        help="跳过已有任意 attempt_* 目录的 spec，避免与主调度重跑冲突")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    results_dir = common.DEFAULT_RESULTS_DIR / common.safe_component(args.experiment)
    runs_dir = common.DEFAULT_RUNS_DIR
    specs_path = results_dir / "specs.json"
    payload = json.loads(specs_path.read_text(encoding="utf-8"))
    all_specs = list(payload.get("specs") or [])
    sl = _parse_slice(args.spec_slice, len(all_specs))
    selected_raw = all_specs[sl]

    specs = []
    skipped_existing = []
    for item in selected_raw:
        spec = common.RunSpec(
            experiment=args.experiment,
            method=str(item["method"]),
            dataset=str(item["dataset"]),
            seed=int(item["seed"]),
            max_iterations=int(item.get("max_iterations") or 100),
            profile=item.get("profile"),
            overrides=list(item.get("overrides") or []),
            timeout=int(args.timeout),
            tags=dict(item.get("tags") or {}),
        )
        if args.skip_existing:
            run_root = spec.run_dir(runs_dir)
            if run_root.is_dir() and any(
                p.is_dir() and p.name.startswith("attempt_")
                for p in run_root.iterdir()
            ):
                skipped_existing.append((spec.dataset, spec.seed, str(run_root)))
                continue
        specs.append(spec)

    print(f"[SUPPLEMENT] experiment={args.experiment} slice={args.spec_slice} "
          f"raw={len(selected_raw)} selected={len(specs)} "
          f"skipped_existing={len(skipped_existing)} workers={args.workers}",
          flush=True)
    for ds, sd, root in skipped_existing:
        print(f"[SUPPLEMENT][SKIP-EXISTING] {ds} seed={sd} {root}", flush=True)
    for spec in specs:
        print(f"[SUPPLEMENT][PLAN] {spec.dataset} seed={spec.seed} "
              f"max_iterations={spec.max_iterations}", flush=True)

    if not specs:
        print("[SUPPLEMENT] 没有需要执行的 specs", flush=True)
        return 0

    results = common.execute_runs(
        specs,
        runs_dir=runs_dir,
        catalog_path=Path(args.catalog),
        workers=args.workers,
        force=False,
        dry_run=args.dry_run,
        manifest_path=None if args.dry_run else results_dir / "manifest.jsonl",
    )
    counts = Counter(row.status for row in results)
    summary = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    print(f"[SUPPLEMENT] finished: {summary}", flush=True)
    return 0 if all(row.status in {"success", "skipped"} for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
