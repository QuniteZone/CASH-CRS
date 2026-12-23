#!/usr/bin/env python
"""只读进度与 ETA 检查：baseline_5methods_35ds_3seeds_b100。"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml

EXPERIMENT = "baseline_5methods_35ds_3seeds_b100"
METHODS = ["RS", "BO", "AC", "AMG", "LLM-CASH"]
CANON = {"LLM-CASH": "LLMCASH"}
WORKERS = 35


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_time(value: str) -> datetime:
    text = str(value).strip().replace("Z", "+00:00")
    # Python 3.10 的 fromisoformat 不接受 +0800，只接受 +08:00。
    if re.search(r"[+-]\d{4}$", text):
        text = text[:-5] + text[-5:-2] + ":" + text[-2:]
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return datetime.now().astimezone()
    return parsed if parsed.tzinfo is not None else parsed.astimezone()


def _load_plan(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _load_catalog(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return dict((yaml.safe_load(handle) or {}).get("datasets") or {})


def _expected_specs(plan: Dict[str, Any], catalog: Dict[str, Dict[str, Any]]) -> Dict[str, List[Tuple[str, int]]]:
    datasets = [str(item) for item in (plan.get("datasets") or {}).get("all") or []]
    seeds = [int(seed) for seed in plan.get("seeds") or [42]]
    specs: Dict[str, List[Tuple[str, int]]] = {}
    for method in METHODS:
        applicable = []
        for dataset in datasets:
            task_type = str(catalog.get(dataset, {}).get("task_type") or "auto").lower()
            if method == "AC" and task_type != "classification":
                continue
            applicable.append(dataset)
        specs[method] = [(dataset, seed) for dataset in applicable for seed in seeds]
    return specs


def _done_records(run_root: Path) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    latest: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for path in run_root.glob("*/**/done.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        key = (str(record.get("method")), str(record.get("dataset")), int(record.get("seed") or 0))
        previous = latest.get(key)
        if previous is None or int(record.get("attempt") or 0) >= int(previous.get("attempt") or 0):
            latest[key] = record
    return latest


def _current_phase(log_path: Path) -> Tuple[str, int, float]:
    if not log_path.is_file():
        return "", 0, 0.0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"阶段 (\d+)/5：([A-Z\-]+)", text)
    if not matches:
        return "", 0, 0.0
    index, method = matches[-1]
    elapsed = 0.0
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "etimes=,args="], text=True, stderr=subprocess.DEVNULL,
        )
        for line in output.splitlines():
            if "run_method_comparison.py" in line and f"--methods {method}" in line:
                parts = line.strip().split(None, 1)
                if parts and parts[0].isdigit():
                    elapsed = float(parts[0])
                    break
    except Exception:
        pass
    return method, int(index), elapsed


def _baseline_elapsed(manifest: Path) -> Dict[Tuple[str, str], float]:
    """从 v2 单 seed 结果估计每个 (method, dataset) 的耗时（秒）。"""
    per_key: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    if not manifest.is_file():
        return {}
    for line in manifest.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except Exception:
            continue
        if record.get("status") != "success":
            continue
        per_key[(str(record.get("method")), str(record.get("dataset")))].append(
            float(record.get("elapsed_seconds") or 0.0)
        )
    return {
        key: sorted(values)[len(values) // 2]
        for key, values in per_key.items() if values
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--plan", default=None)
    parser.add_argument("--catalog", default=None)
    parser.add_argument("--v2-manifest", default=None)
    args = parser.parse_args()

    root = _project_root()
    script_dir = Path(__file__).resolve().parent
    plan_path = Path(args.plan) if args.plan else (
        script_dir / "configs" / f"{args.experiment}.yaml"
    )
    catalog_path = Path(args.catalog) if args.catalog else (
        root / "Config" / "datasets_benchmark_v2.yaml"
    )
    runs_dir = Path(args.runs_dir) if args.runs_dir else script_dir / "runs" / args.experiment
    results_dir = Path(args.results_dir) if args.results_dir else script_dir / "results" / args.experiment
    log_path = results_dir / "logs" / "launcher.out"
    v2_manifest = Path(args.v2_manifest) if args.v2_manifest else (
        script_dir / "results" / "cash_comparison_35ds_v2_b100c50" / "manifest.jsonl"
    )

    plan = _load_plan(plan_path)
    catalog = _load_catalog(catalog_path)
    specs = _expected_specs(plan, catalog)
    done = _done_records(runs_dir)

    total_expected = sum(len(items) for items in specs.values())
    done_keys = set(done)
    success = sum(1 for record in done.values() if record.get("status") == "success")
    failed_records = [record for record in done.values() if record.get("status") != "success"]

    # 总体开始时间
    env_path = results_dir / "environment.json"
    started_at = None
    if env_path.is_file():
        try:
            started_at = _parse_time(json.loads(env_path.read_text(encoding="utf-8"))["recorded_at"])
        except Exception:
            started_at = None
    if started_at is None:
        starts = [
            _parse_time(str(record.get("started_at")))
            for record in done.values() if record.get("started_at")
        ]
        started_at = min(starts) if starts else datetime.now().astimezone()
    now = datetime.now().astimezone()
    overall_elapsed = max((now - started_at).total_seconds(), 0.0)

    current_method, current_index, current_elapsed = _current_phase(log_path)
    baseline = _baseline_elapsed(v2_manifest)
    method_median = {}
    for method in METHODS:
        values = [value for (name, _dataset), value in baseline.items() if name == CANON.get(method, method)]
        method_median[method] = sorted(values)[len(values) // 2] if values else 600.0

    # 粗略 ETA：当前阶段按“v2 三 seed 预计墙钟 - 已运行时间”，
    # 未开始阶段按 v2 三 seed 预计墙钟；每阶段至少保留一个最长 run。
    remaining_seconds = 0.0
    method_rows = []
    phase_order = [name for name in METHODS]
    current_pos = phase_order.index(current_method) if current_method in phase_order else len(phase_order)
    for pos, method in enumerate(phase_order):
        expected = specs.get(method, [])
        done_for_method = [key for key in done_keys if key[0] == CANON.get(method, method)]
        remaining = [key for key in expected if (CANON.get(method, method), key[0], key[1]) not in done_keys]
        work = sum(
            baseline.get((CANON.get(method, method), dataset), method_median[method])
            for dataset, _seed in remaining
        )
        longest = max(
            (baseline.get((CANON.get(method, method), dataset), method_median[method])
             for dataset, _seed in remaining),
            default=0.0,
        )
        nominal_wall = max(work / WORKERS, longest)
        if pos < current_pos:
            method_wall = 0.0
        elif pos == current_pos:
            method_wall = max(nominal_wall - current_elapsed, longest * 0.25 if remaining else 0.0)
        else:
            method_wall = nominal_wall
        remaining_seconds += method_wall
        method_rows.append({
            "method": method,
            "done": len(done_for_method),
            "expected": len(expected),
            "remaining": len(remaining),
            "wall_hours": method_wall / 3600.0,
        })

    remaining_seconds *= 1.08  # 阶段切换与调度开销
    eta = now + timedelta(seconds=max(remaining_seconds, 0.0))

    print(f"检查时间: {now:%Y-%m-%d %H:%M:%S %z}")
    print(f"实验: {args.experiment}")
    print(f"全局进度: {success}/{total_expected} 成功 "
          f"({(100.0 * success / total_expected if total_expected else 0):.1f}%)")
    print(f"当前阶段: {current_method or '未开始'} "
          f"({current_index}/5)，已运行 {current_elapsed / 3600:.2f}h")
    print(f"总运行时长: {overall_elapsed / 3600:.2f}h")
    print(f"失败/超时/其他: {len(failed_records)}")
    if failed_records:
        for record in failed_records[:5]:
            print(f"  - {record.get('method')} | {record.get('dataset')} | "
                  f"seed={record.get('seed')} | {record.get('status')} | {record.get('error', '')}")
    print("各方法:")
    for row in method_rows:
        print(f"  {row['method']:8s} 完成 {row['done']:3d}/{row['expected']:3d} "
              f"剩余 {row['remaining']:3d}，预计本阶段 {row['wall_hours']:.1f}h")
    print(f"粗略剩余: {remaining_seconds / 3600:.1f}h，预计完成: {eta:%Y-%m-%d %H:%M}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
