#!/usr/bin/env python
"""Read-only progress monitor for V9 on local qwen4-35b, budget=100.

Only appends to the progress log when --append-log is passed; never prints
credentials or prompt contents.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

EXP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_ROOT.parent.parent
EXPERIMENT = "paper_30ds_3seeds_b100_qwen4_v9"
METHOD_DIR = "CASH-CRS-KAMG-V9"
RESULTS = EXP_ROOT / "results" / EXPERIMENT
RUNS = EXP_ROOT / "runs" / EXPERIMENT / METHOD_DIR
LOG_PATH = PROJECT_ROOT / "文档资料" / "2026-12-20 论文标准_V9_qwen4_b100_进度日志.md"
META_PATH = RESULTS / "launch_meta.txt"
TOTAL_RUNS = 90


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _parse_meta() -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        for line in META_PATH.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


def _proc_cmdlines() -> Iterable[tuple[int, str]]:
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


def _count_worker_procs() -> int:
    n = 0
    for _, line in _proc_cmdlines():
        if "CASH-CRS-KAMG-v9/run.py" in line and "paper_30ds_3seeds_b100_qwen4_v9" in line:
            n += 1
    return n


def _attempt_dirs() -> List[Path]:
    dirs: List[Path] = []
    if not RUNS.is_dir():
        return dirs
    for dataset_dir in RUNS.iterdir():
        if not dataset_dir.is_dir():
            continue
        for seed_dir in dataset_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            for entry in seed_dir.iterdir():
                if entry.is_dir() and re.match(r"^attempt_\d+$", entry.name):
                    dirs.append(entry)
    return dirs


def _done_rows(attempt_dirs: List[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for attempt in attempt_dirs:
        done = attempt / "done.json"
        if not done.is_file():
            continue
        try:
            row = json.loads(done.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        row.setdefault("_attempt_dir", str(attempt))
        rows.append(row)
    return rows


def _usage_rows() -> List[Dict[str, Any]]:
    path = RESULTS / "llm_usage.jsonl"
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if "CASH-CRS-KAMG-V9" not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = str(row.get("run_id") or "")
            if "CASH-CRS-KAMG-V9" in rid and EXPERIMENT in rid:
                rows.append(row)
    return rows


def _scan_stderr(attempt_dirs: List[Path]) -> Dict[str, int]:
    patterns = {
        "RuntimeError": "RuntimeError",
        "empty_content": "empty content",
        "connection_error": "Connection error",
        "api_timeout": "Timeout",
        "insufficient_balance": "Insufficient Balance",
        "http_402": "402",
        "cudaErrorNoDevice": "cudaErrorNoDevice",
        "training_failed": "Training failed",
        "traceback": "Traceback",
    }
    counts = {k: 0 for k in patterns}
    for attempt in attempt_dirs:
        f = attempt / "stderr.log"
        if not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for k, needle in patterns.items():
            if needle in text:
                counts[k] += 1
    return counts


def _fmt_sec(seconds: Any) -> str:
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return "-"
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _start_elapsed_h(attempt: Path) -> float:
    try:
        cm = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
        started = _dt.datetime.fromisoformat(str(cm.get("created_at")))
        if started.tzinfo is not None:
            now = _dt.datetime.now(started.tzinfo)
        else:
            now = _dt.datetime.now()
        return max(0.0, (now - started).total_seconds() / 3600.0)
    except Exception:  # noqa: BLE001
        try:
            return max(0.0, (_dt.datetime.now().timestamp() - attempt.stat().st_mtime) / 3600.0)
        except OSError:
            return 0.0


def _per_dataset_table() -> List[str]:
    """Return markdown rows for all 30 datasets (3 seeds each)."""
    plan_path = RESULTS / "plan.json"
    try:
        datasets = list(json.loads(plan_path.read_text(encoding="utf-8")).get("datasets") or [])
    except (OSError, json.JSONDecodeError):
        return []
    task_types: Dict[str, str] = {}
    try:
        cat = yaml.safe_load((PROJECT_ROOT / "Config" / "datasets_benchmark_v3.yaml").read_text(encoding="utf-8"))
        raw = cat.get("datasets") if isinstance(cat, dict) else None
        if isinstance(raw, dict):
            for name, meta in raw.items():
                if isinstance(meta, dict):
                    tt = str(meta.get("task_type") or meta.get("task") or "?")
                    task_types[name] = "分类" if tt.lower().startswith("class") else ("回归" if tt.lower().startswith("reg") else tt)
        if not task_types and isinstance(cat, dict):
            for name, meta in cat.items():
                if isinstance(meta, dict) and ("task_type" in meta or "task" in meta):
                    tt = str(meta.get("task_type") or meta.get("task") or "?")
                    task_types[name] = "分类" if tt.lower().startswith("class") else ("回归" if tt.lower().startswith("reg") else tt)
    except Exception:  # noqa: BLE001
        pass

    cells: Dict[tuple[str, int], str] = {}
    for dataset_dir in (RUNS.iterdir() if RUNS.is_dir() else []):
        if not dataset_dir.is_dir():
            continue
        for seed_dir in dataset_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
            except ValueError:
                continue
            attempts = []
            for entry in seed_dir.iterdir():
                m = re.match(r"^attempt_(\d+)$", entry.name)
                if entry.is_dir() and m:
                    attempts.append((int(m.group(1)), entry))
            if not attempts:
                continue
            attempts.sort(key=lambda x: x[0])
            cur = attempts[-1][1]
            done = cur / "done.json"
            if done.is_file():
                try:
                    row = json.loads(done.read_text(encoding="utf-8"))
                    st = str(row.get("status") or "?")
                    el = float(row.get("elapsed_seconds") or 0) / 3600.0
                except (OSError, json.JSONDecodeError):
                    st, el = "?", 0.0
                label = {"success": "成功", "failed": "失败", "timeout": "超时"}.get(st, st)
                cells[(dataset_dir.name, seed)] = f"{label} {el:.2f}h"
            else:
                el = _start_elapsed_h(cur)
                cells[(dataset_dir.name, seed)] = f"运行中 {el:.2f}h"

    lines = [
        "- **逐数据集进度（30 数据集）**：",
        "| 数据集 | 类型 | seed 42 | seed 43 | seed 44 | 汇总 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for ds in datasets:
        vals = []
        counts = collections.Counter()
        for seed in (42, 43, 44):
            cell = cells.get((ds, seed), "排队")
            vals.append(cell)
            counts[cell.split()[0] if cell else "排队"] += 1
        summary = " / ".join(f"{k}{v}" for k, v in sorted(counts.items()))
        lines.append(
            f"| {ds} | {task_types.get(ds, '?')} | " + " | ".join(vals) + f" | {summary} |"
        )
    return lines


def build_report() -> str:
    now = _now()
    meta = _parse_meta()
    pid_text = ""
    try:
        pid_text = (RESULTS / "run.pid").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    pid = int(pid_text) if pid_text.isdigit() else 0
    runner_alive = bool(pid and Path(f"/proc/{pid}").is_dir())
    worker_procs = _count_worker_procs()

    attempt_dirs = _attempt_dirs()
    done_rows = _done_rows(attempt_dirs)
    statuses = collections.Counter(str(r.get("status") or "unknown") for r in done_rows)
    done_count = len(done_rows)
    started = len(attempt_dirs)
    started_unfinished = max(0, started - done_count)
    queued = max(0, TOTAL_RUNS - started)

    running_info = []
    for attempt in attempt_dirs:
        if not (attempt / "done.json").is_file():
            rel = attempt.relative_to(RUNS).as_posix()
            running_info.append((rel, _start_elapsed_h(attempt)))
    running_info.sort(key=lambda x: x[0])

    durations = [float(r.get("elapsed_seconds") or 0) for r in done_rows
                 if r.get("status") == "success"]
    dur_median = statistics.median(durations) if durations else 0.0
    dur_mean = statistics.mean(durations) if durations else 0.0

    usage = _usage_rows()
    calls = len(usage)
    hit = sum(int(x.get("prompt_cache_hit_tokens") or 0) for x in usage)
    miss = sum(int(x.get("prompt_cache_miss_tokens") or 0) for x in usage)
    prompt = sum(int(x.get("prompt_tokens") or 0) for x in usage)
    completion = sum(int(x.get("completion_tokens") or 0) for x in usage)
    total_tokens = sum(int(x.get("total_tokens") or 0) for x in usage)
    max_tokens_dist = collections.Counter(str(x.get("max_tokens")) for x in usage)
    at_cap = sum(
        1 for x in usage
        if x.get("max_tokens") is not None
        and x.get("completion_tokens") is not None
        and int(x["completion_tokens"]) >= int(x["max_tokens"])
    )
    empty_content = sum(1 for x in usage if not x.get("completion_chars"))
    completion_median = statistics.median(
        [int(x.get("completion_tokens") or 0) for x in usage]
    ) if usage else 0

    stderr_counts = _scan_stderr(attempt_dirs)
    recent = sorted(done_rows, key=lambda r: str(r.get("finished_at") or ""), reverse=True)[:3]

    alerts: List[str] = []
    if not runner_alive and done_count < TOTAL_RUNS:
        alerts.append(f"告警：runner PID {pid or '?'} 不存在，但仅完成 {done_count}/{TOTAL_RUNS}")
    if stderr_counts["empty_content"] or empty_content:
        alerts.append(
            f"告警：空回复 {empty_content} 次（stderr 涉及 {stderr_counts['empty_content']} 个 run）"
        )
    if stderr_counts["connection_error"] or stderr_counts["api_timeout"]:
        alerts.append(
            "告警：stderr 出现 Connection error / Timeout（qwen4 服务端并发或延迟可能不足）"
        )
    if stderr_counts["insufficient_balance"] or stderr_counts["http_402"]:
        alerts.append("告警：stderr 出现余额 / HTTP 402 迹象")
    if stderr_counts["cudaErrorNoDevice"]:
        alerts.append("告警：stderr 出现 cudaErrorNoDevice")
    if statuses.get("failed") or statuses.get("timeout"):
        alerts.append(f"提醒：已完成中 failed={statuses.get('failed', 0)}, timeout={statuses.get('timeout', 0)}")

    lines = [f"## 进度报告（{now}）", ""]
    lines.append(
        f"- **进程**：runner PID {pid or '?'} {'存活' if runner_alive else '未存活'}；"
        f"V9(qwen4) worker 进程数 {worker_procs}"
    )
    lines.append(
        f"- **总体**：共 {TOTAL_RUNS} runs（30 数据集 × 3 seeds，max_iterations=100）；"
        f"已启动 {started}；已完成 {done_count}/{TOTAL_RUNS} "
        f"（success {statuses.get('success', 0)} / failed {statuses.get('failed', 0)} / "
        f"timeout {statuses.get('timeout', 0)}）；已启动未完成 {started_unfinished}；未启动 {queued}"
    )
    lines.append(
        f"- **LLM（qwen4-35b，本轮）**：{calls:,} 次；prompt {prompt:,}（hit {hit:,} / miss {miss:,}）；"
        f"completion {completion:,}（中位数 {int(completion_median):,}）；total {total_tokens:,} tokens；"
        f"max_tokens 分布 {dict(max_tokens_dist.most_common(3))}；触顶 {at_cap} 次；"
        f"空回复 {empty_content} 次（本地自部署模型，无 API 费用）"
    )
    lines.append(
        "- **stderr 扫描**：" + ", ".join(f"{k}={v}" for k, v in stderr_counts.items())
    )
    if recent:
        lines.append("- **最近 3 个完成**：")
        for r in recent:
            lines.append(
                f"  - {r.get('dataset')} | seed={r.get('seed')} | {r.get('status')} | "
                f"{_fmt_sec(r.get('elapsed_seconds'))} | {r.get('finished_at', '')}"
            )
    else:
        lines.append("- **最近 3 个完成**：暂无")
    if durations:
        lines.append(
            f"- **已完成耗时统计**：success n={len(durations)}，中位数 {dur_median/3600:.2f}h，"
            f"均值 {dur_mean/3600:.2f}h，最大 {max(durations)/3600:.2f}h"
        )
    if running_info:
        lines.append(f"- **运行中 ({len(running_info)})**：")
        for rel, el in running_info[:35]:
            lines.append(f"  - {rel} | 已运行 {el:.2f}h")
    else:
        lines.append("- **运行中**：无")
    lines.append(
        f"- **配置**：model={meta.get('model', 'qwen4-35b')}；api_base={meta.get('api_base', '-')}；"
        f"thinking=off；max_iterations={meta.get('max_iterations', '100')}；"
        f"启动 {meta.get('launch_time', '?')}；host={meta.get('host', '?')}"
    )
    lines.extend(_per_dataset_table())
    lines.append("- **告警/提醒**：")
    if alerts:
        for a in alerts:
            lines.append(f"  - {a}")
    else:
        lines.append("  - 无")
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--append-log", action="store_true")
    args = parser.parse_args(argv)
    report = build_report()
    print(report)
    if args.append_log:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write("\n" + report + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
