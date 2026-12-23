#!/usr/bin/env python
"""Read-only progress monitor for the V9 max_tokens=32768 rerun (round 2).

Writes nothing except appending a markdown snapshot to the progress log when
``--append-log`` is passed.  Never prints credentials or prompt contents.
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

EXP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_ROOT.parent.parent
EXPERIMENT = "paper_30ds_3seeds_b300_v3"
METHOD_DIR = "CASH-CRS-KAMG-V9"
RESULTS = EXP_ROOT / "results" / EXPERIMENT
RUNS = EXP_ROOT / "runs" / EXPERIMENT / METHOD_DIR
LOG_PATH = PROJECT_ROOT / "文档资料" / "2026-12-19 论文标准_V9重跑2_进度日志.md"
META_PATH = RESULTS / "launch_meta_v9_rerun2.txt"
BASELINE_PATH = RESULTS / "v9_rerun2_baseline_attempts.json"

TOTAL_RUNS = 90


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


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


def _baseline_set() -> set[str]:
    try:
        data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        return {str(x).replace("\\", "/") for x in data.get("attempt_dirs", [])}
    except (OSError, json.JSONDecodeError):
        return set()


def _proc_cmdlines() -> Iterable[str]:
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
            yield raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def _count_procs(cmdlines: List[str], needle: str, exclude: str = "") -> int:
    count = 0
    for line in cmdlines:
        if needle in line and "monitor_v9_rerun.py" not in line:
            if exclude and exclude in line:
                continue
            count += 1
    return count


def _new_attempt_dirs() -> List[Path]:
    """Latest attempt per (dataset, seed) whose path is not in the pre-launch baseline."""
    baseline = _baseline_set()
    dirs: List[Path] = []
    if not RUNS.is_dir():
        return dirs
    for dataset_dir in RUNS.iterdir():
        if not dataset_dir.is_dir():
            continue
        for seed_dir in dataset_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            attempts = []
            for entry in seed_dir.iterdir():
                if not entry.is_dir():
                    continue
                match = re.match(r"^attempt_(\d+)$", entry.name)
                if match:
                    attempts.append((int(match.group(1)), entry))
            if not attempts:
                continue
            attempts.sort(key=lambda item: item[0])
            latest = attempts[-1][1]
            rel = latest.relative_to(RUNS).as_posix()
            if rel in baseline:
                continue
            dirs.append(latest)
    return dirs


def _scan_done(attempt_dirs: List[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for attempt in attempt_dirs:
        done = attempt / "done.json"
        if done.is_file():
            row = _load_json(done)
            if row:
                rows.append(row)
    return rows


def _usage_rows() -> List[Dict[str, Any]]:
    path = RESULTS / "llm_usage.jsonl"
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    meta = _parse_meta()
    try:
        launch_epoch = float(meta.get("launch_epoch") or 0)
    except ValueError:
        launch_epoch = 0.0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if "CASH-CRS-KAMG-V9" not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = str(row.get("run_id") or "")
            if "CASH-CRS-KAMG-V9" not in rid:
                continue
            try:
                ts = float(row.get("ts") or 0)
            except (TypeError, ValueError):
                ts = 0.0
            if launch_epoch and ts < launch_epoch:
                continue
            rows.append(row)
    return rows


def _scan_stderr(attempt_dirs: List[Path]) -> Dict[str, int]:
    patterns = {
        "RuntimeError": "RuntimeError",
        "empty_content": "empty content",
        "insufficient_balance": "Insufficient Balance",
        "http_402": "402",
        "cudaErrorNoDevice": "cudaErrorNoDevice",
        "training_failed": "Training failed",
        "traceback": "Traceback",
    }
    counts = {key: 0 for key in patterns}
    for attempt in attempt_dirs:
        err_file = attempt / "stderr.log"
        if not err_file.is_file():
            continue
        try:
            text = err_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for key, needle in patterns.items():
            if needle in text:
                counts[key] += 1
    return counts


def _fmt_sec(seconds: Any) -> str:
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return "-"
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s"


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
    cmdlines = list(_proc_cmdlines())
    runner_procs = _count_procs(cmdlines, "run_method_comparison.py", "/bin/bash")
    worker_procs = _count_procs(cmdlines, "CASH-CRS-KAMG-v9/run.py")

    attempt_dirs = _new_attempt_dirs()
    done_rows = _scan_done(attempt_dirs)
    statuses = collections.Counter(str(r.get("status") or "unknown") for r in done_rows)
    done_count = len(done_rows)
    active_done = max(0, len(attempt_dirs) - done_count)
    queued = max(0, TOTAL_RUNS - len(attempt_dirs))

    usage = _usage_rows()
    calls = len(usage)
    hit = sum(int(x.get("prompt_cache_hit_tokens") or 0) for x in usage)
    miss = sum(int(x.get("prompt_cache_miss_tokens") or 0) for x in usage)
    prompt = sum(int(x.get("prompt_tokens") or 0) for x in usage)
    completion = sum(int(x.get("completion_tokens") or 0) for x in usage)
    total_tokens = sum(int(x.get("total_tokens") or 0) for x in usage)
    flat_cost = total_tokens * 0.2235 / 1e6
    real_cost = (hit * 0.1 + miss * 1.0 + completion * 4.0) / 1e6
    max_tokens_dist = collections.Counter(str(x.get("max_tokens")) for x in usage)
    at_cap = sum(
        1 for x in usage
        if x.get("max_tokens") is not None
        and x.get("completion_tokens") is not None
        and int(x["completion_tokens"]) >= int(x["max_tokens"])
    )
    empty_content = sum(1 for x in usage if not x.get("completion_chars"))
    latest_ts = ""
    if usage:
        latest_ts = str(usage[-1].get("ts") or "")
    completion_median = statistics.median(
        [int(x.get("completion_tokens") or 0) for x in usage]
    ) if usage else 0

    stderr_counts = _scan_stderr(attempt_dirs)
    recent = sorted(
        done_rows,
        key=lambda r: str(r.get("finished_at") or ""),
        reverse=True,
    )[:3]

    alerts: List[str] = []
    if not runner_alive and done_count < TOTAL_RUNS:
        alerts.append(f"告警：runner PID {pid or '?'} 不存在，但仅完成 {done_count}/{TOTAL_RUNS}")
    if real_cost >= 170.0:
        alerts.append(f"告警：real 口径估算费用 ≥ ¥170（当前 ¥{real_cost:.2f}）")
    elif real_cost >= 130.0:
        alerts.append(f"预警：real 口径估算费用 ≥ ¥130（当前 ¥{real_cost:.2f}）")
    if total_tokens >= 100_000_000:
        alerts.append(f"告警：tokens ≥ 1 亿（当前 {total_tokens:,}）")
    elif total_tokens >= 80_000_000:
        alerts.append(f"预警：tokens ≥ 8000 万（当前 {total_tokens:,}）")
    if stderr_counts["empty_content"] or empty_content:
        alerts.append(
            f"告警：空回复仍未消除（stderr 涉及 {stderr_counts['empty_content']} 个 run；"
            f"usage 中 completion_chars=0 共 {empty_content} 次）"
        )
    if stderr_counts["insufficient_balance"] or stderr_counts["http_402"]:
        alerts.append("告警：stderr 出现余额不足 / HTTP 402 迹象，请检查平台余额")
    if stderr_counts["cudaErrorNoDevice"]:
        alerts.append("告警：stderr 出现 cudaErrorNoDevice")
    if statuses.get("failed") or statuses.get("timeout"):
        alerts.append(
            f"提醒：已完成中 failed={statuses.get('failed', 0)}, timeout={statuses.get('timeout', 0)}"
        )

    lines: List[str] = []
    lines.append(f"## 进度报告（{now}）")
    lines.append("")
    lines.append(
        f"- **进程**：runner PID {pid or '?'} "
        f"{'存活' if runner_alive else '未存活'}；"
        f"runner 进程数 {runner_procs}；V9 worker 进程数 {worker_procs}"
    )
    lines.append(
        f"- **总体**：共 {TOTAL_RUNS} runs（30 数据集 × 3 seeds，本轮强制重跑）；"
        f"本轮已启动 {len(attempt_dirs)}；已完成 {done_count}/{TOTAL_RUNS}"
        f"（success {statuses.get('success', 0)} / failed {statuses.get('failed', 0)}"
        f" / timeout {statuses.get('timeout', 0)}）；"
        f"已启动未完成 {active_done}；未启动 {queued}"
    )
    lines.append(
        f"- **LLM 调用（本轮）**：{calls:,} 次；"
        f"prompt {prompt:,}（hit {hit:,} / miss {miss:,}）；"
        f"completion {completion:,}（中位数 {int(completion_median):,}）；"
        f"total {total_tokens:,} tokens"
    )
    lines.append(
        f"- **费用估算（本轮）**：flat ¥{flat_cost:.2f}；"
        f"real ¥{real_cost:.2f}；max_tokens 分布 {dict(max_tokens_dist.most_common(4))}；"
        f"completion 触顶 {at_cap} 次；空回复(completion_chars=0) {empty_content} 次；"
        f"最近 usage 时间 {latest_ts or '-'}"
    )
    lines.append(
        "- **stderr 扫描**：" + ", ".join(f"{k}={v}" for k, v in stderr_counts.items())
    )
    if recent:
        lines.append("- **最近完成**：")
        for row in recent:
            lines.append(
                f"  - {row.get('dataset')} | seed={row.get('seed')} | "
                f"{row.get('status')} | {_fmt_sec(row.get('elapsed_seconds'))} | "
                f"{row.get('finished_at', '')} | {row.get('run_dir', '')}"
            )
    else:
        lines.append("- **最近完成**：暂无")
    lines.append(
        f"- **配置**：second_stage.max_tokens={meta.get('max_tokens', '32768')}；"
        f"temperature={meta.get('temperature', '0.8')}；"
        f"启动 {meta.get('launch_time', '?')}；host={meta.get('host', '?')}"
    )
    if alerts:
        lines.append("- **告警/提醒**：")
        for alert in alerts:
            lines.append(f"  - {alert}")
    else:
        lines.append("- **告警/提醒**：无")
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
