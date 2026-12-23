#!/usr/bin/env python
"""Read-only progress monitor for V10 optimization experiments (qwen4, b100, temp=0).

Only appends to the progress log when --append-log is passed. Never prints
credentials or prompt contents.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

EXP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_ROOT.parent.parent
STATE_PATH = EXP_ROOT / "v10_opt_state.json"
DEFAULT_LOG = PROJECT_ROOT / "文档资料" / "2026-12-20 V9_qwen4_优化进度日志.md"
METHOD = "CASH-CRS-KAMG-V10"


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_sec(value: Any) -> str:
    try:
        total = int(float(value))
    except (TypeError, ValueError):
        return "-"
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s"


def _load_state() -> Dict[str, Any]:
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"experiments": [], "log": str(DEFAULT_LOG)}


def _proc_alive(pid: int) -> bool:
    return bool(pid and Path(f"/proc/{pid}").is_dir())


def _chain_pid() -> int:
    try:
        txt = (EXP_ROOT / "v10_screen_chain.pid").read_text(encoding="utf-8").strip()
        return int(txt) if txt.isdigit() else 0
    except OSError:
        return 0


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


def _runner_for(experiment: str) -> int:
    marker = f"configs/{experiment}.yaml"
    for pid, line in _proc_cmdlines():
        if "run_method_comparison.py" in line and marker in line:
            return pid
    return 0


def _experiment_method(experiment: str) -> str:
    base = EXP_ROOT / "runs" / experiment
    plan_method = ""
    try:
        plan = json.loads((EXP_ROOT / "results" / experiment / "plan.json").read_text(encoding="utf-8"))
        methods = plan.get("methods") or []
        if methods:
            plan_method = str(methods[0])
    except Exception:
        pass
    if plan_method and (base / plan_method).is_dir():
        return plan_method
    if plan_method:
        for child in base.iterdir() if base.is_dir() else []:
            if child.is_dir() and child.name.upper() == plan_method.upper():
                return child.name
    for candidate in ("CASH-CRS-KAMG-V11", "CASH-CRS-KAMG-V10", "CASH-CRS-KAMG-V9"):
        if (base / candidate).is_dir():
            return candidate
    if base.is_dir():
        for child in base.iterdir():
            if child.is_dir():
                return child.name
    return plan_method or METHOD


def _worker_count(experiment: str) -> int:
    count = 0
    for _, line in _proc_cmdlines():
        if f"runs/{experiment}/" in line and "/run.py" in line:
            count += 1
    return count


def _attempt_dirs(experiment: str) -> List[Path]:
    base = EXP_ROOT / "runs" / experiment / _experiment_method(experiment)
    dirs: List[Path] = []
    if not base.is_dir():
        return dirs
    for ds_dir in base.iterdir():
        if not ds_dir.is_dir():
            continue
        for seed_dir in ds_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            attempts = []
            for entry in seed_dir.iterdir():
                m = re.match(r"^attempt_(\d+)$", entry.name)
                if entry.is_dir() and m:
                    attempts.append((int(m.group(1)), entry))
            if attempts:
                attempts.sort(key=lambda item: item[0])
                dirs.append(attempts[-1][1])
    return dirs


def _usage_rows(experiment: str) -> List[Dict[str, Any]]:
    path = EXP_ROOT / "results" / experiment / "llm_usage.jsonl"
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    try:
        for line in path.open("r", encoding="utf-8"):
            if experiment not in line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = str(obj.get("run_id") or "")
            if experiment not in rid:
                continue
            rows.append(obj)
    except OSError:
        pass
    return rows


def _usage_summary(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "usage: 0 calls"
    total_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    errors = 0
    empty = 0
    for row in rows:
        usage = row.get("usage") or row
        pt = usage.get("prompt_tokens") or row.get("prompt_tokens") or 0
        ct = usage.get("completion_tokens") or row.get("completion_tokens") or 0
        tt = usage.get("total_tokens") or row.get("total_tokens") or 0
        try:
            prompt_tokens += int(pt or 0)
            completion_tokens += int(ct or 0)
            total_tokens += int(tt or (int(pt or 0) + int(ct or 0)))
        except (TypeError, ValueError):
            pass
        if row.get("error"):
            errors += 1
        if row.get("empty_content") or row.get("empty"):
            empty += 1
    return (f"calls={len(rows)} | tokens={total_tokens:,} "
            f"(prompt={prompt_tokens:,}, completion={completion_tokens:,}) "
            f"| errors={errors} empty={empty}")


def _attempt_progress(attempt: Path) -> str:
    try:
        import datetime as _d
        cmd = json.loads((attempt / "command.json").read_text(encoding="utf-8"))
        created = str(cmd.get("created_at") or cmd.get("created") or "")
        if created:
            started = _d.datetime.fromisoformat(created)
            now = _d.datetime.now(started.tzinfo) if started.tzinfo else _d.datetime.now()
            elapsed = max(0.0, (now - started).total_seconds() / 3600.0)
        else:
            elapsed = 0.0
    except Exception:
        elapsed = 0.0
    it = None
    logs_dir = attempt / "logs"
    if logs_dir.is_dir():
        for log_file in sorted(logs_dir.glob("*.log")):
            try:
                text = log_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            hits = re.findall(r"Iter (\d+)/(\d+)", text)
            if hits:
                it = hits[-1]
    suffix = f" Iter {it[0]}/{it[1]}" if it else ""
    return f"运行中 {elapsed:.2f}h{suffix}"


def _exp_report(experiment: str) -> Dict[str, Any]:
    res_dir = EXP_ROOT / "results" / experiment
    plan_path = res_dir / "plan.json"
    plan: Dict[str, Any] = {}
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    total = int(plan.get("total_runs") or 0)
    datasets = list(plan.get("datasets") or [])
    seeds = list(plan.get("seeds") or [])
    attempts = _attempt_dirs(experiment)
    done_rows = []
    for attempt in attempts:
        done = attempt / "done.json"
        if done.is_file():
            try:
                done_rows.append(json.loads(done.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
    counts = {"success": 0, "failed": 0, "timeout": 0, "other": 0}
    elapsed_success = []
    for row in done_rows:
        st = str(row.get("status") or "other")
        if st in counts:
            counts[st] += 1
        else:
            counts["other"] += 1
        if st == "success":
            try:
                elapsed_success.append(float(row.get("elapsed_seconds") or 0))
            except (TypeError, ValueError):
                pass
    running = max(0, len(attempts) - len(done_rows))
    queued = max(0, total - len(attempts)) if total else 0
    runner_pid = _runner_for(experiment)
    workers = _worker_count(experiment)
    state = "done" if total and len(done_rows) >= total else ("running" if attempts else "pending")
    return {
        "experiment": experiment,
        "state": state,
        "total": total,
        "datasets": datasets,
        "seeds": seeds,
        "done": len(done_rows),
        "counts": counts,
        "running": running,
        "queued": queued,
        "workers": workers,
        "runner_pid": runner_pid,
        "elapsed_mean": (sum(elapsed_success) / len(elapsed_success)) if elapsed_success else 0.0,
        "usage": _usage_summary(_usage_rows(experiment)),
        "done_rows": done_rows,
        "attempts": attempts,
    }


def build_report() -> str:
    state = _load_state()
    experiments = list(state.get("experiments") or [])
    chain_pid = _chain_pid()
    chain_alive = _proc_alive(chain_pid)
    lines = [f"## V10 优化进度报告（{_now()}）", ""]
    phase = str(state.get("phase", "screening"))
    lines.append(f"- 阶段：{phase}；实验列表：{', '.join(experiments) or '(none)'}")
    if phase == "full_run":
        full_pid = _runner_for(experiments[0]) if experiments else 0
        lines.append(f"- 全量 runner PID：{full_pid or '-'}（{'运行中' if full_pid else '未运行/已退出'}）")
    else:
        lines.append(f"- 后台链 PID：{chain_pid or '-'}（{'运行中' if chain_alive else '已退出'}）")
    if not experiments:
        lines.append("- 尚无优化实验。")
        return "\n".join(lines)
    for exp in experiments:
        rep = _exp_report(exp)
        c = rep["counts"]
        lines.append("")
        lines.append(f"### {exp}")
        lines.append(
            f"- 状态：{rep['state']}；完成 {rep['done']}/{rep['total']} "
            f"(成功 {c['success']} / 失败 {c['failed']} / 超时 {c['timeout']})；"
            f"运行中 {rep['running']}；排队 {rep['queued']}；worker={rep['workers']}；"
            f"runner_pid={rep['runner_pid'] or '-'}")
        lines.append(f"- LLM：{rep['usage']}")
        # compact per-dataset table with one column per seed
        if rep["attempts"]:
            by_key = {}
            seen_seeds = set()
            for attempt in rep["attempts"]:
                parts = attempt.parts
                seed = next((p for p in parts if p.startswith("seed_")), "?")
                seen_seeds.add(seed)
                ds = parts[-3] if len(parts) >= 3 else "?"
                done = attempt / "done.json"
                if done.is_file():
                    try:
                        row = json.loads(done.read_text(encoding="utf-8"))
                        st = str(row.get("status") or "?")
                        el = _fmt_sec(row.get("elapsed_seconds"))
                    except (OSError, json.JSONDecodeError):
                        st, el = "?", "-"
                else:
                    st, el = "运行中", _attempt_progress(attempt)
                by_key[(ds, seed)] = (st, el)
            seed_list = [f"seed_{s}" for s in rep["seeds"] if f"seed_{s}" in seen_seeds]
            if not seed_list:
                seed_list = sorted(seen_seeds)
            lines.append("- 逐数据集进度：")
            lines.append("| 数据集 | " + " | ".join(seed_list) + " |")
            lines.append("| --- | " + " | ".join("---" for _ in seed_list) + " |")
            for ds in rep["datasets"]:
                cells = []
                for seed in seed_list:
                    st, el = by_key.get((ds, seed), ("排队", "-"))
                    if el == "-":
                        cells.append(st)
                    elif st == "运行中":
                        cells.append(el)
                    else:
                        cells.append(f"{st} {el}")
                lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--append-log", action="store_true")
    args = parser.parse_args()
    report = build_report()
    print(report)
    if args.append_log:
        state = _load_state()
        log_path = Path(state.get("log") or DEFAULT_LOG)
        try:
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write("\n\n---\n\n" + report + "\n")
        except OSError as exc:
            print(f"WARN: cannot append log: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
