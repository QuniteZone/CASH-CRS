#!/usr/bin/env python
"""Read-only progress monitor for qwen4 100-iteration LLM baselines.

Experiment: paper_30ds_3seeds_b100_qwen4_baselines
Methods: AMG / LLM-CASH / LB-MCTS (30 datasets x 3 seeds = 270 runs).
Only appends to the progress log when --append-log is passed; never prints
credentials or prompt contents.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_ROOT.parents[1]
DEFAULT_EXPERIMENT = "paper_30ds_3seeds_b100_qwen4_baselines"
DEFAULT_LOG = PROJECT_ROOT / "文档资料" / "2026-12-21 Qwen4_B100_三LLM基线_进度日志.md"
DEFAULT_STATE = EXP_ROOT / "qwen4_baselines_state.json"
METHOD_ORDER = ["AMG", "LLMCASH", "LB-MCTS"]
METHOD_LABELS = {"AMG": "AMG", "LLMCASH": "LLM-CASH", "LB-MCTS": "LB-MCTS"}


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


def _proc_alive(pid: int) -> bool:
    return bool(pid and Path(f"/proc/{pid}").is_dir())


def _proc_state(pid: int) -> str:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        return fields[2] if len(fields) > 2 else ""
    except OSError:
        return ""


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


def _attempt_dirs(cell_dir: Path) -> List[Path]:
    if not cell_dir.is_dir():
        return []
    rows = []
    for p in cell_dir.iterdir():
        m = re.match(r"^attempt_(\d+)$", p.name)
        if m and p.is_dir():
            rows.append((int(m.group(1)), p))
    return [p for _, p in sorted(rows)]


def _latest_iter(attempt: Path) -> Optional[str]:
    logs = attempt / "logs"
    best: Optional[Tuple[int, str]] = None
    if logs.is_dir():
        for lf in sorted(logs.glob("*.log")):
            try:
                txt = lf.read_text(encoding="utf-8", errors="replace")[-20000:]
            except OSError:
                continue
            for pat in (r"Iter\s+(\d+)\s*/\s*(\d+)", r"iter\s*=\s*(\d+)",
                        r"Iteration\s+(\d+)\s*/\s*(\d+)", r"iteration\s+(\d+)"):
                hits = re.findall(pat, txt, flags=re.IGNORECASE)
                for h in hits:
                    if isinstance(h, tuple):
                        num, den = h[0], h[1] if len(h) > 1 else "100"
                        best = (int(num), f"{num}/{den}")
                    else:
                        best = (int(h), f"{h}/100")
    return best[1] if best else None


def _usage_summary(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "calls=0 | tokens=0 | errors=0 empty=0"
    total = prompt = completion = errors = empty = 0
    for row in rows:
        usage = row.get("usage") or row
        try:
            pt = int(usage.get("prompt_tokens") or row.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or row.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or row.get("total_tokens") or (pt + ct))
        except (TypeError, ValueError):
            pt = ct = tt = 0
        prompt += pt; completion += ct; total += tt
        if row.get("error"):
            errors += 1
        if row.get("empty_content") or row.get("empty"):
            empty += 1
    return (f"calls={len(rows)} | tokens={total:,} "
            f"(prompt={prompt:,}, completion={completion:,}) | "
            f"errors={errors} empty={empty}")


def _read_usage(path: Path, experiment: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if experiment not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if experiment not in str(obj.get("run_id") or ""):
                    continue
                rows.append(obj)
    except OSError:
        pass
    return rows


def collect(experiment: str) -> Dict[str, Any]:
    res_dir = EXP_ROOT / "results" / experiment
    runs_root = EXP_ROOT / "runs" / experiment
    plan = json.loads((res_dir / "plan.json").read_text(encoding="utf-8"))
    datasets = list(plan.get("datasets") or [])
    seeds = [int(s) for s in (plan.get("seeds") or [42, 43, 44])]
    specs = json.loads((res_dir / "specs.json").read_text(encoding="utf-8"))["specs"]
    methods = [m for m in METHOD_ORDER if any(s.get("method") == m for s in specs)]
    method_stats = {}
    cell_map: Dict[Tuple[str, str, int], Tuple[str, str, str]] = {}
    # cell_map key (method, dataset, seed) -> (state, detail, elapsed)
    for spec in specs:
        m = spec["method"]; ds = spec["dataset"]; seed = int(spec["seed"])
        cell = runs_root / m / ds / f"seed_{seed}"
        attempts = _attempt_dirs(cell)
        done = None
        latest = attempts[-1] if attempts else None
        if latest is not None:
            dp = latest / "done.json"
            if dp.is_file():
                try:
                    d = json.loads(dp.read_text(encoding="utf-8"))
                    st = str(d.get("status") or "other")
                    el = _fmt_sec(d.get("elapsed_seconds"))
                    cell_map[(m, ds, seed)] = (st, "", el)
                except (OSError, json.JSONDecodeError):
                    cell_map[(m, ds, seed)] = ("other", "", "-")
            else:
                it = _latest_iter(latest)
                cell_map[(m, ds, seed)] = ("running", it or "", "")
        else:
            cell_map[(m, ds, seed)] = ("queued", "", "")
    for m in methods:
        counts = Counter()
        running_iters: List[str] = []
        queued = 0
        for ds in datasets:
            for seed in seeds:
                state, detail, _ = cell_map[(m, ds, seed)]
                if state == "success":
                    counts["success"] += 1
                elif state == "failed":
                    counts["failed"] += 1
                elif state == "timeout":
                    counts["timeout"] += 1
                elif state in {"no_final", "error", "other"}:
                    counts["other"] += 1
                elif state == "running":
                    counts["running"] += 1
                    if detail:
                        running_iters.append(detail)
                else:
                    counts["queued"] += 1
        method_stats[m] = {
            "total": len(datasets) * len(seeds),
            "success": counts["success"], "failed": counts["failed"],
            "timeout": counts["timeout"], "other": counts["other"],
            "running": counts["running"], "queued": counts["queued"],
            "running_iters": running_iters,
        }
    # worker count
    workers = 0
    for _, line in _proc_cmdlines():
        if f"runs/{experiment}/" in line and "/run.py" in line and "run_method_comparison.py" not in line:
            workers += 1
    # runner pid
    try:
        runner_pid = int((res_dir / "run.pid").read_text().strip())
    except Exception:
        runner_pid = 0
    # elapsed since launch meta if present
    elapsed_launch = ""
    try:
        meta = json.loads((res_dir / "launch_meta.json").read_text(encoding="utf-8"))
        lt = _dt.datetime.strptime(meta.get("launch_time", ""), "%Y-%m-%d %H:%M:%S")
        hours = (_dt.datetime.now() - lt).total_seconds() / 3600.0
        elapsed_launch = f"{hours:.2f}h"
    except Exception:
        pass
    return {
        "experiment": experiment, "datasets": datasets, "seeds": seeds,
        "methods": methods, "method_stats": method_stats,
        "cell_map": cell_map, "workers": workers,
        "runner_pid": runner_pid, "runner_alive": _proc_alive(runner_pid),
        "runner_state": _proc_state(runner_pid) if runner_pid else "",
        "usage": _usage_summary(_read_usage(res_dir / "llm_usage.jsonl", experiment)),
        "elapsed_launch": elapsed_launch,
    }


def _cell_summary(cell_map, m: str, ds: str, seeds: List[int]) -> str:
    states = [cell_map[(m, ds, s)] for s in seeds]
    succ = sum(1 for st, _, _ in states if st == "success")
    if succ == len(seeds):
        # average elapsed display from fmt? We stored formatted strings, show success
        return f"success ({len(seeds)}/{len(seeds)})"
    run = [d for st, d, _ in states if st == "running"]
    que = sum(1 for st, _, _ in states if st == "queued")
    fail = sum(1 for st, _, _ in states if st in {"failed", "timeout", "no_final", "error", "other"})
    parts = []
    if succ: parts.append(f"{succ}/{len(seeds)} done")
    if run:
        it = f" {run[0]}" if run[0] else ""
        parts.append(f"{len(run)} running{it}")
    if fail: parts.append(f"{fail} failed")
    if que: parts.append(f"{que} queued")
    return ", ".join(parts) if parts else f"0/{len(seeds)} queued"


def build_report(experiment: str) -> str:
    rep = collect(experiment)
    ms = rep["method_stats"]
    total = sum(v["total"] for v in ms.values())
    done = sum(v["success"] for v in ms.values())
    failed = sum(v["failed"] + v["timeout"] + v["other"] for v in ms.values())
    running = sum(v["running"] for v in ms.values())
    queued = sum(v["queued"] for v in ms.values())
    lines = [f"## Qwen4 100轮三LLM基线进度报告（{_now()}）", "",
             f"- 实验：`{experiment}`；方法：AMG / LLM-CASH / LB-MCTS；30 数据集 × 3 seeds = {total} runs",
             f"- 状态：完成 {done}/{total}（成功 {sum(v['success'] for v in ms.values())} / 失败 {sum(v['failed'] for v in ms.values())} / 超时 {sum(v['timeout'] for v in ms.values())} / 其他 {sum(v['other'] for v in ms.values())}）；运行中 {running}；排队 {queued}；worker={rep['workers']}",
             f"- Runner PID：{rep['runner_pid'] or '-'}（{'存活' if rep['runner_alive'] else '已退出'}{'，state='+rep['runner_state'] if rep['runner_state'] else ''}）；已运行 {rep['elapsed_launch'] or '-'}",
             f"- LLM：{rep['usage']}",
             "", "### 分方法进度", "",
             "| 方法 | 完成/总 | 成功 | 失败 | 超时 | 运行中 | 排队 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m in rep["methods"]:
        s = ms[m]
        lines.append(f"| {METHOD_LABELS.get(m, m)} | {s['success']}/{s['total']} | {s['success']} | {s['failed']} | {s['timeout']} | {s['running']} | {s['queued']} |")
    lines += ["", "### 逐数据集进度（每格为 3 个 seed 汇总）", "",
              "| 数据集 | " + " | ".join(METHOD_LABELS.get(m, m) for m in rep["methods"]) + " |",
              "| --- | " + " | ".join("---" for _ in rep["methods"]) + " |"]
    for ds in rep["datasets"]:
        cells = []
        for m in rep["methods"]:
            if m in ms:
                cells.append(_cell_summary(rep["cell_map"], m, ds, rep["seeds"]))
            else:
                cells.append("—")
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    ap.add_argument("--append-log", action="store_true")
    ap.add_argument("--log-file", default=str(DEFAULT_LOG))
    args = ap.parse_args()
    report = build_report(args.experiment)
    print(report)
    if args.append_log:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write("\n\n---\n\n" + report + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
