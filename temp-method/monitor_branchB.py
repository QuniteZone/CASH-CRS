#!/usr/bin/env python
"""Read-only 10-minute progress monitor for V12 branch B concurrent batches.

Reads temp-method/v12_auto_trigger_state.json (active_batch / active_batches)
and each batch's batch_status.json, then prints complete Markdown tables for
all currently active batches.  Never stops/restarts anything; --append-log only
appends the report to the progress log.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE_PATH = HERE / "v12_auto_trigger_state.json"
DEFAULT_LOG = ROOT / "文档资料" / "2026-12-22 V12_branchB_进度日志.md"


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_sec(value: Any) -> str:
    try:
        total = int(float(value))
    except (TypeError, ValueError):
        return "-"
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _latest_iter(log: Path) -> Optional[int]:
    if not log.is_file():
        return None
    try:
        txt = log.read_text(errors="replace")[-30000:]
    except OSError:
        return None
    hits = re.findall(r"Iter\s+(\d+)\s*/\s*100", txt)
    return int(hits[-1]) if hits else None


def _proc_alive(pid: Any) -> bool:
    try:
        return bool(pid) and Path(f"/proc/{int(pid)}").is_dir()
    except (TypeError, ValueError):
        return False


def _render_batch(batch: Dict[str, Any], lines: List[str]) -> Optional[str]:
    status_path = Path(batch.get("status_path") or "")
    if not batch.get("status_path") and batch.get("output_root"):
        status_path = Path(batch["output_root"]) / "batch_status.json"
    if not status_path.is_file():
        return None
    d = json.loads(status_path.read_text(encoding="utf-8"))
    variants = list(d.get("variant_names") or [])
    datasets = list(d.get("datasets") or [])
    jobs = d.get("jobs") or {}
    counts = Counter(v.get("status") for v in jobs.values())
    pid = batch.get("pid")
    if pid is None:
        try:
            pid = int((status_path.parent / "batch.pid").read_text().strip())
        except Exception:
            pid = None
    lines.append(f"### 当前批次：`{batch.get('name') or status_path.parent.name}`")
    lines.append("")
    lines.append(
        f"- 批处理 PID：{pid}（{'存活' if _proc_alive(pid) else '已退出'}）；phase=`{d.get('phase')}`；"
        f"启动：{d.get('started_at')}；完成：{d.get('finished_at') or '-'}"
    )
    lines.append(
        f"- 汇总：success={counts.get('success',0)}，failed={counts.get('failed',0)}，"
        f"running={counts.get('running',0)}，queued={counts.get('queued',0)}；总任务={len(jobs)}"
    )
    try:
        start = _dt.datetime.strptime(str(d.get("started_at")), "%Y-%m-%d %H:%M:%S")
        elapsed_min = (_dt.datetime.now() - start).total_seconds() / 60.0
        done = int(counts.get("success", 0)) + int(counts.get("failed", 0))
        if d.get("phase") == "running" and done > 0 and elapsed_min > 0:
            eta = elapsed_min / done * (len(jobs) - done)
            lines.append(f"- 已运行：{elapsed_min:.0f} 分钟；按当前完成速度线性粗估剩余约 {eta:.0f} 分钟")
        elif d.get("phase") == "running":
            lines.append(f"- 已运行：{elapsed_min:.0f} 分钟（尚未有完成 run）")
    except Exception:
        pass
    lines.append("")
    lines.append("#### 分 variant 进度")
    lines.append("")
    lines.append("| variant | 完成/总 | success | failed | running | queued | 状态 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for v in variants:
        js = [j for k, j in jobs.items() if k.startswith(f"{v}/")]
        c = Counter(j.get("status") for j in js)
        succ = int(c.get("success", 0))
        if succ == len(js):
            state_v = "done"
        elif c.get("running"):
            state_v = "running"
        elif c.get("queued"):
            state_v = "queued"
        else:
            state_v = str(d.get("phase"))
        lines.append(
            f"| {v} | {succ}/{len(js)} | {succ} | {int(c.get('failed',0))} | "
            f"{int(c.get('running',0))} | {int(c.get('queued',0))} | {state_v} |"
        )
    lines.append("")
    lines.append("#### 逐数据集进度")
    lines.append("")
    lines.append("| 数据集 | " + " | ".join(variants) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in variants) + " |")
    for ds in datasets:
        cells = []
        for v in variants:
            j = jobs.get(f"{v}/{ds}") or {}
            st = str(j.get("status") or "missing")
            if st == "success":
                cells.append(f"success ({_fmt_sec(j.get('elapsed_seconds'))})" if j.get("elapsed_seconds") is not None else "success")
            elif st == "running":
                it = _latest_iter(Path(j.get("log") or ""))
                cells.append(f"running Iter {it}/100" if it is not None else "running")
            else:
                cells.append(st)
        lines.append("| " + ds + " | " + " | ".join(cells) + " |")
    lines.append("")
    return status_path.parent.name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--append-log", action="store_true")
    ap.add_argument("--state", default=str(STATE_PATH))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    args = ap.parse_args()

    state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    now = _now()
    lines = [f"## V12 Branch B 进度报告（{now}）", ""]
    lines.append(
        f"- 状态：`status={state.get('status')}`，`branch={state.get('branch')}`，"
        f"`branch_b_stage={state.get('branch_b_stage')}`；触发：{state.get('triggered_at')}"
    )
    batches: List[Dict[str, Any]] = []
    if isinstance(state.get("active_batches"), list) and state["active_batches"]:
        batches = list(state["active_batches"])
    elif isinstance(state.get("active_batch"), dict):
        batches = [state["active_batch"]]
    active_dirs = set()
    for batch in batches:
        name = _render_batch(batch, lines)
        if name:
            active_dirs.add(name)
    if not batches:
        lines.append("- 当前无 active batch。")
        lines.append("")

    # Completed/history batches summary (exclude currently shown active batch dirs)
    b_root = HERE / "prototype_results" / "branchB"
    rows = []
    if b_root.is_dir():
        for bdir in sorted(b_root.iterdir()):
            sp = bdir / "batch_status.json"
            if not sp.is_file() or bdir.name in active_dirs:
                continue
            try:
                bd = json.loads(sp.read_text(encoding="utf-8"))
                cc = Counter(v.get("status") for v in (bd.get("jobs") or {}).values())
                rows.append((bdir.name, bd.get("phase"), cc.get("success", 0), cc.get("failed", 0),
                             len(bd.get("jobs") or {})))
            except Exception:
                continue
    if rows:
        lines.append("### 已完成/历史批次")
        lines.append("")
        lines.append("| 批次 | phase | success | failed | total |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for r in rows:
            lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")
        lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    print(text, end="")
    if args.append_log:
        logp = Path(args.log)
        logp.parent.mkdir(parents=True, exist_ok=True)
        with logp.open("a", encoding="utf-8") as f:
            f.write("\n---\n\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
