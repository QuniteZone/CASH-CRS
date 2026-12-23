#!/usr/bin/env python
"""Read-only progress monitor for the five-prototype 10-dataset validation.

Writes a Markdown report to stdout and optionally appends it to the progress
log.  Never touches running experiments or prints credentials/prompt content.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
RESULTS = HERE / "prototype_results"
STATUS_PATH = RESULTS / "validation_status.json"
DEFAULT_LOG = PROJECT_ROOT / "文档资料" / "2026-12-21 五思路原型_10数据集初筛进度日志.md"

DATASETS = [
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
PROTOTYPES = ["metaprior_cash", "policy_cash", "calib_cash", "opencash", "selection"]


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _alive(pid: int) -> bool:
    return bool(pid and Path(f"/proc/{pid}").is_dir())


def _proc_workers(proto: str) -> int:
    count = 0
    proc = Path("/proc")
    if not proc.is_dir():
        return 0
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = (p / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        text = raw.replace(b"\x00", b" ").decode("utf-8", "replace")
        if "run_prototype.py" in text and f"--prototype {proto}" in text:
            count += 1
    return count


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _attempt_dir(proto: str, ds: str, seed: int) -> Path:
    return RESULTS / proto / f"seed_{seed}" / ds / f"seed_{seed}" / "attempt_1"


def _cell_status(proto: str, ds: str, seed: int) -> str:
    att = _attempt_dir(proto, ds, seed)
    if not att.is_dir():
        return "queued"
    finals = sorted((att / "result").glob("*.final.csv.gz")) if (att / "result").is_dir() else []
    if finals:
        # inspect final metric if trivial parse possible
        return "success (final saved)"
    if (att / "result").glob("*.csv.gz"):
        return "running/writing"
    return "running"


def _proto_summary(proto: str, seed: int) -> Dict[str, Any]:
    done = running = queued = 0
    for ds in DATASETS:
        st = _cell_status(proto, ds, seed)
        if st.startswith("success"):
            done += 1
        elif st == "queued":
            queued += 1
        else:
            running += 1
    return {"done": done, "running": running, "queued": queued,
            "workers": _proc_workers(proto)}


def build_report() -> str:
    status = _read_json(STATUS_PATH)
    chain_pid = 0
    try:
        chain_pid = int((RESULTS / "validation_chain.pid").read_text().strip())
    except Exception:  # noqa: BLE001
        pass
    seed = int(status.get("seed", 42) or 42)
    lines = [f"## 五思路原型 10 数据集初筛进度报告（{_now()}）", ""]
    lines.append(f"- 链 PID：{chain_pid or '-'}（{'存活' if _alive(chain_pid) else '已退出'}）；"
                 f"阶段：{status.get('phase', '-')}；当前 prototype：{status.get('current') or '-'}")
    lines.append(f"- 启动：{status.get('started_at', '-')}；完成时间：{status.get('finished_at', '-')}")
    if status.get("results"):
        parts = []
        for proto, info in status["results"].items():
            parts.append(f"{proto}={info.get('status','?')}"
                         + (f"({info.get('elapsed_seconds','?')}s)" if info.get("elapsed_seconds") is not None else ""))
        lines.append("- 链记录：" + "；".join(parts))
    lines += [
        "",
        "### 分原型进度（每原型 10 个筛选数据集 × seed42）",
        "",
        "| 原型 | 完成/10 | 运行中 | 排队 | 活跃 worker | 链状态 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for proto in PROTOTYPES:
        if proto == "selection":
            # SelectionCASH is offline/CPU only; report report file if present.
            sel = RESULTS / "selection_cash" / f"seed_{seed}" / "selection_audit.json"
            lines.append(f"| {proto} | {'已生成审计' if sel.is_file() else '离线可选择审计'} | - | - | - | offline |")
            continue
        s = _proto_summary(proto, seed)
        chain_info = (status.get("results") or {}).get(proto, {})
        lines.append(
            f"| {proto} | {s['done']}/10 | {s['running']} | {s['queued']} | {s['workers']} | "
            f"{chain_info.get('status', 'pending')} |"
        )
    lines += [
        "",
        "### 逐数据集进度（10 个数据集）",
        "",
        "| 数据集 | metaprior_cash | policy_cash | calib_cash | opencash |",
        "| --- | --- | --- | --- | --- |",
    ]
    for ds in DATASETS:
        cells = [_cell_status(proto, ds, seed) for proto in ["metaprior_cash", "policy_cash", "calib_cash", "opencash"]]
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--append-log", action="store_true")
    ap.add_argument("--log-file", default=str(DEFAULT_LOG))
    args = ap.parse_args()
    report = build_report()
    print(report)
    if args.append_log:
        path = Path(args.log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\n\n---\n\n" + report + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
