#!/usr/bin/env python
"""Scale a running qwen4 V11 full experiment from effective 10 -> 20 workers.

Strategy (no lost in-flight work, no duplicate runs):
1. Snapshot the running scheduler state.
2. SIGSTOP the original runner scheduler; its already-running child processes
   keep running in their own sessions and finish normally.
3. Launch a supplemental 10-worker pool (run_v11_supplement.py) on the queued
   tail specs, inheriting the exact environment of the original runner
   (including the API credential env vars without printing them).
4. Wait for the supplemental pool to exit and for any tail workers to finish,
   then SIGCONT the original scheduler. It reaps its 10 completed children,
   records their done.json, skips already-successful tail specs, and writes
   the full status.json.

Everything is logged without secrets.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import common


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def _proc_state(pid: int) -> str:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        return fields[2] if len(fields) > 2 else ""
    except OSError:
        return ""


def _environ(pid: int) -> dict:
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    env = {}
    for entry in raw.split(b"\x00"):
        if not entry or b"=" not in entry:
            continue
        key, value = entry.split(b"=", 1)
        env[key.decode("utf-8", "surrogateescape")] = value.decode(
            "utf-8", "surrogateescape")
    return env


def _all_cmdlines():
    proc = Path("/proc")
    if not proc.is_dir():
        return
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        line = _cmdline(pid)
        if line:
            yield pid, line


def _tail_workers_alive(experiment: str, datasets) -> list:
    """Return live non-zombie V11 child processes belonging to tail datasets."""
    marker = f"runs/{experiment}/"
    alive = []
    for pid, line in _all_cmdlines():
        if marker not in line or "CASH-CRS-KAMG-v11/run.py" not in line:
            continue
        if not any(f"--dataset {ds} " in line or line.endswith(f"--dataset {ds}")
                   for ds in datasets):
            continue
        if _proc_state(pid) == "Z":
            continue
        alive.append((pid, line[:200]))
    return alive


def _write_json(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-pid", type=int, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--spec-slice", default="60:90")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=172800)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    args = parser.parse_args()

    exp_root = common.EXPERIENCE_ROOT
    results_dir = common.DEFAULT_RESULTS_DIR / common.safe_component(args.experiment)
    runs_dir = common.DEFAULT_RUNS_DIR
    log_path = results_dir / "scaleup_controller.log"
    supp_log = results_dir / "run_supplement_w10.log"
    supp_pid_file = results_dir / "supplement_w10.pid"
    controller_pid_file = results_dir / "scaleup_controller.pid"
    state_path = results_dir / "scaleup_state.json"
    driver = exp_root / "run_v11_supplement.py"

    def log(message: str) -> None:
        line = f"[{_now()}] {message}"
        print(line, flush=True)
        try:
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        except OSError:
            pass

    def state(payload: dict) -> None:
        payload = dict(payload)
        payload["updated_at"] = _now()
        try:
            _write_json(state_path, payload)
        except OSError:
            pass

    main_cmd = _cmdline(args.main_pid)
    if not main_cmd:
        log(f"ERROR main pid {args.main_pid} not found")
        return 2
    if "run_method_comparison.py" not in main_cmd or f"configs/{args.experiment}.yaml" not in main_cmd:
        log(f"ERROR pid {args.main_pid} 不是目标实验 runner: {main_cmd[:200]}")
        return 2

    payload = json.loads((results_dir / "specs.json").read_text(encoding="utf-8"))
    all_specs = list(payload.get("specs") or [])
    if ":" in args.spec_slice:
        a, b = args.spec_slice.split(":", 1)
        sl = slice(int(a) if a else 0, int(b) if b else len(all_specs))
    else:
        sl = slice(0, len(all_specs))
    slice_specs = all_specs[sl]
    tail_datasets = sorted({str(item["dataset"]) for item in slice_specs})

    # Snapshot before changing anything.
    success, active, pending = [], [], []
    for item in all_specs:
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
        root = spec.run_dir(runs_dir)
        attempts = sorted(root.glob("attempt_*")) if root.is_dir() else []
        is_success = False
        for attempt in attempts:
            done = attempt / "done.json"
            if done.is_file():
                try:
                    if json.loads(done.read_text(encoding="utf-8")).get("status") == "success":
                        is_success = True
                except (OSError, json.JSONDecodeError):
                    pass
        row = {"dataset": spec.dataset, "seed": spec.seed}
        if is_success:
            success.append(row)
        elif attempts:
            active.append(row)
        else:
            pending.append(row)
    snapshot = {
        "timestamp": _now(),
        "experiment": args.experiment,
        "main_pid": args.main_pid,
        "main_workers_before": 10,
        "planned_effective_workers": 10 + args.workers,
        "completed_success": len(success),
        "active_attempt_dirs": len(active),
        "pending": len(pending),
        "slice": args.spec_slice,
        "supplement_workers": args.workers,
        "tail_datasets": tail_datasets,
        "active_specs": active,
        "pending_specs": pending,
    }
    _write_json(results_dir / "scaleup_pre_snapshot.json", snapshot)
    log(f"pre-scale snapshot: success={len(success)} active={len(active)} "
        f"pending={len(pending)} tail_datasets={len(tail_datasets)} "
        f"slice={args.spec_slice}")

    # Safety: the supplemental slice must currently have no attempt dirs at all.
    occupied = []
    for item in slice_specs:
        root = runs_dir / args.experiment / "CASH-CRS-KAMG-V11" / str(item["dataset"]) / f"seed_{int(item['seed'])}"
        if root.is_dir() and any(p.is_dir() and p.name.startswith("attempt_") for p in root.iterdir()):
            occupied.append(f"{item['dataset']}/seed_{item['seed']}")
    if occupied:
        log(f"WARNING slice 中已有 attempt 目录（将在 supplement 中跳过）: {occupied}")

    runner_env = _environ(args.main_pid)
    if not runner_env.get("ANTHROPIC_AUTH_TOKEN") and not runner_env.get("ANTHROPIC_API_KEY"):
        log("ERROR 原 runner 环境中未发现 API 凭据变量，停止")
        return 2
    log("runner environment captured (credential values not logged)")

    stopped = False
    supp_proc = None
    rc = None
    try:
        os.kill(args.main_pid, signal.SIGSTOP)
        stopped = True
        time.sleep(0.5)
        st = _proc_state(args.main_pid)
        log(f"SIGSTOP original scheduler pid={args.main_pid} state={st}")
        if st != "T":
            log(f"WARNING main scheduler state after SIGSTOP is {st!r}, expected 'T'")
        state({
            "phase": "main_paused_supplement_running",
            "main_pid": args.main_pid,
            "supplement_pid": None,
            "supplement_workers": args.workers,
            "effective_workers_target": 10 + args.workers,
        })

        cmd = [
            args.python, "-u", str(driver),
            "--experiment", args.experiment,
            "--spec-slice", args.spec_slice,
            "--workers", str(args.workers),
            "--timeout", str(args.timeout),
            "--skip-existing",
        ]
        with supp_log.open("ab", buffering=0) as stdout:
            supp_proc = subprocess.Popen(
                cmd,
                cwd=str(common.PROJECT_ROOT),
                env=runner_env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        supp_pid_file.write_text(f"{supp_proc.pid}\n", encoding="utf-8")
        log(f"started supplemental pool pid={supp_proc.pid} workers={args.workers} "
            f"slice={args.spec_slice}")
        state({
            "phase": "main_paused_supplement_running",
            "main_pid": args.main_pid,
            "supplement_pid": supp_proc.pid,
            "supplement_workers": args.workers,
            "effective_workers_target": 10 + args.workers,
        })

        rc = supp_proc.wait()
        log(f"supplemental pool exited rc={rc}")

        # If the driver was killed abnormally, wait for orphaned tail workers
        # to exit before releasing the original scheduler (prevents overlap).
        while True:
            alive = _tail_workers_alive(args.experiment, tail_datasets)
            if not alive:
                break
            log(f"waiting for {len(alive)} orphaned tail workers before resume")
            time.sleep(max(5.0, args.poll_seconds))
    finally:
        if stopped:
            try:
                os.kill(args.main_pid, signal.SIGCONT)
                log(f"SIGCONT original scheduler pid={args.main_pid}; "
                    "it will reap completed children and skip finished tail specs")
            except ProcessLookupError:
                log("WARNING original scheduler already exited before SIGCONT")
            state({
                "phase": "main_resumed_finalize",
                "main_pid": args.main_pid,
                "supplement_pid": supp_proc.pid if supp_proc else None,
                "supplement_rc": rc,
                "supplement_workers": args.workers,
                "effective_workers_target": 10 + args.workers,
            })
        try:
            if supp_pid_file.exists():
                supp_pid_file.unlink()
        except OSError:
            pass
    return 0 if rc == 0 else (rc if isinstance(rc, int) and rc > 0 else 1)


if __name__ == "__main__":
    sys.exit(main())
