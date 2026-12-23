#!/usr/bin/env python
"""Compare V10 screening arms with V9 baseline on matched (dataset, seed) pairs."""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parent
RESULTS = EXP_ROOT / "results"
RUNS = EXP_ROOT / "runs"
BASELINE_EXP = "paper_30ds_3seeds_b100_qwen4_v9"
BASELINE_METHOD = "CASH-CRS-KAMG-V9"
METHOD = "CASH-CRS-KAMG-V10"


def _read_final(path: str) -> Dict[str, Any] | None:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def _extract_audit(path: str) -> Dict[str, Any]:
    out = {"actions": {}, "sources": {}, "rounds": 0, "repair_rounds": 0,
           "random_fills": 0, "accepted_items": 0, "repair_items": 0,
           "llm_calls": 0, "llm_failures": 0, "distinct_families": 0,
           "best_family": "", "switches": {}}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return out
    kc = None
    rec = payload.get("recommendation") if isinstance(payload, dict) else None
    if isinstance(rec, dict):
        kc = rec.get("kamg_cash")
    if kc is None and isinstance(payload, dict):
        kc = payload.get("kamg_cash")
    if not isinstance(kc, dict):
        return out
    out["actions"] = dict(kc.get("action_counts") or {})
    out["sources"] = dict(kc.get("source_counts") or {})
    progress = kc.get("progress") or {}
    out["random_fills"] = int(progress.get("random_fills") or 0)
    rounds = list(kc.get("rounds") or [])
    out["rounds"] = len(rounds)
    out["repair_rounds"] = sum(1 for r in rounds if r.get("repair_used"))
    out["llm_failures"] = sum(1 for r in rounds if r.get("error"))
    out["accepted_items"] = sum(int(r.get("accepted") or 0) for r in rounds)
    out["repair_items"] = sum(len(r.get("issues") or []) for r in rounds if False)
    out["llm_calls"] = len(rounds)
    out["distinct_families"] = len({t.get("family") for t in kc.get("trials") or []
                                    if t.get("family")})
    best = kc.get("best") or {}
    out["best_family"] = str(best.get("family") or "")
    out["switches"] = dict((kc.get("v8") or {}).get("switches") or {})
    return out


def collect_baseline() -> Dict[tuple[str, int], Dict[str, Any]]:
    rows: Dict[tuple[str, int], Dict[str, Any]] = {}
    path = RESULTS / BASELINE_EXP / "aggregate" / "per_run.csv"
    df = pd.read_csv(path)
    for _, row in df.iterrows():
        rows[(str(row["dataset"]), int(row["seed"]))] = row.to_dict()
    return rows


def collect_arm(exp: str) -> Dict[tuple[str, int], Dict[str, Any]]:
    rows: Dict[tuple[str, int], Dict[str, Any]] = {}
    base = RUNS / exp / METHOD
    if not base.is_dir():
        return rows
    for done_path in base.glob("*/seed_*/attempt_*/done.json"):
        try:
            done = json.loads(done_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(done.get("status")) != "success":
            continue
        attempt = done_path.parent
        final_path = str(done.get("final_file") or "")
        if not final_path or not Path(final_path).is_file():
            candidates = glob.glob(str(attempt / "result" / "*.final.csv.gz"))
            final_path = candidates[0] if candidates else ""
        final = _read_final(final_path) if final_path else None
        if not final:
            continue
        rec_candidates = glob.glob(str(attempt / "result" / "*.recommendation.json"))
        audit = _extract_audit(rec_candidates[0]) if rec_candidates else {}
        key = (str(done.get("dataset")), int(done.get("seed")))
        rows[key] = {"final": final, "done": done, "audit": audit,
                     "attempt": str(attempt)}
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+")
    args = parser.parse_args()
    baseline = collect_baseline()
    for exp in args.experiments:
        arm = collect_arm(exp)
        print(f"\n================ {exp} ================")
        if not arm:
            print("no completed runs")
            continue
        keys = sorted(set(arm) & set(baseline))
        if not keys:
            print("no matched runs")
            continue
        recs = []
        for ds, seed in keys:
            b = baseline[(ds, seed)]
            a = arm[(ds, seed)]
            f = a["final"]
            b_val = float(b.get("validation_score") or float("nan"))
            a_val = float(f.get("validation_score") or float("nan"))
            b_test = float(b.get("score") or float("nan"))
            a_test = float(f.get("score") or float("nan"))
            task = str(b.get("task_type") or f.get("task_type") or "")
            rel_val = (b_val - a_val) / b_val * 100.0 if b_val and math.isfinite(b_val) and math.isfinite(a_val) else float("nan")
            rel_test = (b_test - a_test) / b_test * 100.0 if b_test and math.isfinite(b_test) and math.isfinite(a_test) else float("nan")
            recs.append({"dataset": ds, "seed": seed, "task": task,
                         "base_val": b_val, "arm_val": a_val, "rel_val": rel_val,
                         "base_test": b_test, "arm_test": a_test, "rel_test": rel_test,
                         "base_acc": b.get("accuracy"), "arm_acc": f.get("accuracy"),
                         "base_r2": b.get("r2"), "arm_r2": f.get("r2"),
                         "audit": a["audit"], "family": f.get("algorithm")})
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("audit",)} for r in recs])
        print(df[["dataset", "task", "base_val", "arm_val", "rel_val",
                  "base_test", "arm_test", "rel_test", "family"]].to_string(index=False))
        for subset_name, sub in (("ALL", df), ("cls", df[df.task == "classification"]),
                                 ("reg", df[df.task == "regression"])):
            if sub.empty:
                continue
            vals = sub["rel_val"].dropna()
            tests = sub["rel_test"].dropna()
            n_win = int((vals > 0.01).sum())
            n_tie = int((vals.abs() <= 0.01).sum())
            n_loss = int((vals < -0.01).sum())
            print(f"[{subset_name}] n={len(sub)} | val rel improvement mean={vals.mean():.3f}% median={vals.median():.3f}% | wins/ties/losses={n_win}/{n_tie}/{n_loss} | test rel mean={tests.mean():.3f}% median={tests.median():.3f}%")
        # audit aggregate
        acts: Dict[str, int] = {}
        sources: Dict[str, int] = {}
        rnds = rep = rnd_fill = 0
        distinct = []
        for r in recs:
            a = r["audit"]
            for k, v in (a.get("actions") or {}).items():
                acts[k] = acts.get(k, 0) + int(v)
            for k, v in (a.get("sources") or {}).items():
                sources[k] = sources.get(k, 0) + int(v)
            rnds += int(a.get("rounds") or 0)
            rep += int(a.get("repair_rounds") or 0)
            rnd_fill += int(a.get("random_fills") or 0)
            distinct.append(int(a.get("distinct_families") or 0))
        print(f"audit: actions={acts} sources={sources} rounds={rnds} repair_rounds={rep} random_fills={rnd_fill} distinct_families_mean={sum(distinct)/max(1,len(distinct)):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
