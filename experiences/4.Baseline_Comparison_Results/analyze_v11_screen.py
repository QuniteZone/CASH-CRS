#!/usr/bin/env python
"""Compare V11 screening arms with V10/V9 on matched (dataset, seed) cells."""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parent
RESULTS = EXP_ROOT / "results"
RUNS = EXP_ROOT / "runs"
V10_EXP = "paper_30ds_3seeds_b100_qwen4_v10"


def load_baseline(exp: str) -> dict[tuple[str, int], dict]:
    p = RESULTS / exp / "aggregate" / "per_run.csv"
    if not p.is_file():
        return {}
    df = pd.read_csv(p)
    return {(str(r["dataset"]), int(r["seed"])): r.to_dict() for _, r in df.iterrows()}


def collect_arm(experiment: str) -> dict[tuple[str, int], dict]:
    # find method dir dynamically
    base = RUNS / experiment
    rows: dict[tuple[str, int], dict] = {}
    if not base.is_dir():
        return rows
    for done_path in base.glob("*/*/seed_*/attempt_*/done.json"):
        try:
            done = json.loads(done_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(done.get("status")) != "success":
            continue
        attempt = done_path.parent
        fp = str(done.get("final_file") or "")
        if not fp or not Path(fp).is_file():
            cs = glob.glob(str(attempt / "result" / "*.final.csv.gz"))
            fp = cs[0] if cs else ""
        if not fp:
            continue
        try:
            fr = pd.read_csv(fp).iloc[0].to_dict()
        except Exception:
            continue
        audit = {}
        recs = glob.glob(str(attempt / "result" / "*.recommendation.json"))
        if recs:
            try:
                kc = json.loads(Path(recs[0]).read_text(encoding="utf-8")).get("recommendation", {}).get("kamg_cash", {})
                audit = kc or {}
            except Exception:
                pass
        rows[(str(done["dataset"]), int(done["seed"]))] = {
            "r": fr, "done": done, "audit": audit, "attempt": str(attempt)}
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+")
    ap.add_argument("--baseline", default=V10_EXP)
    ap.add_argument("--ref", default="paper_30ds_3seeds_b100_qwen4_v9")
    args = ap.parse_args()
    v10 = load_baseline(args.baseline)
    v9 = load_baseline(args.ref)
    for exp in args.experiments:
        arm = collect_arm(exp)
        print("\n" + "=" * 70)
        print(f"experiment {exp}: {len(arm)} completed runs")
        if not arm:
            continue
        rows = []
        for key in sorted(arm):
            if key not in v10:
                continue
            ds, seed = key
            a = arm[key]; r = a["r"]; b = v10[key]
            task = str(b.get("task_type") or r.get("task_type") or "")
            bval = float(b["validation_score"]); aval = float(r["validation_score"])
            btest = float(b["score"]); atest = float(r["score"])
            if task == "classification":
                bm = float(b["accuracy"]); am = float(r.get("accuracy") or 0.0); metric = "acc"
                primary_delta = am - bm
            else:
                bm = float(b["r2"]); am = float(r.get("r2") or 0.0); metric = "r2"
                primary_delta = am - bm
            rel_val = (bval - aval) / bval * 100 if bval else float("nan")
            rel_test = (btest - atest) / btest * 100 if btest else float("nan")
            rows.append({"dataset": ds, "seed": seed, "task": task, "metric": metric,
                         "base_primary": bm, "new_primary": am, "delta_primary": primary_delta,
                         "base_val": bval, "new_val": aval, "rel_val_%": rel_val,
                         "base_test": btest, "new_test": atest, "rel_test_%": rel_test,
                         "family": r.get("algorithm"), "base_family": b.get("best_algorithm") or ""})
        if not rows:
            print("no matched runs with baseline")
            continue
        df = pd.DataFrame(rows)
        print(df.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
        for name, sub in [("ALL", df), ("cls", df[df.task == "classification"]),
                          ("reg", df[df.task == "regression"])]:
            if sub.empty:
                continue
            if name == "cls":
                print(f"[{name}] n={len(sub)} acc: base={sub.base_primary.mean():.6f} new={sub.new_primary.mean():.6f} "
                      f"delta_pp={(sub.new_primary.mean()-sub.base_primary.mean())*100:+.3f}pp | "
                      f"rel test loss mean={sub['rel_test_%'].mean():+.2f}% median={sub['rel_test_%'].median():+.2f}% | "
                      f"rel val loss mean={sub['rel_val_%'].mean():+.2f}% | "
                      f"runs W/T/L={int((sub.delta_primary>1e-12).sum())}/{int((sub.delta_primary.abs()<=1e-12).sum())}/{int((sub.delta_primary<-1e-12).sum())}")
            elif name == "reg":
                print(f"[{name}] n={len(sub)} r2: base={sub.base_primary.mean():.6f} new={sub.new_primary.mean():.6f} "
                      f"delta={sub.new_primary.mean()-sub.base_primary.mean():+.6f} | "
                      f"rel test MSE mean={sub['rel_test_%'].mean():+.2f}% median={sub['rel_test_%'].median():+.2f}% | "
                      f"rel val MSE mean={sub['rel_val_%'].mean():+.2f}% | "
                      f"runs W/T/L={int((sub.delta_primary>1e-12).sum())}/{int((sub.delta_primary.abs()<=1e-12).sum())}/{int((sub.delta_primary<-1e-12).sum())}")
            else:
                print(f"[{name}] n={len(sub)} | rel test loss mean={sub['rel_test_%'].mean():+.2f}% median={sub['rel_test_%'].median():+.2f}% | rel val loss mean={sub['rel_val_%'].mean():+.2f}%")
        # audit
        actions = Counter(); sources = Counter(); rounds = repair = fills = 0
        for a in arm.values():
            kc = a["audit"]
            if not kc: continue
            for k, v in (kc.get("action_counts") or {}).items(): actions[k] += int(v)
            for k, v in (kc.get("source_counts") or {}).items(): sources[k] += int(v)
            rs = kc.get("rounds") or []
            rounds += len(rs); repair += sum(1 for x in rs if x.get("repair_used"))
            fills += int((kc.get("progress") or {}).get("random_fills") or 0)
        print("audit actions:", dict(actions), "sources:", dict(sources),
              "rounds:", rounds, "repair_rounds:", repair, "random_fills:", fills)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
