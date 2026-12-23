#!/usr/bin/env python3
"""Compare QG-CASH-V2 vs AMG mechanics on the 35x3 benchmark.

Reads only existing run artifacts (no new experiments):
  * QG: final CSV + recommendation JSON (gate decision, family_attempts,
    slot_stats, two_phase incumbent trail)
  * AMG: final CSV + stdout log (per-trial "Training <family>" lines)
Outputs /tmp/qg_amg_runs.csv and prints summary tables.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
import statistics
from pathlib import Path

ROOT = Path("/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/4.Baseline_Comparison_Results")
QG_ROOT = ROOT / "runs/qg_cash_v2_35ds_3seeds_b100/QG-CASH-V2"
AMG_ROOT = ROOT / "runs/baseline_5methods_35ds_3seeds_b100/AMG"
QG_AGG = ROOT / "results/qg_cash_v2_35ds_3seeds_b100/aggregate/per_run.csv"
BASE_AGG = ROOT / "results/baseline_5methods_35ds_3seeds_b100/aggregate/per_run.csv"

import pandas as pd

FAIL = {"failed", "timeout", "error", "no_final"}


def best_attempt(dataset_root: Path):
    """Return the attempt dir for (dataset, seed) per seed, success preferred."""
    out = {}
    for done in dataset_root.glob("seed_*/attempt_*/done.json"):
        try:
            status = json.loads(done.read_text(encoding="utf-8")).get("status")
        except Exception:
            continue
        seed = int(done.parents[1].name.split("_")[1])
        attempt = int(done.parent.name.split("_")[1])
        key = seed
        cur = out.get(key)
        if cur is None:
            out[key] = (status, attempt, done.parent)
        elif status == "success" and cur[0] != "success":
            out[key] = (status, attempt, done.parent)
        elif status == cur[0] and attempt > cur[1]:
            out[key] = (status, attempt, done.parent)
    return out


def read_final(attempt_dir: Path):
    files = sorted(glob.glob(str(attempt_dir / "result/*.final.csv.gz")))
    if not files:
        return None
    df = pd.read_csv(files[-1])
    if df.empty:
        return None
    row = df.iloc[0].to_dict()
    row["config"] = json.loads(row["config"]) if isinstance(row.get("config"), str) else row.get("config")
    return row


qg_rows = []
for ds_dir in sorted(QG_ROOT.iterdir()):
    if not ds_dir.is_dir():
        continue
    for seed, (status, attempt, adir) in sorted(best_attempt(ds_dir).items()):
        if status != "success":
            continue
        final = read_final(adir)
        recs = sorted(glob.glob(str(adir / "result/*.recommendation.json")))
        if final is None or not recs:
            continue
        d = json.loads(Path(recs[-1]).read_text(encoding="utf-8"))
        gate = d.get("selection_gate") or {}
        s2 = (d.get("diagnostics") or {}).get("second_stage_config_optimization") or {}
        trail = (s2.get("two_phase") or {}).get("incumbent_trail") or []
        llm_best = (s2.get("best") or {})
        fa = s2.get("family_attempts") or {}
        slots = s2.get("slot_stats") or {}
        qg_rows.append(dict(
            dataset=ds_dir.name, seed=seed, task=final["task_type"],
            final_family=final["algorithm"], final_val=float(final["validation_score"]),
            final_test=float(final["score"]),
            gate_accepted=bool(gate.get("accepted")),
            gate_reverted=bool(gate.get("reverted")),
            stage_b_is_floor=bool(gate.get("stage_b_is_floor")),
            paired_stat=gate.get("paired_stat"),
            floor_family=gate.get("floor_family"),
            stage_b_family=gate.get("stage_b_family"),
            floor_cost=gate.get("floor_cost"),
            stage_b_best_cost=gate.get("stage_b_best_cost"),
            llm_best_family=llm_best.get("family"),
            llm_best_cost=llm_best.get("cost"),
            n_llm_best_improved=sum(int(v.get("improved_best") or 0) for v in slots.values()),
            n_families=len([k for k, v in fa.items() if int(v) > 0]),
            top_family=max(fa, key=lambda k: int(fa[k])) if fa else None,
            top_family_n=max(map(int, fa.values())) if fa else 0,
            n_trials=sum(map(int, fa.values())) if fa else 0,
            n_queue_incumbent=sum(1 for x in trail if x.get("phase") == "queue"),
            n_llm_incumbent=sum(1 for x in trail if x.get("phase") == "llm"),
        ))

amg_rows = []
for ds_dir in sorted(AMG_ROOT.iterdir()):
    if not ds_dir.is_dir():
        continue
    for seed, (status, attempt, adir) in sorted(best_attempt(ds_dir).items()):
        if status != "success":
            continue
        final = read_final(adir)
        if final is None:
            continue
        log = (adir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
        fams = re.findall(r"Training ([a-z_0-9]+)", log)
        # drop the final refit line(s): the last "Training" is the refit of final config
        trials = fams[:-1] if len(fams) > 100 else fams
        cnt = collections.Counter(trials)
        stats = {}
        m = re.search(r"AMG cumulative stats: (\{.*?\})", log)
        if m:
            try:
                stats = eval(m.group(1))  # log is trusted local artifact
            except Exception:
                stats = {}
        amg_rows.append(dict(
            dataset=ds_dir.name, seed=seed, task=final["task_type"],
            final_family=final["algorithm"], final_val=float(final["validation_score"]),
            final_test=float(final["score"]),
            n_distinct_families=len(cnt),
            top_family=cnt.most_common(1)[0][0] if cnt else None,
            top_family_n=cnt.most_common(1)[0][1] if cnt else 0,
            final_family_n=int(cnt.get(final["algorithm"], 0)),
            n_trials=len(trials),
            build_fail=int(stats.get("build_fail") or 0),
            random_fallback=int(stats.get("random_fallback") or 0),
        ))

pd.DataFrame(qg_rows).to_csv("/tmp/qg_runs.csv", index=False)
pd.DataFrame(amg_rows).to_csv("/tmp/amg_runs.csv", index=False)

qg = pd.DataFrame(qg_rows)
amg = pd.DataFrame(amg_rows)

print("=== QG gate decisions by task (105 runs) ===")
for task, g in qg.groupby("task"):
    print(task, "n=", len(g),
          "accepted=", int(g.gate_accepted.sum()),
          "reverted=", int(g.gate_reverted.sum()),
          "stageB=floor=", int(g.stage_b_is_floor.sum()),
          "final==floor_family=", int((g.final_family == g.floor_family).sum()))
    print("   final family counts:", dict(collections.Counter(g.final_family)))
    print("   LLM improved best at least once:",
          int((g.n_llm_best_improved > 0).sum()), "/", len(g))

print("\n=== QG stage-B validation gain when reverted (classification) ===")
c = qg[(qg.task == "classification") & qg.gate_reverted]
gain = (c.floor_cost - c.stage_b_best_cost)
print("n=", len(c), "mean gain=", float(gain.mean()), "median=", float(gain.median()),
      "max=", float(gain.max()))

print("\n=== AMG family concentration by task ===")
for task, g in amg.groupby("task"):
    print(task, "n=", len(g),
          "distinct families median=", g.n_distinct_families.median(),
          "top-family share median=", float((g.top_family_n / g.n_trials).median()),
          "final-family evals median=", g.final_family_n.median())
    print("   final family counts:", dict(collections.Counter(g.final_family)))

print("\n=== AMG build_fail / random_fallback ===")
print(amg[["build_fail", "random_fallback", "n_trials"]].describe().to_string())

# per-dataset 3-seed means + deltas
qga = pd.read_csv(QG_AGG)
ba = pd.read_csv(BASE_AGG)
qga = qga[qga.method.str.lower() == "qg-cash-v2"]
amga = ba[ba.method == "AMG"]
qs = qga.groupby(["dataset", "task_type"]).score.mean().rename("QG")
as_ = amga.groupby(["dataset", "task_type"]).score.mean().rename("AMG")
sd = qga.groupby(["dataset", "task_type"]).score.std(ddof=1).rename("QG_sd")
d = pd.concat([qs, as_, sd], axis=1).reset_index()
d["delta"] = d.QG - d.AMG
d["se"] = d.QG_sd / (3 ** 0.5)
d["z"] = d.delta / d.se
for task, g in d.groupby("task_type"):
    print(f"\n=== per-dataset delta ({task}) QG-AMG ===  n={len(g)}")
    print("mean delta", g.delta.mean(), "median", g.delta.median(), "min", g.delta.min(), "max", g.delta.max())
    print("|delta| <= 1 SE:", int((g.delta.abs() <= g.se).sum()), "/", len(g))
    print("AMG wins (delta<0):", int((g.delta < 0).sum()), " QG wins:", int((g.delta > 0).sum()),
          " ties(round):", int((g.delta.round(2 if task == 'classification' else 4) == 0).sum()))
    print(g.sort_values("delta").to_string(index=False))

d.to_csv("/tmp/qg_amg_delta.csv", index=False)
