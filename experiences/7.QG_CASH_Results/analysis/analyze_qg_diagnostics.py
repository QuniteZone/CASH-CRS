#!/usr/bin/env python3
"""Second-pass diagnostics: paired deltas, queue depth, slot behaviour, AMG depth."""
from __future__ import annotations

import collections
import glob
import json
import re
import statistics
from pathlib import Path

import pandas as pd

ROOT = Path("/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/4.Baseline_Comparison_Results")
QG_ROOT = ROOT / "runs/qg_cash_v2_35ds_3seeds_b100/QG-CASH-V2"
AMG_ROOT = ROOT / "runs/baseline_5methods_35ds_3seeds_b100/AMG"
QG_AGG = ROOT / "results/qg_cash_v2_35ds_3seeds_b100/aggregate/per_run.csv"
BASE_AGG = ROOT / "results/baseline_5methods_35ds_3seeds_b100/aggregate/per_run.csv"


def best_attempt(dataset_root: Path):
    out = {}
    for done in dataset_root.glob("seed_*/attempt_*/done.json"):
        try:
            status = json.loads(done.read_text(encoding="utf-8")).get("status")
        except Exception:
            continue
        seed = int(done.parents[1].name.split("_")[1])
        attempt = int(done.parent.name.split("_")[1])
        cur = out.get(seed)
        if cur is None or (status == "success" and cur[0] != "success") or (
                status == cur[0] and attempt > cur[1]):
            out[seed] = (status, attempt, done.parent)
    return out


# ---------- paired per-seed deltas ----------
qg = pd.read_csv(QG_AGG)
ba = pd.read_csv(BASE_AGG)
qg = qg[qg.method.str.lower() == "qg-cash-v2"]
amg = ba[ba.method == "AMG"]
key = ["dataset", "seed", "task_type"]
m = qg[key + ["accuracy", "r2"]].merge(amg[key + ["accuracy", "r2"]], on=key,
                                       suffixes=("_qg", "_amg"))
for task, metric in (("classification", "accuracy"), ("regression", "r2")):
    g = m[m.task_type == task].copy()
    g["delta"] = g[f"{metric}_qg"] - g[f"{metric}_amg"]
    print(f"\n=== paired per-seed delta {task} (QG - AMG, positive = QG better), n_seed={len(g)} ===")
    per_ds = g.groupby("dataset").delta.agg(["mean", "min", "max", "count"])
    per_ds["all_same_sign"] = g.groupby("dataset").delta.apply(
        lambda s: bool((s > 0).all() or (s < 0).all()))
    print("datasets:", len(per_ds),
          "QG mean>0 (QG better):", int((per_ds["mean"] > 0).sum()),
          "AMG better:", int((per_ds["mean"] < 0).sum()),
          "exact 0:", int((per_ds["mean"] == 0).sum()))
    print("datasets where all 3 seeds agree on sign:", int(per_ds.all_same_sign.sum()))
    print("median |per-seed delta|:",
          float(g.delta.abs().median()), "max:", float(g.delta.abs().max()))
    if task == "classification":
        print("median |delta| in pp:", float(g.delta.abs().median() * 100))
    print(per_ds.sort_values("mean").to_string())

# ---------- QG queue depth and slot behaviour ----------
print("\n=== QG queue depth / gate by task ===")
rows = []
slot_changed = collections.defaultdict(list)
slot_improved = collections.Counter()
slot_calls = collections.Counter()
for ds_dir in sorted(QG_ROOT.iterdir()):
    if not ds_dir.is_dir():
        continue
    for seed, (status, attempt, adir) in sorted(best_attempt(ds_dir).items()):
        if status != "success":
            continue
        recs = sorted(glob.glob(str(adir / "result/*.recommendation.json")))
        if not recs:
            continue
        d = json.loads(Path(recs[-1]).read_text(encoding="utf-8"))
        gate = d.get("selection_gate") or {}
        s2 = (d.get("diagnostics") or {}).get("second_stage_config_optimization") or {}
        trail = (s2.get("two_phase") or {}).get("incumbent_trail") or []
        queue_idx = None
        if gate.get("floor_slot"):
            mo = re.search(r"(\d+)", str(gate["floor_slot"]))
            queue_idx = int(mo.group(1)) if mo else None
        q_improve = [x["evaluation"] for x in trail if x.get("phase") == "queue"]
        rows.append(dict(dataset=ds_dir.name, seed=seed,
                         task=(d.get("diagnostics") or {}).get("second_stage", {}).get("task_layer", {}).get("task_type") if False else None,
                         floor_queue_index=queue_idx,
                         last_queue_improve=max(q_improve) if q_improve else 0,
                         accepted=bool(gate.get("accepted")),
                         reverted=bool(gate.get("reverted"))))
        for item in s2.get("free_log") or []:
            kind = item.get("slot")
            if not kind:
                continue
            slot_calls[kind] += 1
            slot_changed[kind].append(int(item.get("n_changed") or 0))
            slot_improved[kind] += int(bool(item.get("improved_best")))
qdf = pd.DataFrame(rows)
# task from the aggregate table
task_map = qg.drop_duplicates("dataset").set_index("dataset").task_type
qdf["task"] = qdf.dataset.map(task_map)
for task, g in qdf.groupby("task"):
    print(task, "n=", len(g),
          "queue floor idx median=", g.floor_queue_index.median(),
          "p25/p75=", g.floor_queue_index.quantile(.25), g.floor_queue_index.quantile(.75),
          "max=", g.floor_queue_index.max())
    print("   last queue incumbent improvement median=", g.last_queue_improve.median(),
          "p25/p75=", g.last_queue_improve.quantile(.25), g.last_queue_improve.quantile(.75),
          "max=", g.last_queue_improve.max())
    print("   floor idx <=20:", int((g.floor_queue_index <= 20).sum()), "/", len(g),
          "<=30:", int((g.floor_queue_index <= 30).sum()), "/", len(g))
print("\n=== QG Stage-B slot behaviour (calls / improved / n_changed median) ===")
for kind in slot_calls:
    print(kind, "calls=", slot_calls[kind], "improved_best=", slot_improved[kind],
          "n_changed median=", statistics.median(slot_changed[kind]))

# ---------- AMG depth: first Training after each AMG[iter=] ----------
print("\n=== AMG depth (per-iteration family sequence) ===")
amg_rows = []
for ds_dir in sorted(AMG_ROOT.iterdir()):
    if not ds_dir.is_dir():
        continue
    for seed, (status, attempt, adir) in sorted(best_attempt(ds_dir).items()):
        if status != "success":
            continue
        log = (adir / "stdout.log").read_text(encoding="utf-8", errors="ignore").splitlines()
        fams = []
        pending = False
        stats = {}
        for line in log:
            if "AMG[iter=" in line:
                pending = True
            elif pending and "Training " in line:
                mo = re.search(r"Training ([a-z_0-9]+)", line)
                if mo:
                    fams.append(mo.group(1))
                    pending = False
            mo = re.search(r"AMG cumulative stats: (\{.*\})", line)
            if mo:
                try:
                    stats = eval(mo.group(1))
                except Exception:
                    pass
        final = pd.read_csv(sorted(glob.glob(str(adir / "result/*.final.csv.gz")))[-1]).iloc[0]
        cnt = collections.Counter(fams)
        amg_rows.append(dict(dataset=ds_dir.name, seed=seed, task=final["task_type"],
                             final_family=final["algorithm"],
                             n_trials=len(fams),
                             n_distinct=len(cnt),
                             final_family_n=int(cnt.get(final["algorithm"], 0)),
                             top_family_n=cnt.most_common(1)[0][1] if cnt else 0,
                             build_fail=int(stats.get("build_fail") or 0),
                             random_fallback=int(stats.get("random_fallback") or 0)))
adf = pd.DataFrame(amg_rows)
for task, g in adf.groupby("task"):
    print(task, "n=", len(g), "trials median=", g.n_trials.median(),
          "distinct families median=", g.n_distinct.median(),
          "final-family evals median=", g.final_family_n.median(),
          "top-family share median=", float((g.top_family_n / g.n_trials).median()),
          "build_fail mean=", float(g.build_fail.mean()),
          "random_fallback mean=", float(g.random_fallback.mean()))
adf.to_csv("/tmp/amg_depth.csv", index=False)
