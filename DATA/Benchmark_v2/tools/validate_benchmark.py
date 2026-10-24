#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the assembled benchmark with the same cheap two-model probe.

Every dataset is loaded through the shared benchmark loader (identical
preprocessing to the real runs), then XGBoost and RandomForest are fitted on
the 80% training split.  The pass criteria match the candidate screen.

Usage:
    python tools/validate_benchmark.py
    python tools/validate_benchmark.py --only dota2,road-safety
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / "Methods" / "_shared"))

from baselines.core.data import load_csv_raw_dataset, preprocess_train_test  # noqa: E402

warnings.filterwarnings("ignore")

OUT = ROOT / "validation_results.csv"


def _models(task: str, n_jobs: int):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from xgboost import XGBClassifier, XGBRegressor

    common = dict(n_estimators=200, max_depth=6, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                  n_jobs=n_jobs, random_state=42)
    if task == "classification":
        return [("xgb", XGBClassifier(**common, eval_metric="mlogloss")),
                ("rf", RandomForestClassifier(n_estimators=200, n_jobs=n_jobs,
                                              random_state=42))]
    return [("xgb", XGBRegressor(**common)),
            ("rf", RandomForestRegressor(n_estimators=200, n_jobs=n_jobs,
                                         random_state=42))]


def validate_one(label: str, n_jobs: int) -> dict:
    folder = ROOT / "datasets" / label
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    target, task = meta["target_column"], meta["task_type"]

    t0 = time.time()
    X_tr, X_te, y_tr, y_te, task = load_csv_raw_dataset(
        str(folder / "data.csv"), seed=42, test_size=0.2,
        target_col=target, task_type=task,
    )
    X_tr, y_tr, X_te, y_te = preprocess_train_test(X_tr, y_tr, X_te, y_te, task)
    row = {"label": label, "task_type": task, "n_train": len(y_tr),
           "n_test": len(y_te), "n_rows": meta["n_rows"],
           "n_features": meta["n_features"]}
    if task == "classification":
        vals, counts = np.unique(y_tr, return_counts=True)
        row["majority_baseline"] = float(counts.max() / counts.sum())
        row["n_classes"] = len(vals)
    scores = {}
    for name, model in _models(task, n_jobs):
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        if task == "classification":
            scores[name] = float((pred == y_te).mean())
        else:
            resid = y_te - pred
            ss_res = float(np.sum(resid ** 2))
            ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
            scores[name] = float(1 - ss_res / ss_tot) if ss_tot else float("nan")
    row["scores"] = json.dumps(scores)
    best, worst = max(scores.values()), min(scores.values())
    row["best"] = best
    row["worst"] = worst
    row["spread"] = best - worst
    if task == "classification":
        row["saturated"] = bool(best >= 0.98 or (best - row["majority_baseline"]) <= 0.02)
        row["unlearnable"] = bool(best <= row["majority_baseline"] + 0.02)
    else:
        row["saturated"] = bool(best >= 0.98)
        row["unlearnable"] = bool(best < 0.05)
    row["seconds"] = time.time() - t0
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    labels = [s.strip() for s in args.only.split(",") if s.strip()]
    if not labels:
        labels = sorted(p.name for p in (ROOT / "datasets").iterdir() if p.is_dir())
    rows = []
    failures = 0
    for i, label in enumerate(labels, 1):
        print(f"[{i}/{len(labels)}] {label} ...", flush=True)
        try:
            row = validate_one(label, args.jobs)
            rows.append(row)
            print(f"    {row['task_type']} rows={row['n_rows']} feats={row['n_features']} "
                  f"best={row['best']:.4f} spread={row['spread']:.4f} "
                  f"sat={row['saturated']} unlearn={row['unlearnable']} "
                  f"({row['seconds']:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"    FAIL {type(exc).__name__}: {exc}", flush=True)
            rows.append({"label": label, "error": f"{type(exc).__name__}: {exc}"})
        pd.DataFrame(rows).to_csv(args.out, index=False)
    bad = [r for r in rows if r.get("saturated") or r.get("unlearnable") or r.get("error")]
    print(f"\n{len(rows)} checked, {failures} failures, {len(bad)} flagged")
    for r in bad:
        print("  ", r["label"], r.get("error", ""),
              f"best={r.get('best')}", f"sat={r.get('saturated')}",
              f"unlearn={r.get('unlearnable')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
