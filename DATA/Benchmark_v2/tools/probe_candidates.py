#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Screen candidate datasets for saturation / learnability.

For each staged candidate:
  * reuse the benchmark preprocessing (fit on the 80% training split only);
  * train two diverse models (XGBoost + RandomForest, 200 trees each);
  * report classification accuracy / balanced accuracy vs the majority
    baseline, or regression R² / MAE;
  * flag datasets that are saturated (all models near-perfect) or
    unlearnable (no model beats a trivial baseline).

The probe is intentionally cheap: it is a screening tool, not a result.

Usage:
    python tools/probe_candidates.py
    python tools/probe_candidates.py --only ct-slices,covertype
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

OUT = ROOT / "probe_results.csv"
PROBE_DIR = ROOT / "probe"


def _models(task: str, n_jobs: int):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from xgboost import XGBClassifier, XGBRegressor

    if task == "classification":
        return [
            ("xgb", XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                n_jobs=n_jobs, random_state=42, eval_metric="mlogloss",
            )),
            ("rf", RandomForestClassifier(
                n_estimators=200, n_jobs=n_jobs, random_state=42,
                min_samples_leaf=1,
            )),
        ]
    return [
        ("xgb", XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            n_jobs=n_jobs, random_state=42,
        )),
        ("rf", RandomForestRegressor(
            n_estimators=200, n_jobs=n_jobs, random_state=42,
            min_samples_leaf=1,
        )),
    ]


def probe_one(label: str, n_jobs: int) -> dict:
    csv = ROOT / "candidates" / label / "data.csv"
    profile = json.loads((ROOT / "candidates" / label / "profile.json").read_text())
    target = profile["target"]
    task = profile["task_type"]

    t0 = time.time()
    X_tr, X_te, y_tr, y_te, task = load_csv_raw_dataset(
        str(csv), seed=42, test_size=0.2, target_col=target, task_type=task,
    )
    # A handful of UCI targets carry missing labels; drop those rows rather
    # than imputing a label (the benchmark builder applies the same rule).
    m_tr = ~pd.isna(y_tr)
    m_te = ~pd.isna(y_te)
    if not m_tr.all():
        X_tr, y_tr = X_tr.loc[m_tr] if hasattr(X_tr, "loc") else X_tr[m_tr], y_tr[m_tr]
    if not m_te.all():
        X_te, y_te = X_te.loc[m_te] if hasattr(X_te, "loc") else X_te[m_te], y_te[m_te]
    X_tr, y_tr, X_te, y_te = preprocess_train_test(X_tr, y_tr, X_te, y_te, task)
    load_s = time.time() - t0

    row = {
        "label": label,
        "task_type": task,
        "n_rows": profile["n_rows"],
        "n_features": profile["n_features"],
        "target": target,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }

    if task == "classification":
        vals, counts = np.unique(y_tr, return_counts=True)
        row["majority_baseline"] = float(counts.max() / counts.sum())
        row["n_classes"] = int(len(vals))

    scores = {}
    for name, model in _models(task, n_jobs):
        t1 = time.time()
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        fit_s = time.time() - t1
        if task == "classification":
            acc = float((pred == y_te).mean())
            # balanced accuracy (macro recall)
            recalls = []
            for v in np.unique(y_te):
                mask = y_te == v
                if mask.any():
                    recalls.append(float((pred[mask] == v).mean()))
            scores[name] = {
                "accuracy": acc,
                "balanced_accuracy": float(np.mean(recalls)),
                "fit_seconds": fit_s,
            }
        else:
            resid = y_te - pred
            ss_res = float(np.sum(resid ** 2))
            ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            scores[name] = {
                "r2": float(r2),
                "mae": float(np.mean(np.abs(resid))),
                "fit_seconds": fit_s,
            }
        row[f"{name}_seconds"] = fit_s

    row["scores"] = json.dumps(scores, ensure_ascii=False)
    if task == "classification":
        best = max(s["accuracy"] for s in scores.values())
        worst = min(s["accuracy"] for s in scores.values())
        row["best_accuracy"] = best
        row["worst_accuracy"] = worst
        row["spread"] = best - worst
        row["saturated"] = bool(best >= 0.98 or (best - row["majority_baseline"]) <= 0.02)
        row["unlearnable"] = bool(best <= row["majority_baseline"] + 0.02)
    else:
        best = max(s["r2"] for s in scores.values())
        worst = min(s["r2"] for s in scores.values())
        row["best_r2"] = best
        row["worst_r2"] = worst
        row["spread"] = best - worst
        row["saturated"] = bool(best >= 0.98)
        row["unlearnable"] = bool(best < 0.05)
    row["load_seconds"] = load_s
    row["total_seconds"] = time.time() - t0
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    labels = [s.strip() for s in args.only.split(",") if s.strip()]
    if not labels:
        labels = sorted(p.parent.name for p in (ROOT / "candidates").glob("*/profile.json"))
    PROBE_DIR.mkdir(exist_ok=True)
    rows = []
    for i, label in enumerate(labels, 1):
        print(f"[{i}/{len(labels)}] {label} ...", flush=True)
        try:
            row = probe_one(label, args.jobs)
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f"    {row['task_type']} rows={row['n_rows']} feats={row['n_features']} "
                  f"best={row.get('best_accuracy', row.get('best_r2')):.4f} "
                  f"spread={row['spread']:.4f} "
                  f"sat={row['saturated']} unlearn={row['unlearnable']} "
                  f"({row['total_seconds']:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"    FAIL {type(exc).__name__}: {exc}", flush=True)
            rows.append({"label": label, "error": f"{type(exc).__name__}: {exc}"})
            pd.DataFrame(rows).to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
