#!/usr/bin/env python
"""Offline probe: binary threshold tuning from V11 final configs (screen cls)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Methods" / "_shared"))
CATALOG = yaml.safe_load((ROOT / "Config/datasets_benchmark_v3.yaml").read_text())
EXP = "paper_30ds_3seeds_b100_qwen4_v11"
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs" / EXP / "CASH-CRS-KAMG-V11"
SCREEN_CLS = ["online-shoppers", "diabetic-retinopathy", "support2", "scene_312", "in-vehicle-coupon"]


def _fit_proba(cfg, Xtr, ytr, Xte, task, ds, seed=42):
    from baselines.core.data import _OutlierClipper
    from baselines.core.models import build_model_from_config
    from baselines.core import trainer as tr
    choice = str(cfg.get("__choice__", "random_forest"))
    params = tr._extract_model_params(cfg, choice)
    Xa, Xb = Xtr, Xte
    if choice not in tr._TREE_MODEL_FAMILIES:
        clipper = _OutlierClipper(factor=1.5).fit(Xa)
        Xa = clipper.transform(Xa); Xb = clipper.transform(Xb)
    Xa, Xb, params, ya, yb = tr.preprocess_for_model(
        choice, Xa, Xb, params, ytr, np.zeros(len(Xb)), task_type=task, dataset=ds)
    n_classes = tr._class_count_stats(ya)[0]
    model = build_model_from_config(choice, params, seed, task_type=task,
                                    n_features=Xa.shape[1], n_classes=n_classes)
    model.fit(Xa, ya)
    p = tr._safe_predict_proba(model, Xb)
    if p is None:
        return None, None
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        return p, np.asarray(model.classes_)
    return p, np.asarray(model.classes_)


def _best_threshold(y, p):
    """Pick threshold maximizing accuracy; tie-break closest to 0.5."""
    best = (None, -1.0, 9.0)
    for t in np.linspace(0.05, 0.95, 181):
        pred = (p >= t).astype(int)
        acc = float(np.mean(pred == y))
        dist = abs(float(t) - 0.5)
        if acc > best[1] + 1e-12 or (abs(acc - best[1]) <= 1e-12 and dist < best[2]):
            best = (float(t), acc, dist)
    return best[0], best[1]


def _eval_dataset(ds):
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    from baselines.core.data import load_csv_raw_dataset, preprocess_train_test
    from sklearn.model_selection import StratifiedKFold, train_test_split
    entry = CATALOG["datasets"][ds]
    X_dev, X_test_raw, y_dev, y_test_raw, task = load_csv_raw_dataset(
        csv_path=str(ROOT / entry["path"]), seed=42, test_size=0.2,
        target_col=entry["target"], drop_cols=entry.get("drop_columns") or [],
        task_type=entry["task_type"],
    )
    X_full, y_full, X_test, y_test = preprocess_train_test(
        X_dev, y_dev, X_test_raw, y_test_raw, task, clip_outliers=False)
    # encode labels if bool / non-int
    _, y_full_enc = np.unique(np.asarray(y_full), return_inverse=True)
    _, y_test_enc = np.unique(np.asarray(y_test), return_inverse=True)
    # WARNING: encode separately to ensure same mapping via sorted unique
    y_full = np.asarray(y_full)
    y_test = np.asarray(y_test)
    resdir = RUNS / ds / "seed_42" / "attempt_1" / "result"
    fin = list(resdir.glob("*.final.csv.gz"))[0]
    cfg = json.loads(str(pd.read_csv(fin).iloc[0]["config"]))
    yf = np.asarray(y_full).astype(int)
    yt = np.asarray(y_test).astype(int)

    # full-data final model (same as V11) -> default accuracy
    p_full, classes = _fit_proba(cfg, X_full, yf, X_test, task, ds)
    if p_full.ndim == 2:
        # align positive column
        ci = list(classes).index(1) if 1 in list(classes) else 1
        p_full = p_full[:, ci]
    default_acc = float(np.mean((p_full >= 0.5).astype(int) == yt))

    # Option A: hold out 20% of X_full stratified, pick threshold
    strat = yf if len(np.unique(yf)) > 1 else None
    Xa, Xb, ya, yb = train_test_split(X_full, yf, test_size=0.2, random_state=42, stratify=strat)
    p_inner, classes_a = _fit_proba(cfg, Xa, ya, Xb, task, ds)
    if p_inner is not None and p_inner.ndim == 2:
        ci = list(classes_a).index(1) if 1 in list(classes_a) else 1
        p_inner = p_inner[:, ci]
    tA, accA = _best_threshold(yb, p_inner) if p_inner is not None else (0.5, 0.0)
    tunedA = float(np.mean((p_full >= tA).astype(int) == yt))

    # Option B: 5-fold OOF on X_full to pick threshold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.full(len(yf), np.nan)
    for tr_i, va_i in skf.split(X_full, yf):
        po, clo = _fit_proba(cfg, X_full[tr_i], yf[tr_i], X_full[va_i], task, ds)
        if po is None:
            continue
        if po.ndim == 2:
            ci = list(clo).index(1) if 1 in list(clo) else 1
            po = po[:, ci]
        oof[va_i] = po
    tB, accB = _best_threshold(yf, oof) if np.isfinite(oof).all() else (0.5, 0.0)
    tunedB = float(np.mean((p_full >= tB).astype(int) == yt))
    # also check oracle threshold on test (upper bound, not usable)
    tO, _ = _best_threshold(yt, p_full)
    oracle = float(np.mean((p_full >= tO).astype(int) == yt))
    return {
        "dataset": ds, "default_acc": default_acc, "threshold_A": tA,
        "inner_val_acc_A": accA, "tuned_A_acc": tunedA, "delta_A_pp": (tunedA - default_acc) * 100,
        "threshold_B": tB, "oof_acc_B": accB, "tuned_B_acc": tunedB, "delta_B_pp": (tunedB - default_acc) * 100,
        "oracle_threshold": tO, "oracle_acc": oracle,
    }


def main():
    ds_list = sys.argv[1:] or SCREEN_CLS
    results = {}
    with ProcessPoolExecutor(max_workers=min(5, len(ds_list))) as ex:
        futs = {ex.submit(_eval_dataset, ds): ds for ds in ds_list}
        for fut in as_completed(futs):
            ds = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f"ERROR {ds}: {type(exc).__name__}: {exc}", flush=True); continue
            results[ds] = res
            print(ds, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    if results:
        for key in ("default_acc", "tuned_A_acc", "tuned_B_acc", "oracle_acc"):
            vals = [r[key] for r in results.values()]
            print(key, "mean", round(float(np.mean(vals)), 6))
        for key in ("delta_A_pp", "delta_B_pp"):
            vals = [r[key] for r in results.values()]
            print(key, "mean", round(float(np.mean(vals)), 4))
    outp = HERE / "offline_threshold_probe_results.json"
    outp.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("WROTE", outp)


if __name__ == "__main__":
    main()
