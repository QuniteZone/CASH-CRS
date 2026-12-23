#!/usr/bin/env python
"""CPU-only probe: would top-k validation configuration probability-ensembling beat V11?

Uses existing V11 seed42 histories on the 5 screen classification datasets and
retrains the top-k validation configs on train+val, then evaluates on test.
Nothing is launched, nothing under Methods/Config is modified.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Methods" / "_shared"))

from baselines.core.data import load_csv_raw_dataset, split_train_test, preprocess_train_test  # noqa: E402
from baselines.core.models import build_model_from_config  # noqa: E402
from baselines.core import trainer as tr  # noqa: E402

DATASETS = [
    "online-shoppers",
    "diabetic-retinopathy",
    "support2",
    "scene_312",
    "in-vehicle-coupon",
]
EXP = "paper_30ds_3seeds_b100_qwen4_v11"
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs" / EXP / "CASH-CRS-KAMG-V11"
CATALOG = yaml.safe_load((ROOT / "Config/datasets_benchmark_v3.yaml").read_text())


def _proba_matrix(model, X):
    p = tr._safe_predict_proba(model, X)
    if p is None:
        pred = model.predict(X).astype(int)
        n_classes = int(pred.max()) + 1
        out = np.zeros((len(pred), max(2, n_classes)), dtype=float)
        out[np.arange(len(pred)), pred] = 1.0
        return out
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        return np.column_stack([1.0 - p, p])
    return p


def main() -> int:
    for ds in DATASETS:
        entry = CATALOG["datasets"][ds]
        X_dev, X_test_raw, y_dev, y_test_raw, task_type = load_csv_raw_dataset(
            csv_path=str(ROOT / entry["path"]), seed=42, test_size=0.2,
            target_col=entry["target"], drop_cols=entry.get("drop_columns") or [],
            task_type=entry["task_type"],
        )
        X_train_raw, X_val_raw, y_train_raw, y_val_raw = split_train_test(
            X_dev, y_dev, test_size=0.25, random_state=42, task_type=task_type,
        )
        X_full, y_full, X_test, y_test = preprocess_train_test(
            X_dev, y_dev, X_test_raw, y_test_raw, task_type, clip_outliers=False,
        )
        # history file: non-final csv.gz
        files = [p for p in (RUNS / ds / "seed_42" / "attempt_1" / "result").glob("*.csv.gz")
                 if not p.name.endswith(".final.csv.gz")]
        hist = pd.read_csv(files[0])
        ok = hist[hist["status"].astype(str).str.upper() == "SUCCESS"].copy()
        ok["score"] = pd.to_numeric(ok["score"], errors="coerce")
        ok = ok[np.isfinite(ok["score"])].sort_values("score")
        # unique configs by string
        seen = set(); top = []
        for _, row in ok.iterrows():
            cfg_s = str(row["config"])
            if cfg_s in seen:
                continue
            seen.add(cfg_s)
            try:
                cfg = json.loads(cfg_s)
            except Exception:
                continue
            top.append((cfg, float(row["score"])))
            if len(top) >= 10:
                break
        probs = []
        accs = []
        for rank, (cfg, score) in enumerate(top, 1):
            choice = str(cfg.get("__choice__", "random_forest"))
            params = tr._extract_model_params(cfg, choice)
            Xtr_use, Xte_use = X_full, X_test
            if choice not in tr._TREE_MODEL_FAMILIES:
                from baselines.core.data import _OutlierClipper
                clipper = _OutlierClipper(factor=1.5).fit(Xtr_use)
                Xtr_use = clipper.transform(Xtr_use)
                Xte_use = clipper.transform(Xte_use)
            Xtr, Xte, params, ytr, yte = tr.preprocess_for_model(
                choice, Xtr_use, Xte_use, params, y_full, y_test,
                task_type=task_type, dataset=ds,
            )
            n_classes = tr._class_count_stats(ytr)[0] if task_type == "classification" else None
            model = build_model_from_config(
                choice, params, 42, task_type=task_type,
                n_features=Xtr.shape[1], n_classes=n_classes,
            )
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            acc = float(np.mean(pred == yte))
            accs.append(acc)
            probs.append(_proba_matrix(model, Xte))
        print(f"\n=== {ds} === top1_val={top[0][1]:.5f} baseline_acc={accs[0]:.4f}")
        print("top10 single accs:", [round(a, 4) for a in accs])
        for k in (2, 3, 5, 10):
            P = np.mean(probs[:k], axis=0)
            # classes are sorted encoded labels 0..n-1
            pred = P.argmax(axis=1)
            acc = float(np.mean(pred == y_test))
            print(f"ensemble top{k} acc={acc:.4f} delta_vs_top1={acc-accs[0]:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
