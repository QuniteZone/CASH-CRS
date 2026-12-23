#!/usr/bin/env python
"""Offline probe: diverse-family prediction averaging for V11 regression histories."""
from __future__ import annotations

import json
import os
import sys
import time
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
SCREEN_REG = ["pol_201", "elevators_216", "socmob_541", "airfoil_self_noise_44957", "wine-reviews"]
MAX_RECORDED_FIT_S = 120.0


def _eval_dataset(ds):
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("CASH_MODEL_THREADS", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    from baselines.core.data import load_csv_raw_dataset, preprocess_train_test, _OutlierClipper
    from baselines.core.models import build_model_from_config
    from baselines.core import trainer as tr
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    entry = CATALOG["datasets"][ds]
    X_dev, X_test_raw, y_dev, y_test_raw, task = load_csv_raw_dataset(
        csv_path=str(ROOT / entry["path"]), seed=42, test_size=0.2,
        target_col=entry["target"], drop_cols=entry.get("drop_columns") or [],
        task_type=entry["task_type"],
    )
    X_full, y_full, X_test, y_test = preprocess_train_test(
        X_dev, y_dev, X_test_raw, y_test_raw, task, clip_outliers=False,
    )
    result_dir = RUNS / ds / "seed_42" / "attempt_1" / "result"
    files = [p for p in result_dir.glob("*.csv.gz") if not p.name.endswith(".final.csv.gz")]
    hist = pd.read_csv(files[0])
    ok = hist[hist["status"].astype(str).str.upper() == "SUCCESS"].copy()
    ok["score"] = pd.to_numeric(ok["score"], errors="coerce")
    ok["elapsed_seconds"] = pd.to_numeric(ok.get("elapsed_seconds"), errors="coerce")
    ok = ok[np.isfinite(ok["score"])].sort_values("score")
    seen, ranked = set(), []
    for _, row in ok.iterrows():
        cs = str(row["config"])
        if cs in seen:
            continue
        seen.add(cs)
        try:
            cfg = json.loads(cs)
        except Exception:
            continue
        ranked.append({
            "config": cfg, "family": str(cfg.get("__choice__", "?")),
            "score": float(row["score"]),
            "elapsed": float(row["elapsed_seconds"]) if np.isfinite(row["elapsed_seconds"]) else 0.0,
            "rank": len(ranked) + 1,
        })
    selected, fam_seen = [], {}
    def try_add(item):
        if len(selected) >= 10:
            return False
        key = json.dumps(item["config"], sort_keys=True, default=str)
        if any(json.dumps(s["config"], sort_keys=True, default=str) == key for s in selected):
            return False
        if item["elapsed"] > MAX_RECORDED_FIT_S:
            return False
        selected.append(item); return True
    for item in ranked[:50]:
        if len(selected) >= 6 and len(fam_seen) >= 4:
            break
        if len(selected) < 6:
            if try_add(item):
                fam_seen.setdefault(item["family"], True)
        elif item["family"] not in fam_seen and len(fam_seen) < 4:
            if try_add(item):
                fam_seen[item["family"]] = True
    if not selected:
        selected.append(ranked[0])
    preds, meta = [], []
    for item in selected:
        cfg = item["config"]
        choice = str(cfg.get("__choice__", "random_forest"))
        params = tr._extract_model_params(cfg, choice)
        Xtr_use, Xte_use = X_full, X_test
        if choice not in tr._TREE_MODEL_FAMILIES:
            clipper = _OutlierClipper(factor=1.5).fit(Xtr_use)
            Xtr_use = clipper.transform(Xtr_use); Xte_use = clipper.transform(Xte_use)
        Xtr, Xte, params, ytr, yte = tr.preprocess_for_model(
            choice, Xtr_use, Xte_use, params, y_full, y_test,
            task_type=task, dataset=ds,
        )
        model = build_model_from_config(
            choice, params, 42, task_type=task,
            n_features=Xtr.shape[1], n_classes=None,
        )
        model.fit(Xtr, ytr)
        pred = np.asarray(model.predict(Xte), dtype=float)
        preds.append(pred)
        meta.append({"rank": item["rank"], "family": item["family"],
                     "val_score": item["score"], "elapsed_hist": item["elapsed"],
                     "test_r2": float(r2_score(yte, pred))})
    y_arr = np.asarray(y_test, dtype=float)
    def r2(pred):
        return float(r2_score(y_arr, pred))
    out = {"dataset": ds, "n_models": len(preds), "top1_r2": meta[0]["test_r2"],
           "singles": [round(m["test_r2"], 6) for m in meta], "models": meta}
    for k in (2, 3, 5, 10):
        if len(preds) >= k:
            out[f"topk{k}"] = r2(np.mean(preds[:k], axis=0))
    fam_idx, seen_fam = [], set()
    for i, m in enumerate(meta):
        if m["family"] not in seen_fam:
            seen_fam.add(m["family"]); fam_idx.append(i)
    for k in (2, 3, 4, 5):
        if len(fam_idx) >= k:
            out[f"divfam{k}"] = r2(np.mean([preds[i] for i in fam_idx[:k]], axis=0))
    # score-weighted (lower val score better)
    for k in (3, 5):
        if len(preds) >= k:
            s = np.array([meta[i]["val_score"] for i in range(k)], dtype=float)
            w = 1.0 / np.maximum(s, 1e-12)
            w = w / w.sum()
            out[f"topk{k}_invw"] = r2(sum(w[j] * preds[j] for j in range(k)))
        if len(fam_idx) >= k:
            s = np.array([meta[i]["val_score"] for i in fam_idx[:k]], dtype=float)
            w = 1.0 / np.maximum(s, 1e-12); w = w / w.sum()
            out[f"divfam{k}_invw"] = r2(sum(w[j] * preds[fam_idx[j]] for j in range(k)))
    out["elapsed_probe_s"] = round(time.time() - t0, 1)
    return out


def main():
    ds_list = sys.argv[1:] or SCREEN_REG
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
            print(f"\n=== {ds} ({res['elapsed_probe_s']}s) ===", flush=True)
            print({k: (round(v, 6) if isinstance(v, float) else v)
                   for k, v in res.items() if k not in ("models",)}, flush=True)
            for m in res["models"]:
                print("  ", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    keys = ["top1_r2", "topk2", "topk3", "topk5", "topk10",
            "divfam2", "divfam3", "divfam4", "divfam5",
            "topk3_invw", "topk5_invw", "divfam3_invw", "divfam5_invw"]
    print("\n\n=== AGGREGATE MEAN ===", flush=True)
    rows = []
    base = float(np.mean([r["top1_r2"] for r in results.values()])) if results else 0.0
    for key in keys:
        vals = [r[key] for r in results.values() if key in r]
        if vals:
            rows.append({"rule": key, "n": len(vals), "mean_r2": round(float(np.mean(vals)), 6),
                         "delta_pp": round((float(np.mean(vals)) - base) * 100, 4)})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    outp = HERE / "offline_reg_ensemble_probe_results.json"
    outp.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("WROTE", outp, flush=True)


if __name__ == "__main__":
    main()
