#!/usr/bin/env python
"""Offline probe: diverse-family top-k probability ensemble + weighting on V11 histories.

For each classification dataset, retrains up to N fast unique configs from the
existing V11 seed42 history on train+val and evaluates several ensemble rules
on the held-out test split.  CPU-only; uses V11 histories read-only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Methods" / "_shared"))

CATALOG = yaml.safe_load((ROOT / "Config/datasets_benchmark_v3.yaml").read_text())
EXP = "paper_30ds_3seeds_b100_qwen4_v11"
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs" / EXP / "CASH-CRS-KAMG-V11"

SCREEN_CLS = ["online-shoppers", "diabetic-retinopathy", "support2", "scene_312", "in-vehicle-coupon"]
# Cap recorded validation-fit seconds to avoid re-fitting pathological configs.
MAX_RECORDED_FIT_S = 90.0


def _aligned_proba(model, X, n_classes):
    from baselines.core import trainer as tr
    p = tr._safe_predict_proba(model, X)
    if p is None:
        pred = np.asarray(model.predict(X), dtype=int)
        out = np.zeros((len(pred), n_classes), dtype=float)
        out[np.arange(len(pred)), pred] = 1.0
        return out
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        classes = list(getattr(model, "classes_", [0, 1]))
        out = np.zeros((len(p), n_classes), dtype=float)
        for idx, cls in enumerate(classes):
            try:
                ci = int(cls)
            except Exception:
                ci = idx
            if ci >= n_classes:
                ci = idx
            if len(classes) == 2:
                # positive class probability corresponds to classes[1] unless class order is [1,0]
                pass
        # binary fallback: treat columns as classes_ order
        if len(classes) == 2:
            out[:, int(classes[0])] = 1.0 - p
            out[:, int(classes[1])] = p
        else:
            out[:, 0] = p
        return out
    classes = list(getattr(model, "classes_", range(p.shape[1])))
    if p.shape[1] == n_classes and all(int(c) == i for i, c in enumerate(classes)):
        return p
    out = np.zeros((p.shape[0], n_classes), dtype=float)
    for j, cls in enumerate(classes):
        try:
            ci = int(cls)
        except Exception:
            ci = j
        if 0 <= ci < n_classes and j < p.shape[1]:
            out[:, ci] = p[:, j]
    return out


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
    ok["log_loss_v"] = pd.to_numeric(ok.get("log_loss"), errors="coerce")
    ok = ok[np.isfinite(ok["score"])].sort_values("score")

    # unique configs with their validation metadata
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
        fam = str(cfg.get("__choice__", "?"))
        ranked.append({
            "config": cfg, "family": fam, "score": float(row["score"]),
            "log_loss": float(row["log_loss_v"]) if np.isfinite(row["log_loss_v"]) else np.nan,
            "elapsed": float(row["elapsed_seconds"]) if np.isfinite(row["elapsed_seconds"]) else 0.0,
            "rank": len(ranked) + 1,
        })
    # select up to 6 overall + best of up to 4 additional families, filtering slow configs
    selected, fam_seen = [], {}
    def try_add(item, force=False):
        if len(selected) >= 10:
            return False
        key = json.dumps(item["config"], sort_keys=True, default=str)
        if any(json.dumps(s["config"], sort_keys=True, default=str) == key for s in selected):
            return False
        if not force and item["elapsed"] > MAX_RECORDED_FIT_S:
            return False
        selected.append(item)
        return True
    for item in ranked[:40]:
        if len(selected) >= 6 and len(fam_seen) >= 4:
            break
        if sum(1 for s in selected if s["rank"] <= 30) >= 6 and item["family"] not in fam_seen and len(fam_seen) < 4:
            if try_add(item):
                fam_seen[item["family"]] = True
        elif len(selected) < 6:
            if try_add(item):
                fam_seen.setdefault(item["family"], True)
    # ensure at least top1 even if slow
    if not selected:
        selected.append(ranked[0])
    # retrain selected configs
    probs, accs, meta = [], [], []
    for i, item in enumerate(selected):
        cfg = item["config"]
        choice = str(cfg.get("__choice__", "random_forest"))
        params = tr._extract_model_params(cfg, choice)
        Xtr_use, Xte_use = X_full, X_test
        if choice not in tr._TREE_MODEL_FAMILIES:
            clipper = _OutlierClipper(factor=1.5).fit(Xtr_use)
            Xtr_use = clipper.transform(Xtr_use)
            Xte_use = clipper.transform(Xte_use)
        Xtr, Xte, params, ytr, yte = tr.preprocess_for_model(
            choice, Xtr_use, Xte_use, params, y_full, y_test,
            task_type=task, dataset=ds,
        )
        n_classes = tr._class_count_stats(ytr)[0]
        model = build_model_from_config(
            choice, params, 42, task_type=task,
            n_features=Xtr.shape[1], n_classes=n_classes,
        )
        model.fit(Xtr, ytr)
        pred = np.asarray(model.predict(Xte))
        acc = float(np.mean(pred == yte))
        P = _aligned_proba(model, Xte, int(n_classes))
        probs.append(P); accs.append(acc)
        meta.append({
            "rank": item["rank"], "family": item["family"], "val_score": item["score"],
            "val_logloss": item["log_loss"], "elapsed_hist": item["elapsed"], "test_acc": acc,
        })
    y_arr = np.asarray(y_test).astype(int)
    def acc_of(P):
        return float(np.mean(P.argmax(axis=1) == y_arr))
    out = {
        "dataset": ds, "n_models": len(probs), "top1_acc": accs[0],
        "singles": [round(a, 5) for a in accs],
        "models": meta,
    }
    # ensembles
    for k in (2, 3, 5, 10):
        if len(probs) >= k:
            out[f"topk{k}"] = acc_of(np.mean(probs[:k], axis=0))
    # distinct families in selection order
    fam_order, fam_idx = [], []
    seen_fam = set()
    for i, m in enumerate(meta):
        if m["family"] not in seen_fam:
            seen_fam.add(m["family"]); fam_order.append(m["family"]); fam_idx.append(i)
    for k in (2, 3, 4, 5):
        if len(fam_idx) >= k:
            out[f"divfam{k}"] = acc_of(np.mean([probs[i] for i in fam_idx[:k]], axis=0))
    # weighted ensembles using validation logloss/accuracy scores
    for k in (3, 5):
        if len(probs) >= k:
            subset = list(range(k))
            ll = np.array([meta[i]["val_logloss"] for i in subset], dtype=float)
            if np.isfinite(ll).all():
                w = np.exp(-(ll - ll.min()) / max(1e-6, np.std(ll) + 1e-12))
                w = w / w.sum()
                out[f"topk{k}_llw"] = acc_of(sum(w[j] * probs[subset[j]] for j in range(k)))
            accv = np.array([1.0 - meta[i]["val_score"] for i in subset], dtype=float)
            w2 = np.exp((accv - accv.max()) / max(1e-6, np.std(accv) + 1e-12))
            w2 = w2 / w2.sum()
            out[f"topk{k}_accw"] = acc_of(sum(w2[j] * probs[subset[j]] for j in range(k)))
    # diverse weighted
    for k in (3, 5):
        if len(fam_idx) >= k:
            subset = fam_idx[:k]
            ll = np.array([meta[i]["val_logloss"] for i in subset], dtype=float)
            if np.isfinite(ll).all():
                w = np.exp(-(ll - ll.min()) / max(1e-6, np.std(ll) + 1e-12))
                w = w / w.sum()
                out[f"divfam{k}_llw"] = acc_of(sum(w[j] * probs[subset[j]] for j in range(k)))
    out["elapsed_probe_s"] = round(time.time() - t0, 1)
    return out


def main():
    ds_list = sys.argv[1:] or sorted([ds for ds, e in CATALOG["datasets"].items()
                                       if str(e.get("task_type")) == "classification"])
    results = {}
    with ProcessPoolExecutor(max_workers=min(4, len(ds_list))) as ex:
        futs = {ex.submit(_eval_dataset, ds): ds for ds in ds_list}
        for fut in as_completed(futs):
            ds = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f"ERROR {ds}: {type(exc).__name__}: {exc}", flush=True)
                continue
            results[ds] = res
            print(f"\n=== {ds} ({res['elapsed_probe_s']}s) ===", flush=True)
            print({k: (round(v, 5) if isinstance(v, float) else v)
                   for k, v in res.items() if k not in ("models",)}, flush=True)
            for m in res["models"]:
                print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    # aggregate table
    keys = ["top1_acc", "topk2", "topk3", "topk5", "topk10",
            "divfam2", "divfam3", "divfam4", "divfam5",
            "topk3_llw", "topk5_llw", "topk3_accw", "topk5_accw",
            "divfam3_llw", "divfam5_llw"]
    print("\n\n=== AGGREGATE MEAN ===", flush=True)
    rows = []
    for key in keys:
        vals = [r[key] for r in results.values() if key in r]
        vals_screen = [results[ds][key] for ds in SCREEN_CLS if ds in results and key in results[ds]]
        rows.append({
            "rule": key,
            "n": len(vals),
            "mean_all": round(float(np.mean(vals)), 6) if vals else None,
            "delta_all_pp": round((float(np.mean(vals)) - float(np.mean([r["top1_acc"] for r in results.values() if "top1_acc" in r]))) * 100, 4) if vals else None,
            "screen_n": len(vals_screen),
            "mean_screen": round(float(np.mean(vals_screen)), 6) if vals_screen else None,
            "delta_screen_pp": round((float(np.mean(vals_screen)) - float(np.mean([results[d]["top1_acc"] for d in SCREEN_CLS if d in results]))) * 100, 4) if vals_screen else None,
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False), flush=True)
    out_path = HERE / "offline_ensemble_probe2_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\nWROTE", out_path, flush=True)


if __name__ == "__main__":
    main()
