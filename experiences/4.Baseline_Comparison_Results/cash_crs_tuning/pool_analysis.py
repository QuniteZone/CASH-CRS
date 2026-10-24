#!/usr/bin/env python
"""离线重建 CASH-CRS 候选池，统计“可执行配置”的训练容量分布。

不训练任何模型，只做检索 + 适配 + 配置特征统计。用于判断：
  * 候选池里到底有多少“训练充分”的 GBDT 配置；
  * 新的排序规则（容量优先）能否选满 50 个槽位。
"""
from __future__ import annotations

import glob
import json
import pickle
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs/cash_comparison_35ds_v2_b100c50/CASH-CRS"
KB_INDEX = ROOT / "DATA/Storage/kb_index.pkl"
KB_DB = ROOT / "DATA/Storage/cash_kb.db"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "Methods/_shared"))
from baselines.core.historical_config import (  # noqa: E402
    adapt_configuration, canonical_algorithm, source_task,
)
from baselines.core.models import get_all_model_names  # noqa: E402


KB_ALGORITHMS = frozenset({
    "random_forest", "extra_trees", "gradient_boosting", "hist_gradient_boosting",
    "decision_tree", "adaboost", "k_nearest_neighbors", "mlp",
    "libsvm_svc", "liblinear_svc", "gaussian_nb", "bernoulli_nb",
    "multinomial_nb", "lda", "qda", "sgd", "passive_aggressive",
    "linear_model", "xgboost", "lightgbm", "catboost", "ridge", "elastic_net",
})
CLASSIFICATION_ONLY = {"gaussian_nb", "bernoulli_nb", "multinomial_nb", "lda", "qda"}
GBDT = {"xgboost", "lightgbm", "catboost", "gradient_boosting", "hist_gradient_boosting"}


def compatible_indices(algorithms, task_type):
    supported = KB_ALGORITHMS & set(get_all_model_names(task_type))
    if task_type == "regression":
        supported -= CLASSIFICATION_ONLY
    out = {}
    for idx, name in enumerate(algorithms):
        if not isinstance(name, str):
            continue
        hist = source_task(name)
        if hist is not None and hist != task_type:
            continue
        canon = canonical_algorithm(name)
        if canon in supported:
            out[idx] = canon
    return out


def capacity(config, canon):
    if canon not in GBDT:
        return None
    lr = config.get("learning_rate")
    trees = config.get("n_estimators", config.get("iterations"))
    if lr is None or trees is None:
        return None
    try:
        return float(lr) * float(trees)
    except (TypeError, ValueError):
        return None


def main():
    with open(KB_INDEX, "rb") as fh:
        features, records, algorithms, total = pickle.load(fh)
    conn = sqlite3.connect(KB_DB)
    rows = []
    for ds_dir in sorted(RUNS.iterdir()):
        if not ds_dir.is_dir():
            continue
        rec_paths = glob.glob(str(ds_dir / "seed_42/attempt_1/result/*.recommendation.json"))
        if not rec_paths:
            continue
        rec = json.load(open(rec_paths[0]))["recommendation"]
        task = rec["task_type"]
        compat = compatible_indices(algorithms, task)
        near = [x["name"] for x in rec["selected_datasets"]]
        n_features = None
        pool = []
        for ds in near:
            r = records.get(ds)
            if not r:
                continue
            q = np.asarray(r["config_qualities"], dtype=np.float64)
            a = np.asarray(r["algos"])
            idx = [i for i in np.where(np.isin(a, list(compat)))[0] if q[i] > 0]
            if not idx:
                continue
            idx = sorted(idx, key=lambda i: -q[i])[:20]
            for i in idx:
                rid = r["ids"][i]
                row = conn.execute("SELECT value FROM kv_store WHERE key = ?", (rid,)).fetchone()
                if not row:
                    continue
                doc = json.loads(row[0])
                algo = doc["Algorithm_Configuration"]["Algorithm"]
                params = doc["Algorithm_Configuration"]["Hyperparameters"]
                source = doc.get("Source", "")
                if not isinstance(source, str):
                    continue
                adapted, notes = adapt_configuration(algo, params, source=source,
                                                     n_features=n_features, task_type=task)
                if adapted is None:
                    continue
                canon = canonical_algorithm(algo, source)
                cap = capacity(adapted, canon)
                pool.append({
                    "target": ds_dir.name, "target_task": task, "source_dataset": ds,
                    "canonical_algorithm": canon, "capacity": cap,
                    "quality": float(q[i]), "rank_score": float(r["ranks"][i]),
                    "nps": float(r["norms"][i]), "config": adapted,
                })
        df = pd.DataFrame(pool)
        if df.empty:
            continue
        df["is_gbdt"] = df.canonical_algorithm.isin(GBDT)
        df["is_forest"] = df.canonical_algorithm.isin({"random_forest", "extra_trees"})
        df["unique_key"] = df["canonical_algorithm"] + "|" + df["config"].map(
            lambda c: json.dumps(c, sort_keys=True, default=str))
        n_uniq = df.unique_key.nunique()
        gb = df[df.is_gbdt & df.capacity.notna()]
        rows.append({
            "target": ds_dir.name, "task": task, "pool": len(df), "unique": n_uniq,
            "gbdt": len(gb), "cap_gt_1": int((gb.capacity > 1).sum()),
            "cap_gt_3": int((gb.capacity > 3).sum()), "cap_gt_10": int((gb.capacity > 10).sum()),
            "cap_gt_30": int((gb.capacity > 30).sum()),
            "forest": int(df.is_forest.sum()),
            "weak_family": int(df.canonical_algorithm.isin(
                {"gaussian_nb", "bernoulli_nb", "multinomial_nb", "lda", "qda",
                 "linear_model", "liblinear_svc", "libsvm_svc", "adaboost",
                 "k_nearest_neighbors", "passive_aggressive"}).sum()),
        })
        print(f"[{ds_dir.name}] pool={len(df)} uniq={n_uniq} gbdt={len(gb)} "
              f"cap>10={int((gb.capacity > 10).sum())} forest={int(df.is_forest.sum())}")
    conn.close()
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pool_summary.csv", index=False)
    print("\nsummary:")
    print(out.groupby("task").agg(pool=("pool", "mean"), unique=("unique", "mean"),
                                 gbdt=("gbdt", "mean"), cap_gt_10=("cap_gt_10", "mean"),
                                 forest=("forest", "mean"), weak=("weak_family", "mean")).round(1).to_string())
    print(f"\nwrote {OUT / 'pool_summary.csv'}")


if __name__ == "__main__":
    main()
