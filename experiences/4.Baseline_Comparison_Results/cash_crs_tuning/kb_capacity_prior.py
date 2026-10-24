#!/usr/bin/env python
"""在知识库内部检验“训练容量 = learning_rate × 树数”与 RankScore 的关系。

只用知识库自身的记录（不涉及 35 个基准目标），用于判断 config 先验是否有
独立依据：
    对每个数据集，在 GBDT 记录内计算 spearman(capacity, RankScore)；
    若多数数据集为正，则“容量不足的配置排名偏低”是知识库层面的普遍规律。
"""
from __future__ import annotations

import json
import pickle
import random
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
KB_INDEX = ROOT / "DATA/Storage/kb_index.pkl"
KB_DB = ROOT / "DATA/Storage/cash_kb.db"
TASK_CACHE = ROOT / "DATA/raw_sources/data/dataset_raw_scores.json"
OUT = Path(__file__).resolve().parent
SAMPLE = 150
SEED = 42

GBDT = {"xgboost", "lightgbm", "catboost", "gradient_boosting", "hist_gradient_boosting"}


def canon(name):
    aliases = {
        "XGBoost": "xgboost", "XGBClassifier": "xgboost", "XGBRegressor": "xgboost", "xgb": "xgboost",
        "LightGBM": "lightgbm", "LGBMClassifier": "lightgbm", "LGBMRegressor": "lightgbm",
        "CatBoost": "catboost", "CatBoostClassifier": "catboost", "CatBoostRegressor": "catboost",
        "GradientBoostingClassifier": "gradient_boosting",
        "GradientBoostingRegressor": "gradient_boosting",
        "GradientBoostingTree": "gradient_boosting",
        "HistGradientBoostingClassifier": "hist_gradient_boosting",
        "HistGradientBoostingRegressor": "hist_gradient_boosting",
        "HistGradientBoostingTree": "hist_gradient_boosting",
    }
    return aliases.get(name, name.lower())


def capacity(params):
    lr = params.get("learning_rate", params.get("eta"))
    trees = params.get("n_estimators", params.get("iterations", params.get("max_iter")))
    try:
        return float(lr) * float(trees)
    except (TypeError, ValueError):
        return None


def main():
    with open(KB_INDEX, "rb") as fh:
        features, records, algorithms, total = pickle.load(fh)
    task_by_ds = {}
    cache = json.load(open(TASK_CACHE))
    for name, payload in cache.items():
        task = payload.get("task_type")
        if task in {"classification", "regression"}:
            task_by_ds[name] = task
    rng = random.Random(SEED)
    conn = sqlite3.connect(KB_DB)
    rows = []
    for ds, rec in records.items():
        task = task_by_ds.get(ds)
        if task is None:
            continue
        ids, ranks, algos = rec["ids"], rec["ranks"], rec["algos"]
        positions = rng.sample(range(len(ids)), min(SAMPLE, len(ids)))
        caps, rs = [], []
        for pos in positions:
            row = conn.execute("SELECT value FROM kv_store WHERE key = ?", (ids[pos],)).fetchone()
            if not row:
                continue
            doc = json.loads(row[0])
            algo = doc["Algorithm_Configuration"]["Algorithm"]
            if canon(algo) not in GBDT:
                continue
            cap = capacity(doc["Algorithm_Configuration"]["Hyperparameters"])
            if cap is None:
                continue
            caps.append(cap)
            rs.append(float(ranks[pos]))
        if len(caps) >= 10:
            rho = spearmanr(caps, rs).correlation
            if np.isfinite(rho):
                rows.append({"dataset": ds, "task": task, "n": len(caps), "rho": rho,
                             "cap_median": float(np.median(caps))})
    conn.close()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kb_capacity_prior.csv", index=False)
    print(df.groupby("task")["rho"].describe().round(3).to_string())
    print("\npositive share:", df.groupby("task")["rho"].apply(lambda s: (s > 0).mean()).round(3).to_dict())
    print(f"wrote {OUT / 'kb_capacity_prior.csv'} datasets={len(df)}")


if __name__ == "__main__":
    main()
