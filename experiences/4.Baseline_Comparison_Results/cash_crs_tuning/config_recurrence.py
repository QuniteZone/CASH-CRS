#!/usr/bin/env python
"""抽样检查知识库中同一超参数配置跨数据集复用的程度。

对每个数据集随机抽取若干记录，读取其算法与超参数签名，统计：
  * 签名出现在多少个不同数据集
  * 这些数据集上的 RankScore
若复用足够普遍，就能在知识库内部（不看 35 个基准目标）估计“跨数据集可迁移性”。
"""
from __future__ import annotations

import json
import pickle
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KB_INDEX = ROOT / "DATA/Storage/kb_index.pkl"
KB_DB = ROOT / "DATA/Storage/cash_kb.db"
SAMPLE_PER_DS = 120
SEED = 42


def signature(algo, params):
    keys = ("n_estimators", "learning_rate", "max_depth", "num_leaves", "iterations",
            "max_leaf_nodes", "min_samples_leaf", "min_child_samples", "subsample",
            "colsample_bytree", "reg_lambda", "reg_alpha", "l2_leaf_reg", "C", "gamma",
            "kernel", "hidden_layer_sizes", "alpha", "max_iter")
    slim = {k: params[k] for k in keys if k in params}
    if not slim:
        slim = dict(params)
    return algo + "|" + json.dumps(slim, sort_keys=True, default=str)


def main():
    with open(KB_INDEX, "rb") as fh:
        features, records, algorithms, total = pickle.load(fh)
    rng = random.Random(SEED)
    conn = sqlite3.connect(KB_DB)
    sig_datasets = defaultdict(set)
    sig_ranks = defaultdict(list)
    for ds, rec in records.items():
        ids = list(rec["ids"])
        ranks = list(rec["ranks"])
        algos = list(rec["algos"])
        n = len(ids)
        positions = rng.sample(range(n), min(SAMPLE_PER_DS, n))
        for pos in positions:
            row = conn.execute("SELECT value FROM kv_store WHERE key = ?", (ids[pos],)).fetchone()
            if not row:
                continue
            doc = json.loads(row[0])
            algo = doc.get("Algorithm_Configuration", {}).get("Algorithm", "")
            params = doc.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
            sig = signature(algo, params)
            sig_datasets[sig].add(ds)
            sig_ranks[sig].append(float(ranks[pos]))
    conn.close()
    multi = {s: ds for s, ds in sig_datasets.items() if len(ds) >= 3}
    print(f"sampled signatures={len(sig_datasets)}  recurring(>=3 datasets)={len(multi)}")
    ranked = sorted(multi.items(), key=lambda kv: -len(kv[1]))[:25]
    for sig, dss in ranked:
        rr = sig_ranks[sig]
        print(f"{len(dss):4d} datasets  mean_rank={sum(rr)/len(rr):.3f}  {sig[:150]}")


if __name__ == "__main__":
    main()
