#!/usr/bin/env python
"""从知识库本身（不使用 35 个基准目标的任何评估结果）计算算法先验与数据源统计。

输出：
  algo_prior.csv    每个 (task, canonical algorithm) 的跨数据集平均 RankScore
  dataset_stats.csv 每个知识库数据集的记录数 / NPS / 难度 / 算法覆盖
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
KB_INDEX = ROOT / "DATA/Storage/kb_index.pkl"
TASK_CACHE = ROOT / "DATA/raw_sources/data/dataset_raw_scores.json"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "Methods/_shared"))
from baselines.core.historical_config import canonical_algorithm  # noqa: E402


def main():
    with open(KB_INDEX, "rb") as fh:
        features, records, algorithms, total = pickle.load(fh)
    task_by_ds = {}
    if TASK_CACHE.exists():
        cache = json.load(open(TASK_CACHE))
        for name, payload in cache.items():
            task = payload.get("task_type")
            if task in {"classification", "regression"}:
                task_by_ds[name] = task
    print(f"KB datasets={len(records)}  task-labelled={len(set(task_by_ds) & set(records))}")

    algo_rows = defaultdict(lambda: {"sum": 0.0, "n": 0, "datasets": set()})
    ds_rows = []
    for ds, rec in records.items():
        task = task_by_ds.get(ds)
        algos = np.asarray(rec["algos"])
        ranks = np.asarray(rec["ranks"], dtype=np.float64)
        norms = np.asarray(rec["norms"], dtype=np.float64)
        cqs = np.asarray(rec["config_qualities"], dtype=np.float64)
        per_algo = defaultdict(list)
        for idx, algo_idx in enumerate(algos):
            name = algorithms[int(algo_idx)]
            canon = canonical_algorithm(name)
            per_algo[canon].append(float(ranks[idx]))
        for canon, values in per_algo.items():
            if task:
                key = (task, canon)
                algo_rows[key]["sum"] += float(np.mean(values))
                algo_rows[key]["n"] += 1
                algo_rows[key]["datasets"].add(ds)
        ds_rows.append({
            "dataset": ds,
            "task": task or "unknown",
            "n_records": len(algos),
            "n_algorithms": len(per_algo),
            "mean_rank": float(np.mean(ranks)) if len(ranks) else 0.0,
            "max_rank": float(np.max(ranks)) if len(ranks) else 0.0,
            "mean_nps": float(np.mean(norms)) if len(norms) else 0.0,
            "mean_cq": float(np.mean(cqs)) if len(cqs) else 0.0,
            "max_cq": float(np.max(cqs)) if len(cqs) else 0.0,
            "mean_difficulty": float(np.mean(norms - cqs)) if len(norms) else 0.0,
        })
    rows = []
    for (task, canon), value in algo_rows.items():
        rows.append({
            "task": task,
            "canonical_algorithm": canon,
            "mean_rank": value["sum"] / value["n"],
            "n_datasets": len(value["datasets"]),
            "n_records": value["n"],
        })
    prior = pd.DataFrame(rows).sort_values(["task", "mean_rank"], ascending=[True, False])
    stats = pd.DataFrame(ds_rows)
    prior.to_csv(OUT / "algo_prior.csv", index=False)
    stats.to_csv(OUT / "dataset_stats.csv", index=False)
    print(prior[prior.n_datasets >= 5].round(3).to_string(index=False))
    print("\ndataset stats summary:")
    print(stats.groupby("task")[["n_records", "mean_nps", "mean_difficulty"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
