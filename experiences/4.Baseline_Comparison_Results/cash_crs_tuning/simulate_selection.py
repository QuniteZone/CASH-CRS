#!/usr/bin/env python
"""离线模拟 CASH-CRS 的候选池构造与融合排序（不训练任何模型）。

读取 v2b 运行目录中每个目标已审计的 top-50 相似数据集（``selected_datasets``），
复用 ``Methods/_shared/baselines/hpo/CASH-CRS.py`` 里的真实函数重新构造候选池、
做跨任务适配与融合打分，然后按与运行时相同的来源/家族上限装填 50 个队列槽位。

用途：在真正跑 35 个数据集之前，检查新配置会把哪些家族、多少“训练容量足够”
的配置放进队列，以及跨任务记录有多少能通过适配。输出 ``sim_<profile>.csv``。

用法::

    python simulate_selection.py --profile fusion_v1
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import pickle
import sqlite3
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs/cash_comparison_35ds_v2_b100c50/CASH-CRS"
KB_INDEX = ROOT / "DATA/Storage/kb_index.pkl"
KB_DB = ROOT / "DATA/Storage/cash_kb.db"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "Methods/_shared"))
from baselines.core.config import load_config_file  # noqa: E402
from baselines.core.historical_config import adapt_configuration, canonical_algorithm  # noqa: E402
from baselines.core.search_space import build_search_space  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "cash_crs_impl", ROOT / "Methods/_shared/baselines/hpo/CASH-CRS.py")
CRS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CRS  # dataclass 需要模块已注册才能解析注解
SPEC.loader.exec_module(CRS)


def latest_recommendation(dataset_dir: Path):
    paths = sorted(glob.glob(str(dataset_dir / "seed_42/attempt_*/result/*.recommendation.json")))
    if not paths:
        return None
    return json.load(open(paths[-1]))["recommendation"]


def simulate_target(rec, records, algorithms, connection, profile_config):
    retrieval = dict(profile_config.get("retrieval") or {})
    task = rec["task_type"]
    overrides = retrieval.get("task_overrides") or {}
    retrieval.update(overrides.get(task) or {})
    fusion = CRS._fusion_parameters(retrieval)
    cross_task = bool(retrieval.get("cross_task", False))
    quality_field = retrieval.get("quality_field", "config_quality")
    per_source_limit = retrieval.get("per_source_limit")
    per_source_family_limit = retrieval.get("per_source_family_limit")
    top_k_sim = int(retrieval.get("top_k_sim", 50))
    n_push = int(retrieval.get("n_push", 2))
    top_k_config = int(retrieval.get("top_k_config", 50))
    algorithm_n_push = retrieval.get("algorithm_n_push")
    dedup = bool(retrieval.get("dedup_configurations", False))
    n_features = (rec.get("second_stage_config_optimization") or {}).get("n_features")

    dataset_sim_list = [(row["name"], row["s_sim"], {})
                        for row in rec["selected_datasets"][:top_k_sim]]
    pool_per_source = per_source_limit
    if pool_per_source is None and per_source_family_limit is None:
        pool_per_source = max(n_push, min(top_k_config, 20))
    candidates = CRS.build_candidate_pool(
        dataset_sim_list, records, algorithms, task,
        top_k_sim=top_k_sim, per_source_limit=pool_per_source,
        allow_cross_task=cross_task, quality_field=quality_field,
        per_source_family_limit=per_source_family_limit,
    )
    pool_size = len(candidates)
    cs = build_search_space(task_type=task, seed=42)
    stub = types.SimpleNamespace(cs=cs)
    if fusion["selection_mode"] == "fusion":
        candidates, details, failures = CRS.CASHCRS._fusion_rank(
            stub, connection, algorithms, candidates, n_features=n_features,
            task_type=task, allow_cross_task=cross_task, fusion=fusion)
        candidates = CRS._apply_diversity_quota(
            candidates, details, fusion["diversity_families"],
            fusion["diversity_slots"], fusion["diversity_per_source"])
    else:
        details, failures = {}, Counter()

    # 与 _ensure_ready 相同的装填规则：来源上限、家族上限、去重。
    queue, source_count, algorithm_count, seen = [], Counter(), Counter(), set()
    for rank, (score, rid, ds, similarity, algo_idx, quality, historical_rank) in enumerate(candidates, 1):
        if len(queue) >= top_k_config:
            break
        if source_count[ds] >= n_push:
            continue
        algorithm = algorithms[algo_idx]
        row = connection.execute("SELECT value FROM kv_store WHERE key = ?", (rid,)).fetchone()
        if not row:
            continue
        record = json.loads(row[0])
        params = record.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
        source = record.get("Source", "")
        if not isinstance(source, str):
            continue
        canonical = canonical_algorithm(algorithm, source)
        if algorithm_n_push is not None and algorithm_count[canonical] >= algorithm_n_push:
            continue
        adapted, _ = adapt_configuration(
            algorithm, params, source=source, n_features=n_features,
            task_type=task, allow_cross_task=cross_task)
        if adapted is None:
            continue
        values = {"__choice__": canonical}
        values.update({canonical + "__" + key: value for key, value in adapted.items()})
        try:
            unknown = set(values) - set(cs.keys())
            if unknown:
                continue
            complete = {hp.name: hp.default_value for hp in cs.values()}
            complete.update(values)
            from ConfigSpace.util import deactivate_inactive_hyperparameters
            executable = deactivate_inactive_hyperparameters(complete, cs)
            CRS.validate_configuration(executable)
        except Exception:
            continue
        if dedup:
            fingerprint = json.dumps(executable, sort_keys=True, default=str)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
        capacity = CRS._config_capacity(canonical, adapted)
        queue.append({
            "task": task, "config_id": rid, "source_dataset": ds,
            "canonical_algorithm": canonical, "capacity": capacity,
            "selection_score": score, "selection_quality": score,
            "config_quality": quality, "rank_score": historical_rank,
            "similarity": similarity,
            "source_task": CRS.source_task(algorithm),
            "cross_task": bool(CRS.source_task(algorithm) not in (None, task)),
            **({"selection": details[rid]} if rid in details else {}),
        })
        source_count[ds] += 1
        algorithm_count[canonical] += 1
    return queue, pool_size, dict(failures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="fusion_v1")
    parser.add_argument("--datasets", default=None,
                        help="逗号分隔的目标数据集名；默认全部 35 个")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    wanted = set(args.datasets.split(",")) if args.datasets else None

    profile_path = ROOT / "Config/cash_crs/profiles" / f"{args.profile}.yaml"
    profile_config = load_config_file(profile_path)
    with open(KB_INDEX, "rb") as fh:
        _, records, algorithms, _ = pickle.load(fh)
    connection = sqlite3.connect(KB_DB)
    rows, summaries = [], []
    for dataset_dir in sorted(RUNS.iterdir()):
        if not dataset_dir.is_dir():
            continue
        if wanted is not None and dataset_dir.name not in wanted:
            continue
        rec = latest_recommendation(dataset_dir)
        if rec is None:
            continue
        queue, pool_size, failures = simulate_target(
            rec, records, algorithms, connection, profile_config)
        old_ids = {row["config_id"] for row in rec["recommended_configs"]}
        new_ids = {row["config_id"] for row in queue}
        gbdt = [row for row in queue if row["canonical_algorithm"] in CRS._GBDT_FAMILIES]
        caps = [row["capacity"] for row in gbdt if row["capacity"] is not None]
        summary = {
            "target": dataset_dir.name,
            "task": rec["task_type"],
            "pool": pool_size,
            "queue": len(queue),
            "unique": len(new_ids),
            "overlap_old": len(new_ids & old_ids),
            "cross_task": sum(row["cross_task"] for row in queue),
            "gbdt": len(gbdt),
            "cap_ge_3": sum(cap >= 3 for cap in caps),
            "cap_ge_10": sum(cap >= 10 for cap in caps),
            "cap_ge_30": sum(cap >= 30 for cap in caps),
            "cap_median": float(np.median(caps)) if caps else 0.0,
            "families": " ".join(f"{k}:{v}" for k, v in
                                 Counter(row["canonical_algorithm"] for row in queue).most_common()),
            "fusion_failures": " ".join(f"{k}:{v}" for k, v in failures.items()),
        }
        summaries.append(summary)
        rows.extend(queue)
        print(f"[{dataset_dir.name}] pool={pool_size} queue={len(queue)} "
              f"old_overlap={summary['overlap_old']} cross={summary['cross_task']} "
              f"cap>=10={summary['cap_ge_10']} | {summary['families']}")
    connection.close()
    out = Path(args.out) if args.out else OUT / f"sim_{args.profile}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    summary_path = out.with_name(out.stem + "_summary.csv")
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    frame = pd.DataFrame(summaries)
    print("\n== summary ==")
    print(frame.groupby("task")[["pool", "queue", "unique", "overlap_old", "cross_task",
                                "gbdt", "cap_ge_3", "cap_ge_10", "cap_ge_30"]]
          .mean().round(1).to_string())
    print("\nfamily share (mean per target):")
    families = ("random_forest", "extra_trees", "xgboost", "lightgbm", "catboost",
                "gradient_boosting", "hist_gradient_boosting", "mlp",
                "k_nearest_neighbors", "linear_model", "libsvm_svc", "adaboost")
    share_rows = []
    for task, group in frame.groupby("task"):
        parsed = [dict(item.split(":") for item in row.split()) for row in group.families]
        share_rows.append({"task": task, **{
            family: float(np.mean([int(p.get(family, 0)) for p in parsed]))
            for family in families}})
    print(pd.DataFrame(share_rows).set_index("task").round(1).to_string())
    print(f"\nwrote {out}\nwrote {summary_path}")


if __name__ == "__main__":
    main()
