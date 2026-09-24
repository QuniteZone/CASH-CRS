"""
scoring.py — 权重评分与评估结果加载

提供 CRS 权重评分核心逻辑：加载 Phase 2 推荐列表、Phase 3 评估结果、
计算 AvgRealPerf@K / BestRealPerf@K 指标、确定最优权重。
从 4_score_weights.py 迁移而来，保持逻辑完全一致。
"""
import os
import json
import logging
from datetime import datetime
from collections import defaultdict

import numpy as np

from Utils.json_utils import save_json, load_json

logger = logging.getLogger(__name__)


# ===================================================================
# Phase 3 评估结果加载
# ===================================================================
def load_dataset_scores(phase3_dir):
    """加载所有数据集的 Phase 3 评估结果，直接使用原始得分（不归一化）。"""
    dataset_scores = {}
    dataset_info = {}

    if not os.path.isdir(phase3_dir):
        logger.error("Phase 3 目录不存在: %s", phase3_dir)
        return dataset_scores, dataset_info

    eval_files = sorted([f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")])
    logger.info("加载 %d 个 Phase 3 评估文件...", len(eval_files))

    for ef in eval_files:
        path = os.path.join(phase3_dir, ef)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = data.get("dataset_id") or ef.replace("_evaluation.json", "")
        dataset_info[ds_name] = {
            "file_name": data.get("file_name", ""),
            "task_type": data.get("task_type", ""),
        }

        results = data.get("evaluation", {}).get("results", {})

        scores = {}
        for cid, r in results.items():
            if r.get("status") == "completed" and "avg_score" in r:
                scores[cid] = r["avg_score"]
            else:
                scores[cid] = 0.0

        dataset_scores[ds_name] = scores

    return dataset_scores, dataset_info


def load_baseline_scores(phase3_dir):
    """从 Phase 3 评估结果中提取基线配置的性能得分。

    Returns
    -------
    baseline_scores : dict
        {baseline_name: {ds_name: avg_score}}
    random_scores : dict
        {random_name: {ds_name: avg_score}}
    """
    baseline_scores = {}
    random_scores = {}

    if not os.path.isdir(phase3_dir):
        return baseline_scores, random_scores

    eval_files = sorted([f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")])
    for ef in eval_files:
        path = os.path.join(phase3_dir, ef)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = data.get("dataset_id", "") or ef.replace("_evaluation.json", "")
        results = data.get("evaluation", {}).get("results", {})

        for cid, r in results.items():
            if r.get("status") == "completed" and "avg_score" in r:
                s = r["avg_score"]
                if cid.startswith("BASELINE_"):
                    if cid not in baseline_scores:
                        baseline_scores[cid] = {}
                    baseline_scores[cid][ds_name] = s
                elif cid.startswith("RANDOM_"):
                    if cid not in random_scores:
                        random_scores[cid] = {}
                    random_scores[cid][ds_name] = s

    return baseline_scores, random_scores


# ===================================================================
# Phase 2 推荐列表加载
# ===================================================================
def load_weight_recommendations(phase2_dir, weight_groups):
    """加载 Phase 2 推荐列表，构建每个数据集、每组权重的 Top-K 推荐。

    Returns
    -------
    weight_recs : dict
        {weight_id: {dataset_name: [config_id, ...]}}
    """
    weight_recs = defaultdict(dict)

    if not os.path.isdir(phase2_dir):
        logger.error("Phase 2 目录不存在: %s", phase2_dir)
        return weight_recs

    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    logger.info("加载 %d 个 Phase 2 推荐文件...", len(rec_files))

    for rf in rec_files:
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        weights_dict = data.get("recommendation", {}).get("weights", {})

        for weight_id, w_info in weights_dict.items():
            top_5 = w_info.get("top_5", [])
            config_ids = [item["config_id"] for item in sorted(top_5, key=lambda x: x.get("rank", 999))]
            if config_ids:
                weight_recs[weight_id][ds_name] = config_ids

    return weight_recs


# ===================================================================
# 汇总统计
# ===================================================================
def compute_baseline_summary(baseline_scores, random_scores, dataset_scores):
    """计算基线算法和随机采样的跨数据集平均性能。

    Returns
    -------
    baseline_summary : list[dict]
    random_summary : list[dict]
    """
    baseline_summary = []
    for algo_name, ds_map in sorted(baseline_scores.items()):
        scores = list(ds_map.values())
        if not scores:
            continue
        baseline_summary.append({
            "config_id": algo_name,
            "algo_name": algo_name.replace("BASELINE_", ""),
            "n_datasets": len(scores),
            "mean_score": round(float(np.mean(scores)), 6),
            "std_score": round(float(np.std(scores)), 6),
            "min_score": round(float(np.min(scores)), 6),
            "max_score": round(float(np.max(scores)), 6),
        })

    random_summary = []
    for rand_name, ds_map in sorted(random_scores.items()):
        scores = list(ds_map.values())
        if not scores:
            continue
        random_summary.append({
            "config_id": rand_name,
            "algo_name": rand_name,
            "n_datasets": len(scores),
            "mean_score": round(float(np.mean(scores)), 6),
            "std_score": round(float(np.std(scores)), 6),
            "min_score": round(float(np.min(scores)), 6),
            "max_score": round(float(np.max(scores)), 6),
        })

    return baseline_summary, random_summary


def enrich_dataset_info(dataset_info, config):
    """从 test_sets.json 加载 size_bucket 和 n_samples 信息，丰富 dataset_info。"""
    test_sets_path = config.get("paths", {}).get("test_sets", "")
    if not os.path.exists(test_sets_path):
        logger.warning("test_sets.json 不存在: %s", test_sets_path)
        return dataset_info

    with open(test_sets_path, "r", encoding="utf-8") as f:
        ts_data = json.load(f)
    ts_list = ts_data if isinstance(ts_data, list) else ts_data.get("test_sets", [])

    file_to_meta = {}
    for entry in ts_list:
        fname = entry.get("file_name", "")
        file_to_meta[fname] = {
            "size_bucket": entry.get("size_bucket", "unknown"),
            "n_samples": entry.get("n_samples", 0),
        }

    for ds_name, info in dataset_info.items():
        fname = info.get("file_name", "")
        meta = file_to_meta.get(fname, {})
        if meta:
            info["size_bucket"] = meta["size_bucket"]
            info["n_samples"] = meta["n_samples"]
        else:
            for fname_key, m in file_to_meta.items():
                if fname_key.startswith(ds_name) or ds_name in fname_key:
                    info["size_bucket"] = m["size_bucket"]
                    info["n_samples"] = m["n_samples"]
                    break
            if "size_bucket" not in info:
                info["size_bucket"] = "unknown"

    return dataset_info


# ===================================================================
# 评分核心逻辑
# ===================================================================
def score_weight_group(weight_id, alpha, beta, gamma,
                       weight_recs, dataset_scores, ks=(1, 3, 5)):
    """对单组权重计算所有评分指标。

    Parameters
    ----------
    weight_id : str
        权重编号，如 "W_05_03_02"
    alpha, beta, gamma : float
        权重值
    weight_recs : dict
        load_weight_recommendations() 的返回值
    dataset_scores : dict
        load_dataset_scores() 的返回值
    ks : tuple
        要计算的 K 值列表

    Returns
    -------
    dict
        {
            "weight_id": ..., "alpha": ..., "beta": ..., "gamma": ...,
            "AvgRealPerf@1": ..., "AvgRealPerf@3": ..., "AvgRealPerf@5": ...,
            "BestRealPerf@1": ..., "BestRealPerf@3": ..., "BestRealPerf@5": ...,
            "n_datasets": ...
        }
    """
    recs = weight_recs.get(weight_id, {})
    if not recs:
        return None

    results = {k: {"avg": [], "best": [], "n_datasets": 0} for k in ks}

    for ds_name, config_ids in recs.items():
        scores_map = dataset_scores.get(ds_name, {})
        if not scores_map:
            continue

        for k in ks:
            top_k = config_ids[:k]
            valid = [scores_map.get(cid, 0.0) for cid in top_k]
            results[k]["avg"].append(float(np.mean(valid)))
            results[k]["best"].append(float(np.max(valid)))

    output = {
        "weight_id": weight_id,
        "alpha": round(alpha, 1),
        "beta": round(beta, 1),
        "gamma": round(gamma, 1),
    }

    n_datasets_total = 0
    for k in ks:
        avg_vals = results[k]["avg"]
        best_vals = results[k]["best"]
        if avg_vals:
            output[f"AvgRealPerf@{k}"] = round(float(np.mean(avg_vals)), 6)
            output[f"BestRealPerf@{k}"] = round(float(np.mean(best_vals)), 6)
            n_datasets_total = max(n_datasets_total, len(avg_vals))
        else:
            output[f"AvgRealPerf@{k}"] = 0.0
            output[f"BestRealPerf@{k}"] = 0.0

    output["n_datasets"] = n_datasets_total
    return output


def score_all_weights(weight_groups, weight_recs, dataset_scores, primary_k=5):
    """对所有权重组评分，并排名。

    Parameters
    ----------
    weight_groups : list[dict]
        [{weight_id, alpha, beta, gamma}, ...]
    weight_recs : dict
        load_weight_recommendations() 的返回值
    dataset_scores : dict
        load_dataset_scores() 的返回值
    primary_k : int
        主评分指标使用的 K 值（默认 5）

    Returns
    -------
    scored : list[dict]
        按主指标降序排列的评分结果
    optimal : dict
        最优权重信息
    """
    results = []
    for wg in weight_groups:
        wid = wg["weight_id"]
        result = score_weight_group(
            wid, wg["alpha"], wg["beta"], wg["gamma"],
            weight_recs, dataset_scores,
            ks=(1, 3, 5),
        )
        if result is not None and result.get("n_datasets", 0) > 0:
            results.append(result)

    if not results:
        logger.error("没有有效的评分结果")
        return [], {}

    primary_metric = f"AvgRealPerf@{primary_k}"

    results.sort(key=lambda x: x.get(primary_metric, 0), reverse=True)
    for rank, r in enumerate(results, 1):
        r["rank"] = rank

    best = results[0]
    optimal = {
        "primary_metric": primary_metric,
        "optimal_weight_id": best["weight_id"],
        "optimal_weights": {
            "alpha": best["alpha"],
            "beta": best["beta"],
            "gamma": best["gamma"],
        },
        "optimal_score": best.get(primary_metric, 0),
        "details": best,
    }

    return results, optimal


# ===================================================================
# 结果保存
# ===================================================================
def save_scoring_results(scored, optimal, phase4_dir):
    """保存评分结果到文件。"""
    os.makedirs(phase4_dir, exist_ok=True)

    weights_path = os.path.join(phase4_dir, "weight_scores.json")
    weights_output = {
        "scoring_date": datetime.now().isoformat()[:10],
        "primary_metric": optimal.get("primary_metric", "AvgRealPerf@5"),
        "total_weight_groups_scored": len(scored),
        "weight_scores": scored,
        "ranking": {
            "primary_metric": optimal.get("primary_metric", "AvgRealPerf@5"),
            "best_weight_id": optimal.get("optimal_weight_id", ""),
            "best_weights": optimal.get("optimal_weights", {}),
            "best_score": optimal.get("optimal_score", 0),
        },
    }
    save_json(weights_output, weights_path)
    logger.info("权重评分结果: %s", weights_path)

    optimal_path = os.path.join(phase4_dir, "optimal_weights.json")
    save_json(optimal, optimal_path)
    logger.info("最优权重: %s", optimal_path)
