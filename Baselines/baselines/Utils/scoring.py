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
def load_recommended_configs(phase2_dir):
    """加载 Phase 2 推荐配置列表（两阶段架构下只有一组推荐）。

    Returns
    -------
    recs_by_dataset : dict
        {dataset_name: [config_id, ...]}  按推荐 rank 有序
    config_details : dict
        {config_id: {algorithm_type, hyperparams, ...}}
    """
    recs_by_dataset = {}
    config_details = {}

    if not os.path.isdir(phase2_dir):
        logger.error("Phase 2 目录不存在: %s", phase2_dir)
        return recs_by_dataset, config_details

    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    logger.info("加载 %d 个 Phase 2 推荐文件...", len(rec_files))

    for rf in rec_files:
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        rec = data.get("recommendation", {})

        # 从 recommended_configs 读取有序推荐列表
        config_list = rec.get("recommended_configs", [])
        recs_by_dataset[ds_name] = [item["config_id"] for item in config_list]

        # 从 config_details 读取配置详情
        details = rec.get("config_details", {})
        config_details.update(details)

    return recs_by_dataset, config_details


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
def score_recommendations(recs_by_dataset, dataset_scores, primary_k=5):
    """对 CRS 推荐列表计算评分指标（两阶段架构下仅一组推荐）。

    Parameters
    ----------
    recs_by_dataset : dict
        load_recommended_configs() 返回的 {dataset: [config_id, ...]}
    dataset_scores : dict
        load_dataset_scores() 的返回值
    primary_k : int
        主评分指标使用的 K 值（默认 5）

    Returns
    -------
    scored : list[dict]
        仅含一个评分结果的列表（保持与旧版兼容）
    optimal : dict
        评分结果摘要
    """
    ks = (1, 3, 5)
    results = {k: {"avg": [], "best": []} for k in ks}

    for ds_name, config_ids in recs_by_dataset.items():
        scores_map = dataset_scores.get(ds_name, {})
        if not scores_map:
            continue

        for k in ks:
            top_k = config_ids[:k]
            valid = [scores_map.get(cid, 0.0) for cid in top_k]
            if valid:
                results[k]["avg"].append(float(np.mean(valid)))
                results[k]["best"].append(float(np.max(valid)))

    entry = {}
    n_datasets = 0
    for k in ks:
        avg_vals = results[k]["avg"]
        best_vals = results[k]["best"]
        if avg_vals:
            entry[f"AvgRealPerf@{k}"] = round(float(np.mean(avg_vals)), 6)
            entry[f"BestRealPerf@{k}"] = round(float(np.mean(best_vals)), 6)
            n_datasets = max(n_datasets, len(avg_vals))
        else:
            entry[f"AvgRealPerf@{k}"] = 0.0
            entry[f"BestRealPerf@{k}"] = 0.0

    entry["n_datasets"] = n_datasets
    entry["rank"] = 1

    primary_metric = f"AvgRealPerf@{primary_k}"

    scored = [entry]
    optimal = {
        "primary_metric": primary_metric,
        "optimal_score": entry.get(primary_metric, 0),
        "details": entry,
    }

    return scored, optimal


# ===================================================================
# 结果保存
# ===================================================================
def save_scoring_results(scored, optimal, phase4_dir):
    """保存评分结果到文件。"""
    os.makedirs(phase4_dir, exist_ok=True)

    scores_path = os.path.join(phase4_dir, "crs_scores.json")
    scores_output = {
        "scoring_date": datetime.now().isoformat()[:10],
        "primary_metric": optimal.get("primary_metric", "AvgRealPerf@5"),
        "scores": scored,
        "optimal": optimal,
    }
    save_json(scores_output, scores_path)
    logger.info("CRS 评分结果: %s", scores_path)
