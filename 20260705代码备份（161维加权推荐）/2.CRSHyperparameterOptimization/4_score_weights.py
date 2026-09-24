"""
4_score_weights.py — Phase 4 权重评分与最优选择

基于 Phase 2 的推荐列表和 Phase 3 的实际运行结果，对所有
(α, β, γ) 权重组合进行评分，确定最优权重组合。

评分指标:
  - AvgRealPerf@K: Top-K 推荐配置的实际归一化得分的均值（跨数据集平均）
  - BestRealPerf@K: Top-K 推荐配置的实际归一化得分的最大值（跨数据集平均）

用法:
    python 4_score_weights.py
    python 4_score_weights.py --config config/default.yaml

迁移说明：
  评分核心逻辑已迁移到 Utils/scoring.py，此文件保留展示层代码。
"""
import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.config_loader import load_config
from Utils.json_utils import save_json

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

logger = logging.getLogger(__name__)

# ===================================================================
# 转发：评分核心逻辑已迁移到 Utils/scoring.py
# ===================================================================
from Utils.scoring import (
    load_dataset_scores,
    load_baseline_scores,
    load_weight_recommendations,
    compute_baseline_summary,
    enrich_dataset_info,
    score_weight_group,
    score_all_weights,
    save_scoring_results,
)


# ===================================================================
# 控制台展示
# ===================================================================
def print_summary(scored, optimal, dataset_info, baseline_summary=None, random_summary=None):
    """打印评分结果摘要。"""
    primary = optimal.get("primary_metric", "AvgRealPerf@5")

    logger.info("")
    logger.info("=" * 70)
    logger.info("  Phase 4 权重评分结果")
    logger.info("=" * 70)
    logger.info("  数据集数: %d", len(dataset_info))
    logger.info("  评分权重数: %d", len(scored))
    logger.info("  主指标: %s", primary)
    logger.info("")

    # Top 10
    logger.info("  %s", "=" * 60)
    logger.info("  Top-10 最优权重 (按 %s 降序)", primary)
    logger.info("  %s", "=" * 60)
    logger.info("  %4s %-14s %5s %5s %5s %8s %8s %8s %8s %6s",
                "排名", "权重ID", "α", "β", "γ",
                "Avg@1", "Avg@3", "Avg@5",
                "Best@5", "数据集数")
    logger.info("  %s", "-" * 77)

    for r in scored[:10]:
        logger.info("  %4d %-14s %5.1f %5.1f %5.1f %8.4f %8.4f %8.4f %8.4f %6d",
                    r['rank'], r['weight_id'],
                    r['alpha'], r['beta'], r['gamma'],
                    r.get('AvgRealPerf@1', 0),
                    r.get('AvgRealPerf@3', 0),
                    r.get('AvgRealPerf@5', 0),
                    r.get('BestRealPerf@5', 0),
                    r.get('n_datasets', 0))

    logger.info("")
    logger.info("  %s", "=" * 60)
    logger.info("  最优权重")
    logger.info("  %s", "=" * 60)
    logger.info("  权重ID: %s", optimal['optimal_weight_id'])
    logger.info("  (α, β, γ) = (%.1f, %.1f, %.1f)",
                optimal['optimal_weights']['alpha'],
                optimal['optimal_weights']['beta'],
                optimal['optimal_weights']['gamma'])
    logger.info("  %s = %.6f", primary, optimal['optimal_score'])

    # 基准策略对比
    logger.info("")
    logger.info("  %s", "=" * 60)
    logger.info("  基准策略对比")
    logger.info("  %s", "=" * 60)

    baselines = {
        "纯 S_sim (1,0,0)": "W_100_000_000",
        "纯 S_config_quality (0,1,0)": "W_000_100_000",
        "纯 S_rank (0,0,1)": "W_000_000_100",
        "均衡 (0.33,0.33,0.34)": None,
    }

    scored_by_id = {r["weight_id"]: r for r in scored}
    for name, wid in baselines.items():
        if wid and wid in scored_by_id:
            r = scored_by_id[wid]
            logger.info("  %-22s %.6f (排名 %s)",
                        name, r.get(primary, 0), r.get('rank', '?'))
        elif wid is not None:
            logger.info("  %-22s (未找到权重ID: %s)", name, wid)
        else:
            closest = min(scored, key=lambda x:
                          (x["alpha"] - 0.33)**2 + (x["beta"] - 0.33)**2 + (x["gamma"] - 0.33)**2)
            logger.info("  %-22s %.6f (最接近: %s, (%.1f,%.1f,%.1f))",
                        name,
                        closest.get(primary, 0),
                        closest['weight_id'],
                        closest['alpha'], closest['beta'], closest['gamma'])

    logger.info("  最优 (%.1f,%.1f,%.1f)  %.6f  (第 1 名)",
                optimal['optimal_weights']['alpha'],
                optimal['optimal_weights']['beta'],
                optimal['optimal_weights']['gamma'],
                optimal['optimal_score'])

    # ── 基线算法性能对比 ──
    if baseline_summary:
        logger.info("")
        logger.info("  %s", "=" * 60)
        logger.info("  基线算法表现 (默认参数, 跨数据集平均)")
        logger.info("  %s", "=" * 60)
        logger.info("  %-22s %6s %10s %10s %8s %8s",
                    "基线算法", "数据集", "平均分", "标准差", "最低", "最高")
        logger.info("  %s", "-" * 70)
        best_bl = max(baseline_summary, key=lambda x: x["mean_score"]) if baseline_summary else None
        for bl in sorted(baseline_summary, key=lambda x: x["mean_score"], reverse=True):
            mark = " ★" if best_bl and bl["algo_name"] == best_bl["algo_name"] else ""
            logger.info("  %-22s %6d %10.6f %10.6f %8.4f %8.4f%s",
                        bl["algo_name"], bl["n_datasets"],
                        bl["mean_score"], bl["std_score"],
                        bl["min_score"], bl["max_score"], mark)

        if best_bl:
            logger.info("")
            logger.info("  最佳基线: %s (Avg=%.6f)", best_bl["algo_name"], best_bl["mean_score"])

            # 与 CRS 最优权重对比
            top1_score = optimal.get("details", {}).get("AvgRealPerf@1", 0)
            top5_score = optimal.get("optimal_score", 0)
            logger.info("  CRS Top-1: %.6f (vs 最佳基线 %.6f, 提升 %+.2f%%)",
                        top1_score, best_bl["mean_score"],
                        (top1_score / best_bl["mean_score"] - 1) * 100 if best_bl["mean_score"] > 0 else 0)
            logger.info("  CRS Top-5: %.6f (vs 最佳基线 %.6f, 提升 %+.2f%%)",
                        top5_score, best_bl["mean_score"],
                        (top5_score / best_bl["mean_score"] - 1) * 100 if best_bl["mean_score"] > 0 else 0)

    if random_summary:
        logger.info("")
        logger.info("  %s", "=" * 60)
        logger.info("  随机采样配置表现")
        logger.info("  %s", "=" * 60)
        all_rand_scores = []
        for rs in random_summary:
            all_rand_scores.extend([rs["mean_score"]])
        if all_rand_scores:
            rand_mean = float(np.mean(all_rand_scores))
            logger.info("  随机采样平均: %.6f (共 %d 组)", rand_mean, len(random_summary))
            logger.info("  随机采样最佳: %.6f", max(r["mean_score"] for r in random_summary))
            logger.info("  CRS 最优 Top-5: %.6f", optimal.get("optimal_score", 0))
            logger.info("  CRS vs 随机提升: %+.2f%%",
                        (optimal.get("optimal_score", 0) / rand_mean - 1) * 100 if rand_mean > 0 else 0)

    logger.info("")


# ===================================================================
# 统一对比表：Top-5 权重 + 基线算法 × 任务类型/数据规模
# ===================================================================
def print_master_comparison(scored, weight_recs, dataset_scores, dataset_info,
                             baseline_scores, random_scores):
    """打印统一对比表：Top-5 最优权重 + 基线算法 × 任务类型/数据规模。"""
    # ── 分组 ──
    task_map = {"classification": "分类", "regression": "回归"}
    size_map = {"small": "小(<1K)", "medium": "中(1K-10K)", "large": "大(≥10K)"}
    size_order = ["small", "medium", "large"]

    ds_by_task = {k: [] for k in task_map}
    ds_by_size = {k: [] for k in size_map}

    for ds_name, info in dataset_info.items():
        tt = info.get("task_type", "")
        if tt in ds_by_task and ds_name in dataset_scores:
            ds_by_task[tt].append(ds_name)
        sz = info.get("size_bucket", "")
        if sz in ds_by_size and ds_name in dataset_scores:
            ds_by_size[sz].append(ds_name)

    def _avg_for_weight(wid, ds_list):
        vals = []
        for d in ds_list:
            scores_map = dataset_scores.get(d, {})
            configs = weight_recs.get(wid, {}).get(d, [])
            if configs:
                vals.append(float(np.mean([scores_map.get(c, 0.0) for c in configs[:5]])))
        return float(np.mean(vals)) if vals else 0

    def _avg_for_baseline(bl_scores, ds_list):
        vals = [bl_scores.get(d, 0.0) for d in ds_list if d in bl_scores]
        return float(np.mean(vals)) if vals else 0

    rows = []
    top5 = scored[:5]

    for r in top5:
        wid = r["weight_id"]
        label = f"CRS #{r['rank']} ({r['alpha']:.1f},{r['beta']:.1f},{r['gamma']:.1f})"
        row = [label, r.get("AvgRealPerf@5", 0)]
        for tt_key in task_map:
            row.append(_avg_for_weight(wid, ds_by_task[tt_key]))
        for sz_key in size_order:
            row.append(_avg_for_weight(wid, ds_by_size[sz_key]))
        rows.append(row)

    rows.append(("__SEP__",))

    if baseline_scores:
        for bl_name in sorted(baseline_scores.keys()):
            bl_scores = baseline_scores[bl_name]
            bl_label = bl_name.replace("BASELINE_", "")
            all_vals = list(bl_scores.values())
            global_mean = float(np.mean(all_vals)) if all_vals else 0
            row = [bl_label, global_mean]
            for tt_key in task_map:
                row.append(_avg_for_baseline(bl_scores, ds_by_task[tt_key]))
            for sz_key in size_order:
                row.append(_avg_for_baseline(bl_scores, ds_by_size[sz_key]))
            rows.append(row)

    if random_scores:
        all_rand = []
        for ds_map in random_scores.values():
            all_rand.extend(ds_map.values())
        if all_rand:
            rand_mean = float(np.mean(all_rand))
            row = ["随机采样平均", rand_mean]
            for tt_key in task_map:
                vals_rand = []
                for d in ds_by_task[tt_key]:
                    for ds_map in random_scores.values():
                        if d in ds_map:
                            vals_rand.append(ds_map[d])
                row.append(float(np.mean(vals_rand)) if vals_rand else 0)
            for sz_key in size_order:
                vals_rand = []
                for d in ds_by_size[sz_key]:
                    for ds_map in random_scores.values():
                        if d in ds_map:
                            vals_rand.append(ds_map[d])
                row.append(float(np.mean(vals_rand)) if vals_rand else 0)
            rows.append(row)

    logger.info("")
    logger.info("  %s", "=" * 105)
    logger.info("  CRS 推荐 vs 基线算法 — 全面对比 (AvgRealPerf@5)")
    logger.info("  %s", "=" * 105)

    col_labels = ["方法", "全局"]
    for tt_key, tt_label in task_map.items():
        col_labels.append(f"{tt_label}({len(ds_by_task[tt_key])})")
    for sz_key in size_order:
        col_labels.append(f"{size_map[sz_key]}({len(ds_by_size[sz_key])})")

    hdr = "  %-30s" % col_labels[0]
    for cl in col_labels[1:]:
        hdr += f"  %12s" % cl
    logger.info(hdr)
    logger.info("  %s", "-" * len(hdr))

    for row in rows:
        if len(row) == 1 and row[0] == "__SEP__":
            logger.info("  %s", "-" * len(hdr))
            continue
        line = "  %-30s" % row[0]
        for v in row[1:]:
            if isinstance(v, str):
                line += f"  %12s" % v
            else:
                line += f"  %12.6f" % v
        logger.info(line)

    logger.info("  %s", "-" * len(hdr))
    logger.info("  * 全局 = 跨全部数据集平均; 括号内为数据集数量")
    logger.info("  * CRS Top-5 权重均来自最优权重排序")
    logger.info("  * 基线算法使用默认参数")
    logger.info("")


# ===================================================================
# 相关性分析：S_sim / S_config_quality / S_rank / CRS_Score vs 实际性能
# ===================================================================
def compute_component_correlations(phase2_dir, phase3_dir):
    """计算 S_sim、S_config_quality、S_rank、CRS_Score 与迁移增益之间的相关性。

    根据 CRS V4 设计文档 §1.2，应使用"迁移增益"而非"绝对性能"做相关性分析：
      - 正确: correlation(sim, transfer_gain = actual_score - baseline_score)
      - 错误: correlation(sim, actual_score)  ← 绝对得分被数据集难度主导

    对 Phase 2 推荐的每条 (数据集, 配置) 条目，提取其各分量得分
    (s_sim, s_config_quality, s_rank, crs_score)，与 Phase 3 评估的实际性能
    减去基线难度分数后的迁移增益进行 Pearson / Spearman 相关性分析。

    Returns
    -------
    dict
        包含全局相关性、按权重组细分、按数据集细分的结果。
    """
    # 1. 加载 Phase 3 评估结果
    dataset_scores, _ = load_dataset_scores(phase3_dir)
    if not dataset_scores:
        logger.warning("[相关性] Phase 3 评估数据为空，跳过相关性分析")
        return {}

    # 1b. 加载基线得分，计算每个数据集的难度分数（baseline = 各基线算法的平均性能）
    # 用于计算迁移增益：transfer_gain = actual_score - baseline_score
    # 见 CRS V4 设计文档 §1.2：应使用"迁移效果"而非"绝对性能"做相关性分析
    baseline_scores, _ = load_baseline_scores(phase3_dir)
    ds_baseline = {}
    for bl_name, ds_map in baseline_scores.items():
        for ds_name, score in ds_map.items():
            ds_baseline.setdefault(ds_name, []).append(score)
    ds_baseline_mean = {ds: float(np.mean(scores)) for ds, scores in ds_baseline.items() if scores}
    if not ds_baseline_mean:
        logger.warning("[相关性] 无基线数据，无法计算迁移增益，跳过相关性分析")
        return {}

    # 2. 遍历 Phase 2 推荐文件，收集配对数据
    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    if not rec_files:
        logger.warning("[相关性] Phase 2 推荐文件为空，跳过相关性分析")
        return {}

    # all_pairs: 所有推荐条目（含跨权重组重复，用于 CRS_Score 分析）
    # dedup_pairs: 按 (dataset, config_id) 去重（用于 s_sim/s_config_quality/s_rank 分析）
    all_pairs = []
    dedup_pairs = {}

    for rf in rec_files:
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        scores_map = dataset_scores.get(ds_name, {})
        if not scores_map:
            continue

        weights_dict = data.get("recommendation", {}).get("weights", {})
        for weight_id, w_info in weights_dict.items():
            top_5 = w_info.get("top_5", [])
            for item in top_5:
                config_id = item["config_id"]
                actual = scores_map.get(config_id)
                if actual is None:
                    continue

                # 基线难度分：该数据集的各基线算法平均性能
                baseline_val = ds_baseline_mean.get(ds_name)
                if baseline_val is None:
                    continue  # 无基线则无法计算迁移增益，跳过

                pair = {
                    "s_sim": item["s_sim"],
                    "s_config_quality": item["s_config_quality"],
                    "s_rank": item["s_rank"],
                    "crs_score": item.get("crs_score", 0.0),
                    "actual_score": actual,
                    "transfer_gain": actual - baseline_val,
                    "weight_id": weight_id,
                    "dataset": ds_name,
                }
                all_pairs.append(pair)
                key = (ds_name, config_id)
                if key not in dedup_pairs:
                    dedup_pairs[key] = pair

    if not all_pairs:
        logger.warning("[相关性] 无匹配的推荐-评估对，跳过")
        return {}

    # ── 3. 全局相关性（所有数据点） ──
    def _corr(name, x, y):
        r_p, p_p = pearsonr(x, y)
        r_s, p_s = spearmanr(x, y)
        return {
            "component": name, "n": int(len(x)),
            "pearson_r": round(float(r_p), 6),
            "pearson_p": float(f"{p_p:.2e}") if p_p < 0.001 else round(float(p_p), 4),
            "spearman_r": round(float(r_s), 6),
            "spearman_p": float(f"{p_s:.2e}") if p_s < 0.001 else round(float(p_s), 4),
        }

    arr = np.array
    global_results = {}
    dedup_list = list(dedup_pairs.values())

    # 各分量使用去重数据（同一 dataset+config 的分量相同）
    components = {
        "S_sim": arr([p["s_sim"] for p in dedup_list]),
        "S_config_quality": arr([p["s_config_quality"] for p in dedup_list]),
        "S_rank": arr([p["s_rank"] for p in dedup_list]),
    }
    actual_dedup = arr([p["transfer_gain"] for p in dedup_list])
    for comp_name, comp_arr in components.items():
        global_results[comp_name] = _corr(comp_name, comp_arr, actual_dedup)

    # CRS_Score 使用全量数据（不同权重组 => 不同 crs_score）
    crs_all = arr([p["crs_score"] for p in all_pairs])
    actual_all = arr([p["transfer_gain"] for p in all_pairs])
    global_results["CRS_Score"] = _corr("CRS_Score", crs_all, actual_all)

    # ── 4. 按权重组统计 CRS_Score 相关性 ──
    by_weight = {}
    weight_groups = set(p["weight_id"] for p in all_pairs)
    for wid in sorted(weight_groups):
        wp = [p for p in all_pairs if p["weight_id"] == wid]
        if len(wp) < 10:
            continue
        x = arr([p["crs_score"] for p in wp])
        y = arr([p["transfer_gain"] for p in wp])
        try:
            r_p, p_p = pearsonr(x, y)
            r_s, p_s = spearmanr(x, y)
            by_weight[wid] = {
                "n": len(wp),
                "pearson_r": round(float(r_p), 6),
                "spearman_r": round(float(r_s), 6),
                "pearson_p": float(f"{p_p:.2e}") if p_p < 0.001 else round(float(p_p), 4),
            }
        except Exception:
            continue

    # ── 5. 按数据集统计各分量相关性 ──
    by_dataset = {}
    ds_names = set(p["dataset"] for p in dedup_list)
    for ds in sorted(ds_names):
        dp = [p for p in dedup_list if p["dataset"] == ds]
        if len(dp) < 5:
            continue
        y = arr([p["transfer_gain"] for p in dp])
        ds_corr = {}
        key_map = {"S_sim": "s_sim", "S_config_quality": "s_config_quality", "S_rank": "s_rank"}
        for comp_name in ["S_sim", "S_config_quality", "S_rank"]:
            x = arr([p[key_map[comp_name]] for p in dp])
            try:
                r_p, _ = pearsonr(x, y)
                r_s, _ = spearmanr(x, y)
                ds_corr[comp_name] = {
                    "pearson_r": round(float(r_p), 4),
                    "spearman_r": round(float(r_s), 4),
                }
            except Exception:
                ds_corr[comp_name] = {"pearson_r": 0, "spearman_r": 0}
        by_dataset[ds] = ds_corr

    return {
        "global": global_results,
        "by_weight": by_weight,
        "by_dataset": by_dataset,
        "n_total_pairs": len(all_pairs),
        "n_dedup_pairs": len(dedup_list),
    }


def print_correlation_results(corr_results):
    """打印相关性分析结果。"""
    if not corr_results or "global" not in corr_results:
        return

    logger.info("")
    logger.info("=" * 70)
    logger.info("  分量得分 vs 迁移增益 — 相关性分析")
    logger.info("=" * 70)
    logger.info("  数据点数: 合计 %d (去重 %d)",
                corr_results["n_total_pairs"], corr_results["n_dedup_pairs"])
    logger.info("")

    # ── 全局 Pearson / Spearman ──
    logger.info("  %s", "-" * 65)
    logger.info("  全局相关性 (跨全部数据集)")
    logger.info("  %s", "-" * 65)
    logger.info("  %-16s %8s %10s %10s %10s %10s",
                "分量", "N", "Pearson r", "p值", "Spearman ρ", "p值")
    logger.info("  %s", "-" * 65)
    for comp_name in ["S_sim", "S_config_quality", "S_rank", "CRS_Score"]:
        g = corr_results["global"].get(comp_name, {})
        logger.info("  %-16s %8d %10.6f %10s %10.6f %10s",
                    comp_name, g.get("n", 0), g.get("pearson_r", 0),
                    g.get("pearson_p", "-"), g.get("spearman_r", 0),
                    g.get("spearman_p", "-"))
    logger.info("  %s", "-" * 65)

    # ── 按权重组 CRS_Score 相关性 Top/Bottom ──
    by_weight = corr_results.get("by_weight", {})
    if by_weight:
        logger.info("")
        logger.info("  %s", "-" * 65)
        logger.info("  按权重组 — CRS_Score Pearson 相关性 Top-10")
        logger.info("  %s", "-" * 65)
        logger.info("  %-16s %8s %10s %10s %10s",
                    "权重组", "N", "Pearson r", "p值", "Spearman ρ")
        logger.info("  %s", "-" * 65)

        sorted_w = sorted(by_weight.items(), key=lambda x: abs(x[1]["pearson_r"]), reverse=True)
        for wid, wc in sorted_w[:10]:
            logger.info("  %-16s %8d %10.6f %10s %10.6f",
                        wid, wc["n"], wc["pearson_r"],
                        wc.get("pearson_p", "-"), wc["spearman_r"])

        # Bottom-5 (负相关最强)
        logger.info("  %s", "-" * 65)
        logger.info("  按权重组 — CRS_Score 负相关最强 Bottom-5")
        logger.info("  %s", "-" * 65)
        logger.info("  %-16s %8s %10s %10s %10s",
                    "权重组", "N", "Pearson r", "p值", "Spearman ρ")
        logger.info("  %s", "-" * 65)
        sorted_w_asc = sorted(by_weight.items(), key=lambda x: x[1]["pearson_r"])
        for wid, wc in sorted_w_asc[:5]:
            logger.info("  %-16s %8d %10.6f %10s %10.6f",
                        wid, wc["n"], wc["pearson_r"],
                        wc.get("pearson_p", "-"), wc["spearman_r"])

    # ── 按数据集相关性分布摘要 ──
    by_dataset = corr_results.get("by_dataset", {})
    if by_dataset:
        logger.info("")
        logger.info("  %s", "-" * 65)
        logger.info("  按数据集 S_sim 相关性分布 (共 %d 个数据集)", len(by_dataset))
        logger.info("  %s", "-" * 65)
        pearson_vals = [v["S_sim"]["pearson_r"] for v in by_dataset.values()]
        spearman_vals = [v["S_sim"]["spearman_r"] for v in by_dataset.values()]
        if pearson_vals:
            logger.info("  Pearson r: 均值=%.4f  中位数=%.4f  标准差=%.4f",
                        float(np.mean(pearson_vals)), float(np.median(pearson_vals)),
                        float(np.std(pearson_vals)))
            pos = sum(1 for v in pearson_vals if v > 0)
            logger.info("  正相关: %d/%d (%.1f%%)  负相关: %d/%d (%.1f%%)",
                        pos, len(pearson_vals), pos / len(pearson_vals) * 100,
                        len(pearson_vals) - pos, len(pearson_vals),
                        (len(pearson_vals) - pos) / len(pearson_vals) * 100)
        if spearman_vals:
            logger.info("  Spearman ρ: 均值=%.4f  中位数=%.4f  标准差=%.4f",
                        float(np.mean(spearman_vals)), float(np.median(spearman_vals)),
                        float(np.std(spearman_vals)))
        logger.info("")

    # ── 简要解读 ──
    logger.info("  %s", "=" * 65)
    logger.info("  解读")
    logger.info("  %s", "=" * 65)
    s_sim_r = corr_results["global"].get("S_sim", {}).get("pearson_r", 0)
    s_config_quality_r = corr_results["global"].get("S_config_quality", {}).get("pearson_r", 0)
    s_rank_r = corr_results["global"].get("S_rank", {}).get("pearson_r", 0)
    crs_r = corr_results["global"].get("CRS_Score", {}).get("pearson_r", 0)
    logger.info("  • S_sim (元特征相似度) 与迁移增益的 Pearson r = %.4f — %s",
                s_sim_r,
                "正相关，相似度高能带来正向迁移" if s_sim_r > 0 else "弱/负相关，相似度无法预测迁移效果")
    logger.info("  • S_config_quality (配置质量) 与迁移增益的 Pearson r = %.4f — %s",
                s_config_quality_r,
                "正相关，历史高质量配置能正向迁移" if s_config_quality_r > 0 else "弱/负相关")
    logger.info("  • S_rank (排名得分)     与迁移增益的 Pearson r = %.4f — %s",
                s_rank_r,
                "正相关，源端排名能预测迁移增益" if s_rank_r > 0 else "弱/负相关")
    logger.info("  • CRS_Score (综合得分)  与迁移增益的 Pearson r = %.4f — %s",
                crs_r,
                f"α+β+γ 加权融合 {'有效提升' if abs(crs_r) > max(abs(s_sim_r), abs(s_config_quality_r), abs(s_rank_r)) else '未明显优于' if abs(crs_r) > 0.01 else '无'}迁移增益预测力")
    logger.info("")


# ===================================================================
# 日志初始化
# ===================================================================
def _setup_logging(config):
    """配置根日志记录器：写入带时间戳的日志文件 + console。"""
    log_dir = config.get("paths", {}).get("log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"phase4_{timestamp}.log")

    root = logging.getLogger()
    if root.handlers:
        return

    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)

    logger.info("日志文件: %s", log_path)


# ===================================================================
# Phase 2 推荐配置统计与分析
# ===================================================================
def analyze_phase2_recommendations(phase2_dir):
    """对 Phase 2 推荐列表进行统计分析。

    统计内容:
      - 推荐配置总数（含跨权重组重复）
      - 去重后唯一配置数
      - s_sim / s_config_quality / crs_score 的分布范围（去重后）
    """
    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    logger.info("")
    logger.info("=" * 70)
    logger.info("  Phase 2 推荐配置统计分析")
    logger.info("=" * 70)
    logger.info("  数据集数: %d", len(rec_files))

    # 收集所有条目（含重复）
    all_entries = []
    # 按 (dataset, config_id) 去重
    dedup_map = {}
    # 记录每个 weight 组的推荐
    weight_group_configs = defaultdict(set)

    for rf in rec_files:
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        weights_dict = data.get("recommendation", {}).get("weights", {})

        for weight_id, w_info in weights_dict.items():
            top_5 = w_info.get("top_5", [])
            for item in top_5:
                config_id = item["config_id"]
                s_sim = item.get("s_sim", 0.0)
                s_config_quality = item.get("s_config_quality", 0.0)
                crs_score = item.get("crs_score", 0.0)

                entry = {
                    "dataset": ds_name,
                    "config_id": config_id,
                    "weight_id": weight_id,
                    "s_sim": s_sim,
                    "s_config_quality": s_config_quality,
                    "crs_score": crs_score,
                }
                all_entries.append(entry)
                weight_group_configs[weight_id].add(config_id)

                key = (ds_name, config_id)
                if key not in dedup_map:
                    dedup_map[key] = entry

    total_recs = len(all_entries)
    total_weight_groups = len(weight_group_configs)
    n_datasets = len(rec_files)
    dedup_list = list(dedup_map.values())
    n_unique = len(dedup_list)

    logger.info("  权重组数: %d", total_weight_groups)
    logger.info("")
    logger.info("  %s", "-" * 50)
    logger.info("  推荐配置数量统计")
    logger.info("  %s", "-" * 50)
    logger.info("  推荐总数（含跨权重组重复）: %d", total_recs)
    logger.info("  推荐总数（不含 baseline） : %d", total_recs)
    logger.info("  去重后唯一配置数         : %d", n_unique)
    logger.info("  每个数据集平均推荐配置数 : %.1f", total_recs / n_datasets if n_datasets else 0)
    logger.info("")

    # ── s_sim 分布（去重后） ──
    s_sim_vals = np.array([e["s_sim"] for e in dedup_list])
    logger.info("  %s", "-" * 50)
    logger.info("  s_sim 分布范围（去重后）")
    logger.info("  %s", "-" * 50)
    logger.info("  Min    = %.6f", float(s_sim_vals.min()))
    logger.info("  Max    = %.6f", float(s_sim_vals.max()))
    logger.info("  Mean   = %.6f", float(s_sim_vals.mean()))
    logger.info("  Median = %.6f", float(np.median(s_sim_vals)))
    logger.info("  Std    = %.6f", float(s_sim_vals.std()))
    logger.info("  P25    = %.6f", float(np.percentile(s_sim_vals, 25)))
    logger.info("  P75    = %.6f", float(np.percentile(s_sim_vals, 75)))
    logger.info("")

    # ── s_config_quality 分布（去重后） ──
    scq_vals = np.array([e["s_config_quality"] for e in dedup_list])
    logger.info("  %s", "-" * 50)
    logger.info("  s_config_quality 分布范围（去重后）")
    logger.info("  %s", "-" * 50)
    logger.info("  Min    = %.6f", float(scq_vals.min()))
    logger.info("  Max    = %.6f", float(scq_vals.max()))
    logger.info("  Mean   = %.6f", float(scq_vals.mean()))
    logger.info("  Median = %.6f", float(np.median(scq_vals)))
    logger.info("  Std    = %.6f", float(scq_vals.std()))
    logger.info("  P25    = %.6f", float(np.percentile(scq_vals, 25)))
    logger.info("  P75    = %.6f", float(np.percentile(scq_vals, 75)))
    logger.info("")

    # ── crs_score 分布（去重后） ──
    crs_vals = np.array([e["crs_score"] for e in dedup_list])
    logger.info("  %s", "-" * 50)
    logger.info("  crs_score 分布范围（去重后）")
    logger.info("  %s", "-" * 50)
    logger.info("  Min    = %.6f", float(crs_vals.min()))
    logger.info("  Max    = %.6f", float(crs_vals.max()))
    logger.info("  Mean   = %.6f", float(crs_vals.mean()))
    logger.info("  Median = %.6f", float(np.median(crs_vals)))
    logger.info("  Std    = %.6f", float(crs_vals.std()))
    logger.info("  P25    = %.6f", float(np.percentile(crs_vals, 25)))
    logger.info("  P75    = %.6f", float(np.percentile(crs_vals, 75)))
    logger.info("")

    # ── 汇总 ──
    logger.info("  %s", "=" * 50)
    logger.info("  汇总")
    logger.info("  %s", "=" * 50)
    logger.info("  目标数据集数            : %d", n_datasets)
    logger.info("  权重组数                : %d", total_weight_groups)
    logger.info("  推荐配置总数（含重复）  : %d", total_recs)
    logger.info("  推荐配置总数（去重后）  : %d", n_unique)
    logger.info("  s_sim 范围              : [%.4f, %.4f]",
                float(s_sim_vals.min()), float(s_sim_vals.max()))
    logger.info("  s_config_quality 范围   : [%.4f, %.4f]",
                float(scq_vals.min()), float(scq_vals.max()))
    logger.info("  crs_score 范围          : [%.4f, %.4f]",
                float(crs_vals.min()), float(crs_vals.max()))
    logger.info("")

    return {
        "n_datasets": n_datasets,
        "n_weight_groups": total_weight_groups,
        "n_total_recommendations": total_recs,
        "n_unique_configs": n_unique,
        "s_sim": {"min": float(s_sim_vals.min()), "max": float(s_sim_vals.max()),
                  "mean": float(s_sim_vals.mean()), "median": float(np.median(s_sim_vals)),
                  "std": float(s_sim_vals.std())},
        "s_config_quality": {"min": float(scq_vals.min()), "max": float(scq_vals.max()),
                             "mean": float(scq_vals.mean()), "median": float(np.median(scq_vals)),
                             "std": float(scq_vals.std())},
        "crs_score": {"min": float(crs_vals.min()), "max": float(crs_vals.max()),
                      "mean": float(crs_vals.mean()), "median": float(np.median(crs_vals)),
                      "std": float(crs_vals.std())},
    }


# ===================================================================
# 主流程
# ===================================================================
def main(config=None):
    if config is None:
        parser = argparse.ArgumentParser(description="Phase 4 权重评分与最优选择")
        parser.add_argument("--config", default=None)
        args = parser.parse_args()
        config = load_config(args.config)

    _setup_logging(config)

    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    phase4_dir = config["paths"]["phase4_dir"]
    weight_groups_path = config["paths"]["weight_groups"]
    primary_metric = config.get("scoring", {}).get("primary_metric", "AvgRealPerf@5")
    primary_k = int(primary_metric.split("@")[-1]) if "@" in primary_metric else 5

    os.makedirs(phase4_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  Phase 4: 权重评分与最优选择")
    logger.info("=" * 70)

    # 1. 加载权重组
    if not os.path.exists(weight_groups_path):
        logger.error("权重配置文件不存在: %s", weight_groups_path)
        return False
    with open(weight_groups_path, "r", encoding="utf-8") as f:
        weight_groups = json.load(f)
    logger.info("  权重组数: %d", len(weight_groups))

    # 2. Phase 2 推荐配置统计
    analyze_phase2_recommendations(phase2_dir)

    # 3. 加载 Phase 2 推荐列表
    weight_recs = load_weight_recommendations(phase2_dir, weight_groups)

    # 3. 加载 Phase 3 评估结果
    dataset_scores, dataset_info = load_dataset_scores(phase3_dir)

    # 4. 丰富 dataset_info（添加 size_bucket、n_samples）
    dataset_info = enrich_dataset_info(dataset_info, config)

    # 5. 加载基线算法得分
    baseline_scores, random_scores = load_baseline_scores(phase3_dir)
    baseline_summary, random_summary = compute_baseline_summary(
        baseline_scores, random_scores, dataset_scores
    )

    # 6. 评分
    logger.info("  正在对 %d 组权重评分...", len(weight_groups))
    scored, optimal = score_all_weights(
        weight_groups, weight_recs, dataset_scores, primary_k=primary_k,
    )
    logger.info("  完成！有效结果: %d 组权重", len(scored))

    # 7. 保存
    save_scoring_results(scored, optimal, phase4_dir)

    # 8. 打印摘要
    print_summary(scored, optimal, dataset_info, baseline_summary, random_summary)

    # 9. 打印统一对比表
    print_master_comparison(scored, weight_recs, dataset_scores, dataset_info,
                             baseline_scores, random_scores)

    # 10. 相关性分析：S_sim / S_config_quality / S_rank / CRS_Score vs 迁移增益
    logger.info("  正在进行 sim/norm/rank 与迁移增益的相关性分析...")
    corr_results = compute_component_correlations(phase2_dir, phase3_dir)
    print_correlation_results(corr_results)

    logger.info("  Phase 4 完成！")
    return True


if __name__ == "__main__":
    main()
