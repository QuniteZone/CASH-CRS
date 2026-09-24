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
    load_recommended_configs,
    compute_baseline_summary,
    enrich_dataset_info,
    score_recommendations,
    save_scoring_results,
)


# ===================================================================
# 控制台展示
# ===================================================================
def print_summary(scored, optimal, dataset_info, baseline_summary=None, random_summary=None):
    """打印评分结果摘要。"""
    primary = optimal.get("primary_metric", "AvgRealPerf@5")
    entry = scored[0] if scored else {}

    logger.info("")
    logger.info("=" * 70)
    logger.info("  Phase 4 — CRS 推荐评分结果")
    logger.info("=" * 70)
    logger.info("  数据集数: %d", len(dataset_info))
    logger.info("  主指标: %s", primary)
    logger.info("")

    # CRS 评分指标
    logger.info("  %s", "=" * 60)
    logger.info("  CRS 推荐性能 (两阶段架构)")
    logger.info("  %s", "=" * 60)
    logger.info("  AvgRealPerf@1 = %.6f", entry.get("AvgRealPerf@1", 0))
    logger.info("  AvgRealPerf@3 = %.6f", entry.get("AvgRealPerf@3", 0))
    logger.info("  AvgRealPerf@5 = %.6f", entry.get("AvgRealPerf@5", 0))
    logger.info("  BestRealPerf@5 = %.6f", entry.get("BestRealPerf@5", 0))
    logger.info("  数据集数: %d", entry.get("n_datasets", 0))
    logger.info("")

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
# 统一对比表：CRS 推荐 + 基线算法 × 任务类型/数据规模
# ===================================================================
def print_master_comparison(scored, recs_by_dataset, dataset_scores, dataset_info,
                             baseline_scores, random_scores):
    """打印统一对比表：CRS 推荐 + 基线算法 × 任务类型/数据规模。"""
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

    def _avg_crs(ds_list):
        vals = []
        for d in ds_list:
            scores_map = dataset_scores.get(d, {})
            configs = recs_by_dataset.get(d, [])
            if configs:
                vals.append(float(np.mean([scores_map.get(c, 0.0) for c in configs[:5]])))
        return float(np.mean(vals)) if vals else 0

    def _avg_for_baseline(bl_scores, ds_list):
        vals = [bl_scores.get(d, 0.0) for d in ds_list if d in bl_scores]
        return float(np.mean(vals)) if vals else 0

    rows = []
    entry = scored[0] if scored else {}

    crs_label = "CRS 推荐"
    row = [crs_label, entry.get("AvgRealPerf@5", 0)]
    for tt_key in task_map:
        row.append(_avg_crs(ds_by_task[tt_key]))
    for sz_key in size_order:
        row.append(_avg_crs(ds_by_size[sz_key]))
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
# 相关性分析：S_sim / S_config_quality / S_rank / CRS_Score vs 得分增益
# ===================================================================
def compute_component_correlations(phase2_dir, phase3_dir):
    """计算 S_sim、S_config_quality、S_rank、CRS_Score 与 score_gain 之间的相关性。

    score_gain = avg_score（该配置的实际评估得分） - best_baseline_score（最佳基线得分）
    使用"得分增益"而非"绝对性能"做相关性分析，消除数据集难度差异的影响。

    对 Phase 2 推荐的每条 (数据集, 配置) 条目，提取其各分量得分
    (s_sim, s_config_quality, s_rank, crs_score)，与 Phase 3 评估的 score_gain
    进行 Pearson / Spearman 相关性分析。

    Returns
    -------
    dict
        包含全局相关性、按数据集细分的结果。
    """
    # 1. 加载 Phase 3 评估结果
    dataset_scores, _ = load_dataset_scores(phase3_dir)
    if not dataset_scores:
        logger.warning("[相关性] Phase 3 评估数据为空，跳过相关性分析")
        return {}

    # 1b. 加载基线得分，计算每个数据集的最佳基线得分
    # 用于计算得分增益：score_gain = avg_score - best_baseline_score
    baseline_scores, _ = load_baseline_scores(phase3_dir)
    ds_best_baseline = {}
    for bl_name, ds_map in baseline_scores.items():
        for ds_name, score in ds_map.items():
            ds_best_baseline[ds_name] = max(score, ds_best_baseline.get(ds_name, float("-inf")))
    if not ds_best_baseline:
        logger.warning("[相关性] 无基线数据，无法计算得分增益，跳过相关性分析")
        return {}

    # 2. 遍历 Phase 2 推荐文件，收集配对数据
    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    if not rec_files:
        logger.warning("[相关性] Phase 2 推荐文件为空，跳过相关性分析")
        return {}

    # 收集所有推荐条目的分量与得分增益
    pairs = []

    for rf in rec_files:
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        scores_map = dataset_scores.get(ds_name, {})
        if not scores_map:
            continue

        rec_configs = data.get("recommendation", {}).get("recommended_configs", [])
        if not rec_configs:
            # 兼容旧格式
            logger.warning("[相关性] %s 无 recommended_configs，跳过", ds_name)
            continue

        # 最佳基线得分（该数据集上表现最好的基线算法）
        best_baseline_val = ds_best_baseline.get(ds_name)
        if best_baseline_val is None or best_baseline_val == float("-inf"):
            continue

        for item in rec_configs:
            config_id = item["config_id"]
            actual = scores_map.get(config_id)
            if actual is None:
                continue

            pairs.append({
                "s_sim": item["s_sim"],
                "s_config_quality": item["s_config_quality"],
                "s_rank": item["s_rank"],
                "crs_score": item.get("crs_score", 0.0),
                "actual_score": actual,
                "score_gain": actual - best_baseline_val,
                "dataset": ds_name,
            })

    if not pairs:
        logger.warning("[相关性] 无匹配的推荐-评估对，跳过")
        return {}

    # ── 3. 全局相关性（跨全部数据点） ──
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

    # 各分量相关性分析（使用所有推荐条目）
    components = {
        "S_sim": arr([p["s_sim"] for p in pairs]),
        "S_config_quality": arr([p["s_config_quality"] for p in pairs]),
        "S_rank": arr([p["s_rank"] for p in pairs]),
        "CRS_Score": arr([p["crs_score"] for p in pairs]),
    }
    gains = arr([p["score_gain"] for p in pairs])

    for comp_name, comp_arr in components.items():
        global_results[comp_name] = _corr(comp_name, comp_arr, gains)

    # ── 4. 按数据集统计各分量相关性 ──
    by_dataset = {}
    ds_names = set(p["dataset"] for p in pairs)
    for ds in sorted(ds_names):
        dp = [p for p in pairs if p["dataset"] == ds]
        if len(dp) < 5:
            continue
        y = arr([p["score_gain"] for p in dp])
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
        "by_dataset": by_dataset,
        "n_pairs": len(pairs),
    }


def print_correlation_results(corr_results):
    """打印相关性分析结果。"""
    if not corr_results or "global" not in corr_results:
        return

    logger.info("")
    logger.info("=" * 70)
    logger.info("  分量得分 vs 得分增益 — 相关性分析")
    logger.info("=" * 70)
    logger.info("  数据点数: %d", corr_results["n_pairs"])
    logger.info("  score_gain = avg_score - best_baseline_score")
    logger.info("")

    # ── 全局 Pearson / Spearman ──
    logger.info("  %s", "-" * 65)
    logger.info("  全局相关性 (跨全部数据集)")
    logger.info("  %s", "-" * 65)
    logger.info("  %-18s %8s %10s %10s %10s %10s",
                "分量", "N", "Pearson r", "p值", "Spearman ρ", "p值")
    logger.info("  %s", "-" * 65)
    for comp_name in ["S_sim", "S_config_quality", "S_rank", "CRS_Score"]:
        g = corr_results["global"].get(comp_name, {})
        logger.info("  %-18s %8d %10.6f %10s %10.6f %10s",
                    comp_name, g.get("n", 0), g.get("pearson_r", 0),
                    g.get("pearson_p", "-"), g.get("spearman_r", 0),
                    g.get("spearman_p", "-"))
    logger.info("  %s", "-" * 65)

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
    logger.info("  • S_sim (元特征相似度) 与 score_gain 的 Pearson r = %.4f — %s",
                s_sim_r,
                "正相关，相似度高能带来正向迁移" if s_sim_r > 0 else "弱/负相关")
    logger.info("  • S_config_quality (配置质量) 与 score_gain 的 Pearson r = %.4f — %s",
                s_config_quality_r,
                "正相关，历史高质量配置能正向迁移" if s_config_quality_r > 0 else "弱/负相关")
    logger.info("  • S_rank (排名得分) 与 score_gain 的 Pearson r = %.4f — %s",
                s_rank_r,
                "正相关，源端排名能预测得分增益" if s_rank_r > 0 else "弱/负相关")
    logger.info("  • CRS_Score (综合得分) 与 score_gain 的 Pearson r = %.4f",
                crs_r)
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
      - 推荐配置总数
      - 去重后唯一配置数
      - s_sim / s_config_quality / crs_score 的分布范围（去重后）
    """
    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    logger.info("")
    logger.info("=" * 70)
    logger.info("  Phase 2 推荐配置统计分析")
    logger.info("=" * 70)
    logger.info("  数据集数: %d", len(rec_files))

    all_entries = []
    dedup_map = {}

    for rf in rec_files:
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        rec_configs = data.get("recommendation", {}).get("recommended_configs", [])

        for item in rec_configs:
            config_id = item["config_id"]
            entry = {
                "dataset": ds_name,
                "config_id": config_id,
                "s_sim": item.get("s_sim", 0.0),
                "s_config_quality": item.get("s_config_quality", 0.0),
                "crs_score": item.get("crs_score", 0.0),
            }
            all_entries.append(entry)

            key = (ds_name, config_id)
            if key not in dedup_map:
                dedup_map[key] = entry

    total_recs = len(all_entries)
    n_datasets = len(rec_files)
    dedup_list = list(dedup_map.values())
    n_unique = len(dedup_list)

    logger.info("")
    logger.info("  %s", "-" * 50)
    logger.info("  推荐配置数量统计")
    logger.info("  %s", "-" * 50)
    logger.info("  推荐总数        : %d", total_recs)
    logger.info("  去重后唯一配置数: %d", n_unique)
    logger.info("  每个数据集平均  : %.1f", total_recs / n_datasets if n_datasets else 0)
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
    logger.info("  目标数据集数          : %d", n_datasets)
    logger.info("  推荐配置总数          : %d", total_recs)
    logger.info("  推荐配置总数（去重后）: %d", n_unique)
    logger.info("  s_sim 范围            : [%.4f, %.4f]",
                float(s_sim_vals.min()), float(s_sim_vals.max()))
    logger.info("  s_config_quality 范围 : [%.4f, %.4f]",
                float(scq_vals.min()), float(scq_vals.max()))
    logger.info("  crs_score 范围        : [%.4f, %.4f]",
                float(crs_vals.min()), float(crs_vals.max()))
    logger.info("")

    return {
        "n_datasets": n_datasets,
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
        parser = argparse.ArgumentParser(description="Phase 4 评分与最优选择")
        parser.add_argument("--config", default=None)
        args = parser.parse_args()
        config = load_config(args.config)

    _setup_logging(config)

    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    phase4_dir = config["paths"]["phase4_dir"]
    primary_metric = config.get("scoring", {}).get("primary_metric", "AvgRealPerf@5")
    primary_k = int(primary_metric.split("@")[-1]) if "@" in primary_metric else 5

    os.makedirs(phase4_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  Phase 4: 评分与最优选择（两阶段架构）")
    logger.info("=" * 70)

    # 1. Phase 2 推荐配置统计
    analyze_phase2_recommendations(phase2_dir)

    # 2. 加载 Phase 2 推荐列表
    recs_by_dataset, config_details = load_recommended_configs(phase2_dir)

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
    scored, optimal = score_recommendations(
        recs_by_dataset, dataset_scores, primary_k=primary_k,
    )
    logger.info("  评分完成！")

    # 7. 保存
    save_scoring_results(scored, optimal, phase4_dir)

    # 8. 打印摘要
    print_summary(scored, optimal, dataset_info, baseline_summary, random_summary)

    # 9. 打印统一对比表
    print_master_comparison(scored, recs_by_dataset, dataset_scores, dataset_info,
                             baseline_scores, random_scores)

    # 10. 相关性分析
    logger.info("  正在进行分量得分与 score_gain 的相关性分析...")
    corr_results = compute_component_correlations(phase2_dir, phase3_dir)
    print_correlation_results(corr_results)

    logger.info("  Phase 4 完成！")
    return True


if __name__ == "__main__":
    main()
