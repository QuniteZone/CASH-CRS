"""
5_analyze_results.py — Phase 5 结果分析与可视化

生成分析表和可视化图表，呈现 CRS 推荐 vs 基线算法的全面对比（两阶段架构）。

图表输出: data/phase4_results/plots/*.png
分析数据: data/phase4_results/analysis_tables.json

关键变化（两阶段架构）：
  - 不再有多权重对比（α/β/γ），仅有单组 CRS 推荐
  - 所有分析聚焦于"CRS 推荐是否优于默认基线算法"

用法:
    python 5_analyze_results.py
"""
import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import math
import time
import logging
from collections import defaultdict

import numpy as np

# ── 绘图 ──
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.config_loader import load_config
from Utils.json_utils import save_json

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

logger = logging.getLogger(__name__)

PLOT_DIR = None

# ── 中文字体（带 fallback） ──
try:
    from matplotlib.font_manager import FontProperties
    _WQY_PATH = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
    if os.path.exists(_WQY_PATH):
        _FP = FontProperties(fname=_WQY_PATH)
        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
    else:
        _FP = None
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
except Exception:
    _FP = None
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
CB_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2",
             "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
CRS_COLOR = "#C44E52"
BASELINE_COLORS = ["#4C72B0", "#55A868", "#DD8452", "#8172B2", "#937860",
                   "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD", "#4C72B0"]


# ===================================================================
# 加载数据
# ===================================================================
def load_all(config):
    """加载全部所需数据（两阶段架构版本）。

    Returns
    -------
    scored : list[dict]
        评分结果列表（仅含一个元素，兼容旧版 list 接口）。
    optimal : dict
        最优评分摘要。
    dataset_scores : dict
        {ds_name: {config_id: norm_score}}  归一化后的评估得分。
    dataset_recs : dict
        {ds_name: [config_id, ...]}  推荐配置列表。
    dataset_meta : dict
        {ds_name: {task_type, file_name, n_samples, size_bucket}}。
    baseline_scores : dict
        {baseline_name: {ds_name: avg_score}}。
    random_scores : dict
        {random_name: {ds_name: avg_score}}。
    """
    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    phase4_dir = config["paths"]["phase4_dir"]

    # ── Phase 4 评分结果 ──
    scores_path = os.path.join(phase4_dir, "crs_scores.json")
    if not os.path.exists(scores_path):
        logger.warning("评分文件不存在: %s", scores_path)
        return [], {}, {}, {}, {}, {}, {}
    with open(scores_path, "r", encoding="utf-8") as f:
        crs_data = json.load(f)
    scored = crs_data.get("scores", [])
    optimal = crs_data.get("optimal", {})

    # ── Phase 2 推荐配置（新格式：recommended_configs） ──
    dataset_recs = {}  # {ds_name: [config_id, ...]}
    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    for rf in rec_files:
        with open(os.path.join(phase2_dir, rf), "r", encoding="utf-8") as f:
            data = json.load(f)
        ds_name = data.get("dataset_id", "") or rf.replace("_recommendation.json", "")
        rec_configs = data.get("recommendation", {}).get("recommended_configs", [])
        dataset_recs[ds_name] = [x["config_id"] for x in rec_configs]

    # ── Phase 3 评估（获取每个数据集的归一化分数 + 元信息） ──
    dataset_scores = {}    # {ds_name: {config_id: norm_score}}
    dataset_meta = {}      # {ds_name: {task_type, n_samples, size_bucket}}
    eval_files = sorted([f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")])
    for ef in eval_files:
        with open(os.path.join(phase3_dir, ef), "r", encoding="utf-8") as f:
            data = json.load(f)
        ds_name = data.get("dataset_id", "") or ef.replace("_evaluation.json", "")
        results = data.get("evaluation", {}).get("results", {})
        norm = data.get("evaluation", {}).get("normalization", {})
        lo, hi = norm.get("min_score_value", 0.0), norm.get("max_score_value", 1.0)
        rng = hi - lo
        scores = {}
        for cid, r in results.items():
            if r.get("status") == "completed" and "avg_score" in r:
                scores[cid] = (r["avg_score"] - lo) / rng if rng > 0 else 1.0
            else:
                scores[cid] = 0.0
        dataset_scores[ds_name] = scores
        dataset_meta[ds_name] = {
            "task_type": data.get("task_type", ""),
            "file_name": data.get("file_name", ""),
        }

    # test_sets.json 获取数据规模信息
    test_sets_path = config["paths"]["test_sets"]
    if os.path.exists(test_sets_path):
        with open(test_sets_path, "r", encoding="utf-8") as f:
            ts = json.load(f)
        ts_list = ts if isinstance(ts, list) else ts.get("test_sets", [])
        for entry in ts_list:
            fname = entry.get("file_name", "")
            for dsn, meta in dataset_meta.items():
                if meta.get("file_name") == fname or dsn == fname.replace(".csv", ""):
                    meta["n_samples"] = entry.get("n_samples", 0)
                    meta["size_bucket"] = entry.get("size_bucket", "unknown")
                    break

    # ── 加载基线算法得分 ──
    baseline_scores = {}
    random_scores = {}
    for ef in eval_files:
        with open(os.path.join(phase3_dir, ef), "r", encoding="utf-8") as f:
            data = json.load(f)
        ds_name = data.get("dataset_id", "") or ef.replace("_evaluation.json", "")
        results = data.get("evaluation", {}).get("results", {})
        for cid, r in results.items():
            if r.get("status") == "completed" and "avg_score" in r:
                s = r["avg_score"]
                if cid.startswith("BASELINE_"):
                    baseline_scores.setdefault(cid, {})[ds_name] = s
                elif cid.startswith("RANDOM_"):
                    random_scores.setdefault(cid, {})[ds_name] = s

    return scored, optimal, dataset_scores, dataset_recs, dataset_meta, baseline_scores, random_scores


# ===================================================================
# 图 1: CRS vs 基线算法对比（柱状图）
# ===================================================================
def plot_crs_vs_baselines(scored, dataset_recs, dataset_scores, baseline_scores, random_scores):
    """绘制 CRS Top-1 / Top-5 / 基线算法 / 随机采样的跨数据集表现对比。"""
    if not baseline_scores or not scored:
        logger.warning("plot_crs_vs_baselines: 数据不足")
        return

    entry = scored[0]
    crs_top1 = entry.get("AvgRealPerf@1", 0)
    crs_top5 = entry.get("AvgRealPerf@5", 0)

    # 基线算法平均值
    baseline_means = {}
    for algo_name, ds_map in baseline_scores.items():
        scores = list(ds_map.values())
        if scores:
            baseline_means[algo_name.replace("BASELINE_", "")] = float(np.mean(scores))

    # 随机采样平均
    random_all = []
    for ds_map in random_scores.values():
        random_all.extend(ds_map.values())
    random_avg = float(np.mean(random_all)) if random_all else 0

    # 排序
    sorted_pairs = sorted(baseline_means.items(), key=lambda x: x[1], reverse=True)
    categories = [p[0] for p in sorted_pairs]
    bl_vals = [p[1] for p in sorted_pairs]

    best_bl_name = max(baseline_means, key=baseline_means.get) if baseline_means else ""
    best_bl_mean = baseline_means.get(best_bl_name, 0)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(categories))
    width = 0.55
    bars = ax.bar(x, bl_vals, width, color="#55A868", edgecolor="white", linewidth=0.8,
                  alpha=0.85, label="基线 (默认参数)")

    for bar, v in zip(bars, bl_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{v:.4f}", ha="center", fontsize=9, fontweight="bold", color="#55A868")

    # CRS 参考线
    ax.axhline(y=crs_top5, color=CRS_COLOR, linestyle="-", linewidth=2,
               label=f"CRS Top-5 ({crs_top5:.4f})", zorder=5)
    if random_avg > 0:
        ax.axhline(y=random_avg, color="#937860", linestyle="--", linewidth=1.5,
                   label=f"随机采样平均 ({random_avg:.4f})", zorder=4)

    ax.annotate(f"CRS Top-1: {crs_top1:.4f}",
                xy=(x[-1], crs_top1), fontsize=10, color=CRS_COLOR,
                fontweight="bold",
                xytext=(x[-1], crs_top1 + 0.04),
                arrowprops=dict(arrowstyle="->", color=CRS_COLOR, lw=1.5),
                ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("AvgRealPerf (跨数据集)", fontsize=12)
    ax.set_title("CRS 推荐 vs 基线算法 vs 随机采样", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(max(0.3, min(min(bl_vals), crs_top5, random_avg) - 0.1),
                max(max(bl_vals), crs_top1) + 0.12)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    y_min, y_max = ax.get_ylim()
    if best_bl_mean > 0:
        ax.text(0.5, y_max - 0.02,
                f"CRS Top-1 相对最佳基线提升: {(crs_top1 / best_bl_mean - 1) * 100:+.2f}%",
                ha="center", fontsize=11, color=CRS_COLOR, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=CRS_COLOR, alpha=0.8),
                transform=ax.transData)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "01_crs_vs_baselines.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 01_crs_vs_baselines.png")
    return path


# ===================================================================
# 图 2: CRS 性能按任务类型分层
# ===================================================================
def plot_by_task_type(scored, dataset_scores, dataset_recs, dataset_meta):
    """按分类/回归分层展示 CRS Top-K 表现。"""
    if not scored:
        return

    ds_by_task = {"classification": [], "regression": []}
    for ds_name, meta in dataset_meta.items():
        tt = meta.get("task_type", "")
        if tt in ds_by_task:
            ds_by_task[tt].append(ds_name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)

    for idx, (task_type, task_label) in enumerate([("classification", "分类"),
                                                    ("regression", "回归")]):
        ax = axes[idx]
        dss = [d for d in ds_by_task.get(task_type, []) if d in dataset_scores]
        if not dss:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center", transform=ax.transAxes)
            continue

        # 计算 CRS @K 平均值
        ks = [1, 3, 5]
        labels = [f"CRS@{k}" for k in ks]
        vals = []
        for k in ks:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores.get(ds_name, {})
                configs = dataset_recs.get(ds_name, [])
                if configs:
                    topk = [scores_map.get(c, 0.0) for c in configs[:k]]
                    ds_vals.append(float(np.mean(topk)))
            vals.append(float(np.mean(ds_vals)) if ds_vals else 0)

        x = np.arange(len(labels))
        colors = [CRS_COLOR, "#DD8452", "#4C72B0"]
        bars = ax.bar(x, vals, color=colors[:len(labels)], edgecolor="white",
                      linewidth=0.8, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_title(f"{task_label} ({len(dss)} 数据集)", fontsize=13, fontweight="bold")
        ax.set_ylim(0.5, 0.9)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    fig.suptitle("CRS 推荐性能 — 任务类型分层", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "02_by_task_type.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 02_by_task_type.png")
    return path


# ===================================================================
# 图 3: CRS 性能按数据规模分层
# ===================================================================
def plot_by_dataset_size(scored, dataset_scores, dataset_recs, dataset_meta):
    """按数据规模分层展示 CRS Top-K 表现。"""
    if not scored:
        return

    size_map = {"small": "小 (<1K)", "medium": "中 (1K-10K)", "large": "大 (≥10K)"}
    ds_by_size = defaultdict(list)
    for ds_name, meta in dataset_meta.items():
        bucket = meta.get("size_bucket", "unknown")
        if bucket in size_map:
            ds_by_size[bucket].append(ds_name)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for idx, (bucket, label) in enumerate(size_map.items()):
        ax = axes[idx]
        dss = ds_by_size.get(bucket, [])
        if not dss:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center", transform=ax.transAxes)
            continue

        ks = [1, 3, 5]
        labels = [f"CRS@{k}" for k in ks]
        vals = []
        for k in ks:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores.get(ds_name, {})
                configs = dataset_recs.get(ds_name, [])
                if configs:
                    topk = [scores_map.get(c, 0.0) for c in configs[:k]]
                    ds_vals.append(float(np.mean(topk)))
            vals.append(float(np.mean(ds_vals)) if ds_vals else 0)

        x = np.arange(len(labels))
        colors = [CRS_COLOR, "#DD8452", "#4C72B0"]
        bars = ax.bar(x, vals, color=colors[:len(labels)], edgecolor="white",
                      linewidth=0.8, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", fontsize=8, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"{label} ({len(dss)} 数据集)", fontsize=12, fontweight="bold")
        ax.set_ylim(0.4, 0.9)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    fig.suptitle("CRS 推荐性能 — 数据规模分层", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "03_by_dataset_size.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 03_by_dataset_size.png")
    return path


# ===================================================================
# 图 4: 基线算法 × 任务类型分组
# ===================================================================
def plot_baselines_by_task_type(dataset_scores, dataset_meta, baseline_scores):
    """绘制各基线算法在分类/回归上的表现对比。"""
    if not baseline_scores:
        return

    ds_by_task = {"classification": [], "regression": []}
    for ds_name, meta in dataset_meta.items():
        tt = meta.get("task_type", "")
        if tt in ds_by_task and ds_name in dataset_scores:
            ds_by_task[tt].append(ds_name)

    bl_names = sorted(baseline_scores.keys())
    bl_labels = [n.replace("BASELINE_", "") for n in bl_names]
    task_types = [("classification", "分类"), ("regression", "回归")]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(bl_labels))
    width = 0.3

    for idx, (tt_key, tt_label) in enumerate(task_types):
        dss = ds_by_task.get(tt_key, [])
        if not dss:
            continue
        vals = []
        for bl_name in bl_names:
            ds_map = baseline_scores.get(bl_name, {})
            ds_vals = [ds_map.get(d, 0.0) for d in dss if d in ds_map]
            vals.append(float(np.mean(ds_vals)) if ds_vals else 0)
        offset = (idx - 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=tt_label,
                      color=["#4C72B0", "#DD8452"][idx],
                      edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f"{v:.4f}", ha="center", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(bl_labels, fontsize=9)
    ax.set_ylabel("AvgRealPerf (跨数据集)", fontsize=12)
    ax.set_title("基线算法 × 任务类型表现", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(0.5, 0.95)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "04_baselines_by_task_type.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 04_baselines_by_task_type.png")
    return path


# ===================================================================
# 图 5: BestRealPerf@K 分布（箱线图）
# ===================================================================
def plot_best_perf_by_k(scored, dataset_scores, dataset_recs):
    """展示 CRS 推荐在 Top-1/3/5 下的 BestRealPerf 分布。"""
    if not scored or not dataset_recs:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ks = [1, 3, 5]

    data = {k: [] for k in ks}
    for ds_name in dataset_recs:
        if ds_name not in dataset_scores:
            continue
        scores_map = dataset_scores[ds_name]
        configs = dataset_recs.get(ds_name, [])
        if not configs:
            continue
        for k in ks:
            topk = configs[:k]
            vals = [scores_map.get(c, 0.0) for c in topk]
            data[k].append(float(np.max(vals)))

    positions = []
    all_data = []
    labels = []
    for i, k in enumerate(ks):
        if data[k]:
            positions.append(i + 1)
            all_data.append(data[k])
            labels.append(f"Top-{k}\n(n={len(data[k])})")

    if not all_data:
        ax.text(0.5, 0.5, "无可用数据", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="gray")
        ax.set_title("BestRealPerf@K 分布", fontsize=14, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(PLOT_DIR, "05_best_perf_distribution.png")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return path

    bp = ax.boxplot(all_data, positions=positions, widths=0.5,
                    patch_artist=True, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="white",
                                   markeredgecolor="black", markersize=6))
    box_colors = [CRS_COLOR, "#DD8452", "#4C72B0"]
    for patch, color in zip(bp["boxes"], box_colors[:len(all_data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("CRS 推荐 — BestRealPerf@K 分布", fontsize=14, fontweight="bold")
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "05_best_perf_distribution.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 05_best_perf_distribution.png")
    return path


# ===================================================================
# 分析表格生成
# ===================================================================
def generate_tables(scored, optimal, dataset_scores, dataset_recs, dataset_meta,
                    baseline_scores=None, random_scores=None):
    """生成分析表，返回 dict。"""
    tables = {}

    # ── 表1: CRS 评分总览 ──
    if scored:
        entry = scored[0]
        tables["crs_overview"] = {
            "n_datasets": entry.get("n_datasets", 0),
            "AvgRealPerf@1": entry.get("AvgRealPerf@1", 0),
            "AvgRealPerf@3": entry.get("AvgRealPerf@3", 0),
            "AvgRealPerf@5": entry.get("AvgRealPerf@5", 0),
            "BestRealPerf@5": entry.get("BestRealPerf@5", 0),
        }

    # ── 表2: 基线算法性能 ──
    table_bl = []
    if baseline_scores:
        for algo_name, ds_map in sorted(baseline_scores.items()):
            scores = list(ds_map.values())
            if not scores:
                continue
            table_bl.append({
                "config_id": algo_name,
                "algo_name": algo_name.replace("BASELINE_", ""),
                "n_datasets": len(scores),
                "mean_score": round(float(np.mean(scores)), 6),
                "std_score": round(float(np.std(scores)), 6),
                "min_score": round(float(np.min(scores)), 6),
                "max_score": round(float(np.max(scores)), 6),
            })
    tables["baseline_algorithms"] = table_bl

    # ── 表3: CRS vs 基线 vs 随机 ──
    table_cmp = {}
    if scored:
        entry = scored[0]
        table_cmp["crs_top1"] = {
            "AvgRealPerf@1": entry.get("AvgRealPerf@1", 0),
        }
        table_cmp["crs_top5"] = {
            "AvgRealPerf@5": entry.get("AvgRealPerf@5", 0),
        }
    if baseline_scores:
        all_bl_means = []
        for algo_name, ds_map in baseline_scores.items():
            scores = [s for s in ds_map.values()]
            if scores:
                all_bl_means.append((algo_name.replace("BASELINE_", ""), float(np.mean(scores))))
        if all_bl_means:
            best = max(all_bl_means, key=lambda x: x[1])
            table_cmp["best_baseline"] = {"algo_name": best[0], "mean_score": round(best[1], 6)}
    if random_scores:
        all_rand = []
        for ds_map in random_scores.values():
            all_rand.extend(ds_map.values())
        if all_rand:
            table_cmp["random_avg"] = {"mean_score": round(float(np.mean(all_rand)), 6)}
    tables["crs_vs_baselines"] = table_cmp

    # ── 表4: 基线算法 × 任务类型 ──
    table_bl_tt = []
    if baseline_scores:
        task_map = {"classification": "分类", "regression": "回归"}
        for tt_key, tt_label in task_map.items():
            dss = [d for d, m in dataset_meta.items()
                   if m.get("task_type") == tt_key and d in dataset_scores]
            if not dss:
                continue
            row = {"task_type": tt_label, "n_datasets": len(dss)}
            for bl_name in sorted(baseline_scores.keys()):
                bl_label = bl_name.replace("BASELINE_", "")
                ds_map = baseline_scores[bl_name]
                vals = [ds_map.get(d, 0.0) for d in dss if d in ds_map]
                row[bl_label] = round(float(np.mean(vals)), 6) if vals else 0
            table_bl_tt.append(row)
    tables["baseline_by_task_type"] = table_bl_tt

    # ── 表5: 基线算法 × 数据规模 ──
    table_bl_sz = []
    if baseline_scores:
        size_map = {"small": "小 (<1K)", "medium": "中 (1K-10K)", "large": "大 (≥10K)"}
        for bucket, label in size_map.items():
            dss = [d for d, m in dataset_meta.items()
                   if m.get("size_bucket") == bucket and d in dataset_scores]
            if not dss:
                continue
            row = {"size_bucket": label, "n_datasets": len(dss)}
            for bl_name in sorted(baseline_scores.keys()):
                bl_label = bl_name.replace("BASELINE_", "")
                ds_map = baseline_scores[bl_name]
                vals = [ds_map.get(d, 0.0) for d in dss if d in ds_map]
                row[bl_label] = round(float(np.mean(vals)), 6) if vals else 0
            table_bl_sz.append(row)
    tables["baseline_by_dataset_size"] = table_bl_sz

    # ── 表6: CRS × 任务类型 ──
    table_crs_tt = []
    task_map = {"classification": "分类", "regression": "回归"}
    for tt_key, tt_label in task_map.items():
        dss = [d for d, m in dataset_meta.items()
               if m.get("task_type") == tt_key and d in dataset_scores]
        if not dss:
            continue
        row = {"task_type": tt_label, "n_datasets": len(dss)}
        for k in [1, 3, 5]:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores.get(ds_name, {})
                configs = dataset_recs.get(ds_name, [])
                if configs:
                    vals = [scores_map.get(c, 0.0) for c in configs[:k]]
                    ds_vals.append(float(np.mean(vals)))
            row[f"CRS@{k}"] = round(float(np.mean(ds_vals)), 6) if ds_vals else 0
        table_crs_tt.append(row)
    tables["crs_by_task_type"] = table_crs_tt

    # ── 表7: CRS × 数据规模 ──
    table_crs_sz = []
    size_map = {"small": "小 (<1K)", "medium": "中 (1K-10K)", "large": "大 (≥10K)"}
    for bucket, label in size_map.items():
        dss = [d for d, m in dataset_meta.items()
               if m.get("size_bucket") == bucket and d in dataset_scores]
        if not dss:
            continue
        row = {"size_bucket": label, "n_datasets": len(dss)}
        for k in [1, 3, 5]:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores.get(ds_name, {})
                configs = dataset_recs.get(ds_name, [])
                if configs:
                    vals = [scores_map.get(c, 0.0) for c in configs[:k]]
                    ds_vals.append(float(np.mean(vals)))
            row[f"CRS@{k}"] = round(float(np.mean(ds_vals)), 6) if ds_vals else 0
        table_crs_sz.append(row)
    tables["crs_by_dataset_size"] = table_crs_sz

    return tables


def print_tables(tables):
    """打印分析表到控制台。"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("  Phase 5 分析结果")
    logger.info("=" * 80)

    # ── 表1: CRS 评分总览 ──
    if "crs_overview" in tables:
        r = tables["crs_overview"]
        logger.info("")
        logger.info("  %s", "─" * 50)
        logger.info("  表1: CRS 推荐评分总览")
        logger.info("  %s", "─" * 50)
        logger.info("  数据集数   : %d", r.get("n_datasets", 0))
        logger.info("  AvgRealPerf@1 = %.6f", r.get("AvgRealPerf@1", 0))
        logger.info("  AvgRealPerf@3 = %.6f", r.get("AvgRealPerf@3", 0))
        logger.info("  AvgRealPerf@5 = %.6f", r.get("AvgRealPerf@5", 0))
        logger.info("  BestRealPerf@5 = %.6f", r.get("BestRealPerf@5", 0))

    # ── 表2: 基线算法性能 ──
    if tables.get("baseline_algorithms"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表2: 基线算法性能（默认参数，跨数据集平均）")
        logger.info("  %s", "─" * 80)
        logger.info("  %-22s %6s %10s %10s %8s %8s",
                    "基线算法", "数据集数", "平均分", "标准差", "最低", "最高")
        logger.info("  %s", "─" * 80)
        for bl in sorted(tables["baseline_algorithms"], key=lambda x: x["mean_score"], reverse=True):
            logger.info("  %-22s %6d %10.6f %10.6f %8.4f %8.4f",
                        bl["algo_name"], bl["n_datasets"],
                        bl["mean_score"], bl["std_score"],
                        bl["min_score"], bl["max_score"])

    # ── 表3: CRS vs 基线对比 ──
    crs_bl = tables.get("crs_vs_baselines", {})
    if crs_bl:
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表3: CRS 推荐 vs 基线 vs 随机采样 对比")
        logger.info("  %s", "─" * 80)
        logger.info("  方法                     AvgRealPerf")
        logger.info("  %s", "─" * 44)
        if "crs_top1" in crs_bl:
            logger.info("  CRS Top-1                 %.6f", crs_bl["crs_top1"]["AvgRealPerf@1"])
        if "crs_top5" in crs_bl:
            logger.info("  CRS Top-5                 %.6f", crs_bl["crs_top5"]["AvgRealPerf@5"])
        if "best_baseline" in crs_bl:
            logger.info("  最佳基线 %-15s %.6f",
                        crs_bl["best_baseline"]["algo_name"], crs_bl["best_baseline"]["mean_score"])
        if "random_avg" in crs_bl:
            logger.info("  随机采样平均              %.6f", crs_bl["random_avg"]["mean_score"])

    # ── 表4: 基线 × 任务类型 ──
    if tables.get("baseline_by_task_type"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表4: 基线算法 × 任务类型")
        logger.info("  %s", "─" * 80)
        hdr = "  %-12s %6s" % ("任务类型", "数据集数")
        for bl in tables["baseline_algorithms"]:
            hdr += f"  {bl['algo_name'][:10]:>10}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["baseline_by_task_type"]:
            line = "  %-12s %6d" % (r['task_type'], r['n_datasets'])
            for bl in tables["baseline_algorithms"]:
                label = bl["algo_name"]
                val = r.get(label, 0)
                line += f"  {val:>10.6f}"
            logger.info(line)

    # ── 表5: 基线 × 数据规模 ──
    if tables.get("baseline_by_dataset_size"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表5: 基线算法 × 数据规模")
        logger.info("  %s", "─" * 80)
        hdr = "  %-14s %6s" % ("数据规模", "数据集数")
        for bl in tables["baseline_algorithms"]:
            hdr += f"  {bl['algo_name'][:10]:>10}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["baseline_by_dataset_size"]:
            line = "  %-14s %6d" % (r['size_bucket'], r['n_datasets'])
            for bl in tables["baseline_algorithms"]:
                label = bl["algo_name"]
                val = r.get(label, 0)
                line += f"  {val:>10.6f}"
            logger.info(line)

    # ── 表6: CRS × 任务类型 ──
    if tables.get("crs_by_task_type"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表6: CRS 推荐 × 任务类型")
        logger.info("  %s", "─" * 80)
        hdr = "  %-12s %6s" % ("任务类型", "数据集数")
        for k in [1, 3, 5]:
            hdr += f"  {'CRS@'+str(k):>10}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["crs_by_task_type"]:
            line = "  %-12s %6d" % (r['task_type'], r['n_datasets'])
            for k in [1, 3, 5]:
                line += f"  {r.get('CRS@'+str(k), 0):>10.6f}"
            logger.info(line)

    # ── 表7: CRS × 数据规模 ──
    if tables.get("crs_by_dataset_size"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表7: CRS 推荐 × 数据规模")
        logger.info("  %s", "─" * 80)
        hdr = "  %-14s %6s" % ("数据规模", "数据集数")
        for k in [1, 3, 5]:
            hdr += f"  {'CRS@'+str(k):>10}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["crs_by_dataset_size"]:
            line = "  %-14s %6d" % (r['size_bucket'], r['n_datasets'])
            for k in [1, 3, 5]:
                line += f"  {r.get('CRS@'+str(k), 0):>10.6f}"
            logger.info(line)

    # ── 提升幅度汇总 ──
    if crs_bl:
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  提升幅度汇总")
        logger.info("  %s", "─" * 80)
        if "best_baseline" in crs_bl and "crs_top1" in crs_bl:
            bl_mean = crs_bl["best_baseline"]["mean_score"]
            crs_1 = crs_bl["crs_top1"]["AvgRealPerf@1"]
            if bl_mean > 0:
                logger.info("  CRS Top-1 相对最佳基线提升: %+.2f%%", (crs_1 / bl_mean - 1) * 100)
        if "random_avg" in crs_bl and "crs_top5" in crs_bl:
            rand_mean = crs_bl["random_avg"]["mean_score"]
            crs_5 = crs_bl["crs_top5"]["AvgRealPerf@5"]
            if rand_mean > 0:
                logger.info("  CRS Top-5 相对随机采样提升: %+.2f%%", (crs_5 / rand_mean - 1) * 100)

    logger.info("")
    logger.info("=" * 80)
    logger.info("  Phase 5 分析完成！")
    logger.info("=" * 80)
    logger.info("")


# ===================================================================
# 日志初始化
# ===================================================================
def _setup_logging(config):
    """配置根日志记录器。"""
    log_dir = config.get("paths", {}).get("log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"phase5_{timestamp}.log")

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
# 主流程
# ===================================================================
def main(config=None):
    if config is None:
        import argparse
        parser = argparse.ArgumentParser(description="Phase 5 结果分析与可视化（两阶段架构）")
        parser.add_argument("--config", default=None)
        args = parser.parse_args()
        config = load_config(args.config)

    _setup_logging(config)

    phase4_dir = config["paths"]["phase4_dir"]
    global PLOT_DIR
    PLOT_DIR = os.path.join(phase4_dir, "plots")
    os.makedirs(PLOT_DIR, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  Phase 5: 结果分析与可视化（两阶段架构）")
    logger.info("=" * 70)

    # 1. 加载全部数据
    logger.info("  加载数据...")
    scored, optimal, dataset_scores, dataset_recs, dataset_meta, baseline_scores, random_scores = load_all(config)
    logger.info("  ✓ %d 个数据集评估", len(dataset_scores))
    logger.info("  ✓ %d 个数据集推荐", len(dataset_recs))
    logger.info("  ✓ %d 个基线算法", len(baseline_scores))

    # 2. 绘制图表
    logger.info("  生成图表 (%s)...", PLOT_DIR)
    plot_crs_vs_baselines(scored, dataset_recs, dataset_scores, baseline_scores, random_scores)
    plot_by_task_type(scored, dataset_scores, dataset_recs, dataset_meta)
    plot_by_dataset_size(scored, dataset_scores, dataset_recs, dataset_meta)
    plot_baselines_by_task_type(dataset_scores, dataset_meta, baseline_scores)
    plot_best_perf_by_k(scored, dataset_scores, dataset_recs)

    # 3. 生成分析表
    tables = generate_tables(scored, optimal, dataset_scores,
                             dataset_recs, dataset_meta,
                             baseline_scores=baseline_scores, random_scores=random_scores)

    # 4. 保存分析表
    tables_path = os.path.join(phase4_dir, "analysis_tables.json")
    save_json(tables, tables_path)
    logger.info("  ✓ 分析表: %s", tables_path)

    # 5. 打印表格
    print_tables(tables)

    return True


if __name__ == "__main__":
    main()
