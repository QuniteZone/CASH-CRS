"""
5_analyze_results.py — Phase 5 结果分析与可视化

生成 6 张分析表 + 8 张可视化图表，全面呈现 CRS 权重评分结果。

图表输出: data/phase4_results/plots/*.png
分析数据: data/phase4_results/analysis_tables.json

用法:
    /home/qinguozhong/acmis_qgz/python_env/CASH31006_2/bin/python 5_analyze_results.py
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
matplotlib.use("Agg")  # 非交互后端
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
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

# main() 中会根据 config["paths"]["phase4_dir"] 重新赋值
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
OPTIMAL_COLOR = "#C44E52"
BASELINE_COLORS = {"S_sim": "#DD8452", "S_config_quality": "#55A868",
                   "S_rank": "#4C72B0", "均衡": "#937860", "最优": "#C44E52"}


def _find_weight(scored, weight_id):
    """安全查找权重记录，找不到返回 None（避免 StopIteration 崩溃）。"""
    for r in scored:
        if r["weight_id"] == weight_id:
            return r
    logger.warning("权重 %s 不存在，跳过", weight_id)
    return None


# ===================================================================
# 加载数据
# ===================================================================
def load_all(config):
    """加载全部所需数据."""
    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    phase4_dir = config["paths"]["phase4_dir"]

    # Phase 4 评分结果
    with open(os.path.join(phase4_dir, "weight_scores.json")) as f:
        weight_scores = json.load(f)
    with open(os.path.join(phase4_dir, "optimal_weights.json")) as f:
        optimal_info = json.load(f)

    scored = weight_scores["weight_scores"]
    primary = weight_scores["primary_metric"]

    # Phase 2 推荐（获取每个数据集的推荐配置）
    dataset_recs = {}  # {ds_name: {weight_id: [config_id, ...]}}
    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])
    for rf in rec_files:
        with open(os.path.join(phase2_dir, rf)) as f:
            data = json.load(f)
        ds_name = data.get("dataset_id", "") or rf.replace("_recommendation.json", "")
        weights_dict = data.get("recommendation", {}).get("weights", {})
        recs = {}
        for wid, winfo in weights_dict.items():
            top5 = sorted(winfo.get("top_5", []), key=lambda x: x.get("rank", 999))
            recs[wid] = [x["config_id"] for x in top5]
        dataset_recs[ds_name] = recs

    # Phase 3 评估（获取每个数据集的归一化分数 + 元信息）
    dataset_scores = {}    # {ds_name: {config_id: norm_score}}
    dataset_meta = {}      # {ds_name: {task_type, n_samples, size_bucket}}
    eval_files = sorted([f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")])
    for ef in eval_files:
        with open(os.path.join(phase3_dir, ef)) as f:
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
        # 从 Phase 2 获取元信息（如果 Phase 3 没有）
        dataset_meta[ds_name] = {
            "task_type": data.get("task_type", ""),
            "file_name": data.get("file_name", ""),
        }

    # test_sets.json 获取数据规模信息
    test_sets_path = config["paths"]["test_sets"]
    if os.path.exists(test_sets_path):
        with open(test_sets_path) as f:
            ts = json.load(f)
        ts_list = ts if isinstance(ts, list) else ts.get("test_sets", [])
        for entry in ts_list:
            fname = entry.get("file_name", "")
            # 反向查找 dataset_id
            for dsn, meta in dataset_meta.items():
                if meta.get("file_name") == fname or dsn == fname.replace(".csv", ""):
                    meta["n_samples"] = entry.get("n_samples", 0)
                    meta["size_bucket"] = entry.get("size_bucket", "unknown")
                    break

    # ── 加载基线算法得分 ──
    baseline_scores = {}  # {baseline_name: {ds_name: avg_score}}
    random_scores = {}    # {random_name: {ds_name: avg_score}}
    eval_files = sorted([f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")])
    for ef in eval_files:
        with open(os.path.join(phase3_dir, ef)) as f:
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

    return scored, optimal_info, dataset_scores, dataset_recs, dataset_meta, baseline_scores, random_scores


# ===================================================================
# 辅助函数：按策略计算各数据集的评分
# ===================================================================
def compute_per_dataset_scores(strategy_weights, dataset_recs, dataset_scores, ks=(1, 3, 5)):
    """对给定的策略权重列表，计算每个数据集在各 K 值下的表现。

    Parameters
    ----------
    strategy_weights : list[dict]
        [{"name": ..., "weight_id": ..., "alpha": ..., "beta": ..., "gamma": ...}, ...]
    dataset_recs : dict
        {ds_name: {weight_id: [config_id, ...]}}
    dataset_scores : dict
        {ds_name: {config_id: norm_score}}
    ks : tuple

    Returns
    -------
    dict
        {strategy_name: {ds_name: {k: {"avg": ..., "best": ...}}}}
    """
    result = {}
    for sw in strategy_weights:
        name = sw["name"]
        wid = sw["weight_id"]
        per_ds = {}
        for ds_name in dataset_recs:
            if ds_name not in dataset_scores:
                continue
            scores_map = dataset_scores[ds_name]
            configs = dataset_recs.get(ds_name, {}).get(wid, [])
            if not configs:
                continue
            ds_result = {}
            for k in ks:
                topk = configs[:k]
                vals = [scores_map.get(c, 0.0) for c in topk]
                ds_result[k] = {"avg": float(np.mean(vals)), "best": float(np.max(vals))}
            per_ds[ds_name] = ds_result
        result[name] = per_ds
    return result


# ===================================================================
# 图 1: 权重排名柱状图（全量）
# ===================================================================
def plot_full_ranking(scored):
    """绘制所有权重的 AvgRealPerf@5 排名."""
    fig, ax = plt.subplots(figsize=(14, 10))

    names = [f"({r['alpha']},{r['beta']},{r['gamma']})" for r in scored]
    values = [r["AvgRealPerf@5"] for r in scored]
    ranks = [r["rank"] for r in scored]
    colors = [OPTIMAL_COLOR if r["rank"] == 1 else
              "#55A868" if r["alpha"] == 0 else
              "#4C72B0" for r in scored]

    y_pos = range(len(scored))
    ax.barh(y_pos, values, height=0.7, color=colors, edgecolor="white", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("AvgRealPerf@5", fontsize=12)
    ax.set_title("全部权重评分排名", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(0.5, 0.85)

    # 标注值
    for i, (v, rk) in enumerate(zip(values, ranks)):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=5.5,
                color=OPTIMAL_COLOR if rk == 1 else "#555555")

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=OPTIMAL_COLOR, label=f"最优: ({scored[0]['alpha']},{scored[0]['beta']},{scored[0]['gamma']})"),
        Patch(facecolor="#55A868", label="α=0 (纯 S_config_quality/S_rank)"),
        Patch(facecolor="#4C72B0", label="α>0 (含 S_sim)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    # 分割线：最优组与其他
    ax.axhline(y=10.5, color="#C44E52", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.text(0.82, 10.3, "Top-11 (α=0)", color=OPTIMAL_COLOR, fontsize=9,
            va="bottom", ha="right", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "01_full_ranking.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 01_full_ranking.png")
    return path


# ===================================================================
# 图 2: K 值敏感性折线图
# ===================================================================
def plot_k_sensitivity(scored):
    """绘制不同策略在不同 K 值下的 AvgRealPerf 变化."""
    _sr = lambda wid: _find_weight(scored, wid)
    strategies = [
        ("最优", scored[0]),
        ("纯 S_rank (0,0,1)", _sr("W_000_000_100")),
        ("纯 S_config_quality (0,1,0)", _sr("W_000_100_000")),
        ("纯 S_sim (1,0,0)", _sr("W_100_000_000")),
        ("均衡 (0.4,0.3,0.3)", _sr("W_040_030_030")),
    ]
    strategies = [(n, r) for n, r in strategies if r is not None]
    if not strategies:
        logger.warning("plot_k_sensitivity: 没有有效的策略数据")
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    ks = [1, 3, 5]
    plot_colors = ["#C44E52", "#4C72B0", "#55A868", "#DD8452", "#937860"]
    plot_markers = ["o", "s", "D", "^", "v"]

    for idx, (name, record) in enumerate(strategies):
        if idx >= len(plot_colors):
            break
        vals = [record.get(f"AvgRealPerf@{k}", 0) for k in ks]
        ax.plot(ks, vals, marker=plot_markers[idx], label=name, color=plot_colors[idx],
                linewidth=2.2, markersize=8, markeredgecolor="white", markeredgewidth=1)

        for k, v in zip(ks, vals):
            ax.annotate(f"{v:.4f}", (k, v), textcoords="offset points",
                        xytext=(0, 12), ha="center", fontsize=8, color=plot_colors[idx],
                        fontweight="bold")

    ax.set_xlabel("K (推荐配置数)", fontsize=12)
    ax.set_ylabel("AvgRealPerf@K", fontsize=12)
    ax.set_title("不同 K 值下的推荐性能", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(ks)
    ax.set_ylim(0.5, 0.9)
    ax.legend(fontsize=10, loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "02_k_sensitivity.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 02_k_sensitivity.png")
    return path


# ===================================================================
# 图 3: 基准策略对比柱状图
# ===================================================================
def plot_baseline_comparison(scored):
    """绘制纯基准策略 vs 最优权重的对比."""
    _sr = lambda wid: _find_weight(scored, wid)
    strategies = [
        ("纯 S_sim\n(1,0,0)", _sr("W_100_000_000")),
        ("纯 S_config_quality\n(0,1,0)", _sr("W_000_100_000")),
        ("纯 S_rank\n(0,0,1)", _sr("W_000_000_100")),
        ("均衡\n(0.4,0.3,0.3)", _sr("W_040_030_030")),
        ("最优\n" + f"({scored[0]['alpha']:.0f},{scored[0]['beta']:.0f},{scored[0]['gamma']:.0f})", scored[0]),
    ]
    strategies = [(n, r) for n, r in strategies if r is not None]
    if not strategies:
        logger.warning("plot_baseline_comparison: 没有有效的策略数据")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(strategies))
    width = 0.25

    metrics = [
        ("AvgRealPerf@5", "#4C72B0", "AvgRealPerf@5"),
        ("BestRealPerf@5", "#55A868", "BestRealPerf@5"),
        ("AvgRealPerf@1", "#DD8452", "AvgRealPerf@1"),
    ]

    for i, (label, color, key) in enumerate(metrics):
        vals = [s[1].get(key, 0) for s in strategies]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color,
                      edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in strategies], fontsize=10)
    ax.set_ylabel("归一化得分", fontsize=12)
    ax.set_title("基准策略对比", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(0.5, 0.98)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    if len(strategies) > 0:
        best_idx = len(strategies) - 1  # 最优在最后
        ax.annotate("最优", (x[best_idx], strategies[best_idx][1].get("AvgRealPerf@5", 0)),
                    xytext=(x[best_idx] + 0.3, 0.93), fontsize=11, color=OPTIMAL_COLOR,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=OPTIMAL_COLOR, lw=1.5))

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "03_baseline_comparison.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 03_baseline_comparison.png")
    return path


# ===================================================================
# 图 4: 任务类型分层表现
# ===================================================================
def plot_by_task_type(scored, dataset_scores, dataset_recs, dataset_meta):
    """按分类/回归分层展示不同策略的表现."""
    strategies = [
        ("最优", scored[0]["weight_id"]),
        ("纯 S_rank", "W_000_000_100"),
        ("纯 S_config_quality", "W_000_100_000"),
        ("纯 S_sim", "W_100_000_000"),
        ("均衡", "W_040_030_030"),
    ]

    # 按任务类型分组
    ds_by_task = {"classification": [], "regression": []}
    for ds_name, meta in dataset_meta.items():
        tt = meta.get("task_type", "")
        if tt in ds_by_task:
            ds_by_task[tt].append(ds_name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    colors = ["#C44E52", "#4C72B0", "#55A868", "#DD8452", "#937860"]

    for idx, (task_type, task_label) in enumerate([("classification", "分类"),
                                                    ("regression", "回归")]):
        ax = axes[idx]
        dss = [d for d in ds_by_task.get(task_type, []) if d in dataset_scores]
        if not dss:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center", transform=ax.transAxes)
            continue

        names = []
        perfs = []
        for sname, wid in strategies:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores[ds_name]
                configs = dataset_recs.get(ds_name, {}).get(wid, [])
                if configs:
                    vals = [scores_map.get(c, 0.0) for c in configs[:5]]
                    ds_vals.append(float(np.mean(vals)))
            if ds_vals:
                names.append(sname)
                perfs.append(float(np.mean(ds_vals)))

        x = np.arange(len(names))
        bars = ax.bar(x, perfs, color=colors[:len(names)], edgecolor="white",
                      linewidth=0.8, width=0.55)
        for bar, v in zip(bars, perfs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_title(f"{task_label} ({len(dss)} 数据集)", fontsize=13, fontweight="bold")
        ax.set_ylim(0.5, 0.9)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    fig.suptitle("任务类型分层分析", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "04_by_task_type.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 04_by_task_type.png")
    return path


# ===================================================================
# 图 5: 数据规模分层表现
# ===================================================================
def plot_by_dataset_size(scored, dataset_scores, dataset_recs, dataset_meta):
    """按数据规模分层展示."""
    strategies = [
        ("最优", scored[0]["weight_id"]),
        ("纯 S_rank", "W_000_000_100"),
        ("纯 S_config_quality", "W_000_100_000"),
        ("纯 S_sim", "W_100_000_000"),
        ("均衡", "W_040_030_030"),
    ]

    # 按规模分组
    size_map = {"small": "小 (<1K)", "medium": "中 (1K-10K)", "large": "大 (≥10K)"}
    ds_by_size = defaultdict(list)
    for ds_name, meta in dataset_meta.items():
        bucket = meta.get("size_bucket", "unknown")
        if bucket in size_map:
            ds_by_size[bucket].append(ds_name)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    colors = ["#C44E52", "#4C72B0", "#55A868", "#DD8452", "#937860"]

    for idx, (bucket, label) in enumerate(size_map.items()):
        ax = axes[idx]
        dss = ds_by_size.get(bucket, [])
        if not dss:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center", transform=ax.transAxes)
            continue

        names = []
        perfs = []
        for sname, wid in strategies:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores[ds_name]
                configs = dataset_recs.get(ds_name, {}).get(wid, [])
                if configs:
                    vals = [scores_map.get(c, 0.0) for c in configs[:5]]
                    ds_vals.append(float(np.mean(vals)))
            if ds_vals:
                names.append(sname)
                perfs.append(float(np.mean(ds_vals)))

        x = np.arange(len(names))
        bars = ax.bar(x, perfs, color=colors[:len(names)], edgecolor="white",
                      linewidth=0.8, width=0.55)
        for bar, v in zip(bars, perfs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", fontsize=8, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_title(f"{label} ({len(dss)} 数据集)", fontsize=12, fontweight="bold")
        ax.set_ylim(0.4, 0.9)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    fig.suptitle("数据规模分层分析", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "05_by_dataset_size.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 05_by_dataset_size.png")
    return path


# ===================================================================
# 图 6: α 敏感性分析
# ===================================================================
def plot_alpha_sensitivity(scored):
    """分析 α 取值对 AvgRealPerf@5 的影响（取该 α 下的最佳表现）。"""
    alpha_groups = defaultdict(list)
    for r in scored:
        alpha_groups[int(r["alpha"] * 10) / 10].append(r)

    alphas_sorted = sorted(alpha_groups.keys())
    best_per_alpha = []
    for a in alphas_sorted:
        group = alpha_groups[a]
        best = max(group, key=lambda x: x["AvgRealPerf@5"])
        best_per_alpha.append((a, best["AvgRealPerf@5"], best["weight_id"]))

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 主折线：每个 α 下的最佳 AvgRealPerf@5
    alphas = [x[0] for x in best_per_alpha]
    scores = [x[1] for x in best_per_alpha]
    ax1.plot(alphas, scores, marker="o", color=OPTIMAL_COLOR, linewidth=2.5,
             markersize=10, markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax1.fill_between(alphas, scores, alpha=0.1, color=OPTIMAL_COLOR)

    for a, s, wid in best_per_alpha:
        ax1.annotate(f"{s:.4f}", (a, s), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontsize=9, color=OPTIMAL_COLOR,
                     fontweight="bold")

    ax1.set_xlabel("α (元特征相似度权重)", fontsize=12)
    ax1.set_ylabel("最佳 AvgRealPerf@5", fontsize=12, color=OPTIMAL_COLOR)
    ax1.set_title("α 敏感性分析", fontsize=14, fontweight="bold", pad=15)
    ax1.set_xticks(alphas)
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(0.55, 0.82)
    ax1.grid(True, alpha=0.3, linestyle="--")

    # 次坐标轴：展示每个 α 对应的候选权重数量
    counts = [len(alpha_groups[a]) for a in alphas_sorted]
    ax2 = ax1.twinx()
    ax2.bar(alphas, counts, alpha=0.15, color="#4C72B0", width=0.07, label="候选权重组数")
    ax2.set_ylabel("候选权重组数", fontsize=12, color="#4C72B0")
    for a, c in zip(alphas, counts):
        ax2.text(a, c + 0.3, str(c), ha="center", fontsize=9, color="#4C72B0")

    # 基准线
    best_overall = max(scores)
    ax1.axhline(y=best_overall, color="#55A868", linestyle="--", linewidth=1,
                alpha=0.7)
    ax1.text(1.02, best_overall, f"全局最优: {best_overall:.4f}",
             va="center", fontsize=10, color="#55A868", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "06_alpha_sensitivity.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 06_alpha_sensitivity.png")
    return path


# ===================================================================
# 图 7: (α, β) 参数空间热力图
# ===================================================================
def plot_weight_heatmap(scored):
    """绘制 (α, β) 参数空间的 AvgRealPerf@5 热力图."""
    scored_by_id = {r["weight_id"]: r for r in scored}

    # 构建 α×β 网格
    alpha_vals = sorted(set(r["alpha"] for r in scored))
    beta_vals = sorted(set(r["beta"] for r in scored))
    # γ = 1 - α - β，所以有效的 (α,β) 是 α+β ≤ 1

    matrix = np.full((len(alpha_vals), len(beta_vals)), np.nan)

    for r in scored:
        ai = alpha_vals.index(r["alpha"])
        bi = beta_vals.index(r["beta"])
        matrix[ai, bi] = r["AvgRealPerf@5"]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0.55, vmax=0.80)

    # 标注数值
    for i in range(len(alpha_vals)):
        for j in range(len(beta_vals)):
            v = matrix[i, j]
            if not np.isnan(v):
                text_color = "white" if v < 0.70 else "black"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=7, color=text_color, fontweight="bold")
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=7, color="gray")

    ax.set_xticks(range(len(beta_vals)))
    ax.set_yticks(range(len(alpha_vals)))
    ax.set_xticklabels([f"{b:.1f}" for b in beta_vals], fontsize=9)
    ax.set_yticklabels([f"{a:.1f}" for a in alpha_vals], fontsize=9)
    ax.set_xlabel("β (历史绝对性能权重)", fontsize=12)
    ax.set_ylabel("α (元特征相似度权重)", fontsize=12)
    ax.set_title("(α, β) 参数空间 AvgRealPerf@5", fontsize=14, fontweight="bold", pad=15)

    # 标注无效区域
    for i, a in enumerate(alpha_vals):
        for j, b in enumerate(beta_vals):
            if a + b > 1:
                ax.text(j, i, "无效\nα+β>1", ha="center", va="center",
                        fontsize=7, color="gray", alpha=0.5)

    plt.colorbar(im, ax=ax, label="AvgRealPerf@5", shrink=0.8)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "07_weight_heatmap.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 07_weight_heatmap.png")
    return path


# ===================================================================
# 图 8: Top-K 配置数对 BestRealPerf 的影响
# ===================================================================
# ===================================================================
# 图 9: CRS vs 基线算法对比
# ===================================================================
def plot_crs_vs_baselines(scored, dataset_recs, dataset_scores, baseline_scores, random_scores):
    """绘制 CRS Top-1 / 最佳基线 / 随机采样 的跨数据集表现对比。"""
    if not baseline_scores:
        logger.warning("plot_crs_vs_baselines: 无基线数据")
        return

    # 计算各基线算法的平均分（跨数据集）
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

    # CRS 最优的 Top-1 和 Top-5
    best_r = scored[0]
    crs_top1 = best_r.get("AvgRealPerf@1", 0)
    crs_top5 = best_r.get("AvgRealPerf@5", 0)

    # 收集每个数据集的 CRS Top-1 得分
    crs_per_ds = {}
    for ds_name in dataset_recs:
        if ds_name not in dataset_scores:
            continue
        scores_map = dataset_scores[ds_name]
        configs = dataset_recs[ds_name].get(best_r["weight_id"], [])
        if configs:
            vals = [scores_map.get(c, 0.0) for c in configs[:1]]
            crs_per_ds[ds_name] = float(np.mean(vals))

    # 找最佳基线（跨数据集平均最高）
    best_bl_name = max(baseline_means, key=baseline_means.get)
    best_bl_mean = baseline_means[best_bl_name]

    # ── 绘制 ──
    fig, ax = plt.subplots(figsize=(10, 6))

    # 分组柱状图
    categories = list(baseline_means.keys())
    bl_vals = [baseline_means[k] for k in categories]
    # 按分数排序
    sorted_pairs = sorted(zip(categories, bl_vals), key=lambda x: x[1], reverse=True)
    categories = [p[0] for p in sorted_pairs]
    bl_vals = [p[1] for p in sorted_pairs]

    x = np.arange(len(categories))
    width = 0.55
    bars = ax.bar(x, bl_vals, width, color="#55A868", edgecolor="white", linewidth=0.8,
                  alpha=0.85, label="基线 (默认参数)")

    # 标注数值
    for i, (bar, v) in enumerate(zip(bars, bl_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{v:.4f}", ha="center", fontsize=9, fontweight="bold", color="#55A868")

    # CRS 和随机参考线
    ax.axhline(y=crs_top5, color="#C44E52", linestyle="-", linewidth=2,
               label=f"CRS Top-5 ({crs_top5:.4f})", zorder=5)
    ax.axhline(y=random_avg, color="#937860", linestyle="--", linewidth=1.5,
               label=f"随机采样平均 ({random_avg:.4f})", zorder=4)

    # 标注 CRS Top-1
    ax.annotate(f"CRS Top-1: {crs_top1:.4f}",
                xy=(x[-1], crs_top1), fontsize=10, color="#C44E52",
                fontweight="bold",
                xytext=(x[-1], crs_top1 + 0.04),
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.5),
                ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("AvgRealPerf (跨数据集)", fontsize=12)
    ax.set_title("CRS 推荐 vs 基线算法 vs 随机采样", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(max(0.3, min(min(bl_vals), crs_top5, random_avg) - 0.1), max(max(bl_vals), crs_top1) + 0.12)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    # 标注 CRS Top-1 提升百分比
    y_min, y_max = ax.get_ylim()
    ax.text(0.5, y_max - 0.02,
            f"CRS Top-1 相对最佳基线提升: {(crs_top1 / best_bl_mean - 1) * 100:+.2f}%"
            if best_bl_mean > 0 else "",
            ha="center", fontsize=11, color="#C44E52", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#C44E52", alpha=0.8),
            transform=ax.transData)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "09_crs_vs_baselines.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 09_crs_vs_baselines.png")
    return path


# ===================================================================
# 图 10: 基线算法 × 任务类型分组
# ===================================================================
def plot_baselines_by_task_type(dataset_scores, dataset_meta, baseline_scores):
    """绘制各基线算法在分类/回归上的表现对比。"""
    if not baseline_scores:
        return

    # 按任务类型分组
    ds_by_task = {"classification": [], "regression": []}
    for ds_name, meta in dataset_meta.items():
        tt = meta.get("task_type", "")
        if tt in ds_by_task and ds_name in dataset_scores:
            ds_by_task[tt].append(ds_name)

    # 计算每个基线在每个任务类型上的平均分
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
    path = os.path.join(PLOT_DIR, "10_baselines_by_task_type.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 10_baselines_by_task_type.png")
    return path


# ===================================================================
# 图 11: Top-5 权重 × 任务类型分组
# ===================================================================
def plot_top5_by_task_type(scored, dataset_scores, dataset_recs, dataset_meta):
    """绘制 Top-5 权重在分类/回归上的表现对比。"""
    # 按任务类型分组
    ds_by_task = {"classification": [], "regression": []}
    for ds_name, meta in dataset_meta.items():
        tt = meta.get("task_type", "")
        if tt in ds_by_task and ds_name in dataset_scores:
            ds_by_task[tt].append(ds_name)

    # Top-5 权重
    top5 = scored[:5]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    for idx, (tt_key, tt_label) in enumerate([("classification", "分类"),
                                              ("regression", "回归")]):
        ax = axes[idx]
        dss = ds_by_task.get(tt_key, [])
        if not dss:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center", transform=ax.transAxes)
            continue

        labels = [f"({r['alpha']:.0f},{r['beta']:.0f},{r['gamma']:.0f})" for r in top5]
        perfs = []
        for r in top5:
            wid = r["weight_id"]
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores.get(ds_name, {})
                configs = dataset_recs.get(ds_name, {}).get(wid, [])
                if configs:
                    vals = [scores_map.get(c, 0.0) for c in configs[:5]]
                    ds_vals.append(float(np.mean(vals)))
            perfs.append(float(np.mean(ds_vals)) if ds_vals else 0)

        x = np.arange(len(labels))
        colors = ["#C44E52", "#4C72B0", "#55A868", "#DD8452", "#937860"]
        bars = ax.bar(x, perfs, color=colors[:len(labels)], edgecolor="white",
                      linewidth=0.8, width=0.55)
        for bar, v, r in zip(bars, perfs, top5):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(f"{tt_label} ({len(dss)} 数据集)", fontsize=13, fontweight="bold")
        ax.set_ylim(0.6, 0.95)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    fig.suptitle("Top-5 最优权重 × 任务类型", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "11_top5_by_task_type.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 11_top5_by_task_type.png")
    return path


def plot_best_perf_by_k(scored, dataset_scores, dataset_recs):
    """展示 Top-1、Top-3、Top-5 的 BestRealPerf 分布."""
    strategies = [
        ("纯 S_rank (0,0,1)", scored[0]["weight_id"]),
        ("纯 S_config_quality (0,1,0)", "W_000_100_000"),
        ("纯 S_sim (1,0,0)", "W_100_000_000"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    ks = [1, 3, 5]
    colors_strat = ["#4C72B0", "#55A868", "#DD8452"]

    for idx, (sname, wid) in enumerate(strategies):
        ax = axes[idx]
        data = {k: [] for k in ks}

        for ds_name in dataset_recs:
            if ds_name not in dataset_scores:
                continue
            scores_map = dataset_scores[ds_name]
            configs = dataset_recs[ds_name].get(wid, [])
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
            ax.text(0.5, 0.5, "无可用数据\n（对应权重不存在）",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=12, color="gray")
            ax.set_title(sname, fontsize=11, fontweight="bold")
            ax.set_ylim(0.4, 1.05)
            ax.grid(True, alpha=0.3, axis="y", linestyle="--")
            continue

        bp = ax.boxplot(all_data, positions=positions, widths=0.5,
                        patch_artist=True, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="white",
                                       markeredgecolor="black", markersize=6))
        for patch, color in zip(bp["boxes"],
                                ["#4C72B0", "#55A868", "#DD8452"][:len(all_data)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(sname, fontsize=11, fontweight="bold")
        ax.set_ylim(0.4, 1.05)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    fig.suptitle("BestRealPerf@K 分布", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "08_best_perf_distribution.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ✓ 08_best_perf_distribution.png")
    return path


# ===================================================================
# 分析表格生成
# ===================================================================
def generate_tables(scored, optimal_info, dataset_scores, dataset_recs, dataset_meta,
                    baseline_scores=None, random_scores=None):
    """生成 8 张分析表，返回 dict。"""
    tables = {}

    # ── 表1: Top-10 最优权重排名 ──
    top10 = scored[:10]
    table1 = []
    for r in top10:
        table1.append({
            "rank": r["rank"],
            "weight_id": r["weight_id"],
            "alpha": r["alpha"],
            "beta": r["beta"],
            "gamma": r["gamma"],
            "AvgRealPerf@1": r.get("AvgRealPerf@1", 0),
            "AvgRealPerf@3": r.get("AvgRealPerf@3", 0),
            "AvgRealPerf@5": r.get("AvgRealPerf@5", 0),
            "BestRealPerf@5": r.get("BestRealPerf@5", 0),
            "n_datasets": r.get("n_datasets", 0),
        })
    tables["top10_ranking"] = table1

    # ── 表2: K 值敏感性 ──
    table2 = []
    for weight_id, label in [("W_000_000_100", "纯 S_rank (0,0,1)"),
                              ("W_000_100_000", "纯 S_config_quality (0,1,0)"),
                              ("W_100_000_000", "纯 S_sim (1,0,0)"),
                              ("W_040_030_030", "均衡 (0.4,0.3,0.3)"),
                              (scored[0]["weight_id"], f"最优 ({scored[0]['alpha']:.0f},{scored[0]['beta']:.0f},{scored[0]['gamma']:.0f})")]:
        r = next((x for x in scored if x["weight_id"] == weight_id), None)
        if r:
            row = {"strategy": label, "weight_id": weight_id}
            for k in [1, 3, 5]:
                row[f"AvgRealPerf@{k}"] = r.get(f"AvgRealPerf@{k}", 0)
                row[f"BestRealPerf@{k}"] = r.get(f"BestRealPerf@{k}", 0)
            table2.append(row)
    tables["k_sensitivity"] = table2

    # ── 表3: 基准策略对比 ──
    table3 = []
    # 构建 3 个维度的纯策略和最优
    pure_strategies = [
        ("纯 S_sim", "W_100_000_000"),
        ("纯 S_config_quality", "W_000_100_000"),
        ("纯 S_rank", "W_000_000_100"),
        ("均衡 (0.4,0.3,0.3)", "W_040_030_030"),
        (f"最优 ({scored[0]['alpha']:.0f},{scored[0]['beta']:.0f},{scored[0]['gamma']:.0f})", scored[0]["weight_id"]),
    ]
    for label, wid in pure_strategies:
        r = next((x for x in scored if x["weight_id"] == wid), None)
        if r:
            row = {"strategy": label, "weight_id": wid,
                   "alpha": r["alpha"], "beta": r["beta"], "gamma": r["gamma"]}
            for k in [1, 3, 5]:
                row[f"AvgRealPerf@{k}"] = r.get(f"AvgRealPerf@{k}", 0)
                row[f"BestRealPerf@{k}"] = r.get(f"BestRealPerf@{k}", 0)
            row["rank"] = r["rank"]
            table3.append(row)
    tables["baseline_comparison"] = table3

    # ── 表4: 任务类型分层表现 ──
    table4 = []
    for task_type, task_label in [("classification", "分类"), ("regression", "回归")]:
        dss = [d for d, m in dataset_meta.items()
               if m.get("task_type") == task_type and d in dataset_scores]
        if not dss:
            continue
        row = {"task_type": task_label, "n_datasets": len(dss)}
        for sname, wid in pure_strategies:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores[ds_name]
                configs = dataset_recs.get(ds_name, {}).get(wid, [])
                if configs:
                    vals = [scores_map.get(c, 0.0) for c in configs[:5]]
                    ds_vals.append(float(np.mean(vals)))
            if ds_vals:
                row[f"{sname}_AvgRealPerf@5"] = round(float(np.mean(ds_vals)), 6)
        table4.append(row)
    tables["by_task_type"] = table4

    # ── 表5: 数据规模分层表现 ──
    table5 = []
    size_labels = {"small": "小 (<1K)", "medium": "中 (1K-10K)", "large": "大 (≥10K)"}
    for bucket, label in size_labels.items():
        dss = [d for d, m in dataset_meta.items()
               if m.get("size_bucket") == bucket and d in dataset_scores]
        if not dss:
            continue
        row = {"size_bucket": label, "n_datasets": len(dss)}
        for sname, wid in pure_strategies:
            ds_vals = []
            for ds_name in dss:
                scores_map = dataset_scores[ds_name]
                configs = dataset_recs.get(ds_name, {}).get(wid, [])
                if configs:
                    vals = [scores_map.get(c, 0.0) for c in configs[:5]]
                    ds_vals.append(float(np.mean(vals)))
            if ds_vals:
                row[f"{sname}_AvgRealPerf@5"] = round(float(np.mean(ds_vals)), 6)
        table5.append(row)
    tables["by_dataset_size"] = table5

    # ── 表6: α 敏感性分析 ──
    table6 = []
    alpha_groups = defaultdict(list)
    for r in scored:
        alpha_groups[int(r["alpha"] * 10) / 10].append(r)
    for a in sorted(alpha_groups.keys()):
        group = alpha_groups[a]
        best = max(group, key=lambda x: x["AvgRealPerf@5"])
        worst = min(group, key=lambda x: x["AvgRealPerf@5"])
        avg = float(np.mean([r["AvgRealPerf@5"] for r in group]))
        table6.append({
            "alpha": a,
            "n_candidates": len(group),
            "best_AvgRealPerf@5": best["AvgRealPerf@5"],
            "best_weight_id": best["weight_id"],
            "avg_AvgRealPerf@5": round(avg, 6),
            "worst_AvgRealPerf@5": worst["AvgRealPerf@5"],
            "range_AvgRealPerf@5": round(best["AvgRealPerf@5"] - worst["AvgRealPerf@5"], 6),
        })
    tables["alpha_sensitivity"] = table6

    # ── 表7: 基线算法性能 ──
    table7 = []
    if baseline_scores:
        for algo_name, ds_map in sorted(baseline_scores.items()):
            scores = list(ds_map.values())
            if not scores:
                continue
            table7.append({
                "config_id": algo_name,
                "algo_name": algo_name.replace("BASELINE_", ""),
                "n_datasets": len(scores),
                "mean_score": round(float(np.mean(scores)), 6),
                "std_score": round(float(np.std(scores)), 6),
                "min_score": round(float(np.min(scores)), 6),
                "max_score": round(float(np.max(scores)), 6),
            })
    tables["baseline_algorithms"] = table7

    # ── 表8: CRS 推荐 vs 基线 vs 随机 对比 ──
    table8 = {"crs_top1": {}, "crs_top5": {}, "best_baseline": {}, "random_avg": {}}
    if baseline_scores and scored:
        # CRS 最优权重 Top-1 和 Top-5
        best_r = scored[0]
        table8["crs_top1"] = {
            "weight_id": best_r["weight_id"],
            "alpha": best_r["alpha"], "beta": best_r["beta"], "gamma": best_r["gamma"],
            "AvgRealPerf@1": best_r.get("AvgRealPerf@1", 0),
        }
        table8["crs_top5"] = {
            "weight_id": best_r["weight_id"],
            "AvgRealPerf@5": best_r.get("AvgRealPerf@5", 0),
        }
        # 最佳基线
        all_bl_means = []
        for algo_name, ds_map in baseline_scores.items():
            scores = [s for s in ds_map.values()]
            if scores:
                all_bl_means.append((algo_name.replace("BASELINE_", ""), float(np.mean(scores))))
        if all_bl_means:
            best = max(all_bl_means, key=lambda x: x[1])
            table8["best_baseline"] = {"algo_name": best[0], "mean_score": round(best[1], 6)}
        # 随机采样平均
        if random_scores:
            all_rand = []
            for ds_map in random_scores.values():
                all_rand.extend(ds_map.values())
            if all_rand:
                table8["random_avg"] = {"mean_score": round(float(np.mean(all_rand)), 6)}
    tables["crs_vs_baselines"] = table8

    # ── 表9: 基线算法 × 任务类型分层 ──
    table9 = []
    if baseline_scores:
        for _, ds_by_task in [("classification", "分类"), ("regression", "回归")]:  # placeholder, filled below
            pass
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
            table9.append(row)
    tables["baseline_by_task_type"] = table9

    # ── 表10: 基线算法 × 数据规模分层 ──
    table10 = []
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
            table10.append(row)
    tables["baseline_by_dataset_size"] = table10

    # ── 表11: Top-5 权重 × 任务类型 ──
    table11 = []
    top5 = scored[:5]
    task_map = {"classification": "分类", "regression": "回归"}
    for tt_key, tt_label in task_map.items():
        dss = [d for d, m in dataset_meta.items()
               if m.get("task_type") == tt_key and d in dataset_scores]
        if not dss:
            continue
        row = {"task_type": tt_label, "n_datasets": len(dss)}
        for r in top5:
            wid = r["weight_id"]
            label = f"({r['alpha']:.1f},{r['beta']:.1f},{r['gamma']:.1f})"
            vals = []
            for ds_name in dss:
                scores_map = dataset_scores.get(ds_name, {})
                configs = dataset_recs.get(ds_name, {}).get(wid, [])
                if configs:
                    v = [scores_map.get(c, 0.0) for c in configs[:5]]
                    vals.append(float(np.mean(v)))
            row[label] = round(float(np.mean(vals)), 6) if vals else 0
        table11.append(row)
    tables["top5_by_task_type"] = table11

    # ── 表12: Top-5 权重 × 数据规模 ──
    table12 = []
    size_map = {"small": "小 (<1K)", "medium": "中 (1K-10K)", "large": "大 (≥10K)"}
    for bucket, label in size_map.items():
        dss = [d for d, m in dataset_meta.items()
               if m.get("size_bucket") == bucket and d in dataset_scores]
        if not dss:
            continue
        row = {"size_bucket": label, "n_datasets": len(dss)}
        for r in top5:
            wid = r["weight_id"]
            label = f"({r['alpha']:.1f},{r['beta']:.1f},{r['gamma']:.1f})"
            vals = []
            for ds_name in dss:
                scores_map = dataset_scores.get(ds_name, {})
                configs = dataset_recs.get(ds_name, {}).get(wid, [])
                if configs:
                    v = [scores_map.get(c, 0.0) for c in configs[:5]]
                    vals.append(float(np.mean(v)))
            row[label] = round(float(np.mean(vals)), 6) if vals else 0
        table12.append(row)
    tables["top5_by_dataset_size"] = table12

    return tables


def print_tables(tables):
    """打印分析表到控制台."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("  Phase 5 分析结果")
    logger.info("=" * 80)

    # 表1: Top-10
    logger.info("")
    logger.info("  %s", "─" * 80)
    logger.info("  表1: Top-10 最优权重排名")
    logger.info("  %s", "─" * 80)
    logger.info("  %4s %-14s %5s %5s %5s  Avg@1    Avg@3    Avg@5    Best@5  数据集",
                "排名", "权重ID", "α", "β", "γ")
    logger.info("  %s", "─" * 80)
    for r in tables["top10_ranking"]:
        logger.info("  %4d %-14s %5.1f %5.1f %5.1f  %.4f %.4f %.4f %.4f  %4d",
                    r['rank'], r['weight_id'],
                    r['alpha'], r['beta'], r['gamma'],
                    r['AvgRealPerf@1'], r['AvgRealPerf@3'],
                    r['AvgRealPerf@5'], r['BestRealPerf@5'],
                    r['n_datasets'])

    # 表2: K 值敏感性
    logger.info("")
    logger.info("  %s", "─" * 80)
    logger.info("  表2: 不同策略的 K 值敏感性")
    logger.info("  %s", "─" * 80)
    logger.info("  %-22s Avg@1    Best@1   Avg@3    Best@3   Avg@5    Best@5", "策略")
    logger.info("  %s", "─" * 80)
    for r in tables["k_sensitivity"]:
        logger.info("  %-22s %.4f  %.4f  %.4f  %.4f  %.4f  %.4f",
                    r['strategy'],
                    r['AvgRealPerf@1'], r['BestRealPerf@1'],
                    r['AvgRealPerf@3'], r['BestRealPerf@3'],
                    r['AvgRealPerf@5'], r['BestRealPerf@5'])

    # 表3: 基准策略对比
    logger.info("")
    logger.info("  %s", "─" * 80)
    logger.info("  表3: 基准策略对比")
    logger.info("  %s", "─" * 80)
    logger.info("  %-22s %-10s Avg@5    Best@5   排名", "策略", "权重")
    logger.info("  %s", "─" * 80)
    for r in tables["baseline_comparison"]:
        logger.info("  %-22s (%.0f,%.0f,%.0f)  %.4f  %.4f   #%d",
                    r['strategy'], r['alpha'], r['beta'], r['gamma'],
                    r['AvgRealPerf@5'], r['BestRealPerf@5'], r['rank'])

    # 表4: 任务类型
    logger.info("")
    logger.info("  %s", "─" * 80)
    logger.info("  表4: 任务类型分层表现 (AvgRealPerf@5)")
    logger.info("  %s", "─" * 80)
    if tables["by_task_type"]:
        strategies_labels = [r["strategy"] for r in tables["baseline_comparison"]]
        hdr = "  %-12s %6s" % ("任务类型", "数据集数")
        for s in strategies_labels:
            hdr += f"  {s[:8]:>8}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["by_task_type"]:
            line = "  %-12s %6d" % (r['task_type'], r['n_datasets'])
            for s in strategies_labels:
                key = f"{s}_AvgRealPerf@5"
                if key in r:
                    line += f"  {r[key]:>8.4f}"
                else:
                    line += "  %8s" % "N/A"
            logger.info(line)

    # 表5: 数据规模
    logger.info("")
    logger.info("  %s", "─" * 80)
    logger.info("  表5: 数据规模分层表现 (AvgRealPerf@5)")
    logger.info("  %s", "─" * 80)
    if tables["by_dataset_size"]:
        hdr = "  %-14s %6s" % ("数据规模", "数据集数")
        for s in strategies_labels:
            hdr += f"  {s[:8]:>8}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["by_dataset_size"]:
            line = "  %-14s %6d" % (r['size_bucket'], r['n_datasets'])
            for s in strategies_labels:
                key = f"{s}_AvgRealPerf@5"
                if key in r:
                    line += f"  {r[key]:>8.4f}"
                else:
                    line += "  %8s" % "N/A"
            logger.info(line)

    # 表6: α 敏感性
    logger.info("")
    logger.info("  %s", "─" * 80)
    logger.info("  表6: α 敏感性分析")
    logger.info("  %s", "─" * 80)
    logger.info("  %4s %6s %12s %12s %12s %8s",
                "α", "候选数", "最佳 Avg@5", "平均 Avg@5", "最差 Avg@5", "跨度")
    logger.info("  %s", "─" * 80)
    for r in tables["alpha_sensitivity"]:
        logger.info("  %4.1f %6d %12.6f %12.6f %12.6f %8.6f",
                    r['alpha'], r['n_candidates'],
                    r['best_AvgRealPerf@5'], r['avg_AvgRealPerf@5'],
                    r['worst_AvgRealPerf@5'], r['range_AvgRealPerf@5'])

    # ── 表7: 基线算法性能 ──
    if tables.get("baseline_algorithms"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表7: 基线算法性能（默认参数，跨数据集平均）")
        logger.info("  %s", "─" * 80)
        logger.info("  %-22s %6s %10s %10s %8s %8s",
                    "基线算法", "数据集数", "平均分", "标准差", "最低", "最高")
        logger.info("  %s", "─" * 80)
        for bl in sorted(tables["baseline_algorithms"], key=lambda x: x["mean_score"], reverse=True):
            logger.info("  %-22s %6d %10.6f %10.6f %8.4f %8.4f",
                        bl["algo_name"], bl["n_datasets"],
                        bl["mean_score"], bl["std_score"],
                        bl["min_score"], bl["max_score"])

    # ── 表8: CRS vs 基线对比 ──
    crs_bl = tables.get("crs_vs_baselines", {})
    if crs_bl:
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表8: CRS 推荐 vs 基线 vs 随机采样 对比")
        logger.info("  %s", "─" * 80)
        logger.info("  方法                     AvgRealPerf")
        logger.info("  %s", "─" * 44)
        if "crs_top1" in crs_bl:
            logger.info("  CRS 最优 Top-1            %.6f", crs_bl["crs_top1"]["AvgRealPerf@1"])
        if "crs_top5" in crs_bl:
            logger.info("  CRS 最优 Top-5            %.6f", crs_bl["crs_top5"]["AvgRealPerf@5"])
        if "best_baseline" in crs_bl:
            logger.info("  最佳基线 %-15s %.6f",
                        crs_bl["best_baseline"]["algo_name"], crs_bl["best_baseline"]["mean_score"])
        if "random_avg" in crs_bl:
            logger.info("  随机采样平均              %.6f", crs_bl["random_avg"]["mean_score"])

    # ── 表9: 基线算法 × 任务类型 ──
    if tables.get("baseline_by_task_type"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表9: 基线算法 × 任务类型 (AvgRealPerf@5)")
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

    # ── 表10: 基线算法 × 数据规模 ──
    if tables.get("baseline_by_dataset_size"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表10: 基线算法 × 数据规模 (AvgRealPerf@5)")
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

    # ── 表11: Top-5 权重 × 任务类型 ──
    if tables.get("top5_by_task_type"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表11: Top-5 最优权重 × 任务类型 (AvgRealPerf@5)")
        logger.info("  %s", "─" * 80)
        top5_labels = [f"({r['alpha']:.1f},{r['beta']:.1f},{r['gamma']:.1f})" for r in tables["top10_ranking"][:5]]
        hdr = "  %-12s %6s" % ("任务类型", "数据集数")
        for lb in top5_labels:
            hdr += f"  {lb:>14}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["top5_by_task_type"]:
            line = "  %-12s %6d" % (r['task_type'], r['n_datasets'])
            for lb in top5_labels:
                val = r.get(lb, 0)
                line += f"  {val:>14.6f}"
            logger.info(line)

    # ── 表12: Top-5 权重 × 数据规模 ──
    if tables.get("top5_by_dataset_size"):
        logger.info("")
        logger.info("  %s", "─" * 80)
        logger.info("  表12: Top-5 最优权重 × 数据规模 (AvgRealPerf@5)")
        logger.info("  %s", "─" * 80)
        hdr = "  %-14s %6s" % ("数据规模", "数据集数")
        for lb in top5_labels:
            hdr += f"  {lb:>14}"
        logger.info(hdr)
        logger.info("  %s", "─" * len(hdr))
        for r in tables["top5_by_dataset_size"]:
            line = "  %-14s %6d" % (r['size_bucket'], r['n_datasets'])
            for lb in top5_labels:
                val = r.get(lb, 0)
                line += f"  {val:>14.6f}"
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
        _ssim_r = next((x for x in tables.get("k_sensitivity", []) if x.get("weight_id") == "W_100_000_000"), None)
        if _ssim_r and "best_baseline" in crs_bl:
            ssim_val = _ssim_r.get("AvgRealPerf@5", 0)
            bl_m = crs_bl["best_baseline"]["mean_score"]
            if bl_m > 0:
                logger.info("  纯 S_sim 相对最佳基线: %+.2f%%", (ssim_val / bl_m - 1) * 100)

    logger.info("")
    logger.info("=" * 80)
    logger.info("  Phase 5 分析完成！")
    logger.info("=" * 80)
    logger.info("")


# ===================================================================
# 日志初始化
# ===================================================================
def _setup_logging(config):
    """配置根日志记录器：写入带时间戳的日志文件 + console。"""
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
        parser = argparse.ArgumentParser(description="Phase 5 结果分析与可视化")
        parser.add_argument("--config", default=None)
        args = parser.parse_args()
        config = load_config(args.config)

    _setup_logging(config)

    phase4_dir = config["paths"]["phase4_dir"]
    global PLOT_DIR
    PLOT_DIR = os.path.join(phase4_dir, "plots")
    os.makedirs(PLOT_DIR, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  Phase 5: 结果分析与可视化")
    logger.info("=" * 70)

    # 1. 加载全部数据
    logger.info("  加载数据...")
    scored, optimal_info, dataset_scores, dataset_recs, dataset_meta, baseline_scores, random_scores = load_all(config)
    logger.info("  ✓ %d 组权重评分", len(scored))
    logger.info("  ✓ %d 个数据集评估", len(dataset_scores))
    logger.info("  ✓ %d 个数据集推荐", len(dataset_recs))
    logger.info("  ✓ %d 个基线算法", len(baseline_scores))
    logger.info("  ✓ %d 个随机采样配置", len(random_scores))

    # 2. 绘制图表
    logger.info("  生成图表 (%s)...", PLOT_DIR)
    plot_full_ranking(scored)
    plot_k_sensitivity(scored)
    plot_baseline_comparison(scored)
    plot_by_task_type(scored, dataset_scores, dataset_recs, dataset_meta)
    plot_by_dataset_size(scored, dataset_scores, dataset_recs, dataset_meta)
    plot_alpha_sensitivity(scored)
    plot_weight_heatmap(scored)
    plot_best_perf_by_k(scored, dataset_scores, dataset_recs)
    plot_crs_vs_baselines(scored, dataset_recs, dataset_scores, baseline_scores, random_scores)
    plot_baselines_by_task_type(dataset_scores, dataset_meta, baseline_scores)
    plot_top5_by_task_type(scored, dataset_scores, dataset_recs, dataset_meta)

    # 3. 生成分析表
    tables = generate_tables(scored, optimal_info, dataset_scores,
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
