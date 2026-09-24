"""
analyze_raw_kb.py — 原始知识库数据分布分析

分析 6 个原始 KB 源文件的 NormalizedPerformanceScore 和 RankScore 分布，
可视化 s_norm/s_rank 饱和问题的根因。

用法:
    python test_py/analyze_raw_kb.py

输出 (到 test_py/ 目录):
    fig_kb1_overview.png          源文件规模概览
    fig_kb2_norm_histogram.png    各源文件 NormalizedPerformanceScore 分布
    fig_kb3_rank_histogram.png    各源文件 RankScore 分布
    fig_kb4_per_dataset.png       每个数据集的 s_norm=1.0 占比
    fig_kb5_raw_vs_norm.png       原始性能 vs 归一化分数散点图
    fig_kb6_summary.png           汇总统计表 + 全局分析
"""

import os, sys, math, json, time
from collections import Counter, defaultdict, OrderedDict
import numpy as np

import ijson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import matplotlib.gridspec as gridspec

plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

TEST_PY = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(TEST_PY, "../../../DATA/raw_sources")
OUT = TEST_PY

SOURCES = [
    "AutoSklearn_Processed",
    "ExploringOne_Processed",
    "hpobench_Processed",
    "PMLB_Processed",
    "TabRepo_Processed",
    "WHY_Processed",
]

SOURCE_LABELS = {
    "AutoSklearn_Processed": "AutoSklearn",
    "ExploringOne_Processed": "ExploringOne",
    "hpobench_Processed": "HPOBench",
    "PMLB_Processed": "PMLB",
    "TabRepo_Processed": "TabRepo",
    "WHY_Processed": "WHY",
}

# 颜色方案（每个源文件固定颜色）
SOURCE_COLORS = {
    "AutoSklearn_Processed": "#2196F3",
    "ExploringOne_Processed": "#FF9800",
    "hpobench_Processed": "#4CAF50",
    "PMLB_Processed": "#E91E63",
    "TabRepo_Processed": "#9C27B0",
    "WHY_Processed": "#00BCD4",
}

# 归一化分数直方图分桶 (0~1, 步长 0.02 → 50 桶)
NORM_BINS = 50
NORM_RANGE = (0.0, 1.0)

# 散点图每个源文件采样数
SCATTER_SAMPLE = 5000

# 二维直方图精度 (20x20)
HEATMAP_BINS = 20


def stream_source(filepath):
    """
    用 ijson 流式解析 JSON 数组，逐个 yield 记录。
    处理 Decimal 到 float 的转换。
    """
    with open(filepath, "rb") as f:
        parser = ijson.items(f, "item")
        for item in parser:
            # 确保所有数值为 float
            for key in ("NormalizedPerformanceScore", "RankScore", "performance_score"):
                if key in item and item[key] is not None:
                    item[key] = float(item[key])
            yield item


def collect_stats():
    """
    遍历 6 个源文件，收集所有统计信息。
    使用内存高效方式（计数器 + 直方图 + 采样）。
    """
    all_stats = OrderedDict()

    for src_name in SOURCES:
        src_label = SOURCE_LABELS[src_name]
        filepath = os.path.join(RAW_DIR, f"1{src_name}.json")
        if not os.path.exists(filepath):
            print(f"  [✗] 文件不存在: {filepath}")
            continue

        print(f"\n  ▶ {src_label} ({src_name})")
        print(f"    文件: {filepath}")
        t0 = time.time()

        # ---- 统计量 ----
        total = 0
        datasets = set()
        algorithms = set()
        metrics = set()

        # 直方图
        norm_hist = np.zeros(NORM_BINS, dtype=np.int64)
        rank_hist = np.zeros(NORM_BINS, dtype=np.int64)
        norm_rank_2d = np.zeros((HEATMAP_BINS, HEATMAP_BINS), dtype=np.int64)

        # 每个数据集的 (total, norm1_count, norm_sum)
        ds_stats = defaultdict(lambda: {"total": 0, "norm1": 0, "norm_sum": 0.0, "rank1": 0})

        # 每个数据集 × 算法的 norm1 计数（用于热力图）
        ds_algo_norm1 = defaultdict(lambda: defaultdict(int))

        # 原始性能采样（用于散点图）
        raw_sample = []

        # 性能分数范围
        perf_min, perf_max = float("inf"), float("-inf")

        # ---- 流式遍历 ----
        for item in stream_source(filepath):
            total += 1

            ds_id = item.get("dataset_id", "UNKNOWN")
            algo = item.get("algorithm", "UNKNOWN")
            metric = item.get("metric", "UNKNOWN")
            norm = item.get("NormalizedPerformanceScore", 0.0)
            rank = item.get("RankScore", 0.0)
            perf = item.get("performance_score", None)

            datasets.add(ds_id)
            algorithms.add(algo)
            metrics.add(metric)

            # 归一化分数直方图
            bin_idx = min(int(norm * NORM_BINS), NORM_BINS - 1)
            norm_hist[bin_idx] += 1

            # RankScore 直方图
            bin_idx_r = min(int(rank * NORM_BINS), NORM_BINS - 1)
            rank_hist[bin_idx_r] += 1

            # 二维直方图
            bi = min(int(norm * HEATMAP_BINS), HEATMAP_BINS - 1)
            bj = min(int(rank * HEATMAP_BINS), HEATMAP_BINS - 1)
            norm_rank_2d[bi, bj] += 1

            # 数据集级统计
            ds = ds_stats[ds_id]
            ds["total"] += 1
            ds["norm_sum"] += norm
            if norm >= 1.0:
                ds["norm1"] += 1
            if rank >= 1.0:
                ds["rank1"] += 1

            # 数据集 × 算法 norm1 统计
            if norm >= 1.0:
                ds_algo_norm1[ds_id][algo] += 1

            # 原始性能采样（每 1000 条采 1 条，每个源最多 5000 条）
            if total % 1000 == 0 and len(raw_sample) < SCATTER_SAMPLE:
                if perf is not None:
                    raw_sample.append((float(perf), norm))

            # 性能范围
            if perf is not None:
                pf = float(perf)
                if pf < perf_min: perf_min = pf
                if pf > perf_max: perf_max = pf

            # 进度提示
            if total % 500000 == 0:
                elapsed = time.time() - t0
                print(f"      已处理 {total:,} 条... ({elapsed:.0f}s)", flush=True)

        elapsed = time.time() - t0
        print(f"    [✓] {total:,} 条, {len(datasets)} 数据集, "
              f"{len(algorithms)} 算法, 耗时 {elapsed:.0f}s")

        # ---- 分析数据集饱和情况 ----
        # ds_saturation: list of (ds_name, total, norm1_count, norm1_pct)
        ds_saturation = []
        for ds_id, st in ds_stats.items():
            pct = st["norm1"] / st["total"] * 100 if st["total"] > 0 else 0
            ds_saturation.append((ds_id, st["total"], st["norm1"], pct, st["rank1"]))

        ds_saturation.sort(key=lambda x: -x[2])  # 按 norm1 数量降序

        # norm1 占比分布
        sat_bins = [0, 1, 5, 10, 20, 30, 50, 70, 90, 99, 100, 101]
        sat_labels = ["0%", "0-1%", "1-5%", "5-10%", "10-20%",
                      "20-30%", "30-50%", "50-70%", "70-90%",
                      "90-99%", "99-100%", "=100%"]
        sat_hist = {lbl: 0 for lbl in sat_labels}
        for _, _, _, pct, _ in ds_saturation:
            for (l, r), lbl in zip(zip(sat_bins[:-1], sat_bins[1:]), sat_labels):
                if l <= pct < r:
                    sat_hist[lbl] += 1
                    break

        # 统计 norm1 > 0 的数据集数
        ds_with_norm1 = sum(1 for _, _, n1, _, _ in ds_saturation if n1 > 0)
        ds_all_norm1 = sum(1 for _, _, n1, _, _ in ds_saturation if n1 == total)

        all_stats[src_name] = {
            "label": src_label,
            "total_records": total,
            "n_datasets": len(datasets),
            "n_algorithms": len(algorithms),
            "algorithms": algorithms,  # store for summary
            "norm_hist": norm_hist,
            "rank_hist": rank_hist,
            "norm_rank_2d": norm_rank_2d,
            "ds_stats": ds_stats,
            "ds_saturation": ds_saturation,
            "ds_algo_norm1": ds_algo_norm1,
            "raw_sample": raw_sample,
            "perf_min": perf_min if perf_min != float("inf") else 0,
            "perf_max": perf_max if perf_max != float("-inf") else 0,
            "sat_hist": sat_hist,
            "ds_with_norm1": ds_with_norm1,
            "ds_all_norm1": ds_all_norm1,
            "metrics": metrics,
        }

        # 简要汇报
        norm1_total = sum(st["norm1"] for st in ds_stats.values())
        norm1_pct = norm1_total / total * 100 if total else 0
        print(f"      NormalizedScore=1.0 记录: {norm1_total:,}/{total:,} ({norm1_pct:.1f}%)")
        print(f"      数据集含至少 1 条 norm=1.0: {ds_with_norm1}/{len(datasets)}")
        print(f"      数据集全部记录 norm=1.0: {ds_all_norm1}/{len(datasets)}")

    return all_stats


def fig1_overview(all_stats):
    """图1: 源文件规模概览（记录数、数据集数、算法数）"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    labels = [s["label"] for s in all_stats.values()]
    x = np.arange(len(labels))
    colors = [SOURCE_COLORS[k] for k in all_stats.keys()]
    width = 0.6

    # 子图1: 记录数
    ax = axes[0]
    vals = [s["total_records"] for s in all_stats.values()]
    bars = ax.bar(x, vals, width, color=colors, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{v/1e6:.2f}M" if v > 1e6 else f"{v/1e3:.0f}K",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("记录数")
    ax.set_title("各源文件记录数")
    ax.grid(True, alpha=0.2, axis="y")

    # 子图2: 数据集数
    ax = axes[1]
    vals = [s["n_datasets"] for s in all_stats.values()]
    bars = ax.bar(x, vals, width, color=colors, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                str(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("数据集数")
    ax.set_title("各源文件数据集数")
    ax.grid(True, alpha=0.2, axis="y")

    # 子图3: 算法类型数
    ax = axes[2]
    vals = [s["n_algorithms"] for s in all_stats.values()]
    bars = ax.bar(x, vals, width, color=colors, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                str(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("算法类型数")
    ax.set_title("各源文件算法类型数")
    ax.grid(True, alpha=0.2, axis="y")

    fig.suptitle("图1: 原始知识库源文件规模概览", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kb1_overview.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig_kb1_overview.png")


def fig2_norm_histogram(all_stats):
    """图2: 各源文件 NormalizedPerformanceScore 分布"""
    n = len(all_stats)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), squeeze=False)

    bin_edges = np.linspace(NORM_RANGE[0], NORM_RANGE[1], NORM_BINS + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    for idx, (src_name, stats) in enumerate(all_stats.items()):
        ax = axes[idx // 3][idx % 3]
        color = SOURCE_COLORS[src_name]

        # 绘制直方图
        hist = stats["norm_hist"]
        total = stats["total_records"]

        ax.bar(bin_centers, hist / total * 100, width=0.02,
               color=color, alpha=0.8, edgecolor="white", linewidth=0.3)

        # 标注 1.0 处的记录占比
        norm1_bin = NORM_BINS - 1
        norm1_pct = hist[norm1_bin] / total * 100 if total else 0
        ax.annotate(f"{norm1_pct:.1f}%", xy=(0.99, norm1_pct),
                    xytext=(0.7, norm1_pct * 0.7),
                    arrowprops=dict(arrowstyle="->", color="red"),
                    fontsize=10, color="red", fontweight="bold",
                    ha="center")

        # 标注第二个高分桶（次优）
        if NORM_BINS >= 2:
            near1_pct = hist[NORM_BINS - 2] / total * 100 if total else 0
            if near1_pct > 1:
                ax.annotate(f"{near1_pct:.1f}%", xy=(0.97, near1_pct),
                            xytext=(0.8, near1_pct * 1.3),
                            arrowprops=dict(arrowstyle="->", color="orange"),
                            fontsize=8, color="orange", ha="center")

        ax.set_xlabel("NormalizedPerformanceScore")
        ax.set_ylabel("占比 (%)")
        ax.set_title(f"{stats['label']} (共{total:,}条)")
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, alpha=0.2, axis="y")
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))

    for idx in range(len(all_stats), 6):
        axes[idx // 3][idx % 3].set_visible(False)

    fig.suptitle("图2: 各源文件 NormalizedPerformanceScore 分布",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kb2_norm_histogram.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig_kb2_norm_histogram.png")


def fig3_rank_histogram(all_stats):
    """图3: 各源文件 RankScore 分布"""
    n = len(all_stats)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), squeeze=False)

    bin_edges = np.linspace(NORM_RANGE[0], NORM_RANGE[1], NORM_BINS + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    for idx, (src_name, stats) in enumerate(all_stats.items()):
        ax = axes[idx // 3][idx % 3]
        color = SOURCE_COLORS[src_name]

        hist = stats["rank_hist"]
        total = stats["total_records"]

        ax.bar(bin_centers, hist / total * 100, width=0.02,
               color=color, alpha=0.8, edgecolor="white", linewidth=0.3)

        # 标注 1.0 处
        rank1_bin = NORM_BINS - 1
        rank1_pct = hist[rank1_bin] / total * 100 if total else 0
        ax.annotate(f"{rank1_pct:.1f}%", xy=(0.99, rank1_pct),
                    xytext=(0.7, rank1_pct * 0.7),
                    arrowprops=dict(arrowstyle="->", color="red"),
                    fontsize=10, color="red", fontweight="bold",
                    ha="center")

        # 标注 0 处
        zero_pct = hist[0] / total * 100 if total else 0
        if zero_pct > 1:
            ax.annotate(f"{zero_pct:.1f}%", xy=(0.01, zero_pct),
                        xytext=(0.15, zero_pct * 0.7),
                        arrowprops=dict(arrowstyle="->", color="blue"),
                        fontsize=8, color="blue", ha="center")

        ax.set_xlabel("RankScore")
        ax.set_ylabel("占比 (%)")
        ax.set_title(f"{stats['label']} (共{total:,}条)")
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, alpha=0.2, axis="y")
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))

    for idx in range(len(all_stats), 6):
        axes[idx // 3][idx % 3].set_visible(False)

    fig.suptitle("图3: 各源文件 RankScore 分布",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kb3_rank_histogram.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig_kb3_rank_histogram.png")


def fig4_per_dataset_saturation(all_stats):
    """图4: 每个数据集的 s_norm=1.0 占比分析"""
    # 收集所有数据集的饱和率
    all_ds_data = []  # (source_label, ds_name, total, norm1, norm1_pct)
    for src_name, stats in all_stats.items():
        label = stats["label"]
        for ds_name, st in stats["ds_stats"].items():
            pct = st["norm1"] / st["total"] * 100 if st["total"] > 0 else 0
            all_ds_data.append((label, ds_name, st["total"], st["norm1"], pct))

    # 按源文件分组
    by_source = defaultdict(list)
    for item in all_ds_data:
        by_source[item[0]].append(item)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), squeeze=False)

    for idx, (src_name, stats) in enumerate(all_stats.items()):
        ax = axes[idx // 3][idx % 3]
        label = stats["label"]
        color = SOURCE_COLORS[src_name]

        ds_list = by_source[label]
        if not ds_list:
            ax.set_visible(False)
            continue

        # 按 norm1_pct 排序
        ds_list.sort(key=lambda x: x[4])

        # 取前 60 个数据集（太多会拥挤）
        ds_show = ds_list
        if len(ds_show) > 80:
            # 均匀采样 80 个
            indices = np.linspace(0, len(ds_show)-1, 80, dtype=int)
            ds_show = [ds_show[i] for i in indices]

        names = [d[1] for d in ds_show]
        pcts = [d[4] for d in ds_show]

        # 水平条形图
        y = np.arange(len(ds_show))
        colors_bar = ["#E91E63" if p >= 99.9 else "#FF9800" if p >= 50
                      else "#2196F3" for p in pcts]
        ax.barh(y, pcts, height=0.7, color=colors_bar, alpha=0.8)

        # 标记 50% 线
        ax.axvline(x=50, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)

        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=3)
        ax.set_xlabel("s_norm=1.0 占比 (%)")
        ax.set_title(f"{label} ({len(ds_list)} 数据集)")
        ax.set_xlim(-2, 102)
        ax.grid(True, alpha=0.2, axis="x")

        # 统计信息
        n_all_norm1 = sum(1 for d in ds_list if d[4] >= 99.9)
        n_over50 = sum(1 for d in ds_list if d[4] >= 50)
        ax.text(0.98, 0.02,
                f"全饱和: {n_all_norm1}/{len(ds_list)}\n"
                f">50%: {n_over50}/{len(ds_list)}",
                transform=ax.transAxes, fontsize=9, verticalalignment="bottom",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    fig.suptitle("图4: 每个数据集的 s_norm=1.0 占比\n（红色=全饱和, 橙色=>50%, 蓝色=<50%）",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kb4_per_dataset.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig_kb4_per_dataset.png")


def fig5_raw_vs_norm(all_stats):
    """图5: 原始性能分数 vs 归一化分数散点图"""
    n = len(all_stats)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), squeeze=False)

    for idx, (src_name, stats) in enumerate(all_stats.items()):
        ax = axes[idx // 3][idx % 3]
        color = SOURCE_COLORS[src_name]

        samples = stats["raw_sample"]
        if not samples:
            ax.set_visible(False)
            continue

        raw_vals = np.array([s[0] for s in samples])
        norm_vals = np.array([s[1] for s in samples])

        # 散点图（低透明度）
        ax.scatter(raw_vals, norm_vals, s=2, alpha=0.3, color=color)

        # 水平密度条（右侧）：显示 norm=1.0 的堆积情况
        norm1_count = np.sum(norm_vals >= 0.999)
        ax.text(0.95, 0.95, f"norm≥0.999: {norm1_count}/{len(samples)}",
                transform=ax.transAxes, fontsize=9, verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        ax.set_xlabel("原始性能分数")
        ax.set_ylabel("NormalizedPerformanceScore")
        ax.set_title(f"{stats['label']} (采样 {len(samples)} 条)")
        ax.set_ylim(-0.02, 1.08)
        ax.grid(True, alpha=0.2)

        # 标注 1.0 横线
        ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.4, linewidth=0.8)

    for idx in range(len(all_stats), 6):
        axes[idx // 3][idx % 3].set_visible(False)

    fig.suptitle("图5: 原始性能分数 vs NormalizedPerformanceScore",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kb5_raw_vs_norm.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig_kb5_raw_vs_norm.png")


def fig6_summary(all_stats):
    """图6: 最终汇总可视化（核心指标表 + 饱和分析 + (norm,rank) 热力图）"""
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(4, 3, figure=fig, height_ratios=[1.2, 1, 1, 1],
                           hspace=0.3, wspace=0.3)

    # ========= 1. 核心统计表 (跨第1行) =========
    ax_table = fig.add_subplot(gs[0, :])
    ax_table.axis("off")

    col_labels = ["源文件", "记录数", "数据集数", "算法数",
                  "norm=1.0\n记录数", "norm=1.0\n占比",
                  "全饱和\n数据集", "≥50%饱和\n数据集"]
    cell_data = []
    highlight_rows = []
    grand_total = {"rec": 0, "ds_all": set(), "algo_all": set(),
                   "norm1": 0, "ds_norm1_all": 0, "ds_norm1_50": 0}

    for src_name in SOURCES:
        if src_name not in all_stats:
            continue
        s = all_stats[src_name]
        total_rec = s["total_records"]
        norm1_total = sum(st["norm1"] for st in s["ds_stats"].values())
        norm1_pct = norm1_total / total_rec * 100 if total_rec else 0

        ds_all = s["n_datasets"]
        ds_norm1_all_n = sum(1 for _, ds_st in s["ds_stats"].items()
                             if ds_st["norm1"] == ds_st["total"])
        ds_norm1_50_n = sum(1 for _, ds_st in s["ds_stats"].items()
                            if ds_st["norm1"] / max(ds_st["total"], 1) * 100 >= 50)

        cell_data.append([
            SOURCE_LABELS.get(src_name, src_name),
            f"{total_rec:,}",
            str(ds_all),
            str(s["n_algorithms"]),
            f"{norm1_total:,}",
            f"{norm1_pct:.1f}%",
            f"{ds_norm1_all_n}/{ds_all}",
            f"{ds_norm1_50_n}/{ds_all}",
        ])

        grand_total["rec"] += total_rec
        grand_total["ds_all"].update(s["ds_stats"].keys())
        grand_total["algo_all"].update(
            a for ds_st in s["ds_algo_norm1"].values()
            for a in ds_st.keys()
        )
        grand_total["norm1"] += norm1_total
        grand_total["ds_norm1_all"] += ds_norm1_all_n
        grand_total["ds_norm1_50"] += ds_norm1_50_n

    # 汇总行
    norm1_pct_total = grand_total["norm1"] / grand_total["rec"] * 100 if grand_total["rec"] else 0
    cell_data.append([
        "总计",
        f"{grand_total['rec']:,}",
        str(len(grand_total["ds_all"])),
        str(len(grand_total["algo_all"])),
        f"{grand_total['norm1']:,}",
        f"{norm1_pct_total:.1f}%",
        f"{grand_total['ds_norm1_all']}/?",
        f"{grand_total['ds_norm1_50']}/?",
    ])

    tbl = ax_table.table(cellText=cell_data, colLabels=col_labels,
                         loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)

    # 表头上色
    for j in range(len(col_labels)):
        cell = tbl[0, j]
        cell.set_facecolor("#1976D2")
        cell.set_text_props(color="white", weight="bold")

    # 汇总行上色
    last_row = len(cell_data)
    for j in range(len(col_labels)):
        cell = tbl[last_row, j]
        cell.set_facecolor("#E8F5E9")
        cell.set_text_props(weight="bold")

    ax_table.set_title("原始知识库核心统计汇总", fontsize=13, fontweight="bold", pad=10)

    # ========= 2. 全局 (norm, rank) 二维热力图 =========
    ax_heat = fig.add_subplot(gs[1, :2])
    global_2d = np.zeros((HEATMAP_BINS, HEATMAP_BINS), dtype=np.int64)
    for s in all_stats.values():
        global_2d += s["norm_rank_2d"]

    global_2d_pct = global_2d / global_2d.sum() * 100 if global_2d.sum() > 0 else global_2d
    im = ax_heat.imshow(global_2d_pct, cmap="YlOrRd", aspect="auto",
                        origin="lower", vmin=0)

    # 标注数值
    for i in range(HEATMAP_BINS):
        for j in range(HEATMAP_BINS):
            val = global_2d_pct[i, j]
            if val > 0.5:
                color = "white" if val > global_2d_pct.max() * 0.6 else "black"
                ax_heat.text(j, i, f"{val:.1f}%", ha="center", va="center",
                             fontsize=7, color=color)

    ax_heat.set_xlabel("RankScore (分桶)")
    ax_heat.set_ylabel("NormalizedPerformanceScore (分桶)")
    ax_heat.set_title("(NormalizedPerformanceScore, RankScore) 联合分布")

    tick_labels = [f"{i/HEATMAP_BINS:.1f}" for i in range(HEATMAP_BINS)]
    ax_heat.set_xticks(range(HEATMAP_BINS))
    ax_heat.set_yticks(range(HEATMAP_BINS))
    ax_heat.set_xticklabels(tick_labels, fontsize=6, rotation=45)
    ax_heat.set_yticklabels(tick_labels, fontsize=6)

    cbar = fig.colorbar(im, ax=ax_heat, shrink=0.8)
    cbar.set_label("占比 (%)")

    # ========= 3. 右上: 饱和度分布饼图/条形图 =========
    ax_sat = fig.add_subplot(gs[1, 2])
    sat_bins_names = ["0%", "0-1%", "1-5%", "5-20%", "20-50%", "50-90%", "90-99%", "99-100%", "=100%"]
    sat_bins_ranges = [(0, 0), (0, 1), (1, 5), (5, 20), (20, 50), (50, 90), (90, 99), (99, 100), (100, 101)]
    sat_global = Counter()
    for s in all_stats.values():
        for _, total, n1, pct, _ in s["ds_saturation"]:
            for (lo, hi), name in zip(sat_bins_ranges, sat_bins_names):
                if lo <= pct < hi:
                    sat_global[name] += 1
                    break

    labels_sat = []
    sizes_sat = []
    colors_sat = []
    color_map = {
        "0%": "#eeeeee", "0-1%": "#bbdefb", "1-5%": "#90caf9",
        "5-20%": "#64b5f6", "20-50%": "#ffcc80", "50-90%": "#ffb74d",
        "90-99%": "#ff8a65", "99-100%": "#e57373", "=100%": "#f44336",
    }
    for name in sat_bins_names:
        cnt = sat_global.get(name, 0)
        if cnt > 0:
            labels_sat.append(f"{name}\n({cnt})")
            sizes_sat.append(cnt)
            colors_sat.append(color_map.get(name, "#ccc"))

    wedges, texts = ax_sat.pie(sizes_sat, labels=labels_sat,
                                colors=colors_sat, startangle=90,
                                textprops={"fontsize": 7})
    ax_sat.set_title("数据集按 s_norm=1.0 占比分布")

    # ========= 4. 第二行: 各源记录占比饼图 =========
    ax_rec = fig.add_subplot(gs[2, 0])
    labels_rec = []
    sizes_rec = []
    colors_rec = []
    for src_name in SOURCES:
        if src_name in all_stats:
            labels_rec.append(all_stats[src_name]["label"])
            sizes_rec.append(all_stats[src_name]["total_records"])
            colors_rec.append(SOURCE_COLORS[src_name])

    wedges_rec, texts_rec, autotexts_rec = ax_rec.pie(
        sizes_rec, labels=labels_rec, colors=colors_rec,
        autopct="%1.1f%%", startangle=90, textprops={"fontsize": 8})
    ax_rec.set_title("各源文件记录数占比")

    # ========= 5. 第二行: 各源 norm=1.0 绝对数量对比 =========
    ax_bar = fig.add_subplot(gs[2, 1])
    labels_bar = [all_stats[s]["label"] if s in all_stats else s for s in SOURCES if s in all_stats]
    xb = np.arange(len(labels_bar))
    total_vals = [all_stats[s]["total_records"] for s in SOURCES if s in all_stats]
    norm1_vals = [sum(st["norm1"] for st in all_stats[s]["ds_stats"].values())
                  for s in SOURCES if s in all_stats]
    colors_b = [SOURCE_COLORS[s] for s in SOURCES if s in all_stats]

    width = 0.35
    ax_bar.bar(xb - width/2, total_vals, width, label="总记录数", color="gray", alpha=0.4)
    bars_n1 = ax_bar.bar(xb + width/2, norm1_vals, width, label="norm=1.0", color=colors_b, alpha=0.8)
    for bar, v in zip(bars_n1, norm1_vals):
        pct = v / total_vals[len(bars_n1)//len(norm1_vals) if len(norm1_vals) > 0 else 0] * 100
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{v/1e6:.2f}M" if v > 1e6 else f"{v/1e3:.1f}K",
                    ha="center", va="bottom", fontsize=7)
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(labels_bar, rotation=30, ha="right", fontsize=8)
    ax_bar.set_ylabel("记录数")
    ax_bar.set_title("总记录数 vs norm=1.0 记录数")
    ax_bar.legend(fontsize=8)
    ax_bar.grid(True, alpha=0.2, axis="y")

    # ========= 6. 第二行: 各源 norm=1.0 占比柱状图 =========
    ax_pct = fig.add_subplot(gs[2, 2])
    labels_pct = [all_stats[s]["label"] if s in all_stats else s for s in SOURCES if s in all_stats]
    norm1_pct_vals = []
    for s in SOURCES:
        if s in all_stats:
            n1 = sum(st["norm1"] for st in all_stats[s]["ds_stats"].values())
            n1_pct = n1 / all_stats[s]["total_records"] * 100
            norm1_pct_vals.append(n1_pct)

    colors_pct = [SOURCE_COLORS[s] for s in SOURCES if s in all_stats]
    bars_pct = ax_pct.bar(range(len(labels_pct)), norm1_pct_vals,
                          color=colors_pct, edgecolor="white", alpha=0.8)
    for bar, v in zip(bars_pct, norm1_pct_vals):
        ax_pct.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax_pct.set_xticks(range(len(labels_pct)))
    ax_pct.set_xticklabels(labels_pct, rotation=30, ha="right", fontsize=8)
    ax_pct.set_ylabel("占比 (%)")
    ax_pct.set_title("各源文件 norm=1.0 占比")
    ax_pct.set_ylim(0, 105)
    ax_pct.grid(True, alpha=0.2, axis="y")

    # ========= 7-8. 第三行: 最饱和/最不饱和数据集 =========
    # 收集所有数据集的 saturation
    all_ds_sat = []  # (ds_name, source_label, total, n1, pct)
    for src_name, s in all_stats.items():
        for ds_name, st in s["ds_stats"].items():
            pct = st["norm1"] / st["total"] * 100 if st["total"] > 0 else 0
            all_ds_sat.append((ds_name, s["label"], st["total"], st["norm1"], pct))

    # 最饱和（按 pct 降序，排除总记录 < 50 的）
    all_ds_sat_valid = [d for d in all_ds_sat if d[2] >= 50]
    top_sat = sorted(all_ds_sat_valid, key=lambda x: -x[4])[:15]
    bottom_sat = sorted(all_ds_sat_valid, key=lambda x: x[4])[:15]

    ax_top = fig.add_subplot(gs[3, :2])
    names_top = [f"{d[0][:25]}" for d in top_sat]
    pcts_top = [d[4] for d in top_sat]
    colors_top = [SOURCE_COLORS.get(
        [k for k, v in SOURCE_LABELS.items() if v == d[1]][0], "#999")
        for d in top_sat]

    yt = np.arange(len(names_top))
    ax_top.barh(yt, pcts_top, height=0.6, color=colors_top, alpha=0.8)
    for i, (d, p) in enumerate(zip(top_sat, pcts_top)):
        ax_top.text(p + 0.5, i, f"{d[2]:,}条 ({d[1]})",
                    va="center", fontsize=7)
    ax_top.set_yticks(yt)
    ax_top.set_yticklabels(names_top, fontsize=8)
    ax_top.set_xlabel("s_norm=1.0 占比 (%)")
    ax_top.set_title(f"最饱和数据集 TOP-15（s_norm=1.0 占比最高）")
    ax_top.set_xlim(-2, 105)
    ax_top.grid(True, alpha=0.2, axis="x")

    ax_bot = fig.add_subplot(gs[3, 2])
    names_bot = [f"{d[0][:25]}" for d in bottom_sat]
    pcts_bot = [d[4] for d in bottom_sat]
    colors_bot = [SOURCE_COLORS.get(
        [k for k, v in SOURCE_LABELS.items() if v == d[1]][0], "#999")
        for d in bottom_sat]

    yb = np.arange(len(names_bot))
    ax_bot.barh(yb, pcts_bot, height=0.6, color=colors_bot, alpha=0.8)
    for i, (d, p) in enumerate(zip(bottom_sat, pcts_bot)):
        ax_bot.text(p + 0.5, i, f"{d[2]:,}条 ({d[1]})",
                    va="center", fontsize=7)
    ax_bot.set_yticks(yb)
    ax_bot.set_yticklabels(names_bot, fontsize=7)
    ax_bot.set_xlabel("s_norm=1.0 占比 (%)")
    ax_bot.set_title(f"最不饱和数据集 TOP-15（s_norm=1.0 占比最低）")
    ax_bot.set_xlim(-2, 105)
    ax_bot.grid(True, alpha=0.2, axis="x")

    fig.suptitle("图6: 知识库汇总分析", fontsize=16, y=1.01, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kb6_summary.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig_kb6_summary.png")


def print_summary(all_stats):
    """打印文本汇总"""
    print("\n" + "=" * 70)
    print("  原始知识库分析汇总报告")
    print("=" * 70)

    grand_total = 0
    grand_norm1 = 0
    grand_datasets = set()
    grand_algorithms = set()

    for src_name in SOURCES:
        if src_name not in all_stats:
            continue
        s = all_stats[src_name]
        grand_total += s["total_records"]
        grand_datasets.update(d for d in s["ds_stats"].keys())
        grand_algorithms.update(s["algorithms"])

        norm1 = sum(st["norm1"] for st in s["ds_stats"].values())
        grand_norm1 += norm1

        print(f"\n  {s['label']}:")
        print(f"    记录数: {s['total_records']:,}")
        print(f"    数据集: {s['n_datasets']}")
        print(f"    算法: {s['n_algorithms']}")
        print(f"    norm=1.0: {norm1:,} ({norm1/s['total_records']*100:.1f}%)")
        print(f"    含 norm=1.0 数据集: {s['ds_with_norm1']}/{s['n_datasets']}")
        print(f"    全饱和数据集: {s['ds_all_norm1']}/{s['n_datasets']}")

        # 饱和度分布
        sat = s["sat_hist"]
        print(f"    饱和度分布:")
        for k, v in sorted(sat.items()):
            if v > 0:
                print(f"      {k}: {v} 个数据集")

        # (1.0, 1.0) 占比
        norm_rank_2d = s["norm_rank_2d"]
        perfect_pair = norm_rank_2d[-1, -1]
        total = s["total_records"]
        print(f"    (norm=1.0, rank=1.0) 同时出现的记录: "
              f"{perfect_pair:,}/{total:,} ({perfect_pair/total*100:.1f}%)")

    print(f"\n  {'=' * 50}")
    print(f"  全局汇总:")
    print(f"    总记录数: {grand_total:,}")
    print(f"    总数据集数: {len(grand_datasets)}")
    print(f"    总算法类型数: {len(grand_algorithms)}")
    print(f"    总 norm=1.0 记录: {grand_norm1:,} "
          f"({grand_norm1/grand_total*100:.1f}%)")
    print(f"  {'=' * 50}")

    print(f"\n  结论:")
    print(f"    KB 中 {grand_norm1/grand_total*100:.1f}% 的记录 NormalizedPerformanceScore=1.0。")
    print(f"    这些记录在 CRS 计算中使 β 和 γ 权重完全失效，")
    print(f"    导致 CRS = α·s_sim + (1-α)，仅 α 有效。")
    print(f"    这是 11550→~80 去重塌缩的根本原因。")


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=" * 70)
    print("  原始知识库数据分布分析")
    print("  遍历 6 个源文件 (总量 ~5.7GB)，流式统计...")
    print("=" * 70)

    t_start = time.time()

    # Phase 1: 收集统计信息
    print("\n[Phase 1] 收集统计信息...")
    all_stats = collect_stats()

    # Phase 2: 生成可视化
    print(f"\n[Phase 2] 生成可视化 ({len(all_stats)} 个源文件)...")
    fig1_overview(all_stats)
    fig2_norm_histogram(all_stats)
    fig3_rank_histogram(all_stats)
    fig4_per_dataset_saturation(all_stats)
    fig5_raw_vs_norm(all_stats)
    fig6_summary(all_stats)

    # Phase 3: 打印汇总
    print(f"\n[Phase 3] 打印汇总...")
    print_summary(all_stats)

    total_time = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"  全部完成！总耗时: {int(total_time//60)}分{int(total_time%60)}秒")
    print(f"  图表保存至: {OUT}")
    for name in ["fig_kb1_overview.png", "fig_kb2_norm_histogram.png",
                 "fig_kb3_rank_histogram.png", "fig_kb4_per_dataset.png",
                 "fig_kb5_raw_vs_norm.png", "fig_kb6_summary.png"]:
        print(f"    {name}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
