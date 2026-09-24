#!/usr/bin/env python3
"""
3.指标的分布情况/analyze_distribution.py

分析知识库中三个核心指标的分布情况，生成可视化图表：
  1. performance_score  (Original_Score) — 原始性能得分
  2. NormalizedPerformanceScore (s_norm) — 归一化性能得分
  3. RankScore (s_rank) — 排名得分

数据来源：
  - kb_index.pkl: 包含所有 11,069,200 条记录的 norms (s_norm) 和 ranks (s_rank)
  - cash_kb.db: SQLite 知识库，包含 Original_Score 完整记录

输出：
  - distribution_performance_score.png
  - distribution_normalized_score.png
  - distribution_rank_score.png
  - distribution_three_metrics_comparison.png
  - distribution_by_source.png
  - distribution_stats.json
"""

import os
import sys
import json
import time
import pickle
import sqlite3
import random
import warnings
from collections import Counter, defaultdict
from array import array

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import seaborn as sns

warnings.filterwarnings('ignore')

# 强制标准输出及时刷新（避免后台运行时看不到输出）
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', 1)

# ===================================================================
# 路径配置
# ===================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
KB_INDEX_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "kb_index.pkl")
KB_DB_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "cash_kb.db")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False

# 配色方案
COLORS = {
    'performance': '#E74C3C',
    'norm': '#2ECC71',
    'rank': '#3498DB',
    'bg': '#F8F9FA',
    'grid': '#E8ECF0',
}

# ===================================================================
# 1. 加载 kb_index.pkl（获取 norms 和 ranks 的全量分布）
# ===================================================================
def load_full_distribution():
    """加载 kb_index.pkl，提取所有记录的 norms 和 ranks。"""
    print("=" * 70)
    print("  加载 kb_index.pkl 获取全量分布数据")
    print("=" * 70)

    t0 = time.time()
    with open(KB_INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    records_by_ds = index[1]
    algo_types = index[2]
    total_records = index[3]
    print(f"  kb_index 加载完成: {total_records:,} 条记录, "
          f"{len(records_by_ds)} 个数据集, "
          f"{len(algo_types)} 种算法 ({time.time()-t0:.1f}s)")

    # 收集所有 norms 和 ranks（分段收集以节省内存）
    all_norms = []
    all_ranks = []
    ds_info = {}  # dataset -> (avg_norm, avg_rank, count)

    t1 = time.time()
    for ds_name, ds_records in records_by_ds.items():
        norms = ds_records["norms"]
        ranks = ds_records["ranks"]
        all_norms.extend(norms)
        all_ranks.extend(ranks)
        ds_info[ds_name] = {
            "count": len(norms),
            "avg_norm": float(np.mean(norms)),
            "avg_rank": float(np.mean(ranks)),
        }

    all_norms = np.array(all_norms, dtype=np.float32)
    all_ranks = np.array(all_ranks, dtype=np.float32)

    print(f"  数据收集完成: {len(all_norms):,} 个 norms, "
          f"{len(all_ranks):,} 个 ranks ({time.time()-t1:.1f}s)")
    print(f"  norms 范围: {all_norms.min():.4f} ~ {all_norms.max():.4f}, "
          f"均值: {all_norms.mean():.4f}")
    print(f"  ranks 范围: {all_ranks.min():.4f} ~ {all_ranks.max():.4f}, "
          f"均值: {all_ranks.mean():.4f}")

    return all_norms, all_ranks, ds_info, records_by_ds, algo_types


# ===================================================================
# 2. 从 SQLite 抽样获取 performance_score (Original_Score)
# ===================================================================
def sample_performance_scores(sample_size=200000):
    """从 SQLite 知识库中抽样获取 performance_score (Original_Score)。

    策略：生成随机 ROWID，利用主键索引快速定位，避免全表扫描。
    """
    print("\n" + "=" * 70)
    print(f"  从 SQLite 抽样获取 performance_score (target={sample_size:,})")
    print("=" * 70)

    if not os.path.exists(KB_DB_PATH):
        print(f"  [WARN] SQLite DB 不存在: {KB_DB_PATH}")
        return None, None, None

    t0 = time.time()
    conn = sqlite3.connect(KB_DB_PATH)
    cursor = conn.cursor()

    # 1. 获取总数
    cursor.execute("SELECT COUNT(*) FROM kv_store")
    total = cursor.fetchone()[0]
    actual_sample = min(sample_size, total)
    print(f"  SQLite 总记录数: {total:,}，目标抽样: {actual_sample:,}")

    # 2. Python 生成随机 ROWID（利用主键索引快速定位）
    random.seed(42)
    random_rowids = sorted(random.sample(range(1, total + 1), actual_sample))
    print(f"  生成随机 ROWID 完成 ({time.time()-t0:.1f}s)")

    # 3. 分批按 ROWID 查询（利用 ROWID 主键索引，O(log n) 每条）
    scores = []
    sources = []
    batch_size = 20000
    total_batches = (len(random_rowids) + batch_size - 1) // batch_size
    fetched = 0

    for batch_idx in range(total_batches):
        batch = random_rowids[batch_idx * batch_size:(batch_idx + 1) * batch_size]
        if not batch:
            continue
        placeholders = ",".join(["?"] * len(batch))
        cursor.execute(f"""
            SELECT json_extract(value, '$.Performance_Outcomes.Original_Score'),
                   json_extract(value, '$.Source')
            FROM kv_store WHERE rowid IN ({placeholders})
        """, batch)
        rows = cursor.fetchall()
        for r in rows:
            if r[0] is not None:
                scores.append(float(r[0]))
                sources.append(r[1] if r[1] else "Unknown")

        fetched += len(batch)
        if (batch_idx + 1) % 5 == 0 or batch_idx == total_batches - 1:
            print(f"  ...批次 {batch_idx + 1}/{total_batches}, "
                  f"已处理 {fetched}/{len(random_rowids)}, "
                  f"有效得分: {len(scores)} ({time.time()-t0:.1f}s)")

    conn.close()

    scores_arr = np.array(scores, dtype=np.float32)

    print(f"  performance_score 抽样完成: {len(scores_arr):,} 个有效得分")
    if len(scores_arr) > 0:
        print(f"  范围: {scores_arr.min():.4f} ~ {scores_arr.max():.4f}, "
              f"均值: {scores_arr.mean():.4f}")
    print(f"  总耗时: {time.time()-t0:.1f}s")

    return scores_arr, sources, total


# ===================================================================
# 3. 计算百分位统计
# ===================================================================
def compute_percentiles(data, name=""):
    """计算指定数组的关键百分位统计。"""
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    stats = {
        "metric": name,
        "count": int(len(data)),
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(data.mean()),
        "std": float(data.std()),
        "median": float(np.median(data)),
        "percentiles": {}
    }
    for p in percentiles:
        stats["percentiles"][f"P{p}"] = float(np.percentile(data, p))

    # 额外统计
    if "norm" in name.lower():
        stats["pct_ge_0_5"] = float((data >= 0.5).mean() * 100)
        stats["pct_ge_0_9"] = float((data >= 0.9).mean() * 100)
        stats["pct_ge_0_95"] = float((data >= 0.95).mean() * 100)
    elif "rank" in name.lower():
        stats["pct_ge_0_5"] = float((data >= 0.5).mean() * 100)
        stats["pct_ge_0_8"] = float((data >= 0.8).mean() * 100)

    return stats


# ===================================================================
# 4. 可视化函数
# ===================================================================
def set_style():
    """设置统一的图表样式。"""
    sns.set_style("whitegrid", {
        "axes.facecolor": COLORS['bg'],
        "grid.color": COLORS['grid'],
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    })
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": COLORS['bg'],
        "axes.edgecolor": "#D0D4D8",
        "axes.grid": True,
        "grid.alpha": 0.5,
        "font.size": 11,
    })


def format_pct(x, pos):
    return f"{x*100:.0f}%"


def plot_single_distribution(data, metric_name, color, filename, xlabel=None):
    """
    绘制单个指标的分布图（直方图 + KDE + 累计分布）。
    """
    set_style()
    fig = plt.figure(figsize=(18, 8))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1], hspace=0.3, wspace=0.35)

    if xlabel is None:
        xlabel = metric_name

    # 去除异常值（0和1附近的小尾巴）
    valid_data = data[(data >= 0) & (data <= 1)]

    # ---------- 图1: 直方图 + KDE (主图) ----------
    ax1 = fig.add_subplot(gs[0, :2])
    n_bins = min(100, len(np.unique(valid_data)))

    # 直方图
    ax1.hist(valid_data, bins=n_bins, density=True, alpha=0.5,
             color=color, edgecolor='white', linewidth=0.5, label='密度分布')

    # KDE
    kde_x = np.linspace(max(0, valid_data.min() - 0.05), min(1, valid_data.max() + 0.05), 500)
    from scipy.stats import gaussian_kde
    try:
        kde = gaussian_kde(valid_data)
        kde_y = kde(kde_x)
        ax1.plot(kde_x, kde_y, color=color, linewidth=2.5, label='KDE 曲线', alpha=0.9)
    except:
        pass

    # 标注中位数和均值
    median_val = np.median(valid_data)
    mean_val = np.mean(valid_data)
    y_lim = ax1.get_ylim()
    ax1.axvline(median_val, color='#E67E22', linestyle='--', linewidth=2,
                label=f'中位数 = {median_val:.4f}')
    ax1.axvline(mean_val, color='#8E44AD', linestyle=':', linewidth=2,
                label=f'均值 = {mean_val:.4f}')

    ax1.set_xlabel(xlabel, fontsize=12)
    ax1.set_ylabel('概率密度', fontsize=12)
    ax1.set_title(f'{metric_name} — 分布直方图 + KDE', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper right')
    ax1.set_xlim(-0.02, 1.02)

    # ---------- 图2: 累计分布 (CDF) ----------
    ax2 = fig.add_subplot(gs[0, 2])
    sorted_data = np.sort(valid_data)
    cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    ax2.plot(sorted_data, cdf, color=color, linewidth=2)
    ax2.fill_between(sorted_data, 0, cdf, alpha=0.15, color=color)

    # 标注关键分位
    percentiles_line = [10, 25, 50, 75, 90, 95]
    p_colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(percentiles_line)))
    for p, pc in zip(percentiles_line, p_colors):
        pv = np.percentile(valid_data, p)
        ax2.axhline(p/100, color=pc, linestyle='--', alpha=0.5, linewidth=1)
        ax2.axvline(pv, color=pc, linestyle='--', alpha=0.5, linewidth=1)
        ax2.annotate(f'P{p}={pv:.3f}', xy=(pv, p/100),
                     xytext=(pv + 0.08, p/100 - 0.05),
                     fontsize=8, color=pc, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=pc, lw=1))

    ax2.set_xlabel(xlabel, fontsize=12)
    ax2.set_ylabel('累计概率', fontsize=12)
    ax2.set_title(f'{metric_name} — 累计分布 (CDF)', fontsize=14, fontweight='bold')
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(format_pct))

    # ---------- 图3: 箱线图 + 小提琴图 ----------
    ax3 = fig.add_subplot(gs[1, 0])

    # 小提琴图
    parts = ax3.violinplot(valid_data, positions=[1], showmeans=True, showmedians=True,
                           widths=0.5)
    if parts['bodies']:
        for pc in parts['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.4)
    parts['cmeans'].set_color('#8E44AD')
    parts['cmedians'].set_color('#E67E22')

    # 箱线图叠加
    bp = ax3.boxplot(valid_data, positions=[1], widths=0.15, showfliers=False,
                     patch_artist=True,
                     boxprops=dict(facecolor=color, alpha=0.3),
                     medianprops=dict(color='#E67E22', linewidth=2),
                     whiskerprops=dict(color='#555'),
                     capprops=dict(color='#555'))

    ax3.set_xticks([1])
    ax3.set_xticklabels([metric_name])
    ax3.set_ylabel('得分', fontsize=12)
    ax3.set_title(f'{metric_name} — 箱线图/小提琴图', fontsize=14, fontweight='bold')
    ax3.set_ylim(-0.02, 1.02)
    ax3.yaxis.grid(True, alpha=0.3)

    # ---------- 图4: 分桶柱状图 ----------
    ax4 = fig.add_subplot(gs[1, 1])
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
            (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    bin_labels = [f'[{b[0]:.1f},{b[1]:.1f})' if b[1] < 1.0 else f'[{b[0]:.1f},{b[1]:.1f}]'
                  for b in bins]

    bucket_pcts = []
    for lo, hi in bins:
        if hi < 1.0:
            pct = ((valid_data >= lo) & (valid_data < hi)).mean() * 100
        else:
            pct = ((valid_data >= lo) & (valid_data <= hi)).mean() * 100
        bucket_pcts.append(pct)

    bar_colors = plt.cm.RdYlGn(np.array(bucket_pcts) / max(bucket_pcts) if max(bucket_pcts) > 0 else 1)
    bars = ax4.bar(range(len(bin_labels)), bucket_pcts, color=bar_colors, edgecolor='white', width=0.8)

    # 在柱状图上标注百分比
    for i, (bar, pct) in enumerate(zip(bars, bucket_pcts)):
        if pct > 1:
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{pct:.1f}%', ha='center', fontsize=7, fontweight='bold', color='#333')

    ax4.set_xticks(range(len(bin_labels)))
    ax4.set_xticklabels(bin_labels, rotation=45, ha='right', fontsize=8)
    ax4.set_ylabel('占比 (%)', fontsize=12)
    ax4.set_title(f'{metric_name} — 分段分布', fontsize=14, fontweight='bold')
    ax4.set_ylim(0, max(bucket_pcts) * 1.2)

    # ---------- 图5: 统计信息卡 ----------
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')

    stats = compute_percentiles(valid_data, metric_name)
    info_lines = [
        f"📊 {metric_name} 统计信息",
        f"{'─' * 30}",
        f"记录数: {stats['count']:>12,}",
        f"最小值: {stats['min']:>18.4f}",
        f"最大值: {stats['max']:>18.4f}",
        f"均值:   {stats['mean']:>18.4f}",
        f"中位数: {stats['median']:>18.4f}",
        f"标准差: {stats['std']:>18.4f}",
        f"{'─' * 30}",
        f"关键分位:",
    ]
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        info_lines.append(f"  P{p:>2d}: {stats['percentiles'][f'P{p}']:.4f}")

    if "pct_ge_0_5" in stats:
        info_lines.append(f"{'─' * 30}")
        info_lines.append(f"≥ 0.5: {stats['pct_ge_0_5']:.1f}%")
    if "pct_ge_0_9" in stats:
        info_lines.append(f"≥ 0.9: {stats['pct_ge_0_9']:.1f}%")
    if "pct_ge_0_95" in stats:
        info_lines.append(f"≥ 0.95: {stats['pct_ge_0_95']:.1f}%")
    if "pct_ge_0_8" in stats:
        info_lines.append(f"≥ 0.8: {stats['pct_ge_0_8']:.1f}%")

    text = ax5.text(0.1, 0.95, '\n'.join(info_lines),
                    transform=ax5.transAxes, fontsize=9, fontfamily='monospace',
                    verticalalignment='top', horizontalalignment='left',
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='#FFF8E7',
                              edgecolor='#E0D5C0', alpha=0.9))

    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150, bbox_inches='tight')
    print(f"  [✓] 已保存: {filename}")
    plt.close()


def plot_three_metrics_comparison(norms, ranks, perf_scores):
    """
    绘制三个指标的对比图。
    """
    set_style()
    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    metrics_data = [
        (perf_scores, 'performance_score', COLORS['performance'], '原始性能得分'),
        (norms, 'NormalizedPerformanceScore', COLORS['norm'], '归一化性能得分 (s_norm)'),
        (ranks, 'RankScore', COLORS['rank'], '排名得分 (s_rank)'),
    ]

    # 第1行: 直方图叠加对比
    ax_top = fig.add_subplot(gs[0, :])
    n_bins = 80
    alpha = 0.5

    ax_top.hist(perf_scores, bins=n_bins, density=True, alpha=alpha,
                color=COLORS['performance'], label=f'performance_score (n={len(perf_scores):,})',
                edgecolor='white', linewidth=0.3)
    ax_top.hist(norms, bins=n_bins, density=True, alpha=alpha,
                color=COLORS['norm'], label=f'NormalizedPerformanceScore (n={len(norms):,})',
                edgecolor='white', linewidth=0.3)
    ax_top.hist(ranks, bins=n_bins, density=True, alpha=alpha,
                color=COLORS['rank'], label=f'RankScore (n={len(ranks):,})',
                edgecolor='white', linewidth=0.3)

    ax_top.set_xlabel('得分', fontsize=12)
    ax_top.set_ylabel('概率密度', fontsize=12)
    ax_top.set_title('三个指标分布对比 — 叠加直方图', fontsize=15, fontweight='bold')
    ax_top.legend(fontsize=10)
    ax_top.set_xlim(-0.02, 1.02)

    # 第2行: 各自分布
    for idx, (data, name, color, label) in enumerate(metrics_data):
        ax = fig.add_subplot(gs[1, idx])

        valid_data = data[(data >= 0) & (data <= 1)]
        sorted_data = np.sort(valid_data)
        cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

        ax.plot(sorted_data, cdf, color=color, linewidth=2.5)
        ax.fill_between(sorted_data, 0, cdf, alpha=0.15, color=color)

        # 标注中位数
        med = np.median(valid_data)
        ax.axvline(med, color='#E67E22', linestyle='--', linewidth=1.5, alpha=0.8)
        ax.annotate(f'中位数={med:.3f}', xy=(med, 0.5),
                    xytext=(med + 0.1, 0.45), fontsize=9, color='#E67E22',
                    arrowprops=dict(arrowstyle='->', color='#E67E22'))

        ax.set_xlabel('得分', fontsize=11)
        ax.set_ylabel('累计概率', fontsize=11)
        ax.set_title(f'{label}', fontsize=12, fontweight='bold')
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(format_pct))

    # 第3行: 箱线图对比
    ax_bottom = fig.add_subplot(gs[2, :])

    perf_clean = perf_scores[(perf_scores >= 0) & (perf_scores <= 1)]
    norm_clean = norms[(norms >= 0) & (norms <= 1)]
    rank_clean = ranks[(ranks >= 0) & (ranks <= 1)]

    bp_data = [perf_clean, norm_clean, rank_clean]
    bp_labels = ['performance_score', 'Normalized\nPerformanceScore', 'RankScore']
    bp_colors = [COLORS['performance'], COLORS['norm'], COLORS['rank']]

    positions = [1, 2, 3]

    for i, (data, pos, c) in enumerate(zip(bp_data, positions, bp_colors)):
        # 小提琴图
        vp = ax_bottom.violinplot(data, positions=[pos], showmeans=True, showmedians=True,
                                  widths=0.5)
        for body in vp['bodies']:
            body.set_facecolor(c)
            body.set_alpha(0.35)
        vp['cmeans'].set_color('#8E44AD')
        vp['cmedians'].set_color('#E67E22')

        # 箱线图叠加
        bp = ax_bottom.boxplot(data, positions=[pos], widths=0.12, showfliers=False,
                               patch_artist=True,
                               boxprops=dict(facecolor=c, alpha=0.5),
                               medianprops=dict(color='#E67E22', linewidth=2.5),
                               whiskerprops=dict(color='#555'),
                               capprops=dict(color='#555'))

        # 标注统计
        mean_val = np.mean(data)
        median_val = np.median(data)
        ax_bottom.annotate(f'均值={mean_val:.3f}\n中位数={median_val:.3f}',
                           xy=(pos, mean_val),
                           xytext=(pos + 0.4, mean_val + 0.05),
                           fontsize=9, ha='left',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                           arrowprops=dict(arrowstyle='->', color='#666'))

    ax_bottom.set_xticks(positions)
    ax_bottom.set_xticklabels(bp_labels, fontsize=11)
    ax_bottom.set_ylabel('得分', fontsize=12)
    ax_bottom.set_title('三个指标分布对比 — 箱线图/小提琴图', fontsize=14, fontweight='bold')
    ax_bottom.set_ylim(-0.02, 1.02)
    ax_bottom.axhline(0.5, color='gray', linestyle='--', alpha=0.3, linewidth=1)

    plt.savefig(os.path.join(OUTPUT_DIR, 'distribution_three_metrics_comparison.png'),
                dpi=150, bbox_inches='tight')
    print(f"  [✓] 已保存: distribution_three_metrics_comparison.png")
    plt.close()


def plot_distribution_by_source(norms, ranks, sources):
    """
    按数据来源绘制分布对比图。
    sources 是与 perf_scores 对应的来源列表。
    """
    if sources is None or len(sources) == 0:
        return

    set_style()

    # 确保长度一致
    n = min(len(norms), len(sources))
    df = pd.DataFrame({
        'score': norms[:n],
        'source': sources[:n],
        'type': 'NormalizedPerformanceScore'
    })
    n2 = min(len(ranks), len(sources))
    df2 = pd.DataFrame({
        'score': ranks[:n2],
        'source': sources[:n2],
        'type': 'RankScore'
    })
    df_plot = pd.concat([df, df2], ignore_index=True)

    # 只保留主要来源
    source_counts = df_plot['source'].value_counts()
    major_sources = source_counts[source_counts > 100].index.tolist()
    df_plot = df_plot[df_plot['source'].isin(major_sources)]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # 箱线图
    sns.boxplot(data=df_plot, x='source', y='score', hue='type',
                ax=axes[0], palette=[COLORS['norm'], COLORS['rank']],
                linewidth=1.2, fliersize=1)
    axes[0].set_title('各数据来源 — 指标分布箱线图', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('数据来源', fontsize=12)
    axes[0].set_ylabel('得分', fontsize=12)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=10)
    axes[0].tick_params(axis='x', rotation=30)

    # 小提琴图
    sns.violinplot(data=df_plot, x='source', y='score', hue='type',
                   ax=axes[1], palette=[COLORS['norm'], COLORS['rank']],
                   split=False, cut=0, linewidth=1)
    axes[1].set_title('各数据来源 — 指标分布小提琴图', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('数据来源', fontsize=12)
    axes[1].set_ylabel('得分', fontsize=12)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(fontsize=10)
    axes[1].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'distribution_by_source.png'),
                dpi=150, bbox_inches='tight')
    print(f"  [✓] 已保存: distribution_by_source.png")
    plt.close()


def plot_percentile_table(stats_list):
    """
    生成三个指标的百分位对比表。
    """
    set_style()
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    # 构建表格数据
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]

    table_data = []
    header = ['统计量'] + [s['metric'] for s in stats_list]

    # 基本信息行
    label_to_key = {
        '记录数': 'count', '均值': 'mean', '标准差': 'std',
        '最小值': 'min', '最大值': 'max'
    }
    for label, key in label_to_key.items():
        row = [label]
        for s in stats_list:
            row.append(f'{s[key]:,}' if isinstance(s[key], (int, np.integer)) else f'{s[key]:.4f}')
        table_data.append(row)

    # 分隔行
    table_data.append([''] * len(header))
    table_data.append(['【百分位】'] + [''] * (len(header) - 1))

    for p in percentiles:
        row = [f'P{p}']
        for s in stats_list:
            row.append(f'{s["percentiles"][f"P{p}"]:.4f}')
        table_data.append(row)

    # 额外统计行
    if 'pct_ge_0_5' in stats_list[0]:
        table_data.append([''] * len(header))
        table_data.append(['【截断统计】'] + [''] * (len(header) - 1))

        for key, label in [('pct_ge_0_5', '≥ 0.5 (%)'), ('pct_ge_0_9', '≥ 0.9 (%)'),
                           ('pct_ge_0_95', '≥ 0.95 (%)')]:
            row = [label]
            for s in stats_list:
                if key in s:
                    row.append(f'{s[key]:.1f}%')
                else:
                    # 对于 rank score 用 ≥ 0.8
                    alt_key = key.replace('0_9', '0_8').replace('0_95', '0_8')
                    if alt_key in s:
                        row.append(f'{s[alt_key]:.1f}%')
                    else:
                        row.append('-')
            table_data.append(row)

    colors = [['#F8F9FA'] * len(header)]
    for i in range(1, len(table_data)):
        if table_data[i][0].startswith('【'):
            colors.append(['#E8F0FE'] * len(header))
        elif table_data[i][0] == '':
            colors.append(['white'] * len(header))
        elif i < 6:  # 基本信息
            colors.append(['#FFF8E1'] * len(header))
        else:
            colors.append(['white'] * len(header))

    table = ax.table(cellText=table_data, colLabels=header,
                     cellLoc='center', loc='center',
                     cellColours=colors,
                     colColours=['#2C3E50', COLORS['performance'], COLORS['norm'], COLORS['rank']])

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)

    # 表头文字颜色
    for j in range(len(header)):
        table[0, j].set_text_props(color='white', fontweight='bold')

    # 百分位行特殊着色
    for i in range(len(table_data)):
        if table_data[i][0].startswith('P'):
            table[i, 0].set_text_props(fontweight='bold')

    ax.set_title('知识库三个核心指标 — 分布统计对比表', fontsize=16, fontweight='bold', pad=20)

    plt.savefig(os.path.join(OUTPUT_DIR, 'distribution_stats_table.png'),
                dpi=150, bbox_inches='tight')
    print(f"  [✓] 已保存: distribution_stats_table.png")
    plt.close()


# ===================================================================
# 5. 保存统计结果到 JSON
# ===================================================================
def save_stats(stats_list):
    """保存统计结果到 JSON 文件。"""
    output = {
        "meta": {
            "description": "知识库三个核心指标分布统计",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_kb_records": 11069200,
        },
        "metrics": stats_list,
    }

    path = os.path.join(OUTPUT_DIR, "distribution_stats.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"  [✓] 统计结果已保存: {path}")


# ===================================================================
# 6. 主流程
# ===================================================================
def main():
    print(f"\n{'=' * 70}")
    print(f"  知识库指标分布分析")
    print(f"  目标目录: {OUTPUT_DIR}")
    print(f"{'=' * 70}")

    start_time = time.time()

    # ---- 步骤1: 加载 kb_index.pkl ----
    all_norms, all_ranks, ds_info, records_by_ds, algo_types = load_full_distribution()

    # ---- 步骤2: 从 SQLite 抽样 performance_score ----
    perf_scores, perf_sources, sqlite_total = sample_performance_scores(sample_size=200000)

    # ---- 步骤3: 计算统计 ----
    print("\n" + "=" * 70)
    print("  计算统计信息")
    print("=" * 70)

    stats_list = []
    if perf_scores is not None:
        stats_list.append(compute_percentiles(perf_scores, "performance_score"))
    stats_list.append(compute_percentiles(all_norms, "NormalizedPerformanceScore"))
    stats_list.append(compute_percentiles(all_ranks, "RankScore"))

    for s in stats_list:
        print(f"\n  [{s['metric']}]")
        print(f"    记录数: {s['count']:>12,}")
        print(f"    均值:   {s['mean']:.4f}")
        print(f"    中位数: {s['median']:.4f}")
        print(f"    标准差: {s['std']:.4f}")
        print(f"    范围:   {s['min']:.4f} ~ {s['max']:.4f}")
        print(f"    关键分位: ", end="")
        for p in [10, 25, 50, 75, 90]:
            print(f"P{p}={s['percentiles'][f'P{p}']:.4f}  ", end="")
        print()

    # ---- 步骤4: 生成可视化 ----
    print(f"\n{'=' * 70}")
    print(f"  生成可视化图表")
    print(f"{'=' * 70}")

    # 4a. performance_score 分布
    if perf_scores is not None:
        print("\n  [1/5] performance_score 分布图...")
        plot_single_distribution(
            perf_scores, 'performance_score', COLORS['performance'],
            'distribution_performance_score.png',
            xlabel='原始性能得分 (Original_Score)'
        )
    else:
        print("\n  [1/5] performance_score 数据不可用，跳过")

    # 4b. NormalizedPerformanceScore 分布
    print("  [2/5] NormalizedPerformanceScore 分布图...")
    plot_single_distribution(
        all_norms, 'NormalizedPerformanceScore (s_norm)', COLORS['norm'],
        'distribution_normalized_score.png',
        xlabel='归一化性能得分 (s_norm)'
    )

    # 4c. RankScore 分布
    print("  [3/5] RankScore 分布图...")
    plot_single_distribution(
        all_ranks, 'RankScore (s_rank)', COLORS['rank'],
        'distribution_rank_score.png',
        xlabel='排名得分 (s_rank)'
    )

    # 4d. 三指标对比图
    print("  [4/5] 三指标对比图...")
    if perf_scores is not None:
        plot_three_metrics_comparison(all_norms, all_ranks, perf_scores)
    else:
        # 用 norms 近似
        plot_three_metrics_comparison(all_norms, all_ranks, all_norms)

    # 4e. 统计对比表
    print("  [5/5] 统计对比表...")
    plot_percentile_table(stats_list)

    # ---- 步骤5: 保存统计结果 ----
    print(f"\n{'=' * 70}")
    print(f"  保存统计结果")
    print(f"{'=' * 70}")
    save_stats(stats_list)

    # 按来源分析（从 SQLite 抽样数据中的来源信息）
    if perf_sources is not None and len(perf_sources) > 0:
        print("\n  [附加] 按来源的分布图...")
        sample_n = min(len(perf_sources), len(all_norms), len(all_ranks))
        plot_distribution_by_source(
            all_norms[:sample_n],
            all_ranks[:sample_n],
            perf_sources[:sample_n]
        )

    total_time = time.time() - start_time
    print(f"\n{'=' * 70}")
    print(f"  完成! 总耗时: {total_time:.1f}s")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
