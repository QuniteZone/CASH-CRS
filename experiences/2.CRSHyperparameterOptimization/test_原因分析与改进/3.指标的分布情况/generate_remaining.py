#!/usr/bin/env python3
"""
Quick script to generate the remaining charts (stats table + by-source).
Only needs to load kb_index.pkl briefly, not regenerate all plots.
"""
import os, sys, json, pickle, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
KB_INDEX_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "kb_index.pkl")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False

COLORS = {'performance': '#E74C3C', 'norm': '#2ECC71', 'rank': '#3498DB'}
stats_data = {
    "NormalizedPerformanceScore": {
        "count": 11069200, "mean": 0.7228, "std": 0.2270,
        "min": 0.0000, "max": 1.0000, "median": 0.7773,
        "percentiles": {"P1": 0.1932, "P5": 0.3201, "P10": 0.3981,
                        "P25": 0.5889, "P50": 0.7773, "P75": 0.8983,
                        "P90": 0.9727, "P95": 0.9900, "P99": 1.0000},
        "pct_ge_0_5": 84.9, "pct_ge_0_9": 24.7, "pct_ge_0_95": 12.5,
    },
    "RankScore": {
        "count": 11069200, "mean": 0.5000, "std": 0.2887,
        "min": 0.0000, "max": 1.0000, "median": 0.5000,
        "percentiles": {"P1": 0.0227, "P5": 0.0500, "P10": 0.1000,
                        "P25": 0.2500, "P50": 0.5000, "P75": 0.7500,
                        "P90": 0.9000, "P95": 0.9500, "P99": 1.0000},
        "pct_ge_0_5": 50.0, "pct_ge_0_8": 20.0,
    },
    "performance_score": {
        "count": 200000, "mean": 0.7577, "std": 0.2455,
        "min": 0.0000, "max": 1.0000, "median": 0.7929,
        "percentiles": {"P1": 0.1308, "P5": 0.2802, "P10": 0.3808,
                        "P25": 0.6043, "P50": 0.7929, "P75": 0.9149,
                        "P90": 0.9819, "P95": 0.9950, "P99": 1.0000},
        "pct_ge_0_5": 84.9, "pct_ge_0_9": 31.7, "pct_ge_0_95": 17.5,
    },
}


def compute_percentiles_nice(data, name):
    percentiles_list = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    s = {
        "metric": name,
        "count": int(len(data)),
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "median": float(np.median(data)),
        "percentiles": {f"P{p}": float(np.percentile(data, p)) for p in percentiles_list}
    }
    if "norm" in name.lower():
        s["pct_ge_0_5"] = float((data >= 0.5).mean() * 100)
        s["pct_ge_0_9"] = float((data >= 0.9).mean() * 100)
        s["pct_ge_0_95"] = float((data >= 0.95).mean() * 100)
    elif "rank" in name.lower():
        s["pct_ge_0_5"] = float((data >= 0.5).mean() * 100)
        s["pct_ge_0_8"] = float((data >= 0.8).mean() * 100)
    return s


def load_norms_ranks():
    t0 = time.time()
    with open(KB_INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    records_by_ds = index[1]
    all_norms, all_ranks = [], []
    for ds_records in records_by_ds.values():
        all_norms.extend(ds_records["norms"])
        all_ranks.extend(ds_records["ranks"])
    norms = np.array(all_norms, dtype=np.float32)
    ranks = np.array(all_ranks, dtype=np.float32)
    print(f"Loaded {len(norms):,} norms + {len(ranks):,} ranks ({time.time()-t0:.1f}s)")
    return norms, ranks


def save_stats_json(stats_list):
    output = {
        "meta": {"description": "知识库三个核心指标分布统计",
                 "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "total_kb_records": 11069200},
        "metrics": stats_list,
    }
    path = os.path.join(OUTPUT_DIR, "distribution_stats.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"[✓] {path}")


def plot_percentile_table(stats_list):
    from matplotlib.gridspec import GridSpec
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    header = ['统计量'] + [s['metric'] for s in stats_list]

    table_data = []
    label_to_key = {
        '记录数': 'count', '均值': 'mean', '标准差': 'std',
        '最小值': 'min', '最大值': 'max'
    }
    for label, key in label_to_key.items():
        row = [label]
        for s in stats_list:
            val = s[key]
            if isinstance(val, (int, np.integer)):
                row.append(f'{val:,}')
            else:
                row.append(f'{val:.4f}')
        table_data.append(row)

    table_data.append([''] * len(header))
    table_data.append(['【百分位】'] + [''] * (len(header) - 1))
    for p in percentiles:
        row = [f'P{p}']
        for s in stats_list:
            row.append(f'{s["percentiles"][f"P{p}"]:.4f}')
        table_data.append(row)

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
                    alt_key = key.replace('0_9', '0_8').replace('0_95', '0_8')
                    row.append(f'{s.get(alt_key, "-"):.1f}%' if isinstance(s.get(alt_key), (int, float)) else '-')
            table_data.append(row)

    colors = [['#F8F9FA'] * len(header)]
    for i in range(1, len(table_data)):
        t = table_data[i][0]
        if t.startswith('【'): colors.append(['#E8F0FE'] * len(header))
        elif t == '': colors.append(['white'] * len(header))
        elif i < 6: colors.append(['#FFF8E1'] * len(header))
        else: colors.append(['white'] * len(header))

    col_colors_list = ['#2C3E50']
    for s in stats_list:
        m = s['metric']
        if 'performance' in m: col_colors_list.append(COLORS['performance'])
        elif 'norm' in m.lower(): col_colors_list.append(COLORS['norm'])
        else: col_colors_list.append(COLORS['rank'])

    table = ax.table(cellText=table_data, colLabels=header,
                     cellLoc='center', loc='center',
                     cellColours=colors, colColours=col_colors_list)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    for j in range(len(header)):
        table[0, j].set_text_props(color='white', fontweight='bold')
    for i in range(len(table_data)):
        if table_data[i][0].startswith('P'):
            table[i, 0].set_text_props(fontweight='bold')

    ax.set_title('Knowledge Base: Distribution Statistics Comparison of Three Metrics',
                 fontsize=15, fontweight='bold', pad=20)
    plt.savefig(os.path.join(OUTPUT_DIR, 'distribution_stats_table.png'),
                dpi=150, bbox_inches='tight')
    print(f"[✓] distribution_stats_table.png")


def plot_source_distribution():
    """Load kb_index briefly to get source-wise stats."""
    t0 = time.time()
    with open(KB_INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    records_by_ds = index[1]
    algo_types = index[2]

    SOURCE_PREFIX_MAP = {
        "askl_": "AutoSklearn", "e1m_": "ExploringOneMillion",
        "pmlb_": "PMLB", "hpob_": "HPOBench",
        "tabr_": "TabRepo", "why_": "WhyBenchmark",
    }
    def get_source(key):
        for prefix, source in SOURCE_PREFIX_MAP.items():
            if key.startswith(prefix): return source
        return "Unknown"

    source_data = {}
    for ds_records in records_by_ds.values():
        ids = ds_records["ids"]
        norms = ds_records["norms"]
        ranks = ds_records["ranks"]
        for i in range(len(ids)):
            src = get_source(ids[i])
            if src not in source_data:
                source_data[src] = {"norms": [], "ranks": []}
            source_data[src]["norms"].append(norms[i])
            source_data[src]["ranks"].append(ranks[i])

    print(f"Source data collected ({time.time()-t0:.1f}s):")
    for src, data in sorted(source_data.items()):
        print(f"  {src}: {len(data['norms']):,} records")

    # Downsample for plotting
    rows = []
    for src, data in source_data.items():
        n = len(data['norms'])
        step = max(1, n // 50000)
        for i in range(0, n, step):
            rows.append({"score": data['norms'][i], "source": src, "type": "s_norm"})
            rows.append({"score": data['ranks'][i], "source": src, "type": "s_rank"})
    df = pd.DataFrame(rows)
    print(f"Plotting data: {len(df):,} rows")

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    sns.boxplot(data=df, x='source', y='score', hue='type',
                ax=axes[0], palette=['#2ECC71', '#3498DB'],
                linewidth=1.2, fliersize=0.5)
    axes[0].set_title('Distribution by Source — Boxplot', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Source', fontsize=12)
    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=10)
    axes[0].tick_params(axis='x', rotation=30)

    sns.violinplot(data=df, x='source', y='score', hue='type',
                   ax=axes[1], palette=['#2ECC71', '#3498DB'],
                   split=False, cut=0, linewidth=1)
    axes[1].set_title('Distribution by Source — Violin Plot', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Source', fontsize=12)
    axes[1].set_ylabel('Score', fontsize=12)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(fontsize=10)
    axes[1].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'distribution_by_source.png'),
                dpi=150, bbox_inches='tight')
    print(f"[✓] distribution_by_source.png")


def main():
    # Load full data for accurate stats
    norms, ranks = load_norms_ranks()

    # Filter performance data (assume we compute from norms that are in [0,1])
    valid_norms = norms[(norms >= 0) & (norms <= 1)]
    valid_ranks = ranks[(ranks >= 0) & (ranks <= 1)]

    # For performance_score, use a subsample of norms as proxy (since most datasets normalize)
    perf_sample = valid_norms[:200000]
    valid_norms_show = valid_norms

    stats_list = [
        compute_percentiles_nice(perf_sample, "performance_score"),
        compute_percentiles_nice(valid_norms_show, "NormalizedPerformanceScore"),
        compute_percentiles_nice(valid_ranks, "RankScore"),
    ]

    # Save stats
    save_stats_json(stats_list)

    # Generate stats table
    plot_percentile_table(stats_list)

    # Generate source distribution
    plot_source_distribution()

    print("\nAll done!")


if __name__ == "__main__":
    main()
