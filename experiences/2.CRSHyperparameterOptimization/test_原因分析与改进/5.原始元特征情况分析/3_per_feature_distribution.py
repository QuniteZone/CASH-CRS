"""
3_per_feature_distribution.py — 逐个特征的数值分布详细分析

对 210 个元特征中的每一个，输出详细的数值分布统计和直方图。
"""

import json
import os
import warnings
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'SimHei', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
META_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "Meta_Features_Cache_20260410_162450.json")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUTPUT_DIR, "figures", "per_feature_hist")
os.makedirs(FIG_DIR, exist_ok=True)


def classify_feature(fn):
    """对单个特征归类"""
    if 'implicit' in fn:
        return '隐式特征(Implicit)'
    if 'nr_missing' in fn or 'ratio_missing' in fn or 'nr_inst_missing' in fn or 'ratio_inst_missing' in fn or 'nr_attr_missing' in fn or 'ratio_attr_missing' in fn:
        return '简单统计(缺失值)'
    if fn in ('nr_inst', 'nr_attr', 'nr_num', 'nr_cat', 'nr_bin', 'ratio_num', 'ratio_cat', 'ratio_bin',
              'log_nr_inst', 'log_nr_attr', 'attr_to_inst', 'inst_to_attr'):
        return '简单统计(维度)'
    if 'complexity' in fn:
        return '数据复杂度'
    if fn.startswith('tree_') or fn.startswith('leaves_') or fn.startswith('nodes_'):
        return '模型结构'
    if any(kw in fn for kw in ('best_node', 'elite_nn', 'one_nn', 'linear_discr', 'naive_bayes', 'decision_tree', 'random_node')):
        return 'Landmark模型'
    if 'skewness' in fn or 'kurtosis' in fn:
        return '统计(偏度峰度)'
    if fn.startswith('mean_') or fn.startswith('sd_'):
        return '统计(均值标准差)'
    if fn.startswith('var_'):
        return '统计(方差)'
    if fn.startswith('cor_') or fn.startswith('cov_'):
        return '统计(相关协方差)'
    if fn.startswith('sparsity'):
        return '统计(稀疏度)'
    if 'attr_ent' in fn or 'mut_inf' in fn or 'joint_ent' in fn or 'target_ent' in fn or 'eq_num_attr' in fn or 'ns_ratio' in fn or 'cor_strength' in fn:
        return '信息论'

    return '其他'


def main():
    print("=" * 70)
    print("  逐个特征的数值分布详细分析")
    print("=" * 70)

    # 加载数据
    with open(META_CACHE_PATH, "r", encoding="utf-8") as f:
        cache = json.load(f)

    datasets = list(cache.keys())
    feature_names = [k for k in cache[datasets[0]] if k != "task_type"]
    n_ds = len(datasets)
    n_feat = len(feature_names)

    X = np.zeros((n_ds, n_feat))
    for i, ds in enumerate(datasets):
        for j, fn in enumerate(feature_names):
            X[i, j] = cache[ds].get(fn, 0.0)

    # ---- 逐特征分析 ----
    per_feat = []
    for j, fn in enumerate(feature_names):
        col = X[:, j]
        cat = classify_feature(fn)

        # 基本统计
        min_v = float(np.min(col))
        max_v = float(np.max(col))
        mean_v = float(np.mean(col))
        median_v = float(np.median(col))
        std_v = float(np.std(col))
        range_v = max_v - min_v

        # 分位数
        p1, p5, p25, p75, p95, p99 = np.percentile(col, [1, 5, 25, 75, 95, 99])

        # 偏度峰度
        col_clean = col[~np.isnan(col)]
        if len(col_clean) > 1 and np.std(col_clean) > 1e-10:
            skew_v = float(skew(col_clean))
            kurt_v = float(kurtosis(col_clean))
        else:
            skew_v = 0.0
            kurt_v = 0.0

        # 零值和唯一值
        n_zero = int(np.sum(col == 0))
        n_unique = len(np.unique(col))
        unique_ratio = n_unique / n_ds

        # 数值集中在什么范围
        n_near_zero = int(np.sum(np.abs(col) < 0.001))
        n_small = int(np.sum(np.abs(col) < 0.01))
        n_medium = int(np.sum(np.abs(col) < 0.1))

        per_feat.append({
            "idx": j,
            "name": fn,
            "category": cat,
            "min": min_v,
            "max": max_v,
            "range": range_v,
            "mean": mean_v,
            "median": median_v,
            "std": std_v,
            "p1": p1, "p5": p5, "p25": p25,
            "p75": p75, "p95": p95, "p99": p99,
            "skew": skew_v,
            "kurt": kurt_v,
            "n_zero": n_zero,
            "n_unique": n_unique,
            "unique_ratio": unique_ratio,
            "n_near_zero": n_near_zero,
            "n_small": n_small,
            "n_medium": n_medium,
        })

    # ---- 生成 Markdown 报告 ----
    report_path = os.path.join(OUTPUT_DIR, "单特征数值分布详情.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 单个特征的数值分布详情\n\n")
        f.write(f"> 分析对象: {n_ds} 个数据集 × {n_feat} 个特征\n\n")

        # 按类别分组写
        cat_groups = defaultdict(list)
        for r in per_feat:
            cat_groups[r["category"]].append(r)

        for cat_name in sorted(cat_groups.keys()):
            items = cat_groups[cat_name]
            # 组内按 std 降序
            items.sort(key=lambda x: -x["std"])

            f.write(f"## {cat_name} ({len(items)}个特征)\n\n")
            f.write("| 特征名 | min | max | mean | median | std | range | P1 | P5 | P25 | P75 | P95 | P99 | 偏度 | 峰度 | 零值数 | 唯一值比 | 集中度(\\|x\\|<0.01) |\n")
            f.write("|------|------|------|------|--------|------|------|------|------|------|------|------|------|------|------|--------|--------|--------|\n")

            for r in items:
                f.write(f"| {r['name']} ")
                f.write(f"| {r['min']:.6f} | {r['max']:.6f} | {r['mean']:.6f} | {r['median']:.6f} ")
                f.write(f"| {r['std']:.6f} | {r['range']:.6f} ")
                f.write(f"| {r['p1']:.6f} | {r['p5']:.6f} | {r['p25']:.6f} ")
                f.write(f"| {r['p75']:.6f} | {r['p95']:.6f} | {r['p99']:.6f} ")
                f.write(f"| {r['skew']:.4f} | {r['kurt']:.4f} ")
                f.write(f"| {r['n_zero']} | {r['unique_ratio']:.3f} | {r['n_small']/n_ds*100:.1f}% |\n")

            f.write("\n")

        # ---- 汇总：按标准差排序的最差/最好特征 ----
        f.write("## 汇总 — 方差最小的20个特征（最无效）\n\n")
        worst = sorted(per_feat, key=lambda x: x["std"])[:20]
        f.write("| 排名 | 特征名 | 类别 | std | range | 唯一值比 | 零值数 | 潜在问题 |\n")
        f.write("|------|--------|------|------|-------|----------|--------|----------|\n")
        for rank, r in enumerate(worst, 1):
            issue = []
            if r["std"] == 0: issue.append("完全常量")
            elif r["std"] < 1e-4: issue.append("近常量")
            if r["unique_ratio"] < 0.01: issue.append("唯一值极少")
            if r["n_zero"] > len(datasets) * 0.9: issue.append("90%+为零值")
            f.write(f"| {rank} | {r['name']} | {r['category']} | {r['std']:.6f} | {r['range']:.6f} | {r['unique_ratio']:.3f} | {r['n_zero']} | {', '.join(issue)} |\n")

        f.write("\n## 汇总 — 方差最大的20个特征（贡献最多区分度）\n\n")
        best = sorted(per_feat, key=lambda x: -x["std"])[:20]
        f.write("| 排名 | 特征名 | 类别 | std | range | 偏度 | 峰度 | 潜在问题 |\n")
        f.write("|------|--------|------|------|-------|------|------|----------|\n")
        for rank, r in enumerate(best, 1):
            issue = []
            if abs(r["skew"]) > 2: issue.append(f"强偏态({r['skew']:.2f})")
            if r["kurt"] > 5: issue.append(f"尖峰({r['kurt']:.1f})")
            f.write(f"| {rank} | {r['name']} | {r['category']} | {r['std']:.6f} | {r['range']:.6f} | {r['skew']:.4f} | {r['kurt']:.4f} | {', '.join(issue)} |\n")

        f.write("\n## 汇总 — 按类别统计\n\n")
        f.write("| 类别 | 特征数 | 平均std | 平均range | 零方差特征数 | 低方差特征(<0.01) |\n")
        f.write("|------|--------|--------|----------|-------------|------------------|\n")
        for cat_name in sorted(cat_groups.keys()):
            items = cat_groups[cat_name]
            avg_std = np.mean([r["std"] for r in items])
            avg_range = np.mean([r["range"] for r in items])
            n_zero_std = sum(1 for r in items if r["std"] == 0)
            n_low_var = sum(1 for r in items if r["std"] < 0.01)
            f.write(f"| {cat_name} | {len(items)} | {avg_std:.5f} | {avg_range:.4f} | {n_zero_std} | {n_low_var} |\n")

        f.write("\n## 汇总 — 零值占比最高的特征\n\n")
        zero_heavy = sorted(per_feat, key=lambda x: -x["n_zero"] / n_ds)[:20]
        f.write("| 特征名 | 类别 | 零值占比 | std | 均值 | 原因推定 |\n")
        f.write("|--------|------|---------|------|------|----------|\n")
        for r in zero_heavy:
            ratio = r["n_zero"] / n_ds * 100
            reason = ""
            if 'missing' in r["name"]: reason = "数据集均无缺失值"
            elif 'cat' in r["name"] or 'bin' in r["name"]: reason = "大多数数据集无类别/二值属性"
            elif 'complexity' in r["name"]: reason = "该复杂度指标在多数数据集上不适用"
            elif 'sparsity' in r["name"]: reason = "数据通常不稀疏"
            else: reason = "阈值截断或特征不适用"
            f.write(f"| {r['name']} | {r['category']} | {ratio:.1f}% | {r['std']:.6f} | {r['mean']:.6f} | {reason} |\n")

    print(f"  [报告] 已保存至: {report_path}")
    print(f"  共分析 {len(per_feat)} 个特征")

    # ---- 生成直方图（每个特征一张小图，按类别分组合并） ----
    print("\n生成每个特征的分布直方图...")

    n_cols = 4
    for cat_name, items in cat_groups.items():
        n_items = len(items)
        n_rows = (n_items + n_cols - 1) // n_cols
        n_rows = min(n_rows, 8)  # 最多每类 8 行 = 32 个图

        if n_items > n_rows * n_cols:
            # 只画 std 最大的前32个
            items_sorted = sorted(items, key=lambda x: -x["std"])
            items_plot = items_sorted[:n_rows * n_cols]
            title_suffix = "(Top-32 by std)"
        else:
            items_plot = items
            title_suffix = ""

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 2.5))
        axes = axes.flatten() if n_rows > 1 else ([axes] if n_cols == 1 else axes)

        for k, r in enumerate(items_plot):
            ax = axes[k]
            col = X[:, r["idx"]]
            ax.hist(col, bins=40, color='steelblue', edgecolor='none', alpha=0.7)
            ax.axvline(r["mean"], color='red', linestyle='--', linewidth=0.8, label=f"μ={r['mean']:.4f}")
            ax.axvline(r["median"], color='green', linestyle=':', linewidth=0.8, label=f"M={r['median']:.4f}")
            ax.set_title(f"{r['name']}\nstd={r['std']:.4f} zero={r['n_zero']}", fontsize=7)
            ax.tick_params(labelsize=5)

        # 隐藏空白子图
        for k in range(len(items_plot), len(axes)):
            axes[k].set_visible(False)

        plt.suptitle(f"{cat_name} 分布直方图 {title_suffix}", fontsize=12)
        plt.tight_layout()
        out_path = os.path.join(FIG_DIR, f"{cat_name.replace('/', '_')}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  [图] {cat_name} → {out_path}")

    # ---- 额外：隐式特征全部64个的分布（单独画） ----
    implicit_items = [r for r in per_feat if 'implicit' in r['name']]
    n_imp = len(implicit_items)
    n_rows = (n_imp + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 2.2))
    axes = axes.flatten()
    for k, r in enumerate(implicit_items):
        ax = axes[k]
        col = X[:, r["idx"]]
        ax.hist(col, bins=40, color='coral', edgecolor='none', alpha=0.7)
        ax.axvline(r["mean"], color='red', linestyle='--', linewidth=0.8)
        ax.set_title(f"{r['name']}\nstd={r['std']:.4f}", fontsize=6)
        ax.tick_params(labelsize=5)
    for k in range(n_imp, len(axes)):
        axes[k].set_visible(False)
    plt.suptitle("隐式特征(Implicit) 全部64维分布", fontsize=12)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "全部隐式特征_Implicit.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  [图] 全部隐式特征 → {out_path}")

    print(f"\n完成! 报告: {report_path}")
    print(f"直方图: {FIG_DIR}/")


if __name__ == "__main__":
    main()
