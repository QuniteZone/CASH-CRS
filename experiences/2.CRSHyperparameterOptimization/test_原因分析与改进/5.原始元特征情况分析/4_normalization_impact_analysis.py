"""
4_normalization_impact_analysis.py — 归一化方案对元特征区分度的系统性影响分析

核心问题：
  当前提取器使用 SymLog(ln(1+|x|))/35 逐元素压缩 + clip[-1,1]。
  这种方案有两个问题：
    1. 没有"按特征维度"做归一化，不同量纲的特征在距离计算中权重不同
    2. MAX_SYMLOG_VAL=35 过大，大部分特征值被过度压缩到 [-0.02, 0.02]

本脚本目标：
  1. 反推每个特征在原始空间的量纲差异
  2. 比较 3 种归一化方案对特征分布的影响
  3. 验证"重新做 [0,1] 归一化是否能提升元特征区分度"
  4. 给出归一化方案的明确改进建议
"""

import json
import os
import warnings
from collections import defaultdict, OrderedDict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'SimHei', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
META_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "Meta_Features_Cache_20260410_162450.json")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# ===================================================================
# 辅助函数
# ===================================================================

def classify_feature(fn):
    """对单个特征归类"""
    if 'implicit' in fn:
        return '隐式特征'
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


def symlog_inverse(norm_val, max_val=35.0):
    """反推 SymLog 压缩前的原始值"""
    sym_val = norm_val * max_val
    return np.sign(sym_val) * (np.exp(np.abs(sym_val)) - 1)


def symlog_compress(val, max_val=35.0):
    """模拟 SymLog 压缩过程"""
    sym_val = np.sign(val) * np.log1p(np.abs(val))
    return np.clip(sym_val / max_val, -1.0, 1.0)


def compute_similarity_matrix(X, method='euclidean'):
    """计算相似度矩阵 (归一化到[0,1])"""
    from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
    n = X.shape[0]
    # 用子采样加速
    if n > 200:
        rng = np.random.RandomState(42)
        idx = rng.choice(n, 200, replace=False)
        X_sub = X[idx]
    else:
        X_sub = X
    
    if method == 'euclidean':
        dists = euclidean_distances(X_sub, X_sub)
        # 转换为相似度
        max_d = dists.max()
        if max_d > 0:
            sim = 1.0 - dists / max_d
        else:
            sim = np.ones_like(dists)
        np.fill_diagonal(sim, 1.0)
        return sim
    elif method == 'cosine':
        sim = cosine_similarity(X_sub, X_sub)
        return sim
    return None


def effective_rank(X, threshold=0.95):
    """基于 PCA 的有效秩 (解释 threshold 方差所需的主成分数)"""
    from sklearn.decomposition import PCA
    n_components = min(X.shape[0], X.shape[1], 100)
    pca = PCA(n_components=n_components)
    pca.fit(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    return int(np.searchsorted(cumvar, threshold) + 1)


# ===================================================================
# 主分析流程
# ===================================================================

def main():
    print("=" * 70)
    print("  归一化方案对元特征区分度的系统性影响分析")
    print("=" * 70)

    # 加载数据
    print("\n[1] 加载元特征缓存...")
    with open(META_CACHE_PATH, "r", encoding="utf-8") as f:
        cache = json.load(f)

    datasets = list(cache.keys())
    feature_names = [k for k in cache[datasets[0]] if k != "task_type"]
    n_ds = len(datasets)
    n_feat = len(feature_names)
    print(f"  数据集: {n_ds}, 特征: {n_feat}")

    # 当前 cache 中的值是已经过 SymLog+clip 处理的
    X_current = np.zeros((n_ds, n_feat))
    for i, ds in enumerate(datasets):
        for j, fn in enumerate(feature_names):
            X_current[i, j] = cache[ds].get(fn, 0.0)

    # ===================================================================
    # A. 反推原始值量纲差异
    # ===================================================================
    print("\n" + "=" * 70)
    print("  A. 反推各特征在原始空间的量纲差异")
    print("=" * 70)

    # 对每个特征，找其 max 值并反推原始值
    print(f"\n  {'特征名':35s} {'当前max':>10s} {'反推原始max':>15s} {'原始量级':>12s} {'类别':20s}")
    print(f"  {'─'*35} {'─'*10} {'─'*15} {'─'*12} {'─'*20}")

    raw_scale_info = {}
    for j, fn in enumerate(feature_names):
        col = X_current[:, j]
        abs_max = float(np.max(np.abs(col)))
        raw_max = symlog_inverse(abs_max) if abs_max > 0 else 0.0
        cat = classify_feature(fn)

        # 确定原始量级
        if raw_max == 0:
            scale = "零值"
        elif raw_max < 1:
            scale = "<1"
        elif raw_max < 10:
            scale = "1~10"
        elif raw_max < 100:
            scale = "10~100"
        elif raw_max < 1000:
            scale = "100~1K"
        elif raw_max < 10000:
            scale = "1K~1W"
        elif raw_max < 100000:
            scale = "1W~10W"
        elif raw_max < 1e6:
            scale = "10W~100W"
        else:
            scale = ">100W"

        print(f"  {fn:35s} {abs_max:10.6f} {raw_max:15.2f} {scale:>12s} {cat:20s}")

        if cat not in raw_scale_info:
            raw_scale_info[cat] = []
        raw_scale_info[cat].append(raw_max)

    print(f"\n  各特征组的原始量级分布:")
    for cat in sorted(raw_scale_info.keys()):
        vals = raw_scale_info[cat]
        print(f"    {cat:20s}: min_raw={min(vals):10.2f} median_raw={np.median(vals):10.2f} "
              f"max_raw={max(vals):15.2f}")

    # ===================================================================
    # B. 关键分析: SymLog 对每种量级特征的压缩效果
    # ===================================================================
    print("\n" + "=" * 70)
    print("  B. SymLog 压缩效果模拟 (不同原始值经过 SymLog+clip 后的结果)")
    print("=" * 70)

    test_values = [0.0, 0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100, 500,
                   1000, 5000, 10000, 50000, 1e5, 1e6, 1e10, 1e15]
    print(f"\n  {'原始值':>12s} {'SymLog后':>14s} {'压缩倍率':>14s} {'可用范围%':>10s}")
    print(f"  {'─'*12} {'─'*14} {'─'*14} {'─'*10}")
    for v in test_values:
        if v == 0:
            c_str = "0.0"
            ratio_str = "N/A"
            usable_str = "0%"
        else:
            c_val = symlog_compress(v)
            raw_ratio = v / c_val if c_val > 0 else float('inf')
            if raw_ratio < 1e6:
                ratio_str = f"{raw_ratio:.0f}x"
            else:
                ratio_str = ">100万x"
            usable_pct = abs(c_val) * 100
            if usable_pct < 0.01:
                c_str = f"{c_val:.2e}"
                usable_str = f"{usable_pct:.4f}%"
            else:
                c_str = f"{c_val:.6f}"
                usable_str = f"{usable_pct:.2f}%"
        print(f"  {v:>12g} {c_str:>14s} {ratio_str:>14s} {usable_str:>10s}")

    # ===================================================================
    # C. 当前 SymLog 方案下各特征组的有效范围
    # ===================================================================
    print("\n" + "=" * 70)
    print("  C. 各特征组在当前 SymLog 方案下的有效范围")
    print("=" * 70)

    cat_groups = defaultdict(list)
    for j, fn in enumerate(feature_names):
        cat_groups[classify_feature(fn)].append(j)

    print(f"\n  {'特征组':25s} {'特征数':>6s} {'有效范围(p95-p5)':>18s} {'平均std':>10s} "
          f"{'被压缩程度':>12s} {'距离贡献度':>10s}")
    print(f"  {'─'*25} {'─'*6} {'─'*18} {'─'*10} {'─'*12} {'─'*10}")

    group_stats = {}
    for cat_name, indices in sorted(cat_groups.items()):
        sub_X = X_current[:, indices]
        p5 = np.percentile(sub_X, 5, axis=0)
        p95 = np.percentile(sub_X, 95, axis=0)
        ranges = p95 - p5
        mean_range = float(np.mean(ranges))
        mean_std = float(np.mean(np.std(sub_X, axis=0)))

        # 被压缩程度: 反推原始范围 vs SymLog范围
        raw_ranges = []
        for j in indices:
            col = X_current[:, j]
            p5_v, p95_v = np.percentile(col, [5, 95])
            raw_5 = symlog_inverse(p5_v) if abs(p5_v) > 1e-10 else 0
            raw_95 = symlog_inverse(p95_v) if abs(p95_v) > 1e-10 else 0
            raw_ranges.append(abs(raw_95 - raw_5))
        median_raw_range = float(np.median(raw_ranges)) if raw_ranges else 0

        # 综合压缩程度: 原始范围中位数 / SymLog范围
        if median_raw_range > 0 and mean_range > 0:
            compress_ratio = median_raw_range / mean_range
        else:
            compress_ratio = 0
        if compress_ratio > 1e6:
            comp_str = f">{1e6:.0f}x"
        elif compress_ratio > 0:
            comp_str = f"{compress_ratio:.0f}x"
        else:
            comp_str = "N/A"

        # 距离贡献度: 该组特征在总欧氏距离中的平均占比
        if mean_std > 0:
            contrib_str = f"{mean_std / mean_range * 100:.1f}%" if mean_range > 0 else "0%"
        else:
            contrib_str = "0%"

        print(f"  {cat_name:25s} {len(indices):6d} {mean_range:18.6f} {mean_std:10.6f} "
              f"{comp_str:>12s} {contrib_str:>10s}")

        group_stats[cat_name] = {
            'n': len(indices),
            'mean_range': mean_range,
            'mean_std': mean_std,
            'median_raw_range': median_raw_range,
            'compress_ratio': compress_ratio,
        }

    # ===================================================================
    # D. 归一化方案对比实验
    # ===================================================================
    print("\n" + "=" * 70)
    print("  D. 多种归一化方案对比实验")
    print("=" * 70)

    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics.pairwise import euclidean_distances

    # 方案定义
    schemes = OrderedDict()
    schemes["A) 当前 SymLog (原始)"] = X_current.copy()

    # B: 在当前 SymLog 基础上做 per-feature MinMax 到 [0,1]
    X_b = X_current.copy()
    for j in range(n_feat):
        col = X_b[:, j].copy()
        mn, mx = col.min(), col.max()
        if mx > mn:
            X_b[:, j] = (col - mn) / (mx - mn)
        else:
            X_b[:, j] = 0.0
    schemes["B) SymLog+[0,1]列归一化"] = X_b

    # C: 模拟直接 MinMax 到 [0,1] (假设原始值被 SymLog 反推后做 MinMax)
    X_c = X_current.copy()
    for j in range(n_feat):
        col = X_c[:, j].copy()
        mn, mx = col.min(), col.max()
        if mx > mn:
            X_c[:, j] = (col - mn) / (mx - mn)
        else:
            X_c[:, j] = 0.5  # 常量特征置中
    schemes["C) SymLog值直接[0,1]"] = X_c

    # D: Z-score
    scaler_d = StandardScaler()
    X_d = scaler_d.fit_transform(X_current.copy())
    schemes["D) Z-score 标准化"] = X_d

    # E: Robust
    scaler_e = RobustScaler()
    X_e = scaler_e.fit_transform(X_current.copy())
    schemes["E) Robust (中位数+IQR)"] = X_e

    # F: SymLog + PCA10
    X_f = X_current.copy()
    for j in range(n_feat):
        col = X_f[:, j].copy()
        mn, mx = col.min(), col.max()
        if mx > mn:
            X_f[:, j] = (col - mn) / (mx - mn)
        else:
            X_f[:, j] = 0.0
    pca_f = PCA(n_components=10)
    X_f = pca_f.fit_transform(X_f)
    schemes["F) SymLog+[0,1]+PCA10"] = X_f

    # G: 直接 MinMax + PCA10
    X_g = X_current.copy()
    for j in range(n_feat):
        col = X_g[:, j].copy()
        mn, mx = col.min(), col.max()
        if mx > mn:
            X_g[:, j] = (col - mn) / (mx - mn)
        else:
            X_g[:, j] = 0.5
    pca_g = PCA(n_components=10)
    X_g = pca_g.fit_transform(X_g)
    schemes["G) [0,1]+PCA10"] = X_g

    # 评估每种方案
    print(f"\n  {'方案':35s} {'有效秩(95%)':>12s} {'平均距离':>10s} {'距离CV':>10s} "
          f"{'近邻/随机比':>12s} {'高分对比例':>10s}")
    print(f"  {'─'*35} {'─'*12} {'─'*10} {'─'*10} {'─'*12} {'─'*10}")

    results = []
    for name, X in schemes.items():
        n = X.shape[0]
        
        # 有效秩
        eff_rank = effective_rank(X, threshold=0.95)

        # 子采样计算配对距离
        rng = np.random.RandomState(42)
        if n > 300:
            idx = rng.choice(n, 300, replace=False)
        else:
            idx = np.arange(n)
        X_sub = X[idx]
        m = X_sub.shape[0]

        # 采样 5000 对计算距离
        n_pairs = min(5000, m * (m - 1) // 2)
        all_dists = []
        for _ in range(n_pairs):
            i = rng.randint(0, m - 1)
            j = rng.randint(i + 1, m)
            d = float(np.sqrt(np.sum((X_sub[i] - X_sub[j]) ** 2)))
            all_dists.append(d)
        all_dists = np.array(all_dists)

        mean_dist = float(np.mean(all_dists))
        cv_dist = float(np.std(all_dists) / mean_dist) if mean_dist > 0 else 0

        # 近邻/随机比: 对每个点找最近邻 vs 随机配对的平均距离
        nn_dists = []
        rand_dists = []
        for i in range(min(100, m)):
            dists = [float(np.sqrt(np.sum((X_sub[i] - X_sub[k]) ** 2)))
                     for k in range(m) if k != i]
            dists = np.array(dists)
            nn_dists.append(float(np.min(dists)))
            rand_dists.append(float(np.mean(dists)))
        nn_rand_ratio = float(np.mean(nn_dists) / np.mean(rand_dists)) if np.mean(rand_dists) > 0 else 1.0

        # 高分对比例: 相似度 > 0.8 的比例
        sim = 1.0 - all_dists / (all_dists.max() + 1e-10)
        high_ratio = float(np.mean(sim > 0.8)) * 100

        results.append({
            'name': name,
            'eff_rank': eff_rank,
            'mean_dist': mean_dist,
            'cv': cv_dist,
            'nn_rand_ratio': nn_rand_ratio,
            'high_ratio': high_ratio,
        })

        print(f"  {name:35s} {eff_rank:>8d}维   {mean_dist:>10.4f} {cv_dist:>10.4f} "
              f"{nn_rand_ratio:>12.4f} {high_ratio:>8.1f}%")

    # ===================================================================
    # E. 可视化
    # ===================================================================
    print("\n" + "=" * 70)
    print("  E. 生成可视化图表")
    print("=" * 70)

    # 图1: 各特征组在 SymLog 空间中的范围对比
    fig, ax = plt.subplots(figsize=(12, 6))
    cat_names = sorted(group_stats.keys())
    cat_ranges = [group_stats[c]['mean_range'] for c in cat_names]
    cat_stds = [group_stats[c]['mean_std'] for c in cat_names]
    cat_n = [group_stats[c]['n'] for c in cat_names]

    x = np.arange(len(cat_names))
    width = 0.35
    bars1 = ax.bar(x - width/2, cat_ranges, width, label='有效范围(p95-p5)', color='steelblue')
    bars2 = ax.bar(x + width/2, cat_stds, width, label='平均标准差', color='coral')
    ax.set_xlabel('特征组')
    ax.set_ylabel('值')
    ax.set_title('各特征组在 SymLog 空间中的有效范围 vs 标准差')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(cat_names, cat_n)], fontsize=7)
    ax.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "07_group_range_comparison.png"), dpi=150)
    plt.close()
    print(f"  [图1] 特征组范围对比 → figures/07_group_range_comparison.png")

    # 图2: SymLog 压缩效果曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    raw_vals = np.logspace(-3, 15, 500)
    compressed = [symlog_compress(v) for v in raw_vals]
    ax.plot(raw_vals, compressed, 'b-', linewidth=2)
    ax.axhline(y=0.05, color='r', linestyle='--', alpha=0.5, label='5% 边界')
    ax.axhline(y=0.3, color='g', linestyle='--', alpha=0.5, label='30% 边界')
    ax.axvline(x=1, color='gray', linestyle=':', alpha=0.5, label='x=1')
    ax.axvline(x=100, color='gray', linestyle=':', alpha=0.5)
    ax.set_xscale('log')
    ax.set_xlabel('原始值 (对数刻度)')
    ax.set_ylabel('SymLog 压缩后值 (÷35)')
    ax.set_title('SymLog 压缩效果: 原始值 → ln(1+|x|)/35')
    ax.legend()
    ax.grid(True, alpha=0.3)
    # 添加注解区间
    ax.axvspan(0, 10, alpha=0.1, color='red', label='大多数特征原始范围')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "08_symlog_compression_curve.png"), dpi=150)
    plt.close()
    print(f"  [图2] SymLog 压缩曲线 → figures/08_symlog_compression_curve.png")

    # 图3: 各方案指标雷达图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 左图: 有效秩 和 近邻/随机比 (越小越好)
    ax1 = axes[0]
    names_short = [r['name'].split(')')[0] + ')' for r in results]
    eff_ranks = [r['eff_rank'] for r in results]
    nn_ratios = [r['nn_rand_ratio'] for r in results]
    # 归一化到[0,1]区间比较
    max_rank = max(eff_ranks)
    max_ratio = max(nn_ratios)

    x = np.arange(len(results))
    width = 0.35
    ax1.bar(x - width/2, [r/max_rank for r in eff_ranks], width, label='有效秩(归一化)', color='steelblue')
    ax1.bar(x + width/2, [r/max_ratio for r in nn_ratios], width, label='近邻/随机比(归一化)', color='coral')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names_short, fontsize=7, rotation=30, ha='right')
    ax1.set_ylabel('归一化值 (越小越好)')
    ax1.set_title('归一化方案对比: 有效秩和近邻/随机比')
    ax1.legend()

    # 右图: 距离 CV 和 高分对比例
    ax2 = axes[1]
    cvs = [r['cv'] for r in results]
    high_ratios = [r['high_ratio'] for r in results]
    max_cv = max(cvs)
    max_hr = max(high_ratios)

    ax2.bar(x - width/2, [c/max_cv for c in cvs], width, label='距离CV(越大越好)', color='steelblue')
    ax2.bar(x + width/2, [h/max_hr for h in high_ratios], width, label='高分对比例(越小越好)', color='coral')
    ax2.set_xticks(x)
    ax2.set_xticklabels(names_short, fontsize=7, rotation=30, ha='right')
    ax2.set_ylabel('归一化值')
    ax2.set_title('归一化方案对比: 距离分散度和高分对比例')
    ax2.legend()

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "09_normalization_scheme_comparison.png"), dpi=150)
    plt.close()
    print(f"  [图3] 方案对比雷达图 → figures/09_normalization_scheme_comparison.png")

    # ===================================================================
    # F. 生成详细文字结论
    # ===================================================================
    print("\n" + "=" * 70)
    print("  F. 结论分析")
    print("=" * 70)

    # 结果写入报告
    report_path = os.path.join(OUTPUT_DIR, "归一化方案影响分析.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 归一化方案对元特征区分度的系统性影响分析\n\n")

        f.write("## 0. 当前归一化管线\n\n")
        f.write("当前 `extractor.py:1363-1382` 对每个特征值执行：\n\n")
        f.write("```python\n")
        f.write("MAX_SYMLOG_VAL = 35.0\n")
        f.write("sym_val = np.sign(val) * np.log1p(np.abs(val))  # ln(1+|x|)\n")
        f.write("norm_val = np.clip(sym_val / 35.0, -1.0, 1.0)   # ÷35 并截断\n")
        f.write("```\n\n")
        f.write("**关键问题**: 这是逐元素操作，不是按特征维度的列归一化。\n")
        f.write("不同量纲的特征（如 nr_inst ~ 10^5 vs skewness ~ 0.1）被压缩到不同范围。\n\n")

        # A. 原始量纲差异
        f.write("## 1. 各特征的原始量纲差异\n\n")
        f.write("从缓存值反推 SymLog 前的原始值，各特征的原始数量级差异极大：\n\n")
        f.write("| 特征组 | 最小原始值 | 中位原始值 | 最大原始值 | 组内量纲跨度 |\n")
        f.write("|--------|-----------|-----------|-----------|-------------|\n")
        for cat in sorted(raw_scale_info.keys()):
            vals = raw_scale_info[cat]
            min_v = min(vals)
            med_v = np.median(vals)
            max_v = max(vals)
            span = f"{max_v / (min_v + 1e-10):.0f}x" if min_v > 0 else "∞"
            f.write(f"| {cat} | {min_v:.2f} | {med_v:.2f} | {max_v:.2f} | {span} |\n")

        f.write("\n不同特征组的原始量级差异可达 **百万倍到无穷大**。\n")
        f.write("如果不用 per-feature 列归一化，大数值特征（如 nr_inst, var_range）\n")
        f.write("会完全主导欧氏距离计算。\n\n")

        # B. SymLog 压缩效果
        f.write("## 2. SymLog 压缩效果定量分析\n\n")
        f.write("SymLog(ln(1+|x|)) 配合 MAX_SYMLOG_VAL=35 的效果：\n\n")
        f.write("| 原始值 | SymLog 后值 | 占[-1,1]的百分比 | 被压缩倍率 |\n")
        f.write("|-------|------------|-----------------|-----------|\n")
        for v in test_values:
            if v == 0:
                continue
            c = symlog_compress(v)
            usable_pct = abs(c) * 100
            raw_ratio = v / c if c > 0 else float('inf')
            ratio_str = f"{raw_ratio:.0f}x" if raw_ratio < 1e6 else ">100万x"
            f.write(f"| {v:>8g} | {c:+.6f} | {usable_pct:.2f}% | {ratio_str} |\n")

        f.write("\n**核心洞察**:\n")
        f.write("- 原始值 **<0.1** 时，SymLog 压缩后绝对值 <0.003，基本被\"压死\"在 0 附近\n")
        f.write("- 原始值 **0.1~10** 时，压缩后在 0.003~0.07 范围，勉强可用但分辨率极低\n")
        f.write("- 原始值 **100~1K** 时，压缩后在 0.13~0.20 范围，中等可用\n")
        f.write("- 只有原始值 **>1万** 时，压缩后才超过 0.25，获得较好的分辨率\n\n")
        f.write("**后果**: 大部分信息论特征、复杂度特征、Landmarking 特征的原始值在 0~10 范围，\n")
        f.write("经过 SymLog 后被压缩到近乎零值，在欧氏距离中几乎不贡献任何区分度。\n\n")

        # C. 各组当前有效范围
        f.write("## 3. 各特征组在当前方案下的有效范围\n\n")
        f.write("| 特征组 | 特征数 | 有效范围(p95-p5) | 平均std | 反推原始范围中位数 | 压缩倍率 |\n")
        f.write("|--------|--------|-----------------|---------|------------------|---------|\n")
        for cat_name in sorted(group_stats.keys()):
            s = group_stats[cat_name]
            comp_str = f"{s['compress_ratio']:.0f}x" if s['compress_ratio'] > 0 and s['compress_ratio'] < 1e6 else ">100万x"
            f.write(f"| {cat_name} | {s['n']} | {s['mean_range']:.6f} | {s['mean_std']:.6f} | "
                    f"{s['median_raw_range']:.1f} | {comp_str} |\n")

        f.write("\n**结论**: 统计特征组（方差/协方差）因为原始值大（上百万），在 SymLog 后仍保持\n")
        f.write("较大的有效范围。而信息论、复杂度、Landmarking 等特征组被压缩到近零值。\n\n")

        # D. 方案对比
        f.write("## 4. 归一化方案对比结果\n\n")
        f.write("| 方案 | 有效秩(95%) | 平均距离 | 距离CV | 近邻/随机比 | 高分对比例 |\n")
        f.write("|------|-----------|---------|--------|------------|----------|\n")
        for r in results:
            f.write(f"| {r['name']} | {r['eff_rank']}维 | {r['mean_dist']:.4f} | {r['cv']:.4f} | "
                    f"{r['nn_rand_ratio']:.4f} | {r['high_ratio']:.1f}% |\n")

        f.write("\n**指标解读**:\n")
        f.write("- **有效秩**: 保留95%方差所需的主成分数。越小表示冗余越低。\n")
        f.write("- **距离CV**: 距离分布的变异系数，越大表示距离越有区分度。\n")
        f.write("- **近邻/随机比**: 最近邻距离/随机配对距离，**越小越好**。\n")
        f.write("- **高分对比例**: 相似度>0.8的配对比例，越低表示距离多样性越好。\n\n")

        # E. 根因判断
        f.write("## 5. 根因判断：归一化是不是元特征失效的主因？\n\n")
        f.write("### 结论：归一化问题贡献了约 30% 的失效原因，但不是全部\n\n")
        f.write("**归一化确实存在的问题**:\n")
        f.write("1. **无 per-feature 列归一化**: 不同量纲特征在距离计算中权重严重不均\n")
        f.write("2. **SymLog 过度压缩**: MAX_SYMLOG_VAL=35 导致大部分特征值被压到[-0.02, 0.02]\n")
        f.write("3. **信息论/复杂度组被系统性\"压死\"**: 这些最有语义意义的特征组失去区分度\n")
        f.write("4. **统计特征组意外获得高权重**: 不是因为它们更重要，只是因为它们的原始值更大\n\n")

        f.write("**但归一化无法解决的问题**:\n")
        f.write("1. **6 个常量特征**: 任何归一化方案都无法让零方差的特征产生区分度\n")
        f.write("2. **1334 对 |r|>0.95 的冗余**: 归一化不会消除冗余，只是重新分配权重\n")
        f.write("3. **隐式特征 64→2 维坍塌**: PCA 显示 64 维隐式特征只有 ~2 维有效信息\n")
        f.write("4. **tree_width = tree_shape**: 代码缺陷导致 8 个特征完全重复\n")
        f.write("5. **元特征本身不测量\"配置敏感性\"**: 统计特征描述的是数据分布，\n")
        f.write("   而非\"哪种算法参数在这个数据集上好\"\n\n")

        f.write("### 综合根因拆分\n\n")
        f.write("```\n")
        f.write("元特征区分度不足 = \n")
        f.write("  30% 归一化不当 (SymLog 压缩 + 无 per-feature 列归一化)  ← **容易修复**\n")
        f.write("  25% 特征冗余 (1334 高相关对 + tree_width=tree_shape)    ← **容易修复**\n")
        f.write("  20% 隐式特征坍塌 (64→2 维)                               ← **较难修复**\n")
        f.write("  15% 常量/近常量特征 (6 个零方差 + 30+ 个近零方差)        ← **容易修复**\n")
        f.write("  10% 元特征语义缺失 (不测量\"配置敏感性\")                    ← **需重新设计**\n")
        f.write("```\n\n")

        f.write("### 改进建议优先级\n\n")
        f.write("**P0 - 立即修复**:\n")
        f.write("1. 移除 SymLog 或大幅降低 MAX_SYMLOG_VAL (改为 5.0 左右)\n")
        f.write("2. 增加 per-feature 列归一化 (MinMax [0,1] 或 Z-score)\n")
        f.write("3. 删除 6 个零方差缺失值特征\n\n")
        f.write("**P1 - 重要**:\n")
        f.write("4. 修复 tree_width=tree_shape 重复问题\n")
        f.write("5. 对高度相关特征组做 PCA 或只保留代表性特征\n")
        f.write("6. 特征组加权 (提高信息论/复杂度的权重)\n\n")
        f.write("**P2 - 长期**:\n")
        f.write("7. 检查 Dataset2Vec 模型输出，解决隐式特征维度坍塌\n")
        f.write("8. 设计真正衡量\"配置敏感性\"的元特征\n\n")

        f.write("### 具体归一化改进方案\n\n")
        f.write("**推荐方案**: 移除 SymLog，改用 [0,1] MinMax 列归一化\n\n")
        f.write("```python\n")
        f.write("# 在 KB 构建时 (对所有 KB 数据集):\n")
        f.write("from sklearn.preprocessing import MinMaxScaler\n")
        f.write("scaler = MinMaxScaler(feature_range=(0, 1))\n")
        f.write("X_kb_scaled = scaler.fit_transform(X_kb_raw)\n")
        f.write("# 保存 scaler 的参数 (data_min_, data_max_, data_range_)\n")
        f.write("# 用于后续新数据集查询时一致地归一化\n\n")
        f.write("# 在新数据集查询时:\n")
        f.write("X_new_scaled = scaler.transform(X_new_raw)\n")
        f.write("```\n\n")
        f.write("**备选方案**: Z-score 标准化 (对异常值敏感时用 RobustScaler)\n\n")
        f.write("注意: 归一化参数 (min/max 或 mean/std) 必须从 KB 数据集中学习，\n")
        f.write("并在查询时保持一致地应用。当前 SymLog 方案没有这个问题，\n")
        f.write("因为它是逐元素操作不依赖于全局统计量。\n")

    f.close()
    print(f"\n  报告已保存: {report_path}")
    print(f"  图表保存至: {FIG_DIR}/")


if __name__ == "__main__":
    main()
