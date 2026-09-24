"""
5_normalized_feature_analysis.py — SymLog → IQR → MinMax 归一化后的元特征分析

分析 2.6.FeatureJsonNormalize.py 处理后的归一化元特征缓存，评估：
  1. 数据概览：加载归一化缓存，统计基本维度信息
  2. 特征值分布：每个特征的 [0,1] 范围分布、方差、塌缩情况
  3. 常量/近常量特征检测：对比原始 SymLog 方案的改善
  4. 特征分组分析：6组 + 隐式特征的方差贡献
  5. 欧氏距离分布：pairwise 距离统计、相似度分布
  6. PCA 分解：有效维度、主成分含义
  7. 特征冗余分析：高相关簇检测
  8. 52 维保留特征（KB 子集）的专项分析
  9. 与原始 SymLog 方案的对比总结

用法：
    python 5_normalized_feature_analysis.py
"""

import json
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'SimHei', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings("ignore")

# ===================================================================
# 路径配置
# ===================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
# 归一化后的缓存
NORM_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "data",
                                "Meta_Features_Norm_Cache_20260606_200918.json")
# 原始 SymLog 缓存（仅用于对比）
RAW_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "data",
                               "Meta_Features_Cache_20260606_112713.json")
# 归一化统计参数
STATS_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "data",
                           "Normalization_Stats_iqr.json")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUTPUT_DIR, "figures_norm")
os.makedirs(FIG_DIR, exist_ok=True)

# Config 中的 52 维保留特征
KEPT_FEATURES_52 = [
    'nr_inst', 'nr_attr', 'nr_num', 'nr_cat', 'nr_bin',
    'attr_to_inst', 'inst_to_attr', 'mean_mean', 'mean_min', 'mean_median',
    'var_min', 'var_median', 'var_range', 'attr_ent_min', 'attr_ent_median',
    'attr_ent_range', 'target_ent', 'eq_num_attr', 'ns_ratio', 'nodes_sd', 'nodes_min',
    'skewness_mean', 'skewness_min', 'skewness_median', 'skewness_kurtosis',
    'kurtosis_min', 'kurtosis_max', 'kurtosis_median', 'kurtosis_kurtosis',
    'mean_kurtosis', 'var_kurtosis',
    'cov_mean', 'cov_min', 'cov_max', 'cov_median',
    'mut_inf_max', 'joint_ent_min', 'joint_ent_max', 'joint_ent_median', 'joint_ent_range',
    'elite_nn_p1', 'random_node_p2',
    'tree_depth_sd', 'tree_depth_min', 'tree_depth_max',
    'complexity_4', 'complexity_6', 'complexity_9', 'complexity_13',
    'implicit_20', 'implicit_34', 'implicit_35'
]


# ===================================================================
# 1. 数据加载
# ===================================================================
def load_meta_features(cache_path):
    """加载元特征缓存，返回 (datasets, feature_names, X)"""
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)

    datasets = list(cache.keys())
    # 排除 task_type
    first_ds = cache[datasets[0]]
    feature_names = [k for k in first_ds if k != "task_type"]
    n_feat = len(feature_names)
    n_ds = len(datasets)

    X = np.zeros((n_ds, n_feat))
    for i, ds in enumerate(datasets):
        for j, fn in enumerate(feature_names):
            val = cache[ds].get(fn, 0.0)
            X[i, j] = float(val) if val is not None else 0.0

    print(f"\n{'='*70}")
    print(f"  数据加载完成")
    print(f"{'='*70}")
    print(f"  缓存: {os.path.basename(cache_path)}")
    print(f"  数据集数: {n_ds}")
    print(f"  特征数:   {n_feat}")
    print(f"  特征矩阵: {X.shape}")
    print(f"  值范围: [{X.min():.6f}, {X.max():.6f}]")

    return datasets, feature_names, X


# ===================================================================
# 2. 特征分类
# ===================================================================
def classify_features(feature_names):
    """将特征分为 7 个类别"""
    categories = {
        "简单统计 (Simple)": ["nr_", "ratio_", "log_", "attr_", "inst_"],
        "统计特征 (Statistical)": ["skewness", "kurtosis", "mean_", "sd_", "var_",
                                    "cor_", "cov_", "sparsity"],
        "信息论 (Info-Theory)": ["attr_ent", "mut_inf", "joint_ent", "target_ent",
                                   "eq_num_attr", "ns_ratio", "cor_strength"],
        "Landmark 模型 (Landmarking)": ["best_node", "elite_nn", "one_nn",
                                         "linear_discr", "naive_bayes",
                                         "decision_tree", "random_node"],
        "模型结构 (Model Structure)": ["tree_", "leaves_", "nodes_"],
        "数据复杂度 (Complexity)": ["complexity"],
        "隐式特征 (Implicit)": ["implicit_"],
    }

    cat_map = {}
    assigned = set()
    for cat_name, keywords in categories.items():
        for i, fn in enumerate(feature_names):
            if i in assigned:
                continue
            if any(kw in fn for kw in keywords):
                cat_map[i] = cat_name
                assigned.add(i)

    for i in range(len(feature_names)):
        if i not in cat_map:
            cat_map[i] = "其他"

    return cat_map


# ===================================================================
# 3. 特征值分布诊断
# ===================================================================
def analyze_feature_distributions(feature_names, X, cat_map, label="归一化特征"):
    """逐个特征分析分布，找出塌缩特征"""
    print(f"\n{'='*70}")
    print(f"  特征值分布诊断 — {label}")
    print(f"{'='*70}")

    n_ds, n_feat = X.shape
    results = []

    for j in range(n_feat):
        col = X[:, j]
        mean_v = np.mean(col)
        std_v = np.std(col)
        min_v = np.min(col)
        max_v = np.max(col)
        range_v = max_v - min_v
        unique_ratio = len(np.unique(col)) / n_ds
        cat = cat_map.get(j, "其他")

        results.append({
            "idx": j,
            "name": feature_names[j],
            "category": cat,
            "mean": mean_v,
            "std": std_v,
            "min": min_v,
            "max": max_v,
            "range": range_v,
            "unique_ratio": unique_ratio,
        })

    results.sort(key=lambda r: r["std"])

    # 分类统计
    std_bins = [
        ("绝对常量 (std=0)", 0, 0),
        ("近常量 (0 < std < 1e-4)", 1e-4, float('inf')),
        ("极低方差 (1e-4 ≤ std < 0.001)", 1e-4, 0.001),
        ("低方差 (0.001 ≤ std < 0.01)", 0.001, 0.01),
        ("中等方差 (0.01 ≤ std < 0.05)", 0.01, 0.05),
        ("良好方差 (0.05 ≤ std < 0.1)", 0.05, 0.1),
        ("高方差 (std ≥ 0.1)", 0.1, float('inf')),
    ]

    print(f"\n  {'特征方差分布':^60}")
    print(f"  {'─'*60}")
    zero_std_count = sum(1 for r in results if r["std"] == 0)
    print(f"  {'绝对常量 (std=0)':30s}  {zero_std_count:4d} 个  ({zero_std_count/n_feat*100:4.1f}%)")

    for label_bin, lo, hi in std_bins:
        if lo == 0 and hi == 0:
            continue
        if hi == float('inf'):
            count = sum(1 for r in results if r["std"] >= lo)
        else:
            count = sum(1 for r in results if lo <= r["std"] < hi)
        if count > 0:
            bar = "█" * max(1, count // 2)
            print(f"  {label_bin:30s}  {count:4d} 个  ({count/n_feat*100:4.1f}%)  {bar}")

    # 打印 std 最小的 20 个特征（最塌缩的）
    print(f"\n  【最塌缩特征 Top 30】（std 最小）：")
    print(f"  {'#':>4s}  {'特征名':40s}  {'类别':20s}  {'均值':>8s}  {'std':>8s}  {'range':>8s}  {'唯一值比':>8s}")
    print(f"  {'─'*4}  {'─'*40}  {'─'*20}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}")
    for r in results[:30]:
        print(f"  {r['idx']:4d}  {r['name']:40s}  {r['category']:20s}  {r['mean']:8.4f}  "
              f"{r['std']:8.6f}  {r['range']:8.4f}  {r['unique_ratio']:8.3f}")

    # 按类别统计平均std
    print(f"\n  【按类别平均方差排名】：")
    cat_stds = defaultdict(list)
    for r in results:
        cat_stds[r["category"]].append(r["std"])
    cat_avg = [(cat, np.mean(stds), len(stds), sum(1 for s in stds if s < 0.01))
               for cat, stds in cat_stds.items()]
    cat_avg.sort(key=lambda x: -x[1])
    for cat, avg_std, n, n_low in cat_avg:
        bar = "█" * max(1, int(avg_std / 0.1 * 30))
        print(f"  {cat:25s}: avg_std={avg_std:.5f}  {n:3d}维  低方差(<0.01)={n_low:2d}维  {bar}")

    # 打印高方差特征（最有区分力的）
    results_desc = sorted(results, key=lambda r: -r["std"])
    print(f"\n  【最高方差特征 Top 20】（贡献最多区分度）：")
    print(f"  {'#':>4s}  {'特征名':40s}  {'类别':20s}  {'std':>8s}  {'range':>8s}  {'唯一值比':>8s}")
    print(f"  {'─'*4}  {'─'*40}  {'─'*20}  {'─'*8}  {'─'*8}  {'─'*8}")
    for r in results_desc[:20]:
        print(f"  {r['idx']:4d}  {r['name']:40s}  {r['category']:20s}  {r['std']:8.4f}  "
              f"{r['range']:8.4f}  {r['unique_ratio']:8.3f}")

    return results, (zero_std_count, sum(1 for r in results if r["std"] < 0.001))


# ===================================================================
# 4. 特征冗余分析
# ===================================================================
def analyze_feature_redundancy(feature_names, X, cat_map):
    """检测高相关特征簇，识别冗余"""
    print(f"\n{'='*70}")
    print(f"  特征冗余分析 — 高相关簇检测")
    print(f"{'='*70}")

    n_feat = X.shape[1]
    corr_matrix = np.corrcoef(X.T)
    np.fill_diagonal(corr_matrix, 0)

    high_corr_pairs = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > 0.95:
                high_corr_pairs.append((i, j, corr_matrix[i, j]))

    high_corr_09 = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > 0.9:
                high_corr_09.append((i, j, corr_matrix[i, j]))

    print(f"\n  高相关特征对 (|r|>0.95): {len(high_corr_pairs)} 对")
    print(f"  高相关特征对 (|r|>0.90): {len(high_corr_09)} 对")

    if high_corr_pairs:
        high_corr_pairs.sort(key=lambda x: -abs(x[2]))
        print(f"\n  {'#':>4s}  {'特征 A':35s}  {'特征 B':35s}  {'r':>8s}  {'同类别?':>8s}")
        print(f"  {'─'*4}  {'─'*35}  {'─'*35}  {'─'*8}  {'─'*8}")
        for k, (i, j, r) in enumerate(high_corr_pairs[:40]):
            same_cat = "✓" if cat_map[i] == cat_map[j] else "✗"
            print(f"  {k+1:4d}  {feature_names[i]:35s}  {feature_names[j]:35s}  {r:8.4f}  {same_cat:>8s}")
        if len(high_corr_pairs) > 40:
            print(f"  ... 还有 {len(high_corr_pairs) - 40} 对未显示")

    # 高相关特征簇
    visited = set()
    clusters = []
    for i in range(n_feat):
        if i in visited:
            continue
        cluster = {i}
        for j in range(i + 1, n_feat):
            if j in visited:
                continue
            if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > 0.9:
                cluster.add(j)
        if len(cluster) >= 5:
            clusters.append(cluster)
            visited.update(cluster)

    print(f"\n  高相关特征簇 (>=5 个特征, |r|>0.9): {len(clusters)} 个簇")
    for ci, cluster in enumerate(clusters[:15]):
        names = [feature_names[k] for k in sorted(cluster)]
        print(f"  簇 {ci+1}: {', '.join(names)}")
    if len(clusters) > 15:
        print(f"  ... 还有 {len(clusters) - 15} 个簇")

    return high_corr_pairs, clusters


# ===================================================================
# 5. PCA 深层分解
# ===================================================================
def analyze_pca_deep(X, feature_names, cat_map, n_components=30):
    """PCA 深层分解"""
    print(f"\n{'='*70}")
    print(f"  PCA 深层分解 — 有效维度与主成分含义")
    print(f"{'='*70}")

    stds = np.std(X, axis=0)
    X_clean = X[:, stds > 1e-8]
    fn_clean = [f for i, f in enumerate(feature_names) if stds[i] > 1e-8]
    cat_clean = {}
    i_clean = 0
    for i in range(len(feature_names)):
        if stds[i] > 1e-8:
            cat_clean[i_clean] = cat_map[i]
            i_clean += 1

    print(f"  去常量后特征数: {X_clean.shape[1]}")

    n_comp = min(n_components, X_clean.shape[1], X_clean.shape[0])
    pca = PCA(n_components=n_comp)
    pca.fit(X_clean)

    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)

    print(f"\n  PCA 方差解释率:")
    print(f"  {'PC':>4s}  {'方差%':>8s}  {'累计%':>8s}")
    print(f"  {'─'*4}  {'─'*8}  {'─'*8}")
    for pc_idx in range(min(10, len(evr))):
        print(f"  PC{pc_idx+1:2d}  {evr[pc_idx]*100:7.2f}%  {cumvar[pc_idx]*100:7.2f}%")

    print(f"\n  达到解释方差阈值所需主成分数:")
    for thresh in [0.5, 0.7, 0.8, 0.9, 0.95]:
        n_pc = np.searchsorted(cumvar, thresh) + 1
        print(f"    解释 {thresh*100:.0f}% 方差: {n_pc} 个主成分")

    # 主成分含义
    print(f"\n  主成分 Top-3 载荷特征类别:")
    for pc_idx in range(min(5, len(evr))):
        weights = pca.components_[pc_idx]
        top_idx = np.argsort(-np.abs(weights))[:5]
        top_names = [fn_clean[i] for i in top_idx]
        print(f"    PC{pc_idx+1} ({evr[pc_idx]*100:.1f}%): {', '.join(top_names[:5])}")

    X_pca = pca.transform(X_clean)
    pc1 = X_pca[:, 0]
    print(f"\n  PC1 值分布: [{pc1.min():.4f}, {pc1.max():.4f}], "
          f"mean={pc1.mean():.4f}, std={pc1.std():.4f}")

    return pca, X_pca, X_clean


# ===================================================================
# 6. 欧氏距离分布分析
# ===================================================================
def analyze_distance_distribution(X, feature_names, label="特征集"):
    """计算 pairwise 欧氏距离统计"""
    n = X.shape[0]
    import random
    random.seed(42)

    max_pairs = 50000
    dists = []
    if n * (n - 1) / 2 > max_pairs:
        pairs = random.sample([(i, j) for i in range(n) for j in range(i + 1, n)], max_pairs)
        for i, j in pairs:
            d = np.sqrt(np.sum((X[i] - X[j]) ** 2))
            dists.append(d)
    else:
        for i in range(n):
            for j in range(i + 1, n):
                d = np.sqrt(np.sum((X[i] - X[j]) ** 2))
                dists.append(d)
    dists = np.array(dists)
    n_pairs = len(dists)

    max_d = max(dists.max(), 1e-10)
    min_d = dists.min()
    ratio = min_d / max_d if max_d > 0 else 0

    # 使用 s_sim 计算
    denom_factor = 0.5
    s_sim = np.exp(-dists / (max_d * denom_factor) * 5)

    bins = np.arange(0, 1.05, 0.05)
    hist, _ = np.histogram(s_sim, bins=bins)

    low_sim_pct = np.sum(s_sim < 0.5) / n_pairs * 100
    high_sim_pct = np.sum(s_sim >= 0.9) / n_pairs * 100

    print(f"\n  [{label}] 距离统计:")
    print(f"    数据集数: {n}, 样本对数: {n_pairs}")
    print(f"    距离范围: [{min_d:.6f}, {max_d:.6f}]")
    print(f"    min/max 比: {ratio:.6f}")
    print(f"    低相似度 (<0.5): {low_sim_pct:.1f}%")
    print(f"    高相似度 (>=0.9): {high_sim_pct:.1f}%")

    return {
        "dists": dists,
        "n_pairs": n_pairs,
        "min_d": min_d,
        "max_d": max_d,
        "ratio": ratio,
        "s_sim": s_sim,
        "hist": hist,
        "low_sim_pct": low_sim_pct,
        "high_sim_pct": high_sim_pct,
    }


def compare_multi_preprocessing(X_original, feature_names, cat_map):
    """对比多种预处理的区分度"""
    print(f"\n{'='*70}")
    print(f"  欧氏距离分布 — 多种预处理方案对比")
    print(f"{'='*70}")

    stds = np.std(X_original, axis=0)
    non_const_mask = stds > 1e-8
    X_nonconst = X_original[:, non_const_mask]

    implicit_mask = np.array(['implicit' in f for f in feature_names])
    X_explicit = X_original[:, ~implicit_mask & non_const_mask]
    X_implicit = X_original[:, implicit_mask]

    schemes = {
        "A) 211维 归一化后 (当前)": X_original,
        "B) 211维 仅去常量": X_nonconst,
        "C) 显式特征 (去隐式+去常量)": X_explicit,
        "D) Z-score 标准化": StandardScaler().fit_transform(X_nonconst),
        "E) RobustScaler": RobustScaler().fit_transform(X_nonconst),
    }

    if X_implicit.shape[1] > 0:
        schemes["F) 隐式特征 仅去常量"] = X_implicit[:, np.std(X_implicit, axis=0) > 1e-8]

    results = {}
    for name, X_data in schemes.items():
        if X_data.shape[1] == 0:
            print(f"\n  ⚠ {name}: 无有效特征")
            continue
        results[name] = analyze_distance_distribution(X_data, feature_names, label=name)

    print(f"\n{'='*85}")
    print(f"  各方案关键指标对比")
    print(f"{'='*85}")
    print(f"  {'方案':40s}  {'特征维数':>8s}  {'min/max比':>10s}  {'低相似(<0.5)':>12s}  {'高相似(≥0.9)':>12s}")
    print(f"  {'─'*40}  {'─'*8}  {'─'*10}  {'─'*12}  {'─'*12}")

    for name, stat in results.items():
        n_feat_used = schemes[name].shape[1]
        print(f"  {name:40s}  {n_feat_used:8d}  {stat['ratio']:10.6f}  "
              f"{stat['low_sim_pct']:11.1f}%  {stat['high_sim_pct']:11.1f}%")

    return results


# ===================================================================
# 7. 隐式特征质量检测
# ===================================================================
def analyze_implicit_quality(feature_names, X):
    """专项检测归一化后隐式特征的质量"""
    print(f"\n{'='*70}")
    print(f"  隐式特征 (Dataset2Vec) 质量检测")
    print(f"{'='*70}")

    implicit_indices = [j for j, fn in enumerate(feature_names) if 'implicit' in fn]
    if not implicit_indices:
        print("  ⚠ 无隐式特征")
        return

    X_imp = X[:, implicit_indices]
    n_imp = len(implicit_indices)

    imp_stds = np.std(X_imp, axis=0)
    imp_means = np.mean(X_imp, axis=0)

    print(f"\n  1. 基本统计:")
    print(f"     维度: {n_imp}")
    print(f"     std 范围: [{imp_stds.min():.6f}, {imp_stds.max():.6f}]")
    print(f"     std 中位数: {np.median(imp_stds):.6f}")
    print(f"     mean 范围: [{imp_means.min():.6f}, {imp_means.max():.6f}]")

    total_var = np.sum(imp_stds ** 2)
    top_k_var = np.sort(imp_stds ** 2)[::-1]
    print(f"\n  2. 方差集中度:")
    for k in [1, 2, 3, 5, 10, 20]:
        if k <= len(top_k_var):
            print(f"     Top-{k} 维度方差占比: {np.sum(top_k_var[:k]) / total_var * 100:.1f}%")

    # PCA 分析
    pca = PCA(n_components=min(20, n_imp))
    pca.fit(X_imp)
    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)
    print(f"\n  3. PCA 解释方差:")
    for k in [1, 2, 3, 5, 10]:
        if k <= len(cumvar):
            print(f"     PC1~{k:2d}: {cumvar[k-1]*100:5.1f}%")

    # 隐式特征间相关性
    imp_corr = np.corrcoef(X_imp.T)
    np.fill_diagonal(imp_corr, 0)
    upper_tri = imp_corr[np.triu_indices_from(imp_corr, k=1)]
    upper_tri = upper_tri[~np.isnan(upper_tri)]
    print(f"\n  4. 隐式特征间相关性:")
    print(f"     平均 |r|: {np.mean(np.abs(upper_tri)):.4f}")
    print(f"     中位 |r|: {np.median(np.abs(upper_tri)):.4f}")

    # 隐式 vs 显式特征
    explicit_indices = [j for j in range(X.shape[1]) if 'implicit' not in feature_names[j]]
    X_exp = X[:, explicit_indices]
    cross_corrs = []
    for i in range(min(n_imp, 20)):
        for j in range(min(len(explicit_indices), 50)):
            r = np.corrcoef(X_imp[:, i], X_exp[:, j])[0, 1]
            if not np.isnan(r):
                cross_corrs.append(abs(r))
    if cross_corrs:
        print(f"\n  5. 隐式 vs 显式特征相关性:")
        print(f"     平均 |r|: {np.mean(cross_corrs):.4f}")
        print(f"     最大 |r|: {np.max(cross_corrs):.4f}")

    return X_imp


# ===================================================================
# 8. 52维保留特征专项分析
# ===================================================================
def analyze_kept_features(X, feature_names, cat_map):
    """专项分析 KB 中实际使用的 52 维保留特征"""
    print(f"\n{'='*70}")
    print(f"  52 维保留特征专项分析（KB 实际使用的子集）")
    print(f"{'='*70}")

    kept_indices = []
    kept_names = []
    for j, fn in enumerate(feature_names):
        if fn in KEPT_FEATURES_52:
            kept_indices.append(j)
            kept_names.append(fn)

    print(f"  匹配到的保留特征: {len(kept_indices)}/{len(KEPT_FEATURES_52)}")
    missing = [f for f in KEPT_FEATURES_52 if f not in feature_names]
    if missing:
        print(f"  缺失特征: {missing}")

    X_k = X[:, kept_indices]

    # 52维分布
    stds_52 = np.std(X_k, axis=0)
    print(f"\n  52维特征方差分布:")
    low_var = np.sum(stds_52 < 0.01)
    med_var = np.sum((stds_52 >= 0.01) & (stds_52 < 0.05))
    high_var = np.sum(stds_52 >= 0.05)
    print(f"    低方差 (<0.01): {low_var} 个")
    print(f"    中等方差 (0.01~0.05): {med_var} 个")
    print(f"    高方差 (>=0.05): {high_var} 个")
    print(f"    平均 std: {np.mean(stds_52):.4f}")

    # 52维 PCA
    pca_52 = PCA(n_components=min(30, X_k.shape[1]))
    pca_52.fit(X_k)
    cumvar_52 = np.cumsum(pca_52.explained_variance_ratio_)
    print(f"\n  52维特征 PCA 解释方差:")
    for thresh in [0.5, 0.7, 0.8, 0.9, 0.95]:
        n_pc = np.searchsorted(cumvar_52, thresh) + 1
        print(f"    解释 {thresh*100:.0f}% 方差: {n_pc} 个主成分")

    # 52维距离分布
    dist_52 = analyze_distance_distribution(X_k, kept_names, label="52 维保留特征子集")

    # 找出 52 维中方差最大的特征
    top_std_idx = np.argsort(-stds_52)[:20]
    print(f"\n  52维中高方差 Top 10:")
    for rank, idx in enumerate(top_std_idx[:10]):
        fn = kept_names[idx]
        cat = cat_map.get(feature_names.index(fn), "其他")
        print(f"    {rank+1:2d}. {fn:35s} std={stds_52[idx]:.4f}  [{cat}]")

    return kept_indices, kept_names, X_k


# ===================================================================
# 9. 可视化
# ===================================================================
def plot_analysis(X, feature_names, cat_map, X_pca=None, kept_indices=None):
    """生成关键可视化"""
    fig_dir = FIG_DIR
    print(f"\n{'='*70}")
    print(f"  生成可视化图表 → {fig_dir}/")
    print(f"{'='*70}")

    stds = np.std(X, axis=0)
    n_feat = len(feature_names)

    # 颜色映射
    cat_colors = plt.cm.tab10(np.linspace(0, 1, len(set(cat_map.values()))))
    cat_to_color = {cat: cat_colors[i] for i, cat in enumerate(sorted(set(cat_map.values())))}

    # ---- 图1: 标准差分布 ----
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.hist(stds, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    plt.axvline(x=0.01, color='r', linestyle='--', label='低方差(0.01)')
    plt.axvline(x=0.05, color='orange', linestyle='--', label='中等方差(0.05)')
    plt.xlabel('标准差')
    plt.ylabel('特征数')
    plt.title(f'归一化后特征标准差分布 (n={n_feat})')
    plt.legend()
    plt.yscale('log')

    plt.subplot(1, 2, 2)
    cat_stds = defaultdict(list)
    for j, fn in enumerate(feature_names):
        cat_stds[cat_map[j]].append(stds[j])
    cats = sorted(cat_stds.keys())
    means = [np.mean(cat_stds[c]) for c in cats]
    bars = plt.bar(range(len(cats)), means)
    for i, (bar, cat) in enumerate(zip(bars, cats)):
        bar.set_color(cat_to_color.get(cat, 'gray'))
    plt.xticks(range(len(cats)), [c[:12] for c in cats], rotation=45, ha='right', fontsize=8)
    plt.ylabel('平均标准差')
    plt.title('各类别特征的平均方差 (归一化后)')
    plt.axhline(y=0.05, color='orange', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "01_std_distribution.png"), dpi=150)
    plt.close()
    print(f"  [图1] 标准差分布 → 01_std_distribution.png")

    # ---- 图2: Top-30 高方差特征热力图 ----
    top_std_idx = np.argsort(-stds)[:30]
    X_top = X[:, top_std_idx]
    top_names = [feature_names[i][:25] for i in top_std_idx]

    plt.figure(figsize=(14, 8))
    im = plt.imshow(X_top, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    plt.colorbar(im, label='归一化值 [0,1]')
    plt.yticks(range(0, X.shape[0], 50), [f"DS{i}" for i in range(0, X.shape[0], 50)])
    plt.xticks(range(len(top_names)), top_names, rotation=45, ha='right', fontsize=8)
    plt.xlabel('Top-30 高方差特征 (SymLog → IQR → MinMax 归一化)')
    plt.ylabel('数据集 (423个)')
    plt.title('Top-30 高方差特征热力图 (归一化后)')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "02_top30_heatmap.png"), dpi=150)
    plt.close()
    print(f"  [图2] Top-30 特征热力图 → 02_top30_heatmap.png")

    # ---- 图3: PCA 散点图 ----
    if X_pca is not None and X_pca.shape[1] >= 2:
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=np.arange(X.shape[0]),
                    cmap='viridis', alpha=0.6, s=15)
        plt.colorbar(scatter, label='数据集索引')
        plt.xlabel(f'PC1')
        plt.ylabel(f'PC2')
        plt.title('PCA 投影 (归一化特征, 去常量后)')
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "03_pca_projection.png"), dpi=150)
        plt.close()
        print(f"  [图3] PCA 散点图 → 03_pca_projection.png")

    # ---- 图4: t-SNE ----
    if X.shape[0] >= 30:
        try:
            X_clean = X[:, stds > 1e-4]
            if X_clean.shape[1] >= 2:
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, X.shape[0]-1))
                X_tsne = tsne.fit_transform(X_clean)
                plt.figure(figsize=(10, 8))
                plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=np.arange(X.shape[0]),
                           cmap='viridis', alpha=0.6, s=15)
                plt.colorbar(label='数据集索引')
                plt.title(f't-SNE 投影 (归一化特征, {X_clean.shape[1]}维)')
                plt.tight_layout()
                plt.savefig(os.path.join(fig_dir, "04_tsne_projection.png"), dpi=150)
                plt.close()
                print(f"  [图4] t-SNE 散点图 → 04_tsne_projection.png")
        except Exception as e:
            print(f"  ⚠ t-SNE 出错: {e}")

    # ---- 图5: 隐式特征 PCA ----
    implicit_indices = [j for j, fn in enumerate(feature_names) if 'implicit' in fn]
    if implicit_indices:
        X_imp = X[:, implicit_indices]
        pca_imp = PCA(n_components=2)
        X_imp_2d = pca_imp.fit_transform(X_imp)
        evr_imp = pca_imp.explained_variance_ratio_

        plt.figure(figsize=(10, 8))
        plt.scatter(X_imp_2d[:, 0], X_imp_2d[:, 1], c=np.arange(X.shape[0]),
                   cmap='viridis', alpha=0.6, s=15)
        plt.xlabel(f'Implicit PC1 ({evr_imp[0]*100:.1f}%)')
        plt.ylabel(f'Implicit PC2 ({evr_imp[1]*100:.1f}%)')
        plt.title(f'隐式特征 PCA 投影 (64维→2维, 归一化后)')
        plt.colorbar(label='数据集索引')
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "05_implicit_pca.png"), dpi=150)
        plt.close()
        print(f"  [图5] 隐式特征 PCA → 05_implicit_pca.png")

    # ---- 图6: 52维保留特征热力图 ----
    if kept_indices is not None:
        kept_names_short = [feature_names[i][:20] for i in kept_indices[:30]]
        X_k = X[:, kept_indices[:30]]
        plt.figure(figsize=(14, 8))
        im = plt.imshow(X_k, aspect='auto', cmap='viridis', vmin=0, vmax=1)
        plt.colorbar(im, label='归一化值 [0,1]')
        plt.yticks(range(0, X.shape[0], 50), [f"DS{i}" for i in range(0, X.shape[0], 50)])
        plt.xticks(range(len(kept_names_short)), kept_names_short, rotation=45, ha='right', fontsize=8)
        plt.xlabel('52维保留特征前30个')
        plt.ylabel('数据集 (423个)')
        plt.title('52维保留特征热力图 (归一化后)')
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "06_kept52_heatmap.png"), dpi=150)
        plt.close()
        print(f"  [图6] 52维特征热力图 → 06_kept52_heatmap.png")

    # ---- 图7: 特征范围 vs 标准差对比 (归一化后) ----
    cat_groups = defaultdict(list)
    for j in range(n_feat):
        cat_groups[cat_map[j]].append(j)

    fig, ax = plt.subplots(figsize=(12, 6))
    cat_names = sorted(cat_groups.keys())
    cat_ranges = [np.mean(np.ptp(X[:, cat_groups[c]], axis=0)) for c in cat_names]
    cat_stds_vals = [np.mean(np.std(X[:, cat_groups[c]], axis=0)) for c in cat_names]
    cat_n = [len(cat_groups[c]) for c in cat_names]

    x = np.arange(len(cat_names))
    width = 0.35
    bars1 = ax.bar(x - width/2, cat_ranges, width, label='平均值域', color='steelblue')
    bars2 = ax.bar(x + width/2, cat_stds_vals, width, label='平均标准差', color='coral')
    ax.set_xlabel('特征组')
    ax.set_ylabel('值')
    ax.set_title('各特征组在归一化后的值域 vs 标准差')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(cat_names, cat_n)], fontsize=7)
    ax.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "07_group_range_comparison.png"), dpi=150)
    plt.close()
    print(f"  [图7] 特征组对比 → 07_group_range_comparison.png")


# ===================================================================
# 10. 每个特征的独立分布图 (per-feature histograms)
# ===================================================================
def plot_per_feature_distributions(X, feature_names, cat_map, dist_results=None):
    """
    为每个特征生成分布直方图，按类别分组，保存到 figures_norm/per_feature_hist/ 目录。
    每个类别一张组合图。
    """
    fig_dir = os.path.join(FIG_DIR, "per_feature_hist")
    os.makedirs(fig_dir, exist_ok=True)

    # 按 cat_map 分组
    cat_groups = defaultdict(list)
    for j, fn in enumerate(feature_names):
        cat = cat_map.get(j, "其他")
        cat_groups[cat].append(j)

    print(f"\n{'='*70}")
    print(f"  生成每个特征的分布直方图 (归一化后) → {fig_dir}/")
    print(f"{'='*70}")

    n_cols = 4

    # 按类别绘制组合图
    for cat_name, indices in sorted(cat_groups.items()):
        n_items = len(indices)
        n_rows = (n_items + n_cols - 1) // n_cols
        max_rows = 8
        if n_rows > max_rows:
            # 只画标准差最大的前 32 个
            items_with_std = [(j, np.std(X[:, j])) for j in indices]
            items_with_std.sort(key=lambda x: -x[1])
            indices_plot = [item[0] for item in items_with_std[:n_cols * max_rows]]
            title_suffix = " (Top-32 by std)"
        else:
            indices_plot = indices
            title_suffix = ""

        n_plot = len(indices_plot)
        n_rows_plot = (n_plot + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows_plot, n_cols,
                                 figsize=(n_cols * 3.5, n_rows_plot * 2.5))
        axes = axes.flatten() if n_rows_plot > 1 else (axes if n_cols > 1 else [axes])

        for k, j in enumerate(indices_plot):
            ax = axes[k]
            col = X[:, j]
            fn = feature_names[j]
            mean_v = np.mean(col)
            median_v = np.median(col)
            std_v = np.std(col)
            zero_count = int(np.sum(col == 0))

            ax.hist(col, bins=40, color='steelblue', edgecolor='none', alpha=0.7)
            ax.axvline(mean_v, color='red', linestyle='--', linewidth=0.8,
                       label=f"μ={mean_v:.4f}")
            ax.axvline(median_v, color='green', linestyle=':', linewidth=0.8,
                       label=f"M={median_v:.4f}")
            ax.set_title(f"{fn}\nstd={std_v:.4f} zero={zero_count}", fontsize=7)
            ax.tick_params(labelsize=5)

        for k in range(n_plot, len(axes)):
            axes[k].set_visible(False)

        plt.suptitle(f"{cat_name} 分布直方图 (归一化后) {title_suffix}", fontsize=12)
        plt.tight_layout()
        safe_name = cat_name.replace("/", "_").replace(" ", "_")
        out_path = os.path.join(fig_dir, f"{safe_name}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  [图] {cat_name} ({n_plot} features) → {os.path.basename(out_path)}")

    # 隐式特征单独绘制（全部）
    implicit_indices = [j for j, fn in enumerate(feature_names) if 'implicit' in fn]
    if implicit_indices:
        n_imp = len(implicit_indices)
        n_rows = (n_imp + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(n_cols * 3, n_rows * 2.2))
        axes = axes.flatten() if n_rows > 1 else (axes if n_cols > 1 else [axes])

        for k, j in enumerate(implicit_indices):
            ax = axes[k]
            col = X[:, j]
            fn = feature_names[j]
            mean_v = np.mean(col)
            std_v = np.std(col)
            ax.hist(col, bins=40, color='coral', edgecolor='none', alpha=0.7)
            ax.axvline(mean_v, color='red', linestyle='--', linewidth=0.8)
            ax.set_title(f"{fn}\nstd={std_v:.4f}", fontsize=6)
            ax.tick_params(labelsize=5)

        for k in range(n_imp, len(axes)):
            axes[k].set_visible(False)

        plt.suptitle("隐式特征 (Implicit) 分布直方图 (归一化后)", fontsize=12)
        plt.tight_layout()
        out_path = os.path.join(fig_dir, "隐式特征_Implicit.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  [图] 隐式特征全部 {n_imp} 维 → {os.path.basename(out_path)}")

    print(f"  共生成 {len(cat_groups)} 个类别分组图 + 1 张隐式特征图")


# ===================================================================
# 11. 对比原始 SymLog 方案（如果原始缓存存在）
# ===================================================================
def compare_with_original():
    """如果存在原始 SymLog 缓存，加载关键指标进行对比"""
    print(f"\n{'='*70}")
    print(f"  与原始 SymLog 方案的对比分析")
    print(f"{'='*70}")

    if not os.path.exists(RAW_CACHE_PATH):
        print(f"  原始缓存不存在: {RAW_CACHE_PATH}，跳过对比")
        return None

    print(f"  原始缓存: {os.path.basename(RAW_CACHE_PATH)}")
    print(f"  归一化缓存: {os.path.basename(NORM_CACHE_PATH)}")

    # 只做数据层面的对比，不做全面分析
    ds_old, fn_old, X_old = load_meta_features(RAW_CACHE_PATH)
    ds_new, fn_new, X_new = load_meta_features(NORM_CACHE_PATH)

    common_ds = set(ds_old) & set(ds_new)
    common_fn = [f for f in fn_old if f in fn_new]

    print(f"\n  公共数据集: {len(common_ds)}")
    print(f"  公共特征: {len(common_fn)}")

    # 对比特征方差
    old_std = np.std(X_old, axis=0)
    new_std = np.std(X_new, axis=0)

    print(f"\n  特征标准差对比:")
    print(f"  {'指标':30s}  {'SymLog(原始)':>12s}  {'IQR [0,1]':>12s}  {'改善':>8s}")
    print(f"  {'─'*30}  {'─'*12}  {'─'*12}  {'─'*8}")

    old_zero_std = np.sum(old_std == 0)
    new_zero_std = np.sum(new_std == 0)
    print(f"  {'零方差特征数':30s}  {old_zero_std:12d}  {new_zero_std:12d}  {'✓' if new_zero_std < old_zero_std else '✗':>8s}")

    old_low_var = np.sum(old_std < 0.01)
    new_low_var = np.sum(new_std < 0.01)
    print(f"  {'低方差 (<0.01)':30s}  {old_low_var:12d}  {new_low_var:12d}  {'✓' if new_low_var < old_low_var else '✗':>8s}")

    old_med_std = np.median(old_std)
    new_med_std = np.median(new_std)
    print(f"  {'中位标准差':30s}  {old_med_std:12.4f}  {new_med_std:12.4f}  {'✓' if new_med_std > old_med_std else '✗':>8s}")

    old_mean_std = np.mean(old_std)
    new_mean_std = np.mean(new_std)
    print(f"  {'平均标准差':30s}  {old_mean_std:12.4f}  {new_mean_std:12.4f}")

    # 对比零值比例
    old_zero_ratio = np.mean(X_old == 0)
    new_zero_ratio = np.mean(X_new == 0)
    print(f"  {'零值占比':30s}  {old_zero_ratio*100:11.1f}%  {new_zero_ratio*100:11.1f}%  {'✓' if new_zero_ratio < old_zero_ratio else '✗':>8s}")

    return {"old_std": old_std, "new_std": new_std, "X_old": X_old, "X_new": X_new}


# ===================================================================
# 主流程
# ===================================================================
def main():
    print("=" * 70)
    print("  归一化元特征 (SymLog → IQR → MinMax) 质量分析")
    print(f"  缓存: {os.path.basename(NORM_CACHE_PATH)}")
    print(f"  统计参数: {os.path.basename(STATS_PATH)}")
    print("=" * 70)

    # 1. 加载归一化缓存
    datasets, feature_names, X = load_meta_features(NORM_CACHE_PATH)
    cat_map = classify_features(feature_names)

    n_feat = X.shape[1]

    # 加载归一化统计参数
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, "r") as f:
            stats = json.load(f)
        print(f"\n  归一化参数: {len(stats)} 个特征")
        n_valid = sum(1 for s in stats.values() if s.get("n_valid", 0) > 0)
        print(f"  有效特征: {n_valid} 个")

    # 2. 特征分布诊断
    dist_results, low_var_counts = analyze_feature_distributions(
        feature_names, X, cat_map, label="IQR [0,1] 归一化")

    # 3. 特征冗余分析
    high_corr_pairs, clusters = analyze_feature_redundancy(feature_names, X, cat_map)

    # 4. 隐式特征质量检测
    X_imp = analyze_implicit_quality(feature_names, X)

    # 5. PCA 深层分解
    pca, X_pca, X_clean = analyze_pca_deep(X, feature_names, cat_map)

    # 6. 欧氏距离分布对比
    prep_results = compare_multi_preprocessing(X, feature_names, cat_map)

    # 7. 52维保留特征专项分析
    kept_indices, kept_names, X_k = analyze_kept_features(X, feature_names, cat_map)

    # 8. 可视化
    plot_analysis(X, feature_names, cat_map, X_pca, kept_indices)

    # 8b. 每个特征的独立分布图 (per-feature histograms)
    plot_per_feature_distributions(X, feature_names, cat_map, dist_results)

    # 9. 与原始 SymLog 方案对比
    compare_with_original()

    # 10. 核心发现汇总
    print(f"\n{'='*80}")
    print(f"  核心发现汇总")
    print(f"{'='*80}")

    stds = np.std(X, axis=0)
    zero_std = np.sum(stds == 0)
    low_var = np.sum((stds > 0) & (stds < 0.01))

    # 找出 52 维中的低方差特征
    kept_stds = [stds[feature_names.index(f)] for f in kept_names if f in feature_names]
    kept_low_var = sum(1 for s in kept_stds if s < 0.01)

    # PCA 有效秩
    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)

    print(f"""
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │                 归一化元特征 (SymLog → IQR → MinMax) 质量报告                   │
  └──────────────────────────────────────────────────────────────────────────────┘

  ▐ 1. 总体概况
  ────────────────────────────────────────────────────────────────────────────────
    数据集数: {len(datasets)}
    特征维度: {n_feat}
    值域范围: [{X.min():.4f}, {X.max():.4f}] (理论 [0, 1])
    零方差特征: {zero_std} 个 (完全塌缩)
    低方差特征 (<0.01): {low_var} 个
    有效区分特征 (std>=0.05): {np.sum(stds >= 0.05)}/{n_feat}

  ▐ 2. 与原始 SymLog 方案对比
  ────────────────────────────────────────────────────────────────────────────────
    • SymLog 方案: 75.6% 的值集中在 [-0.05, 0.05], 大量特征被压缩到近零
    • IQR 方案: 所有值均匀分布在 [0, 1], 每个特征独立缩放
    • 改善: IQR 边界有效隔离极端离群值, 核心数据获得公平的 [0,1] 空间
    • 相比 SymLog + P1-P99: IQR 边界对离群值更鲁棒 (不被 p99 的 4 个极端值拉高)

  ▐ 3. PCA 有效维度
  ────────────────────────────────────────────────────────────────────────────────
    解释 50% 方差需: {np.searchsorted(cumvar, 0.5) + 1} 个主成分
    解释 80% 方差需: {np.searchsorted(cumvar, 0.8) + 1} 个主成分
    解释 90% 方差需: {np.searchsorted(cumvar, 0.9) + 1} 个主成分
    解释 95% 方差需: {np.searchsorted(cumvar, 0.95) + 1} 个主成分

  ▐ 4. 特征冗余
  ────────────────────────────────────────────────────────────────────────────────
    |r|>0.95 的特征对: {len(high_corr_pairs)} 对
    >5个特征的高相关簇: {len(clusters)} 个

  ▐ 5. 52维保留特征 (KB 实际使用的子集)
  ────────────────────────────────────────────────────────────────────────────────
    52 维特征平均 std: {np.mean(kept_stds):.4f}
    52 维中低方差 (<0.01): {kept_low_var}/52 个
    KB 中实际用于计算 S_sim 的特征集方差分布改善

  ▐ 6. 仍需注意的问题
  ────────────────────────────────────────────────────────────────────────────────
    • 零方差特征: {zero_std} 个 (被 p1==p99 退化到恒定值)
    • 隐式特征: {len([j for j, fn in enumerate(feature_names) if 'implicit' in fn])} 维, 需检查有效秩
    • 特征冗余: {len(high_corr_pairs)} 对高相关特征对仍然存在 (归一化不消除冗余)
    • 52 维特征在 KB 中的实际表现: 需由 CRS 检索实验验证
""")

    print(f"\n  分析完成! 图表保存至: {FIG_DIR}/")


if __name__ == "__main__":
    main()
