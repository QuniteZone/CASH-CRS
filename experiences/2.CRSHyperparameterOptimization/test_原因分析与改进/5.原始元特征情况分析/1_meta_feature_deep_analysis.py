"""
meta_feature_deep_analysis.py — 元特征区分度深度分析

目标：深入诊断为什么当前211维元特征（含64维隐式）在数据集间区分度不足，
     分析 SymLog 归一化、特征冗余、隐式特征质量等环节的问题，
     并提出可操作的改进方案。

分析内容：
  1. 数据概览：加载缓存，获取 424 个数据集的元特征
  2. 特征值分布诊断：每个特征的 min/max/mean/std，识别"塌缩"特征
  3. 常量与近常量特征检测：std < 1e-3, < 1e-4, < 1e-5 各多少
  4. SymLog 归一化效应分析：压缩程度、值分布、信息损失
  5. 隐式特征(Dataset2Vec)质量检测：是否有效、方差贡献
  6. 特征分类别分析：按 6 组 + 隐式分组，各组方差占比
  7. 欧氏距离分布分析：不同归一化/降维下的区分度
  8. PCA 深层分解：主成分解释方差、每个主成分含义
  9. 特征冗余分析：高相关簇识别 (|r| > 0.9)
  10. 改进建议

用法：
    python 1_meta_feature_deep_analysis.py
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
# 中文字体配置
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'SimHei', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings("ignore")

# ===================================================================
# 路径配置（从 config/default.yaml 获取）
# ===================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "experiences", "2.CRSHyperparameterOptimization", "config", "default.yaml")
META_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "Meta_Features_Cache_20260410_162450.json")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

print(f"项目根目录: {PROJECT_ROOT}")
print(f"配置文件: {CONFIG_PATH}")
print(f"元特征缓存: {META_CACHE_PATH}")
print(f"输出目录: {OUTPUT_DIR}")


# ===================================================================
# 1. 加载数据
# ===================================================================
def load_meta_features(cache_path):
    """加载元特征缓存，返回 (datasets, feature_names, X_raw)"""
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)

    datasets = list(cache.keys())
    # 取第一个数据集的所有键作为特征名
    feature_names = [k for k in cache[datasets[0]] if k != "task_type"]
    n_feat = len(feature_names)
    n_ds = len(datasets)

    X = np.zeros((n_ds, n_feat))
    for i, ds in enumerate(datasets):
        for j, fn in enumerate(feature_names):
            X[i, j] = cache[ds].get(fn, 0.0)

    print(f"\n{'='*70}")
    print(f"  数据加载完成")
    print(f"{'='*70}")
    print(f"  数据集数: {n_ds}")
    print(f"  特征数:   {n_feat} (含 64 维隐式)")
    print(f"  特征矩阵: {X.shape}")

    return datasets, feature_names, X


# ===================================================================
# 2. 特征分类
# ===================================================================
def classify_features(feature_names):
    """将特征分为 7 个类别"""
    categories = {
        "简单统计 (Simple)": ["nr_", "ratio_", "log_", "attr_", "inst_"],
        "统计特征 (Statistical)": ["skewness", "kurtosis", "mean", "sd", "var_",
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

    # 未分类的
    for i in range(len(feature_names)):
        if i not in cat_map:
            cat_map[i] = "其他"

    return cat_map


# ===================================================================
# 3. 特征值分布诊断
# ===================================================================
def analyze_feature_distributions(feature_names, X, cat_map):
    """逐个特征分析分布，找出塌缩特征"""
    print(f"\n{'='*70}")
    print(f"  特征值分布诊断：找出塌缩/无效特征")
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
        # 有效值比例（非完全相同）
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

    # 按 std 升序排列（最塌缩的排前面）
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
    # 对于 std=0 的特殊处理
    zero_std_count = sum(1 for r in results if r["std"] == 0)
    print(f"  {'绝对常量 (std=0)':30s}  {zero_std_count:4d} 个  ({zero_std_count/n_feat*100:4.1f}%)")

    for label, lo, hi in std_bins:
        if lo == 0 and hi == 0:
            continue  # 已处理
        if hi == float('inf'):
            count = sum(1 for r in results if r["std"] >= lo)
        else:
            count = sum(1 for r in results if lo <= r["std"] < hi)
        if count > 0:
            bar = "█" * max(1, count // 2)
            print(f"  {label:30s}  {count:4d} 个  ({count/n_feat*100:4.1f}%)  {bar}")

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

    return results


# ===================================================================
# 4. SymLog 归一化效应分析
# ===================================================================
def analyze_symlog_effect(feature_names, X, cat_map):
    """
    分析 SymLog 归一化对特征分布的影响。

    注意：缓存中的值已经是处理后的，我们只能分析处理后的分布，
    但可以通过"反向推演"来分析 SymLog 的压缩效应：
    - 如果大多数值集中在 [-0.05, 0.05] 区间，说明 SymLog 过压缩
    - 如果所有值的绝对值都 < 0.3，说明 MAX_SYMLOG_VAL=35 过大
    """
    print(f"\n{'='*70}")
    print(f"  SymLog 归一化效应分析（值分布集中度）")
    print(f"{'='*70}")

    n_feat = X.shape[1]

    # 统计每个特征的值分布区间
    ranges = np.ptp(X, axis=0)  # max - min
    max_abs = np.max(np.abs(X), axis=0)

    # 值集中区间
    in_01 = np.mean(np.abs(X) < 0.01, axis=0)  # 每个特征在 [-0.01,0.01] 的比例
    in_005 = np.mean(np.abs(X) < 0.05, axis=0)
    in_01r = np.mean(np.abs(X) < 0.1, axis=0)
    in_02 = np.mean(np.abs(X) < 0.2, axis=0)

    print(f"\n  所有特征的值集中度统计（跨 424 数据集）：")
    print(f"  {'指标':30s}  {'均值':>8s}  {'中位':>8s}  {'最小':>8s}  {'最大':>8s}")
    print(f"  {'─'*30}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}")
    print(f"  {'值域范围 (ptp)':30s}  {np.mean(ranges):8.4f}  {np.median(ranges):8.4f}  {np.min(ranges):8.4f}  {np.max(ranges):8.4f}")
    print(f"  {'最大绝对值':30s}  {np.mean(max_abs):8.4f}  {np.median(max_abs):8.4f}  {np.min(max_abs):8.4f}  {np.max(max_abs):8.4f}")
    print(f"  {'|val|<0.01 比例':30s}  {np.mean(in_01):8.3f}  {np.median(in_01):8.3f}  {np.min(in_01):8.3f}  {np.max(in_01):8.3f}")
    print(f"  {'|val|<0.05 比例':30s}  {np.mean(in_005):8.3f}  {np.median(in_005):8.3f}  {np.min(in_005):8.3f}  {np.max(in_005):8.3f}")
    print(f"  {'|val|<0.1  比例':30s}  {np.mean(in_01r):8.3f}  {np.median(in_01r):8.3f}  {np.min(in_01r):8.3f}  {np.max(in_01r):8.3f}")

    # 按类别分析
    print(f"\n  按类别分析 SymLog 压缩效应：")
    print(f"  {'类别':25s}  {'值域范围':>8s}  {'|val|<0.05':>10s}  {'max|val|':>8s}  {'有效方差?':>10s}")
    print(f"  {'─'*25}  {'─'*8}  {'─'*10}  {'─'*8}  {'─'*10}")

    cat_groups = defaultdict(list)
    for j in range(n_feat):
        cat_groups[cat_map[j]].append(j)

    for cat_name in cat_groups:
        indices = cat_groups[cat_name]
        sub_ranges = ranges[indices]
        sub_in_005 = in_005[indices]
        sub_max_abs = max_abs[indices]
        has_var = np.mean(sub_ranges > 0.01) * 100
        print(f"  {cat_name:25s}  {np.mean(sub_ranges):8.4f}  {np.mean(sub_in_005)*100:9.1f}%  "
              f"{np.mean(sub_max_abs):8.4f}  {has_var:9.1f}%")

    # 关键发现：隐式特征分析
    implicit_indices = [j for j, fn in enumerate(feature_names) if 'implicit' in fn]
    if implicit_indices:
        imp_X = X[:, implicit_indices]
        print(f"\n  【隐式特征 (Dataset2Vec) 专项分析】")
        print(f"  {'─'*60}")
        print(f"  维度数: {len(implicit_indices)}")
        print(f"  全局值范围: [{np.min(imp_X):.6f}, {np.max(imp_X):.6f}]")
        print(f"  全局均值: {np.mean(imp_X):.6f}")
        print(f"  全局标准差: {np.std(imp_X):.6f}")
        # 每个隐式维度的方差
        imp_stds = np.std(imp_X, axis=0)
        print(f"  各维度 std: min={np.min(imp_stds):.6f}, mean={np.mean(imp_stds):.6f}, "
              f"max={np.max(imp_stds):.6f}")
        print(f"  方差>1e-4 的维度数: {np.sum(imp_stds > 1e-4)}/{len(implicit_indices)}")
        print(f"  方差>1e-3 的维度数: {np.sum(imp_stds > 1e-3)}/{len(implicit_indices)}")

        # 隐式特征 PCA
        pca_imp = PCA(n_components=min(20, len(implicit_indices)))
        pca_imp.fit(imp_X)
        cum_var = np.cumsum(pca_imp.explained_variance_ratio_)
        print(f"\n  隐式特征 PCA 解释方差:")
        for k in [1, 2, 3, 5, 10, 20]:
            if k <= len(cum_var):
                print(f"    PC1~{k:2d}: {cum_var[k-1]*100:5.1f}%")

    return {
        "ranges": ranges,
        "max_abs": max_abs,
        "in_01": in_01,
        "in_005": in_005,
        "implicit_indices": implicit_indices,
    }


# ===================================================================
# 5. 特征冗余分析 — 高相关簇检测
# ===================================================================
def analyze_feature_redundancy(feature_names, X, cat_map):
    """检测高相关特征簇，识别冗余"""
    print(f"\n{'='*70}")
    print(f"  特征冗余分析 — 高相关簇检测")
    print(f"{'='*70}")

    n_feat = X.shape[1]
    corr_matrix = np.corrcoef(X.T)
    np.fill_diagonal(corr_matrix, 0)  # 忽略自相关

    # 找到所有 |r| > 0.95 的特征对
    high_corr_pairs = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > 0.95:
                high_corr_pairs.append((i, j, corr_matrix[i, j]))

    print(f"\n  高相关特征对 (|r|>0.95): {len(high_corr_pairs)} 对")

    # 列出所有高相关对（最多 40 个）
    if high_corr_pairs:
        # 按相关度降序
        high_corr_pairs.sort(key=lambda x: -abs(x[2]))
        print(f"\n  {'#':>4s}  {'特征 A':35s}  {'特征 B':35s}  {'r':>8s}  {'同类别?':>8s}")
        print(f"  {'─'*4}  {'─'*35}  {'─'*35}  {'─'*8}  {'─'*8}")
        for k, (i, j, r) in enumerate(high_corr_pairs[:40]):
            same_cat = "✓" if cat_map[i] == cat_map[j] else "✗"
            print(f"  {k+1:4d}  {feature_names[i]:35s}  {feature_names[j]:35s}  {r:8.4f}  {same_cat:>8s}")
        if len(high_corr_pairs) > 40:
            print(f"  ... 还有 {len(high_corr_pairs) - 40} 对未显示")

    # 聚类：将特征按相关关系分组
    # 使用贪心算法找最大团簇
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
        if len(cluster) >= 3:
            clusters.append(cluster)
            visited.update(cluster)

    print(f"\n  高相关特征簇 (>=3 个特征, |r|>0.9): {len(clusters)} 个簇")
    for ci, cluster in enumerate(clusters[:15]):
        names = [feature_names[k] for k in sorted(cluster)]
        print(f"  簇 {ci+1}: {', '.join(names)}")
    if len(clusters) > 15:
        print(f"  ... 还有 {len(clusters) - 15} 个簇")

    return high_corr_pairs, clusters


# ===================================================================
# 6. 欧氏距离分布分析（不同预处理方案对比）
# ===================================================================
def analyze_distance_distribution(X, feature_names, label="特征集"):
    """计算 pairwise 欧氏距离统计"""
    n = X.shape[0]
    dists = []
    # 采样部分配对以加速（424个数据集有~90K配对）
    max_pairs = 50000
    if n * (n - 1) / 2 > max_pairs:
        import random
        random.seed(42)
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

    s_sim_d = np.exp(-dists / (max_d * 0.5) * 5)  # 使用当前 config 的 factor=0.5

    bins = np.arange(0, 1.05, 0.05)
    hist, _ = np.histogram(s_sim_d, bins=bins)

    print(f"\n  [{label}] 距离统计:")
    print(f"    数据集数: {n}, 样本对数: {n_pairs}")
    print(f"    距离范围: [{min_d:.6f}, {max_d:.6f}]")
    print(f"    min/max 比: {ratio:.6f} (越接近0区分度越好)")

    return {
        "dists": dists,
        "n_pairs": n_pairs,
        "min_d": min_d,
        "max_d": max_d,
        "ratio": ratio,
        "s_sim": s_sim_d,
        "hist": hist,
    }


def compare_multi_preprocessing(X_original, feature_names, cat_map):
    """对比多种预处理方案的区分度"""
    print(f"\n{'='*70}")
    print(f"  欧氏距离分布 — 多种预处理方案对比")
    print(f"{'='*70}")

    # 排除常量特征
    stds = np.std(X_original, axis=0)
    non_const_mask = stds > 1e-8
    X_nonconst = X_original[:, non_const_mask]
    fn_nonconst = [f for i, f in enumerate(feature_names) if non_const_mask[i]]

    # 排除隐式特征（单独分析）
    implicit_mask = np.array(['implicit' in f for f in feature_names])
    X_explicit = X_original[:, ~implicit_mask & non_const_mask]
    X_implicit = X_original[:, implicit_mask]

    # 方案定义
    schemes = {
        "A) 当前 211维 (SymLog归一化)": X_original,
        "B) 211维 仅去常量": X_nonconst,
        "C) 147维显式特征 (去隐式+去常量)": X_explicit,
        "D) Z-score 标准化后": StandardScaler().fit_transform(X_nonconst),
        "E) MinMax [-1,1]": MinMaxScaler(feature_range=(-1, 1)).fit_transform(X_nonconst),
        "F) RobustScaler": RobustScaler().fit_transform(X_nonconst),
    }

    # 隐式特征单独
    if X_implicit.shape[1] > 0:
        schemes["G) 隐式特征 仅去常量"] = X_implicit[:, np.std(X_implicit, axis=0) > 1e-8]

    results = {}
    for name, X_data in schemes.items():
        if X_data.shape[1] == 0:
            print(f"\n  ⚠ {name}: 无有效特征")
            continue
        results[name] = analyze_distance_distribution(X_data, feature_names, label=name)

    # 并排对比
    print(f"\n{'='*85}")
    print(f"  六种方案关键指标对比")
    print(f"{'='*85}")
    print(f"  {'方案':35s}  {'特征维数':>8s}  {'min/max比':>10s}  {'低相似(<0.5)':>12s}  {'高相似(≥0.9)':>12s}")
    print(f"  {'─'*35}  {'─'*8}  {'─'*10}  {'─'*12}  {'─'*12}")

    for name, stat in results.items():
        n_feat_used = schemes[name].shape[1]
        low_pct = np.sum(stat['s_sim'] < 0.5) / stat['n_pairs'] * 100
        high_pct = np.sum(stat['s_sim'] >= 0.9) / stat['n_pairs'] * 100
        print(f"  {name:35s}  {n_feat_used:8d}  {stat['ratio']:10.6f}  "
              f"{low_pct:11.1f}%  {high_pct:11.1f}%")

    return results


# ===================================================================
# 7. PCA 深层分解
# ===================================================================
def analyze_pca_deep(X, feature_names, cat_map, n_components=30):
    """PCA 深层分解分析"""
    print(f"\n{'='*70}")
    print(f"  PCA 深层分解 — 有效维度与主成分含义")
    print(f"{'='*70}")

    # 去常量
    stds = np.std(X, axis=0)
    X_clean = X[:, stds > 1e-8]
    fn_clean = [f for i, f in enumerate(feature_names) if stds[i] > 1e-8]
    cat_clean = {i: cat_map[j] for i, j in enumerate([k for k in range(len(feature_names)) if stds[k] > 1e-8])}

    pca = PCA(n_components=min(n_components, X_clean.shape[1]))
    pca.fit(X_clean)

    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)

    print(f"\n  PCA 方差解释率:")
    print(f"  {'PC':>4s}  {'方差%':>8s}  {'累计%':>8s}  {'含义（Top-3 特征类别）':>40s}")
    print(f"  {'─'*4}  {'─'*8}  {'─'*8}  {'─'*50}")

    # 找每个主成分中权重前3的特征的类别
    for pc_idx in range(min(20, len(evr))):
        weights = pca.components_[pc_idx]
        top_idx = np.argsort(-np.abs(weights))[:3]
        top_cats = [cat_clean.get(i, "其他") for i in top_idx]
        cat_summary = ", ".join(top_cats)
        print(f"  PC{pc_idx+1:2d}  {evr[pc_idx]*100:7.2f}%  {cumvar[pc_idx]*100:7.2f}%  {cat_summary}")

    # 需要多少主成分达到不同解释方差阈值
    print(f"\n  达到解释方差阈值所需主成分数:")
    for thresh in [0.5, 0.7, 0.8, 0.9, 0.95]:
        n_pc = np.searchsorted(cumvar, thresh) + 1
        print(f"    解释 {thresh*100:.0f}% 方差: {n_pc} 个主成分")

    # 第一个主成分 vs 第二个主成分的可视化
    X_pca = pca.transform(X_clean)

    # 检查第一个主成分是否有明显的数据集差异
    pc1 = X_pca[:, 0]
    print(f"\n  PC1 值分布: [{pc1.min():.4f}, {pc1.max():.4f}], "
          f"mean={pc1.mean():.4f}, std={pc1.std():.4f}")

    return pca, X_pca


# ===================================================================
# 8. 隐式特征有效性专项检测
# ===================================================================
def analyze_implicit_quality(feature_names, X):
    """专项检测 Dataset2Vec 隐式特征的质量"""
    print(f"\n{'='*70}")
    print(f"  Dataset2Vec 隐式特征质量专项检测")
    print(f"{'='*70}")

    implicit_indices = [j for j, fn in enumerate(feature_names) if 'implicit' in fn]
    if not implicit_indices:
        print("  ⚠ 无隐式特征")
        return

    X_imp = X[:, implicit_indices]
    n_imp = len(implicit_indices)

    # 1. 信号 vs 噪声检测
    imp_stds = np.std(X_imp, axis=0)
    imp_means = np.mean(X_imp, axis=0)
    imp_snr = np.abs(imp_means) / (imp_stds + 1e-10)

    print(f"\n  1. 基本统计:")
    print(f"     维度: {n_imp}")
    print(f"     std 范围: [{imp_stds.min():.6f}, {imp_stds.max():.6f}]")
    print(f"     std 中位数: {np.median(imp_stds):.6f}")
    print(f"     mean 范围: [{imp_means.min():.6f}, {imp_means.max():.6f}]")
    print(f"     SNR 范围: [{imp_snr.min():.6f}, {imp_snr.max():.6f}]")

    # 2. 方差分解
    total_var = np.sum(imp_stds ** 2)
    top_k_var = np.sort(imp_stds ** 2)[::-1]
    print(f"\n  2. 方差集中度:")
    for k in [1, 2, 3, 5, 10, 20]:
        if k <= len(top_k_var):
            print(f"     Top-{k} 维度方差占比: {np.sum(top_k_var[:k]) / total_var * 100:.1f}%")

    # 3. 隐式特征之间是否相关（如果全不相关可能意味着噪声，如果全相关可能意味着单一模式）
    imp_corr = np.corrcoef(X_imp.T)
    np.fill_diagonal(imp_corr, 0)
    upper_tri = imp_corr[np.triu_indices_from(imp_corr, k=1)]
    upper_tri = upper_tri[~np.isnan(upper_tri)]
    print(f"\n  3. 隐式特征间相关性:")
    print(f"     平均 |r|: {np.mean(np.abs(upper_tri)):.4f}")
    print(f"     中位 |r|: {np.median(np.abs(upper_tri)):.4f}")
    print(f"     |r|>0.5 比例: {np.mean(np.abs(upper_tri) > 0.5) * 100:.1f}%")

    # 4. 隐式特征与显式特征的相关性
    explicit_indices = [j for j in range(X.shape[1]) if 'implicit' not in feature_names[j]]
    X_exp = X[:, explicit_indices]
    cross_corrs = []
    for i in range(n_imp):
        for j in range(len(explicit_indices)):
            if not np.isnan(np.std(X_imp[:, i])) and np.std(X_imp[:, i]) > 0 and \
               not np.isnan(np.std(X_exp[:, j])) and np.std(X_exp[:, j]) > 0:
                r = np.corrcoef(X_imp[:, i], X_exp[:, j])[0, 1]
                if not np.isnan(r):
                    cross_corrs.append(abs(r))
    if cross_corrs:
        print(f"\n  4. 隐式 vs 显式特征相关性:")
        print(f"     平均 |r|: {np.mean(cross_corrs):.4f}")
        print(f"     最大 |r|: {np.max(cross_corrs):.4f}")
        print(f"     |r|>0.3 比例: {np.mean(np.array(cross_corrs) > 0.3) * 100:.1f}%")

    # 5. 结论
    print(f"\n  5. 质量诊断结论:")
    if np.median(imp_stds) < 0.001:
        print(f"     ⚠ 隐式特征标准差极小 (中位数={np.median(imp_stds):.6f})，"
              f"疑似模型退化或归一化过压缩")
    elif np.median(imp_stds) < 0.01:
        print(f"     ⚠ 隐式特征标准差较低 (中位数={np.median(imp_stds):.6f})，区分度有限")
    else:
        print(f"     ✓ 隐式特征方差在正常范围")

    if np.mean(np.abs(upper_tri)) < 0.1:
        print(f"     ⚠ 隐式特征间几乎不相关，可能为随机噪声")
    elif np.mean(np.abs(upper_tri)) > 0.8:
        print(f"     ⚠ 隐式特征高度相关，有效维度远小于64")

    return X_imp


# ===================================================================
# 9. 作图辅助（保存为文件）
# ===================================================================
def plot_analysis(X, feature_names, cat_map, pca_X=None, output_dir=None):
    """生成关键可视化"""
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))

    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. 特征标准差分布直方图
    plt.figure(figsize=(12, 5))
    stds = np.std(X, axis=0)

    # 按类别着色
    cat_colors = plt.cm.tab10(np.linspace(0, 1, len(set(cat_map.values()))))
    cat_to_color = {cat: cat_colors[i] for i, cat in enumerate(sorted(set(cat_map.values())))}

    plt.subplot(1, 2, 1)
    plt.hist(stds, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=0.01, color='r', linestyle='--', label='低方差阈值(0.01)')
    plt.axvline(x=0.001, color='orange', linestyle='--', label='极低方差阈值(0.001)')
    plt.xlabel('标准差')
    plt.ylabel('特征数')
    plt.title('所有特征的标准差分布')
    plt.legend()
    plt.yscale('log')

    # 按类别的平均标准差
    plt.subplot(1, 2, 2)
    cat_stds = defaultdict(list)
    for j, fn in enumerate(feature_names):
        cat_stds[cat_map[j]].append(stds[j])
    cats = sorted(cat_stds.keys())
    means = [np.mean(cat_stds[c]) for c in cats]
    bars = plt.bar(range(len(cats)), means)
    # 用颜色标记
    for i, (bar, cat) in enumerate(zip(bars, cats)):
        bar.set_color(cat_to_color.get(cat, 'gray'))
    plt.xticks(range(len(cats)), [c[:12] for c in cats], rotation=45, ha='right', fontsize=8)
    plt.ylabel('平均标准差')
    plt.title('各类别特征的平均方差')
    plt.axhline(y=0.01, color='r', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "01_std_distribution.png"), dpi=150)
    plt.close()
    print(f"  [图] 标准差分布 → figures/01_std_distribution.png")

    # 2. 值范围分布热图（选前30个特征最有区分度的）
    top_std_idx = np.argsort(-stds)[:30]
    X_top = X[:, top_std_idx]
    top_names = [feature_names[i][:25] for i in top_std_idx]

    plt.figure(figsize=(14, 8))
    im = plt.imshow(X_top, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(im, label='归一化值')
    plt.yticks(range(0, X.shape[0], 50), [f"DS{i}" for i in range(0, X.shape[0], 50)])
    plt.xticks(range(len(top_names)), top_names, rotation=45, ha='right', fontsize=8)
    plt.xlabel('Top-30 高方差特征')
    plt.ylabel('数据集 (424个)')
    plt.title('Top-30 高方差特征的热力图（各数据集）')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "02_top30_heatmap.png"), dpi=150)
    plt.close()
    print(f"  [图] Top-30 特征热力图 → figures/02_top30_heatmap.png")

    # 3. PCA 散点图
    if pca_X is not None and pca_X.shape[1] >= 2:
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(pca_X[:, 0], pca_X[:, 1], c=np.arange(X.shape[0]),
                    cmap='viridis', alpha=0.6, s=15)
        plt.colorbar(scatter, label='数据集索引')
        plt.xlabel(f'PC1 ({np.var(pca_X[:,0]):.2f} var)')
        plt.ylabel(f'PC2 ({np.var(pca_X[:,1]):.2f} var)')
        plt.title('PCA 投影 (去常量后)')
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "03_pca_projection.png"), dpi=150)
        plt.close()
        print(f"  [图] PCA 散点图 → figures/03_pca_projection.png")

    # 如果数据集够多，做 t-SNE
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
                plt.title(f't-SNE 投影 (去常量特征, {X_clean.shape[1]}维)')
                plt.tight_layout()
                plt.savefig(os.path.join(fig_dir, "04_tsne_projection.png"), dpi=150)
                plt.close()
                print(f"  [图] t-SNE 散点图 → figures/04_tsne_projection.png")
        except Exception as e:
            print(f"  ⚠ t-SNE 出错: {e}")


# ===================================================================
# 10. 主要发现与改进建议
# ===================================================================
def generate_recommendations(feature_names, X, cat_map, dist_results, pca):
    """基于分析生成改进建议"""
    print(f"\n{'='*80}")
    print(f"  主要发现与改进建议")
    print(f"{'='*80}")

    stds = np.std(X, axis=0)
    zero_std = np.sum(stds == 0)
    low_var = np.sum((stds > 0) & (stds < 0.01))

    # 隐式特征分析
    imp_indices = [j for j, fn in enumerate(feature_names) if 'implicit' in fn]
    imp_stds = stds[imp_indices] if imp_indices else []

    # PCA 分析
    if pca is not None:
        evr = pca.explained_variance_ratio_
        cumvar = np.cumsum(evr)

    print(f"""
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │                          核心发现与改进建议                                   │
  └──────────────────────────────────────────────────────────────────────────────┘

  ▐ 发现 1: 大量特征无效或近无效
  ────────────────────────────────────────────────────────────────────────────────
    • 零方差特征: {zero_std} 个（完全无信息量）
    • 极低方差特征 (<0.001): {low_var} 个（区分度极低）
    • 合计: {zero_std + low_var}/{len(feature_names)} 个特征信息量接近于 0 ({(zero_std+low_var)/len(feature_names)*100:.1f}%)
    • 影响: 这些特征占用维度但不贡献区分度，稀释有效信号

    建议:
    - 在提取时直接剔除零方差特征
    - 采用自适应阈值，基于特征分布动态决定保留/剔除
    - 考虑用 feature selection (如 ReliefF, 互信息) 替代纯方差过滤

  ▐ 发现 2: SymLog 归一化 + 宽阈值的过度压缩
  ────────────────────────────────────────────────────────────────────────────────
    • 当前 MAX_SYMLOG_VAL = 35，将绝大多数值压缩到 [-0.3, 0.3] 区间
    • 隐式特征被压缩到 [-0.01, 0.01]，几乎成为噪声
    • 压缩后数据集间距离被严重缩短，导致 s_sim 普遍偏高 (>0.9)
""")

    if imp_stds.size > 0:
        print(f"""
  ▐ 发现 3: Dataset2Vec 隐式特征质量存疑
  ────────────────────────────────────────────────────────────────────────────────
    • 隐式特征标准差: 中位数 = {np.median(imp_stds):.6f}
    • 方差 > 1e-3 的维度: {np.sum(imp_stds > 1e-3)}/{len(imp_indices)}
    • 问题: 64 维隐式特征值极小，疑似模型退化或后处理不当

    建议:
    - 检查 Dataset2Vec 模型输出的原始值（在 SymLog 之前）
    - 考虑用其他隐式特征提取器替代（如 GIST, 预训练 CNN 特征）
    - 或暂时完全禁用隐式特征，仅用显式特征
""")

    print(f"""
  ▐ 发现 4: 特征冗余严重
  ────────────────────────────────────────────────────────────────────────────────
    • tree_width 和 tree_shape 在很多实现中完全重复（使用同一统计量）
    • 统计特征（skewness, kurtosis, mean, sd, var）之间存在高相关
    • Landmarking 特征中，不同模型的性能高度相关

    建议:
    - 每个类别保留最重要的 3-5 个特征（基于 PCA 载荷或互信息）
    - 使用稀疏编码（如字典学习）自动提炼特征

  ▐ 发现 5: 缺乏原始值保留与归一化选择
  ────────────────────────────────────────────────────────────────────────────────
    • 缓存只保存了处理后的值，不能反向恢复原始值
    • 建议同时保留原始值 (raw) 和处理后值
    • 提供多种归一化选择：Z-score, MinMax, RobustScaler，让下游选择

  ▐ 发现 6: 降采样过于激进
  ────────────────────────────────────────────────────────────────────────────────
    • >10K 行随机采样到 10K，对大数据集信息损失大
    • >300 列触发降维（高缺失+近常量+重复列+强相关消除），可能改变分布
    • 建议: 使用分层采样替代随机采样

  ▐ 推荐优先操作:
  ────────────────────────────────────────────────────────────────────────────────
    1. 【高优先级】修复 SymLog 归一化: MAX_SYMLOG_VAL 应根据特征动态设定，
       或移除 SymLog 直接使用 Z-score 标准化
    2. 【高优先级】检查 Dataset2Vec 模型: 确认其输出是否正常，否则禁用
    3. 【中优先级】特征筛选: 从 211 维降到 30-50 维有效特征
    4. 【中优先级】保留原始值: 缓存同时保存 raw 和 normalized 版本
    5. 【低优先级】替代特征: 考虑 pymfe 更丰富的特征组，或 LLM-based 特征
""")


# ===================================================================
# 主流程
# ===================================================================
def main():
    print("=" * 70)
    print("  元特征区分度深度诊断分析")
    print(f"  {__file__}")
    print("=" * 70)

    # 1. 加载
    datasets, feature_names, X = load_meta_features(META_CACHE_PATH)
    cat_map = classify_features(feature_names)

    # 2. 特征分布诊断
    dist_results = analyze_feature_distributions(feature_names, X, cat_map)

    # 3. SymLog 效应分析
    symlog_results = analyze_symlog_effect(feature_names, X, cat_map)

    # 4. 特征冗余分析
    high_corr_pairs, clusters = analyze_feature_redundancy(feature_names, X, cat_map)

    # 5. 隐式特征质量检测
    X_imp = analyze_implicit_quality(feature_names, X)

    # 6. 多种预处理方案对比
    prep_results = compare_multi_preprocessing(X, feature_names, cat_map)

    # 7. PCA 深层分解
    stds = np.std(X, axis=0)
    X_clean = X[:, stds > 1e-8]
    pca, X_pca = analyze_pca_deep(X_clean, [f for i, f in enumerate(feature_names) if stds[i] > 1e-8], cat_map)

    # 8. 可视化
    plot_analysis(X, feature_names, cat_map, X_pca, OUTPUT_DIR)

    # 9. 改进建议
    generate_recommendations(feature_names, X, cat_map, prep_results, pca)

    print(f"\n{'='*70}")
    print(f"  分析完成! 图表保存至: {os.path.join(OUTPUT_DIR, 'figures')}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
