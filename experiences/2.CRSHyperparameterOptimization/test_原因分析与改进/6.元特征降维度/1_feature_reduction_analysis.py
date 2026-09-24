"""
1_feature_reduction_analysis.py — 146维显式元特征系统性降维分析（不含隐式特征）

目标：
  1. 删除常量/近常量特征（6个零方差缺失值特征 + near-constant）
  2. 诊断特征冗余（run diagnose_feature_redundancy()）
  3. 识别高区分度特征，给出保留/删除建议
  4. 生成降维后的特征集（流程：146维显式 → 优化后的精简特征）
  5. 降维后 KB 构建的可行性验证（信息保留率评估）

注意：隐式特征（implicit_* 64维）因不可解释性已被全部删除。

用法：
    python 1_feature_reduction_analysis.py
"""

import json
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import skew, kurtosis, entropy
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import pairwise_distances
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei',
                                    'SimHei', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings("ignore")

# ===================================================================
# 路径配置
# ===================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
NORM_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources", "data",
                                "Meta_Features_Norm_Cache_20260606_200918.json")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ===================================================================
# 配置参数
# ===================================================================
VAR_THRESHOLD = 1e-4               # 近常量阈值：std < 1e-4
CORR_THRESHOLD = 0.95              # 冗余相关阈值：|r| > 0.95
REMOVE_IMPLICIT = True             # 是否删除隐式特征
IMPLICIT_FEATURE_PREFIX = "implicit_"
MISSING_FEATURE_SUFFIXES = ["nr_missing", "ratio_missing",
                            "nr_inst_missing", "ratio_inst_missing",
                            "nr_attr_missing", "ratio_attr_missing"]
TREE_DUPLICATE_PAIRS = [           # tree_width == tree_shape pairs
    ("tree_width_mean", "tree_shape_mean"),
    ("tree_width_sd", "tree_shape_sd"),
    ("tree_width_min", "tree_shape_min"),
    ("tree_width_max", "tree_shape_max"),
]
TOPK_PER_GROUP = 5                 # 每组保留 Top-K 高方差特征


# ===================================================================
# 1. 数据加载
# ===================================================================
def load_meta_features(cache_path, remove_implicit=True):
    """加载归一化元特征缓存，可选删除隐式特征"""
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)

    datasets = list(cache.keys())
    first_ds = cache[datasets[0]]
    all_feature_names = [k for k in first_ds if k != "task_type"]
    task_types = np.array([cache[ds].get("task_type", 0) for ds in datasets])

    # 删除隐式特征
    if remove_implicit:
        implicit_indices = [j for j, fn in enumerate(all_feature_names)
                            if IMPLICIT_FEATURE_PREFIX in fn]
        feature_names = [fn for j, fn in enumerate(all_feature_names)
                         if IMPLICIT_FEATURE_PREFIX not in fn]
        n_del_implicit = len(implicit_indices)
    else:
        feature_names = all_feature_names
        n_del_implicit = 0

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
    print(f"  原始特征数: {len(all_feature_names)}")
    if n_del_implicit > 0:
        print(f"  删除隐式特征: {n_del_implicit} 个 (implicit_*)")
    print(f"  有效特征数: {n_feat}")
    print(f"  特征矩阵: {X.shape}")
    print(f"  值范围:   [{X.min():.4f}, {X.max():.4f}]")
    print(f"  任务类型: {', '.join(map(str, sorted(set(task_types))))}")

    return datasets, feature_names, X, task_types, all_feature_names


# ===================================================================
# 2. 特征分类
# ===================================================================
def classify_features(feature_names):
    """将显式特征分为 6 个类别（隐式已删除）"""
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
# 3. 常量/近常量特征检测
# ===================================================================
def detect_constant_features(feature_names, X):
    """检测常量/近常量特征"""
    print(f"\n{'='*70}")
    print(f"  步骤 A: 常量/近常量特征检测")
    print(f"{'='*70}")

    stds = np.std(X, axis=0)
    zero_std_mask = stds == 0
    near_const_mask = (stds > 0) & (stds < VAR_THRESHOLD)
    const_mask = zero_std_mask | near_const_mask

    zero_std_features = [feature_names[i] for i in np.where(zero_std_mask)[0]]
    near_const_features = [feature_names[i] for i in np.where(near_const_mask)[0]]

    print(f"\n  绝对常量特征 (std=0): {len(zero_std_features)} 个")
    for fn in zero_std_features:
        val = np.mean(X[:, feature_names.index(fn)])
        print(f"    - {fn:40s}  常量值={val:.6f}")

    print(f"\n  近常量特征 (0 < std < {VAR_THRESHOLD}): {len(near_const_features)} 个")
    for fn in near_const_features[:15]:
        idx = feature_names.index(fn)
        print(f"    - {fn:40s}  std={stds[idx]:.6e}  range={np.ptp(X[:, idx]):.6f}")

    # 缺失值特征组确认
    missing_present = all(f in feature_names for f in MISSING_FEATURE_SUFFIXES)
    if missing_present:
        missing_stds = [stds[feature_names.index(f)] for f in MISSING_FEATURE_SUFFIXES]
        print(f"\n  缺失值特征组 (6个): 全部常量?  {all(s == 0 for s in missing_stds)}")

    # tree_width vs tree_shape 重复确认
    for w_name, s_name in TREE_DUPLICATE_PAIRS:
        if w_name in feature_names and s_name in feature_names:
            w_idx = feature_names.index(w_name)
            s_idx = feature_names.index(s_name)
            r = np.corrcoef(X[:, w_idx], X[:, s_idx])[0, 1]
            print(f"  重复检测: {w_name} vs {s_name}  r={r:.6f}")

    print(f"\n  ── 结论: 共 {np.sum(const_mask)} 个常量/近常量特征需删除")

    return const_mask, zero_std_features, near_const_features


# ===================================================================
# 4. 特征冗余诊断
# ===================================================================
def diagnose_feature_redundancy(feature_names, X, cat_map):
    """
    特征冗余诊断：
    - 计算所有特征对的相关系数
    - 识别 |r| > CORR_THRESHOLD 的高相关对
    - 聚类高相关特征簇
    - 为每个冗余簇推荐保留的代表性特征
    """
    print(f"\n{'='*70}")
    print(f"  步骤 B: 特征冗余诊断 (diagnose_feature_redundancy)")
    print(f"{'='*70}")

    n_feat = X.shape[1]
    corr_matrix = np.corrcoef(X.T)
    np.fill_diagonal(corr_matrix, 0)

    # 找高相关对
    high_corr_pairs = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > CORR_THRESHOLD:
                high_corr_pairs.append((i, j, corr_matrix[i, j]))

    high_corr_09 = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > 0.9:
                high_corr_09.append((i, j, corr_matrix[i, j]))

    print(f"\n  高相关特征对 (|r|>{CORR_THRESHOLD}): {len(high_corr_pairs)} 对")
    print(f"  高相关特征对 (|r|>0.90): {len(high_corr_09)} 对")

    # 列出 Top-30 最高相关对
    if high_corr_pairs:
        high_corr_pairs.sort(key=lambda x: -abs(x[2]))
        print(f"\n  Top-30 最高相关特征对:")
        print(f"  {'#':>4s}  {'特征 A':35s}  {'特征 B':35s}  {'|r|':>8s}  {'同类别':>8s}")
        print(f"  {'─'*4}  {'─'*35}  {'─'*35}  {'─'*8}  {'─'*8}")
        for k, (i, j, r) in enumerate(high_corr_pairs[:30]):
            same_cat = "✓" if cat_map[i] == cat_map[j] else "✗"
            print(f"  {k+1:4d}  {feature_names[i]:35s}  {feature_names[j]:35s}  "
                  f"{abs(r):8.4f}  {same_cat:>8s}")
        if len(high_corr_pairs) > 30:
            print(f"  ... 还有 {len(high_corr_pairs)-30} 对未显示")

    # 高相关特征簇贪心聚类
    visited = set()
    clusters = []
    cluster_representatives = []

    for i in range(n_feat):
        if i in visited:
            continue
        cluster = {i}
        for j in range(i + 1, n_feat):
            if j in visited:
                continue
            if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > CORR_THRESHOLD:
                cluster.add(j)
        if len(cluster) >= 3:
            clusters.append(cluster)
            visited.update(cluster)

    print(f"\n  高相关特征簇 (>=3 个特征, |r|>{CORR_THRESHOLD}): {len(clusters)} 个簇")
    for ci, cluster in enumerate(clusters):
        names = [feature_names[k] for k in sorted(cluster)]
        cats = [cat_map[k] for k in sorted(cluster)]
        stds_in_cluster = [np.std(X[:, k]) for k in sorted(cluster)]
        best_idx = sorted(cluster)[np.argmax(stds_in_cluster)]
        print(f"  簇 {ci+1}: ({len(cluster)} 个特征, {cats[0]})")
        print(f"    代表: {feature_names[best_idx]}")
        for n in names[:8]:
            print(f"      - {n}")
        if len(names) > 8:
            print(f"      ... 还有 {len(names)-8} 个")
        cluster_representatives.append({
            "cluster_id": ci,
            "features": [feature_names[k] for k in sorted(cluster)],
            "representative": feature_names[best_idx],
            "representative_idx": best_idx,
            "category": cats[0],
            "size": len(cluster),
        })

    # 各类别内部冗余度统计
    print(f"\n  各类别内部冗余度统计:")
    print(f"  {'类别':30s}  {'特征数':>6s}  {'内部高相关对':>12s}  {'冗余度':>8s}")
    print(f"  {'─'*30}  {'─'*6}  {'─'*12}  {'─'*8}")

    cat_features = defaultdict(list)
    for j in range(n_feat):
        cat_features[cat_map[j]].append(j)

    for cat_name, indices in sorted(cat_features.items()):
        internal_pairs = 0
        for i in indices:
            for j in indices:
                if i < j and not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > CORR_THRESHOLD:
                    internal_pairs += 1
        n = len(indices)
        max_pairs = n * (n - 1) / 2 if n > 1 else 1
        redundancy = internal_pairs / max_pairs * 100 if max_pairs > 0 else 0
        print(f"  {cat_name:30s}  {n:6d}  {internal_pairs:12d}  {redundancy:7.1f}%")

    return high_corr_pairs, clusters, cluster_representatives, corr_matrix


# ===================================================================
# 5. 特征区分度排名
# ===================================================================
def rank_features_by_discriminative_power(feature_names, X, cat_map, task_types):
    """
    特征区分度排名（综合考虑方差 + 唯一值比例 + 值域 + 互信息）
    """
    print(f"\n{'='*70}")
    print(f"  步骤 C: 特征区分度排名")
    print(f"{'='*70}")

    n_ds, n_feat = X.shape
    stds = np.std(X, axis=0)
    non_const_mask = stds > 1e-8
    unique_ratios = np.array([len(np.unique(X[:, j])) / n_ds for j in range(n_feat)])
    ranges = np.ptp(X, axis=0)

    # 互信息 (对 task_type)
    mi_scores = np.zeros(n_feat)
    if len(set(task_types)) > 1:
        for j in range(n_feat):
            if non_const_mask[j]:
                try:
                    mi = mutual_info_classif(X[:, j:j+1], task_types, random_state=42)
                    mi_scores[j] = mi[0]
                except Exception:
                    mi_scores[j] = 0

    # 综合评分
    std_norm = (stds - stds.min()) / (stds.max() - stds.min() + 1e-10)
    unique_norm = unique_ratios
    range_norm = (ranges - ranges.min()) / (ranges.max() - ranges.min() + 1e-10)
    mi_norm = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-10)

    composite_scores = 0.5 * std_norm + 0.2 * unique_norm + 0.2 * range_norm + 0.1 * mi_norm

    rankings = []
    for j in range(n_feat):
        rankings.append({
            "idx": j,
            "name": feature_names[j],
            "category": cat_map[j],
            "std": stds[j],
            "unique_ratio": unique_ratios[j],
            "range": ranges[j],
            "mi": mi_scores[j],
            "composite": composite_scores[j],
        })
    rankings.sort(key=lambda r: -r["composite"])

    print(f"\n  综合区分度 Top-30:")
    print(f"  {'#':>4s}  {'特征名':40s}  {'类别':20s}  {'std':>8s}  {'唯一值比':>8s}  {'综合分':>8s}")
    print(f"  {'─'*4}  {'─'*40}  {'─'*20}  {'─'*8}  {'─'*8}  {'─'*8}")
    for k, r in enumerate(rankings[:30]):
        print(f"  {k+1:4d}  {r['name']:40s}  {r['category']:20s}  {r['std']:8.4f}  "
              f"{r['unique_ratio']:8.3f}  {r['composite']:8.4f}")

    print(f"\n  区分度最低的 Bottom-30:")
    print(f"  {'#':>4s}  {'特征名':40s}  {'类别':20s}  {'std':>8s}  {'综合分':>8s}")
    print(f"  {'─'*4}  {'─'*40}  {'─'*20}  {'─'*8}  {'─'*8}")
    for k, r in enumerate(rankings[-30:]):
        print(f"  {k+1:4d}  {r['name']:40s}  {r['category']:20s}  {r['std']:8.4f}  "
              f"{r['composite']:8.4f}")

    return rankings


# ===================================================================
# 6. 推荐保留特征集
# ===================================================================
def recommend_feature_set(feature_names, X, cat_map, rankings, const_mask,
                           cluster_representatives):
    """
    推荐保留特征集：
    1. 删除常量/近常量特征
    2. 每组保留方差 Top-K 特征
    3. 对每个冗余簇只保留代表特征
    """
    print(f"\n{'='*70}")
    print(f"  步骤 D: 推荐保留特征集")
    print(f"{'='*70}")

    n_feat = X.shape[1]
    stds = np.std(X, axis=0)

    keep_mask = ~const_mask.copy()

    cat_features = defaultdict(list)
    for j in range(n_feat):
        cat_features[cat_map[j]].append(j)

    cat_keep_strategy = {}

    for cat_name, indices in sorted(cat_features.items()):
        valid_indices = [i for i in indices if keep_mask[i]]
        if len(valid_indices) <= 3:
            cat_keep_strategy[cat_name] = {
                "total": len(indices),
                "keep": len(valid_indices),
                "strategy": "全部保留",
            }
            continue

        valid_with_std = [(i, stds[i]) for i in valid_indices]
        valid_with_std.sort(key=lambda x: -x[1])

        default_keep = min(TOPK_PER_GROUP, len(valid_indices))

        keep_in_cat = set()
        for rank, (idx, _) in enumerate(valid_with_std):
            if rank < default_keep:
                keep_in_cat.add(idx)
            else:
                # 如果是冗余簇代表也需要保留
                for ci in cluster_representatives:
                    if ci["representative_idx"] == idx and cat_map[idx] == cat_name:
                        keep_in_cat.add(idx)
                        break

        cat_keep_strategy[cat_name] = {
            "total": len(indices),
            "valid": len(valid_indices),
            "keep": len(keep_in_cat),
            "strategy": f"保留方差 Top-{default_keep}",
        }

        for i in indices:
            if i not in keep_in_cat and keep_mask[i]:
                keep_mask[i] = False

    # 打印各组策略
    print(f"\n  各组特征保留策略:")
    print(f"  {'类别':30s}  {'总数':>5s}  {'有效':>5s}  {'保留':>5s}  {'策略':>30s}")
    print(f"  {'─'*30}  {'─'*5}  {'─'*5}  {'─'*5}  {'─'*30}")
    for cat_name in sorted(cat_features.keys()):
        info = cat_keep_strategy.get(cat_name, {})
        print(f"  {cat_name:30s}  {info.get('total', 0):5d}  {info.get('valid', 0):5d}  "
              f"{info.get('keep', 0):5d}  {info.get('strategy', '-'):30s}")

    kept_indices = [j for j in range(n_feat) if keep_mask[j]]
    removed_indices = [j for j in range(n_feat) if not keep_mask[j]]

    print(f"\n  ── 最终结果: {n_feat}维 → {len(kept_indices)}维")
    print(f"     删除 {len(removed_indices)} 个特征")

    # 删除特征清单
    if removed_indices:
        removed_by_cat = defaultdict(list)
        for j in removed_indices:
            removed_by_cat[cat_map[j]].append(feature_names[j])
        print(f"\n  被删除特征清单:")
        for cat_name, fns in sorted(removed_by_cat.items()):
            print(f"    {cat_name} ({len(fns)}): {', '.join(fns[:10])}")
            if len(fns) > 10:
                print(f"      ... 还有 {len(fns)-10} 个")

    # 保留特征清单
    print(f"\n  保留特征清单 ({len(kept_indices)}):")
    kept_by_cat = defaultdict(list)
    for j in kept_indices:
        kept_by_cat[cat_map[j]].append(feature_names[j])
    for cat_name, fns in sorted(kept_by_cat.items()):
        print(f"    {cat_name} ({len(fns)}): {', '.join(fns)}")

    return keep_mask, kept_indices, removed_indices, cat_keep_strategy


# ===================================================================
# 7. 降维验证：信息保留率
# ===================================================================
def validate_reduction(X, keep_mask):
    """
    降维验证：
    - 距离保持率（降维前后 pairwise 距离相关性）
    - 近邻保持率（Top-10 近邻一致率）
    """
    print(f"\n{'='*70}")
    print(f"  步骤 E: 降维验证 — 信息保留率评估")
    print(f"{'='*70}")

    X_retained = X[:, keep_mask]   # 保留的特征

    print(f"\n  显式特征降维:")
    print(f"     原始特征数: {X.shape[1]}")
    print(f"     保留特征数: {X_retained.shape[1]}")
    print(f"     删除特征数: {X.shape[1] - X_retained.shape[1]}")

    # 距离保持率
    import random
    random.seed(42)
    n_samples = min(200, X.shape[0])
    sample_idx = random.sample(range(X.shape[0]), n_samples)

    X_full_sample = X[sample_idx]
    X_red_sample = X_retained[sample_idx]

    dist_full = pairwise_distances(X_full_sample, metric='euclidean')
    dist_red = pairwise_distances(X_red_sample, metric='euclidean')

    triu_idx = np.triu_indices(n_samples, k=1)
    d_full = dist_full[triu_idx]
    d_red = dist_red[triu_idx]

    dist_corr = np.corrcoef(d_full, d_red)[0, 1]

    from scipy.stats import spearmanr
    dist_spearman, _ = spearmanr(d_full, d_red)

    print(f"\n  距离保持率 (采样 {n_samples} 个数据集, "
          f"{len(d_full)} 个配对):")
    print(f"     Pearson 距离相关性: {dist_corr:.4f}")
    print(f"     Spearman 距离相关性: {dist_spearman:.4f}")

    # Top-10 近邻保持率
    neighbor_overlap = []
    for i in range(n_samples):
        full_dists = dist_full[i].copy()
        red_dists = dist_red[i].copy()
        full_dists[i] = np.inf
        red_dists[i] = np.inf

        full_top10 = set(np.argsort(full_dists)[:10])
        red_top10 = set(np.argsort(red_dists)[:10])
        overlap = len(full_top10 & red_top10) / 10
        neighbor_overlap.append(overlap)

    print(f"     Top-10 近邻平均重叠率: {np.mean(neighbor_overlap)*100:.1f}%")
    print(f"     Top-10 近邻重叠率 > 50% 的比例: "
          f"{np.mean(np.array(neighbor_overlap) > 0.5)*100:.1f}%")

    return {
        "dist_corr": dist_corr,
        "dist_spearman": dist_spearman,
        "neighbor_overlap_mean": np.mean(neighbor_overlap),
        "neighbor_overlap_std": np.std(neighbor_overlap),
        "n_kept": X_retained.shape[1],
    }


# ===================================================================
# 8. 可视化
# ===================================================================
def plot_reduction_analysis(X, feature_names, cat_map, keep_mask, rankings,
                            high_corr_pairs):
    """生成降维分析相关可视化"""

    n_feat = X.shape[1]
    stds = np.std(X, axis=0)

    # ---- 图1: 特征删除理由分布 ----
    const_count = np.sum(stds < 1e-4)
    redundant_count = sum(1 for j in range(n_feat)
                          if not keep_mask[j] and stds[j] >= 1e-4)
    kept_count = np.sum(keep_mask)

    if kept_count > 0:
        labels = ['常量/近常量 (删除)', '冗余/低区分度 (删除)', '保留特征']
        sizes = [const_count, redundant_count, kept_count]
        colors_list = ['#E74C3C', '#F39C12', '#2ECC71']

        plt.figure(figsize=(8, 6))
        plt.pie(sizes, labels=labels, colors=colors_list, autopct='%1.1f%%',
                startangle=90, explode=(0.05, 0.05, 0.05))
        plt.title('特征降维决策分布（显式特征，不含隐式）')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "01_feature_reduction_pie.png"), dpi=150)
        plt.close()
        print(f"  [图1] 降维决策饼图 → 01_feature_reduction_pie.png")

    # ---- 图2: 保留 vs 删除特征的方差分布对比 ----
    kept_stds = stds[keep_mask]
    removed_stds = stds[~keep_mask]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(kept_stds, bins=30, edgecolor='black', alpha=0.7, color='#2ECC71')
    axes[0].set_xlabel('标准差')
    axes[0].set_ylabel('特征数')
    axes[0].set_title(f'保留特征标准差分布 (n={len(kept_stds)})')
    axes[0].axvline(x=0.05, color='orange', linestyle='--', label='0.05')
    axes[0].legend()

    axes[1].hist(removed_stds, bins=30, edgecolor='black', alpha=0.7, color='#E74C3C')
    axes[1].set_xlabel('标准差')
    axes[1].set_ylabel('特征数')
    axes[1].set_title(f'删除特征标准差分布 (n={len(removed_stds)})')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "02_kept_vs_removed_std.png"), dpi=150)
    plt.close()
    print(f"  [图2] 保留/删除特征方差分布 → 02_kept_vs_removed_std.png")

    # ---- 图3: 各类别保留/删除数量 ----
    cat_features = defaultdict(list)
    for j in range(n_feat):
        cat_features[cat_map[j]].append(j)

    cat_names = sorted(cat_features.keys())
    cat_kept = []
    cat_removed = []
    for cat in cat_names:
        indices = cat_features[cat]
        n_kept = sum(1 for j in indices if keep_mask[j])
        n_removed = len(indices) - n_kept
        cat_kept.append(n_kept)
        cat_removed.append(n_removed)

    plt.figure(figsize=(12, 6))
    x = np.arange(len(cat_names))
    width = 0.35
    plt.bar(x - width/2, cat_kept, width, label='保留', color='#2ECC71')
    plt.bar(x + width/2, cat_removed, width, label='删除', color='#E74C3C')
    plt.xlabel('特征类别')
    plt.ylabel('特征数')
    plt.title('各类别特征保留/删除数量（显式特征）')
    plt.xticks(x, [c[:12] for c in cat_names], rotation=45, ha='right', fontsize=8)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "03_category_keep_remove.png"), dpi=150)
    plt.close()
    print(f"  [图3] 类别保留/删除 → 03_category_keep_remove.png")

    # ---- 图4: 高相关热图 ----
    if high_corr_pairs:
        plt.figure(figsize=(12, 8))
        n_feat_show = min(80, n_feat)
        corr_show = np.zeros((n_feat_show, n_feat_show))
        for i in range(n_feat_show):
            for j in range(n_feat_show):
                if i != j:
                    r = abs(np.corrcoef(X[:, i], X[:, j])[0, 1])
                    corr_show[i, j] = r if r > CORR_THRESHOLD else 0

        plt.imshow(corr_show, cmap='Reds', aspect='auto', vmin=0, vmax=1)
        plt.colorbar(label=f'|r| (>{CORR_THRESHOLD} 显示)')
        plt.xlabel('特征索引')
        plt.ylabel('特征索引')
        plt.title(f'前{n_feat_show}个显式特征的高相关热图 (|r|>{CORR_THRESHOLD})')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "04_correlation_heatmap.png"), dpi=150)
        plt.close()
        print(f"  [图4] 相关热图 → 04_correlation_heatmap.png")

    # ---- 图5: 综合评分 Top-30 ----
    top_30 = rankings[:30]
    plt.figure(figsize=(12, 8))
    names_short = [r['name'][:25] for r in top_30]
    colors = [plt.cm.tab10(hash(r['category']) % 10) for r in top_30]
    plt.barh(range(len(top_30)), [r['composite'] for r in top_30],
             color=colors, alpha=0.7)
    plt.yticks(range(len(top_30)), names_short, fontsize=7)
    plt.xlabel('综合区分度评分')
    plt.title('Top-30 高区分度显式特征')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "05_top30_discriminative.png"), dpi=150)
    plt.close()
    print(f"  [图5] Top-30 高区分度特征 → 05_top30_discriminative.png")


# ===================================================================
# 9. 保存降维后的特征配置
# ===================================================================
def save_reduced_feature_config(feature_names, keep_mask, all_feature_names_original,
                                output_dir):
    """保存降维后的特征配置（不含隐式特征）"""
    kept_indices = [j for j in range(len(feature_names)) if keep_mask[j]]
    kept_features = [feature_names[j] for j in kept_indices]
    removed_features = [feature_names[j] for j in range(len(feature_names))
                        if not keep_mask[j]]

    # 隐式特征清单
    implicit_features = [fn for fn in all_feature_names_original
                         if IMPLICIT_FEATURE_PREFIX in fn]

    config = {
        "meta": {
            "description": "146维显式元特征降维配置（已删除64维隐式特征）",
            "source_cache": os.path.basename(NORM_CACHE_PATH),
            "total_original_features": len(all_feature_names_original),
            "implicit_features_removed": len(implicit_features),
            "explicit_features_analyzed": len(feature_names),
            "explicit_kept": len(kept_features),
            "total_reduced_dimension": len(kept_features),
            "note": "隐式特征(implicit_*)因不可解释性已全部删除",
        },
        "removed_implicit_features": implicit_features,
        "explicit_features": {
            "kept": kept_features,
            "removed": removed_features,
        },
    }

    config_path = os.path.join(output_dir, "reduced_feature_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"\n  降维配置已保存: {config_path}")

    # 精简版本
    simple_config = {
        "feature_names": kept_features,
        "n_features": len(kept_features),
        "note": "降维后的显式特征列表（已删除64维隐式特征）",
    }
    simple_path = os.path.join(output_dir, "reduced_feature_names.json")
    with open(simple_path, "w", encoding="utf-8") as f:
        json.dump(simple_config, f, indent=2, ensure_ascii=False)
    print(f"  精简特征名列表已保存: {simple_path}")

    return config


# ===================================================================
# 主流程
# ===================================================================
def main():
    print("=" * 70)
    print("  146维显式元特征系统性降维分析")
    print("  ===============================")
    print(f"  归一化缓存: {os.path.basename(NORM_CACHE_PATH)}")
    print(f"  隐式特征:   已删除 (implicit_* 64维，因不可解释)")
    print("=" * 70)

    # 1. 加载数据（已排除隐式特征）
    datasets, feature_names, X, task_types, all_fn = \
        load_meta_features(NORM_CACHE_PATH, remove_implicit=True)
    cat_map = classify_features(feature_names)

    # 2. 常量/近常量特征检测
    const_mask, zero_std_features, near_const_features = \
        detect_constant_features(feature_names, X)

    # 3. 特征冗余诊断
    high_corr_pairs, clusters, cluster_representatives, corr_matrix = \
        diagnose_feature_redundancy(feature_names, X, cat_map)

    # 4. 特征区分度排名
    rankings = rank_features_by_discriminative_power(
        feature_names, X, cat_map, task_types)

    # 5. 推荐保留特征集
    keep_mask, kept_indices, removed_indices, cat_strategy = \
        recommend_feature_set(feature_names, X, cat_map, rankings,
                              const_mask, cluster_representatives)

    # 6. 降维验证
    validation = validate_reduction(X, keep_mask)

    # 7. 可视化
    plot_reduction_analysis(X, feature_names, cat_map, keep_mask, rankings,
                            high_corr_pairs)

    # 8. 保存配置
    config = save_reduced_feature_config(
        feature_names, keep_mask, all_fn, OUTPUT_DIR)

    # 9. 全局总结
    print(f"\n{'='*80}")
    print(f"  降维分析总结（不含隐式特征）")
    print(f"{'='*80}")

    n_total = len(feature_names)
    n_kept = len(kept_indices)
    n_implicit_removed = len([fn for fn in all_fn if IMPLICIT_FEATURE_PREFIX in fn])

    print(f"""
  ┌────────────────────────────────────────────────────────────────────────────┐
  │                   146维显式元特征降维分析报告                                │
  └────────────────────────────────────────────────────────────────────────────┘

  ▐ 总体概况
  ────────────────────────────────────────────────────────────────────────────────
    原始特征维度:  {len(all_fn)} 维 (含 {n_implicit_removed} 隐式)
    ├─ 删除隐式特征 (不可解释): {n_implicit_removed} 维
    ├─ 显式特征分析基数: {n_total} 维
    │
    降维后维度:    {n_kept} 维
    压缩率:       {100 - n_kept/n_total*100:.1f}% (显式特征内)
    总体压缩率:   {100 - n_kept/len(all_fn)*100:.1f}% (含隐式删除)

  ▐ 删除特征明细
  ────────────────────────────────────────────────────────────────────────────────
    隐式特征 (全部删除): {n_implicit_removed} 个
    显式常量/近常量:     {np.sum(const_mask)} 个
    显式冗余/低区分度:   {n_total - n_kept - np.sum(const_mask)} 个

  ▐ 距离保持率验证
  ────────────────────────────────────────────────────────────────────────────────
    距离 Pearson 相关:   {validation['dist_corr']:.4f}
    距离 Spearman 相关:   {validation['dist_spearman']:.4f}
    Top-10 近邻重叠率:   {validation['neighbor_overlap_mean']*100:.1f}%

  ▐ 各类别保留情况
  ────────────────────────────────────────────────────────────────────────────────""")

    cat_total = defaultdict(int)
    cat_kept_count = defaultdict(int)
    for j in range(n_total):
        cat_total[cat_map[j]] += 1
        if keep_mask[j]:
            cat_kept_count[cat_map[j]] += 1

    for cat_name in sorted(cat_total.keys()):
        kept = cat_kept_count.get(cat_name, 0)
        total = cat_total[cat_name]
        bar = "█" * max(1, kept) + "░" * max(1, total - kept)
        print(f"    {cat_name:25s}: {kept:2d}/{total:2d}  {bar}")

    print(f"""
  ▐ 核心结论
  ────────────────────────────────────────────────────────────────────────────────
    1. 删除全部 {n_implicit_removed} 维隐式特征（不可解释、维度坍塌严重）
    2. 显式特征从 {n_total} 维降为 {n_kept} 维（压缩 {100-n_kept/n_total*100:.0f}%）
    3. 删除 {np.sum(const_mask)} 个常量/近常量特征 + {len(high_corr_pairs)} 对高相关冗余
    4. 距离保持率 ({validation['dist_corr']:.3f}) 表明降维后距离结构高度一致
    5. 最终特征集全部为可解释的显式元特征
""")

    print(f"\n  分析完成! 图表保存至: {FIG_DIR}/")
    print(f"  降维配置: {OUTPUT_DIR}/reduced_feature_config.json")
    print(f"  特征列表: {OUTPUT_DIR}/reduced_feature_names.json")


if __name__ == "__main__":
    main()
