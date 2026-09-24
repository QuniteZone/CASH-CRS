"""
MetaFeatureSelection.py — 元特征筛选实验

目标：从 210 维 SymLog 归一化元特征中，筛选出最有区分度的特征子集，
使数据集之间的欧氏距离更分散（减少 s_sim 的集中分布），提升 CRS 推荐质量。

分析方法：
  1. 零方差检测：剔除所有数据集取值完全相同的特征
  2. 低方差过滤：剔除标准差 < 0.01 的近常数特征
  3. 高相关去重：对 |r| > 0.95 的特征对，只保留方差较大的一个
  4. 距离分布对比：对比筛选前后 min/max 距离比和 s_sim 分布
  5. 输出保留特征列表，供 2_crs_recommend.py 使用

用法：
    python test_py/MetaFeatureSelection.py
"""

import json
import os
import sys
import math
from collections import defaultdict

import numpy as np
from sklearn.decomposition import PCA

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DATA_DIR = os.path.join(PROJECT_ROOT, "DATA", "raw_sources")
CACHE_FILE = os.path.join(DATA_DIR, "Meta_Features_Cache_20260410_162450.json")


# ===================================================================
# 1. 加载数据
# ===================================================================
def load_features(cache_path):
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)

    datasets = list(cache.keys())
    feature_names = [k for k in cache[datasets[0]] if k != "task_type"]
    n_feat = len(feature_names)
    n_ds = len(datasets)

    X = np.zeros((n_ds, n_feat))
    for i, ds in enumerate(datasets):
        for j, fn in enumerate(feature_names):
            X[i, j] = cache[ds].get(fn, 0.0)

    return datasets, feature_names, X


# ===================================================================
# 2. 零方差检测（完全无信息）
# ===================================================================
def detect_zero_variance(feature_names, X):
    """找出所有数据集上取值完全相同的特征。"""
    stds = np.std(X, axis=0)
    zero_var_idx = np.where(stds == 0)[0]
    result = [(feature_names[i], "取值全相同 (std=0)") for i in zero_var_idx]
    return result, set(zero_var_idx)


# ===================================================================
# 3. 低方差过滤（信息量极低）
# ===================================================================
def detect_low_variance(feature_names, X, threshold=0.01, exclude_indices=None):
    """找出标准差低于阈值的特征。"""
    if exclude_indices is None:
        exclude_indices = set()
    stds = np.std(X, axis=0)
    low_var_idx = np.where((stds > 0) & (stds < threshold))[0]
    low_var = [(feature_names[i], f"标准差={stds[i]:.6f}") for i in low_var_idx
               if i not in exclude_indices]
    return low_var, set(low_var_idx) | exclude_indices


# ===================================================================
# 4. 高相关去重
# ===================================================================
def deduplicate_high_corr(feature_names, X, corr_threshold=0.95, exclude_indices=None):
    """对 |r| > threshold 的特征对，只保留方差较大的一个。"""
    if exclude_indices is None:
        exclude_indices = set()

    keep = [i for i in range(len(feature_names)) if i not in exclude_indices]
    names_k = [feature_names[i] for i in keep]
    X_k = X[:, keep]

    stds = np.std(X_k, axis=0)
    corr = np.corrcoef(X_k.T)

    to_drop = set()
    dropped_pairs = []
    for i in range(len(keep)):
        if i in to_drop:
            continue
        for j in range(i + 1, len(keep)):
            if j in to_drop:
                continue
            if not np.isnan(corr[i, j]) and abs(corr[i, j]) > corr_threshold:
                # 去掉方差较小的那个
                if stds[i] >= stds[j]:
                    to_drop.add(j)
                    dropped_pairs.append((names_k[i], names_k[j], corr[i, j]))
                else:
                    to_drop.add(i)
                    dropped_pairs.append((names_k[j], names_k[i], corr[i, j]))
                    break  # i 已被丢弃，进入下一个 i

    # 映射回原始索引
    drop_orig = {keep[i] for i in to_drop}
    result = [(feature_names[keep[i]], feature_names[keep[j]], round(c, 4))
              for (a, b, c) in dropped_pairs
              for i in [names_k.index(a)] for j in [names_k.index(b)]]

    return result, drop_orig | exclude_indices


# ===================================================================
# 5. 距离分布分析
# ===================================================================
def compute_pairwise_distances(X):
    """计算所有数据集两两之间的欧氏距离，返回距离数组。"""
    n = X.shape[0]
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.sqrt(np.sum((X[i] - X[j]) ** 2))
            dists.append(d)
    return np.array(dists)


def analyze_distance_distribution(X, label="特征集"):
    """计算 pairwise 欧氏距离统计和 s_sim 分布。"""
    n = X.shape[0]
    dists = compute_pairwise_distances(X)
    n_pairs = len(dists)

    max_d = max(dists.max(), 1e-10)
    min_d = dists.min()
    ratio = min_d / max_d if max_d > 0 else 0

    # s_sim 分布（当前 0.5 factor）
    s_sim = np.exp(-dists / (max_d * 0.5))
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist, _ = np.histogram(s_sim, bins=bins)

    print(f"\n  [{label}] 距离统计:")
    print(f"    数据集数: {n}, 样本对数: {n_pairs}")
    print(f"    距离范围: [{min_d:.4f}, {max_d:.4f}]")
    print(f"    min/max 比: {ratio:.4f} (越接近0区分度越好)")
    print(f"    s_sim 分布:")
    for i in range(len(bins) - 1):
        pct = hist[i] / n_pairs * 100
        bar = "█" * max(1, int(pct / 2))
        print(f"      [{bins[i]:.1f}, {bins[i+1]:.1f}): {hist[i]:5d} ({pct:5.1f}%) {bar}")

    return {"dists": dists, "n_pairs": n_pairs, "ratio": ratio, "s_sim": s_sim}


def compare_distance_distributions(before, after, pca_stats=None,
                                    label_before="原始", label_after="筛选后",
                                    label_pca="PCA降维"):
    """
    并排对比筛选前后的距离统计和 s_sim 分布。
    before, after, pca_stats 是 analyze_distance_distribution 的返回值 dict。
    """
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist_b, _ = np.histogram(before["s_sim"], bins=bins)
    hist_a, _ = np.histogram(after["s_sim"], bins=bins)
    n_b = before["n_pairs"]
    n_a = after["n_pairs"]

    has_pca = pca_stats is not None
    if has_pca:
        hist_p, _ = np.histogram(pca_stats["s_sim"], bins=bins)
        n_p = pca_stats["n_pairs"]

    col_width = 22
    print(f"\n{'=' * 85}")
    print(f"  特征筛选 & PCA 降维前后对比")
    print(f"{'=' * 85}")
    # 指标行
    print(f"  {'指标':<30s}  {label_before:<{col_width}s}  {label_after:<{col_width}s}"
          + (f"  {label_pca:<{col_width}s}" if has_pca else ""))
    print(f"  {'─'*30}  {'─'*col_width}  {'─'*col_width}"
          + (f"  {'─'*col_width}" if has_pca else ""))

    # min/max 距离比
    after_ratio_better = after['ratio'] < before['ratio']
    print(f"  {'min/max 距离比':<30s}  {before['ratio']:<{col_width}.4f}  {after['ratio']:<{col_width}.4f}"
          + (f"  {pca_stats['ratio']:<{col_width}.4f}" if has_pca else "")
          + f"  {'↓更好' if after_ratio_better else '↑'}")
    print(f"  {'距离范围':<30s}  [{before['dists'].min():.2f},{before['dists'].max():.2f}]"
          + f"  [{after['dists'].min():.2f},{after['dists'].max():.2f}]"
          + (f"  [{pca_stats['dists'].min():.2f},{pca_stats['dists'].max():.2f}]" if has_pca else ""))

    # s_sim 分布对比表
    header = f"  {'区间':>10s}  │  {label_before:<17s}  │  {label_after:<17s}"
    if has_pca:
        header += f"  │  {label_pca:<17s}"
    header += "  │"
    print(f"\n  s_sim 分布对比:")
    print(header)
    sep = f"  {'─'*10}  ┼  {'─'*19}  ┼  {'─'*19}"
    if has_pca:
        sep += "  ┼  {'─'*19}"
    sep += "  ┼"
    print(sep)

    for i in range(len(bins) - 1):
        pct_b = hist_b[i] / n_b * 100
        pct_a = hist_a[i] / n_a * 100
        bar_b = "█" * max(1, int(pct_b / 2))
        bar_a = "█" * max(1, int(pct_a / 2))
        line = f"  [{bins[i]:.1f},{bins[i+1]:.1f})  │  {pct_b:5.1f}% {bar_b:<12s}  │  {pct_a:5.1f}% {bar_a:<12s}"
        if has_pca:
            pct_p = hist_p[i] / n_p * 100
            bar_p = "█" * max(1, int(pct_p / 2))
            line += f"  │  {pct_p:5.1f}% {bar_p:<12s}"
        # 变化方向指示
        line += "  │"
        print(line)

    # 关键结论
    print(f"\n  关键结论:")
    high_b = hist_b[-1] / n_b * 100
    high_a = hist_a[-1] / n_a * 100
    mid_b = sum(hist_b[4:8]) / n_b * 100  # [0.4, 0.8)
    mid_a = sum(hist_a[4:8]) / n_a * 100

    items = [
        ("高相似度 (≥0.9)", high_b, high_a,
         pca_stats and (hist_p[-1] / n_p * 100), False),
        ("中间区分区 (0.4~0.8)", mid_b, mid_a,
         pca_stats and (sum(hist_p[4:8]) / n_p * 100), True),
    ]
    for name, val_b, val_a, val_p, higher_better in items:
        arrow_a = "↑" if (val_a > val_b) == higher_better else "↓"
        line = f"    {name:<20s}: {label_before}={val_b:.1f}% → {label_after}={val_a:.1f}% {arrow_a}"
        if has_pca and val_p is not None:
            arrow_p = "↑" if (val_p > val_b) == higher_better else "↓"
            line += f"  → {label_pca}={val_p:.1f}% {arrow_p}"
        if (higher_better and val_a > val_b) or (not higher_better and val_a < val_b):
            line += "  ✓"
        print(line)


# ===================================================================
# 6. PCA 贡献分析
# ===================================================================
def analyze_pca_contributions(feature_names, X, n_components=10, top_k=8, pca_model=None):
    """分析哪些特征对前几个主成分贡献最大。"""
    pca = pca_model if pca_model is not None else PCA(n_components=n_components).fit(X)
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    print(f"\n  [PCA 分析] 前{n_components}个主成分累计解释方差: {cum_var[-1]*100:.1f}%")
    for pc_idx in range(n_components):
        weights = pca.components_[pc_idx]
        top_idx = np.argsort(-np.abs(weights))[:top_k]
        top_feats = [(feature_names[i], weights[i]) for i in top_idx]
        var_exp = pca.explained_variance_ratio_[pc_idx] * 100
        cum = cum_var[pc_idx] * 100
        print(f"    PC{pc_idx + 1:2d} ({var_exp:5.1f}%, cum{cum:5.1f}%): "
              f"{', '.join(f'{fn}({w:+.3f})' for fn, w in top_feats)}")

    # 汇总所有主成分中最重要的特征
    print(f"\n  [PCA 各主成分 Top-{top_k} 特征汇总]:")
    print(f"    每个主成分是全部 {len(feature_names)} 个特征的线性组合，")
    print(f"    上面列出了每个主成分中权重绝对值最大的 {top_k} 个特征。")
    print(f"    若需降维到 20 维，只需将原始 52 维特征向量与 PCA 的 20×52 变换矩阵相乘。")

    return pca


# ===================================================================
# 7. 分组分析：哪些类别的特征最有价值
# ===================================================================
def analyze_feature_categories(feature_names, X):
    """按特征类别统计平均方差，识别信息量最丰富的类别。"""
    categories = {
        "简单统计": ["nr_", "ratio_", "log_"],
        "统计特征": ["skewness", "kurtosis", "mean", "sd", "var_", "min_", "max_", "median", "range"],
        "信息论": ["entropy", "mut_inf", "joint_ent", "target_ent", "ns_ratio", "cor_strength"],
        "相关性/协方差": ["cor_", "cov_"],
        "Landmark(简单模型)": ["best_node", "elite_nn", "one_nn", "linear_discr", "naive_bayes", "decision_tree", "random_node"],
        "模型结构": ["tree_depth", "tree_width", "tree_shape", "tree_leaf", "lda_", "pca_"],
        "数据复杂度": ["complexity"],
        "隐式特征(Dataset2Vec)": ["implicit_"],
    }

    stds = np.std(X, axis=0)
    means = np.mean(X, axis=0)
    assigned = set()

    print(f"\n  [特征类别信息量排名]:")
    cat_stats = []
    for cat_name, keywords in categories.items():
        cat_indices = []
        for i, fn in enumerate(feature_names):
            if i in assigned:
                continue
            if any(kw in fn for kw in keywords):
                cat_indices.append(i)
                assigned.add(i)

        if cat_indices:
            cat_stds = [stds[i] for i in cat_indices]
            avg_std = np.mean(cat_stds)
            n_lowvar = sum(1 for s in cat_stds if s < 0.01)
            cat_stats.append((avg_std, cat_name, len(cat_indices), n_lowvar))

    cat_stats.sort(key=lambda x: -x[0])  # 按平均方差降序
    for avg_std, cat_name, n_total, n_low in cat_stats:
        bar = "█" * max(1, int(avg_std / 0.25 * 30))
        print(f"    {cat_name:24s}: avg_std={avg_std:.4f}  {n_total:3d}维  "
              f"低方差={n_low:2d}/{n_total}  {bar}")

    # 未被分类的特征
    unassigned = [feature_names[i] for i in range(len(feature_names)) if i not in assigned]
    if unassigned:
        print(f"    未分类: {len(unassigned)} 个")


# ===================================================================
# 8. 输出保留特征列表
# ===================================================================
def print_feature_list(feature_names, keep_indices):
    """格式化输出保留特征。"""
    kept = [feature_names[i] for i in sorted(keep_indices)]
    print(f"\n  [保留特征列表 ({len(kept)} 个)]:")
    # 按类别分组
    cats_printed = defaultdict(list)
    for fn in kept:
        if fn.startswith("implicit_"):
            cats_printed["Dataset2Vec(隐式)"].append(fn)
        elif "complexity" in fn:
            cats_printed["数据复杂度"].append(fn)
        elif any(x in fn for x in ["tree_", "lda_"]):
            cats_printed["模型结构"].append(fn)
        elif any(x in fn for x in ["best_node", "elite_nn", "one_nn", "linear_discr", "naive_bayes", "decision_tree", "random_node"]):
            cats_printed["Landmark(简单模型)"].append(fn)
        elif any(x in fn for x in ["cor_", "cov_"]):
            cats_printed["相关性/协方差"].append(fn)
        elif any(x in fn for x in ["entropy", "mut_inf", "joint_ent"]):
            cats_printed["信息论"].append(fn)
        elif any(x in fn for x in ["skewness", "kurtosis"]):
            cats_printed["统计特征"].append(fn)
        else:
            cats_printed["其他数值特征"].append(fn)
    for cat, flist in cats_printed.items():
        print(f"    [{cat}] {len(flist)}个:")
        for fn in flist:
            print(f"      - {fn}")
    return kept


# ===================================================================
# 主流程
# ===================================================================
def main():
    print("=" * 60)
    print("  元特征筛选实验")
    print("=" * 60)

    # 1. 加载
    datasets, feature_names, X = load_features(CACHE_FILE)
    print(f"\n  数据集数: {len(datasets)}")
    print(f"  原始特征数: {len(feature_names)}")
    print(f"  特征矩阵: {X.shape}")

    # 2. 零方差
    print(f"\n{'=' * 60}")
    print(f"  第一步: 零方差检测")
    print(f"{'=' * 60}")
    zero_vars, drop_set = detect_zero_variance(feature_names, X)
    for fn, reason in zero_vars:
        print(f"  ✗ 删除: {fn} ({reason})")
    print(f"  共 {len(zero_vars)} 个零方差特征")

    # 3. 低方差
    print(f"\n{'=' * 60}")
    print(f"  第二步: 低方差过滤 (threshold=0.01)")
    print(f"{'=' * 60}")
    low_vars, drop_set = detect_low_variance(feature_names, X, threshold=0.01,
                                              exclude_indices=drop_set)
    for fn, reason in low_vars:
        print(f"  ✗ 删除: {fn} ({reason})")
    print(f"  共 {len(low_vars)} 个低方差特征")

    # 4. 高相关去重
    print(f"\n{'=' * 60}")
    print(f"  第三步: 高相关去重 (|r|>0.95)")
    print(f"{'=' * 60}")
    dedup_pairs, drop_set = deduplicate_high_corr(
        feature_names, X, corr_threshold=0.95, exclude_indices=drop_set
    )
    print(f"  删除 {len(dedup_pairs)} 个冗余特征（保留每个相关对中方差较大的）")
    # 只打印前20个例子
    for a, b, r in dedup_pairs[:20]:
        print(f"    保留 {a:35s} | 删除 {b:35s} (r={r:.3f})")
    if len(dedup_pairs) > 20:
        print(f"    ... 还有 {len(dedup_pairs) - 20} 对")

    # 5. 最终保留特征（已包含零方差+低方差+高相关去重）
    keep_indices = [i for i in range(len(feature_names)) if i not in drop_set]
    print(f"\n{'=' * 60}")
    print(f"  筛选结果: {len(feature_names)} → {len(keep_indices)} 个特征")
    print(f"{'=' * 60}")

    kept_features = print_feature_list(feature_names, keep_indices)

    # 6. 特征筛选 & PCA 降维前后三路对比
    X_clean = X[:, keep_indices]
    print(f"\n{'=' * 85}")
    print(f"  【核心对比】原始210维 vs 筛选后52维 vs PCA20维")
    print(f"{'=' * 85}")
    # 6a. 原始 210 维
    base_stats = analyze_distance_distribution(X, label="原始210维")
    print()
    # 6b. 筛选后 52 维
    clean_stats = analyze_distance_distribution(X_clean, label=f"筛选后{len(keep_indices)}维")
    print()
    # 6c. PCA 20 维（在筛选后特征上训练 PCA，再变换）
    pca_20 = PCA(n_components=20).fit(X_clean)
    X_pca = pca_20.transform(X_clean)
    pca_stats = analyze_distance_distribution(X_pca, label="PCA20维")
    # 三路对比
    compare_distance_distributions(
        base_stats, clean_stats, pca_stats,
        label_before="原始210维",
        label_after=f"筛选后{len(keep_indices)}维",
        label_pca="PCA20维"
    )

    # 7. PCA 贡献分析（每个主成分的 Top 特征）
    print(f"\n{'=' * 60}")
    print(f"  [PCA] 筛选后特征的主成分构成")
    print(f"{'=' * 60}")
    analyze_pca_contributions(kept_features, X_clean, pca_model=pca_20, n_components=20, top_k=8)

    # 8. 特征类别信息量
    analyze_feature_categories(feature_names, X)

    # 9. 结论与建议
    pca_n_comp = min(20, len(keep_indices))
    pca_var = np.cumsum(pca_20.explained_variance_ratio_)[min(pca_n_comp - 1, len(pca_20.explained_variance_ratio_) - 1)]

    # 计算三者的 s_sim 关键指标
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    h_base, _ = np.histogram(base_stats["s_sim"], bins=bins)
    h_clean, _ = np.histogram(clean_stats["s_sim"], bins=bins)
    h_pca, _ = np.histogram(pca_stats["s_sim"], bins=bins)
    n_base = base_stats["n_pairs"]
    n_clean = clean_stats["n_pairs"]
    n_pca_pairs = pca_stats["n_pairs"]

    print(f"\n{'=' * 85}")
    print(f"  结论与建议")
    print(f"{'=' * 85}")
    print(f"""
  筛选统计:
    原始特征数: {len(feature_names)} 维 → 筛选后: {len(keep_indices)} 维 (删除 {len(drop_set)} 维)
    零方差特征: {len(zero_vars)} 个 | 低方差特征: {len(low_vars)} 个 | 高相关删除: {len(dedup_pairs)} 对

  s_sim 三方案关键指标对比:
  {'指标':<20s}  {'原始210维':>10s}  {'筛选后52维':>10s}  {'PCA20维':>10s}
  {'─'*20}  {'─'*10}  {'─'*10}  {'─'*10}
  {'高相似度(≥0.9)':<20s}  {h_base[-1]/n_base*100:>9.1f}%  {h_clean[-1]/n_clean*100:>9.1f}%  {h_pca[-1]/n_pca_pairs*100:>9.1f}%
  {'中间区分(0.4~0.8)':<20s}  {sum(h_base[4:8])/n_base*100:>9.1f}%  {sum(h_clean[4:8])/n_clean*100:>9.1f}%  {sum(h_pca[4:8])/n_pca_pairs*100:>9.1f}%
  {'min/max距离比':<20s}  {base_stats['ratio']:>10.4f}  {clean_stats['ratio']:>10.4f}  {pca_stats['ratio']:>10.4f}

  推荐方案:
    方案 A（快速）: 使用筛选后的 {len(keep_indices)} 维特征
    方案 B（最佳）: PCA 降维到 20 维（可解释 {pca_var*100:.1f}% 方差，{sum(h_pca[4:8])/n_pca_pairs*100:.1f}% 样本落在中间区分区）
    方案 C（验证）: 仅删除零方差+低方差特征

  注意: KB 特征和测试集特征必须使用完全相同的处理流程。
""")

    # 打印每个主成分的方差解释率明细
    print(f"\n  [20 个主成分方差解释率明细]:")
    print(f"  {'PC':>4s}  {'方差%':>8s}  {'累计%':>8s}  {'特征含义 (Top-3 权重特征)':s}")
    print(f"  {'─'*4}  {'─'*8}  {'─'*8}  {'─'*50}")
    for pc_idx in range(20):
        var_exp = pca_20.explained_variance_ratio_[pc_idx] * 100
        cum = np.cumsum(pca_20.explained_variance_ratio_)[pc_idx] * 100
        # Top-3 特征名称
        weights = pca_20.components_[pc_idx]
        top3_idx = np.argsort(-np.abs(weights))[:3]
        top3_names = [kept_features[i] for i in top3_idx]
        print(f"  PC{pc_idx+1:2d}  {var_exp:7.2f}%  {cum:7.2f}%  {', '.join(top3_names)}")


if __name__ == "__main__":
    main()
