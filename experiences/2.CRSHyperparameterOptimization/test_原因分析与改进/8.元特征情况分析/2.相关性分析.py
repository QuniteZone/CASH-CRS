"""
相关性分析：168维 diff_* 元特征与 score_gain 的负相关性
目标：特征值越小 → gain_score 越高（即寻找负相关特征）
"""

import os
import sys
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# ── 日志：同时输出到终端和当前目录日志文件 ──
_log_file = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              os.path.splitext(os.path.basename(__file__))[0] + ".log"),
                 "w", encoding="utf-8")
class _DualOutput:
    def __init__(self, stream):
        self.stdout = stream
    def write(self, s):
        self.stdout.write(s)
        _log_file.write(s)
        _log_file.flush()
    def flush(self):
        self.stdout.flush()
        _log_file.flush()
    def isatty(self):
        return False
    def __getattr__(self, name):
        return getattr(self.stdout, name)
sys.stdout = _DualOutput(sys.stdout)
print(f"[日志文件] {_log_file.name}")

# 添加项目根目录到 sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../")))

# ============================
# 1. 加载数据
# ============================
csv_dir = os.path.dirname(__file__)
csv_path = os.path.join(csv_dir, "phase3_with_meta_features.csv")
print(f"加载数据: {csv_path}")
df = pd.read_csv(csv_path)
print(f"记录数: {len(df)}, 列数: {len(df.columns)}")

# 识别 diff_* 列
diff_cols = sorted([c for c in df.columns if c.startswith("diff_")])
print(f"diff_* 特征数: {len(diff_cols)}")

# 识别视图相似度列
view_sim_cols = sorted([c for c in df.columns if c.startswith("view_")])
if "S_sim" in df.columns:
    view_sim_cols.append("S_sim")
if view_sim_cols:
    print(f"视图相似度特征: {view_sim_cols}")

# 识别复合评估特征列
first_cols = sorted([c for c in df.columns if c.startswith("first_")])
if first_cols:
    print(f"复合评估特征: {first_cols}")

# 去除 score_gain 为空的记录
df = df.dropna(subset=["score_gain"])
print(f"有效记录数（有 score_gain）: {len(df)}")

# ============================
# 2. score_gain 分布概览
# ============================
print("\n" + "=" * 80)
print("一、score_gain 分布概览")
print("=" * 80)
sg = df["score_gain"]
print(f"  均值: {sg.mean():.6f}")
print(f"  中位数: {sg.median():.6f}")
print(f"  标准差: {sg.std():.6f}")
print(f"  最小值: {sg.min():.6f}")
print(f"  最大值: {sg.max():.6f}")
print(f"  正增益占比: {(sg > 0).mean() * 100:.2f}%")
print(f"  负增益占比: {(sg <= 0).mean() * 100:.2f}%")

# ============================
# 3. Config层级相关性（所有4870条记录）
# ============================
print("\n" + "=" * 80)
print("二、Config 层级相关性（逐条记录，n=%d）" % len(df))
print("=" * 80)

config_results = []
for col in diff_cols:
    valid = df[[col, "score_gain"]].dropna()
    if len(valid) < 10:
        continue
    x, y = valid[col].values, valid["score_gain"].values
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    config_results.append({
        "feature": col.replace("diff_", ""),
        "pearson_r": round(pr, 6),
        "pearson_p": round(pp, 6),
        "spearman_r": round(sr, 6),
        "spearman_p": round(sp, 6),
        "n": len(valid),
    })

df_config = pd.DataFrame(config_results)
df_config["abs_pearson"] = df_config["pearson_r"].abs()
df_config["abs_spearman"] = df_config["spearman_r"].abs()

print("\n--- 按 Pearson r 升序排列（最负相关排最前）---")
print(df_config.sort_values("pearson_r", ascending=True).to_string(index=False))

# ============================
# 4. Pair层级相关性（按 target+source 聚合取 score_gain 均值）
# ============================
print("\n" + "=" * 80)
print("三、Pair 层级相关性（按 target+source 聚合取 score_gain 均值）")
print("=" * 80)

pair_df = df.groupby(["target_dataset_id", "source_dataset"]).agg(
    score_gain=("score_gain", "mean"),
    **{col: (col, "first") for col in diff_cols},
    **{col: (col, "first") for col in view_sim_cols},
    **{col: (col, "first") for col in first_cols},
).reset_index()

print(f"  独立 (target, source) Pair 数: {len(pair_df)}")

pair_results = []
for col in diff_cols:
    valid = pair_df[[col, "score_gain"]].dropna()
    if len(valid) < 10:
        continue
    x, y = valid[col].values, valid["score_gain"].values
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    pair_results.append({
        "feature": col.replace("diff_", ""),
        "pearson_r": round(pr, 6),
        "pearson_p": round(pp, 6),
        "spearman_r": round(sr, 6),
        "spearman_p": round(sp, 6),
        "n": len(valid),
    })

df_pair = pd.DataFrame(pair_results)
df_pair["abs_pearson"] = df_pair["pearson_r"].abs()
df_pair["abs_spearman"] = df_pair["spearman_r"].abs()

print("\n--- 按 Pearson r 升序排列（最负相关排最前）---")
print(df_pair.sort_values("pearson_r", ascending=True).to_string(index=False))

# ============================
# 5. 视图相似度特征与 score_gain 的相关性
# ============================
print("\n" + "=" * 80)
print("五、视图相似度特征与 score_gain 的相关性")
print("=" * 80)

# Config 层级
view_config_results = []
for col in view_sim_cols:
    valid = df[[col, "score_gain"]].dropna()
    if len(valid) < 10:
        continue
    x, y = valid[col].values, valid["score_gain"].values
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    view_config_results.append({
        "feature": col,
        "pearson_r": round(pr, 6),
        "pearson_p": round(pp, 6),
        "spearman_r": round(sr, 6),
        "spearman_p": round(sp, 6),
        "n": len(valid),
    })

df_view_config = pd.DataFrame(view_config_results)
if df_view_config.empty:
    print("\n--- Config层级: 无有效结果（所有列有效值 < 10）---")
else:
    df_view_config["abs_pearson"] = df_view_config["pearson_r"].abs()
    df_view_config["abs_spearman"] = df_view_config["spearman_r"].abs()
    print("\n--- Config层级（按 r 升序，最负相关排最前）---")
    print(df_view_config.sort_values("pearson_r", ascending=True).to_string(index=False))

# Pair 层级
view_pair_results = []
for col in view_sim_cols:
    valid = pair_df[[col, "score_gain"]].dropna()
    if len(valid) < 10:
        continue
    x, y = valid[col].values, valid["score_gain"].values
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    view_pair_results.append({
        "feature": col,
        "pearson_r": round(pr, 6),
        "pearson_p": round(pp, 6),
        "spearman_r": round(sr, 6),
        "spearman_p": round(sp, 6),
        "n": len(valid),
    })

df_view_pair = pd.DataFrame(view_pair_results)
if df_view_pair.empty:
    print("\n--- Pair层级: 无有效结果（所有列有效值 < 10）---")
else:
    df_view_pair["abs_pearson"] = df_view_pair["pearson_r"].abs()
    df_view_pair["abs_spearman"] = df_view_pair["spearman_r"].abs()
    print("\n--- Pair层级（按 r 升序，最负相关排最前）---")
    print(df_view_pair.sort_values("pearson_r", ascending=True).to_string(index=False))

# ============================
# 6. 复合评估特征与 score_gain 的相关性
# ============================
if first_cols:
    print("\n" + "=" * 80)
    print("六、复合评估特征（first_*）与 score_gain 的相关性")
    print("=" * 80)

    first_config_results = []
    for col in first_cols:
        valid = df[[col, "score_gain"]].dropna()
        if len(valid) < 10:
            continue
        x, y = valid[col].values, valid["score_gain"].values
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        first_config_results.append({
            "feature": col,
            "pearson_r": round(pr, 6),
            "pearson_p": round(pp, 6),
            "spearman_r": round(sr, 6),
            "spearman_p": round(sp, 6),
            "n": len(valid),
        })

    df_first_config = pd.DataFrame(first_config_results)
    if not df_first_config.empty:
        df_first_config = df_first_config.sort_values("pearson_r", ascending=True)

    print("\n--- Config层级（逐条记录，n=%d，按 r 升序）---" % len(df))
    if df_first_config.empty:
        print("    无有效结果")
    else:
        print(df_first_config.to_string(index=False))

    first_pair_results = []
    for col in first_cols:
        valid = pair_df[[col, "score_gain"]].dropna()
        if len(valid) < 10:
            continue
        x, y = valid[col].values, valid["score_gain"].values
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        first_pair_results.append({
            "feature": col,
            "pearson_r": round(pr, 6),
            "pearson_p": round(pp, 6),
            "spearman_r": round(sr, 6),
            "spearman_p": round(sp, 6),
            "n": len(valid),
        })

    df_first_pair = pd.DataFrame(first_pair_results)
    if not df_first_pair.empty:
        df_first_pair = df_first_pair.sort_values("pearson_r", ascending=True)

    print("\n--- Pair层级（按 target+source 聚合，n=%d，按 r 升序）---" % len(pair_df))
    if df_first_pair.empty:
        print("    无有效结果")
    else:
        print(df_first_pair.to_string(index=False))

    # Config vs Pair 对比
    if not df_first_config.empty and not df_first_pair.empty:
        print("\n--- Config层级 vs Pair层级 对比 ---")
        fp_compare = df_first_config.merge(
            df_first_pair[["feature", "pearson_r"]],
            on="feature", suffixes=("_config", "_pair")
        )
        fp_compare["下降幅度"] = (fp_compare["pearson_r_config"] - fp_compare["pearson_r_pair"]).abs()
        print(fp_compare.to_string(index=False))

# ============================
# 8. 按元特征视图分组汇总
# ============================
print("\n" + "=" * 80)
print("八、按元特征视图分组汇总（Config层级）")
print("=" * 80)

# 定义视图映射（基于特征名称前缀/关键词）
view_keywords = {
    "统计视图": ["nr_inst", "nr_attr", "nr_num", "nr_cat", "nr_bin", "ratio_",
                 "attr_to_inst", "inst_to_attr", "nr_missing", "cardinality",
                 "mean_", "sd_", "var_", "skewness", "kurtosis", "cor_", "cov_",
                 "sparsity", "var_ratio"],
    "信息论视图": ["ent", "mut_inf", "joint_ent", "target_ent", "eq_num_attr", "ns_ratio"],
    "模型结构视图": ["best_node", "elite_nn", "one_nn", "linear_discr", "naive_bayes",
                   "decision_tree", "random_node", "knn_", "histgb", "fast_svm",
                   "linear_vs_tree", "elite_vs_full", "best_node_vs_dt",
                   "model_perf_std", "k1_vs_k11"],
    "复杂度视图": ["complexity_", "tree_depth", "tree_width", "tree_shape",
                   "leaves_", "nodes_"],
    "算法响应视图": ["task_type"],
}

def assign_view(feature_name):
    for view, keywords in view_keywords.items():
        for kw in keywords:
            if kw in feature_name:
                return view
    return "其他"

df_config["view"] = df_config["feature"].apply(assign_view)

view_summary = df_config.groupby("view").agg(
    特征数=("feature", "count"),
    平均Pearson_r=("pearson_r", "mean"),
    最小Pearson_r=("pearson_r", "min"),
    平均Spearman_r=("spearman_r", "mean"),
    最小Spearman_r=("spearman_r", "min"),
).round(6)
print(view_summary.to_string())

# ============================
# 9. 视图内 Top 特征详情
# ============================
print("\n" + "=" * 80)
print("九、各视图内负相关最强的 5 个特征（Config层级 Pearson，r 升序）")
print("=" * 80)
for view_name in view_summary.index:
    subset = df_config[df_config["view"] == view_name].sort_values("pearson_r", ascending=True)
    print(f"\n--- {view_name}（共{len(subset)}维）---")
    print(subset.head(5)[["feature", "pearson_r", "pearson_p", "spearman_r", "abs_pearson"]].to_string(index=False))

# ============================
# 10. Config vs Pair 对比
# ============================
print("\n" + "=" * 80)
print("十、Config层级 vs Pair层级 相关系数对比")
print("=" * 80)
compare = df_config.merge(
    df_pair[["feature", "pearson_r", "spearman_r"]],
    on="feature", suffixes=("_config", "_pair")
)
compare.columns = ["feature", "pr_c", "pp_c", "sr_c", "sp_c", "n_c",
                   "apr_c", "asr_c", "view", "pr_p", "sr_p"]
compare["pr_diff"] = (compare["pr_c"] - compare["pr_p"]).abs()
compare_sorted = compare.sort_values("pr_diff", ascending=False)
print("Config层级 vs Pair层级 差异最大的 Top20 特征：")
print(compare_sorted.head(20)[["feature", "view", "pr_c", "pr_p", "pr_diff"]].to_string(index=False))

# ============================
# 11. 保存结果
# ============================
output_dir = os.path.dirname(__file__)
df_config.to_csv(os.path.join(output_dir, "correlation_config_level.csv"), index=False)
df_pair.to_csv(os.path.join(output_dir, "correlation_pair_level.csv"), index=False)
if first_cols:
    df_first_config.to_csv(os.path.join(output_dir, "correlation_first_features.csv"), index=False)
    print(f"  - correlation_first_features.csv")
print(f"\n结果已保存至: {output_dir}")
print("  - correlation_config_level.csv")
print("  - correlation_pair_level.csv")
print("\n分析完成！")
