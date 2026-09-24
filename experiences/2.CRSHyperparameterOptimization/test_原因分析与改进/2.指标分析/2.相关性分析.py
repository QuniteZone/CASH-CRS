"""
2.相关性分析.py — 对 CRS 四个评分指标与目标实际性能做 Pearson 相关性分析

读取 1.数据提取.py 输出的提取数据，计算：
  1. s_sim（元特征相似度）↔ actual_score 的 Pearson 相关系数
  2. s_norm（源数据集得分）↔ actual_score 的 Pearson 相关系数
  3. s_rank（排名得分）↔ actual_score 的 Pearson 相关系数
  4. CRS 综合得分 ↔ actual_score 的 Pearson 相关系数

分层分析：
  - 全局分析（所有 99 × 231 × 5 条记录）
  - 按权重分组分析（231 组权重各自的相关系数）
  - 按 Top-K 排名分析（rank=1/2/3/4/5 各自的相关系数）

输出:
  - 2.correlation_results.json    完整相关性分析结果
  - 控制台打印分析表格
"""

import os
import sys
import json
import time

import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr

# ===================================================================
# 项目路径
# ===================================================================
# 脚本位于: .../2.CRSHyperparameterOptimization/test_原因分析与改进/2.指标分析/
# utils.py 位于: .../2.CRSHyperparameterOptimization/utils.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))             # CRSHyperparameterOptimization/
CASH_ROOT = os.path.abspath(os.path.join(EXP_DIR, "../../.."))            # 2.CASH问题研究工作/

for p in [EXP_DIR, CASH_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)
from utils import save_json

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_data():
    """加载提取数据，优先 Parquet，其次 JSON"""
    parquet_path = os.path.join(OUTPUT_DIR, "1.extracted_crs_data.parquet")
    json_path = os.path.join(OUTPUT_DIR, "1.extracted_crs_data.json")

    if os.path.exists(parquet_path):
        print(f"  加载 Parquet: {parquet_path}")
        df = pd.read_parquet(parquet_path)
    elif os.path.exists(json_path):
        print(f"  加载 JSON: {json_path}")
        df = pd.read_json(json_path)
    else:
        raise FileNotFoundError(
            f"未找到提取数据，请先运行 1.数据提取.py。"
            f" 期待文件: {json_path}")

    # 过滤掉 actual_score 为 NaN 的行
    before = len(df)
    df = df.dropna(subset=["actual_score"])
    after = len(df)
    print(f"  总行数: {before}，有效行数(有实际跑分): {after}")
    return df


def compute_correlation(x, y, label_x, label_y):
    """计算 Pearson 和 Spearman 相关系数，返回带统计信息的 dict"""
    # 去除 NaN/Inf
    mask = np.isfinite(x) & np.isfinite(y)
    x_clean = x[mask]
    y_clean = y[mask]
    n = len(x_clean)

    if n < 3:
        return {
            "indicator_x": label_x,
            "indicator_y": label_y,
            "n": n,
            "pearson_r": None,
            "pearson_p": None,
            "spearman_r": None,
            "spearman_p": None,
            "note": "样本太少，无法计算",
        }

    pearson_r, pearson_p = pearsonr(x_clean, y_clean)
    spearman_r, spearman_p = spearmanr(x_clean, y_clean)

    return {
        "indicator_x": label_x,
        "indicator_y": label_y,
        "n": int(n),
        "pearson_r": round(pearson_r, 6),
        "pearson_p": round(pearson_p, 6),
        "pearson_p_sig": "***" if pearson_p < 0.001 else ("**" if pearson_p < 0.01 else ("*" if pearson_p < 0.05 else "ns")),
        "spearman_r": round(spearman_r, 6),
        "spearman_p": round(spearman_p, 6),
    }


def print_table(title, results, metrics=["s_sim", "s_norm", "s_rank", "crs_score"]):
    """打印相关性结果表格"""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    print(f"  {'指标':<20} {'r(Pearson)':<12} {'p值':<10} {'显著性':<6} {'r(Spearman)':<12} {'p值':<10} {'样本数':<8}")
    print(f"  {'-' * 78}")

    for r in results:
        label = r["indicator_x"]
        # 提取简短的指标名
        for m in metrics:
            if m in label:
                label = m
                break
        pearson_r = r.get("pearson_r", "N/A")
        pearson_p = r.get("pearson_p", "N/A")
        pearson_sig = r.get("pearson_p_sig", "")
        spearman_r = r.get("spearman_r", "N/A")
        spearman_p = r.get("spearman_p", "N/A")
        n = r.get("n", "N/A")

        if pearson_r is not None:
            print(f"  {label:<20} {pearson_r:<12.6f} {pearson_p:<10.6f} {pearson_sig:<6} "
                  f"{spearman_r:<12.6f} {spearman_p:<10.6f} {n:<8}")
        else:
            print(f"  {label:<20} {'N/A':<12} {'N/A':<10} {'N/A':<6} "
                  f"{'N/A':<12} {'N/A':<10} {n:<8}")


def main():
    t0 = time.time()
    print("=" * 70)
    print("2.相关性分析 — CRS 评分指标 vs 目标实际性能")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Step 1: 加载数据
    # ---------------------------------------------------------------
    df = load_data()
    print(f"  数据集: {df['dataset'].nunique()} 个")
    print(f"  权重组合: {df['weight_id'].nunique()} 组")
    target_col = "actual_score"

    all_results = {}

    # ---------------------------------------------------------------
    # Step 2: 全局分析 — 所有数据放在一起算
    # ---------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"  全局相关性分析 (所有 {len(df)} 条记录)")
    print(f"{'=' * 70}")

    global_results = []
    for metric in ["s_sim", "s_norm", "s_rank", "crs_score"]:
        r = compute_correlation(
            df[metric].values,
            df[target_col].values,
            metric, target_col)
        global_results.append(r)

    all_results["global"] = {
        "description": f"全部 {len(df)} 条记录的 Pearson 相关分析",
        "results": global_results,
    }
    print_table(f"全局相关分析 (N={len(df)})", global_results)

    # ---------------------------------------------------------------
    # Step 3: 按权重分组分析 — 231 组权重各自的相关系数
    # ---------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"  按权重分组分析 (231 组)")
    print(f"{'=' * 70}")

    weight_results = {}
    for metric in ["s_sim", "s_norm", "s_rank", "crs_score"]:
        metric_weight_results = {}

        for w_id, group in df.groupby("weight_id"):
            r = compute_correlation(
                group[metric].values,
                group[target_col].values,
                f"{metric} (weight={w_id})", target_col)
            metric_weight_results[w_id] = {
                "alpha": float(group["alpha"].iloc[0]),
                "beta": float(group["beta"].iloc[0]),
                "gamma": float(group["gamma"].iloc[0]),
                "n": r["n"],
                "pearson_r": r["pearson_r"],
                "pearson_p": r["pearson_p"],
                "pearson_p_sig": r["pearson_p_sig"],
                "spearman_r": r["spearman_r"],
                "spearman_p": r["spearman_p"],
            }

        weight_results[metric] = metric_weight_results

    all_results["by_weight"] = weight_results

    # 打印权重分组摘要（统计各指标的 r 值分布）
    print(f"\n  权重分组相关系数统计:")
    print(f"  {'指标':<15} {'r 均值':<10} {'r 中位数':<10} {'r 最小值':<10} {'r 最大值':<10} {'r>0 比例':<10} {'p<0.05 比例':<12}")
    print(f"  {'-' * 67}")
    for metric in ["s_sim", "s_norm", "s_rank", "crs_score"]:
        r_values = [v["pearson_r"] for v in weight_results[metric].values()
                    if v["pearson_r"] is not None]
        p_values = [v["pearson_p"] for v in weight_results[metric].values()
                    if v["pearson_p"] is not None]
        if r_values:
            r_mean = np.mean(r_values)
            r_median = np.median(r_values)
            r_min = np.min(r_values)
            r_max = np.max(r_values)
            r_pos_ratio = np.mean([r > 0 for r in r_values])
            p_sig_ratio = np.mean([p < 0.05 for p in p_values])
            print(f"  {metric:<15} {r_mean:<10.4f} {r_median:<10.4f} {r_min:<10.4f} {r_max:<10.4f} "
                  f"{r_pos_ratio:<10.2%} {p_sig_ratio:<12.2%}")

    # 找出各组中 r 值最高的权重
    print(f"\n  各指标相关系数最高的 Top-5 权重:")
    for metric in ["s_sim", "s_norm", "s_rank", "crs_score"]:
        sorted_weights = sorted(
            [(wid, v) for wid, v in weight_results[metric].items()
             if v["pearson_r"] is not None],
            key=lambda x: abs(x[1]["pearson_r"]), reverse=True
        )[:5]
        print(f"  {metric}:")
        for wid, v in sorted_weights:
            sig = v["pearson_p_sig"]
            print(f"    {wid} (α={v['alpha']:.2f}, β={v['beta']:.2f}, γ={v['gamma']:.2f})  "
                  f"r={v['pearson_r']:.4f}  p={v['pearson_p']:.6f}  {sig}")

    # ---------------------------------------------------------------
    # Step 4: 按排名分层分析 — rank=1~5 各自的相关系数
    # ---------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"  按 Top-K 排名分层分析")
    print(f"{'=' * 70}")

    rank_results = {}
    for rank in sorted(df["rank"].unique()):
        group = df[df["rank"] == rank]
        rank_entry = {"rank": int(rank), "n": len(group), "results": []}
        for metric in ["s_sim", "s_norm", "s_rank", "crs_score"]:
            r = compute_correlation(
                group[metric].values,
                group[target_col].values,
                metric, target_col)
            rank_entry["results"].append(r)

        rank_results[f"rank_{rank}"] = rank_entry
        print_table(f"Rank #{rank} (N={len(group)})", rank_entry["results"])

    all_results["by_rank"] = rank_results

    # ---------------------------------------------------------------
    # Step 5: 三个纯权重分析 — 纯 s_sim / 纯 s_norm / 纯 s_rank
    # ---------------------------------------------------------------
    pure_weights = {
        "W_100_000_000": ("纯 s_sim (α=1.0, β=0.0, γ=0.0)", "s_sim"),
        "W_000_100_000": ("纯 s_norm (α=0.0, β=1.0, γ=0.0)", "s_norm"),
        "W_000_000_100": ("纯 s_rank (α=0.0, β=0.0, γ=1.0)", "s_rank"),
    }
    print(f"\n{'=' * 70}")
    print(f"  三个纯权重分析（该子指标完全决定推荐排序）")
    print(f"{'=' * 70}")
    print(f"  {'权重':<18} {'含义':<30} {'子指标':<8} {'r(Pearson)':<12} {'p值':<10} {'n':<6} {'显著性'}")
    print(f"  {'-' * 90}")

    pure_results = {}
    for w_id, (label, metric) in pure_weights.items():
        group = df[df["weight_id"] == w_id]
        r = compute_correlation(
            group[metric].values,
            group[target_col].values,
            f"{metric} ({label})", target_col)
        pure_results[w_id] = {
            "weight_id": w_id,
            "label": label,
            "metric": metric,
            "n": r["n"],
            "pearson_r": r["pearson_r"],
            "pearson_p": r["pearson_p"],
            "pearson_p_sig": r["pearson_p_sig"],
            "spearman_r": r["spearman_r"],
            "spearman_p": r["spearman_p"],
        }
        pr = r["pearson_r"]
        pp = r["pearson_p"]
        sig = r["pearson_p_sig"]
        n = r["n"]
        print(f"  {w_id:<18} {label:<30} {metric:<8} {pr:<12.6f} {pp:<10.6f} {n:<6} {sig}")

    all_results["pure_weights"] = pure_results

    # ---------------------------------------------------------------
    # Step 6: 按任务类型分层分析
    # ---------------------------------------------------------------
    if "task_type" in df.columns:
        print(f"\n{'=' * 70}")
        print(f"  按任务类型分层分析")
        print(f"{'=' * 70}")

        task_results = {}
        for task, group in df.groupby("task_type"):
            task_entry = {"task_type": task, "n": len(group), "results": []}
            for metric in ["s_sim", "s_norm", "s_rank", "crs_score"]:
                r = compute_correlation(
                    group[metric].values,
                    group[target_col].values,
                    metric, target_col)
                task_entry["results"].append(r)

            task_results[task] = task_entry
            print_table(f"任务类型: {task} (N={len(group)})", task_entry["results"])

        all_results["by_task_type"] = task_results

    # ---------------------------------------------------------------
    # Step 6: 保存结果
    # ---------------------------------------------------------------
    elapsed = time.time() - t0
    all_results["metadata"] = {
        "analysis_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(elapsed, 1),
        "total_records": len(df),
        "num_datasets": int(df["dataset"].nunique()),
        "num_weight_groups": int(df["weight_id"].nunique()),
    }

    output_path = os.path.join(OUTPUT_DIR, "2.correlation_results.json")
    save_json(all_results, output_path)
    print(f"\n完整结果已保存: {output_path}")
    print(f"总耗时: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
