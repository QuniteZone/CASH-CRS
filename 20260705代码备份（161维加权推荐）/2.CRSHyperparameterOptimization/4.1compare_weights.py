#!/usr/bin/env python3
"""
4.1compare_weights.py — CRS 推荐 vs 基线算法对比（两阶段架构专用）

评估逻辑：
  对每个测试数据集，从 CRS 推荐的 25 个配置中，
  按实际评估得分（avg_score）挑选出性能最佳的配置，
  计算 Best@1（最优单个）、Avg@3（前三均值）、Avg@5（前五均值），
  与各基线算法进行逐数据集对比 + 跨数据集汇总。

两阶段架构下只有一组推荐（无需多权重对比），因此本脚本聚焦于：
  "CRS 推荐的 top-k 个配置是否优于默认基线算法？"

输出：
  - 控制台表格：逐数据集详细对比 + 分组汇总 + 胜出统计
  - CRS_vs_Baselines.json：完整结果保存
"""

import os
import json
import sys
import math
import argparse
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.config_loader import load_config


# ===================================================================
# 数据加载
# ===================================================================

def load_evaluation_data(phase3_dir):
    """加载 Phase 3 评估结果。

    Returns
    -------
    dataset_scores : dict  {ds_name: {config_id: avg_score}}
    dataset_info   : dict  {ds_name: {task_type}}
    baseline_scores: dict  {baseline_name: {ds_name: avg_score}}
    """
    dataset_scores = {}
    dataset_info = {}
    baseline_scores = {}

    if not os.path.isdir(phase3_dir):
        return dataset_scores, dataset_info, baseline_scores

    for ef in sorted(os.listdir(phase3_dir)):
        if not ef.endswith("_evaluation.json"):
            continue
        path = os.path.join(phase3_dir, ef)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = data.get("dataset_id") or ef.replace("_evaluation.json", "")
        dataset_info[ds_name] = {"task_type": data.get("task_type", "")}

        results = data.get("evaluation", {}).get("results", {})
        scores = {}
        for cid, r in results.items():
            if r.get("status") == "completed" and "avg_score" in r:
                score = r["avg_score"]
                scores[cid] = score
                # 收集基线算法
                if cid.startswith("BASELINE_"):
                    bl_name = cid.replace("BASELINE_", "")
                    baseline_scores.setdefault(bl_name, {})[ds_name] = score
            else:
                scores[cid] = 0.0

        dataset_scores[ds_name] = scores

    return dataset_scores, dataset_info, baseline_scores


def load_size_buckets(test_sets_path):
    """从 test_sets.json 加载 size_bucket。"""
    if not os.path.exists(test_sets_path):
        return {}
    with open(test_sets_path, "r", encoding="utf-8") as f:
        ts_data = json.load(f)
    ts_list = ts_data if isinstance(ts_data, list) else ts_data.get("test_sets", [])
    return {e["file_name"]: e.get("size_bucket", "unknown") for e in ts_list if e.get("file_name")}


def load_crs_recommendations(phase2_dir):
    """加载 Phase 2 CRS 推荐结果（单权重 W_100_000_000 的 top_k_config 个配置）。

    Returns
    -------
    crs_recs : dict  {ds_name: [config_id, ...]} 按推荐 rank 有序
    ds_file_names : dict  {ds_name: file_name}
    """
    crs_recs = {}
    ds_file_names = {}
    if not os.path.isdir(phase2_dir):
        return crs_recs, ds_file_names

    for rf in sorted(os.listdir(phase2_dir)):
        if not rf.endswith("_recommendation.json"):
            continue
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        ds_file_names[ds_name] = data.get("file_name", "")

        # 读取推荐配置列表（单权重 W_100_000_000 的 top_5 字段，实际长度 = top_k_config）
        weights_dict = data.get("recommendation", {}).get("weights", {})
        for w_info in weights_dict.values():
            top_list = w_info.get("top_5", [])
            config_ids = [item["config_id"] for item in sorted(top_list, key=lambda x: x.get("rank", 999))]
            crs_recs[ds_name] = config_ids
            break  # 只取第一个（也是唯一一个）权重

    return crs_recs, ds_file_names


# ===================================================================
# 核心计算
# ===================================================================

def compute_crs_topk_scores(ds_name, recommended_ids, scores_map, ks=(1, 3, 5)):
    """从推荐配置中按实际评估得分取 Top-K，返回 {k: avg_score}。

    Parameters
    ----------
    recommended_ids : list[str]  该数据集被推荐的 config_id 列表（通常 25 个）
    scores_map      : dict       该数据集所有配置的 {config_id: avg_score}
    ks              : tuple      要计算的 K 值

    Returns
    -------
    topk : dict  {k: avg_of_top_k}
    best_config : str or None  最优配置 ID
    best_score   : float       最优配置得分
    """
    # 获取这 K 个推荐配置的实际评估得分，按得分降序排列
    valid_scores = [(cid, scores_map.get(cid, 0.0)) for cid in recommended_ids]
    valid_scores.sort(key=lambda x: -x[1])  # 按实际得分降序

    topk = {}
    for k in ks:
        top_k_scores = [s for _, s in valid_scores[:k]]
        topk[k] = float(np.mean(top_k_scores)) if top_k_scores else 0.0

    best_config = valid_scores[0][0] if valid_scores else None
    best_score = valid_scores[0][1] if valid_scores else 0.0

    return topk, best_config, best_score


# ===================================================================
# 主流程
# ===================================================================

def main(config=None):
    if config is None:
        parser = argparse.ArgumentParser(description="CRS 推荐 vs 基线算法对比")
        parser.add_argument("--config", default=None)
        args = parser.parse_args()
        config = load_config(args.config)

    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    phase4_dir = config["paths"]["phase4_dir"]
    test_sets_path = config["paths"]["test_sets"]

    # ── 1. 加载评估数据 ──
    print("=" * 70)
    print("  CRS 推荐 vs 基线算法对比（两阶段架构）")
    print("=" * 70)

    print("\n[1/5] 加载 Phase 3 评估数据...")
    dataset_scores, dataset_info_raw, baseline_scores = load_evaluation_data(phase3_dir)
    print(f"  数据集数: {len(dataset_scores)}")
    print(f"  基线算法: {sorted(baseline_scores.keys())}")

    # ── 2. 加载 size_bucket ──
    print("\n[2/5] 加载 size_bucket 信息...")
    file_to_size = load_size_buckets(test_sets_path)
    crs_recs_tmp, ds_file_names = load_crs_recommendations(phase2_dir)

    # 丰富 dataset_info（size_bucket）
    dataset_info = {}
    for ds_name, info in dataset_info_raw.items():
        fname = ds_file_names.get(ds_name, "") or ds_name
        size_bucket = file_to_size.get(fname, "unknown")
        if size_bucket == "unknown":
            for fk, sz in file_to_size.items():
                if fk.startswith(ds_name) or ds_name in fk:
                    size_bucket = sz
                    break
        dataset_info[ds_name] = {
            "task_type": info["task_type"],
            "size_bucket": size_bucket,
        }

    # ── 3. 加载 CRS 推荐列表 ──
    print("\n[3/5] 加载 CRS 推荐列表...")
    crs_recs, _ = load_crs_recommendations(phase2_dir)
    n_recs = sum(len(v) for v in crs_recs.values())
    avg_recs = n_recs / len(crs_recs) if crs_recs else 0
    print(f"  {len(crs_recs)} 个数据集, 共 {n_recs} 条推荐, 平均 {avg_recs:.1f} 条/数据集")

    # ── 4. 逐数据集计算 CRS Top-K 表现 ──
    print("\n[4/5] 逐数据集计算 CRS Top-K 表现...")

    baseline_names = sorted(baseline_scores.keys()) if baseline_scores else []
    ks_list = (1, 3, 5, 10, 25)  # 计算哪些 K 值

    # 确定共同数据集（同时有评估数据和 CRS 推荐）
    all_datasets = sorted(set(dataset_scores.keys()) & set(crs_recs.keys()))
    print(f"  评估-推荐共同数据集数: {len(all_datasets)}")

    # 分组信息
    task_map = {"classification": "分类", "regression": "回归"}
    size_map = {"small": "小(<1K)", "medium": "中(1K-10K)", "large": "大(≥10K)"}
    size_order = ["small", "medium", "large"]

    ds_by_task = {k: [] for k in task_map}
    ds_by_size = {k: [] for k in size_map}
    for ds in all_datasets:
        info = dataset_info.get(ds, {})
        tt = info.get("task_type", "")
        if tt in ds_by_task:
            ds_by_task[tt].append(ds)
        sz = info.get("size_bucket", "")
        if sz in ds_by_size:
            ds_by_size[sz].append(ds)

    # 逐数据集详细数据
    per_dataset = []
    for ds in all_datasets:
        rec_ids = crs_recs.get(ds, [])
        scores_map = dataset_scores.get(ds, {})
        info = dataset_info.get(ds, {"task_type": "", "size_bucket": ""})

        # CRS Top-K 得分（按实际表现排序）
        topk_scores, best_cid, best_score = compute_crs_topk_scores(
            ds, rec_ids, scores_map, ks=ks_list
        )

        # 基线得分
        bl_scores = {}
        best_bl_name = ""
        best_bl_val = -1.0
        for bl_name in baseline_names:
            val = baseline_scores[bl_name].get(ds, None)
            if val is not None:
                bl_scores[bl_name] = val
                if val > best_bl_val:
                    best_bl_val = val
                    best_bl_name = bl_name

        per_dataset.append({
            "dataset": ds,
            "task_type": info.get("task_type", ""),
            "size_bucket": info.get("size_bucket", ""),
            "n_recommended": len(rec_ids),
            "crs_topk": topk_scores,
            "crs_best_config": best_cid,
            "crs_best_score": best_score,
            "baselines": bl_scores,
            "best_baseline": best_bl_name,
            "best_baseline_score": best_bl_val,
        })

    # ── 5. 打印对比报告 ──
    print("\n[5/5] 生成对比报告...\n")

    W = 180  # 表格总宽度

    # ── 5a. 逐数据集详细对比表 ──
    print("=" * W)
    print("  逐数据集对比：CRS Top-K  vs  各基线算法")
    print("  (CRS Top-K 从 25 条推荐中按实际评估得分选前 K 个取均值)")
    print("=" * W)

    # 表头
    header = f"  {'数据集':<35} {'类型':<6} {'大小':<8}"
    header += f" {'CRS@1':>8} {'CRS@3':>8} {'CRS@5':>8}"
    for bl in baseline_names:
        header += f" {bl:>14}"
    header += f" {'最佳基线':>18}"
    print(header)
    print("  " + "-" * (W - 4))

    for pd in per_dataset:
        line = f"  {pd['dataset']:<35} {pd['task_type']:<6.6} {pd['size_bucket']:<8}"
        line += f" {pd['crs_topk'][1]:>8.4f} {pd['crs_topk'][3]:>8.4f} {pd['crs_topk'][5]:>8.4f}"
        for bl in baseline_names:
            val = pd["baselines"].get(bl, None)
            line += f" {val:>14.4f}" if val is not None else f" {'N/A':>14}"
        best = pd["best_baseline"]
        line += f" {best + '(' + str(round(pd['best_baseline_score'], 4)) + ')':>18}" if best else f" {'N/A':>18}"
        print(line)

    # ── 5b. 跨数据集汇总 ──
    print("\n" + "=" * W)
    print("  跨数据集汇总（均值）")
    print("=" * W)

    def _avg_crs(ds_list, k):
        """计算一组数据集上 CRS Top-K 的平均值。"""
        vals = []
        for pd_entry in per_dataset:
            if pd_entry["dataset"] in ds_list:
                vals.append(pd_entry["crs_topk"].get(k, 0.0))
        return float(np.mean(vals)) if vals else 0.0

    def _avg_bl(bl_name, ds_list):
        """计算一组数据集上某个基线的平均值。"""
        vals = [baseline_scores[bl_name].get(d, 0.0) for d in ds_list if d in baseline_scores.get(bl_name, {})]
        return float(np.mean(vals)) if vals else 0.0

    # 构建分组
    groups = [("全局", all_datasets)]
    for tt_key, tt_label in task_map.items():
        if ds_by_task[tt_key]:
            groups.append((f"{tt_label}({len(ds_by_task[tt_key])})", ds_by_task[tt_key]))
    for sz_key in size_order:
        if ds_by_size[sz_key]:
            groups.append((f"{size_map[sz_key]}({len(ds_by_size[sz_key])})", ds_by_size[sz_key]))

    # 汇总表 — CRS 部分
    header_ks = [1, 3, 5]
    summary_header = f"  {'方法':<28}"
    for g_name, _ in groups:
        summary_header += f"  {g_name:>16}"
    print(summary_header)
    print("  " + "-" * (W - 4))

    for k in header_ks:
        line = f"  {f'CRS @{k}':<28}"
        for _, ds_list in groups:
            score = _avg_crs(ds_list, k)
            line += f"  {score:>16.6f}"
        print(line)

    # 分隔线
    print("  " + "-" * (W - 4))

    # 基线
    for bl_name in baseline_names:
        line = f"  {bl_name:<28}"
        for _, ds_list in groups:
            score = _avg_bl(bl_name, ds_list)
            line += f"  {score:>16.6f}"
        print(line)

    # ── 5c. 胜出统计 ──
    print("\n" + "=" * W)
    print("  胜出统计")
    print("=" * W)

    n = len(per_dataset)
    if n == 0:
        print("  [无数据]")
        return

    # CRS@5 vs 各基线
    print(f"  CRS@5（推荐 top-5 按实际得分排序） vs 各基线（Avg@5 为 CRS 维度）:")
    for bl_name in baseline_names:
        wins = sum(1 for pd in per_dataset if pd["crs_topk"][5] > pd["baselines"].get(bl_name, -1e9))
        losses = sum(1 for pd in per_dataset if pd["crs_topk"][5] < pd["baselines"].get(bl_name, -1e9))
        ties = n - wins - losses
        crs_avg = _avg_crs(all_datasets, 5)
        bl_avg = _avg_bl(bl_name, all_datasets)
        delta = crs_avg - bl_avg
        print(f"    vs {bl_name:<20}: 胜 {wins:>3}/{n} ({wins/n*100:5.1f}%)  "
              f"平 {ties} 负 {losses}  "
              f"CRS={crs_avg:.4f} vs {bl_name}={bl_avg:.4f}  (Δ={delta:+.4f})")

    # CRS@3 vs 各基线
    print(f"\n  CRS@3（推荐 top-3 按实际得分排序） vs 各基线:")
    for bl_name in baseline_names:
        wins = sum(1 for pd in per_dataset if pd["crs_topk"][3] > pd["baselines"].get(bl_name, -1e9))
        losses = sum(1 for pd in per_dataset if pd["crs_topk"][3] < pd["baselines"].get(bl_name, -1e9))
        ties = n - wins - losses
        crs_avg = _avg_crs(all_datasets, 3)
        bl_avg = _avg_bl(bl_name, all_datasets)
        delta = crs_avg - bl_avg
        print(f"    vs {bl_name:<20}: 胜 {wins:>3}/{n} ({wins/n*100:5.1f}%)  "
              f"平 {ties} 负 {losses}  "
              f"CRS={crs_avg:.4f} vs {bl_name}={bl_avg:.4f}  (Δ={delta:+.4f})")

    # CRS@1 vs 各基线
    print(f"\n  CRS@1（推荐中性能最佳的单配置） vs 各基线:")
    for bl_name in baseline_names:
        wins = sum(1 for pd in per_dataset if pd["crs_topk"][1] > pd["baselines"].get(bl_name, -1e9))
        losses = sum(1 for pd in per_dataset if pd["crs_topk"][1] < pd["baselines"].get(bl_name, -1e9))
        ties = n - wins - losses
        crs_avg = _avg_crs(all_datasets, 1)
        bl_avg = _avg_bl(bl_name, all_datasets)
        delta = crs_avg - bl_avg
        print(f"    vs {bl_name:<20}: 胜 {wins:>3}/{n} ({wins/n*100:5.1f}%)  "
              f"平 {ties} 负 {losses}  "
              f"CRS={crs_avg:.4f} vs {bl_name}={bl_avg:.4f}  (Δ={delta:+.4f})")

    # CRS@1 vs 最佳基线（逐数据集的最佳基线，而不是全局固定一个）
    wins_vs_best_bl = sum(1 for pd in per_dataset if pd["crs_topk"][1] > pd["best_baseline_score"])
    losses_vs_best_bl = sum(1 for pd in per_dataset if pd["crs_topk"][1] < pd["best_baseline_score"])
    ties_vs_best_bl = n - wins_vs_best_bl - losses_vs_best_bl
    crs_best_avg = _avg_crs(all_datasets, 1)
    print(f"\n  CRS@1 vs 逐数据集最佳基线:")
    print(f"    胜 {wins_vs_best_bl:>3}/{n} ({wins_vs_best_bl/n*100:5.1f}%)  "
          f"平 {ties_vs_best_bl} 负 {losses_vs_best_bl}  "
          f"CRS@1均值={crs_best_avg:.4f}")

    # ── 5d. 汇总看板 ──
    print("\n" + "=" * W)
    print("  汇总看板")
    print("=" * W)

    # 找出全局平均最佳基线
    bl_global_avgs = {bl: _avg_bl(bl, all_datasets) for bl in baseline_names}
    best_bl_overall = max(bl_global_avgs, key=bl_global_avgs.get) if bl_global_avgs else ""
    best_bl_global_score = bl_global_avgs.get(best_bl_overall, 0)

    for k_val in header_ks:
        crs_k_avg = _avg_crs(all_datasets, k_val)
        print(f"  CRS@{k_val} 全局均值: {crs_k_avg:.6f}")
    print(f"  最佳基线 ({best_bl_overall}) 全局均值: {best_bl_global_score:.6f}")

    # ── 6. 保存结果 ──
    output = {
        "config": {
            "total_datasets": n,
            "recommended_per_dataset": avg_recs,
        },
        "per_dataset": [],
        "summary": {},
    }

    for pd in per_dataset:
        output["per_dataset"].append({
            "dataset": pd["dataset"],
            "task_type": pd["task_type"],
            "size_bucket": pd["size_bucket"],
            "n_recommended": pd["n_recommended"],
            "crs_topk": {str(k): round(v, 6) for k, v in pd["crs_topk"].items()},
            "crs_best_score": round(pd["crs_best_score"], 6),
            "baselines": {k: round(v, 6) for k, v in pd["baselines"].items()},
            "best_baseline": pd["best_baseline"],
            "best_baseline_score": round(pd["best_baseline_score"], 6) if pd["best_baseline_score"] else None,
        })

    # 汇总
    for k_val in header_ks:
        output["summary"][f"CRS@{k_val}"] = round(_avg_crs(all_datasets, k_val), 6)
    for bl_name in baseline_names:
        output["summary"][bl_name] = round(_avg_bl(bl_name, all_datasets), 6)

    output_dir = phase4_dir
    output_file = os.path.join(output_dir, "CRS_vs_Baselines.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n详细结果已保存到: {output_file}")


if __name__ == "__main__":
    main()
