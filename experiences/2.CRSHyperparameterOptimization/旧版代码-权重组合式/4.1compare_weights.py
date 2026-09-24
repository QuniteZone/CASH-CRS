#!/usr/bin/env python3
"""
比较 CRS Top-1 与 Top-2 权重在每个数据集上的推荐效果。
从 phase4_results/weight_scores.json 自动获取排名 Top-1 和 Top-2 的权重，
进行逐数据集对比，并分任务类型/数据规模展示。

比较指标：Avg@1, Avg@3, Avg@5
"""

import os
import json
import sys
import argparse
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.config_loader import load_config


def load_evaluation_data(phase3_dir):
    """加载 Phase 3 评估结果，直接使用原始得分（不归一化）。

    Returns
    -------
    dataset_scores : dict
        {ds_name: {config_id: raw_score}}
    dataset_info : dict
        {ds_name: {task_type}}
    baseline_scores : dict
        {baseline_name: {ds_name: raw_score}}
    """
    dataset_scores = {}
    dataset_info = {}
    baseline_scores = {}

    if not os.path.isdir(phase3_dir):
        return dataset_scores, dataset_info, baseline_scores

    eval_files = sorted([f for f in os.listdir(phase3_dir) if f.endswith("_evaluation.json")])

    for ef in eval_files:
        path = os.path.join(phase3_dir, ef)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = data.get("dataset_id") or ef.replace("_evaluation.json", "")
        dataset_info[ds_name] = {
            "task_type": data.get("task_type", ""),
        }

        results = data.get("evaluation", {}).get("results", {})

        scores = {}
        for cid, r in results.items():
            if r.get("status") == "completed" and "avg_score" in r:
                score = r["avg_score"]
                scores[cid] = score

                # 收集基线算法
                if cid.startswith("BASELINE_"):
                    bl_name = cid.replace("BASELINE_", "")
                    if bl_name not in baseline_scores:
                        baseline_scores[bl_name] = {}
                    baseline_scores[bl_name][ds_name] = score
            else:
                scores[cid] = 0.0

        dataset_scores[ds_name] = scores

    return dataset_scores, dataset_info, baseline_scores


def load_size_buckets(test_sets_path):
    """从 test_sets.json 加载 size_bucket 信息。

    Returns
    -------
    file_to_size : dict
        {file_name: size_bucket}
    """
    file_to_size = {}
    if not os.path.exists(test_sets_path):
        return file_to_size

    with open(test_sets_path, "r", encoding="utf-8") as f:
        ts_data = json.load(f)
    ts_list = ts_data if isinstance(ts_data, list) else ts_data.get("test_sets", [])

    for entry in ts_list:
        fname = entry.get("file_name", "")
        if fname:
            file_to_size[fname] = entry.get("size_bucket", "unknown")
    return file_to_size


def load_weight_recommendations(phase2_dir):
    """加载所有数据集的 Phase 2 推荐列表。

    Returns
    -------
    weight_recs : dict
        {weight_id: {ds_name: [config_id, ...]}}
    ds_file_names : dict
        {ds_name: file_name}
    """
    weight_recs = {}
    ds_file_names = {}

    if not os.path.isdir(phase2_dir):
        return weight_recs, ds_file_names

    rec_files = sorted([f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")])

    for rf in rec_files:
        path = os.path.join(phase2_dir, rf)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ds_name = rf.replace("_recommendation.json", "")
        ds_file_names[ds_name] = data.get("file_name", "")

        weights_dict = data.get("recommendation", {}).get("weights", {})
        for weight_id, w_info in weights_dict.items():
            if weight_id not in weight_recs:
                weight_recs[weight_id] = {}
            top_5 = w_info.get("top_5", [])
            config_ids = [item["config_id"] for item in sorted(top_5, key=lambda x: x.get("rank", 999))]
            weight_recs[weight_id][ds_name] = config_ids

    return weight_recs, ds_file_names


def compute_weight_scores(weight_id, ds_list, weight_recs, dataset_scores):
    """计算指定权重跨数据集集合的 Avg@1, Avg@3, Avg@5。

    Returns
    -------
    dict
    """
    avg1_vals, avg3_vals, avg5_vals = [], [], []
    recs = weight_recs.get(weight_id, {})

    for ds in ds_list:
        configs = recs.get(ds, [])
        scores_map = dataset_scores.get(ds, {})
        if not configs:
            continue
        valid = [scores_map.get(c, 0.0) for c in configs]
        if len(valid) >= 1:
            avg1_vals.append(valid[0])
        if len(valid) >= 3:
            avg3_vals.append(float(np.mean(valid[:3])))
        if valid:
            avg5_vals.append(float(np.mean(valid)))

    return {
        "Avg@1": float(np.mean(avg1_vals)) if avg1_vals else 0,
        "Avg@3": float(np.mean(avg3_vals)) if avg3_vals else 0,
        "Avg@5": float(np.mean(avg5_vals)) if avg5_vals else 0,
        "n": len(avg5_vals),
    }


def main(config=None):
    if config is None:
        parser = argparse.ArgumentParser(description="比较 CRS Top-1 与 Top-2 权重推荐效果")
        parser.add_argument("--config", default=None)
        args = parser.parse_args()
        config = load_config(args.config)

    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    phase4_dir = config["paths"]["phase4_dir"]
    test_sets_path = config["paths"]["test_sets"]

    # ── 1. 加载评估数据 ──
    print("加载 Phase 3 评估数据...")
    dataset_scores, dataset_info_orig, baseline_scores = load_evaluation_data(phase3_dir)
    print(f"  数据集数: {len(dataset_scores)}")

    # ── 2. 加载 size_bucket 信息 ──
    file_to_size = load_size_buckets(test_sets_path)
    ds_file_names = {}
    # 也尝试从 phase2 推荐文件中获取 file_name
    weight_recs_tmp, ds_file_names = load_weight_recommendations(phase2_dir)

    # 丰富 dataset_info（size_bucket）
    dataset_info = {}
    for ds_name, info in dataset_info_orig.items():
        fname = ds_file_names.get(ds_name, "")
        size_bucket = file_to_size.get(fname, "unknown")
        if size_bucket == "unknown":
            # 模糊匹配
            for fk, sz in file_to_size.items():
                if fk.startswith(ds_name) or ds_name in fk:
                    size_bucket = sz
                    break
        dataset_info[ds_name] = {
            "task_type": info["task_type"],
            "size_bucket": size_bucket,
        }

    # ── 3. 加载 weight_scores.json 获取 Top-2 权重 ──
    weight_scores_path = os.path.join(phase4_dir, "weight_scores.json")
    if not os.path.exists(weight_scores_path):
        print(f"[错误] weight_scores.json 不存在: {weight_scores_path}")
        print("请先运行 4_score_weights.py 生成评分结果。")
        return

    with open(weight_scores_path, "r", encoding="utf-8") as f:
        ws_data = json.load(f)

    scored_list = ws_data.get("weight_scores", [])
    if len(scored_list) < 2:
        print(f"[错误] weight_scores.json 中不足 2 个权重评分（共 {len(scored_list)} 个）")
        return

    # Top-1 和 Top-2
    top1 = scored_list[0]
    top2 = scored_list[1]
    wid1 = top1["weight_id"]
    wid2 = top2["weight_id"]
    label1 = f"CRS #1 ({top1['alpha']:.1f},{top1['beta']:.1f},{top1['gamma']:.1f})"
    label2 = f"CRS #2 ({top2['alpha']:.1f},{top2['beta']:.1f},{top2['gamma']:.1f})"

    print(f"\nTop-1 权重: {wid1}  {label1}  AvgRealPerf@5={top1.get('AvgRealPerf@5', 0):.6f}")
    print(f"Top-2 权重: {wid2}  {label2}  AvgRealPerf@5={top2.get('AvgRealPerf@5', 0):.6f}")

    # ── 4. 加载 Phase 2 推荐 ──
    print("\n加载 Phase 2 推荐数据...")
    weight_recs, _ = load_weight_recommendations(phase2_dir)

    # ── 5. 分组信息 ──
    task_map = {"classification": "分类", "regression": "回归"}
    size_map = {"small": "小(<1K)", "medium": "中(1K-10K)", "large": "大(≥10K)"}
    size_order = ["small", "medium", "large"]

    all_datasets = sorted(set(dataset_scores.keys()) & set(weight_recs.get(wid1, {}).keys()) & set(weight_recs.get(wid2, {}).keys()))
    print(f"共同数据集数: {len(all_datasets)}")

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

    # ── 6. 按数据集计算得分 ──
    # 准备基线算法列表
    baseline_names = sorted(baseline_scores.keys()) if baseline_scores else []

    # 收集每个数据集的详细分数
    per_dataset = []
    report_cols = ["数据集", "任务类型", "大小", f"{label1} Avg@1", f"{label1} Avg@3", f"{label1} Avg@5",
                   f"{label2} Avg@1", f"{label2} Avg@3", f"{label2} Avg@5"]
    for bl in baseline_names:
        report_cols.append(f"{bl}")
    report_cols.append("最佳基线")

    for ds in all_datasets:
        recs1 = weight_recs.get(wid1, {}).get(ds, [])
        recs2 = weight_recs.get(wid2, {}).get(ds, [])
        scores_map = dataset_scores.get(ds, {})
        info = dataset_info.get(ds, {"task_type": "", "size_bucket": ""})

        # CRS #1 scores
        v1 = [scores_map.get(c, 0.0) for c in recs1]
        crs1_at1 = v1[0] if v1 else 0.0
        crs1_at3 = float(np.mean(v1[:3])) if len(v1) >= 3 else float(np.mean(v1)) if v1 else 0.0
        crs1_at5 = float(np.mean(v1)) if v1 else 0.0

        # CRS #2 scores
        v2 = [scores_map.get(c, 0.0) for c in recs2]
        crs2_at1 = v2[0] if v2 else 0.0
        crs2_at3 = float(np.mean(v2[:3])) if len(v2) >= 3 else float(np.mean(v2)) if v2 else 0.0
        crs2_at5 = float(np.mean(v2)) if v2 else 0.0

        # 基线分数
        bl_scores_for_ds = {}
        best_bl_name = ""
        best_bl_score = -1.0
        for bl_name in baseline_names:
            bl_val = baseline_scores[bl_name].get(ds, None)
            if bl_val is not None:
                bl_scores_for_ds[bl_name] = bl_val
                if bl_val > best_bl_score:
                    best_bl_score = bl_val
                    best_bl_name = bl_name

        per_dataset.append({
            "dataset": ds,
            "task_type": info.get("task_type", ""),
            "size_bucket": info.get("size_bucket", ""),
            "crs1": {"Avg@1": crs1_at1, "Avg@3": crs1_at3, "Avg@5": crs1_at5},
            "crs2": {"Avg@1": crs2_at1, "Avg@3": crs2_at3, "Avg@5": crs2_at5},
            "baselines": bl_scores_for_ds,
            "best_baseline": best_bl_name,
            "best_baseline_score": best_bl_score,
        })

    # ── 7. 打印 ──
    TOTAL_WIDTH = 180

    print("\n" + "=" * TOTAL_WIDTH)
    print(f"  CRS Top-1 vs Top-2 权重 — 逐数据集对比 (归一化分数)")
    print("=" * TOTAL_WIDTH)

    # 7a. 逐数据集详细对比表
    header = f"  {'数据集':<40} {'类型':<6} {'大小':<10}"
    header += f" {label1+' Avg@5':<25} {label2+' Avg@5':<25} {'XGBoost':<12} {'RF':<12} {'最佳基线':<18}"
    print(header)
    print("  " + "-" * (TOTAL_WIDTH - 4))

    for pd in per_dataset:
        xgb = pd["baselines"].get("XGBoost", None)
        rf = pd["baselines"].get("RandomForest", None)
        xgb_str = f"{xgb:.4f}" if xgb is not None else "N/A"
        rf_str = f"{rf:.4f}" if rf is not None else "N/A"
        best_bl = pd["best_baseline"]
        best_bl_str = f"{best_bl}({pd['best_baseline_score']:.4f})" if best_bl else "N/A"

        line = f"  {pd['dataset']:<40} {pd['task_type']:<6.6} {pd['size_bucket']:<10}"
        line += f" {pd['crs1']['Avg@5']:<25.6f} {pd['crs2']['Avg@5']:<25.6f}"
        line += f" {xgb_str:<12} {rf_str:<12} {best_bl_str:<18}"
        print(line)

    # 7b. 跨数据集汇总
    print("\n" + "=" * TOTAL_WIDTH)
    print("  汇总统计 (Avg@5)")
    print("=" * TOTAL_WIDTH)

    def _avg_crs(wid, ds_list):
        vals = []
        for d in ds_list:
            recs = weight_recs.get(wid, {}).get(d, [])
            sm = dataset_scores.get(d, {})
            if recs:
                vals.append(float(np.mean([sm.get(c, 0.0) for c in recs])))
        return float(np.mean(vals)) if vals else 0

    def _avg_bl(bl_name, ds_list):
        vals = [baseline_scores[bl_name].get(d, 0.0) for d in ds_list if d in baseline_scores[bl_name]]
        return float(np.mean(vals)) if vals else 0

    # 构建汇总表头
    groups = [("全局", all_datasets)]
    for tt_key, tt_label in task_map.items():
        if ds_by_task[tt_key]:
            groups.append((f"{tt_label}({len(ds_by_task[tt_key])})", ds_by_task[tt_key]))
    for sz_key in size_order:
        if ds_by_size[sz_key]:
            groups.append((f"{size_map[sz_key]}({len(ds_by_size[sz_key])})", ds_by_size[sz_key]))

    summary_header = f"  {'方法':<30}"
    for g_name, _ in groups:
        summary_header += f"  {g_name:>14}"
    print(summary_header)
    print("  " + "-" * (TOTAL_WIDTH - 4))

    # CRS Top-1
    line = f"  {label1:<30}"
    for _, ds_list in groups:
        score = _avg_crs(wid1, ds_list)
        line += f"  {score:>14.6f}"
    print(line)

    # CRS Top-2
    line = f"  {label2:<30}"
    for _, ds_list in groups:
        score = _avg_crs(wid2, ds_list)
        line += f"  {score:>14.6f}"
    print(line)

    # 分隔线
    print("  " + "-" * (TOTAL_WIDTH - 4))

    # 基线
    for bl_name in baseline_names:
        line = f"  {bl_name:<30}"
        for _, ds_list in groups:
            score = _avg_bl(bl_name, ds_list)
            line += f"  {score:>14.6f}"
        print(line)

    # 7c. 胜出统计
    print("\n" + "=" * TOTAL_WIDTH)
    print("  胜出统计")
    print("=" * TOTAL_WIDTH)

    # CRS #1 vs CRS #2
    wins_w1_w2_1 = sum(1 for pd in per_dataset if pd["crs1"]["Avg@1"] > pd["crs2"]["Avg@1"])
    wins_w1_w2_3 = sum(1 for pd in per_dataset if pd["crs1"]["Avg@3"] > pd["crs2"]["Avg@3"])
    wins_w1_w2_5 = sum(1 for pd in per_dataset if pd["crs1"]["Avg@5"] > pd["crs2"]["Avg@5"])
    ties_5 = sum(1 for pd in per_dataset if abs(pd["crs1"]["Avg@5"] - pd["crs2"]["Avg@5"]) < 1e-10)

    n = len(per_dataset)
    print(f"  {label1} vs {label2}:")
    print(f"    Avg@1: {wins_w1_w2_1}/{n} ({wins_w1_w2_1/n*100:.1f}%)")
    print(f"    Avg@3: {wins_w1_w2_3}/{n} ({wins_w1_w2_3/n*100:.1f}%)")
    print(f"    Avg@5: {wins_w1_w2_5}/{n} ({wins_w1_w2_5/n*100:.1f}%)  (平局: {ties_5})")

    # CRS #1 vs 最佳基线
    if baseline_names:
        # 找全局平均最高的基线
        bl_global_avgs = {bl: _avg_bl(bl, all_datasets) for bl in baseline_names}
        best_bl_overall = max(bl_global_avgs, key=bl_global_avgs.get)
        best_bl_score = bl_global_avgs[best_bl_overall]
        print(f"\n  {label1} vs 最佳基线({best_bl_overall}: {best_bl_score:.4f}):")
        wins_vs_best = sum(1 for pd in per_dataset if pd["crs1"]["Avg@5"] > pd["best_baseline_score"])
        print(f"    Avg@5: {label1}胜 {wins_vs_best}/{n} ({wins_vs_best/n*100:.1f}%)")

        # 逐基线对比
        print(f"\n  {label1} vs 各基线 (Avg@5):")
        for bl_name in baseline_names:
            wins = sum(1 for pd in per_dataset if pd["crs1"]["Avg@5"] > pd["baselines"].get(bl_name, -1))
            bl_avg = _avg_bl(bl_name, all_datasets)
            crs1_avg = _avg_crs(wid1, all_datasets)
            delta = crs1_avg - bl_avg
            print(f"    vs {bl_name:<22}: 胜 {wins:>3}/{n} ({wins/n*100:5.1f}%)  "
                  f"CRS={crs1_avg:.4f} vs {bl_name}={bl_avg:.4f}  (Δ={delta:+.4f})")

    # ── 8. 保存结果 ──
    output = {
        "top1_weight": {"weight_id": wid1, "alpha": top1["alpha"], "beta": top1["beta"], "gamma": top1["gamma"],
                        "AvgRealPerf@5": top1.get("AvgRealPerf@5", 0)},
        "top2_weight": {"weight_id": wid2, "alpha": top2["alpha"], "beta": top2["beta"], "gamma": top2["gamma"],
                        "AvgRealPerf@5": top2.get("AvgRealPerf@5", 0)},
        "n_datasets": n,
        "per_dataset": [],
        "summary": {},
    }
    for pd in per_dataset:
        output["per_dataset"].append({
            "dataset": pd["dataset"],
            "task_type": pd["task_type"],
            "size_bucket": pd["size_bucket"],
            "crs1_avg5": pd["crs1"]["Avg@5"],
            "crs2_avg5": pd["crs2"]["Avg@5"],
            "baselines": pd["baselines"],
            "best_baseline": pd["best_baseline"],
            "best_baseline_score": pd["best_baseline_score"],
        })

    output_dir = phase4_dir
    output_file = os.path.join(output_dir, "top2_weight_comparison.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n详细结果已保存到: {output_file}")


if __name__ == "__main__":
    main()
