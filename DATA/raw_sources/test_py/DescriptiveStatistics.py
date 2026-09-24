"""
描述性统计：分析各数据源中性能得分的分布情况。
重点：
1. 每个数据集使用的指标、得分取值范围
2. 取值不在 [0,1] 之间的数据集个数
3. 得分取值区间分布（数据集在各区间内的占比）

数据集：
DATA/raw_sources/1AutoSklearn_Processed.json
DATA/raw_sources/1ExploringOne_Processed.json
DATA/raw_sources/1hpobench_Processed.json
DATA/raw_sources/1PMLB_Processed.json
DATA/raw_sources/1TabRepo_Processed.json
DATA/raw_sources/1WHY_Processed.json
"""
import json
import os
import sys
import time
import math
from collections import defaultdict

import numpy as np

HAS_NUMPY = True

# ===================================================================
# 配置
# ===================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DATA_DIR = os.path.join(PROJECT_ROOT, "DATA", "raw_sources")

SOURCE_FILES = [
    "1AutoSklearn_Processed.json",
    "1ExploringOne_Processed.json",
    "1PMLB_Processed.json",
    "1hpobench_Processed.json",
    "1TabRepo_Processed.json",
    "1WHY_Processed.json",
]

# ===================================================================
# 辅助函数
# ===================================================================
def percentile(arr, p):
    if not arr:
        return 0
    s = sorted(arr)
    k = (len(s) - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[int(f)] * (c - k) + s[int(c)] * (k - f)


def range_label(lo, hi):
    """给一个得分区间打标签：判断其取值是否完全在 [0,1] 内。"""
    if lo is None or hi is None:
        return "无得分"
    if lo >= 0 and hi <= 1:
        return "完全在 [0,1]"
    if lo >= 0 and hi > 1 and hi <= 10:
        return "部分 >1 (小幅度)"
    if lo >= 0 and hi > 10:
        return "部分 >1 (大幅度)"
    if lo < 0 and hi >= 0:
        return "跨越 0 (部分负值)"
    if lo < 0 and hi < 0:
        return "完全负值"
    return "其他"


# ===================================================================
# 核心统计
# ===================================================================
def analyze_file(filepath, label):
    if not os.path.exists(filepath):
        print(f"\n  [!] 文件不存在: {filepath}")
        return

    t_start = time.time()
    print(f"\n{'=' * 70}")
    print(f"  数据源: {label}")
    print(f"{'=' * 70}")

    with open(filepath, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"  总记录数: {len(records)} | 加载耗时: {time.time()-t_start:.1f}s")
    if not records:
        return

    # ---- 分组 ----
    groups = defaultdict(list)
    all_metrics = set()
    for rec in records:
        ds_id = rec.get("dataset_id") or rec.get("dataset_name", "UNKNOWN")
        groups[ds_id].append(rec)
        if rec.get("metric"):
            all_metrics.add(str(rec["metric"]).lower())

    n_datasets = len(groups)
    print(f"  数据集数: {n_datasets}")
    print(f"  涉及指标: {sorted(all_metrics)}")

    # ---- 逐数据集收集信息 ----
    # dataset_stats: {ds_name: {metric, n_configs, score_min, score_max, score_mean, nps_min, nps_max, rs_min, rs_max}}
    dataset_stats = {}
    for ds_id, items in groups.items():
        n = len(items)
        metrics = set()
        scores = []
        nps_list = []
        rs_list = []

        for item in items:
            if item.get("metric"):
                metrics.add(str(item["metric"]).lower())
            score = item.get("performance_score")
            if score is not None:
                try:
                    scores.append(float(score))
                except (ValueError, TypeError):
                    pass
            nps = item.get("NormalizedPerformanceScore")
            rs = item.get("RankScore")
            if nps is not None:
                nps_list.append(float(nps))
            if rs is not None:
                rs_list.append(float(rs))

        dataset_stats[ds_id] = {
            "metric": ", ".join(sorted(metrics)),
            "n_configs": n,
            "score_min": min(scores) if scores else None,
            "score_max": max(scores) if scores else None,
            "score_mean": np.mean(scores) if scores and HAS_NUMPY else (sum(scores)/len(scores) if scores else None),
            "nps_min": min(nps_list) if nps_list else None,
            "nps_max": max(nps_list) if nps_list else None,
            "rs_min": min(rs_list) if rs_list else None,
            "rs_max": max(rs_list) if rs_list else None,
            "has_out_of_01": (min(scores) < 0 or max(scores) > 1) if scores else False,
            "range_type": range_label(min(scores) if scores else None, max(scores) if scores else None),
        }

    # ================================================================
    # 输出 1: 不在 [0,1] 范围内的数据集
    # ================================================================
    out_of_01 = [(ds_id, info) for ds_id, info in dataset_stats.items() if info["has_out_of_01"]]
    print(f"\n  ┌─ 取值不在 [0,1] 的数据集: {len(out_of_01)}/{n_datasets} ─────────────────────┐")
    if out_of_01:
        out_of_01_sorted = sorted(out_of_01, key=lambda x: x[1]["score_min"])
        for ds_id, info in out_of_01_sorted:
            score_range = f"[{info['score_min']:.6g}, {info['score_max']:.6g}]"
            print(f"  │ {ds_id[:50]:50s} {info['metric']:15s} {score_range:>30s} │")
    else:
        print(f"  │ (无)                                                            │")
    print(f"  └{'─'*68}┘")

    # ================================================================
    # 输出 2: 数据集取值区间分布
    # ================================================================
    range_counts = defaultdict(int)
    for info in dataset_stats.values():
        range_counts[info["range_type"]] += 1

    print(f"\n  ┌─ 数据集得分取值区间分布 ─────────────────────────────────────┐")
    # 按优先级顺序显示
    for rtype in ["完全负值", "跨越 0 (部分负值)", "部分 >1 (大幅度)", "部分 >1 (小幅度)", "完全在 [0,1]", "其他", "无得分"]:
        cnt = range_counts.get(rtype, 0)
        if cnt > 0:
            bar = "█" * max(1, int(cnt / n_datasets * 80))
            print(f"  │ {rtype:24s}: {cnt:4d} / {n_datasets} ({cnt/n_datasets*100:5.1f}%) {bar} │")
    print(f"  └{'─'*68}┘")

    # ================================================================
    # 输出 3: 数据集配置数分布
    # ================================================================
    config_counts = [info["n_configs"] for info in dataset_stats.values()]
    n_single = sum(1 for c in config_counts if c == 1)
    print(f"\n  ┌─ 数据集配置数分布 ──────────────────────────────────────────┐")
    print(f"  │ 单配置: {n_single:4d} / {n_datasets} ({n_single/n_datasets*100:.1f}%)                         │")
    print(f"  │ 多配置: {n_datasets - n_single:4d} / {n_datasets} ({(n_datasets-n_single)/n_datasets*100:.1f}%)                         │")
    if config_counts:
        c_arr = sorted(config_counts)
        print(f"  │ 范围: {c_arr[0]} ~ {c_arr[-1]}  中位数: {percentile(config_counts, 50):.0f}  均值: {np.mean(config_counts):.1f} │")
        # 配置数区间分布
        for lo, hi, lbl in [(1, 1, "=1"), (2, 5, "2~5"), (6, 20, "6~20"), (21, 100, "21~100"), (101, 99999, ">100")]:
            cnt = sum(1 for c in config_counts if lo <= c <= hi)
            bar = "█" * max(1, int(cnt / n_datasets * 80))
            print(f"  │ 配置数 {lbl:6s}: {cnt:4d} / {n_datasets} ({cnt/n_datasets*100:5.1f}%) {bar} │")
    print(f"  └{'─'*68}┘")

    # ================================================================
    # 输出 4: NormalizedPerformanceScore 分布
    # ================================================================
    all_nps = []
    for info in dataset_stats.values():
        if info["nps_min"] is not None:
            all_nps.append(info["nps_min"])
            all_nps.append(info["nps_max"])
    if all_nps:
        nps_arr = sorted(all_nps)
        n_1 = sum(1 for v in nps_arr if v >= 1.0)
        n_0 = sum(1 for v in nps_arr if v <= 0.0)
        n_mid = sum(1 for v in nps_arr if 0.0 < v < 1.0)
        print(f"\n  ┌─ NormalizedPerformanceScore (按数据集粒度的 min/max 聚合) ──┐")
        print(f"  │ 范围: [{nps_arr[0]:.4f}, {nps_arr[-1]:.4f}]                                  │")
        print(f"  │ 中位数: {percentile(nps_arr, 50):.4f}                                        │")
        print(f"  │ =0.0: {n_0:5d} ({n_0/len(nps_arr)*100:5.1f}%)                                  │")
        print(f"  │ =1.0: {n_1:5d} ({n_1/len(nps_arr)*100:5.1f}%)                                  │")
        print(f"  │ 0< <1: {n_mid:5d} ({n_mid/len(nps_arr)*100:5.1f}%)                                  │")
        print(f"  └{'─'*68}┘")

    # ================================================================
    # 输出 5: RankScore 分布
    # ================================================================
    all_rs = []
    for info in dataset_stats.values():
        if info["rs_min"] is not None:
            all_rs.append(info["rs_min"])
            all_rs.append(info["rs_max"])
    if all_rs:
        rs_arr = sorted(all_rs)
        n_1 = sum(1 for v in rs_arr if v >= 1.0)
        print(f"\n  ┌─ RankScore (按数据集粒度的 min/max 聚合) ──────────────────┐")
        print(f"  │ 范围: [{rs_arr[0]:.4f}, {rs_arr[-1]:.4f}]                                  │")
        print(f"  │ 中位数: {percentile(rs_arr, 50):.4f}                                        │")
        print(f"  │ =1.0: {n_1:5d} ({n_1/len(rs_arr)*100:5.1f}%)                                  │")
        print(f"  └{'─'*68}┘")

    # ================================================================
    # 输出 6: 数据集指标类型统计
    # ================================================================
    metric_ds_count = defaultdict(int)
    for info in dataset_stats.values():
        metric_ds_count[info["metric"]] += 1
    print(f"\n  ┌─ 指标类型分布 ──────────────────────────────────────────────┐")
    for metric, cnt in sorted(metric_ds_count.items(), key=lambda x: -x[1]):
        bar = "█" * max(1, int(cnt / n_datasets * 80))
        print(f"  │ {metric:15s}: {cnt:4d} / {n_datasets} ({cnt/n_datasets*100:5.1f}%) {bar} │")
    print(f"  └{'─'*68}┘")

    # ================================================================
    # 输出 7: 同一配置是否有多个评分（同一算法+超参，不同指标）
    # ================================================================
    # 按 (dataset_id, algorithm, 超参序列化) 分组，检查指标数
    config_groups = defaultdict(set)
    for rec in records:
        ds_id = rec.get("dataset_id") or rec.get("dataset_name", "UNKNOWN")
        algo = rec.get("algorithm", "")
        hp_str = str(sorted(rec.get("configuration", {}).items()))
        metric = str(rec.get("metric", "")).lower()
        config_groups[(ds_id, algo, hp_str)].add(metric)

    multi_metric_groups = {k: v for k, v in config_groups.items() if len(v) > 1}
    multi_metric_ds = set(k[0] for k in multi_metric_groups)

    print(f"\n  ┌─ 同一配置多指标检查 ───────────────────────────────────────┐")
    print(f"  │ 总配置组数: {len(config_groups):>8d}                                    │")
    print(f"  │ 多指标配置组: {len(multi_metric_groups):>6d}                                    │")
    print(f"  │ 涉及数据集: {len(multi_metric_ds):>8d}                                    │")
    if multi_metric_groups:
        print(f"  │{'─'*66}│")
        for (ds_id, algo, _), metrics in sorted(multi_metric_groups.items(),
                                                  key=lambda x: -len(x[1]))[:10]:
            print(f"  │ {ds_id[:45]:45s} {algo[:20]:20s} 指标={sorted(metrics)} │")
        if len(multi_metric_groups) > 10:
            print(f"  │ ... 还有 {len(multi_metric_groups) - 10} 组                                       │")
    else:
        print(f"  │ (无)                                                          │")
    print(f"  └{'─'*68}┘")

    total_t = time.time() - t_start
    print(f"\n  处理耗时: {total_t:.1f}s")


# ===================================================================
# 主流程
# ===================================================================
def main():
    total_start = time.time()
    for fname in SOURCE_FILES:
        filepath = os.path.join(DATA_DIR, fname)
        label = fname.replace("_Processed.json", "")
        analyze_file(filepath, label)

    print(f"\n{'=' * 70}")
    print(f"  全部完成！总耗时: {time.time()-total_start:.1f}s")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
