"""
churn_40701

这个脚本的目的，就是测试知识库的检索检索情况

这个检索结果：去重前: 1155, 去重后: 16
针对于去重的结果相差太大了，我需要进行验证，是否是代码出现问题。

因此我需要你测试下面几个数据集：


biomed_481
breast_45669
mfeat-karhunen_16
kc2_1063


用这个权重测试集：experiences/2.CRSHyperparameterOptimization/data/weight_groups.json
大概有两百多组权重。一一把对应的检索测试结果给我保存下来。每个都给我保存测试结果前top-k 给我保存前50条。便于后续我对比分析。
给我保存到：experiences/2.CRSHyperparameterOptimization/test_py/temp_datasets 目录中。我需要仔细分析，问题到底出现在什么地方。

小问题：每次运行代码都需要重新加载KB知识库，有没有什么办法让我只需要下载一次就行了，不要每次运行一次代码，就需要重新运行一次，十分浪费时间。

"""

"""
test_kb_crs.py — 知识库检索结果调试分析

测试 4 个指定数据集在所有 231 组权重下的 Top-50 检索结果，
保存详细数据用于分析 1155→16 去重差异的原因。

用法:
    python test_py/test_kb_crs.py

输出: test_py/temp_datasets/{dataset}_crs_test.json

小问题解决:
    KB 索引首次扫描后 pickle 缓存到 data/.kb_cache.pkl，
    后续运行直接从缓存加载（秒级），无需重新扫描知识库。
"""

import os
import sys
import math
import json
import time
import pickle
import heapq
import importlib
from collections import OrderedDict

import pandas as pd

# ── 路径设置 ──
TEST_PY_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(TEST_PY_DIR)
PROJECT_ROOT = os.path.abspath(os.path.join(EXP_DIR, "../.."))
for _p in [PROJECT_ROOT, EXP_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils import load_config, save_json, load_json, weight_name, get_dataset_series

# ── 从 2_crs_recommend.py 复用核心函数 ──
_crs_mod = importlib.import_module("2_crs_recommend")
build_kb_index = _crs_mod.build_kb_index
_extract_features = _crs_mod._extract_features
csv_name_to_kb_name = _crs_mod.csv_name_to_kb_name

# ── 常量 ──
TEST_DATASETS = [
    "biomed_481.csv",
    "breast_45669.csv",
    "kc2_1063.csv",
    "mfeat-karhunen_16.csv",
]
KB_CACHE_PATH = os.path.join(EXP_DIR, "data", ".kb_cache.pkl")
TOP_K = 50
OUTPUT_DIR = os.path.join(TEST_PY_DIR, "temp_datasets")


# ===================================================================
# KB 索引缓存（解决每次重新扫描问题）
# ===================================================================

def load_kb_with_cache():
    """
    加载 KB 索引，带 pickle 缓存。

    首次运行时调用 build_kb_index() 全库扫描并缓存到 .pkl 文件；
    后续运行直接加载缓存，跳过 KB 扫描。
    """
    if os.path.exists(KB_CACHE_PATH):
        print("[*] 从缓存加载 KB 索引...")
        t0 = time.time()
        with open(KB_CACHE_PATH, "rb") as f:
            result = pickle.load(f)
        print(f"    加载完成 ({time.time() - t0:.0f}s)")
        return result

    print("[*] 首次运行：正在扫描知识库（耗时较长，仅一次）...")
    from DATA.Storage.cash_storage import KnowledgeBaseStorage
    kb = KnowledgeBaseStorage()
    result = build_kb_index(kb)
    kb.close()

    os.makedirs(os.path.dirname(KB_CACHE_PATH), exist_ok=True)
    with open(KB_CACHE_PATH, "wb") as f:
        pickle.dump(result, f)
    print(f"    KB 索引已缓存至: {KB_CACHE_PATH}")
    return result


# ===================================================================
# CRS 计算（单测试集 × 所有权重 → Top-K）
# ===================================================================

def compute_crs_for_test_dataset(
    file_name, task_type, target_col,
    dataset_features, records_by_ds, algo_types_list,
    weights, top_k, config
):
    """
    对单个测试集计算所有 weight 组合下的 CRS Top-K 结果。

    Returns
    -------
    dict or None
        包含完整 weights 结果 + 汇总分析的字典。
    """
    source_dir = config["datasets"]["source_dir"]
    kb_name = csv_name_to_kb_name(file_name)
    s_sim_factor = config.get("crs", {}).get("s_sim_denom_factor", 0.1)

    # ── 1. 加载 CSV + 提取元特征 ──
    csv_path = os.path.join(source_dir, file_name)
    if not os.path.exists(csv_path):
        print(f"    [✗] CSV 不存在: {csv_path}")
        return None

    print(f"    提取元特征...")
    t0 = time.time()
    target_features = _extract_features(csv_path, task_type, target_col)
    if target_features is None:
        print(f"    [✗] 特征提取失败")
        return None
    print(f"    特征提取完成 ({time.time() - t0:.0f}s)  "
          f"{len(target_features)} 维")

    # ── 2. 计算到每个 KB 数据集的欧氏距离 ──
    dataset_distance = {}
    max_dist = 0.0

    for ds_name, ds_feat in dataset_features.items():
        if ds_name == kb_name:
            continue
        common_keys = set(target_features.keys()) & set(ds_feat.keys())
        if not common_keys:
            continue

        sq_sum = 0.0
        for k in common_keys:
            v1 = target_features[k]
            v2 = ds_feat[k]
            if v1 is None or (isinstance(v1, float) and math.isnan(v1)):
                v1 = 0.0
            if v2 is None or (isinstance(v2, float) and math.isnan(v2)):
                v2 = 0.0
            sq_sum += (float(v1) - float(v2)) ** 2

        dist = math.sqrt(sq_sum)
        dataset_distance[ds_name] = dist
        if dist > max_dist:
            max_dist = dist

    s_sim_denom = max(max_dist * s_sim_factor, 1e-10)

    # s_sim 分布统计
    all_s_sim = []
    distinct_ds_count = 0
    for ds_name in dataset_distance:
        s_sim_val = math.exp(-dataset_distance[ds_name] / s_sim_denom)
        all_s_sim.append(s_sim_val)
        distinct_ds_count += 1

    s_sim_stats = {}
    if all_s_sim:
        s_sim_stats = {
            "min": round(min(all_s_sim), 6),
            "max": round(max(all_s_sim), 6),
            "mean": round(sum(all_s_sim) / len(all_s_sim), 6),
            "median": round(sorted(all_s_sim)[len(all_s_sim) // 2], 6),
            "distinct_kb_datasets": distinct_ds_count,
        }

    print(f"    s_sim 范围: [{s_sim_stats.get('min', 'N/A')}, "
          f"{s_sim_stats.get('max', 'N/A')}], "
          f"mean={s_sim_stats.get('mean', 'N/A')}, "
          f"denom={s_sim_denom:.4f}")

    # ── 3. CRS 计算（堆维护 Top-K）──
    n_weights = len(weights)
    heaps = [[] for _ in range(n_weights)]

    t0 = time.time()
    n_scanned = 0

    for ds_name, ds_recs in records_by_ds.items():
        if ds_name == kb_name:
            continue
        if ds_name not in dataset_distance:
            continue

        s_sim = math.exp(-dataset_distance[ds_name] / s_sim_denom)
        ids = ds_recs["ids"]
        norms = ds_recs["norms"]
        ranks = ds_recs["ranks"]
        algos = ds_recs["algos"]
        n_recs = len(ids)

        for j in range(n_recs):
            s_norm = norms[j]
            s_rank = ranks[j]
            algo_idx = algos[j]
            rid = ids[j]

            for wi, w in enumerate(weights):
                crs = w["alpha"] * s_sim + w["beta"] * s_norm + w["gamma"] * s_rank
                entry = (crs, rid, ds_name, s_sim, s_norm, s_rank, algo_idx)

                if len(heaps[wi]) < top_k:
                    heapq.heappush(heaps[wi], entry)
                elif crs > heaps[wi][0][0]:
                    heapq.heapreplace(heaps[wi], entry)

            n_scanned += 1

    crs_time = time.time() - t0
    print(f"    CRS 计算: {crs_time:.0f}s "
          f"(处理 {n_scanned:,} 条记录 × {n_weights} 组权重)")

    # ── 4. 整理输出 ──
    weight_step = config["crs_weights"]["beta"]["step"]
    weight_results = OrderedDict()
    unique_config_ids = set()

    for wi, w in enumerate(weights):
        wid = weight_name(w["alpha"], w["beta"], w["gamma"], weight_step)
        top_items = sorted(heaps[wi], key=lambda x: x[0], reverse=True)

        top_list = []
        source_count = {}
        for item in top_items:
            if len(top_list) >= top_k:
                break
            crs_val, rid, ds_name, s_sim_v, s_norm_v, s_rank_v, algo_idx = item
            # 同源约束：每个源数据集最多 2 个配置入选 Top-K
            cnt = source_count.get(ds_name, 0)
            if cnt >= 2:
                continue
            source_count[ds_name] = cnt + 1
            rank_in_list = len(top_list) + 1
            top_list.append({
                "config_id": rid,
                "dataset_name": ds_name,
                "algorithm_type": algo_types_list[algo_idx],
                "crs_score": round(crs_val, 6),
                "s_sim": round(s_sim_v, 6),
                "s_norm": round(s_norm_v, 6),
                "s_rank": round(s_rank_v, 6),
                "rank": rank_in_list,
            })
            unique_config_ids.add(rid)

        weight_results[wid] = {
            "alpha": w["alpha"],
            "beta": w["beta"],
            "gamma": w["gamma"],
            "top_50": top_list,
        }

    # ── 5. 去重分析 ──
    total_slots = n_weights * top_k
    unique_count = len(unique_config_ids)

    # 统计每对算法 × ds 的出现频次
    algo_ds_counter = {}
    for wid, wres in weight_results.items():
        for entry in wres["top_50"]:
            key = (entry["algorithm_type"], entry["dataset_name"])
            algo_ds_counter[key] = algo_ds_counter.get(key, 0) + 1

    top_combos = sorted(algo_ds_counter.items(),
                        key=lambda x: x[1], reverse=True)[:20]

    # 统计不同 α 取值族的去重情况
    alpha_groups = {}
    for wi, w in enumerate(weights):
        a = w["alpha"]
        if a not in alpha_groups:
            alpha_groups[a] = {"count": 0, "ids": set()}
        alpha_groups[a]["count"] += 1
        top_items = sorted(heaps[wi], key=lambda x: x[0], reverse=True)
        for item in top_items:
            alpha_groups[a]["ids"].add(item[1])

    alpha_analysis = {}
    for a_val, ag in sorted(alpha_groups.items()):
        alpha_analysis[f"α={a_val}"] = {
            "n_weight_groups": ag["count"],
            "unique_configs": len(ag["ids"]),
        }

    print(f"    去重前: {total_slots}, 去重后: {unique_count}")
    print(f"    α=0.0 族: {alpha_analysis.get('α=0.0', {}).get('unique_configs', '?')} 个唯一配置")

    return {
        "file_name": file_name,
        "task_type": task_type,
        "config": {
            "s_sim_denom_factor": s_sim_factor,
            "s_sim_denom": round(s_sim_denom, 4),
            "top_k": top_k,
            "n_weights": n_weights,
        },
        "s_sim_statistics": s_sim_stats,
        "weights": weight_results,
        "summary": {
            "total_weight_groups": n_weights,
            "top_k_per_weight": top_k,
            "total_slots": total_slots,
            "unique_configs_after_dedup": unique_count,
            "dedup_ratio": round(unique_count / total_slots, 4) if total_slots else 0,
        },
        "alpha_group_analysis": alpha_analysis,
        "top_algorithm_dataset_combos": [
            {
                "algorithm": combo[0][0],
                "dataset": combo[0][1],
                "appearances": combo[1],
            }
            for combo in top_combos
        ],
    }


# ===================================================================
# 主流程
# ===================================================================

def main():
    config = load_config()

    # ── 1. 加载 KB ──
    print("=" * 60)
    print("  加载知识库索引...")
    print("=" * 60)
    dataset_features, records_by_ds, algo_types_list, total_records = load_kb_with_cache()
    print(f"  KB: {total_records:,} 条, {len(dataset_features)} 数据集, "
          f"{len(algo_types_list)} 算法类型")

    # ── 2. 加载权重 ──
    weights = load_json(config["paths"]["weight_groups"])
    print(f"  权重组合: {len(weights)} 组")
    print(f"  Top-K: {TOP_K}")
    print(f"  输出目录: {OUTPUT_DIR}")

    # ── 3. 加载测试集信息 ──
    test_data = load_json(config["paths"]["test_sets"])
    test_sets = {ts["file_name"]: ts for ts in test_data["test_sets"]}

    # ── 4. 处理每个目标数据集 ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for test_file in TEST_DATASETS:
        if test_file not in test_sets:
            print(f"\n[✗] {test_file} 不在测试集列表中")
            continue

        ts = test_sets[test_file]

        # 检查是否已有结果（跳过已完成）
        out_name = test_file.replace(".csv", "_crs_test.json")
        out_path = os.path.join(OUTPUT_DIR, out_name)
        if os.path.exists(out_path):
            print(f"\n[SKIP] {test_file} (结果已存在: {out_path})")
            with open(out_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            s = existing.get("summary", {})
            print(f"       之前结果: 去重前 {s.get('total_slots', '?')} → "
                  f"去重后 {s.get('unique_configs_after_dedup', '?')}")
            continue

        print(f"\n{'=' * 60}")
        print(f"  [{TEST_DATASETS.index(test_file) + 1}/{len(TEST_DATASETS)}] "
              f"{test_file}")
        print(f"  task_type={ts['task_type']}, "
              f"target_col={ts.get('target_col', '?')}, "
              f"samples={ts.get('n_samples', '?')}")
        print(f"{'=' * 60}")

        result = compute_crs_for_test_dataset(
            test_file, ts["task_type"], ts.get("target_col"),
            dataset_features, records_by_ds, algo_types_list,
            weights, TOP_K, config,
        )

        if result is None:
            continue

        save_json(result, out_path)
        s = result["summary"]
        print(f"  [✓] 保存: {out_path}")
        print(f"  去重前: {s['total_slots']}, 去重后: {s['unique_configs_after_dedup']}")

    print(f"\n{'=' * 60}")
    print(f"  全部完成！结果保存在: {OUTPUT_DIR}")
    print(f"  提示: 删除 {KB_CACHE_PATH} 可强制重新扫描 KB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
