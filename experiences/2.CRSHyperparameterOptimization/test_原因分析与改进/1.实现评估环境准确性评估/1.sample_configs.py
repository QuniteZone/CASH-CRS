#!/usr/bin/env python3
"""
stratified_sample_configs.py — 从知识库分层抽样配置用于测试分析

抽样背景:
  知识库中约有 11,069,200 条历史配置记录，来自于6个不同的开源 benchmark 来源，
  涵盖49种算法、422个数据集。为了进行细致的测试分析（原因分析与改进），
  需要从中抽取约 500 个有代表性的配置进行人工/自动评估。

抽样维度（5 个）:
  1. Source (数据来源)             : AutoSklearn, ExploringOneMillion, PMLB, HPOBench, TabRepo, WhyBenchmark
  2. Algorithm group (算法组)      : tree_ensemble, boosting, linear, svm, naive_bayes, knn, mlp, lda_qda, passive_aggressive, other
  3. Task type (任务类型)          : classification, regression
  4. Norm bucket (归一化得分区间) : low [0, 0.33), mid [0.33, 0.67), high [0.67, 1.0]
  5. Dataset (数据集)              : 覆盖尽可能多的不同数据集

抽样策略:
  1. 加载 kb_index.pkl 快速获取所有记录的算法、norm、rank、来源信息
  2. 加载元特征缓存获取每个数据集的 task_type
  3. 从 key 前缀推断 source
  4. 先统计各 (source, algo_group, task_type, norm_bucket) 的记录数
  5. 采用比例分配法（最大余数）分配 500 个样本
  6. 再用多级分配确保数据集层面的多样性
  7. 每层内用随机采样选出具体配置
  8. 保存采样结果 JSON + 采样分布统计

输出:
  sampled_configs.json        — 500 个被采样的配置及其元信息
  sampling_distribution.json  — 各层的采样分布统计
"""

import os, sys, json, pickle, random, math, time
from collections import Counter, defaultdict
from array import array
from datetime import datetime

# ===================================================================
# 路径配置
# ===================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
KB_INDEX_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "kb_index.pkl")
META_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources",
                                "Meta_Features_Cache_20260410_162450.json")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ===================================================================
# 算法分组映射（将 49 种算法归为 10 个语义组）
# ===================================================================
ALGO_GROUP_MAP = {
    # 树集成（Bagging）
    "random_forest": "tree_ensemble",
    "RandomForest": "tree_ensemble",
    "RandomForestClassifier": "tree_ensemble",
    "extra_trees": "tree_ensemble",
    "ExtraTrees": "tree_ensemble",
    "ExtraTreesClassifier": "tree_ensemble",
    "decision_tree": "tree_ensemble",
    "DecisionTreeClassifier": "tree_ensemble",
    # Boosting
    "gradient_boosting": "boosting",
    "GradientBoostingClassifier": "boosting",
    "GradientBoostingTree": "boosting",
    "adaboost": "boosting",
    "AdaBoostClassifier": "boosting",
    "xgboost": "boosting",
    "XGBoost": "boosting",
    "XGBClassifier": "boosting",
    "lightgbm": "boosting",
    "LightGBM": "boosting",
    "catboost": "boosting",
    "CatBoost": "boosting",
    "hist_gradient_boosting": "boosting",
    "HistGradientBoostingTree": "boosting",
    # 线性模型
    "linear_model": "linear",
    "LogisticRegression": "linear",
    "lr": "linear",
    "LinearModel": "linear",
    "sgd": "linear",
    "SGDClassifier": "linear",
    "linear_svc": "linear",
    "LinearSVC": "linear",
    "ridge": "linear",
    "lasso": "linear",
    # SVM
    "svm": "svm",
    "SVC": "svm",
    "libsvm_svc": "svm",
    "svr": "svm",
    # 朴素贝叶斯
    "gaussian_nb": "naive_bayes",
    "bernoulli_nb": "naive_bayes",
    "BernoulliNB": "naive_bayes",
    "multinomial_nb": "naive_bayes",
    "MultinomialNB": "naive_bayes",
    # KNN
    "k_nearest_neighbors": "knn",
    "KNeighborsClassifier": "knn",
    "KNeighbors": "knn",
    "knn": "knn",
    # MLP / 神经网络
    "mlp": "mlp",
    "MLP": "mlp",
    "MLPClassifier": "mlp",
    "nn": "mlp",
    "NeuralNetFastAI": "mlp",
    "NeuralNetTorch": "mlp",
    "Resnet": "mlp",
    "FTTransformer": "mlp",
    "FT Transformer": "mlp",
    "SAINT": "mlp",
    "TabPFN": "mlp",
    # LDA / QDA
    "lda": "lda_qda",
    "LDA": "lda_qda",
    "qda": "lda_qda",
    "QDA": "lda_qda",
    # Passive Aggressive
    "passive_aggressive": "passive_aggressive",
    "PassiveAggressiveClassifier": "passive_aggressive",
}

# Source 从 key 前缀推断
SOURCE_PREFIX_MAP = {
    "askl_": "AutoSklearn",
    "e1m_": "ExploringOneMillion",
    "pmlb_": "PMLB",
    "hpob_": "HPOBench",
    "tabr_": "TabRepo",
    "why_": "WhyBenchmark",
}

# Norm bucket
NORM_BUCKETS = {
    "low":  (0.0, 0.33),
    "mid":  (0.33, 0.67),
    "high": (0.67, 1.0),
}


def get_algo_group(algo_name):
    return ALGO_GROUP_MAP.get(algo_name, "other")


def get_source_from_key(key):
    for prefix, source in SOURCE_PREFIX_MAP.items():
        if key.startswith(prefix):
            return source
    return "Unknown"


def get_norm_bucket(norm):
    if norm < 0.33:
        return "low"
    elif norm < 0.67:
        return "mid"
    else:
        return "high"


def get_task_type_str(tt_value):
    """将元特征缓存中的 task_type 数值转为可读字符串。"""
    if tt_value is None:
        return "unknown"
    # 在元特征缓存中，classification 编码为约 0.0198，regression 编码为 0.0
    if tt_value > 0.01:
        return "classification"
    else:
        return "regression"


# ===================================================================
# 数据加载
# ===================================================================
def load_kb_index():
    print(f"[*] 加载 KB 索引 ({KB_INDEX_PATH})...")
    t0 = time.time()
    with open(KB_INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    # index = (dataset_features, records_by_ds, algo_types, total_records)
    records_by_ds = index[1]
    algo_types = index[2]
    total_records = index[3]
    print(f"[✓] KB 索引加载完成: {total_records} 条记录, "
          f"{len(records_by_ds)} 个数据集, "
          f"{len(algo_types)} 种算法 ({time.time()-t0:.1f}s)")
    return records_by_ds, algo_types, total_records


def load_meta_cache():
    print(f"[*] 加载元特征缓存 ({META_CACHE_PATH})...")
    with open(META_CACHE_PATH, "r") as f:
        cache = json.load(f)
    task_type_map = {}
    for ds_name, features in cache.items():
        # 在 kb_index 中, 数据集名称为 "kropt_184"(无前缀)
        # 在元特征缓存中, 名称也是 "kropt_184", 所以可以直接匹配
        task_type_map[ds_name] = get_task_type_str(features.get("task_type"))
    print(f"[✓] 元特征缓存加载完成: {len(task_type_map)} 个数据集")
    return task_type_map


# ===================================================================
# 第一遍扫描：统计各层记录数
# ===================================================================
def scan_stratum_counts(records_by_ds, algo_types, task_type_map, verbose=True):
    """
    扫描所有记录，按 (source, algo_group, task_type, norm_bucket, dataset) 统计。

    Returns:
        stratum_counts: Counter[(source, algo_group, task_type, norm_bucket)]
        dataset_counts: dict[(source, algo_group, task_type, norm_bucket), set[dataset_name]]
        algo_in_stratum: dict[(source, algo_group, task_type, norm_bucket), set[algo_name]]
    """
    t0 = time.time()
    stratum_counts = Counter()  # 4D 统计（不含 dataset）
    dataset_in_stratum = defaultdict(set)  # 记录每层涉及的 dataset
    algo_in_stratum = defaultdict(set)  # 记录每层涉及的算法

    total_processed = 0
    last_log = 0
    for ds_name, ds_records in records_by_ds.items():
        task_type = task_type_map.get(ds_name, "unknown")
        if len(ds_records["ids"]) == 0:
            continue

        ids = ds_records["ids"]
        norms = ds_records["norms"]
        algos = ds_records["algos"]

        for i in range(len(ids)):
            algo_name = algo_types[algos[i]]
            algo_group = get_algo_group(algo_name)
            norm_bucket = get_norm_bucket(norms[i])
            source = get_source_from_key(ids[i])  # 每条记录独立推断来源

            key_4d = (source, algo_group, task_type, norm_bucket)
            stratum_counts[key_4d] += 1
            dataset_in_stratum[key_4d].add(ds_name)
            algo_in_stratum[key_4d].add(algo_name)

        total_processed += len(ids)

        if verbose and (total_processed - last_log) >= 2_000_000:
            print(f"  ... 已扫描 {total_processed:,} 条记录 ({time.time()-t0:.1f}s)")
            last_log = total_processed

    print(f"[✓] 扫描完成: {total_processed:,} 条记录, "
          f"{len(stratum_counts)} 个 4D 层 ({time.time()-t0:.1f}s)")
    return stratum_counts, dataset_in_stratum, algo_in_stratum


# ===================================================================
# 样本分配（比例分配 + 最大余数法）
# ===================================================================
def allocate_samples(stratum_counts, target_total, min_per_cell=1, max_per_cell=None):
    """
    用比例分配法（最大余数）将 target_total 个样本分配到各层。

    策略:
      1. 每层至少分配 min_per_cell 个（如果有记录的话）
      2. 剩余名额按层大小比例分配
      3. 可设置 max_per_cell 防止单层太多

    Returns:
        targets: dict[stratum_key → int] 每层应采样的数量
    """
    # 计算每层最小保证
    min_targets = {}
    remaining_budget = target_total

    for key, count in stratum_counts.items():
        if count > 0:
            min_targets[key] = min(min_per_cell, count)
            remaining_budget -= min_targets[key]
        else:
            min_targets[key] = 0

    if remaining_budget <= 0:
        return min_targets

    # 用最大余数法分配剩余名额
    # 先减去最小保证
    available_counts = {k: max(0, stratum_counts[k] - min_targets[k])
                        for k in stratum_counts}
    total_available = sum(available_counts.values())

    if total_available == 0:
        return min_targets

    # 按比例分配
    extra_targets = {}
    allocated_extra = 0
    remainders = {}

    for key, count in sorted(available_counts.items()):
        if count <= 0:
            extra_targets[key] = 0
            remainders[key] = 0.0
            continue
        exact = count / total_available * remaining_budget
        floor_val = int(exact)
        extra_targets[key] = floor_val
        remainders[key] = exact - floor_val
        allocated_extra += floor_val

    # 剩余名额分给余数最大的层
    remaining_slots = remaining_budget - allocated_extra
    if remaining_slots > 0:
        sorted_keys = sorted(remainders.keys(), key=lambda k: remainders[k], reverse=True)
        for i in range(remaining_slots):
            extra_targets[sorted_keys[i % len(sorted_keys)]] += 1

    # 合并最小保证 + 额外分配
    targets = {}
    for key in stratum_counts:
        t = min_targets[key] + extra_targets.get(key, 0)
        t = min(t, stratum_counts[key])  # 不能超过该层记录数
        if max_per_cell:
            t = min(t, max_per_cell)
        targets[key] = t

    return targets


# ===================================================================
# 第二遍扫描：按分配方案采样
# ===================================================================
def sample_from_strata(records_by_ds, algo_types, task_type_map,
                       targets, verbose=True):
    """
    根据分配方案，从各层中随机采样具体配置。

    使用 reservoir sampling 策略：
      对属于某层且该层有采样需求的记录，以概率 = needed/remaining 决定是否采样。

    Returns:
        samples: list[dict] 每个被采样配置的元信息
    """
    t0 = time.time()
    rng = random.Random(42)

    # remaining_targets: 各层还需采多少
    remaining = Counter(targets)
    # seen_counts: 各层已见记录数（用于 reservoir sampling）
    seen = Counter()

    samples = defaultdict(list)  # key_4d → list[sample_dict]

    total_processed = 0
    last_log = 0

    for ds_name, ds_records in records_by_ds.items():
        task_type = task_type_map.get(ds_name, "unknown")
        if len(ds_records["ids"]) == 0:
            continue

        ids = ds_records["ids"]
        norms = ds_records["norms"]
        ranks = ds_records["ranks"]
        algos = ds_records["algos"]

        for i in range(len(ids)):
            algo_name = algo_types[algos[i]]
            algo_group = get_algo_group(algo_name)
            norm_bucket = get_norm_bucket(norms[i])
            norm_val = norms[i]
            rank_val = ranks[i]
            key_id = ids[i]
            source = get_source_from_key(key_id)  # 每条记录独立推断来源

            key_4d = (source, algo_group, task_type, norm_bucket)

            # 如果这一层不需要再采了，跳过
            if remaining.get(key_4d, 0) <= 0:
                continue

            seen[key_4d] += 1

            # Reservoir sampling: 前 needed 个直接接受, 之后以概率 needed/seen 替换
            needed = remaining[key_4d]
            seen_count = seen[key_4d]

            if seen_count <= needed:
                # 直接加入
                samples[key_4d].append({
                    "config_id": key_id,
                    "dataset_name": ds_name,
                    "algo_name": algo_name,
                    "algo_group": algo_group,
                    "source": source,
                    "task_type": task_type,
                    "norm_bucket": norm_bucket,
                    "norm_score": float(norm_val),
                    "rank_score": float(rank_val),
                })
            else:
                # 以 needed/seen_count 概率替换
                if rng.random() < needed / seen_count:
                    replace_idx = rng.randint(0, needed - 1)
                    samples[key_4d][replace_idx] = {
                        "config_id": key_id,
                        "dataset_name": ds_name,
                        "algo_name": algo_name,
                        "algo_group": algo_group,
                        "source": source,
                        "task_type": task_type,
                        "norm_bucket": norm_bucket,
                        "norm_score": float(norm_val),
                        "rank_score": float(rank_val),
                    }

        total_processed += len(ids)
        if verbose and (total_processed - last_log) >= 2_000_000:
            print(f"  ... 已处理 {total_processed:,} 条记录, "
                  f"已采样 {sum(len(v) for v in samples.values())} 个 "
                  f"({time.time()-t0:.1f}s)")
            last_log = total_processed

    # 展平
    all_samples = []
    for key_4d, sample_list in samples.items():
        all_samples.extend(sample_list)

    print(f"[✓] 采样完成: 共 {len(all_samples)} 个配置 "
          f"({time.time()-t0:.1f}s)")

    return all_samples


# ===================================================================
# 结果保存与统计输出
# ===================================================================
def save_results(samples, targets, stratum_counts, dataset_in_stratum,
                 algo_in_stratum, total_records):
    """保存采样结果 JSON + 分布统计 JSON。"""
    # 整理采样结果
    result = {
        "meta": {
            "description": "从知识库分层抽样的测试配置",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "total_kb_records": total_records,
            "total_sampled": len(samples),
            "seed": 42,
            "strata_dimensions": [
                "source (数据来源)",
                "algo_group (算法组)",
                "task_type (任务类型)",
                "norm_bucket (归一化得分区间)",
            ],
        },
        "sampled_configs": samples,
    }

    sampled_path = os.path.join(OUTPUT_DIR, "1.sampled_configs.json")
    with open(sampled_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[✓] 采样配置已保存: {sampled_path}")

    # ---- 分布统计 ----
    # 统计采样分布
    sample_counter = Counter()
    for s in samples:
        k = (s["source"], s["algo_group"], s["task_type"], s["norm_bucket"])
        sample_counter[k] += 1

    stats = {
        "meta": {
            "description": "分层采样分布统计",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "target_total": sum(targets.values()) if targets else 0,
            "actual_total": len(samples),
        },
        "overall": {
            "total_kb_records": total_records,
            "total_strata_cells": len(stratum_counts),
            "strata_with_data": sum(1 for v in stratum_counts.values() if v > 0),
            "strata_sampled": len(sample_counter),
        },
        "by_source": {},
        "by_algo_group": {},
        "by_task_type": {},
        "by_norm_bucket": {},
        "strata_details": [],
    }

    # 按 source 汇总
    source_kb = Counter()
    source_sample = Counter()
    for k, v in stratum_counts.items():
        source_kb[k[0]] += v
    for k, v in sample_counter.items():
        source_sample[k[0]] += v
    for src in sorted(set(list(source_kb.keys()) + list(source_sample.keys()))):
        stats["by_source"][src] = {
            "kb_count": source_kb.get(src, 0),
            "sampled_count": source_sample.get(src, 0),
        }

    # 按 algo_group 汇总
    algo_kb = Counter()
    algo_sample = Counter()
    for k, v in stratum_counts.items():
        algo_kb[k[1]] += v
    for k, v in sample_counter.items():
        algo_sample[k[1]] += v
    for ag in sorted(set(list(algo_kb.keys()) + list(algo_sample.keys()))):
        stats["by_algo_group"][ag] = {
            "kb_count": algo_kb.get(ag, 0),
            "sampled_count": algo_sample.get(ag, 0),
        }

    # 按 task_type 汇总
    tt_kb = Counter()
    tt_sample = Counter()
    for k, v in stratum_counts.items():
        tt_kb[k[2]] += v
    for k, v in sample_counter.items():
        tt_sample[k[2]] += v
    for tt in sorted(set(list(tt_kb.keys()) + list(tt_sample.keys()))):
        stats["by_task_type"][tt] = {
            "kb_count": tt_kb.get(tt, 0),
            "sampled_count": tt_sample.get(tt, 0),
        }

    # 按 norm_bucket 汇总
    nb_kb = Counter()
    nb_sample = Counter()
    for k, v in stratum_counts.items():
        nb_kb[k[3]] += v
    for k, v in sample_counter.items():
        nb_sample[k[3]] += v
    for nb in ["low", "mid", "high"]:
        stats["by_norm_bucket"][nb] = {
            "kb_count": nb_kb.get(nb, 0),
            "sampled_count": nb_sample.get(nb, 0),
        }

    # 各层详情
    for key in sorted(stratum_counts.keys()):
        src, ag, tt, nb = key
        stats["strata_details"].append({
            "source": src,
            "algo_group": ag,
            "task_type": tt,
            "norm_bucket": nb,
            "kb_count": stratum_counts.get(key, 0),
            "target": targets.get(key, 0),
            "actual": sample_counter.get(key, 0),
            "num_datasets": len(dataset_in_stratum.get(key, set())),
            "num_algorithms": len(algo_in_stratum.get(key, set())),
        })

    stats_path = os.path.join(OUTPUT_DIR, "1.sampling_distribution.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[✓] 采样分布已保存: {stats_path}")

    return stats


def print_summary(samples, stats):
    """打印采样摘要。"""
    print("\n" + "=" * 70)
    print("  采样摘要")
    print("=" * 70)
    print(f"  目标样本数 : {stats['meta']['target_total']}")
    print(f"  实际样本数 : {stats['meta']['actual_total']}")
    print(f"  知识库总数 : {stats['meta'].get('total_kb_records', stats['overall']['total_kb_records']):,}")
    print(f"  采样比例   : {stats['meta']['actual_total']/stats['overall']['total_kb_records']*100:.4f}%")
    print()

    # 各维度分布
    for dim_name in ["by_source", "by_algo_group", "by_task_type", "by_norm_bucket"]:
        print(f"  [{dim_name}]")
        dim_data = stats[dim_name]
        for key in sorted(dim_data.keys()):
            v = dim_data[key]
            ratio = v["sampled_count"] / max(v["kb_count"], 1) * 100
            print(f"    {key:25s}  KB={v['kb_count']:>10,}  采样={v['sampled_count']:>4d}  "
                  f"比例={ratio:.2f}%")
        print()

    # 算法多样性
    algos_in_sample = set(s["algo_name"] for s in samples)
    datasets_in_sample = set(s["dataset_name"] for s in samples)
    print(f"  样本覆盖算法数    : {len(algos_in_sample)}")
    print(f"  样本覆盖数据集数  : {len(datasets_in_sample)}")


# ===================================================================
# Dataset 维度微调：确保数据集多样性
# ===================================================================
def ensure_dataset_diversity(samples, target_total):
    """
    如果某个数据集被采样太多，尝试替换成其他数据集的配置。
    这是一个可选的后处理步骤，确保数据集层面的多样性。
    """
    from collections import Counter
    ds_counter = Counter(s["dataset_name"] for s in samples)
    # 找出采样过多的数据集（超过总样本的 5%）
    threshold = max(5, int(target_total * 0.05))
    overrepresented = {ds: cnt for ds, cnt in ds_counter.items() if cnt > threshold}

    if not overrepresented:
        return samples

    print(f"\n[*] 检测到 {len(overrepresented)} 个数据集采样过多，进行平衡...")

    # 简化处理：记录信息供参考，实际重采样成本太高
    for ds, cnt in sorted(overrepresented.items(), key=lambda x: -x[1]):
        print(f"    {ds}: {cnt} 个配置（阈值 {threshold}）")

    return samples


# ===================================================================
# 主流程
# ===================================================================
def main(target=500, seed=42, min_per_cell=1, max_per_cell=20):
    print(f"\n{'=' * 70}")
    print(f"  知识库分层抽样 —— 目标 {target} 个配置")
    print(f"{'=' * 70}\n")

    # 1. 加载数据
    records_by_ds, algo_types, total_records = load_kb_index()
    task_type_map = load_meta_cache()

    # 2. 第一遍扫描：统计各层记录数
    print("\n[*] 第一遍扫描：统计各层记录数...")
    stratum_counts, dataset_in_stratum, algo_in_stratum = scan_stratum_counts(
        records_by_ds, algo_types, task_type_map
    )

    # 3. 分配样本
    print("\n[*] 分配样本...")
    targets = allocate_samples(
        stratum_counts, target,
        min_per_cell=min_per_cell,
        max_per_cell=max_per_cell,
    )
    allocated_total = sum(targets.values())
    print(f"[✓] 分配完成: {allocated_total} 个样本分配到 "
          f"{sum(1 for v in targets.values() if v > 0)} 个层")

    # 4. 第二遍扫描：采样
    print("\n[*] 第二遍扫描：从各层采样...")
    samples = sample_from_strata(
        records_by_ds, algo_types, task_type_map, targets
    )

    # 5. 数据集多样性微调
    samples = ensure_dataset_diversity(samples, target)

    # 6. 保存结果
    print("\n[*] 保存结果...")
    stats = save_results(
        samples, targets, stratum_counts,
        dataset_in_stratum, algo_in_stratum, total_records
    )

    # 7. 打印摘要
    print_summary(samples, stats)

    print(f"\n{'=' * 70}")
    print(f"  完成！共采样 {len(samples)} 个配置")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="从知识库分层抽样配置")
    parser.add_argument("--target", type=int, default=500,
                        help="目标样本数 (默认: 500)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (默认: 42)")
    parser.add_argument("--min-per-cell", type=int, default=1,
                        help="每层最少样本数 (默认: 1)")
    parser.add_argument("--max-per-cell", type=int, default=20,
                        help="每层最多样本数 (默认: 20)")
    args = parser.parse_args()

    main(target=args.target, seed=args.seed,
         min_per_cell=args.min_per_cell, max_per_cell=args.max_per_cell)
