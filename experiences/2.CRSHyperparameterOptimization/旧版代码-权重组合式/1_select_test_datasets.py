"""
1_select_test_datasets.py — 阶段一：测试集选取 & 阶段二：生成候选权重

1. 从 424 个数据集中，按 (任务类型 × 数据规模) 分层采样 84 个（20%）作为测试基准。
2. 以 config 中指定的 step 为权重步长，在 α + β + γ = 1 约束下构造固定数量数的候选权重。
"""

import os
import sys
import glob
import random
import traceback
from collections import defaultdict

import pandas as pd
import numpy as np

# 添加项目根目录到 sys.path，以便导入项目模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from Utils.config_loader import load_config
from Utils.json_utils import save_json, load_json
from Utils.data_utils import get_datasets_task_type as get_datasets_taskType, weight_name
from Utils.logging_utils import setup_tee_logging as setup_logging

# 元数据缓存文件名
DATASET_META_CACHE_FILENAME = "dataset_metadata_cache.json"


# ===================================================================
# 元数据缓存
# ===================================================================

def _load_metadata_cache(cache_dir, csv_files, source_dir):
    """
    从缓存加载数据集元信息。

    校验规则：
    - 缓存文件必须存在
    - CSV 文件数量必须一致
    - 每个文件的修改时间必须一致

    Returns
    -------
    list[dict] or None
        缓存有效时返回 all_datasets 列表，否则返回 None。
    """
    cache_path = os.path.join(cache_dir, DATASET_META_CACHE_FILENAME)
    if not os.path.exists(cache_path):
        return None

    cached = load_json(cache_path)
    if cached is None:
        return None

    # 校验 source_dir
    if cached.get("source_dir") != source_dir:
        return None

    # 校验文件数量
    cached_files = cached.get("csv_files_info", {})
    if len(cached_files) != len(csv_files):
        return None

    # 校验每个文件的修改时间
    for fpath in csv_files:
        fname = os.path.basename(fpath)
        current_mtime = os.path.getmtime(fpath)
        cached_mtime = cached_files.get(fname)
        if cached_mtime is None or abs(cached_mtime - current_mtime) > 1e-6:
            return None

    # 缓存有效
    print(f"\n[缓存] 从缓存加载数据集元信息: {cache_path}")
    print(f"[缓存] 共 {len(cached['datasets'])} 个数据集（文件未发生变化）")
    return cached["datasets"]


def _save_metadata_cache(cache_dir, csv_files, source_dir, all_datasets):
    """
    将数据集元信息保存到缓存。
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, DATASET_META_CACHE_FILENAME)

    csv_files_info = {}
    for fpath in csv_files:
        fname = os.path.basename(fpath)
        csv_files_info[fname] = os.path.getmtime(fpath)

    # 只保留序列化所需字段（去掉 file_path 避免路径硬编码问题）
    datasets_serializable = []
    for ds in all_datasets:
        entry = {
            "file_name": ds["file_name"],
            "n_samples": ds["n_samples"],
            "n_features": ds["n_features"],
            "task_type": ds["task_type"],
            "size_bucket": ds["size_bucket"],
            "target_col": ds["target_col"],
        }
        if "file_path" in ds:
            entry["file_path"] = ds["file_path"]
        datasets_serializable.append(entry)

    cache_data = {
        "source_dir": source_dir,
        "csv_count": len(csv_files),
        "csv_files_info": csv_files_info,
        "dataset_count": len(all_datasets),
        "datasets": datasets_serializable,
    }

    save_json(cache_data, cache_path)
    print(f"\n[缓存] 数据集元信息已缓存: {cache_path}")


# ===================================================================
# CSV 快速扫描
# ===================================================================

def scan_csv_for_stratification(filepath):
    """
    扫描单个 CSV 文件，返回用于分层的元信息。

    返回 dict:
      file_name, n_samples, n_features, task_type, size_bucket
    或 None（读取失败时）。
    """
    try:
        # --- 读取表头获取列名 ---
        header = pd.read_csv(filepath, nrows=0)
        if len(header.columns) < 2:
            print(f"    ⚠ 跳过（列数不足）: {os.path.basename(filepath)}")
            return None

        # --- 行数计数（wc -l 方式） ---
        n_samples = 0
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            for _ in f:
                n_samples += 1
        n_samples -= 1  # 减去表头行
        if n_samples <= 0:
            print(f"    ⚠ 跳过（空文件）: {os.path.basename(filepath)}")
            return None

        n_features = len(header.columns) - 1

        # --- 数据规模分桶 ---
        if n_samples < 1000:
            size_bucket = "small"
        elif n_samples < 10000:
            size_bucket = "medium"
        else:
            size_bucket = "large"

        file_name = os.path.basename(filepath)

        # --- 调用 OpenML 接口获取任务类型 ---
        dataset_name = os.path.splitext(file_name)[0]
        openml_result = get_datasets_taskType(dataset_name, os.path.dirname(filepath))
        task_type = openml_result["verdict"]
        target_col = openml_result["target_col"]

        print(f"    {file_name:45s} → {n_samples:>8d} samples, "
              f"{n_features:>4d} features, {task_type:>14s}, {size_bucket}")

        return {
            "file_name": file_name,
            "n_samples": n_samples,
            "n_features": n_features,
            "task_type": task_type,
            "size_bucket": size_bucket,
            "target_col": target_col,
        }

    except Exception as e:
        print(f"    ⚠ 扫描失败 {os.path.basename(filepath)}: {e}")
        return None


# ===================================================================
# 分层采样
# ===================================================================

def stratified_sample(datasets, strata_key, target_count, seed):
    """
    对数据集列表按分层键进行**精确数量**的分层采样。

    使用最大余数法确保最终选出恰好 target_count 个测试集，
    避免 `round()` 累积误差。

    Parameters
    ----------
    datasets : list[dict]
        每个元素包含 strata_key 中的字段
    strata_key : tuple[str]
        用于分层的字段名，如 ("task_type", "size_bucket")
    target_count : int
        目标测试集总数（精确值为 84）
    seed : int
        随机种子

    Returns
    -------
    test_set : list[dict]
        选中的测试数据集（恰好 target_count 个）
    train_set : list[dict]
        剩余的数据集（作为知识库）
    strata_stats : dict
        各层的统计信息
    """
    # 按 strata 分组
    strata_groups = defaultdict(list)
    for ds in datasets:
        key = tuple(ds[k] for k in strata_key)
        strata_groups[key].append(ds)

    rng = random.Random(seed)

    # --- 第一步：计算每层的"配额"（最大余数法）---
    total = len(datasets)
    allocations = {}
    remainder = {}
    allocated_so_far = 0

    for key, group in sorted(strata_groups.items()):
        n = len(group)
        exact = n / total * target_count
        floor_val = int(exact)
        floor_val = max(1, floor_val)
        allocations[key] = floor_val
        remainder[key] = exact - floor_val
        allocated_so_far += floor_val

    # 剩余名额：分给余数最大的层
    remaining_slots = target_count - allocated_so_far
    if remaining_slots > 0:
        sorted_keys = sorted(remainder.keys(), key=lambda k: remainder[k], reverse=True)
        for i in range(remaining_slots):
            allocations[sorted_keys[i % len(sorted_keys)]] += 1

    # --- 第二步：按配额从每层中随机抽取 ---
    test_set = []
    train_set = []
    strata_stats = {}

    for key, group in sorted(strata_groups.items()):
        total_in_layer = len(group)
        n_test = allocations[key]
        n_test = min(n_test, total_in_layer)

        rng.shuffle(group)
        selected = group[:n_test]
        remaining = group[n_test:]

        test_set.extend(selected)
        train_set.extend(remaining)

        strata_stats[key] = {
            "total": total_in_layer,
            "test_count": n_test,
            "train_count": total_in_layer - n_test,
            "ratio": round(n_test / total_in_layer, 4) if total_in_layer > 0 else 0,
        }

    return test_set, train_set, strata_stats


# ===================================================================
# 候选权重生成
# ===================================================================

def generate_weights(config):
    """
    生成候选权重组合（α, β ∈ [0,1]，γ = 1 - α - β ≥ 0）。

    步长由 config.crs_weights.alpha/beta.step 控制。
    步长 0.1 时生成 66 组，步长 0.05 时生成 231 组。

    支持 no_weight 参数，指定哪个维度不考虑（固定为 0）：
      no_weight: "gamma" → γ=0，仅生成 (α, β) 组合，约束 α + β = 1
      no_weight: "alpha" → α=0，仅生成 (β, γ) 组合，约束 β + γ = 1
      no_weight: "beta"  → β=0，仅生成 (α, γ) 组合，约束 α + γ = 1

    输出示例：
    [
      {"weight_id": "W_000_000_100", "alpha": 0.0, "beta": 0.0, "gamma": 1.0},
      {"weight_id": "W_000_010_090", "alpha": 0.0, "beta": 0.1, "gamma": 0.9},
      ...
    ]
    """
    a_cfg = config["crs_weights"]["alpha"]
    b_cfg = config["crs_weights"]["beta"]
    step = b_cfg["step"]
    prec = len(str(step).split(".")[1]) if "." in str(step) else 0

    # 检查 no_weight 参数
    no_weight = config["crs_weights"].get("no_weight", "").strip().lower()

    weights = []
    alpha = a_cfg["min"]
    while alpha <= a_cfg["max"] + 1e-9:
        alpha = round(alpha, prec)
        beta = b_cfg["min"]
        while beta <= (1.0 - alpha + 1e-9):
            beta = round(beta, prec)
            gamma = round(1.0 - alpha - beta, prec)
            if gamma < 0:
                break

            # 根据 no_weight 设置跳过不符合条件的组合
            if no_weight == "gamma" and gamma != 0:
                beta = round(beta + step, prec)
                continue
            if no_weight == "alpha" and alpha != 0:
                break  # α 固定为 0，外层循环只需一次
            if no_weight == "beta" and beta != 0:
                beta = round(beta + step, prec)
                continue

            weights.append({
                "weight_id": weight_name(alpha, beta, gamma, step),
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
            })
            beta = round(beta + step, prec)
        alpha = round(alpha + a_cfg["step"], prec)

    return weights


# ===================================================================
# 主流程
# ===================================================================

def main(config):
    """
    执行阶段一（测试集选取）和阶段二（候选权重生成）。

    Parameters
    ----------
    config : dict
        从 YAML 加载的实验配置。

    Returns
    -------
    bool
        全部执行成功返回 True。
    """
    # 设置日志
    log_path = setup_logging(config["paths"]["log_dir"], "phase1")
    print(f"\n[*] 日志文件: {log_path}\n")

    # ==========================
    # 阶段一：测试集选取（分层采样）
    # ==========================
    print("=" * 70)
    print("  阶段一：测试集选取（分层采样）")
    print("=" * 70)

    test_sets_path = config["paths"]["test_sets"]
    if os.path.exists(test_sets_path):
        print(f"\n[SKIP] 阶段一输出已存在: {test_sets_path}")
    else:
        source_dir = config["datasets"]["source_dir"]
        test_count_target = config["datasets"]["test_count"]
        seed = config["datasets"]["random_seed"]

        # 1. 查找所有 CSV
        csv_files = sorted(glob.glob(os.path.join(source_dir, "*.csv")))
        print(f"\n[*] 数据源目录: {source_dir}")
        print(f"[*] 发现 {len(csv_files)} 个 CSV 文件")

        if len(csv_files) == 0:
            print("[!] 错误: 未找到任何 CSV 文件！")
            return False

        # 2. 尝试从缓存加载数据集元信息
        cache_dir = config["paths"]["EX_Cache"]
        all_datasets = _load_metadata_cache(cache_dir, csv_files, source_dir)

        if all_datasets is None:
            # 缓存未命中 → 扫描每个 CSV
            print(f"\n[*] 正在扫描数据集元信息（用于分层）...\n")
            all_datasets = []
            fail_count = 0
            for i, fpath in enumerate(csv_files, 1):
                info = scan_csv_for_stratification(fpath)
                if info is not None:
                    all_datasets.append({
                        "file_path": fpath,
                        **info,
                    })
                else:
                    fail_count += 1

                if i % 50 == 0:
                    print(f"    ... 已扫描 {i}/{len(csv_files)}，成功 {len(all_datasets)}，失败 {fail_count}")

            print(f"\n[*] 扫描完成: 成功 {len(all_datasets)}，失败 {fail_count}")

            # 保存到缓存
            _save_metadata_cache(cache_dir, csv_files, source_dir, all_datasets)
        else:
            # 缓存命中的情况：补上 file_path 字段（缓存中可能没有存储）
            for ds in all_datasets:
                if "file_path" not in ds:
                    ds["file_path"] = os.path.join(source_dir, ds["file_name"])

        if len(all_datasets) == 0:
            print("[!] 错误: 没有成功扫描到任何数据集！")
            return False

        # 3. 分层采样
        print(f"\n[*] 分层采样（seed={seed}，目标 {test_count_target} 个）...")
        strata_key = ("task_type", "size_bucket")

        test_set, train_set, strata_stats = stratified_sample(
            all_datasets, strata_key, test_count_target, seed
        )

        # 确保回归测试集数量充足（避免回归数据过少导致 CRS 评估统计偏差）
        reg_test = [ds for ds in test_set if ds['task_type'] == 'regression']
        cls_test = [ds for ds in test_set if ds['task_type'] == 'classification']
        reg_train = [ds for ds in train_set if ds['task_type'] == 'regression']
        MIN_REGRESSION_TEST = 30

        if len(reg_test) < MIN_REGRESSION_TEST and reg_train and cls_test:
            deficit = min(MIN_REGRESSION_TEST - len(reg_test), len(reg_train), len(cls_test))
            rng_reg = random.Random(seed + 999)
            rng_reg.shuffle(reg_train)
            rng_reg.shuffle(cls_test)

            extra_reg = reg_train[:deficit]
            removed_cls = cls_test[:deficit]

            # 交换：用多余的分类测试集换取回归训练集
            test_set = [ds for ds in test_set if ds not in removed_cls] + extra_reg
            train_set = [ds for ds in train_set if ds not in extra_reg] + removed_cls

            # 重新计算分层统计
            for key in list(strata_stats.keys()):
                strata_stats[key]['test_count'] = 0
            for ds in test_set:
                key = (ds['task_type'], ds['size_bucket'])
                if key in strata_stats:
                    strata_stats[key]['test_count'] += 1
            for key, stat in strata_stats.items():
                total = stat['total']
                tc = stat['test_count']
                stat['train_count'] = total - tc
                stat['ratio'] = round(tc / total, 4) if total > 0 else 0

            reg_final = sum(1 for ds in test_set if ds['task_type'] == 'regression')
            cls_final = sum(1 for ds in test_set if ds['task_type'] == 'classification')
            print(f"    [调整] 回归测试集从 {len(reg_test)} 个提升至 {reg_final} 个（替换 {deficit} 个分类）")
            print(f"          最终: 回归={reg_final}, 分类={cls_final}, 总计={len(test_set)}")

        # 打印分层统计
        print(f"\n{'─' * 65}")
        print(f"  分层统计")
        print(f"{'─' * 65}")
        print(f"{'任务类型':<12} {'数据规模':<10} {'总数':<8} {'选为测试':<10} {'比例':<8}")
        print(f"{'─' * 65}")
        for (task, size), stat in sorted(strata_stats.items()):
            print(f"{task:<12} {size:<10} {stat['total']:<8} {stat['test_count']:<10} {stat['ratio']:<8}")
        print(f"{'─' * 65}")
        print(f"{'合计':<23} {len(all_datasets):<8} {len(test_set):<10} {len(test_set)/len(all_datasets):.2%}")
        print(f"{'─' * 65}")

        # 4. 保存测试集
        test_sets = []
        for ds in test_set:
            test_sets.append({
                "file_name": ds["file_name"],
                "task_type": ds["task_type"],
                "target_col": ds["target_col"],
                "n_samples": ds["n_samples"],
                "n_features": ds["n_features"],
                "size_bucket": ds["size_bucket"],
            })

        test_sets.sort(key=lambda x: x["file_name"])

        output = {
            "experiment": config["experiment"]["name"],
            "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
            "total_datasets": len(all_datasets),
            "test_count": len(test_sets),
            "random_seed": seed,
            "strata_stats": {f"{k[0]}_{k[1]}": v for k, v in strata_stats.items()},
            "test_sets": test_sets,
        }

        save_json(output, test_sets_path)
        print(f"\n[✓] 测试集已保存: {test_sets_path}")
        print(f"    共 {len(test_sets)} 个测试数据集（目标 {test_count_target} 个）")

    # ==========================
    # 阶段二：生成候选权重
    # ==========================
    print(f"\n{'=' * 70}")
    print(f"  阶段二：生成候选权重")
    print(f"{'=' * 70}")

    weight_path = config["paths"]["weight_groups"]
    if os.path.exists(weight_path):
        print(f"\n[SKIP] 阶段二输出已存在: {weight_path}")
    else:
        weights = generate_weights(config)
        print(f"\n[*] 共生成 {len(weights)} 组权重")
        print(f"    前 5 组: {[w['weight_id'] for w in weights[:5]]}")
        print(f"    最后 1 组: {weights[-1]['weight_id']}")

        save_json(weights, weight_path)
        print(f"[✓] 已保存: {weight_path}")

if __name__ == "__main__":
    config = load_config()
    main(config)
