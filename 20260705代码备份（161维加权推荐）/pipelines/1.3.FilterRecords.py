"""
1.3.FilterRecords.py — 跨源数据集过滤

【功能概述】
对 6 个数据源进行跨源聚合，按 dataset_id 维度执行两个过滤条件：
  1. 删除同时有 classification 和 regression 任务类型的数据集（混合类型）
  2. 删除总配置记录数少于 10 条的数据集
将过滤后的记录按源分别输出到 DATA/raw_sources/data/ 目录。

【数据流】
  1.VerifyDocumentConsistency.py 输出的 1*.json (6 个)
    → Phase 1: 跨源轻量扫描聚合 → 确定删除名单
    → Phase 2: 逐源流式过滤写入
    → 1*_Filtered.json (6 个) 供下游 2.0/2.1 使用

【设计决策】
  - 两阶段设计：Phase 1 仅收集 task_type 和计数，不加载完整记录
  - PMLB（7.3M 条）/ HPOBench（3M 条）全程流式处理，不占内存
  - 输出保留原始 JSON 格式，每条记录独立一行

【输出】
  DATA/raw_sources/data/
    1AutoSklearn_Filtered.json
    1ExploringOne_Filtered.json
    1PMLB_Filtered.json
    1hpobench_Filtered.json
    1TabRepo_Filtered.json
    1WHY_Filtered.json
"""

import ijson
import json
import os
import sys
import time
from collections import defaultdict


_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "DATA/raw_sources/data")

# 源记录文件路径（与 _pipeline_common.py 保持一致）
SourceRecordDatasetsPathLists = [
    os.path.join(_PROJECT_ROOT, "tools/1.AutoSklearn/data/1AutoSklearn.json"),
    os.path.join(_PROJECT_ROOT, "tools/2.Exploring One Million/data/1ExploringOne.json"),
    os.path.join(_PROJECT_ROOT, "tools/3.PMLB/data/1PMLB.json"),
    os.path.join(_PROJECT_ROOT, "tools/4.HPOBench/data/1hpobench.json"),
    os.path.join(_PROJECT_ROOT, "tools/5.TabRepo/data/1TabRepo.json"),
    os.path.join(_PROJECT_ROOT, "tools/6.why/data/1WHY.json"),
]

OUTPUT_FILENAMES = [
    "1AutoSklearn_Filtered.json",
    "1ExploringOne_Filtered.json",
    "1PMLB_Filtered.json",
    "1hpobench_Filtered.json",
    "1TabRepo_Filtered.json",
    "1WHY_Filtered.json",
]

SOURCE_NAMES = [
    "1.AutoSklearn",
    "2.ExploringOne",
    "3.PMLB",
    "4.HPOBench",
    "5.TabRepo",
    "6.WHY",
]


# ===================================================================
# Phase 1: 轻量扫描聚合
# ===================================================================

def scan_light(filepath: str):
    """
    流式扫描 JSON，仅提取 dataset_id 和 task_type。
    不加载完整记录到内存。

    Yields:
        (dataset_id, task_type) 元组
    """
    with open(filepath, 'rb') as f:
        parser = ijson.items(f, 'item')
        for item in parser:
            ds_id = item.get('dataset_id')
            tt = item.get('task_type', '')
            if ds_id:
                yield ds_id, tt


def phase1_aggregate():
    """
    遍历 6 个源，跨源聚合每个 dataset_id 的 task_type 集合和记录总数。

    Returns:
        ds_info: {dataset_id: {task_types: set[str], count: int}}
        delete_set: set[dataset_id] — 需要删除的数据集 ID 集合
    """
    sep = "=" * 70
    print(sep)
    print("  Phase 1: 跨源轻量聚合")
    print(sep)

    ds_info = defaultdict(lambda: {'task_types': set(), 'count': 0})

    for src_name, filepath in zip(SOURCE_NAMES, SourceRecordDatasetsPathLists):
        fsize_gb = os.path.getsize(filepath) / (1024**3)
        t0 = time.time()
        n = 0
        for ds_id, tt in scan_light(filepath):
            if tt:
                ds_info[ds_id]['task_types'].add(tt)
            ds_info[ds_id]['count'] += 1
            n += 1
        elapsed = time.time() - t0
        print(f"  [{src_name}] {n:>9,d} 条, {fsize_gb:.2f} GB, {elapsed:.1f}s")

    total_datasets = len(ds_info)
    total_records = sum(info['count'] for info in ds_info.values())
    print(f"\n  跨源汇总: {total_datasets} 个数据集, {total_records:,} 条配置记录")

    # ---- 过滤条件 1: 混合类型 ----
    mixed_ds = sorted([
        ds_id for ds_id, info in ds_info.items()
        if 'classification' in info['task_types']
        and 'regression' in info['task_types']
    ])
    mixed_records = sum(ds_info[ds_id]['count'] for ds_id in mixed_ds)

    print(f"\n  --- 过滤条件 1: 混合类型（classification + regression）({len(mixed_ds)} 个数据集, {mixed_records:,} 条记录) ---")
    for ds_id in mixed_ds:
        info = ds_info[ds_id]
        types_str = '+'.join(sorted(info['task_types']))
        print(f"    {ds_id:<50s} types={types_str:<25s} records={info['count']:>8,d}")

    # ---- 过滤条件 2: 记录数 < 10 ----
    few_ds = sorted([
        ds_id for ds_id, info in ds_info.items()
        if info['count'] < 10
    ])
    few_records = sum(ds_info[ds_id]['count'] for ds_id in few_ds)

    print(f"\n  --- 过滤条件 2: 记录数 < 10 ({len(few_ds)} 个数据集, {few_records:,} 条记录) ---")
    for ds_id in few_ds:
        info = ds_info[ds_id]
        types_str = '+'.join(sorted(info['task_types']))
        print(f"    {ds_id:<50s} types={types_str:<25s} records={info['count']:>8,d}")

    # ---- 合并删除名单 ----
    delete_set = set(mixed_ds) | set(few_ds)
    overlap = set(mixed_ds) & set(few_ds)
    if overlap:
        print(f"\n  (注: 以上 {len(overlap)} 个数据集同时满足两个条件, 已去重)")

    total_del = sum(ds_info[ds_id]['count'] for ds_id in delete_set)
    total_keep = total_records - total_del
    print(f"\n  待删除: {len(delete_set)} 个数据集, {total_del:,} 条记录 ({total_del/total_records*100:.2f}%)")
    print(f"  保留:   {total_datasets - len(delete_set)} 个数据集, {total_keep:,} 条记录")
    print()

    return ds_info, delete_set


# ===================================================================
# Phase 2: 逐源过滤写入
# ===================================================================

def write_filtered_json(input_path: str, output_path: str, delete_set: set):
    """
    流式读取 input JSON → 过滤 delete_set → 写入 output JSON。
    全程流式，不加载全部记录到内存。

    Returns:
        (count_in, count_out, elapsed_sec)
    """
    count_in = 0
    count_out = 0
    t0 = time.time()
    last_t = t0

    with open(input_path, 'rb') as fin, open(output_path, 'w', encoding='utf-8') as fout:
        fout.write('[\n')
        first = True

        parser = ijson.items(fin, 'item', use_float=True)
        for item in parser:
            count_in += 1
            ds_id = item.get('dataset_id')
            if ds_id in delete_set:
                continue

            line = json.dumps(item, ensure_ascii=False)
            if first:
                fout.write('  ' + line)
                first = False
            else:
                fout.write(',\n  ' + line)
            count_out += 1

            # 进度报告（仅大文件）
            if count_in % 500000 == 0:
                print(f"\r    处理中: {count_in:>9,d} 条, 已输出 {count_out:>9,d} 条 [{time.time()-t0:.0f}s]", end='')
                sys.stdout.flush()

        fout.write('\n]')

    elapsed = time.time() - t0
    if count_in >= 500000:
        print()
    return count_in, count_out, elapsed


def phase2_filter(delete_set: set):
    """逐源执行过滤写入。"""
    sep = "=" * 70
    print(sep)
    print("  Phase 2: 逐源过滤写入")
    print(sep)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    grand_in = 0
    grand_out = 0

    for src_name, in_path, out_name in zip(SOURCE_NAMES, SourceRecordDatasetsPathLists, OUTPUT_FILENAMES):
        out_path = os.path.join(OUTPUT_DIR, out_name)
        fsize_gb = os.path.getsize(in_path) / (1024**3)

        print(f"\n  [{src_name}] {out_name} ({fsize_gb:.2f} GB)")
        sys.stdout.flush()

        n_in, n_out, elapsed = write_filtered_json(in_path, out_path, delete_set)
        n_del = n_in - n_out

        print(f"    输入 {n_in:>9,d} → 输出 {n_out:>9,d} (删除 {n_del:>8,d}) [{elapsed:.1f}s]")
        grand_in += n_in
        grand_out += n_out

    print(f"\n  {'='*50}")
    print(f"  总计: 输入 {grand_in:,} → 输出 {grand_out:,} (删除 {grand_in - grand_out:,})")
    print()


# ===================================================================
# Main
# ===================================================================

def main():
    print(f"[{__file__}] 开始跨源数据集过滤\n")

    ds_info, delete_set = phase1_aggregate()

    if not delete_set:
        print("  无需过滤，所有数据集均通过检查。")
        return

    phase2_filter(delete_set)

    # 汇总统计
    keep_count = len(ds_info) - len(delete_set)
    total_keep = sum(info['count'] for ds_id, info in ds_info.items() if ds_id not in delete_set)
    print(f"[{__file__}] 过滤完成。")
    print(f"  保留 {keep_count} / {len(ds_info)} 个数据集, {total_keep:,} 条配置记录")
    print(f"  输出目录: {OUTPUT_DIR}/1*_Filtered.json")


if __name__ == "__main__":
    main()
