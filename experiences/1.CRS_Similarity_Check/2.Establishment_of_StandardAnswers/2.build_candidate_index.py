"""
2.build_candidate_index.py - 构建候选算法配置索引

扫描 DATA/raw_sources 中所有已处理的数据源（含 PMLB 3.7GB 流式解析），
对测试基准中的每个数据集，提取其在知识库中出现过的所有（算法，配置）记录，
构成该数据集独有的"候选算法配置池"。

输出: candidate_index.json — { dataset_filename: [{algorithm, config, source}, ...] }
"""

import os
import sys
import json
import time
import warnings
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../.."))
RAW_SOURCES_DIR = os.path.join(PROJECT_ROOT, "DATA", "raw_sources")
# 输出到上级目录 experiences/1.CRS_Similarity_Check/
OUTPUT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
SPLIT_DIR = os.path.join(OUTPUT_DIR, "1.DataSetSplit")


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


def load_test_datasets():
    """加载测试基准数据集，建立 dataset_id → CSV 文件名的精确映射"""
    split_path = os.path.join(SPLIT_DIR, "dataset_split.json")
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    test_datasets = split["test_benchmark"]["datasets"]
    # 精确映射：去掉 .csv 后缀后的名字 → 原始文件名
    exact_map = {}
    for d in test_datasets:
        key = d.replace(".csv", "")
        exact_map[key] = d

    log(f"  测试基准: {len(test_datasets)} 个数据集")
    return test_datasets, exact_map


def parse_json_file(filepath, exact_map, source_name):
    """
    加载 JSON 数组文件，匹配记录到测试数据集。
    小文件用 json.load，大文件用 ijason 流式。
    """
    size_mb = os.path.getsize(filepath) / 1024 / 1024
    log(f"  处理 {source_name} ({size_mb:.1f}MB)...")

    matched = defaultdict(list)  # dataset_filename -> [record]
    total = 0

    if size_mb < 500:
        # 小文件：直接加载
        start = time.time()
        with open(filepath, "r", encoding="utf-8") as f:
            records = json.load(f)
        for r in records:
            ds_id = r.get("dataset_id", "")
            if ds_id in exact_map:
                matched[exact_map[ds_id]].append({
                    "algorithm": r["algorithm"],
                    "config": r.get("configuration", {}),
                    "source": source_name,
                    "original_dataset_id": r.get("dataset_id", ""),
                })
            total += 1
            if total % 1000000 == 0:
                log(f"    ...已处理 {total:,} 条")
        elapsed = time.time() - start
        total_matched = sum(len(v) for v in matched.values())
        log(f"    ✓ {total:,} 条扫描完成, 匹配 {total_matched:,} 条 ({elapsed:.1f}s)")
    else:
        # 大文件：流式解析（PMLB 3.7GB）
        total = _parse_streaming(filepath, exact_map, matched, source_name)

    return matched, total


def _parse_streaming(filepath, exact_map, matched, source_name):
    """
    流式解析超大 JSON 数组文件。
    使用状态机追踪 JSON 对象边界，不加载全部文件。
    """
    total = 0
    start = time.time()
    report_interval = 500000  # 每50万条报告一次

    with open(filepath, "r", encoding="utf-8") as f:
        brace_depth = 0
        in_string = False
        escape = False
        in_object = False
        obj_chars = []
        prev_char = None

        while True:
            chunk = f.read(8 * 1024 * 1024)  # 8MB chunks
            if not chunk:
                break

            for ch in chunk:
                if escape:
                    escape = False
                    if in_object:
                        obj_chars.append(ch)
                    continue

                if ch == '\\' and in_string:
                    escape = True
                    if in_object:
                        obj_chars.append(ch)
                    continue

                if ch == '"' and not escape:
                    in_string = not in_string
                    if in_object:
                        obj_chars.append(ch)
                    continue

                if not in_string:
                    if ch == '{':
                        if brace_depth == 0:
                            in_object = True
                            obj_chars = ['{']
                        else:
                            if in_object:
                                obj_chars.append(ch)
                        brace_depth += 1
                    elif ch == '}':
                        brace_depth -= 1
                        if brace_depth == 0 and in_object:
                            obj_chars.append('}')
                            try:
                                obj = json.loads(''.join(obj_chars))
                                ds_id = obj.get("dataset_id", "")
                                if ds_id in exact_map:
                                    matched[exact_map[ds_id]].append({
                                        "algorithm": obj["algorithm"],
                                        "config": obj.get("configuration", {}),
                                        "source": source_name,
                                        "original_dataset_id": obj.get("dataset_id", ""),
                                    })
                                total += 1
                                if total % report_interval == 0:
                                    elapsed = time.time() - start
                                    matched_sofar = sum(len(v) for v in matched.values())
                                    log(f"    ...已流式扫描 {total:,} 条, 匹配 {matched_sofar:,} 条 ({elapsed:.1f}s)")
                            except json.JSONDecodeError:
                                pass
                            in_object = False
                            obj_chars = []
                        else:
                            if in_object:
                                obj_chars.append(ch)
                    elif ch == ',' and brace_depth == 0:
                        # 数组元素间的逗号，跳过
                        pass
                    elif ch in ('[', ']'):
                        pass
                    else:
                        if in_object:
                            # 收集非空白字符（含冒号、逗号在对象内的情况）
                            if ch not in (' ', '\n', '\r', '\t'):
                                obj_chars.append(ch)
                else:
                    if in_object:
                        obj_chars.append(ch)

    elapsed = time.time() - start
    total_matched = sum(len(v) for v in matched.values())
    log(f"    ✓ {total:,} 条扫描完成, 匹配 {total_matched:,} 条 ({elapsed:.1f}s)")
    return total


def main():
    log("=" * 60)
    log("构建候选算法配置索引（按数据集匹配所有历史记录）")
    log("=" * 60)

    # 1. 加载测试数据集
    log(f"\n[1/4] 加载测试基准数据集列表...")
    test_datasets, exact_map = load_test_datasets()

    # 2. 扫描各数据源
    log(f"\n[2/4] 扫描 DATA/raw_sources...")
    source_files = [
        ("AutoSklearn", "1AutoSklearn_Processed.json"),
        ("ExploringOne", "1ExploringOne_Processed.json"),
        ("TabRepo", "1TabRepo_Processed.json"),
        ("WHY", "1WHY_Processed.json"),
        ("HPOBench", "1hpobench_Processed.json"),
        ("PMLB", "1PMLB_Processed.json"),
    ]

    all_matched = defaultdict(list)  # dataset_filename -> [records]
    total_records_scanned = 0
    per_dataset_counts = defaultdict(int)

    for source_name, fname in source_files:
        filepath = os.path.join(RAW_SOURCES_DIR, fname)
        if not os.path.exists(filepath):
            log(f"  ⚠ {fname} 不存在，跳过")
            continue

        matched, scanned = parse_json_file(filepath, exact_map, source_name)
        total_records_scanned += scanned

        for dset, records in matched.items():
            all_matched[dset].extend(records)
            per_dataset_counts[dset] += len(records)

    # 3. 去重（同一数据集内按 (algorithm, config_json) 去重）
    log(f"\n[3/4] 去重统计...")
    deduped = {}
    total_unique = 0
    for dset, records in all_matched.items():
        seen = set()
        unique = []
        for r in records:
            key = (r["algorithm"], json.dumps(r["config"], sort_keys=True))
            if key not in seen:
                seen.add(key)
                unique.append(r)
        deduped[dset] = unique
        total_unique += len(unique)

    log(f"  共扫描 {total_records_scanned:,} 条记录")
    log(f"  匹配到候选配置的测试数据集: {len(deduped)}/{len(test_datasets)}")
    log(f"  总去重候选配置数: {total_unique:,}")

    # 按配置数排序显示
    sorted_dsets = sorted(deduped.items(), key=lambda x: -len(x[1]))
    log(f"\n  各数据集候选配置数 (Top-10):")
    for dset, records in sorted_dsets[:10]:
        sources = set(r["source"] for r in records)
        log(f"    {dset:50s}: {len(records):>6d} 个配置 [{', '.join(sorted(sources))}]")

    # 无匹配的数据集
    no_match = [d for d in test_datasets if d not in deduped or len(deduped[d]) == 0]
    if no_match:
        log(f"\n  ⚠ 以下 {len(no_match)} 个数据集在知识库中无历史记录:")
        for d in no_match:
            log(f"    - {d}")

    # 4. 保存索引
    log(f"\n[4/4] 保存候选配置索引...")
    output = {
        "build_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_datasets": len(test_datasets),
        "datasets_with_candidates": len(deduped),
        "datasets_without_candidates": len(no_match),
        "total_unique_candidates": total_unique,
        "candidates": dict(deduped),
    }

    output_path = os.path.join(OUTPUT_DIR, "candidate_index.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    log(f"  ✓ 已保存: candidate_index.json ({size_mb:.1f}MB)")

    log(f"\n{'='*60}")
    log(f"索引构建完成!")
    log(f"  测试数据集: {test_datasets}")
    log(f"  有历史配置: {len(deduped)} 个")
    log(f"  无历史配置: {len(no_match)} 个")
    log(f"  总候选配置: {total_unique:,}")
    log(f"  下一步: 运行 3.establish_ground_truth.py")


if __name__ == "__main__":
    main()
