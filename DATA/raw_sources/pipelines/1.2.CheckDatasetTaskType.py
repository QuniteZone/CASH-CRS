"""
1.2.CheckDatasetTaskType.py — 数据集任务类型与指标覆盖情况统计

【功能概述】
从 6 个原始数据源 JSON 中统计所有数据集 (~400+) 的：
  1. 任务类型覆盖情况（classification / regression）
  2. 各任务类型下使用的指标（metric）覆盖情况
  3. 各数据源的数据集数量、任务类型分布

【数据源说明】
  - 1.AutoSklearn:   121 datasets, 有 task_type, 仅 classification
  - 2.ExploringOne:  211 datasets, 有 task_type, 仅 classification
  - 3.PMLB:          149 datasets, 有 task_type（原生）, 仅 classification
  - 4.HPOBench:       29 datasets, 有 task_type（原生）, 仅 classification
  - 5.TabRepo:       244 datasets, 有 task_type, classification + regression
  - 6.WHY:            45 datasets, 有 task_type, classification + regression

【数据管线说明】
  最初 PMLB 和 HPOBench 的 1*.json 缺少 task_type 字段，需要从算法名/metric 推断。
  已在数据生成阶段修复：修改 extract_pmlb_data.py / process_hpobench_data_simple_v2.py，
  重新生成后所有 6 个数据源的 1*.json 均原生包含 task_type 字段。
  _resolve_task_type() 作为安全兜底保留，正常情况下不应触发回退逻辑。

【输出】
  控制台打印完整统计报告，包括：
  - 总体统计：总数据集数、各任务类型数量及占比
  - 各数据源详情：数据集数、任务类型分布、指标列表
  - 按任务类型聚合：每种任务类型下使用的指标及来源
  - 423 行明细表：每个数据集在 1112 万配置记录中的
      任务类型频次（分类/回归各有多少条配置记录）
      指标频次（各指标各有多少条配置记录）
"""

import json
import os
from collections import defaultdict

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))

# 源记录数据文件列表（与 _pipeline_common.py 保持一致）
SourceRecordDatasetsPathLists = [
    os.path.join(_PROJECT_ROOT, "tools/1.AutoSklearn/data/1AutoSklearn.json"),
    os.path.join(_PROJECT_ROOT, "tools/2.Exploring One Million/data/1ExploringOne.json"),
    os.path.join(_PROJECT_ROOT, "tools/3.PMLB/data/1PMLB.json"),
    os.path.join(_PROJECT_ROOT, "tools/4.HPOBench/data/1hpobench.json"),
    os.path.join(_PROJECT_ROOT, "tools/5.TabRepo/data/1TabRepo.json"),
    os.path.join(_PROJECT_ROOT, "tools/6.why/data/1WHY.json"),
]

SOURCE_NAMES = [
    "1.AutoSklearn",
    "2.ExploringOne",
    "3.PMLB",
    "4.HPOBench",
    "5.TabRepo",
    "6.WHY",
]

# 已知仅含单一任务类型的数据源（安全兜底：所有 1*.json 现已原生包含 task_type）
_SOURCE_KNOWN_TASK_TYPE = {
    "3.PMLB": "classification",     # 所有算法均为 Classifier
    "4.HPOBench": "classification",  # 已知分类 benchmark
}


def _resolve_task_type(rec: dict, source_name: str) -> str:
    """
    确定一条记录的任务类型，优先级：
      1. 记录自带 task_type 字段
      2. 从算法名推断
      3. 数据源级别兜底（已知的单类型 benchmark）
      4. → 'unknown'

    注：所有 1*.json 现已原生包含 task_type，此函数主要作为安全兜底保留。
    """
    # 优先级 1：自带字段
    task_type = rec.get('task_type')
    if task_type:
        return task_type

    # 优先级 2：算法名推断
    alg = str(rec.get('algorithm', '')).lower()
    if any(kw in alg for kw in ['classifier', 'svc', 'logistic', 'nb', 'svm']):
        return 'classification'
    if any(kw in alg for kw in ['regressor', 'regresor']):
        return 'regression'
    if alg in ('lr',):  # HPOBench logistic regression
        return 'classification'

    # 优先级 3：源级别兜底
    default = _SOURCE_KNOWN_TASK_TYPE.get(source_name)
    if default:
        return default

    return 'unknown'


def load_json(filepath: str) -> list:
    """加载 JSON 文件并返回记录列表。"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def collect_dataset_info():
    """
    遍历 6 个数据源，为每个数据集收集 task_type 和 metric。

    Returns
    -------
    source_stats : dict
        {source_name: {
            datasets: set,              # 该源的所有 dataset_id
            ds_task_type: {ds_id: str},  # 该源中各 dataset 的任务类型（源级别）
            metrics: set,
        }}
    dataset_registry : dict
        {dataset_id: {
            task_types: set,                      # 跨源聚合的任务类型
            metrics_by_type: {tt: set},           # 按任务类型聚合的指标
            sources: set,
        }}
        跨源聚合信息。
    """
    source_stats = {}
    dataset_registry = defaultdict(
        lambda: {
            'task_types': set(),
            'metrics_by_type': defaultdict(set),
            'sources': set(),
            'task_type_counts': defaultdict(int),   # {tt: config_record_count}
            'metric_counts': defaultdict(int),       # {metric: config_record_count}
            'total_records': 0,
        }
    )

    for src_name, filepath in zip(SOURCE_NAMES, SourceRecordDatasetsPathLists):
        records = load_json(filepath)
        ds_set = set()
        ds_task_type = {}    # 该源内 dataset_id → task_type（只取第一个有效的）
        metric_set = set()

        for rec in records:
            ds_id = rec.get('dataset_id')
            if not ds_id:
                continue
            ds_set.add(ds_id)

            metric = rec.get('metric', '')
            if metric:
                metric_set.add(metric)

            # 确定 task_type
            task_type = _resolve_task_type(rec, src_name)

            # 注册该源内的 task_type（只记一次）
            if ds_id not in ds_task_type and task_type:
                ds_task_type[ds_id] = task_type

            # 跨源注册
            if task_type:
                dataset_registry[ds_id]['task_types'].add(task_type)
                dataset_registry[ds_id]['task_type_counts'][task_type] += 1
                if metric:
                    dataset_registry[ds_id]['metrics_by_type'][task_type].add(metric)
                    dataset_registry[ds_id]['metric_counts'][metric] += 1
            dataset_registry[ds_id]['sources'].add(src_name)
            dataset_registry[ds_id]['total_records'] += 1

        source_stats[src_name] = {
            'datasets': ds_set,
            'ds_task_type': ds_task_type,
            'metrics': metric_set,
        }

    return source_stats, dict(dataset_registry)


def print_report(source_stats, dataset_registry):
    """打印统计报告。"""
    sep = "=" * 78
    sub_sep = "-" * 78

    # ===================================================================
    # 1. 总体统计
    # ===================================================================
    print(sep)
    print("  数据集任务类型与指标覆盖统计报告")
    print(sep)

    all_datasets = set()
    for info in source_stats.values():
        all_datasets.update(info['datasets'])

    # 跨源聚合：统计每个任务类型下有多少数据集
    all_task_types = defaultdict(set)
    all_task_metrics = defaultdict(set)
    for ds_id, info in dataset_registry.items():
        for tt in info['task_types']:
            all_task_types[tt].add(ds_id)
        for tt in info['task_types']:
            all_task_metrics[tt].update(info['metrics_by_type'].get(tt, set()))

    print(f"\n  总数据集数（跨 6 个源去重）: {len(all_datasets)}")
    print(sub_sep)
    print(f"  {'任务类型':<20s} {'数据集数量':<12s} {'占比':<10s}")
    print(f"  {'-'*18:<20s} {'-'*10:<12s} {'-'*8:<10s}")
    for tt in sorted(all_task_types.keys()):
        count = len(all_task_types[tt])
        pct = count / len(all_datasets) * 100
        print(f"  {tt:<20s} {count:<12d} {pct:>6.2f}%")
    print(sub_sep)
    print(f"  {'合计':<20s} {len(all_datasets):<12d} {'100.00%':<10s}")
    print()

    # ===================================================================
    # 2. 按任务类型展示指标
    # ===================================================================
    print(sep)
    print("  各任务类型使用的指标一览")
    print(sep)
    for tt in sorted(all_task_metrics.keys()):
        print(f"\n  [{tt}]")
        for m in sorted(all_task_metrics[tt]):
            sources_with = []
            for src_name, info in source_stats.items():
                if m in info['metrics']:
                    sources_with.append(src_name)
            print(f"    {m:25s} ← {', '.join(sources_with)}")
    print()

    # ===================================================================
    # 3. 各数据源详情
    # ===================================================================
    print(sep)
    print("  各数据源详情")
    print(sep)
    for src_name in SOURCE_NAMES:
        info = source_stats[src_name]
        ds_count = len(info['datasets'])
        ds_task_type = info['ds_task_type']
        metrics = sorted(info['metrics'])

        # 该源的 task_type 分布（按数据集级别）
        tt_dist = defaultdict(int)
        for tt in ds_task_type.values():
            tt_dist[tt] += 1

        print(f"\n  【{src_name}】数据集数: {ds_count}")
        print(f"    任务类型分布（数据集级）: {dict(tt_dist)}")
        tt_source = "数据源自带 task_type 字段"
        print(f"    任务类型来源: {tt_source}")
        print(f"    指标 ({len(metrics)} 种): {', '.join(metrics)}")

        # 每个数据源内按 task_type 列出数据集（使用源级别 task_type）
        ds_by_tt = defaultdict(list)
        for ds_id in sorted(info['datasets']):
            tt = ds_task_type.get(ds_id, 'unknown')
            ds_by_tt[tt].append(ds_id)

        for tt in sorted(ds_by_tt.keys()):
            ds_list = ds_by_tt[tt]
            sample = ds_list[:5]
            more = f"... 等 {len(ds_list)} 个" if len(ds_list) > 5 else ""
            print(f"      {tt} ({len(ds_list)} 个): {', '.join(sample)} {more}")
    print()

    # ===================================================================
    # 4. 跨源共享数据集分析
    # ===================================================================
    print(sep)
    print("  跨源共享数据集分析（出现在 ≥2 个数据源中的数据集）")
    print(sep)
    shared = {ds_id: info for ds_id, info in dataset_registry.items() if len(info['sources']) >= 2}
    if shared:
        print(f"\n  共享数据集总数: {len(shared)}")
        for i, (ds_id, info) in enumerate(sorted(shared.items())):
            if i >= 20:
                print(f"    ... 还有 {len(shared) - 20} 个")
                break
            src_list = sorted(info['sources'])
            tt_list = sorted(info['task_types'])
            # 展平 metrics_by_type 得到该数据集关联的全部指标
            m_set = set()
            for mm in info['metrics_by_type'].values():
                m_set.update(mm)
            m_list = sorted(m_set)
            print(f"    {ds_id}")
            print(f"      来源: {', '.join(src_list)}")
            print(f"      任务类型: {', '.join(tt_list)}")
            print(f"      指标: {', '.join(m_list)}")
    else:
        print("  无跨源共享数据集")
    print()

    # ===================================================================
    # 5. 仅出现在单一源的数据集
    # ===================================================================
    print(sep)
    print("  各数据源独占数据集数量")
    print(sep)
    for src_name in SOURCE_NAMES:
        unique_count = sum(
            1 for info in dataset_registry.values()
            if info['sources'] == {src_name}
        )
        total = len(source_stats[src_name]['datasets'])
        print(f"  {src_name:25s}: {unique_count:4d} / {total:4d}  独占/总数")
    print()

    # ===================================================================
    # 6. 423 行明细表：数据集 × 任务类型频次 × 指标频次
    # ===================================================================
    print(sep)
    print("  423 行明细表 — 各数据集在全部 1112 万配置记录中的任务类型与指标频次")
    print(sep)

    total_records_all = sum(info['total_records'] for info in dataset_registry.values())
    print(f"\n  全部 6 数据源汇总: {len(dataset_registry)} 个数据集, {total_records_all:,} 条配置记录\n")

    W1 = 55  # dataset_id 列宽
    W2 = 22  # task_type 列宽
    W3 = 12  # total_records 列宽
    print(f"{'Dataset ID':<{W1}s} {'TaskType(cls/reg)':<{W2}s} {'Records':<{W3}s} {'Metric Breakdown (metric=count)'}")
    print("-" * 180)

    # 排序：混合类型排前，再 classification，再 regression
    def sort_key(ds_id):
        info = dataset_registry[ds_id]
        tt = info['task_types']
        if len(tt) >= 2:
            return (0, ds_id)
        elif 'classification' in tt:
            return (1, ds_id)
        else:
            return (2, ds_id)

    for ds_id in sorted(dataset_registry.keys(), key=sort_key):
        info = dataset_registry[ds_id]
        # 任务类型频次列
        tt_counts = info['task_type_counts']
        tt_parts = []
        for tt in ('classification', 'regression'):
            c = tt_counts.get(tt, 0)
            if c > 0:
                tt_parts.append(f"{tt}={c}")
        tt_str = ', '.join(tt_parts)

        # 指标频次列
        mc = info['metric_counts']
        m_parts = [f"{m}={c}" for m, c in sorted(mc.items(), key=lambda x: -x[1])]
        m_str = ', '.join(m_parts)

        print(f"{ds_id:<{W1}s} {tt_str:<{W2}s} {info['total_records']:<{W3}d} {m_str}")

    print("-" * 180)
    cls_only = sum(1 for v in dataset_registry.values() if v['task_types'] == {'classification'})
    reg_only = sum(1 for v in dataset_registry.values() if v['task_types'] == {'regression'})
    mixed = sum(1 for v in dataset_registry.values() if len(v['task_types']) >= 2)
    print(f"总计: {len(dataset_registry)} 数据集  |  纯分类: {cls_only}  纯回归: {reg_only}  混合: {mixed}  |  配置记录: {total_records_all:,}")
    print()


def main():
    print(f"[{__file__}] 开始统计数据集任务类型...\n")
    source_stats, dataset_registry = collect_dataset_info()
    print_report(source_stats, dataset_registry)
    print(f"[{__file__}] 统计完成。\n")


if __name__ == "__main__":
    main()
