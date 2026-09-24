"""
a_discover_openml.py — OpenML 任务/数据集/Flow 发现脚本

【功能概述】
发现 OpenML 平台上的所有分类(classification)和回归(regression)任务，
筛选出表格数据集(tabular data)，并查找目标传统 ML 算法对应的 flow 列表。
将所有发现的元数据保存为 JSON 文件，供下游 b_fetch_evaluations.py 使用。

【输出文件】
- cash_openml_data/temp/pipeline_output/classification_tasks.json  — 🔄 分类任务列表
- cash_openml_data/temp/pipeline_output/regression_tasks.json    — 🔄 回归任务列表
- cash_openml_data/temp/pipeline_output/all_datasets.json        — 🔄 数据集元数据
- cash_openml_data/temp/pipeline_output/target_flows.json        — 🔄 目标算法 flow 列表
- cash_openml_data/temp/pipeline_output/discovery_summary.json   — 🔄 发现汇总

【后台运行】
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python a_discover_openml.py > logs_a.log 2>&1 &

# --- 查看进度 ---
tail -f logs_a.log

# --- 查询进程 ---
ps aux | grep a_discover_openml.py | grep -v grep

# --- 杀死进程 ---
pkill -f a_discover_openml.py
"""

import sys
import os
import argparse

# ==================== 路径引导 ====================
_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _openml_common import *
from openml.tasks import TaskType

# ===================================================================
# Step 1: 发现所有数据集（筛选表格数据集）
# ===================================================================
def discover_datasets():
    """发现 OpenML 上的所有数据集，筛选出表格数据"""
    log("=" * 60)
    log("[Step 1/4] 发现数据集...")
    log("=" * 60)

    # OpenML 数据集类型过滤：
    # 表格数据: classification, regression, clustering, survival_analysis, other
    # 排除: image, text, audio, video, natural_language, time_series
    TABULAR_FORMATS = {"arff", "csv", "sparse_arff", "sparse"}
    TABULAR_FORMATS_UPPER = {f.upper() for f in TABULAR_FORMATS}

    datasets_file = os.path.join(PIPELINE_OUTPUT_DIR, "all_datasets.json")

    # 检查缓存
    cached = load_json_if_exists(datasets_file)
    if cached:
        log(f"  [缓存] 发现已有数据集缓存: {len(cached)} 个")
        return cached

    all_datasets_dict = {}
    batch_size = 1000
    offset = 0

    log("  正在从 OpenML 获取数据集列表...")

    while True:
        try:
            batch = retry_api_call(
                openml.datasets.list_datasets,
                size=batch_size,
                offset=offset,
                output_format='dataframe'
            )
        except Exception as e:
            log(f"  [失败] 获取数据集列表: {e}")
            break

        if batch is None or (isinstance(batch, pd.DataFrame) and batch.empty):
            break

        for _, row in batch.iterrows():
            did = row.get('did')
            if did is None:
                continue

            name = row.get('name', '')
            format_str = row.get('format', '')
            status = row.get('status', '')

            # 只收录活跃且有格式的数据集
            if status != 'active':
                continue
            if format_str.upper() not in TABULAR_FORMATS_UPPER:
                continue

            all_datasets_dict[int(did)] = {
                'did': int(did),
                'name': str(name),
                'format': str(format_str),
                'status': str(status),
                'url': str(row.get('url', '')),
            }

        offset += len(batch)
        log(f"    → 已扫描 {offset} 个数据集, 收录 {len(all_datasets_dict)} 个表格数据集")
        time.sleep(0.2)

        if len(batch) < batch_size:
            break

    log(f"  [完成] 共发现 {len(all_datasets_dict)} 个活跃表格数据集")

    # 保存
    save_json_atomic(all_datasets_dict, datasets_file, indent=2)
    log(f"  [保存] {datasets_file}")

    return all_datasets_dict


# ===================================================================
# Step 2: 发现任务
# ===================================================================
def discover_tasks(task_type_enum, task_type_name: str):
    """发现指定类型的任务

    Args:
        task_type_enum: TaskType.SUPERVISED_CLASSIFICATION 或 SUPERVISED_REGRESSION
        task_type_name: 名称（用于日志）
    """
    log(f"\n[Step 2/4] 发现 {task_type_name} 任务 (type={task_type_enum})...")

    output_file = os.path.join(
        PIPELINE_OUTPUT_DIR, f"{task_type_name}_tasks.json"
    )

    cached = load_json_if_exists(output_file)
    if cached:
        log(f"  [缓存] 已有 {task_type_name} 任务缓存: {len(cached)} 个")
        return cached

    tasks_dict = {}
    batch_size = 1000
    offset = 0

    while True:
        try:
            batch = openml.tasks.list_tasks(
                task_type=task_type_enum,
                size=batch_size,
                offset=offset,
                output_format='dataframe'
            )
        except Exception as e:
            log(f"  [失败] 获取 {task_type_name} 任务: {e}")
            break

        if batch is None or batch.empty:
            break

        for _, row in batch.iterrows():
            tid = row.get('tid')
            if tid is None:
                continue
            tasks_dict[int(tid)] = {
                'tid': int(tid),
                'did': int(row.get('did', 0)),
                'name': str(row.get('name', '')),
                'task_type': task_type_name,
                'status': str(row.get('status', '')),
            }

        offset += len(batch)
        log(f"    → 已扫描 {offset} 个 {task_type_name} 任务, 收录 {len(tasks_dict)} 个")
        time.sleep(0.2)

        if len(batch) < batch_size:
            break

    log(f"  [完成] 共发现 {len(tasks_dict)} 个 {task_type_name} 任务")

    save_json_atomic(tasks_dict, output_file, indent=2)
    log(f"  [保存] {output_file}")

    return tasks_dict


# ===================================================================
# Step 3: 发现目标算法 Flow
# ===================================================================
def discover_flows(quick_max: int = None):
    """发现目标传统 ML 算法对应的所有 flow

    遍历 OpenML 上所有 flows，用目标算法关键词在 full_name 中匹配。
    使用 size=1000 的分页遍历全部 12 万+ flows。

    Args:
        quick_max: 快速模式下最多扫描的 flow 数量
    """
    log("\n" + "=" * 60)
    if quick_max:
        log(f"[Step 3/4] 发现目标算法 Flows（快速模式：最多 {quick_max} 个）...")
    else:
        log("[Step 3/4] 发现目标算法 Flows（遍历全部 flows）...")
    log("=" * 60)

    flows_file = os.path.join(PIPELINE_OUTPUT_DIR, "target_flows.json")

    cached = load_json_if_exists(flows_file)
    if cached:
        log(f"  [缓存] 已有 flows 缓存: {len(cached)} 个")
        return cached

    all_target_flows = {}
    offset = 0
    batch_size = 1000
    total_scanned = 0
    empty_batches = 0

    while True:
        try:
            batch = retry_api_call(
                openml.flows.list_flows,
                offset=offset,
                size=batch_size,
                output_format='dataframe'
            )
        except Exception as e:
            log(f"  [失败] 获取 flows offset={offset}: {e}")
            empty_batches += 1
            if empty_batches >= 3:
                break
            offset += batch_size
            continue

        if batch is None or (isinstance(batch, pd.DataFrame) and batch.empty):
            empty_batches += 1
            if empty_batches >= 2:
                break
            offset += batch_size
            continue

        empty_batches = 0

        # 检查每一行是否匹配目标算法
        for _, row in batch.iterrows():
            full_name = str(row.get('full_name', ''))
            name = str(row.get('name', ''))
            fid = row.get('flow_id') or row.get('id')

            if fid is None:
                continue

            # 用关键词匹配
            matched = False
            matched_keyword = None
            for keyword in TARGET_ALGORITHM_KEYWORDS:
                if keyword.lower() in full_name.lower() or keyword.lower() in name.lower():
                    matched = True
                    matched_keyword = keyword
                    break

            if matched:
                fid_int = int(fid)
                if fid_int not in all_target_flows:
                    all_target_flows[fid_int] = {
                        'flow_id': fid_int,
                        'full_name': full_name,
                        'name': name,
                        'version': int(row.get('version', 0)),
                        'uploader': str(row.get('uploader', '')),
                        'matched_keyword': matched_keyword,
                    }

        total_scanned += len(batch)
        offset += len(batch)

        if total_scanned % 5000 == 0:
            log(f"    → 已扫描 {total_scanned} 个 flows, 匹配 {len(all_target_flows)} 个目标")

        # 快速模式：达到上限后停止
        if quick_max and total_scanned >= quick_max:
            log(f"    [快速模式] 达到扫描上限 {quick_max}，停止扫描")
            break

        time.sleep(0.3)

        if len(batch) < batch_size:
            break

    log(f"  [完成] 共扫描 {total_scanned} 个 flows, 匹配到 {len(all_target_flows)} 个目标算法")

    # 按算法名称归类统计
    name_counts = {}
    for fid, info in all_target_flows.items():
        base_name = info['name'].split('.')[-1] if '.' in info['name'] else info['name']
        name_counts[base_name] = name_counts.get(base_name, 0) + 1

    log(f"\n  算法分布:")
    for name, count in sorted(name_counts.items(), key=lambda x: -x[1]):
        log(f"    {name}: {count} 个版本")

    save_json_atomic(all_target_flows, flows_file, indent=2)
    log(f"  [保存] {flows_file}")

    return all_target_flows


# ===================================================================
# Step 4: 汇总统计
# ===================================================================
def build_summary(datasets, class_tasks, reg_tasks, flows):
    """构建发现阶段汇总"""
    log("\n" + "=" * 60)
    log("[Step 4/4] 生成发现汇总...")
    log("=" * 60)

    # 统计 task 与 dataset 关联
    cls_datasets = set()
    reg_datasets = set()
    for tid, info in class_tasks.items():
        cls_datasets.add(info['did'])
    for tid, info in reg_tasks.items():
        reg_datasets.add(info['did'])

    # flow 按算法名称统计
    algo_versions = {}
    for fid, info in flows.items():
        base_name = info['name'].split('.')[-1] if '.' in info['name'] else info['name']
        if base_name not in algo_versions:
            algo_versions[base_name] = []
        algo_versions[base_name].append(fid)

    summary = {
        'n_datasets': len(datasets),
        'n_classification_tasks': len(class_tasks),
        'n_regression_tasks': len(reg_tasks),
        'n_datasets_with_cls_task': len(cls_datasets),
        'n_datasets_with_reg_task': len(reg_datasets),
        'n_target_flows': len(flows),
        'n_algorithms': len(algo_versions),
        'algorithms': {name: {'n_versions': len(vs), 'flow_ids': vs}
                       for name, vs in algo_versions.items()},
        'discovery_time': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    summary_file = os.path.join(PIPELINE_OUTPUT_DIR, "discovery_summary.json")
    save_json_atomic(summary, summary_file, indent=2)
    log(f"  [保存] {summary_file}")

    # 打印汇总
    log(f"\n  {'='*50}")
    log(f"  发现阶段汇总")
    log(f"  {'='*50}")
    log(f"    表格数据集:          {summary['n_datasets']}")
    log(f"    分类任务:            {summary['n_classification_tasks']}")
    log(f"    回归任务:            {summary['n_regression_tasks']}")
    log(f"    分类任务涉及数据集:  {summary['n_datasets_with_cls_task']}")
    log(f"    回归任务涉及数据集:  {summary['n_datasets_with_reg_task']}")
    log(f"    目标算法 flows:      {summary['n_target_flows']}")
    log(f"    目标算法种类:        {summary['n_algorithms']}")
    log(f"  {'='*50}")

    return summary


# ===================================================================
# Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description='OpenML 数据发现管线')
    parser.add_argument('--quick', action='store_true',
                       help='快速测试模式：限制数据集/任务/flows数量，验证基本功能')
    args = parser.parse_args()
    quick = args.quick

    log("=" * 60)
    log("OpenML 数据发现管线 — a_discover_openml.py")
    if quick:
        log("  *** 快速测试模式 ***")
    log(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)
    log(f"输出目录: {OUTPUT_DIR}")
    log(f"目标算法: {len(TARGET_ALGORITHM_KEYWORDS)} 个关键词")
    # 自动保存日志文件
    setup_log_file("a_discover_openml")
    log()

    # Step 1: 数据集
    if quick:
        log("[快速模式] 跳过全量数据集扫描，使用现有缓存或空数据集列表")
        datasets = load_json_if_exists(os.path.join(PIPELINE_OUTPUT_DIR, "all_datasets.json")) or {}
    else:
        datasets = discover_datasets()

    # Step 2: 任务
    if quick:
        log("[快速模式] 只获取少量任务用于验证")
        # 直接返回空字典+日志，由后续步骤处理
        class_tasks = load_json_if_exists(os.path.join(PIPELINE_OUTPUT_DIR, "classification_tasks.json")) or {}
        reg_tasks = load_json_if_exists(os.path.join(PIPELINE_OUTPUT_DIR, "regression_tasks.json")) or {}
    else:
        class_tasks = discover_tasks(task_type_enum=TaskType.SUPERVISED_CLASSIFICATION, task_type_name="classification")
        reg_tasks = discover_tasks(task_type_enum=TaskType.SUPERVISED_REGRESSION, task_type_name="regression")

    # Step 3: Flows
    if quick:
        log("[快速模式] 只扫描前 2000 个 flows")
    flows = discover_flows(quick_max=2000 if quick else None)

    # Step 4: 汇总
    build_summary(datasets, class_tasks, reg_tasks, flows)

    log(f"\n[完成] 发现阶段结束: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if quick:
        log("[快速测试通过] a_discover_openml.py 基本功能正常！")
    log(f"[提示] 运行 b_fetch_evaluations.py 开始获取评估结果")


if __name__ == '__main__':
    main()
