"""
d_build_cash_format.py — CASH 格式数据构建脚本

【功能概述】
将 b_fetch_evaluations.py 获取的评估结果 + 超参数转换为 CASH 标准格式。
核心流程：
  1. 加载合并评估结果
  2. 构建 CASH 格式记录
  3. **按指标优先级过滤：每个 (dataset, algorithm) 只保留最高优先级指标**
  4. 去重
  5. 保存

输出格式参照 DATA/raw_sources/data/ 中的 1*_Processed.json 文件格式：
  {
    "algorithm": "XGBClassifier",
    "configuration": {"n_estimators": 10, "max_depth": 4, ...},
    "performance_score": 0.95,
    "metric": "f_measure",
    "task_type": "classification",
    "dataset_id": "dataset_name_12345",
    "source": "openml"
  }

【输出文件】
- cash_openml_data/openml_cash_records.json    — ✅ 最终输出：CASH 格式完整数据（只含优先级最高指标）
- cash_openml_data/temp/pipeline_output/cash_summary.json — 🔄 CASH 数据汇总

【后台运行】
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python d_build_cash_format.py > logs_d.log 2>&1 &

# --- 查看进度 ---
tail -f logs_d.log

# --- 查询进程 ---
ps aux | grep d_build_cash_format.py | grep -v grep

# --- 杀死进程 ---
pkill -f d_build_cash_format.py
"""

import sys
import os
import argparse

_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _openml_common import *
from collections import defaultdict
import hashlib
import ast


def load_evaluations_with_params() -> pd.DataFrame:
    """加载合并后的评估结果 + 超参数

    Returns:
        DataFrame with columns: algorithm, configuration, performance_score,
        metric, task_type, dataset_id, setup_id, run_id, data_id, flow_id
    """
    log("=" * 60)
    log("[Step 1/5] 加载合并评估结果...")
    log("=" * 60)

    # 尝试加载 parquet (最快)
    parquet_file = os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.parquet")
    csv_file = os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.csv")
    json_file = os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.json")

    if os.path.exists(parquet_file):
        log("  加载 parquet 格式...")
        return pd.read_parquet(parquet_file)

    if os.path.exists(csv_file):
        log("  加载 CSV 格式...")
        df = pd.read_csv(csv_file)
        # 如果 configuration 是 JSON 字符串，需要解析
        if 'configuration' in df.columns:
            def safe_parse(x):
                if isinstance(x, str):
                    # 先尝试 JSON（标准格式）
                    try:
                        return json.loads(x)
                    except (json.JSONDecodeError, TypeError):
                        pass
                    # 再尝试 Python repr（pd.to_csv 将 dict 转成单引号 repr）
                    try:
                        val = ast.literal_eval(x)
                        if isinstance(val, dict):
                            return val
                    except (ValueError, SyntaxError, MemoryError):
                        pass
                    return {}
                return x if isinstance(x, dict) else {}
            df['configuration'] = df['configuration'].apply(safe_parse)
        return df

    if os.path.exists(json_file):
        log("  加载 JSON 格式...")
        data = load_json_if_exists(json_file)
        if data:
            records = []
            for ds_key, recs in data.items():
                records.extend(recs)
            return pd.DataFrame(records)

    log("  [错误] 未找到合并评估结果！")
    log("  请先运行 b_fetch_evaluations.py")
    return pd.DataFrame()


def build_cash_records(df: pd.DataFrame, quick: bool = False) -> list:
    """构建 CASH 格式记录列表

    Args:
        df: 包含评估结果和超参数的 DataFrame

    Returns:
        CASH 格式记录列表
    """
    log("\n" + "=" * 60)
    log("[Step 2/5] 构建 CASH 格式记录...")
    log("=" * 60)

    if df.empty:
        log("  [错误] 输入数据为空")
        return []

    log(f"  输入记录数: {len(df)}")
    log(f"  输入列: {list(df.columns)}")

    if quick:
        log("  [快速模式] 只处理前 1000 条记录")
        df = df.head(1000)

    records = []
    total = len(df)
    errors = 0

    for idx, row in df.iterrows():
        try:
            # 获取超参数配置
            config = row.get('configuration', {})
            if isinstance(config, str):
                try:
                    config = json.loads(config)
                except (json.JSONDecodeError, TypeError):
                    config = {}

            # 获取算法名
            algorithm = str(row.get('algorithm', ''))
            if not algorithm or algorithm == 'nan':
                algorithm = f"flow_{int(row.get('flow_id', 0))}"

            # 获取 dataset_id
            dataset_id = str(row.get('dataset_id', ''))
            if not dataset_id or dataset_id == 'nan':
                data_id = row.get('data_id', 0)
                data_name = row.get('data_name', f'dataset_{data_id}')
                dataset_id = f"{data_name}_{data_id}"

            # 性能分数
            perf = row.get('performance_score', 0)
            if pd.isna(perf):
                continue

            # 指标名
            metric = str(row.get('metric', ''))
            if not metric or metric == 'nan':
                continue

            # 任务类型
            task_type = str(row.get('task_type', 'unknown'))
            if task_type == 'nan':
                task_type = 'unknown'

            record = {
                'algorithm': algorithm,
                'configuration': config,
                'performance_score': float(perf),
                'metric': metric,
                'task_type': task_type,
                'dataset_id': dataset_id,
                'source': 'openml',
                # 额外元数据字段（参考格式保留空值）
                'NormalizedPerformanceScore': None,
                'RankScore': None,
                'difficulty_score': None,
                'config_quality': None,
                # OpenML 特定字段
                'openml_flow_id': int(row.get('flow_id', 0)),
                'openml_task_id': int(row.get('task_id', 0)),
                'openml_setup_id': int(row.get('setup_id', 0)),
                'openml_run_id': int(row.get('run_id', 0)),
                'openml_data_id': int(row.get('data_id', 0)),
            }
            records.append(record)

        except Exception as e:
            errors += 1
            if errors <= 3:
                log(f"    [解析错误] row {idx}: {e}")

        if (idx + 1) % 100000 == 0:
            log(f"    [进度] {idx+1}/{total}, 有效: {len(records)}, 错误: {errors}")

    log(f"  [完成] 共构建 {len(records)} 条 CASH 记录（{errors} 条解析错误）")
    return records


def deduplicate_records(records: list) -> list:
    """去重: (dataset_id + algorithm + configuration) 的 MD5 唯一

    Args:
        records: CASH 记录列表

    Returns:
        去重后的记录列表
    """
    log("\n" + "=" * 60)
    log("[Step 4/5] 去重...")
    log("=" * 60)

    seen = set()
    deduped = []
    duplicates = 0

    for record in records:
        config_str = json.dumps(record['configuration'], sort_keys=True)
        # 注意: metric 必须在 dedup key 中，否则同一配置的不同指标得分会被折叠
        key_str = f"{record['dataset_id']}_{record['algorithm']}_{record['metric']}_{config_str}"
        md5 = hashlib.md5(key_str.encode('utf-8')).hexdigest()

        if md5 not in seen:
            seen.add(md5)
            deduped.append(record)
        else:
            duplicates += 1

    log(f"  去重前: {len(records)}")
    log(f"  去重后: {len(deduped)}")
    log(f"  重复:   {duplicates}")

    return deduped


def partition_by_metric(records: list) -> dict:
    """按指标分组记录

    Args:
        records: CASH 记录列表

    Returns:
        {metric: [records]} 字典
    """
    log("\n" + "=" * 60)
    log("[Step 5/5] 按指标分组...")
    log("=" * 60)

    groups = defaultdict(list)
    for r in records:
        groups[r['metric']].append(r)

    for metric, group in sorted(groups.items()):
        log(f"  {metric}: {len(group)} 条记录")

    return dict(groups)


def save_cash_output(records: list, metric_groups: dict):
    """保存 CASH 格式输出文件

    Args:
        records: 去重后的全部 CASH 记录
        metric_groups: 按指标分组的记录
    """
    log("\n" + "=" * 60)
    log("[Step 6/6] 保存 CASH 格式文件...")
    log("=" * 60)

    # 1. 主输出 — 保存到根目录（最终产物）
    full_file = os.path.join(OUTPUT_DIR, "openml_cash_records.json")
    save_json_atomic(records, full_file, indent=2)
    log(f"  [✅ 最终输出] {full_file} ({len(records)} 条)")

    # 2. 保存为 CSV（方便查看）
    csv_records = []
    for r in records:
        csv_records.append({
            'algorithm': r['algorithm'],
            'performance_score': r['performance_score'],
            'metric': r['metric'],
            'task_type': r['task_type'],
            'dataset_id': r['dataset_id'],
            'config_preview': json.dumps(r['configuration'], ensure_ascii=False)[:200],
        })

    csv_file = os.path.join(PIPELINE_OUTPUT_DIR, "cash_records.csv")
    pd.DataFrame(csv_records).to_csv(csv_file, index=False)
    log(f"  [保存] {csv_file}")

    # 3. 汇总统计
    n_datasets = len(set(r['dataset_id'] for r in records))
    n_algorithms = len(set(r['algorithm'] for r in records))
    n_metrics = len(set(r['metric'] for r in records))

    summary = {
        'total_records': len(records),
        'n_datasets': n_datasets,
        'n_algorithms': n_algorithms,
        'n_metrics': n_metrics,
        'algorithms': sorted(list(set(r['algorithm'] for r in records))),
        'metrics': sorted(list(set(r['metric'] for r in records))),
        'task_types': sorted(list(set(r['task_type'] for r in records))),
        'records_per_metric': {m: len(g) for m, g in metric_groups.items()},
        'build_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': 'openml',
    }

    summary_file = os.path.join(PIPELINE_OUTPUT_DIR, "cash_summary.json")
    save_json_atomic(summary, summary_file, indent=2)
    log(f"  [保存汇总] {summary_file}")

    log(f"\n  {'='*50}")
    log(f"  CASH 数据汇总")
    log(f"  {'='*50}")
    log(f"    总记录数:     {summary['total_records']}")
    log(f"    数据集数量:   {summary['n_datasets']}")
    log(f"    算法数量:     {summary['n_algorithms']}")
    log(f"    指标数量:     {summary['n_metrics']}")
    log(f"    任务类型:     {summary['task_types']}")
    log(f"    指标分布:")
    for m, cnt in sorted(summary['records_per_metric'].items()):
        log(f"      {m}: {cnt}")
    log(f"  {'='*50}")

    return summary


# ===================================================================
# Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description='CASH 格式数据构建')
    parser.add_argument('--quick', action='store_true',
                       help='快速测试模式：只处理前 1000 条记录')
    args = parser.parse_args()

    log("=" * 60)
    log("CASH 格式数据构建 — d_build_cash_format.py")
    if args.quick:
        log("  *** 快速测试模式 ***")
    log(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)
    log(f"输出目录: {OUTPUT_DIR}")
    # 自动保存日志文件
    setup_log_file("d_build_cash_format")
    log()

    # Step 1: 加载数据
    df = load_evaluations_with_params()
    if df.empty:
        log("[错误] 无数据输入！请先运行 b_fetch_evaluations.py")
        sys.exit(1)

    # Step 2: 构建 CASH 记录
    records = build_cash_records(df, quick=args.quick)
    if not records:
        log("[错误] 未生成任何 CASH 记录")
        sys.exit(1)

    # Step 3: 指标优先级过滤 — 每个 (dataset, algorithm) 只保留最高优先级指标
    log(f"\n{'='*60}")
    log("[Step 3/5] 按指标优先级过滤...")
    log(f"{'='*60}")
    records = select_best_metric_per_pair(records)

    # Step 4: 去重
    records = deduplicate_records(records)

    # Step 5: 按指标分组
    metric_groups = partition_by_metric(records)

    # Step 6: 保存输出
    save_cash_output(records, metric_groups)

    log(f"\n[完成] CASH 数据构建结束: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if args.quick:
        log("[快速测试通过] d_build_cash_format.py 基本功能正常！")
    log(f"[提示] 运行 e_view_statistics.py 查看统计数据")


if __name__ == '__main__':
    main()
