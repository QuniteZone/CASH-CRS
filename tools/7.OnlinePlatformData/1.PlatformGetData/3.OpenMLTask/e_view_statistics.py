"""
e_view_statistics.py — OpenML CASH 数据统计查看脚本

【功能概述】
对完整 OpenML → CASH 数据获取管线进行统计和可视化汇总。
展示数据集数量、算法覆盖、指标分布、性能范围等关键统计信息。

【使用方式】
python e_view_statistics.py

【输出】
- 控制台打印完整统计报告
- cash_openml_data/temp/pipeline_output/stats_report.json — 🔄 统计报告 JSON
"""

import sys
import os
import argparse

_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _openml_common import *
from collections import defaultdict


def load_cash_records() -> list:
    """加载 CASH 格式记录"""
    log("=" * 60)
    log("[加载] CASH 数据...")
    log("=" * 60)

    # 尝试多个可能的路径
    candidates = [
        os.path.join(OUTPUT_DIR, "openml_cash_records.json"),
        os.path.join(PIPELINE_OUTPUT_DIR, "merged_evaluations.json"),
    ]

    for path in candidates:
        data = load_json_if_exists(path)
        if data:
            log(f"  加载成功: {path}")
            return list(data.values())[0] if isinstance(data, dict) and not isinstance(data, list) else data

    log("  [错误] 未找到 CASH 数据文件")
    log("  请先运行 d_build_cash_format.py")
    return []


def compute_statistics(records: list) -> dict:
    """计算全面统计信息

    Args:
        records: CASH 格式记录列表

    Returns:
        统计信息字典
    """
    log("\n" + "=" * 60)
    log("[统计] 计算统计信息...")
    log("=" * 60)

    if not records:
        log("  [错误] 无数据")
        return {}

    n_total = len(records)

    # 基本计数
    datasets = set()
    algorithms = set()
    metrics = set()
    task_types = set()
    config_counts = defaultdict(int)
    records_with_config = 0

    for r in records:
        datasets.add(r['dataset_id'])
        algorithms.add(r['algorithm'])
        metrics.add(r['metric'])
        task_types.add(r['task_type'])
        if r.get('configuration') and len(r['configuration']) > 0:
            records_with_config += 1
            # 统计算法使用的配置（取算法前5位作为分组）
            algo_short = r['algorithm'].split('.')[-1] if '.' in r['algorithm'] else r['algorithm']
            config_counts[algo_short] += 1

    # 性能统计（按指标分组）
    perf_by_metric = defaultdict(list)
    for r in records:
        perf_by_metric[r['metric']].append(r['performance_score'])

    perf_stats = {}
    for metric, scores in perf_by_metric.items():
        scores_arr = np.array(scores)
        perf_stats[metric] = {
            'count': len(scores),
            'min': float(np.min(scores_arr)),
            'max': float(np.max(scores_arr)),
            'mean': float(np.mean(scores_arr)),
            'median': float(np.median(scores_arr)),
            'std': float(np.std(scores_arr)),
        }

    # 按 (dataset, algorithm) 统计
    da_pairs = set()
    for r in records:
        da_pairs.add((r['dataset_id'], r['algorithm']))

    # 各算法的记录数
    algo_record_counts = defaultdict(int)
    for r in records:
        algo_short = r['algorithm'].split('.')[-1] if '.' in r['algorithm'] else r['algorithm']
        algo_record_counts[algo_short] += 1

    # 各数据集的记录数
    dataset_record_counts = defaultdict(int)
    for r in records:
        dataset_record_counts[r['dataset_id']] += 1

    stats = {
        'total_records': n_total,
        'n_datasets': len(datasets),
        'n_algorithms': len(algorithms),
        'n_metrics': len(metrics),
        'n_task_types': len(task_types),
        'n_dataset_algorithm_pairs': len(da_pairs),
        'records_with_config': records_with_config,
        'config_coverage_pct': round(100.0 * records_with_config / n_total, 2) if n_total > 0 else 0,
        'task_types': sorted(list(task_types)),
        'metrics': sorted(list(metrics)),
        'metrics_sample_data': {
            m: {
                'min': ps['min'],
                'max': ps['max'],
                'mean': round(ps['mean'], 4),
                'median': round(ps['median'], 4),
                'std': round(ps['std'], 4),
                'count': ps['count'],
            }
            for m, ps in sorted(perf_stats.items())
        },
        'top_algorithms': sorted(
            [{'algorithm': a, 'count': c} for a, c in algo_record_counts.items()],
            key=lambda x: -x['count']
        )[:20],
        'top_datasets': sorted(
            [{'dataset': d, 'count': c} for d, c in dataset_record_counts.items()],
            key=lambda x: -x['count']
        )[:20],
        'computation_time': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    return stats


def print_report(stats: dict):
    """打印统计报告"""
    log("\n" + "=" * 70)
    log("  OpenML → CASH 数据统计报告")
    log("=" * 70)

    if not stats:
        log("  (无数据)")
        return

    log(f"\n  📊 总体概览")
    log(f"  {'─'*50}")
    log(f"    总记录数:               {stats['total_records']:>10,}")
    log(f"    数据集数量:             {stats['n_datasets']:>10,}")
    log(f"    算法数量:               {stats['n_algorithms']:>10,}")
    log(f"    指标数量:               {stats['n_metrics']:>10,}")
    log(f"    任务类型:               {stats['n_task_types']:>10,}")
    log(f"    (dataset, algo) 组合数: {stats['n_dataset_algorithm_pairs']:>10,}")
    log(f"    含超参记录比例:         {stats['config_coverage_pct']:>9.2f}%")

    log(f"\n  🎯 任务类型")
    log(f"  {'─'*50}")
    for tt in stats['task_types']:
        log(f"    • {tt}")

    log(f"\n  📏 指标分布")
    log(f"  {'─'*50}")
    log(f"    {'指标':<30} {'记录数':<8} {'均值':<10} {'中位数':<10} {'范围':<20}")
    log(f"    {'─'*78}")
    for metric, data in stats['metrics_sample_data'].items():
        perf_range = f"[{data['min']:.3f}, {data['max']:.3f}]"
        log(f"    {metric:<30} {data['count']:<8} {data['mean']:<10.4f} {data['median']:<10.4f} {perf_range:<20}")

    log(f"\n  🏆 Top 10 算法（按记录数）")
    log(f"  {'─'*50}")
    for i, algo in enumerate(stats['top_algorithms'][:10], 1):
        log(f"    {i:>2}. {algo['algorithm']:<30} {algo['count']:>8,}")

    log(f"\n  💾 Top 10 数据集（按记录数）")
    log(f"  {'─'*50}")
    for i, ds in enumerate(stats['top_datasets'][:10], 1):
        log(f"    {i:>2}. {ds['dataset']:<40} {ds['count']:>8,}")

    log(f"\n  ⏱  统计生成时间: {stats['computation_time']}")
    log(f"  {'='*70}")


def save_report(stats: dict):
    """保存统计报告"""
    report_file = os.path.join(PIPELINE_OUTPUT_DIR, "stats_report.json")
    save_json_atomic(stats, report_file, indent=2)
    log(f"\n  [保存统计报告] {report_file}")


def main():
    parser = argparse.ArgumentParser(description='OpenML CASH 数据统计')
    parser.add_argument('--quick', action='store_true',
                       help='快速查看模式')
    args = parser.parse_args()

    log("=" * 60)
    log("OpenML CASH 数据统计 — e_view_statistics.py")
    if args.quick:
        log("  *** 快速查看模式 ***")
    log(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)
    # 自动保存日志文件
    setup_log_file("e_view_statistics")

    # 加载数据
    records = load_cash_records()
    if not records:
        sys.exit(1)

    # 统计
    stats = compute_statistics(records)
    if not stats:
        sys.exit(1)

    # 打印报告
    print_report(stats)

    # 保存
    save_report(stats)

    log(f"\n[完成] 统计结束: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if args.quick:
        log("[快速测试通过] e_view_statistics.py 基本功能正常！")


if __name__ == '__main__':
    main()
