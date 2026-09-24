#!/usr/bin/env python3
"""
读取 2.evaluation_results.json，打印 original_score vs avg_score 的对比结果。
直接运行即可查看全部 559 个配置的对比情况。

使用方法:
    cd experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/1.实现评估环境准确性评估/
    python 3.show_comparison.py
    python 3.show_comparison.py --source PMLB          # 只看某个来源
    python 3.show_comparison.py --top 20               # 只看差异最大的前 N 个
    python 3.show_comparison.py --sort diff            # 按差异排序
    python 3.show_comparison.py --sort original        # 按原始得分排序
"""

import json
import argparse
import sys
from collections import defaultdict

RESULTS_FILE = "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/1.实现评估环境准确性评估/2.evaluation_results.json"


def load_results(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["evaluation_results"], data.get("meta", {})


def safe(val, default=0.0):
    """将 None 或非数值替换为 default"""
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def print_line(char="-", width=160):
    print(char * width)


def print_header():
    print_line()
    print(
        f"{'#':>4s}  {'config_id':>36s}  {'source':>16s}  {'algorithm':>20s}  "
        f"{'dataset':>36s}  {'task':>5s}  {'metric':>12s}  {'original':>12s}  {'re-eval':>10s}  "
        f"{'diff':>12s}  {'status':>8s}"
    )
    print_line()


def print_row(i, cfg, max_id=36, max_ds=36):
    config_id = cfg["config_id"][:max_id]
    dataset = cfg.get("dataset_name", "?")[:max_ds]
    algo = cfg.get("algorithm", "?")[:20]
    source = cfg.get("kb_source", "?")[:16]
    task = cfg.get("task_type", "?")[:5]
    metric = cfg.get("matching_metric") or cfg.get("original_metric", "?")
    metric = metric[:12]
    orig = safe(cfg.get("original_score"))
    reval = safe(cfg.get("avg_score"))
    diff = safe(cfg.get("score_diff"))
    status = cfg.get("status", "?")[:8]

    print(
        f"{i:>4d}  {config_id:>36s}  {source:>16s}  {algo:>20s}  "
        f"{dataset:>36s}  {task:>5s}  {metric:>12s}  {orig:>12.6f}  {reval:>10.6f}  "
        f"{diff:>12.6f}  {status:>8s}"
    )


def print_summary_by_source(results):
    """按来源打印汇总统计"""
    by_source = defaultdict(list)
    for cfg in results:
        by_source[cfg.get("kb_source", "Unknown")].append(cfg)

    print("\n")
    print_line("=")
    print("  按来源统计")
    print_line("=")
    print(
        f"{'source':>20s}  {'count':>6s}  {'mean_orig':>12s}  {'mean_reval':>12s}  "
        f"{'mean_diff':>12s}  {'std_diff':>12s}  {'|diff|<0.1':>10s}  {'|diff|>1.0':>10s}"
    )
    print_line("-")
    for src in sorted(by_source.keys()):
        items = by_source[src]
        counts = len(items)
        mean_orig = sum(safe(c.get("original_score")) for c in items) / counts
        mean_reval = sum(safe(c.get("avg_score")) for c in items) / counts
        mean_diff = sum(safe(c.get("score_diff")) for c in items) / counts
        std_diff = (sum((safe(c.get("score_diff")) - mean_diff) ** 2 for c in items) / counts) ** 0.5
        near_count = sum(1 for c in items if abs(safe(c.get("score_diff"))) < 0.1)
        far_count = sum(1 for c in items if abs(safe(c.get("score_diff"))) > 1.0)
        print(
            f"{src:>20s}  {counts:>6d}  {mean_orig:>12.4f}  {mean_reval:>12.4f}  "
            f"{mean_diff:>12.4f}  {std_diff:>12.4f}  {near_count:>6d}/{counts:<4d}  {far_count:>6d}/{counts:<4d}"
        )
    print_line("-")

    # 总体
    total = len(results)
    mean_orig = sum(safe(c.get("original_score")) for c in results) / total
    mean_reval = sum(safe(c.get("avg_score")) for c in results) / total
    mean_diff = sum(safe(c.get("score_diff")) for c in results) / total
    std_diff = (sum((safe(c.get("score_diff")) - mean_diff) ** 2 for c in results) / total) ** 0.5
    near_total = sum(1 for c in results if abs(safe(c.get("score_diff"))) < 0.1)
    far_total = sum(1 for c in results if abs(safe(c.get("score_diff"))) > 1.0)
    print(
        f"{'TOTAL':>20s}  {total:>6d}  {mean_orig:>12.4f}  {mean_reval:>12.4f}  "
        f"{mean_diff:>12.4f}  {std_diff:>12.4f}  {near_total:>6d}/{total:<4d}  {far_total:>6d}/{total:<4d}"
    )
    print_line("=")


def print_summary_by_task(results):
    """按任务类型打印汇总"""
    by_task = defaultdict(list)
    for cfg in results:
        by_task[cfg.get("task_type", "Unknown")].append(cfg)

    print("\n")
    print_line("=")
    print("  按任务类型统计")
    print_line("=")
    print(
        f"{'task':>12s}  {'count':>6s}  {'mean_orig':>12s}  {'mean_reval':>12s}  "
        f"{'mean_diff':>12s}  {'std_diff':>12s}"
    )
    print_line("-")
    for task in sorted(by_task.keys()):
        items = by_task[task]
        counts = len(items)
        mean_orig = sum(safe(c.get("original_score")) for c in items) / counts
        mean_reval = sum(safe(c.get("avg_score")) for c in items) / counts
        mean_diff = sum(safe(c.get("score_diff")) for c in items) / counts
        std_diff = (sum((safe(c.get("score_diff")) - mean_diff) ** 2 for c in items) / counts) ** 0.5
        print(
            f"{task:>12s}  {counts:>6d}  {mean_orig:>12.4f}  {mean_reval:>12.4f}  "
            f"{mean_diff:>12.4f}  {std_diff:>12.4f}"
        )
    print_line("=")


def print_summary_by_metric(results):
    """按评分指标打印汇总"""
    by_metric = defaultdict(list)
    for cfg in results:
        m = cfg.get("matching_metric") or cfg.get("original_metric", "unknown")
        by_metric[m].append(cfg)

    print("\n")
    print_line("=")
    print("  按评分指标统计")
    print_line("=")
    print(
        f"{'metric':>16s}  {'count':>6s}  {'mean_orig':>12s}  {'mean_reval':>12s}  "
        f"{'mean_diff':>12s}  {'std_diff':>12s}"
    )
    print_line("-")
    for m in sorted(by_metric.keys()):
        items = by_metric[m]
        counts = len(items)
        mean_orig = sum(safe(c.get("original_score")) for c in items) / counts
        mean_reval = sum(safe(c.get("avg_score")) for c in items) / counts
        mean_diff = sum(safe(c.get("score_diff")) for c in items) / counts
        std_diff = (sum((safe(c.get("score_diff")) - mean_diff) ** 2 for c in items) / counts) ** 0.5
        print(
            f"{m:>16s}  {counts:>6d}  {mean_orig:>12.4f}  {mean_reval:>12.4f}  "
            f"{mean_diff:>12.4f}  {std_diff:>12.4f}"
        )
    print_line("=")


def print_failed(results):
    failed = [c for c in results if c.get("status") != "completed"]
    if not failed:
        return
    print("\n")
    print_line("=")
    print(f"  失败的配置 ({len(failed)} 个)")
    print_line("=")
    for i, cfg in enumerate(failed, 1):
        print(f"  {i:>3d}. {cfg['config_id'][:50]}  [{cfg.get('status', '?')}]  dataset={cfg.get('dataset_name','?')}")


def main():
    parser = argparse.ArgumentParser(description="查看 original_score vs avg_score 对比结果")
    parser.add_argument("--source", type=str, default=None, help="只显示指定来源 (如 PMLB, AutoSklearn, TabRepo)")
    parser.add_argument("--top", type=int, default=None, help="只显示差异最大的前 N 个")
    parser.add_argument("--sort", type=str, default=None,
                        choices=["diff", "original", "reval", "dataset", "source", "algo"],
                        help="排序方式")
    parser.add_argument("--failed", action="store_true", default=False, help="只显示失败的配置")
    parser.add_argument("--task", type=str, default=None, help="按任务类型过滤 (classification/regression)")
    parser.add_argument("--min-diff", type=float, default=None, help="最低差异值过滤")
    args = parser.parse_args()

    results, meta = load_results(RESULTS_FILE)
    print(f"\n  加载结果: {meta.get('description', '')}")
    print(f"  生成时间: {meta.get('generated_at', '')}")
    print(f"  总记录数: {len(results)}")

    # 过滤
    if args.source:
        results = [c for c in results if c.get("kb_source", "").lower() == args.source.lower()]
        print(f"  过滤后: source={args.source}, count={len(results)}")
    if args.task:
        results = [c for c in results if c.get("task_type", "").lower() == args.task.lower()]
        print(f"  过滤后: task={args.task}, count={len(results)}")

    completed = [c for c in results if c.get("status") == "completed"]
    failed = [c for c in results if c.get("status") != "completed"]

    if args.failed:
        print_failed(results)
        return

    # 按差异排序
    if args.sort == "diff":
        completed.sort(key=lambda c: abs(safe(c.get("score_diff"))), reverse=True)
    elif args.sort == "original":
        completed.sort(key=lambda c: safe(c.get("original_score")), reverse=True)
    elif args.sort == "reval":
        completed.sort(key=lambda c: safe(c.get("avg_score")), reverse=True)
    elif args.sort == "dataset":
        completed.sort(key=lambda c: c.get("dataset_name", ""))
    elif args.sort == "source":
        completed.sort(key=lambda c: c.get("kb_source", ""))
    elif args.sort == "algo":
        completed.sort(key=lambda c: c.get("algorithm", ""))
    else:
        # 默认按 diff 绝对值从大到小
        completed.sort(key=lambda c: abs(safe(c.get("score_diff"))), reverse=True)

    if args.min_diff is not None:
        completed = [c for c in completed if abs(safe(c.get("score_diff"))) >= args.min_diff]
        print(f"  过滤后: min_diff>={args.min_diff}, count={len(completed)}")

    show_count = args.top if args.top else len(completed)
    show_count = min(show_count, len(completed))

    # 按来源汇总
    print_summary_by_source(results)
    print_summary_by_task(results)
    print_summary_by_metric(results)

    # 打印配置明细
    print("\n")
    print_line("=")
    print(f"  配置明细 (显示 {show_count}/{len(completed)} 个完成项)")
    if failed:
        print(f"  注意: {len(failed)} 个配置评估失败，此处未显示 (使用 --failed 查看)")
    print_line("=")
    print_header()
    for i in range(show_count):
        print_row(i + 1, completed[i])

    print_line()
    print(f"  TOTAL: {len(results)} configs, {len(completed)} completed, {len(failed)} failed")
    print_line()


if __name__ == "__main__":
    main()
