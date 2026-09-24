"""
分析原始数据集：任务类型判定 + 来源归属 + 指标名称统计去重

使用 Utils/data_utils.py 中的工具函数进行分析。
由于当前环境的 openml 包不完整（缺少 datasets 子模块），
任务类型判定采用：指标名称推断 + CSV 目标列特征分析 的组合策略。
"""
import os
import json
import sys
from collections import defaultdict

# ── 项目根目录 ──────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "Utils"))

# ── 引入 data_utils.py 工具函数 ─────────────────────────────
from data_utils import get_dataset_series, dataset_id

# ── 源数据配置 ──────────────────────────────────────────────
SOURCE_NAMES = [
    "1.AutoSklearn",
    "2.ExploringOneMillion",
    "3.PMLB",
    "4.HPOBench",
    "5.TabRepo",
    "6.WHY",
]

SourceDatasetsPathLists = [
    os.path.join(_PROJECT_ROOT, "tools/1.AutoSklearn/data"),
    os.path.join(_PROJECT_ROOT, "tools/2.Exploring One Million/data"),
    os.path.join(_PROJECT_ROOT, "tools/3.PMLB/data"),
    os.path.join(_PROJECT_ROOT, "tools/4.HPOBench/data"),
    os.path.join(_PROJECT_ROOT, "tools/5.TabRepo/data"),
    os.path.join(_PROJECT_ROOT, "tools/6.why/data"),
]

New_JSON_LIST = [
    "1AutoSklearn.json",
    "1ExploringOne.json",
    "1PMLB.json",
    "1hpobench.json",
    "1TabRepo.json",
    "1WHY.json",
]

# ── 指标名称 → 任务类型 映射 ──────────────────────────────
CLASSIFICATION_METRICS = {
    "accuracy", "balanced_accuracy", "balanced",
    "f1", "f1_macro", "f1_micro", "f1_weighted",
    "precision", "precision_macro", "precision_micro", "precision_weighted",
    "recall", "recall_macro", "recall_micro", "recall_weighted",
    "average_precision", "roc_auc", "roc_auc_ovo", "roc_auc_ovr",
    "log_loss", "neg_log_loss", "log", "cross_entropy",
    "kappa", "matthews_correlation_coefficient",
    "jaccard", "jaccard_score",
}

REGRESSION_METRICS = {
    "r2", "r2_score",
    "mse", "mean_squared_error", "rmse", "neg_rmse", "root_mean_squared_error",
    "mae", "mean_absolute_error",
    "rmsle", "root_mean_squared_log_error",
    "mape", "mean_absolute_percentage_error",
    "spearman", "pearson",
    "explained_variance",
}


def infer_task_type_from_metric(metric_name):
    """根据指标名称推断任务类型。"""
    mn = metric_name.lower().strip()
    if mn in CLASSIFICATION_METRICS:
        return "classification"
    if mn in REGRESSION_METRICS:
        return "regression"
    return "unknown"


def infer_task_type_from_csv(csv_path, target_col_suffix=None):
    """
    尝试读取 CSV 的目标列，通过 unique 值数量辅助判断任务类型。
    返回 (task_type, reason, unique_count)。
    """
    import pandas as pd
    if not os.path.exists(csv_path):
        return None, "CSV文件不存在", None

    try:
        df = pd.read_csv(csv_path, nrows=50000)
        if df.empty:
            return None, "CSV为空", None

        # 目标列推断：优先使用最后一列
        col = df.columns[-1] if target_col_suffix is None else target_col_suffix
        if col not in df.columns:
            col = df.columns[-1]

        col_data = df[col]
        nunique = int(col_data.nunique())
        dtype = col_data.dtype.name

        if dtype == "object":
            return "classification", f"CSV(字符串目标列, {nunique}类)", nunique
        elif nunique <= 3:
            return "classification", f"CSV(目标列唯一值≤3, {nunique}类)", nunique
        else:
            return "regression", f"CSV(目标列高基数, {nunique}个唯一值)", nunique

    except Exception as e:
        return None, f"CSV读取失败: {e}", None


def load_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    all_source_datasets = {}    # source_name -> {dataset_id: task_info}
    all_source_metrics = {}     # source_name -> set of metric names
    all_dataset_summary = []    # 全局汇总行

    for idx, src_name in enumerate(SOURCE_NAMES):
        data_dir = SourceDatasetsPathLists[idx]
        json_path = os.path.join(data_dir, New_JSON_LIST[idx])

        if not os.path.exists(json_path):
            print(f"[跳过] {src_name}: {json_path} 不存在")
            continue

        print(f"\n{'='*70}")
        print(f"【{src_name}】")
        print(f"  数据目录: {data_dir}")
        print(f"{'='*70}")

        records = load_json(json_path)

        # ── 1. 提取不重复 dataset_id 及其指标 ──
        unique_datasets = set()
        dataset_metrics = defaultdict(set)   # dataset_id -> metrics
        dataset_algorithms = defaultdict(set) # dataset_id -> algorithms

        for rec in records:
            ds_id = rec.get("dataset_id", "")
            metric = rec.get("metric", "")
            algo = rec.get("algorithm", "")
            if ds_id:
                unique_datasets.add(ds_id)
                if metric:
                    dataset_metrics[ds_id].add(metric)
                if algo:
                    dataset_algorithms[ds_id].add(algo)

        # 源级别的指标去重
        src_metrics = set()
        for metrics_set in dataset_metrics.values():
            src_metrics.update(metrics_set)
        all_source_metrics[src_name] = src_metrics

        print(f"  总记录数: {len(records)}")
        print(f"  不重复数据集数: {len(unique_datasets)}")
        print(f"  不重复指标数: {len(src_metrics)}")
        print(f"  指标列表: {sorted(src_metrics)}")

        # ── 2. 任务类型分析 ──
        task_results = {}
        type_counts = defaultdict(int)
        metric_based_counts = defaultdict(int)

        for ds_id in sorted(unique_datasets):
            # 2a. 从该数据集用到的所有指标推断任务类型
            ds_metrics = dataset_metrics.get(ds_id, set())
            types_from_metrics = set()
            metric_evidence = []
            for m in ds_metrics:
                t = infer_task_type_from_metric(m)
                types_from_metrics.add(t)
                metric_evidence.append(f"{m}→{t}")

            # 2b. 从 CSV 辅助分析
            csv_path = os.path.join(data_dir, f"{ds_id}.csv")
            csv_type, csv_reason, csv_unique = infer_task_type_from_csv(csv_path)

            # 2c. 综合判定
            if len(types_from_metrics) == 1:
                verdict = list(types_from_metrics)[0]
                reason = f"指标推断({metric_evidence})"
            elif len(types_from_metrics) == 2 and "unknown" in types_from_metrics:
                known = [t for t in types_from_metrics if t != "unknown"]
                verdict = known[0]
                reason = f"指标推断(排除unknown后: {metric_evidence})"
            elif csv_type:
                verdict = csv_type
                reason = f"CSV分析({csv_reason})"
            else:
                verdict = "unknown"
                reason = "无法判定(无可用指标和CSV)"

            type_counts[verdict] += 1
            metric_based_counts[verdict] += 1

            series_name = get_dataset_series(ds_id + ".csv")

            info = {
                "dataset_id": ds_id,
                "series": series_name,
                "task_type": verdict,
                "reason": reason,
                "algorithms": sorted(dataset_algorithms[ds_id]),
                "metrics": sorted(ds_metrics),
                "csv_unique": csv_unique,
            }
            task_results[ds_id] = info
            all_dataset_summary.append(info)

        all_source_datasets[src_name] = task_results

        # ── 打印任务类型分布 ──
        print(f"\n  ── 任务类型分布 ──")
        for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"    {t}: {cnt} 个数据集")
        if not type_counts:
            print("    (无数据)")

        # ── 打印每个数据集的详情 ──
        print(f"\n  ── 数据集详情 ──")
        for ds_id, info in sorted(task_results.items()):
            _type = info["task_type"]
            _reason = info["reason"]
            _metrics = ", ".join(info["metrics"])
            _algos = ", ".join(info["algorithms"])
            _series = info["series"]
            print(f"  [{_type:15s}] {ds_id:48s}")
            print(f"   系列: {_series}")
            print(f"   判定依据: {_reason}")
            print(f"   算法数: {len(info['algorithms'])} → {_algos}")
            print(f"   指标: {_metrics}")
            print()

    # ══════════════════════════════════════════════════════════
    #  全局汇总报告
    # ══════════════════════════════════════════════════════════
    print("\n\n" + "█"*70)
    print("███  全局汇总报告")
    print("█"*70)

    # ── 各来源数据集数量 ──
    print(f"\n{'─'*70}")
    print("【1. 各来源数据集统计】")
    print(f"{'─'*70}")
    total_ds = 0
    for src_name in SOURCE_NAMES:
        if src_name in all_source_datasets:
            cnt = len(all_source_datasets[src_name])
            total_ds += cnt
            print(f"  {src_name:30s}: {cnt:4d} 个数据集")
    print(f"  {'─'*40}")
    print(f"  {'总计':30s}: {total_ds:4d} 个数据集")

    # ── 各来源指标名称 ──
    print(f"\n{'─'*70}")
    print("【2. 各来源指标名称（去重）】")
    print(f"{'─'*70}")
    all_metrics_global = set()
    for src_name in SOURCE_NAMES:
        if src_name in all_source_metrics:
            metrics = sorted(all_source_metrics[src_name])
            all_metrics_global.update(metrics)
            print(f"  {src_name:30s} ({len(metrics):2d}个): {metrics}")

    # ── 全局指标列表（去重） ──
    print(f"\n{'─'*70}")
    print(f"【3. 全局所有指标名称去重（共 {len(all_metrics_global)} 个）】")
    print(f"{'─'*70}")
    for m in sorted(all_metrics_global):
        origins = [s for s in SOURCE_NAMES
                   if s in all_source_metrics and m in all_source_metrics[s]]
        print(f"  {m:25s} → {', '.join(origins)}")

    # ── 全局任务类型分布 ──
    print(f"\n{'─'*70}")
    print("【4. 全局任务类型分布】")
    print(f"{'─'*70}")
    global_type_counts = defaultdict(int)
    for info in all_dataset_summary:
        global_type_counts[info["task_type"]] += 1
    for t, cnt in sorted(global_type_counts.items(), key=lambda x: -x[1]):
        print(f"  {t:20s}: {cnt:4d} 个数据集 ({cnt/total_ds*100:.1f}%)")

    # ── 各来源任务类型分布 ──
    print(f"\n{'─'*70}")
    print("【5. 各来源 × 任务类型 交叉分布】")
    print(f"{'─'*70}")
    all_types = sorted(global_type_counts.keys())
    header = f"{'来源':25s}" + "".join(f"{t:>15s}" for t in all_types) + f"{'总计':>8s}"
    print(f"  {header}")
    print(f"  {'─'*len(header)}")
    for src_name in SOURCE_NAMES:
        if src_name not in all_source_datasets:
            continue
        type_cnt = defaultdict(int)
        for info in all_source_datasets[src_name].values():
            type_cnt[info["task_type"]] += 1
        row = f"{src_name:25s}"
        for t in all_types:
            row += f"{type_cnt[t]:>15d}"
        row += f"{sum(type_cnt.values()):>8d}"
        print(f"  {row}")

    # ── 跨源数据集重叠分析 ──
    print(f"\n{'─'*70}")
    print("【6. 跨源数据集重叠分析】")
    print(f"{'─'*70}")
    all_ds_per_source = {src: set(all_source_datasets[src].keys())
                         for src in all_source_datasets}

    src_list = list(all_ds_per_source.keys())
    has_overlap = False
    for i in range(len(src_list)):
        for j in range(i + 1, len(src_list)):
            overlap = all_ds_per_source[src_list[i]] & all_ds_per_source[src_list[j]]
            if overlap:
                has_overlap = True
                print(f"  {src_list[i]} ∩ {src_list[j]}: {len(overlap)} 个")
                for ds in sorted(overlap):
                    print(f"    - {ds}")

    # ── 所有数据集全局列表 ──
    print(f"\n{'─'*70}")
    print("【7. 所有数据集全局详细列表】")
    print(f"{'─'*70}")
    # 按来源分组
    for src_name in SOURCE_NAMES:
        if src_name not in all_source_datasets:
            continue
        print(f"\n  ▶ {src_name}")
        for ds_id, info in sorted(all_source_datasets[src_name].items()):
            _type = info["task_type"]
            _metrics = ", ".join(info["metrics"])
            _series = info["series"]
            print(f"    [{_type:15s}] {ds_id:50s} 系列={_series:30s} 指标=[{_metrics}]")

    print(f"\n{'='*70}")
    print(f"分析完成！")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
