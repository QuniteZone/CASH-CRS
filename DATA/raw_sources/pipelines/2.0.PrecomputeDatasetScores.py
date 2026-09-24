"""
2.0.PrecomputeDatasetScores.py — 预计算数据集原始得分（XGBoost + RandomForest）

【功能概述】
对每个数据集运行 XGBoost 和 RandomForest 两种默认模型的评估，将它们的平均
原始得分作为该数据集的"难度系数"（difficulty_score）的原始值。
输出保存在 dataset_raw_scores.json 中，供 2.1.ProcessRecordData.py 读取并归一化。

【核心变更 — 多指标评估】
与旧版的根本区别：旧版为每个 dataset_id 只选一个最优指标来计算原始得分，
新版对每个数据集的**全部指标**分别计算原始得分。
例如 cpu_act_761 同时有 f1_macro / roc_auc / r2 三个指标，新版分别算出
三个 raw_score，各自对应一个 difficulty_score。

【核心流程】
Phase 1 — 构建 dataset → 多指标映射
  通过 build_dataset_metric_from_raw(use_filtered=True) 遍历 6 个过滤后源 JSON
  （1*_Filtered.json），返回每个 dataset_id 的**全部**指标信息。
  （旧版只选出优先级最高的一个指标）

Phase 2 — 加载缓存 / 确定需要计算的数据集
  对比每个 dataset 的 metrics 集合：
  - 全部指标在缓存中且 force_recompute=False → 跳过（使用缓存）
  - 任一指标缺失或 force_recompute=True → 重新计算整个数据集

Phase 3 — 并行评估（多指标）
  使用 ProcessPoolExecutor 并行执行 _evaluate_single_dataset，
  每个数据集内模型只训练一次，但对每个指标分别评分。
  每完成 20 个保存一次缓存（容错设计），每 5% 打印进度

Phase 4 — 保存结果（多指标结构）
  最终保存到 dataset_raw_scores.json，每个数据集下包含 metrics 子字典：
  {dataset_id: {task_type, metrics: {metric_name: {raw_score, ...}}}}

【数据源变更】
  改用 1.3.FilterRecords.py 过滤后的数据：
  tools/*/data/1*.json → DATA/raw_sources/data/1*_Filtered.json
  已剔除 36 个混合类型 / 记录不足的数据集。

【实现逻辑】
- _evaluate_single_dataset() 内部流程：
  1. 读取 CSV → 2. 任务类型检测（nunique < 20 = classification）→
  3. 预处理（preprocess_data）→ 4. 实例化 XGBoost + RandomForest →
  5. 对每个指标：校验兼容性 → 多种子 train_test_split 评估 →
     每个模型取 avg_score 的均值作为 raw_score
- 不做归一化处理：归一化由下游 2.1 统一完成（保证与配置记录使用相同的归一化参考系）
- 使用 XGBoost + RandomForest 两种模型均值，减少单一模型偏差
- 使用 ProcessPoolExecutor 并行，默认最多 64 个 worker

【设计决策】
1. 不做归一化处理 —— 归一化由下游 2.1.ProcessRecordData.py 统一完成。
   这样做的原因：
   - difficulty_score 和配置记录的 NormalizedPerformanceScore 必须在完全相同的
     归一化参考系下可比（使用 config_raw_scores 推导 IRQ fence / min / max）
   - 如果 2.0 就做归一化，2.1 还要再做一次，两次归一化的参数可能不同，导致指标不可比

2. 使用 XGBoost + RandomForest 两种模型的均值，而非单一模型：
   - 减少单一模型的偏差（bias）
   - 两种模型代表了不同的归纳偏好（boosting vs bagging）
   - 如果其中一种模型失败（如 OOM），另一种仍可提供有效得分

3. 使用 ProcessPoolExecutor 并行计算：
   - 每个数据集独立评估，天然可并行
   - 受 CPU 核心数和内存限制，默认最多 64 并行

4. Metric 类型驱动归一化策略：
   - r2: 直接截断负值（< 0 设为 0）
   - neg_log_loss / neg_rmse: IQR 去异常值 + min-max 归一化
   - other（accuracy, f1 等）: 直接保留原始值

【数据流】
  过滤后源 JSON（6 个） → build_dataset_metric_from_raw(use_filtered=True)
                                                       ↓
  {dataset_id: {metrics: {metric_name: metric_info}}} → metric_cache
                                                       ↓
  每个 dataset_id 的 CSV  ← 并行 _evaluate_single_dataset()
                                       ↓
  {dataset_id: {task_type, metrics: {metric_name: {raw_score, ...}}}}
                                       ↓
                              → dataset_raw_scores.json
                                       ↓
                          2.1.ProcessRecordData.py 读取并归一化

【流程】
  1. 从 6 个过滤后源 JSON（1*_Filtered.json）读取配置记录
  2. 为每个 dataset_id 构建全部指标的 metric_info 映射
  3. 并行运行 XGBoost + RandomForest，对每个指标分别评分
  4. 保存多指标原始得分到 dataset_raw_scores.json


nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
PYTHONUNBUFFERED=1 \
python 2.0.PrecomputeDatasetScores.py > "../data/2.0.PrecomputeDatasetScores.py.log" 2>&1 &


查看日志情况
tail -50f "../data/2.0.PrecomputeDatasetScores.py.log"

查询并杀死进程
ps aux | grep "2.0.PrecomputeDatasetScores"
pkill -f "2.0.PrecomputeDatasetScores"
"""

import json
import os
import time
import sys
import traceback
import logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

# 从 _pipeline_common 导入共享工具函数
# _PROJECT_ROOT: 项目根目录绝对路径
# OUTPUT_DIR: 输出目录 DATA/raw_sources/data
# SourceRecordDatasetsPathLists: 6 个原始源 JSON 文件的路径列表
# SourceRecordDatasetsPathLists_Filtered: 6 个过滤后源 JSON 文件的路径列表
# is_lower_better: 判断指标是否"越小越好"
# get_metric_priority: 获取指标优先级（数字越小越优先）
# select_best_metric: 从多个指标中选出优先级最高的
# _classify_metric: 将指标分为 r2 / neg_log_loss / neg_rmse / other 四类
# iqr_lower_fence: 计算 IQR 下界（Q1 - 3*IQR），用于异常值过滤
# _save_cache_atomic: 原子写入 JSON 缓存文件（先写 tmp 再 rename）
# log: 带时间戳的打印函数
# build_dataset_metric_from_raw: 从原始/过滤后源 JSON 构建 dataset_id → metric_info 映射
from _pipeline_common import (
    _PROJECT_ROOT, OUTPUT_DIR, SourceRecordDatasetsPathLists, SourceRecordDatasetsPathLists_Filtered,
    is_lower_better, get_metric_priority, select_best_metric,
    _classify_metric, iqr_lower_fence,
    _save_cache_atomic, log,
    build_dataset_metric_from_raw,
)


# ===================================================================
# 配置
# ===================================================================

# SourceDatasets 目录：存放所有数据集的 CSV 文件
SOURCE_DATASETS_DIR = os.path.join(_PROJECT_ROOT, "DATA/SourceDatasets")

# 输出文件：预计算得到的数据集原始得分（多指标结构）
# {dataset_id: {task_type, metrics: {metric_name: {raw_score, ...}}}}
DATASET_RAW_SCORES_FILE = os.path.join(OUTPUT_DIR, "dataset_raw_scores.json")


# ===================================================================
# 单个数据集评估（对全部指标分别评分）
# ===================================================================

def _evaluate_single_dataset(dataset_id, source_dir, metric_cache_item):
    """
    对单个数据集运行 XGBoost + RandomForest 默认参数评估。

    与旧版的关键区别：
      - metric_cache_item 包含该数据集**全部**指标的 metric_info
      - 模型只训练一次，然后对每个指标分别评分
      - 返回结果按指标名组织

    Parameters
    ----------
    dataset_id : str
        数据集唯一标识符（也是 CSV 文件名，不含扩展名）
    source_dir : str
        CSV 文件所在目录
    metric_cache_item : dict
        从 build_dataset_metric_from_raw() 获取的该数据集的全部指标信息：
        {'metrics': {metric_name: {metric_name, metric_type, lower_better, config_raw_scores}}}

    Returns
    -------
    tuple: (dataset_id, result_dict or None, error_str or None)
        result_dict 结构:
        {
            "task_type": "classification|regression",
            "metrics": {
                metric_name: {
                    "raw_score": float,
                    "metric_type": str,
                    "lower_better": bool,
                    "n_evaluations": int,
                    "details": dict,
                },
                ...
            }
        }
    """
    # ---- Step 1: 读取 CSV ----
    csv_path = os.path.join(source_dir, f"{dataset_id}.csv")
    if not os.path.exists(csv_path):
        return dataset_id, None, f"CSV 文件不存在: {csv_path}"

    try:
        df = pd.read_csv(csv_path)
        if df.shape[0] < 10:
            return dataset_id, None, f"行数不足 ({df.shape[0]} < 10)"

        # ---- Step 2: 任务类型检测 ----
        y_raw = df.iloc[:, -1]
        is_classification = int(pd.Series(y_raw).nunique()) < 20
        task_type = "classification" if is_classification else "regression"

        # ---- Step 3: 预处理（只做一次） ----
        from Utils.algorithm_evaluator import preprocess_data, evaluate_model
        from Utils.algorithm_registry import instantiate_model
        from Utils.config_loader import load_config

        cfg = load_config()
        ev_cfg = cfg.get("datasets", {}).get("difficulty_evaluation", {}).get("EVmodel_config", {})
        seeds = ev_cfg.get("seeds", [42, 7, 15])
        test_size = ev_cfg.get("test_size", 0.2)

        X, y = preprocess_data(df, is_classification)
        if X.shape[0] == 0 or (hasattr(y, '__len__') and len(y) == 0):
            return dataset_id, None, "预处理后数据为空"

        # ---- Step 4: 实例化模型（只做一次） ----
        xgb_params = ev_cfg.get("XGBoost", {})
        rf_params = ev_cfg.get("RandomForest", {})

        xgb_model = instantiate_model("xgboost", xgb_params, is_classification, n_features=X.shape[1])
        rf_model = instantiate_model("random_forest", rf_params, is_classification, n_features=X.shape[1])

        if xgb_model is None:
            return dataset_id, None, "XGBoost 实例化失败"
        if rf_model is None:
            return dataset_id, None, "RandomForest 实例化失败"

        # ---- Step 5: 对每个指标执行评估 ----
        logging.getLogger("Utils.algorithm_evaluator").setLevel(logging.WARNING)

        metrics_dict = metric_cache_item.get('metrics', {})
        result_metrics = {}

        for metric_name, minfo in metrics_dict.items():
            _metric_type = minfo["metric_type"]
            _is_clf_metric = _metric_type in ("other", "neg_log_loss")
            _is_reg_metric = _metric_type in ("r2", "neg_rmse")

            # 校验兼容性
            if is_classification and _is_reg_metric:
                metric_effective = None  # 降级：分类任务配了回归指标
            elif not is_classification and _is_clf_metric:
                metric_effective = None  # 降级：回归任务配了分类指标
            else:
                metric_effective = minfo

            metric_used = metric_effective["metric_name"] if metric_effective else (
                f"default_{'f1' if is_classification else 'mae'}"
            )

            _final_mtype = (
                metric_effective["metric_type"] if metric_effective
                else ("default_clf" if is_classification else "default_reg")
            )

            xgb_result = evaluate_model(xgb_model, X, y, is_classification,
                                         seeds=seeds, test_size=test_size,
                                         _suppress_log=True, metric_name=metric_used)
            rf_result = evaluate_model(rf_model, X, y, is_classification,
                                        seeds=seeds, test_size=test_size,
                                        _suppress_log=True, metric_name=metric_used)

            # 汇总
            eval_details = {}
            raw_scores = []
            for name, result in [("xgboost", xgb_result), ("random_forest", rf_result)]:
                if result.get("status") == "completed":
                    avg = result.get("avg_score", 0.0)
                    raw_scores.append(avg)
                    eval_details[name] = {
                        "avg": round(avg, 6),
                        "std": round(result.get("std_score", 0.0), 6),
                        "metric": metric_used,
                        "training_time_s": result.get("training_time_s", None),
                    }
                else:
                    eval_details[name] = {
                        "avg": None,
                        "metric": metric_used,
                        "error": result.get("error", "unknown")[:200],
                    }

            if not raw_scores:
                log(f"    [警告] {dataset_id}/{metric_name}: 两个模型均失败，跳过该指标")
                continue

            raw_mean = round(float(np.mean(raw_scores)), 6)
            result_metrics[metric_name] = {
                "raw_score": raw_mean,
                "metric_type": _final_mtype,
                "lower_better": minfo.get("lower_better", True),
                "n_evaluations": len(raw_scores),
                "details": eval_details,
            }

        if not result_metrics:
            return dataset_id, None, "所有指标评估均失败"

        logging.getLogger("Utils.algorithm_evaluator").setLevel(logging.INFO)

        return dataset_id, {
            "task_type": task_type,
            "metrics": result_metrics,
        }, None

    except Exception as e:
        return dataset_id, None, traceback.format_exc()


# ===================================================================
# 主流程
# ===================================================================

def precompute_all_dataset_scores(force_recompute=False):
    """
    【主流程】预计算所有数据集的 XGBoost/RF 原始得分（多指标版）。

    【完整流程】
    Phase 1 — 构建 dataset → 多指标映射
      build_dataset_metric_from_raw(use_filtered=True) 遍历 6 个过滤后源 JSON，
      返回每个 dataset_id 的**全部**指标映射
      {dataset_id: {metrics: {metric_name: {metric_name, metric_type, ...}}}}

    Phase 2 — 加载缓存 / 确定需要计算的数据集
      从 dataset_raw_scores.json 加载已有结果（多指标结构），
      对比每个 dataset 的 metrics 集合：
        - 如果全部指标在缓存中且 force_recompute=False，跳过（用缓存）
        - 如果任一指标缺失或 force_recompute=True，重新计算
      增量更新：只需重算指标集合有变化的数据集。

    Phase 3 — 并行评估（多指标）
      使用 ProcessPoolExecutor 并行执行 _evaluate_single_dataset，
      每个数据集内模型只训练一次，对全部指标分别评分。
      每完成 20 个保存一次缓存，每 5% 打印进度（含速度、ETA、失败数）。

    Phase 4 — 保存结果（多指标结构）
      最终保存到 dataset_raw_scores.json，打印得分统计分布。

    Parameters
    ----------
    force_recompute : bool
        是否强制重新计算所有数据集（忽略缓存）。
    """
    from Utils.config_loader import load_config
    cfg = load_config()
    enabled = cfg.get("datasets", {}).get("difficulty_evaluation", {}).get("enabled", True)
    if not enabled:
        log("[*] 难度系数评估已禁用 (difficulty_evaluation.enabled=false)，跳过。")
        return

    # ==================================================================
    # Step 1: 构建 dataset → metric_info 映射（多指标）
    # ==================================================================
    log("")
    log("=" * 55)
    log("[*] 2.0 预计算数据集原始得分: 构建 dataset → metric 映射 ...")

    # build_dataset_metric_from_raw(use_filtered=True):
    # 1. 遍历 6 个过滤后源 JSON（1*_Filtered.json）
    # 2. 对每条记录按 (dataset_id, metric) 分组
    # 3. 返回 {dataset_id: {metrics: {metric_name: {metric_type, lower_better, config_raw_scores}}}}
    metric_cache = build_dataset_metric_from_raw(use_filtered=True)
    all_dataset_ids = set(metric_cache.keys())
    if not all_dataset_ids:
        log("[!] 未找到任何数据集，跳过。")
        return

    # ==================================================================
    # Step 2: 加载缓存 / 计算原始得分
    # ==================================================================
    raw_scores = {}

    # 尝试从 dataset_raw_scores.json 加载缓存
    if not force_recompute and os.path.exists(DATASET_RAW_SCORES_FILE):
        try:
            with open(DATASET_RAW_SCORES_FILE, 'r', encoding='utf-8') as f:
                raw_scores = json.load(f)
            # 清除缓存中不属于当前数据集名单的脏数据（如旧版未过滤的条目）
            stale_keys = set(raw_scores.keys()) - all_dataset_ids
            for k in stale_keys:
                del raw_scores[k]
            if stale_keys:
                log(f"    [缓存] 清除 {len(stale_keys)} 个陈旧数据集缓存")
            log(f"    [缓存] 从缓存加载: {len(raw_scores)} 个数据集的原始得分")
        except Exception as e:
            log(f"    [缓存] 读取失败 ({e})，重新计算...")
            raw_scores = {}

    # 确定哪些数据集需要重新计算：
    # 条件：不在缓存中，或任一指标在缓存中缺失
    need_compute = []
    for ds_id in sorted(all_dataset_ids):
        if ds_id in raw_scores:
            cached_metrics = raw_scores[ds_id].get("metrics", {})
            current_metrics = metric_cache[ds_id].get("metrics", {})
            all_cached = all(m_name in cached_metrics for m_name in current_metrics)
            if all_cached and not force_recompute:
                continue
        need_compute.append(ds_id)

    failed = set()

    if need_compute:
        ev_cfg = cfg.get("datasets", {}).get("difficulty_evaluation", {}).get("EVmodel_config", {})
        n_total = len(need_compute)
        n_workers = min(n_total, ev_cfg.get("parallel_workers", 64))
        log(f"    [计算] 需要预计算 {n_total} 个数据集 "
            f"(并行 {n_workers} workers)...")
        compute_start = time.time()
        n_done = 0
        n_fail = 0

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(
                    _evaluate_single_dataset, ds_id, SOURCE_DATASETS_DIR, metric_cache[ds_id]
                ): ds_id
                for ds_id in need_compute
            }
            for future in as_completed(futures):
                ds_id, result, error = future.result()
                n_done += 1
                if result is not None:
                    raw_scores[ds_id] = result
                else:
                    failed.add(ds_id)
                    n_fail += 1
                    if n_fail <= 10:
                        log(f"    [!] [{n_done}/{n_total}] {ds_id}: "
                            f"{error[:200] if error else '未知'}")

                if n_done % max(1, n_total // 20) == 0 or n_done == n_total:
                    elapsed = time.time() - compute_start
                    speed = n_done / (elapsed + 1e-6)
                    eta = (n_total - n_done) / speed if speed > 0 else 0
                    log(f"    [进度] {n_done * 100 / n_total:5.1f}%  |  "
                        f"{n_done}/{n_total}  |  "
                        f"{speed:.1f} ds/s  |  "
                        f"已耗时 {elapsed:.0f}s  |  "
                        f"ETA {eta:.0f}s  |  失败 {n_fail}")

                if n_done % 20 == 0:
                    _save_cache_atomic(raw_scores, DATASET_RAW_SCORES_FILE)

        _save_cache_atomic(raw_scores, DATASET_RAW_SCORES_FILE)

        elapsed = time.time() - compute_start
        log(f"    [完成] 预计算完成! 成功 {len(raw_scores)}, "
            f"失败 {len(failed)}, 总耗时 {elapsed:.0f}s")
    else:
        log(f"    [缓存] 所有 {len(all_dataset_ids)} 个数据集已缓存，无需重新计算。")

    # ---- 统计输出（多指标展开） ----
    scores_list = []
    for v in raw_scores.values():
        if isinstance(v, dict) and "metrics" in v:
            for minfo in v["metrics"].values():
                if isinstance(minfo, dict) and "raw_score" in minfo:
                    scores_list.append(minfo["raw_score"])
    if scores_list:
        scores_arr = np.array(scores_list)
        metric_counts = [len(v.get("metrics", {})) for v in raw_scores.values() if isinstance(v, dict)]
        log(f"    [多指标] 指标分布: 单指标 {metric_counts.count(1)} 个, "
            f"多指标 {sum(1 for c in metric_counts if c > 1)} 个数据集")
        log(f"    [分布] 原始得分 (未归一化):  "
            f"mean={scores_arr.mean():.4f}  "
            f"std={scores_arr.std():.4f}  "
            f"min={scores_arr.min():.4f}  "
            f"p25={np.percentile(scores_arr,25):.4f}  "
            f"p50={np.percentile(scores_arr,50):.4f}  "
            f"p75={np.percentile(scores_arr,75):.4f}  "
            f"max={scores_arr.max():.4f}")

    log(f"")
    log(f"[完成] 原始得分已保存至: {DATASET_RAW_SCORES_FILE}")
    total_metrics = sum(len(v.get("metrics", {})) for v in raw_scores.values() if isinstance(v, dict))
    log(f"       共 {len(raw_scores)} 个数据集, {total_metrics} 个指标评估项, 失败 {len(failed)} 个")
    if failed:
        log(f"       失败列表: {sorted(failed)}")


if __name__ == "__main__":
    precompute_all_dataset_scores()
    log("数据集原始得分预计算已圆满完成！")
