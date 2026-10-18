"""
2.0.PrecomputeDatasetScores.py — 预计算数据集原始得分（XGBoost + RandomForest）

【功能概述】
对每个数据集运行 XGBoost 和 RandomForest 两种默认模型的评估，将它们的平均
原始得分作为该数据集的"难度系数"（difficulty_score）的原始值。
输出保存在 dataset_raw_scores.json 中，供 2.1.ProcessRecordData.py 读取并归一化。

【评估协议 — 与 Baselines 保持完全一致】
本脚本**不再实现任何评估逻辑**，全部复用 Baselines 框架：
  Baselines/baselines/core/data.py     — load_csv_raw_dataset / preprocess_train_test
  Baselines/baselines/core/trainer.py  — train_model
  Baselines/baselines/core/types.py    — ExperimentConfig / RunJob
接入方式与 DATA/raw_sources/pipelines/9_01_data_balancing.py 相同：把
Baselines/ 插入 sys.path 后直接 import。

协议参数（与 baselines/evaluation/runner.py 的最终测试阶段一致）：
  - 数据集划分：load_csv_raw_dataset(seed=42, test_size=0.2) → dev 80% / test 20%
  - 预处理：preprocess_train_test 仅在 dev 80% 上 fit，再 transform test 20%
    （均值/众数填充 + IQR 裁剪 + 序数编码，无 StandardScaler、无 PCA）
  - 模型：build_model_from_config（经 train_model 内部调用），单 seed=42
  - 指标：train_model 一次训练返回全部指标字段
  - 不使用降采样、列数上限或任何数据规模阈值

【核心变更 — 多指标评估】
旧版为每个 dataset_id 只选一个最优指标来计算原始得分；新版对每个数据集的
**全部指标**分别计算原始得分。例如 cpu_act_761 同时有 f1_macro / roc_auc / r2
三个指标，新版分别算出三个 raw_score，各自对应一个 difficulty_score。

【核心流程】
Phase 1 — 构建 dataset → 多指标映射
  通过 build_dataset_metric_from_raw(use_filtered=True) 遍历过滤后源 JSON
  （1*_Filtered.json），返回每个 dataset_id 的**全部**指标信息。

Phase 2 — 加载缓存 / 确定需要计算的数据集
  缓存条目必须带有当前 protocol_version。旧评估器（Utils/algorithm_evaluator）
  产出的缓存结构合法但数值口径不同，会被 protocol_version 自动判为失效。

Phase 3 — 并行评估（多指标）
  ProcessPoolExecutor 并行执行 _evaluate_single_dataset。每个数据集内：
   1. 按指标适用的任务类型分组（metric_task_type）
   2. 每个任务组调用一次 load_csv_raw_dataset + preprocess_train_test
   3. 每个模型只训练一次，然后从 RunValue 中提取该组全部指标
  每完成 20 个保存一次缓存（容错设计），每 5% 打印进度。

Phase 4 — 保存结果（多指标结构）
  {dataset_id: {
      task_type, protocol_version, eval_protocol, unsupported_metrics,
      metrics: {metric_name: {
          raw_score, metric_type, lower_better, task_type,
          n_evaluations, protocol_version, details}}}}

【符号约定 — 必须与源记录保持一致】
raw_score 必须落在**源指标自身的量纲/极性**下，否则 2.1 的
normalize_difficulty_score 会用错的参考系：
  - neg_rmse / neg_log_loss : raw_score = -baselines 的正损失（负值）
  - rmse / mse / mae / log_loss : raw_score = baselines 的正损失（正值）
  - f1 / accuracy / roc_auc / r2 : raw_score = baselines 的指标值（正值）
若源指标在 Baselines 中没有对应实现（average_precision、balanced），
该指标会被记入 unsupported_metrics 并跳过，而不是用别的指标冒充。

【设计决策】
1. 不做归一化处理 —— 归一化由下游 2.1.ProcessRecordData.py 统一完成，
   保证 difficulty_score 与配置记录的 NormalizedPerformanceScore 使用
   完全相同的归一化参考系。
2. 使用 XGBoost + RandomForest 两种模型的均值，减少单一模型偏差。
3. 单 seed（42）—— 与 9_01_data_balancing.py / run_experiment 一致。

【数据流】
  过滤后源 JSON → build_dataset_metric_from_raw(use_filtered=True)
                                                       ↓
  {dataset_id: {metrics: {metric_name: metric_info}}} → metric_cache
                                                       ↓
  CSV → baselines.load_csv_raw_dataset(80/20) → preprocess_train_test
      → baselines.train_model(xgboost / random_forest)
                                                       ↓
  {dataset_id: {task_type, metrics: {metric_name: {raw_score, ...}}}}
                                                       ↓
                              → dataset_raw_scores.json
                                                       ↓
                          2.1.ProcessRecordData.py 读取并归一化

【运行方式】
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
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# 从 _pipeline_common 导入共享工具函数
# _PROJECT_ROOT: 项目根目录绝对路径
# OUTPUT_DIR: 输出目录 DATA/raw_sources/data
# metric_task_type: 按指标名推断适用的任务类型
# _save_cache_atomic: 原子写入 JSON 缓存文件（先写 tmp 再 rename）
# log: 带时间戳的打印函数
# build_dataset_metric_from_raw: 从源 JSON 构建 dataset_id → 全部指标映射
from _pipeline_common import (
    _PROJECT_ROOT, OUTPUT_DIR,
    metric_task_type,
    _save_cache_atomic, log,
    build_dataset_metric_from_raw,
)


# ===================================================================
# Baselines 评估框架接入
# ===================================================================
# 评估协议必须与 Baselines 完全一致（见文件头）。本文件只负责编排和
# "源指标名 → RunValue 字段"的映射，不重新实现划分/预处理/训练/指标计算。
_BASELINES_DIR = os.path.join(_PROJECT_ROOT, "Baselines")
if _BASELINES_DIR not in sys.path:
    sys.path.insert(0, _BASELINES_DIR)

from baselines.core.data import load_csv_raw_dataset, preprocess_train_test
from baselines.core.trainer import train_model
from baselines.core.types import ExperimentConfig, RunJob
from baselines.core.utils import enable_numpy_reproduce


# ===================================================================
# 配置
# ===================================================================

# SourceDatasets 目录：存放所有数据集的 CSV 文件
SOURCE_DATASETS_DIR = os.path.join(_PROJECT_ROOT, "DATA/SourceDatasets")

# 输出文件：预计算得到的数据集原始得分（多指标结构）
DATASET_RAW_SCORES_FILE = os.path.join(OUTPUT_DIR, "dataset_raw_scores.json")

# 与 9_01_data_balancing.py 的 random_state 及 run_experiment 的
# fold_index=0 保持一致：split_seed = 42 + 0。
EVAL_SEED = 42

# 与 baselines/evaluation/runner.py:34 的 test_size 一致（dev 80 / test 20）
EVAL_TEST_SIZE = 0.2

# 缓存协议版本：旧评估器（Utils/algorithm_evaluator）产出的缓存即使字段
# 齐全也必须重算，否则会静默沿用口径不同的 difficulty_score。
PROTOCOL_VERSION = f"baselines-core-dev80-test20-seed{EVAL_SEED}-v1"

# 参与评估的默认模型（与 run_experiment 的 config 字典格式一致）
MODEL_CHOICES = ("xgboost", "random_forest")

# RunJob.metric 只用于生成 RunValue.default（最小化损失），不影响返回的
# 各指标字段。这里取任务类型下最稳定的指标，绝不传 f1（多分类需 macro）。
DEFAULT_METRIC_BY_TASK = {"classification": "accuracy", "regression": "mse"}

# 源指标名 → (RunValue 字段, 符号)
# 符号 = 1 表示直接使用 baselines 的值，-1 表示取负（neg_* 指标）。
_BASELINE_FIELD_BY_METRIC = {
    # 分类
    "roc_auc": "roc_auc",
    "auc": "roc_auc",
    "f1": "f1",
    "f1_macro": "f1",
    "macro_f1": "f1",
    "macrof1": "f1",
    "accuracy": "accuracy",
    "acc": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "log_loss": "log_loss",
    "logloss": "log_loss",
    "log": "log_loss",
    # 回归
    "mse": "mse",
    "rmse": "rmse",
    "mae": "mae",
    "r2": "r2",
}


def _resolve_baseline_metric(metric_name):
    """把源指标名解析为 Baselines 的 (RunValue 字段, 符号)。

    ``neg_rmse`` / ``neg_log_loss`` 这类 sklearn 习惯的指标在源记录中
    存的是负值，而 Baselines 返回正的损失，因此需要取负才能与
    2.1 的 config_raw_scores 处于同一参考系。

    Returns
    -------
    (field, sign) 或 (None, 1.0)
        ``field`` 为 None 表示 Baselines 框架没有对应指标。
    """
    name = str(metric_name).strip().lower().replace("-", "_")
    sign = 1.0
    if name.startswith("neg_"):
        name = name[len("neg_"):]
        sign = -1.0

    field = _BASELINE_FIELD_BY_METRIC.get(name)
    if field is not None:
        return field, sign

    # 容错：未在映射表中的 macro f1 变体
    if name in ("f1_score", "f1macro"):
        return "f1", sign
    return None, sign


def _build_model_config(choice, params):
    """构造 train_model 可解析的配置字典。

    Baselines 的 ``_extract_model_params`` 同时支持
    ``{choice}__{param}`` 前缀，因此无需构造 ConfigSpace.Configuration。
    ``random_state`` 由 build_model_from_config 用统一 seed 覆盖，这里跳过。
    """
    config = {"__choice__": choice}
    for key, value in (params or {}).items():
        if key == "random_state":
            continue
        config[f"{choice}__{key}"] = value
    return config


# ===================================================================
# 单个数据集评估（对全部指标分别评分）
# ===================================================================

def _evaluate_single_dataset(dataset_id, source_dir, metric_cache_item, eval_cfg):
    """
    对单个数据集运行 XGBoost + RandomForest 默认参数评估。

    Parameters
    ----------
    dataset_id : str
        数据集唯一标识符（也是 CSV 文件名，不含扩展名）
    source_dir : str
        CSV 文件所在目录
    metric_cache_item : dict
        该数据集的全部指标信息：
        {'task_type': str | None,
         'metrics': {metric_name: {metric_name, metric_type, lower_better,
                                   config_raw_scores}}}
    eval_cfg : dict
        {'seed', 'test_size', 'protocol_version', 'XGBoost', 'RandomForest'}

    Returns
    -------
    tuple: (dataset_id, result_dict or None, error_str or None)
    """
    csv_path = os.path.join(source_dir, f"{dataset_id}.csv")
    if not os.path.exists(csv_path):
        return dataset_id, None, f"CSV 文件不存在: {csv_path}"

    seed = int(eval_cfg.get("seed", EVAL_SEED))
    test_size = float(eval_cfg.get("test_size", EVAL_TEST_SIZE))
    protocol_version = eval_cfg.get("protocol_version", PROTOCOL_VERSION)

    model_params = {
        "xgboost": eval_cfg.get("XGBoost", {}),
        "random_forest": eval_cfg.get("RandomForest", {}),
    }

    metrics_dict = metric_cache_item.get("metrics", {})
    if not metrics_dict:
        return dataset_id, None, "没有待评估指标"

    # 源记录自带的权威任务类型；缺失时交给 load_csv_raw_dataset 自动检测。
    source_task_type = metric_cache_item.get("task_type")
    if source_task_type not in ("classification", "regression"):
        source_task_type = None

    # ---- Step 1: 按"指标适用的任务类型"分组 ----
    # 同一个数据集可能同时带有分类指标和回归指标（如 cpu_act_761 同时有
    # f1_macro / roc_auc / r2），必须按指标而不是按数据集选择评估器。
    task_groups = defaultdict(list)
    for metric_name, minfo in metrics_dict.items():
        eff_task = metric_task_type(metric_name, source_task_type)
        if eff_task not in ("classification", "regression"):
            eff_task = source_task_type or "classification"
        task_groups[eff_task].append((metric_name, minfo))

    result_metrics = {}
    unsupported_metrics = {}
    dataset_task_type = source_task_type

    for eff_task, items in task_groups.items():
        # ---- Step 2: 解析指标；Baselines 无对应实现的指标直接记录原因 ----
        resolved = []
        for metric_name, minfo in items:
            field, sign = _resolve_baseline_metric(metric_name)
            if field is None:
                unsupported_metrics[metric_name] = (
                    "Baselines 指标注册表无对应实现（仅支持 roc_auc/f1/accuracy/"
                    "precision/recall/log_loss/mse/rmse/mae/r2）"
                )
                log(f"    [跳过] {dataset_id}/{metric_name}: Baselines 无对应指标")
                continue
            resolved.append((metric_name, minfo, field, sign))
        if not resolved:
            continue

        # ---- Step 3: 数据集划分 + 预处理（调用 Baselines） ----
        try:
            X_dev, X_test_raw, y_dev, y_test_raw, real_task = load_csv_raw_dataset(
                csv_path, seed=seed, test_size=test_size,
                target_col=None, drop_cols=None, task_type=eff_task,
            )
        except Exception as e:
            log(f"    [警告] {dataset_id}/{eff_task}: 数据加载失败: {e}")
            continue

        if dataset_task_type is None:
            dataset_task_type = real_task

        try:
            X_full, y_full, X_test, y_test = preprocess_train_test(
                X_dev, y_dev, X_test_raw, y_test_raw, real_task,
            )
        except Exception as e:
            log(f"    [警告] {dataset_id}/{eff_task}: 预处理失败: {e}")
            continue

        # ---- Step 4: 每个模型只训练一次，返回全部指标 ----
        run_values = {}
        for choice in MODEL_CHOICES:
            config = _build_model_config(choice, model_params.get(choice))
            try:
                enable_numpy_reproduce(seed)
                rv = train_model(RunJob(
                    X_train=X_full, y_train=y_full,
                    X_test=X_test, y_test=y_test,
                    metric=DEFAULT_METRIC_BY_TASK[real_task],
                    config=config, cs=None, seed=seed,
                    exp_config=ExperimentConfig(
                        dataset=dataset_id, fold_index=0,
                        random_state=seed,
                        metric=DEFAULT_METRIC_BY_TASK[real_task],
                        task_type=real_task,
                        csv_path=csv_path,
                        csv_target_col=None,
                        config_file_name=f"default_{choice}",
                    ),
                    task_type=real_task,
                ))
            except Exception as e:
                log(f"    [警告] {dataset_id}/{choice}: 训练异常: {e}")
                continue
            run_values[choice] = rv

        if not run_values:
            log(f"    [警告] {dataset_id}/{eff_task}: 两个模型均未产生结果")
            continue

        # ---- Step 5: 从 RunValue 提取该组每个指标 ----
        for metric_name, minfo, field, sign in resolved:
            values = []
            eval_details = {}

            for choice in MODEL_CHOICES:
                rv = run_values.get(choice)
                if rv is None:
                    eval_details[choice] = {
                        "status": "MISSING", "metric": metric_name,
                        "task_type": real_task,
                    }
                    continue
                if rv.status != "SUCCESS":
                    eval_details[choice] = {
                        "status": rv.status,
                        "metric": metric_name,
                        "task_type": real_task,
                        "error": str(rv.error_msg)[:200],
                    }
                    continue

                raw_val = getattr(rv, field, None)
                if raw_val is None or not np.isfinite(float(raw_val)):
                    eval_details[choice] = {
                        "status": "UNAVAILABLE",
                        "metric": metric_name,
                        "baseline_metric": field,
                        "task_type": real_task,
                    }
                    continue

                value = sign * float(raw_val)
                values.append(value)
                eval_details[choice] = {
                    "status": "SUCCESS",
                    "metric": metric_name,
                    "baseline_metric": field,
                    "baseline_value": round(float(raw_val), 6),
                    # 已按源指标极性还原（neg_* 为负值）
                    "value": round(value, 6),
                    "task_type": real_task,
                }

            if not values:
                log(f"    [警告] {dataset_id}/{metric_name}: 两个模型均失败，跳过该指标")
                continue

            result_metrics[metric_name] = {
                "raw_score": round(float(np.mean(values)), 6),
                # 使用源指标自己的 metric_type —— 不再是 default_clf/default_reg
                "metric_type": minfo["metric_type"],
                "lower_better": minfo.get("lower_better", True),
                "task_type": real_task,
                "n_evaluations": len(values),
                "protocol_version": protocol_version,
                "details": eval_details,
            }

    if not result_metrics:
        return dataset_id, None, "所有指标评估均失败"

    return dataset_id, {
        "task_type": dataset_task_type or "classification",
        "protocol_version": protocol_version,
        "eval_protocol": {
            "framework": "Baselines/baselines",
            "split": "dev80/test20",
            "seed": seed,
            "test_size": test_size,
            "models": list(MODEL_CHOICES),
        },
        "unsupported_metrics": unsupported_metrics,
        "metrics": result_metrics,
    }, None


# ===================================================================
# 主流程
# ===================================================================

def precompute_all_dataset_scores(force_recompute=False):
    """
    【主流程】预计算所有数据集的 XGBoost/RF 原始得分（多指标版）。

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

    ev_cfg = cfg.get("datasets", {}).get("difficulty_evaluation", {}).get("EVmodel_config", {})
    eval_cfg = {
        "seed": int(ev_cfg.get("seed", EVAL_SEED)),
        "test_size": float(ev_cfg.get("test_size", EVAL_TEST_SIZE)),
        "XGBoost": ev_cfg.get("XGBoost", {}),
        "RandomForest": ev_cfg.get("RandomForest", {}),
    }
    # 协议版本随实际 seed 变化：改 seed 即自动失效旧缓存。
    eval_cfg["protocol_version"] = (
        f"baselines-core-dev80-test20-seed{eval_cfg['seed']}-v1"
    )
    protocol_version = eval_cfg["protocol_version"]

    if eval_cfg["seed"] != EVAL_SEED:
        log(f"    [!] 配置 seed={eval_cfg['seed']} 与 9_01 的 random_state={EVAL_SEED} "
            f"不一致，评估协议将使用配置值。")

    # ==================================================================
    # Step 1: 构建 dataset → metric_info 映射（多指标）
    # ==================================================================
    log("")
    log("=" * 55)
    log("[*] 2.0 预计算数据集原始得分: 构建 dataset → metric 映射 ...")

    metric_cache = build_dataset_metric_from_raw(use_filtered=True)
    all_dataset_ids = set(metric_cache.keys())
    if not all_dataset_ids:
        log("[!] 未找到任何数据集，跳过。")
        return

    # ==================================================================
    # Step 2: 加载缓存 / 计算原始得分
    # ==================================================================
    raw_scores = {}

    if not force_recompute and os.path.exists(DATASET_RAW_SCORES_FILE):
        try:
            with open(DATASET_RAW_SCORES_FILE, 'r', encoding='utf-8') as f:
                raw_scores = json.load(f)
            # 清除缓存中不属于当前数据集名单的脏数据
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
    #   1) 数据集协议版本与当前不一致 → 整个数据集重算
    #   2) 任一"受支持"指标缺失或条目无效 → 重算
    #   3) unsupported_metrics 中的指标不参与完整性检查
    need_compute = []
    for ds_id in sorted(all_dataset_ids):
        if ds_id in raw_scores and not force_recompute:
            cached = raw_scores[ds_id]
            if cached.get("protocol_version") != protocol_version:
                need_compute.append(ds_id)
                continue

            cached_metrics = cached.get("metrics", {})
            unsupported = cached.get("unsupported_metrics", {})
            current_metrics = metric_cache[ds_id].get("metrics", {})

            def _cached_entry_valid(m_name):
                entry = cached_metrics.get(m_name)
                if not isinstance(entry, dict):
                    return False
                if entry.get("protocol_version") != protocol_version:
                    return False
                if str(entry.get("metric_type", "")).startswith("default_"):
                    return False
                return entry.get("task_type") in ("classification", "regression")

            all_cached = all(
                _cached_entry_valid(m_name)
                for m_name in current_metrics
                if m_name not in unsupported
            )
            if all_cached:
                continue
        need_compute.append(ds_id)

    failed = set()

    if need_compute:
        n_total = len(need_compute)
        n_workers = min(n_total, int(ev_cfg.get("parallel_workers", 32)))
        log(f"    [计算] 需要预计算 {n_total} 个数据集 "
            f"(并行 {n_workers} workers, Baselines 协议 80/20, seed={eval_cfg['seed']})...")
        compute_start = time.time()
        n_done = 0
        n_fail = 0

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(
                    _evaluate_single_dataset,
                    ds_id, SOURCE_DATASETS_DIR, metric_cache[ds_id], eval_cfg,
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
                    # 绝不保留旧协议/旧评估器的缓存条目：宁可让 2.1 缺少该
                    # 数据集的难度分，也不能让口径不同的分数继续流动。
                    raw_scores.pop(ds_id, None)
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

    # ---- 统计输出（多指标展开；忽略非数值 raw_score） ----
    scores_list = []
    for v in raw_scores.values():
        if isinstance(v, dict) and "metrics" in v:
            for minfo in v["metrics"].values():
                if isinstance(minfo, dict) and isinstance(minfo.get("raw_score"), (int, float)):
                    scores_list.append(minfo["raw_score"])
    if scores_list:
        scores_arr = np.array(scores_list, dtype=float)
        metric_counts = [len(v.get("metrics", {})) for v in raw_scores.values() if isinstance(v, dict)]
        log(f"    [多指标] 指标分布: 单指标 {metric_counts.count(1)} 个, "
            f"多指标 {sum(1 for c in metric_counts if c > 1)} 个数据集")
        log(f"    [分布] 原始得分 (未归一化):  "
            f"mean={scores_arr.mean():.4f}  "
            f"std={scores_arr.std():.4f}  "
            f"min={scores_arr.min():.4f}  "
            f"p25={np.percentile(scores_arr, 25):.4f}  "
            f"p50={np.percentile(scores_arr, 50):.4f}  "
            f"p75={np.percentile(scores_arr, 75):.4f}  "
            f"max={scores_arr.max():.4f}")

    log("")
    log(f"[完成] 原始得分已保存至: {DATASET_RAW_SCORES_FILE}")
    total_metrics = sum(len(v.get("metrics", {})) for v in raw_scores.values() if isinstance(v, dict))
    total_unsupported = sum(
        len(v.get("unsupported_metrics", {}))
        for v in raw_scores.values() if isinstance(v, dict)
    )
    log(f"       共 {len(raw_scores)} 个数据集, {total_metrics} 个指标评估项 "
        f"(另有 {total_unsupported} 个指标无 Baselines 对应实现), 失败 {len(failed)} 个")
    if failed:
        log(f"       失败列表: {sorted(failed)}")


if __name__ == "__main__":
    precompute_all_dataset_scores()
    log("数据集原始得分预计算已圆满完成！")


"""
[2026-10-18 17:34:51]     [进度] 100.0%  |  387/387  |  0.1 ds/s  |  已耗时 4264s  |  ETA 0s  |  失败 8
[2026-10-18 17:34:53]     [完成] 预计算完成! 成功 379, 失败 8, 总耗时 4266s
[2026-10-18 17:34:53]     [多指标] 指标分布: 单指标 134 个, 多指标 245 个数据集
[2026-10-18 17:34:53]     [分布] 原始得分 (未归一化):  mean=-8848.1216  std=246131.6640  min=-7059752.6305  p25=0.3962  p50=0.8120  p75=0.9474  max=2.9671
[2026-10-18 17:34:53] 
[2026-10-18 17:34:53] [完成] 原始得分已保存至: /home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/raw_sources/data/dataset_raw_scores.json
[2026-10-18 17:34:53]        共 379 个数据集, 822 个指标评估项 (另有 20 个指标无 Baselines 对应实现), 失败 8 个
[2026-10-18 17:34:53]        失败列表: ['KDD98_42343', 'Kaggle_bike_sharing_demand_challange_1414', 'analcatdata_dmft_469', 'cars_46914', 'cloud_210', 'liver-disorders_8', 'road-safety_42803', 'wine_43259']
[2026-10-18 17:34:54] 数据集原始得分预计算已圆满完成！


缺少8个，这8个有问题，为了避免引入差异化过程，我们决定不修复了。这8个结果我们选择直接跳过。


修 3 个需要在我们的 pipeline 里加数据清洗，严格说会让预处理与 Baselines 产生差异（KDD98/road-safety 在原始 Baselines 里同样会失败），为了 3 个数据集引入这个差异不划算；
本次产出的数值已经通过全部符号与量纲校验，可以直接进入下游。

"""

