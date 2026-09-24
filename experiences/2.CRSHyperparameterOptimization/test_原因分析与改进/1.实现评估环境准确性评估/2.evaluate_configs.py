#!/usr/bin/env python3
"""
evaluate_sampled_configs.py — 评估抽样配置并对比原始 performance_score 一致性

参考实现（必须引用）:
  - 模型实例化:     3_run_configs.py 的 instantiate_model(), _get_registry()
  - 数据预处理:     3_run_configs.py 的 preprocess_data()
  - 模型评估:       3_run_configs.py 的 evaluate_model(), evaluate_single_config()
  - 知识库存储:     cash_storage.py 的 KnowledgeBaseStorage

核心流程:
  1. 从 SQLite 知识库中查询每个抽样配置的完整记录（Original_Score、超参数等）
  2. 使用 3_run_configs.py 的评估管道，在对应的数据集上重新评估该配置
  3. 对比 KB 记录的 Original_Score 与新评估的 avg_score
  4. 输出对比分析结果

使用方法:
  # 只做 KB 记录查询（不重新评估，快速查看配置详情）
  python 2.evaluate_configs.py --dry-run

  # 完整评估（会实际训练模型，耗时较长）
  python 2.evaluate_configs.py --max-configs 20

  # 完整评估所有 535 个配置
  nohup python 2.evaluate_configs.py > logs/eval_sampled.log 2>&1 &
"""

import os, sys, json, time, copy, math, logging, argparse
import sqlite3
import multiprocessing as mp
import concurrent.futures
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from datetime import datetime

# ── 项目路径 ──
# 当前文件: .../experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/1.实现评估环境准确性评估/2.evaluate_configs.py
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 上4级: 2.CASH问题研究工作
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 上2级: 2.CRSHyperparameterOptimization  (3_run_configs.py 所在目录)
EXP_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

# ── 直接引用 3_run_configs.py 的关键函数 ──
# 根据用户要求：必须引用 3_run_configs.py 的实现，确保实验正确性
# 注意：文件名以数字开头，需要用 importlib 动态导入
import importlib
_run_configs_module = importlib.import_module("3_run_configs")
_get_registry = _run_configs_module._get_registry
instantiate_model = _run_configs_module.instantiate_model
preprocess_data = _run_configs_module.preprocess_data
evaluate_model = _run_configs_module.evaluate_model
evaluate_single_config = _run_configs_module.evaluate_single_config
EVAL_SEEDS = _run_configs_module.EVAL_SEEDS
EVAL_TEST_SIZE = _run_configs_module.EVAL_TEST_SIZE
_set_n_jobs = _run_configs_module._set_n_jobs

# ── 评分函数支持：匹配 KB 的 original_metric ──
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    roc_auc_score, average_precision_score, log_loss,
    mean_squared_error, mean_absolute_error, r2_score,
)

def _get_scoring_func(metric_name, default_is_classification):
    """
    将 KB 的 original_metric 名称映射到可调用的评分函数 func(y_true, y_pred_or_proba)。
    返回 (func, needs_proba) — needs_proba 表示是否需要 predict_proba。

    关键改进：根据 metric_name 本身推断任务类型（分类 vs 回归），
    而不是依赖外部传入的 is_classification。因为元特征缓存的 task_type
    可能不准确（例如 letter_6 在缓存中被标记为 regression，但实际是分类任务）。
    default_is_classification 仅在 metric 无法识别时作为兜底。
    """
    m = metric_name.lower().replace("-", "_").replace(" ", "_")

    cls_map = {
        "accuracy":       (lambda y, p: accuracy_score(y, p), False),
        "acc":            (lambda y, p: accuracy_score(y, p), False),
        "f1":             (lambda y, p: f1_score(y, p, average="macro"), False),
        "f1_macro":       (lambda y, p: f1_score(y, p, average="macro"), False),
        "f1_micro":       (lambda y, p: f1_score(y, p, average="micro"), False),
        "f1_weighted":    (lambda y, p: f1_score(y, p, average="weighted"), False),
        "recall":         (lambda y, p: recall_score(y, p, average="macro"), False),
        "precision":      (lambda y, p: precision_score(y, p, average="macro"), False),
        "roc_auc":        (roc_auc_score, True),        # 需要 predict_proba
        "auc":            (roc_auc_score, True),
        "average_precision": (average_precision_score, True),
        "neg_log_loss":   (lambda y, p: -log_loss(y, p), True),  # predict_proba
        "log_loss":       (lambda y, p: log_loss(y, p), True),
    }
    # 优先按 metric 名匹配（比外部 is_classification 更可靠）
    if m in cls_map:
        return cls_map[m]

    # 回归指标
    reg_map = {
        "neg_rmse":   (lambda y, p: -np.sqrt(mean_squared_error(y, p)), False),
        "neg_mse":    (lambda y, p: -mean_squared_error(y, p), False),
        "neg_mae":    (lambda y, p: -mean_absolute_error(y, p), False),
        "rmse":       (lambda y, p: np.sqrt(mean_squared_error(y, p)), False),
        "mse":        (mean_squared_error, False),
        "mae":        (mean_absolute_error, False),
        "mean_absolute_error": (mean_absolute_error, False),
        "r2":         (r2_score, False),
        "r2_score":   (r2_score, False),
    }
    if m in reg_map:
        return reg_map[m]

    # 完全未识别时，按 default_is_classification 兜底
    return cls_map.get(m, (lambda y, p: f1_score(y, p, average="macro"), False)) if default_is_classification else reg_map.get(m, (mean_absolute_error, False))


def _infer_is_classification(metric_name, default_is_classification):
    """
    根据 metric 名称推断 is_classification（覆盖元特征缓存的误判）。
    例如 letter_6 被缓存标记为 regression 但实际是分类任务（metric=accuracy）。
    """
    m = metric_name.lower().replace("-", "_").replace(" ", "_")
    cls_set = {"accuracy", "acc", "f1", "f1_macro", "f1_micro", "f1_weighted",
               "recall", "precision", "roc_auc", "auc", "average_precision",
               "neg_log_loss", "log_loss"}
    reg_set = {"neg_rmse", "neg_mse", "neg_mae", "rmse", "mse", "mae",
               "mean_absolute_error", "r2", "r2_score"}
    if m in cls_set:
        return True
    if m in reg_set:
        return False
    return default_is_classification


# ===================================================================
# 路径配置
# ===================================================================
KB_DB_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "cash_kb.db")
SOURCE_DATA_DIR = os.path.join(PROJECT_ROOT, "DATA", "SourceDatasets")
SAMPLED_CONFIGS_PATH = os.path.join(CURRENT_DIR, "1.sampled_configs.json")
META_CACHE_PATH = os.path.join(
    PROJECT_ROOT, "DATA", "raw_sources",
    "Meta_Features_Cache_20260410_162450.json"
)
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "2.checkpoint.jsonl")

# 日志
logger = logging.getLogger("eval_sampled")


# ===================================================================
# 步骤1: 从 SQLite 知识库查询完整记录
# ===================================================================
def query_kb_records(config_ids):
    """
    从 SQLite 知识库批量查询配置记录。

    KB 的 kv_store 表中，key 为 config_id，value 为完整 JSON 记录。

    KB 记录结构（参考 3.Build_CASH_KB.py）:
    {
      "Knowledge_ID": "...",
      "Dataset_Meta_Info": {
        "Name": "...",
        "Meta_Features": {"Explicit": {...}}
      },
      "Algorithm_Configuration": {
        "Algorithm": "...",
        "Hyperparameters": {...}
      },
      "Performance_Outcomes": {
        "Original_Metric": "accuracy" | "f1" | "neg_rmse" | ...,
        "Original_Score": <float>,      # ← 这是要对比的 performance_score
        "Normalized_Score": <float>,     # ← s_norm，不直接对比
        "Rank_Score": <float>,           # ← s_rank
      },
      "Source": "AutoSklearn" | "ExploringOneMillion" | ...
    }
    """
    if not os.path.exists(KB_DB_PATH):
        logger.error(f"KB 数据库不存在: {KB_DB_PATH}")
        return {}

    logger.info(f"连接知识库: {KB_DB_PATH}")
    conn = sqlite3.connect(KB_DB_PATH)
    cursor = conn.cursor()

    records = {}
    batch_size = 100
    for i in range(0, len(config_ids), batch_size):
        batch = config_ids[i:i + batch_size]
        placeholders = ",".join(["?"] * len(batch))
        query = f"SELECT key, value FROM kv_store WHERE key IN ({placeholders})"
        cursor.execute(query, batch)
        rows = cursor.fetchall()
        for key, value_str in rows:
            try:
                record = json.loads(value_str)
                # 提取关键字段
                records[key] = {
                    "config_id": key,
                    "dataset_name": record.get("Dataset_Meta_Info", {}).get("Name", ""),
                    "algorithm": record.get("Algorithm_Configuration", {}).get("Algorithm", ""),
                    "hyperparams": record.get("Algorithm_Configuration", {}).get("Hyperparameters", {}),
                    "original_metric": record.get("Performance_Outcomes", {}).get("Original_Metric", ""),
                    "original_score": record.get("Performance_Outcomes", {}).get("Original_Score", None),
                    "normalized_score": record.get("Performance_Outcomes", {}).get("Normalized_Score", None),
                    "rank_score": record.get("Performance_Outcomes", {}).get("Rank_Score", None),
                    "source": record.get("Source", ""),
                }
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"  解析失败 {key}: {e}")

        if (i + batch_size) % 200 == 0:
            logger.info(f"  已查询 {i + batch_size}/{len(config_ids)}, 命中 {len(records)}")

    conn.close()
    logger.info(f"KB 查询完成: {len(records)}/{len(config_ids)} 命中")
    return records


# ===================================================================
# 步骤2: 在对应数据集上重新评估配置
# ===================================================================
def resolve_csv_path(dataset_name):
    """根据数据集名查找对应的 CSV 文件。"""
    # 直接匹配
    csv_path = os.path.join(SOURCE_DATA_DIR, f"{dataset_name}.csv")
    if os.path.exists(csv_path):
        return csv_path
    # 尝试去掉后缀
    base = dataset_name.rsplit(".", 1)[0] if "." in dataset_name else dataset_name
    csv_path = os.path.join(SOURCE_DATA_DIR, f"{base}.csv")
    if os.path.exists(csv_path):
        return csv_path
    return None


def load_task_type(dataset_name, meta_cache):
    """从元特征缓存获取数据集的任务类型。"""
    info = meta_cache.get(dataset_name, {})
    tt = info.get("task_type")
    if tt is None:
        return "classification"  # 默认
    # task_type 在缓存中编码为 float: >0.01 为 classification，≈0 为 regression
    return "classification" if tt > 0.01 else "regression"


# ===================================================================
# 检查点管理（增量保存 / 断点续跑）
# ===================================================================
def save_checkpoint(result):
    """将单个评估结果追加到检查点文件（JSONL 格式）。"""
    with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def load_checkpoint():
    """从检查点文件加载已完成的评估结果。"""
    if not os.path.exists(CHECKPOINT_PATH):
        return {}
    results = {}
    with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            results[r["config_id"]] = r
    return results


# ===================================================================
# 超时机制（使用子进程，确保完全可中断）
# ===================================================================
def _eval_worker(args_dict, result_queue):
    """子进程中执行的评估函数。"""
    try:
        result = _reevaluate_inner(args_dict)
        result_queue.put(result)
    except Exception as e:
        result_queue.put({
            "config_id": args_dict["config_id"],
            "status": "failed",
            "error": f"worker exception: {str(e)[:300]}",
            "original_score": args_dict["original_score"],
        })


def _reevaluate_inner(args_dict):
    """
    评估核心逻辑（在子进程中运行）。
    使用 KB 记录的 original_metric 进行评分，确保同指标对比。
    """
    config_id = args_dict["config_id"]
    csv_path = args_dict["csv_path"]
    algo_name = args_dict["algo_name"]
    hyperparams = args_dict["hyperparams"]
    original_score = args_dict["original_score"]
    original_metric = args_dict.get("original_metric", "")
    is_classification = args_dict["is_classification"]

    # ★ 根据 original_metric 推断 is_classification
    # 元特征缓存的 task_type 可能不准确（如 letter_6 被误判为 regression），
    # 而 KB 记录的 original_metric（如 accuracy/f1/precision）是更可靠的信号。
    if original_metric:
        inferred = _infer_is_classification(original_metric, is_classification)
        if inferred != is_classification:
            # 只记录一次（通过 config_id 去重）
            _inferred_logged = getattr(_reevaluate_inner, "_logged_ids", set())
            if config_id not in _inferred_logged:
                logger.info(f"  [TASK_OVERRIDE] {config_id[:40]} "
                            f"元特征={is_classification} → 由 metric={original_metric} "
                            f"推断为 {'classification' if inferred else 'regression'}")
                _inferred_logged.add(config_id)
                _reevaluate_inner._logged_ids = _inferred_logged
        is_classification = inferred

    # 获取与 KB 一致的评分函数
    metric_name = original_metric if original_metric else ("f1" if is_classification else "mae")
    try:
        scoring_func, needs_proba = _get_scoring_func(metric_name, is_classification)
    except Exception:
        scoring_func = (lambda y, p: f1_score(y, p, average="macro") if is_classification else mean_absolute_error(y, p))
        needs_proba = False

    # ── 数据预处理 ──
    df = pd.read_csv(csv_path)
    X, y = preprocess_data(df, is_classification)

    # ── 模型实例化 ──
    model = instantiate_model(algo_name, hyperparams, is_classification, n_features=X.shape[1])
    if model is None:
        return {
            "config_id": config_id,
            "status": "failed",
            "error": f"cannot instantiate model: algorithm={algo_name}",
            "original_score": original_score,
            "original_metric": original_metric,
        }

    # ── 用匹配指标重新评估（手动 train_test_split 以确保可控制评分） ──
    from sklearn.model_selection import train_test_split
    import copy as _copy
    import time as _time

    matching_scores = []
    default_scores = []
    errors = []
    total_time = 0.0

    for seed in EVAL_SEEDS:
        try:
            t0 = _time.time()
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=EVAL_TEST_SIZE,
                random_state=seed,
                stratify=y if is_classification else None,
            )

            m = _copy.deepcopy(model)
            m.fit(X_train, y_train)

            # 根据评分函数需要，决定用 predict 还是 predict_proba
            if needs_proba and hasattr(m, "predict_proba"):
                y_pred = m.predict_proba(X_test)
                # roc_auc / average_precision 需要二分类的概率
                if y_pred.ndim == 2 and y_pred.shape[1] == 2:
                    y_pred = y_pred[:, 1]  # 正类概率
            else:
                y_pred = m.predict(X_test)

            total_time += _time.time() - t0

            # 匹配指标评分
            match_score = scoring_func(y_test, y_pred)
            match_score = 0.0 if (math.isnan(match_score) or math.isinf(match_score)) else round(float(match_score), 6)
            matching_scores.append(match_score)

            # 默认评分（f1/归一化MAE，仅作参考）
            if is_classification:
                def_score = f1_score(y_test, m.predict(X_test), average="macro")
            else:
                _mae = mean_absolute_error(y_test, m.predict(X_test))
                _bl = mean_absolute_error(y_test, np.full(len(y_test), y_train.mean()))
                def_score = 1.0 - _mae / _bl if _bl > 1e-10 else (1.0 if _mae < 1e-10 else 0.0)
                def_score = max(0.0, def_score)
            def_score = 0.0 if (math.isnan(def_score) or math.isinf(def_score)) else round(float(def_score), 6)
            default_scores.append(def_score)

        except Exception as e:
            matching_scores.append(None)
            default_scores.append(None)
            errors.append(f"seed_{seed}: {str(e)[:200]}")

    valid_match = [s for s in matching_scores if s is not None]
    valid_default = [s for s in default_scores if s is not None]

    if not valid_match:
        return {
            "config_id": config_id,
            "status": "failed",
            "error": f"all {len(EVAL_SEEDS)} seeds failed: {'; '.join(errors[:3])}",
            "original_score": original_score,
            "original_metric": original_metric,
        }

    result = {"status": "completed"}
    for i, s in enumerate(matching_scores):
        result[f"score_{i + 1}"] = s if s is not None else 0.0
    result["avg_score"] = round(float(np.mean(valid_match)), 6)
    result["std_score"] = round(float(np.std(valid_match)), 6) if len(valid_match) > 1 else 0.0
    result["training_time_s"] = round(total_time, 2)

    # 默认评分（参考）
    if valid_default:
        result["avg_default_score"] = round(float(np.mean(valid_default)), 6)

    # ── 补充对比信息 ──
    result["config_id"] = config_id
    result["algorithm"] = algo_name
    result["dataset_name"] = args_dict["dataset_name"]
    result["task_type"] = "classification" if is_classification else "regression"
    result["original_score"] = original_score
    result["original_metric"] = original_metric
    result["matching_metric"] = metric_name  # 记录实际使用的评分指标名
    result["normalized_score"] = args_dict.get("normalized_score")
    result["rank_score"] = args_dict.get("rank_score")
    result["kb_source"] = args_dict.get("kb_source", "")

    # score_diff 现在是用匹配指标算的
    if result.get("status") == "completed" and original_score is not None:
        result["score_diff"] = round(result["avg_score"] - original_score, 6)
    else:
        result["score_diff"] = None

    if errors:
        result["errors"] = errors

    return result


def run_with_timeout(args_dict, timeout_sec=1200):
    """
    在子进程中运行 _reevaluate_inner，超时则终止。
    """
    result_queue = mp.Queue()
    p = mp.Process(target=_eval_worker, args=(args_dict, result_queue))
    p.start()
    p.join(timeout_sec)

    if p.is_alive():
        p.terminate()
        p.join()
        logger.warning(f"  [TIMEOUT] {args_dict['config_id'][:40]} "
                       f"超过 {timeout_sec}s，已终止")
        return {
            "config_id": args_dict["config_id"],
            "status": "failed",
            "error": f"timeout after {timeout_sec}s",
            "original_score": args_dict["original_score"],
        }

    if result_queue.empty():
        return {
            "config_id": args_dict["config_id"],
            "status": "failed",
            "error": "unknown error (process died silently)",
            "original_score": args_dict["original_score"],
        }

    return result_queue.get()


def prepare_args(kb_record, meta_cache):
    """将 KB 记录转换为轻量级参数字典供子进程使用。"""
    dataset_name = kb_record["dataset_name"]
    csv_path = resolve_csv_path(dataset_name)
    if csv_path is None:
        return None

    task_type = load_task_type(dataset_name, meta_cache)
    return {
        "config_id": kb_record["config_id"],
        "csv_path": csv_path,
        "dataset_name": dataset_name,
        "algo_name": kb_record["algorithm"],
        "hyperparams": kb_record["hyperparams"],
        "original_score": kb_record["original_score"],
        "original_metric": kb_record["original_metric"],
        "normalized_score": kb_record["normalized_score"],
        "rank_score": kb_record["rank_score"],
        "kb_source": kb_record["source"],
        "is_classification": task_type == "classification",
    }


# ===================================================================
# 步骤3: 对比分析
# ===================================================================
def analyze_consistency(results):
    """分析 KB Original_Score 与重新评估得分的一致性。"""
    completed = [r for r in results if r.get("status") == "completed"
                 and r.get("original_score") is not None
                 and r.get("matching_metric")
                 and not r["matching_metric"].startswith("__")]
    failed = [r for r in results if r.get("status") != "completed"]

    if not completed:
        return {"error": "no completed evaluations", "total": len(results)}

    diffs = [r["score_diff"] for r in completed if r["score_diff"] is not None]
    orig_scores = [r["original_score"] for r in completed]
    new_scores = [r["avg_score"] for r in completed]

    analysis = {
        "total_attempted": len(results),
        "completed": len(completed),
        "failed": len(failed),
        "consistency": {
            "mean_original_score": round(float(np.mean(orig_scores)), 6),
            "mean_reeval_score": round(float(np.mean(new_scores)), 6),
            "mean_score_diff": round(float(np.mean(diffs)), 6),
            "std_score_diff": round(float(np.std(diffs)), 6),
            "max_score_diff": round(float(max(diffs)), 6),
            "min_score_diff": round(float(min(diffs)), 6),
            "correlation": round(float(np.corrcoef(orig_scores, new_scores)[0, 1]), 4)
            if len(orig_scores) > 1 else 1.0,
        },
        "by_source": {},
        "by_algo_group": {},
        "by_norm_bucket": {},
    }

    # 按 source 分析
    by_source = defaultdict(list)
    for r in completed:
        by_source[r.get("kb_source", "unknown")].append(r["score_diff"])
    for src, diffs_list in by_source.items():
        analysis["by_source"][src] = {
            "count": len(diffs_list),
            "mean_diff": round(float(np.mean(diffs_list)), 6),
            "std_diff": round(float(np.std(diffs_list)), 6),
        }

    # 按算法组分析（从 algo_name 映射）
    # 复用 stratified_sample_configs 的映射
    # 复用 1.sample_configs 的算法分组映射
    # 算法分组映射（与 1.sample_configs.py 保持一致）
    ALGO_GROUP_MAP = {
        "random_forest": "tree_ensemble", "RandomForest": "tree_ensemble",
        "RandomForestClassifier": "tree_ensemble", "ExtraTrees": "tree_ensemble",
        "extra_trees": "tree_ensemble", "ExtraTreesClassifier": "tree_ensemble",
        "decision_tree": "tree_ensemble", "DecisionTreeClassifier": "tree_ensemble",
        "gradient_boosting": "boosting", "GradientBoostingClassifier": "boosting",
        "GradientBoostingTree": "boosting", "adaboost": "boosting",
        "AdaBoostClassifier": "boosting", "xgboost": "boosting",
        "XGBClassifier": "boosting", "XGBoost": "boosting", "lightgbm": "boosting",
        "LightGBM": "boosting", "catboost": "boosting", "CatBoost": "boosting",
        "hist_gradient_boosting": "boosting", "HistGradientBoostingTree": "boosting",
        "linear_model": "linear", "LogisticRegression": "linear", "lr": "linear",
        "LinearModel": "linear", "sgd": "linear", "SGDClassifier": "linear",
        "linear_svc": "linear", "LinearSVC": "linear",
        "svm": "svm", "SVC": "svm", "libsvm_svc": "svm", "svr": "svm",
        "gaussian_nb": "naive_bayes", "bernoulli_nb": "naive_bayes",
        "BernoulliNB": "naive_bayes", "multinomial_nb": "naive_bayes",
        "MultinomialNB": "naive_bayes",
        "k_nearest_neighbors": "knn", "KNeighborsClassifier": "knn",
        "KNeighbors": "knn", "knn": "knn",
        "mlp": "mlp", "MLP": "mlp", "MLPClassifier": "mlp", "nn": "mlp",
        "NeuralNetFastAI": "mlp", "NeuralNetTorch": "mlp", "Resnet": "mlp",
        "FTTransformer": "mlp", "FT Transformer": "mlp", "SAINT": "mlp", "TabPFN": "mlp",
        "lda": "lda_qda", "LDA": "lda_qda", "qda": "lda_qda", "QDA": "lda_qda",
        "passive_aggressive": "passive_aggressive",
        "PassiveAggressiveClassifier": "passive_aggressive",
    }
    def get_algo_group(algo_name):
        return ALGO_GROUP_MAP.get(algo_name, "other")
    by_algo = defaultdict(list)
    for r in completed:
        group = get_algo_group(r.get("algorithm", ""))
        by_algo[group].append(r["score_diff"])
    for ag, diffs_list in by_algo.items():
        analysis["by_algo_group"][ag] = {
            "count": len(diffs_list),
            "mean_diff": round(float(np.mean(diffs_list)), 6),
            "std_diff": round(float(np.std(diffs_list)), 6),
        }

    # 按评分指标分析
    by_metric = defaultdict(list)
    for r in completed:
        metric = r.get("matching_metric") or r.get("original_metric", "unknown")
        by_metric[metric].append(r["score_diff"])
    analysis["by_metric"] = {}
    for metric, diffs_list in sorted(by_metric.items()):
        analysis["by_metric"][metric] = {
            "count": len(diffs_list),
            "mean_diff": round(float(np.mean(diffs_list)), 6),
            "std_diff": round(float(np.std(diffs_list)), 6),
        }

    # 列表展示：差异最大的前 20 个配置
    sorted_by_diff = sorted(completed, key=lambda r: abs(r.get("score_diff", 0)),
                            reverse=True)
    analysis["top_diffs"] = []
    for r in sorted_by_diff[:20]:
        analysis["top_diffs"].append({
            "config_id": r["config_id"],
            "dataset": r["dataset_name"],
            "algorithm": r["algorithm"],
            "original_score": r["original_score"],
            "reeval_score": r["avg_score"],
            "score_diff": r["score_diff"],
            "matching_metric": r.get("matching_metric", ""),
        })

    return analysis


# ===================================================================
# 输出
# ===================================================================
def save_evaluation_results(kb_records, eval_results, analysis):
    """保存评估结果和对比分析。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. KB 记录详情
    kb_output = {
        "meta": {
            "description": "抽样配置的 KB 原始记录详情",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "kb_records": list(kb_records.values()),
    }
    kb_path = os.path.join(OUTPUT_DIR, "2.kb_records_detail.json")
    with open(kb_path, "w", encoding="utf-8") as f:
        json.dump(kb_output, f, ensure_ascii=False, indent=2)
    logger.info(f"KB 记录详情已保存: {kb_path}")

    # 2. 评估结果
    eval_output = {
        "meta": {
            "description": "抽样配置的重新评估结果与对比分析",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "evaluation_results": eval_results,
        "analysis": analysis,
    }
    eval_path = os.path.join(OUTPUT_DIR, "2.evaluation_results.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_output, f, ensure_ascii=False, indent=2)
    logger.info(f"评估结果已保存: {eval_path}")

    # 3. 简洁报告
    report_path = os.path.join(OUTPUT_DIR, "2.consistency_report.json")
    report = {
        "meta": {
            "description": "performance_score 一致性对比报告",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "summary": {
            "total_sampled": len(kb_records),
            "kb_hit_rate": f"{len(kb_records)}/{len(kb_records)}",
            "total_reevaluated": analysis.get("completed", 0),
            "failed": analysis.get("failed", 0),
        },
        "consistency": analysis.get("consistency", {}),
        "by_source": analysis.get("by_source", {}),
        "by_algo_group": analysis.get("by_algo_group", {}),
        "by_metric": analysis.get("by_metric", {}),
        "top_diffs": analysis.get("top_diffs", []),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"一致性报告已保存: {report_path}")


# ===================================================================
# 主流程
# ===================================================================
def setup_logging(log_dir=None):
    """配置日志。"""
    if log_dir is None:
        log_dir = os.path.join(EXP_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, f"eval_sampled_{datetime.now():%Y%m%d_%H%M%S}.log")

    root = logging.getLogger()
    if root.handlers:
        return log_path

    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)

    logger.info(f"日志文件: {log_path}")
    return log_path


def main():
    parser = argparse.ArgumentParser(description="评估抽样配置并对比 performance_score 一致性")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅查询 KB 记录，不重新评估")
    parser.add_argument("--max-configs", type=int, default=None,
                        help="最多评估的配置数（用于快速测试）")
    parser.add_argument("--n-jobs", type=int, default=2,
                        help="算法内部并行线程数 (default: 2)")
    parser.add_argument("--timeout-minutes", type=int, default=20,
                        help="每个配置的超时时间（分钟）(default: 20)")
    parser.add_argument("--force", action="store_true", default=False,
                        help="强制重新评估所有配置（忽略检查点）")
    parser.add_argument("--workers", type=int, default=16,
                        help="并行工作进程数，充分利用 CPU (default: 16, 建议: CPU逻辑核数/n_jobs)")
    args = parser.parse_args()

    # 初始化
    log_path = setup_logging()
    _set_n_jobs(args.n_jobs)

    # 0. 加载采样配置
    logger.info(f"{'=' * 60}")
    logger.info(f"  评估抽样配置 — performance_score 一致性对比")
    logger.info(f"{'=' * 60}")

    logger.info(f"加载采样配置: {SAMPLED_CONFIGS_PATH}")
    with open(SAMPLED_CONFIGS_PATH, "r") as f:
        sampled_data = json.load(f)
    sampled_configs = sampled_data["sampled_configs"]
    logger.info(f"共 {len(sampled_configs)} 个采样配置")

    # 加载元特征缓存
    logger.info(f"加载元特征缓存: {META_CACHE_PATH}")
    with open(META_CACHE_PATH, "r") as f:
        meta_cache = json.load(f)
    logger.info(f"元特征缓存加载完成: {len(meta_cache)} 个数据集")

    # 限制评估数量
    config_ids = [s["config_id"] for s in sampled_configs]
    if args.max_configs:
        config_ids = config_ids[:args.max_configs]
        logger.info(f"限制评估: 前 {args.max_configs} 个配置")

    # 1. 查询 KB 记录
    logger.info(f"\n{'─' * 60}")
    logger.info(f"  步骤1: 查询 KB 原始记录")
    logger.info(f"{'─' * 60}")
    kb_records = query_kb_records(config_ids)

    if not kb_records:
        logger.error("未查询到任何 KB 记录，退出")
        sys.exit(1)

    # 汇总 KB 记录中的字段分布
    sources = Counter(r["source"] for r in kb_records.values())
    algorithms = Counter(r["algorithm"] for r in kb_records.values())
    metrics = Counter(r["original_metric"] for r in kb_records.values() if r["original_metric"])
    scores_with_null = sum(1 for r in kb_records.values() if r["original_score"] is None)
    logger.info(f"KB 查询命中: {len(kb_records)}/{len(config_ids)}")
    logger.info(f"来源分布: {dict(sources.most_common())}")
    logger.info(f"评估指标分布: {dict(metrics.most_common())}")
    logger.info(f"Original_Score 为空: {scores_with_null}")

    if args.dry_run:
        logger.info(f"\n[DRY RUN] 仅查询 KB 记录，跳过重新评估")
        # 保存 KB 记录
        output = {
            "meta": {
                "description": "抽样配置的 KB 原始记录（dry-run）",
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            },
            "kb_records": list(kb_records.values()),
        }
        out_path = os.path.join(OUTPUT_DIR, "2.kb_records_detail.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        logger.info(f"KB 记录详情已保存: {out_path}")
        return

    # 2. 重新评估（支持断点续跑）
    logger.info(f"\n{'─' * 60}")
    logger.info(f"  步骤2: 重新评估配置")
    logger.info(f"{'─' * 60}")
    logger.info(f"评估设置: seeds={EVAL_SEEDS}, test_size={EVAL_TEST_SIZE}")
    logger.info(f"评分策略: 使用 KB 记录的 original_metric 匹配评分（不再使用默认 f1/MAE）")

    # 加载已完成的检查点
    checkpoint = load_checkpoint()
    completed_ids = set(checkpoint.keys())

    # 检测旧版本检查点（没有 matching_metric 字段的都是旧版结果，需重新评估）
    stale_count = 0
    fresh_ids = set()
    for cid, r in checkpoint.items():
        if r.get("matching_metric") is not None:
            fresh_ids.add(cid)
        elif r.get("status") == "completed":
            stale_count += 1
    # 已完成但没有 matching_metric 的是旧版，需要重跑
    redo_ids = completed_ids - fresh_ids
    logger.info(f"检查点: {CHECKPOINT_PATH}")
    logger.info(f"总检查点记录: {len(completed_ids)}, 有效: {len(fresh_ids)}, 旧版需重跑: {stale_count}")

    # --force 标志：忽略所有检查点，全部重新评估
    if args.force:
        logger.info("[--force] 强制重新评估所有配置，忽略检查点")
        fresh_ids = set()
        redo_ids = set()

    # 准备评估参数列表（跳过已完成的，重跑旧版）
    pending = []
    for config_id, record in kb_records.items():
        if config_id in fresh_ids:
            continue  # 新版结果有效，跳过
        if config_id in redo_ids:
            logger.info(f"  [RERUN] {config_id[:40]} 旧版检查点，重新评估（匹配指标）")
        args_dict = prepare_args(record, meta_cache)
        if args_dict is None:
            logger.warning(f"  [SKIP] {config_id} CSV 文件未找到，跳过")
            fail_result = {
                "config_id": config_id,
                "status": "failed",
                "error": f"CSV not found: {record['dataset_name']}",
                "original_score": record["original_score"],
                "original_metric": record.get("original_metric", ""),
                "matching_metric": "__csv_not_found__",
            }
            save_checkpoint(fail_result)
            continue
        pending.append(args_dict)

    logger.info(f"待评估: {len(pending)} 个配置（含 {len(redo_ids)} 个旧版重跑）")
    timeout_minutes = args.timeout_minutes
    n_workers = args.workers

    total = len(kb_records)
    start_time = time.time()
    success_count = sum(1 for cid in fresh_ids if checkpoint[cid].get("status") == "completed")
    fail_count = len(fresh_ids) - success_count

    if not pending:
        logger.info("无待评估配置，跳过步骤2。")
    else:
        logger.info(f"启动并行评估: workers={n_workers}, 每个配置超时={timeout_minutes}min")
        logger.info(f"参考启动命令:")
        logger.info(f"  nohup env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \\")
        logger.info(f"    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\")
        logger.info(f"    MKL_NUM_THREADS=1 BLAS_NUM_THREADS=1 \\")
        logger.info(f"    python 2.evaluate_configs.py --workers {n_workers} \\")
        logger.info(f"    > logs/eval_sampled_parallel.log 2>&1 &")

        # ────────────────────────────────────────────────────────────
        # 使用 ProcessPoolExecutor 并行评估
        # 参考 3_run_configs.py 的 Pattern:
        #   ProcessPoolExecutor(workers=parallel_workers) +
        #   wait(timeout=) 定期轮询已完成的 future
        # ────────────────────────────────────────────────────────────
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=n_workers)
        fut_map = {executor.submit(_reevaluate_inner, a): a for a in pending}
        remaining_futures = set(fut_map.keys())
        per_cfg_start = {id(a): time.time() for a in pending}
        last_report = time.time()

        # 总墙钟超时保护（防止个别卡死配置阻塞整个池）
        MAX_WALL_HOURS = 4
        wall_deadline = start_time + MAX_WALL_HOURS * 3600

        try:
            while remaining_futures:
                # 每 30 秒轮询一次已完成的 future
                done_set, remaining_futures = concurrent.futures.wait(
                    remaining_futures, timeout=30,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                now = time.time()

                # 总墙钟超时检查
                if now > wall_deadline:
                    logger.warning(f"总墙钟超时 ({MAX_WALL_HOURS}h)，取消剩余 {len(remaining_futures)} 个任务")
                    for fut in remaining_futures:
                        fut.cancel()
                    # 剩余的标记为超时
                    for fut in remaining_futures:
                        args_d = fut_map[fut]
                        timeout_result = {
                            "config_id": args_d["config_id"],
                            "status": "failed",
                            "error": f"wall timeout after {MAX_WALL_HOURS}h",
                            "original_score": args_d.get("original_score"),
                            "original_metric": args_d.get("original_metric", ""),
                            "matching_metric": "__wall_timeout__",
                        }
                        save_checkpoint(timeout_result)
                        fail_count += 1
                    remaining_futures = set()
                    break

                # 处理已完成的 future
                for fut in done_set:
                    args_d = fut_map[fut]
                    cfg_start = per_cfg_start.get(id(args_d), now)
                    elapsed_cfg = now - cfg_start

                    try:
                        result = fut.result(timeout=10)
                    except concurrent.futures.TimeoutError:
                        # 不应该发生（wait 返回的应该已完成），兜底
                        result = {
                            "config_id": args_d["config_id"],
                            "status": "failed",
                            "error": f"timeout after {timeout_minutes * 60}s (pool)",
                            "original_score": args_d.get("original_score"),
                            "original_metric": args_d.get("original_metric", ""),
                            "matching_metric": "__timeout__",
                        }
                    except Exception as e:
                        result = {
                            "config_id": args_d["config_id"],
                            "status": "failed",
                            "error": f"worker exception: {str(e)[:300]}",
                            "original_score": args_d.get("original_score"),
                            "original_metric": args_d.get("original_metric", ""),
                            "matching_metric": "__exception__",
                        }

                    save_checkpoint(result)

                    cid = args_d["config_id"]
                    if result.get("status") == "completed":
                        success_count += 1
                        diff = result.get("score_diff", "?")
                        logger.info(f"  [+] {cid[:40]:40s} "
                                    f"原始={result['original_score']:.4f} "
                                    f"重评={result['avg_score']:.4f} "
                                    f"差异={diff} ({elapsed_cfg:.1f}s)")
                    else:
                        fail_count += 1
                        err = result.get("error", "?")[:60]
                        logger.warning(f"  [x] {cid[:40]:40s} 失败: {err} ({elapsed_cfg:.1f}s)")

                done_total = len(fut_map) - len(remaining_futures)
                if now - last_report >= 30:
                    elapsed_total = now - start_time
                    rate = done_total / elapsed_total * 3600 if elapsed_total > 0 else 0
                    logger.info(f"  进度: {done_total}/{total} (成功 {success_count}, 失败 {fail_count}) "
                                f"已耗时 {elapsed_total/60:.1f}min, "
                                f"处理速度 {rate:.0f} 配置/小时")
                    last_report = now

        except KeyboardInterrupt:
            logger.warning("收到 Ctrl+C，正在取消未完成的任务...")
            for fut in remaining_futures:
                fut.cancel()
            executor.shutdown(wait=False)
            raise
        finally:
            executor.shutdown(wait=True)

    total_elapsed = time.time() - start_time
    logger.info(f"\n评估完成: {total} 个配置, "
                f"成功 {success_count}, 失败 {fail_count}, "
                f"总耗时 {total_elapsed/60:.1f}min")

    # 重新从检查点加载全部结果用于分析
    checkpoint = load_checkpoint()
    eval_results = list(checkpoint.values())

    # 3. 对比分析
    logger.info(f"\n{'─' * 60}")
    logger.info(f"  步骤3: performance_score 一致性分析")
    logger.info(f"{'─' * 60}")
    analysis = analyze_consistency(eval_results)

    if "error" in analysis:
        logger.error(f"分析失败: {analysis['error']}")
    else:
        cons = analysis["consistency"]
        logger.info(f"  一致性分析结果:")
        logger.info(f"    总尝试: {analysis['total_attempted']}")
        logger.info(f"    已完成: {analysis['completed']}")
        logger.info(f"    失败:   {analysis['failed']}")
        logger.info(f"    原始得分均值: {cons['mean_original_score']:.4f}")
        logger.info(f"    重评得分均值: {cons['mean_reeval_score']:.4f}")
        logger.info(f"    得分差异均值: {cons['mean_score_diff']:.4f}")
        logger.info(f"    得分差异标准差: {cons['std_score_diff']:.4f}")
        logger.info(f"    相关性系数: {cons['correlation']:.4f}")

        if analysis["top_diffs"]:
            logger.info(f"\n  差异最大的 10 个配置:")
            for r in analysis["top_diffs"][:10]:
                logger.info(f"    {r['config_id'][:40]:40s} "
                            f"原始={r['original_score']:.4f} "
                            f"重评={r['reeval_score']:.4f} "
                            f"差异={r['score_diff']:+.4f}")

    # 4. 保存结果
    save_evaluation_results(kb_records, eval_results, analysis)

    logger.info(f"\n{'=' * 60}")
    logger.info(f"  完成! 结果保存在 {OUTPUT_DIR}")
    logger.info(f"{'=' * 60}")


if __name__ == "__main__":
    main()
