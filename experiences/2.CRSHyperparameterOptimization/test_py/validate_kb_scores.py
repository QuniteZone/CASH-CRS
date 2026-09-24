"""
validate_kb_scores.py — KB s_norm 验证脚本

验证 KB 中存储的 s_norm（归一化得分）是否准确：
在源数据集上重新运行相同配置，比较实际得分与 KB 存储值。

Case A: 高 s_norm 配置（在源数据集分数很高，但跨数据集迁移差）
Case B: 低 s_norm 配置（在源数据集分数较低，但跨数据集迁移好）

用法:
    cd experiences/2.CRSHyperparameterOptimization/
    python test_py/validate_kb_scores.py

输出:
    test_py/kb_validation_results/ 目录下的 JSON 结果文件
"""

import os
import sys
import json
import time
import copy
import math
import pickle
import sqlite3
import inspect
import traceback

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── 路径 ──
TEST_PY_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(TEST_PY_DIR)
PROJECT_ROOT = os.path.abspath(os.path.join(EXP_DIR, "../.."))
for _p in [PROJECT_ROOT, EXP_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils import load_config, save_json

# ===================================================================
# 配置定义
# ===================================================================

# Case A: 在源数据集上 s_norm 极高的配置
CASE_A = [
    # (config_id, source_dataset, 说明)
    ("e1m_7e698a31498b298f",   "musk_1116",                   "adaboost, s_norm=0.9994"),
    ("e1m_c0944b6603cb07f3",   "musk_1116",                   "adaboost, s_norm=0.9988"),
    ("e1m_766f769c61086d99",   "musk_1116",                   "decision_tree, s_norm=0.9988"),
    ("e1m_8fa1ae11c5587b0a",   "arsenic-male-lung_951",       "adaboost, s_norm=1.0000"),
    ("tabr_ca5bc7c92ca5e070",  "OVA_Prostate_1146",           "NeuralNetTorch, s_norm=1.0000"),
]

# Case B: 在源数据集上 s_norm 较低（或中等）的配置
CASE_B = [
    ("askl_d47850ef18528690",  "no2_547",                     "random_forest, s_norm=0.2998"),
    ("why_bc91e80724d1247b",   "Airlines_DepDelay_1M_42721",  "GradientBoostingTree, s_norm=0.0486"),
    ("why_3ae1b64f2947035b",   "delays_zurich_transport_42495", "XGBoost, s_norm=0.0784"),
    ("e1m_aaa920b6b1a7953b",   "quake_772",                   "random_forest, s_norm=0.5743"),
]

OUTPUT_DIR = os.path.join(TEST_PY_DIR, "kb_validation_results")

# ===================================================================
# KB 全量查询（直接从 SQLite 获取完整记录）
# ===================================================================
def get_full_records_from_kb(config_ids):
    """
    从 KB SQLite 数据库获取指定 config_id 的完整记录。

    Returns
    -------
    dict: {config_id: full_record_dict}
    """
    cfg = load_config()
    kb_db_path = os.path.join(PROJECT_ROOT, "DATA", "Storage", "cash_kb.db")

    if not os.path.exists(kb_db_path):
        print(f"[✗] KB 数据库不存在: {kb_db_path}")
        return {}

    conn = sqlite3.connect(kb_db_path)
    cur = conn.cursor()

    # 尝试直接 IN 查询
    results = {}
    missing = []
    for cid in config_ids:
        cur.execute("SELECT key, value FROM kv_store WHERE key = ?", (cid,))
        row = cur.fetchone()
        if row:
            results[cid] = json.loads(row[1])
        else:
            missing.append(cid)

    conn.close()

    if missing:
        print(f"[!] 以下 config_id 在 KB 中未找到: {missing}")

    return results

# ===================================================================
# 评估函数（直接使用原项目评分逻辑，无外部依赖）
# ===================================================================
def preprocess_data(df, is_classification, max_rows=10000, max_cols=300):
    """与原 3_run_configs.py 一致的预处理逻辑。"""
    # 行降采样
    if max_rows and len(df) > max_rows:
        if is_classification:
            target_col = df.columns[-1]
            y_temp = df[target_col]
            class_counts = y_temp.value_counts()
            if class_counts.min() >= 2:
                df, _ = train_test_split(
                    df, train_size=max_rows, random_state=42, stratify=y_temp,
                )
                df = df.reset_index(drop=True)
            else:
                df = df.sample(n=max_rows, random_state=42)
        else:
            df = df.sample(n=max_rows, random_state=42)
        print(f"    [降采样] {len(df)} 行")

    target_col = df.columns[-1]
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()

    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            mean_val = X[col].mean()
            X[col] = X[col].fillna(mean_val if not pd.isna(mean_val) else 0)
        else:
            mode_val = X[col].mode()
            X[col] = X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown")
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if not pd.api.types.is_numeric_dtype(y):
        mode_val = y.mode()
        y = y.fillna(mode_val[0] if not mode_val.empty else "Unknown")
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    elif is_classification:
        mode_val = y.mode()
        y = y.fillna(mode_val[0] if not mode_val.empty else "Unknown")
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    else:
        mean_val = y.mean()
        y = y.fillna(mean_val if not pd.isna(mean_val) else 0)

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    if not pd.api.types.is_numeric_dtype(y):
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str).fillna("Unknown")), index=y.index)
    else:
        y = y.replace([np.inf, -np.inf], np.nan)
        y = y.fillna(y.mean() if not pd.isna(y.mean()) else 0)

    # 特征标准化
    _num_cols = X.select_dtypes(include=["number"]).columns
    if len(_num_cols) > 0:
        _scaler = StandardScaler()
        X[_num_cols] = _scaler.fit_transform(X[_num_cols].astype(float))

    # 特征降维
    if max_cols and X.shape[1] > max_cols:
        from sklearn.decomposition import PCA
        _n_components = min(max_cols, X.shape[0])
        if _n_components < X.shape[1]:
            _orig_n = X.shape[1]
            _pca = PCA(n_components=_n_components, random_state=42)
            X_reduced = _pca.fit_transform(X)
            X = pd.DataFrame(X_reduced, index=X.index)
            print(f"    [PCA降维] {_orig_n} → {_n_components}")

    return X, y


def evaluate_model(model, X, y, is_classification, seeds=[42, 7, 15], test_size=0.2):
    """与原 3_run_configs.py 一致的评估逻辑。"""
    scores = []
    errors = []
    total_time = 0.0

    for seed in seeds:
        try:
            t0 = time.time()
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=seed,
                stratify=y if is_classification else None,
            )

            if isinstance(X_train, pd.DataFrame):
                if X_train.isna().any().any() or np.isinf(X_train.values).any():
                    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
                if y_train.isna().any() or np.isinf(y_train.values).any():
                    y_train = y_train.replace([np.inf, -np.inf], np.nan).fillna(
                        y_train.mean() if not pd.isna(y_train.mean()) else 0
                    )

            m = copy.deepcopy(model)
            if "MultinomialNB" in type(m).__name__:
                X_train = np.clip(X_train, 0, None)
            if type(m).__name__ in ("BernoulliNB", "MultinomialNB"):
                if getattr(m, "alpha", 1.0) == 0.0:
                    m.alpha = 1e-10
            m.fit(X_train, y_train)
            y_pred = m.predict(X_test)
            total_time += time.time() - t0

            y_pred_arr = np.asarray(y_pred)
            if np.isnan(y_pred_arr).any() or np.isinf(y_pred_arr).any():
                errors.append(f"seed_{seed}: NaN/inf in predictions")
                scores.append(0.0)
                continue

            if is_classification:
                score = f1_score(y_test, y_pred, average='macro')
            else:
                mae = mean_absolute_error(y_test, y_pred)
                baseline_mae = mean_absolute_error(
                    y_test, np.full(len(y_test), y_train.mean())
                )
                if baseline_mae > 1e-10:
                    score = 1.0 - mae / baseline_mae
                elif mae < 1e-10 and mae > 0:
                    score = 1.0
                else:
                    score = 0
                if score < 0:
                    score = 0
            score = 0.0 if (math.isnan(score) or math.isinf(score)) else score
            scores.append(round(score, 6))
        except Exception as e:
            scores.append(None)
            errors.append(f"seed_{seed}: {str(e)[:200]}")

    valid = [s for s in scores if s is not None]
    if not valid:
        return {"status": "failed", "error": "all evaluations failed", "errors": errors}

    result = {"status": "completed"}
    for i, s in enumerate(scores):
        result[f"score_{i+1}"] = s if s is not None else 0.0
    result["avg_score"] = round(float(np.mean(valid)), 6)
    result["std_score"] = round(float(np.std(valid)), 6) if len(valid) > 1 else 0.0
    result["training_time_s"] = round(total_time, 2)
    if errors:
        result["errors"] = errors
    return result


def instantiate_model(algo_name, hyperparams, is_classification):
    """实例化模型（仅 sklearn，与 3_run_configs.py 一致）。"""
    registry = _build_registry()
    alias_map = _build_alias()

    canonical = alias_map.get(algo_name, algo_name)
    if canonical not in registry:
        return None

    cls_clf, cls_rgr, default_params = registry[canonical]
    cls = cls_clf if is_classification else cls_rgr
    if cls is None:
        return None

    params = {}
    if isinstance(default_params, dict):
        nested = any(isinstance(v, dict) for v in default_params.values())
        if nested:
            params = dict(default_params.get(cls.__name__, {}))
        else:
            params = dict(default_params)

    PIPELINE_PARAMS = {
        "categorical_encoding", "category_coalescence", "imputation", "rescaling",
        "scoring", "enable_categorical", "cat_features", "ag_args",
        "proc.skew_threshold", "lr_scheduler", "args__batch_size",
        "args__data_parallel", "args__early_stopping_rounds", "args__epochs",
        "args__features_low", "args__features_high", "args__lr_scheduler",
        "args__steps", "args__warmup_ratio", "data_parallel", "epochs",
        "warmup_ratio", "category_coalescence_minority_coalescer_minimum_fraction",
        "rescaling_quantile_transformer_n_quantiles",
        "rescaling_quantile_transformer_output_distribution",
        "rescaling_robust_scaler_q_max", "rescaling_robust_scaler_q_min",
        "N_ensemble_configurations", "use_label_encoder", "max_depth_factor",
        "device", "subsample", "dropout_prob", "dropout",
        "normalize", "standardize",
        # XGBoost-specific internal params that shouldn't be passed
        "missing", "silent", "verbosity",
        # LightGBM
        "num_threads", "num_leaves", "min_data_in_leaf",
        # CatBoost
        "thread_count", "logging_level",
    }

    if isinstance(hyperparams, dict):
        for k, v in hyperparams.items():
            if k not in PIPELINE_PARAMS and not k.startswith("__"):
                params[k] = v

    # 参数映射
    PARAM_SYNONYM_MAP = {"iter": "max_iter", "early_stop": "early_stopping"}
    for src, dst in PARAM_SYNONYM_MAP.items():
        if src in params and dst not in params:
            params[dst] = params.pop(src)

    ALGO_PARAM_MAP = {
        "mlp": {
            "optimizer": "solver", "optimizer__weight_decay": "alpha",
            "learning_rate": "learning_rate_init", "max_epochs": "max_iter",
            "module__activation": "activation", "lr": "learning_rate_init",
        },
        "xgboost": {"eta": "learning_rate"},
        "hist_gradient_boosting": {"n_estimators": "max_iter"},
    }
    algo_map = ALGO_PARAM_MAP.get(canonical, {})
    for src, dst in algo_map.items():
        if src in params:
            params[dst] = params.pop(src)

    # 去掉框架专用参数
    prefix_keys = [k for k in params if k.startswith("module__") or k.startswith("args__") or k.startswith("params__")]
    for k in prefix_keys:
        params.pop(k, None)

    # float→int 转换
    for k, v in list(params.items()):
        if isinstance(v, float) and v == int(v):
            params[k] = int(v)

    # bool 转换
    for k in ("bootstrap", "shuffle", "warm_start", "oob_score",
              "probability", "nesterovs_momentum", "use_label_encoder",
              "fit_intercept", "shrinking", "average"):
        if k in params and isinstance(params.get(k), (int, np.integer)):
            params[k] = bool(params[k])

    # criterion 修正
    if "criterion" in params and params["criterion"] in ("gini", "entropy"):
        if not is_classification:
            params["criterion"] = "squared_error"
    if "criterion" in params and params["criterion"] in ("squared_error", "mae", "mse"):
        if is_classification:
            params["criterion"] = "gini"

    # 参数值映射（如 SAMME.R → SAMME）
    PARAM_VALUE_MAP = {
        "loss": {"log": "log_loss"},
        "algorithm": {"SAMME.R": "SAMME"},
        "activation": {"reglu": "relu", "gelu": "relu", "elu": "relu"},
        "solver": {"adamw": "adam"},
        "early_stopping": {"train": True, "valid": True, "off": False},
    }
    for param_name, value_map in PARAM_VALUE_MAP.items():
        if param_name in params and params[param_name] in value_map:
            params[param_name] = value_map[params[param_name]]

    # context 敏感的 loss 映射
    if canonical == "hist_gradient_boosting" and not is_classification:
        if params.get("loss") in ("deviance", "exponential"):
            params["loss"] = "squared_error"

    # loss 兜底
    if "loss" in params and params["loss"] == "auto":
        params["loss"] = "log_loss" if is_classification else "squared_error"
    if not is_classification and params.get("loss") in (
        "log_loss", "exponential", "deviance", "hinge",
        "perceptron", "modified_huber", "squared_hinge",
    ):
        params["loss"] = "squared_error"

    # 去掉 criterion for HistGradientBoosting (它不支持)
    if canonical == "hist_gradient_boosting" and "criterion" in params:
        del params["criterion"]

    # ── 关键：只保留模型 __init__ 接受的参数 ──
    valid_param_names = set()
    try:
        sig = inspect.signature(cls.__init__)
        for p_name in sig.parameters:
            if p_name != "self":
                valid_param_names.add(p_name)
    except Exception:
        pass  # introspection 失败则全部传入

    if valid_param_names:
        params = {k: v for k, v in params.items() if k in valid_param_names}

    return cls(**params)


def _build_registry():
    from sklearn.ensemble import (
        RandomForestClassifier, RandomForestRegressor,
        ExtraTreesClassifier, ExtraTreesRegressor,
        GradientBoostingClassifier, GradientBoostingRegressor,
        HistGradientBoostingClassifier, HistGradientBoostingRegressor,
        AdaBoostClassifier, AdaBoostRegressor,
    )
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.svm import SVC, SVR, LinearSVC
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.linear_model import (
        LogisticRegression, LinearRegression,
        SGDClassifier, SGDRegressor,
        PassiveAggressiveClassifier, PassiveAggressiveRegressor,
    )

    _N_JOBS = 2
    R = {}
    R["random_forest"] = (RandomForestClassifier, RandomForestRegressor, {"random_state": 42, "n_jobs": _N_JOBS})
    R["extra_trees"] = (ExtraTreesClassifier, ExtraTreesRegressor, {"random_state": 42, "n_jobs": _N_JOBS})
    R["gradient_boosting"] = (HistGradientBoostingClassifier, HistGradientBoostingRegressor, {"random_state": 42, "max_iter": 100})
    R["hist_gradient_boosting"] = (HistGradientBoostingClassifier, HistGradientBoostingRegressor, {"random_state": 42, "max_iter": 100})
    R["decision_tree"] = (DecisionTreeClassifier, DecisionTreeRegressor, {"random_state": 42})
    R["adaboost"] = (AdaBoostClassifier, AdaBoostRegressor, {"random_state": 42})
    R["k_nearest_neighbors"] = (KNeighborsClassifier, KNeighborsRegressor, {})
    R["mlp"] = (MLPClassifier, MLPRegressor, {"random_state": 42, "max_iter": 300})
    R["svm"] = (SVC, SVR, {"random_state": 42, "probability": True})
    R["libsvm_svc"] = (SVC, SVR, {"random_state": 42, "probability": True})
    R["linear_svc"] = (LinearSVC, None, {"random_state": 42, "max_iter": 1000})
    R["gaussian_nb"] = (GaussianNB, None, {})
    R["bernoulli_nb"] = (BernoulliNB, None, {})
    R["multinomial_nb"] = (MultinomialNB, None, {})
    R["lda"] = (LinearDiscriminantAnalysis, None, {})
    R["qda"] = (QuadraticDiscriminantAnalysis, None, {})
    R["sgd"] = (SGDClassifier, SGDRegressor, {"random_state": 42})
    R["passive_aggressive"] = (PassiveAggressiveClassifier, PassiveAggressiveRegressor, {"random_state": 42})
    R["linear_model"] = (
        LogisticRegression, LinearRegression,
        {"LogisticRegression": {"max_iter": 1000, "random_state": 42, "n_jobs": _N_JOBS},
         "LinearRegression": {"n_jobs": _N_JOBS}},
    )

    try:
        import xgboost as xgb
        R["xgboost"] = (xgb.XGBClassifier, xgb.XGBRegressor, {"random_state": 42, "verbosity": 0, "n_jobs": _N_JOBS, "device": "cpu", "tree_method": "hist"})
    except ImportError:
        pass
    try:
        import lightgbm as lgb
        R["lightgbm"] = (lgb.LGBMClassifier, lgb.LGBMRegressor, {"random_state": 42, "verbose": -1, "n_jobs": _N_JOBS})
    except ImportError:
        pass
    try:
        import catboost as cb
        R["catboost"] = (cb.CatBoostClassifier, cb.CatBoostRegressor, {"random_state": 42, "verbose": 0, "thread_count": _N_JOBS, "task_type": "CPU"})
    except ImportError:
        pass

    return R


def _build_alias():
    return {
        "RandomForest": "random_forest", "RandomForestClassifier": "random_forest",
        "RandomForestRegressor": "random_forest", "rf": "random_forest",
        "ExtraTrees": "extra_trees", "ExtraTreesClassifier": "extra_trees",
        "ExtraTreesRegressor": "extra_trees",
        "GradientBoostingClassifier": "hist_gradient_boosting",
        "GradientBoostingRegressor": "hist_gradient_boosting",
        "GradientBoostingTree": "hist_gradient_boosting",
        "HistGradientBoostingTree": "hist_gradient_boosting",
        "gradient_boosting": "hist_gradient_boosting",
        "XGBoost": "xgboost", "XGBClassifier": "xgboost",
        "xgboost": "xgboost", "xgb": "xgboost",
        "LightGBM": "lightgbm",
        "CatBoost": "catboost",
        "DecisionTreeClassifier": "decision_tree",
        "decision_tree": "decision_tree",
        "AdaBoostClassifier": "adaboost", "AdaBoostRegressor": "adaboost",
        "adaboost": "adaboost",
        "KNeighbors": "k_nearest_neighbors", "KNeighborsClassifier": "k_nearest_neighbors",
        "MLP": "mlp", "MLPClassifier": "mlp", "nn": "mlp",
        "FTTransformer": "mlp", "FT Transformer": "mlp",
        "NeuralNetTorch": "mlp", "NeuralNetFastAI": "mlp",
        "Resnet": "mlp", "SAINT": "mlp", "TabPFN": "mlp",
        "SVM": "svm", "svm": "svm", "libsvm_svc": "svm",
        "LogisticRegression": "linear_model", "lr": "linear_model",
        "LinearModel": "linear_model", "linear_model": "linear_model",
        "SGDClassifier": "sgd", "SGDRegressor": "sgd",
        "PassiveAggressiveClassifier": "passive_aggressive",
    }


def determine_task_type(csv_path):
    """
    通过检查 CSV 目标列（最后一列）确定任务类型。
    唯一值 <= 10 → classification, 否则 regression。
    """
    try:
        df = pd.read_csv(csv_path, nrows=10000)
        target_col = df.columns[-1]
        y = df[target_col].dropna()
        unique_vals = y.nunique()
        if y.dtype == 'object' or unique_vals <= 10:
            return "classification", unique_vals
        else:
            return "regression", unique_vals
    except Exception as e:
        print(f"    [✗] 无法确定任务类型: {e}")
        return "unknown", 0


def get_kb_normalization(record, config_id, is_classification):
    """
    从 KB 记录中提取原始指标和归一化信息。

    Returns dict with KB info for comparison.
    """
    perf = record.get("Performance_Outcomes", {})
    algo_conf = record.get("Algorithm_Configuration", {})

    return {
        "config_id": config_id,
        "kb_algorithm": algo_conf.get("Algorithm", "N/A"),
        "kb_original_metric": perf.get("Original_Metric", "N/A"),
        "kb_original_score": perf.get("Original_Score", None),
        "kb_normalized_score": perf.get("Normalized_Score", None),
        "kb_rank_score": perf.get("Rank_Score", None),
        "kb_hyperparameters": algo_conf.get("Hyperparameters", {}),
        "kb_dataset": record.get("Dataset_Meta_Info", {}).get("Name", "N/A"),
    }


# ===================================================================
# 主流程
# ===================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    config = load_config()
    source_dir = config["datasets"]["source_dir"]

    print("=" * 70)
    print("  KB s_norm 验证脚本")
    print("  目的: 验证 KB 中存储的 s_norm 是否准确")
    print("=" * 70)

    # 收集所有需要验证的 config_id
    all_cases = []
    for cid, ds, desc in CASE_A:
        all_cases.append(("A", cid, ds, desc))
    for cid, ds, desc in CASE_B:
        all_cases.append(("B", cid, ds, desc))

    config_ids = [cid for _, cid, _, _ in all_cases]

    # ── 1. 从 KB 获取完整记录 ──
    print("\n[1/4] 从 KB 获取配置记录...")
    kb_records = get_full_records_from_kb(config_ids)
    if not kb_records:
        print("[✗] 无法从 KB 获取任何记录，终止。")
        return
    print(f"  [✓] 获取 {len(kb_records)} 条记录")

    # ── 2. 准备验证信息 ──
    print("\n[2/4] 准备验证信息...")
    validation_items = []
    for case_type, cid, ds_name, desc in all_cases:
        if cid not in kb_records:
            print(f"  [✗] 跳过 {cid}: KB 中无记录")
            continue

        record = kb_records[cid]
        csv_path = os.path.join(source_dir, f"{ds_name}.csv")

        if not os.path.exists(csv_path):
            print(f"  [✗] 跳过 {cid}: CSV 不存在 {csv_path}")
            continue

        kb_info = get_kb_normalization(record, cid, is_classification=True)
        task_type, n_unique = determine_task_type(csv_path)
        is_cls = task_type == "classification"

        print(f"  [{case_type}] {cid:40s} → {ds_name:30s} | "
              f"task={task_type:14s} | {desc}")

        validation_items.append({
            "case_type": case_type,
            "config_id": cid,
            "source_dataset": ds_name,
            "description": desc,
            "csv_path": csv_path,
            "task_type": task_type,
            "is_classification": is_cls,
            "target_unique_values": n_unique,
            "kb_info": kb_info,
        })

    if not validation_items:
        print("[✗] 没有可验证的配置，终止。")
        return

    # ── 3. 重新评估每个配置 ──
    print(f"\n[3/4] 在源数据集上重新评估 {len(validation_items)} 个配置...")
    all_results = []

    for i, item in enumerate(validation_items):
        cid = item["config_id"]
        ds_name = item["source_dataset"]
        is_cls = item["is_classification"]
        csv_path = item["csv_path"]
        hp = item["kb_info"]["kb_hyperparameters"]
        algo_name = item["kb_info"]["kb_algorithm"]

        print(f"\n  [{i+1}/{len(validation_items)}] {cid}")
        print(f"    数据集: {ds_name}")
        print(f"    算法:   {algo_name}")
        print(f"    类型:   {'classification' if is_cls else 'regression'}")
        print(f"    KB s_norm: {item['kb_info']['kb_normalized_score']}")
        print(f"    KB 原始分: {item['kb_info']['kb_original_score']}")

        # 加载 CSV
        t_start = time.time()
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"    [✗] CSV 读取失败: {e}")
            continue

        # 预处理
        try:
            X, y = preprocess_data(df, is_cls)
        except Exception as e:
            print(f"    [✗] 预处理失败: {e}")
            traceback.print_exc()
            continue

        # 实例化模型
        try:
            model = instantiate_model(algo_name, hp, is_cls)
            if model is None:
                print(f"    [✗] 模型实例化失败: algo={algo_name}")
                continue
        except Exception as e:
            print(f"    [✗] 模型实例化异常: {e}")
            traceback.print_exc()
            continue

        # 评估
        try:
            eval_result = evaluate_model(model, X, y, is_cls)
        except Exception as e:
            print(f"    [✗] 评估异常: {e}")
            traceback.print_exc()
            continue

        elapsed = time.time() - t_start
        actual_score = eval_result.get("avg_score", None)

        print(f"    实际 avg_score: {actual_score}")
        print(f"    实际 std_score: {eval_result.get('std_score', 'N/A')}")
        print(f"    KB s_norm:      {item['kb_info']['kb_normalized_score']}")
        diff = None
        if actual_score is not None and item["kb_info"]["kb_normalized_score"] is not None:
            diff = actual_score - item["kb_info"]["kb_normalized_score"]
            print(f"    差异:           {diff:+.6f}")
        print(f"    耗时:           {elapsed:.1f}s")
        print(f"    状态:           {eval_result.get('status', 'unknown')}")

        result_entry = {
            "case_type": item["case_type"],
            "config_id": cid,
            "source_dataset": ds_name,
            "algorithm": algo_name,
            "task_type": item["task_type"],
            "eval_result": eval_result,
            "kb_info": item["kb_info"],
            "comparison": {
                "actual_avg_score": actual_score,
                "kb_normalized_score": item["kb_info"]["kb_normalized_score"],
                "kb_original_score": item["kb_info"]["kb_original_score"],
                "difference": diff,
                "match": abs(diff) < 0.05 if diff is not None else None,
            },
            "elapsed_seconds": round(elapsed, 1),
        }
        all_results.append(result_entry)

    # ── 4. 保存并汇总 ──
    print(f"\n[4/4] 保存结果...")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output = {
        "timestamp": timestamp,
        "summary": {
            "total_configs": len(validation_items),
            "successful": sum(1 for r in all_results if r["eval_result"].get("status") == "completed"),
            "failed": sum(1 for r in all_results if r["eval_result"].get("status") != "completed"),
        },
        "case_a_results": [r for r in all_results if r["case_type"] == "A"],
        "case_b_results": [r for r in all_results if r["case_type"] == "B"],
    }

    out_path = os.path.join(OUTPUT_DIR, f"kb_validation_{timestamp}.json")
    save_json(output, out_path)
    print(f"  [✓] 结果保存至: {out_path}")

    # ── 汇总表格 ──
    print("\n" + "=" * 70)
    print("  验证汇总")
    print("=" * 70)
    print(f"  {'Config ID':35s} | {'Case':4s} | {'Dataset':25s} | {'KB s_norm':10s} | {'实际得分':10s} | {'差异':10s}")
    print(f"  {'-'*35} | {'-'*4} | {'-'*25} | {'-'*10} | {'-'*10} | {'-'*10}")
    for r in all_results:
        c = r["comparison"]
        kb_s = f"{c['kb_normalized_score']:.4f}" if c['kb_normalized_score'] is not None else "N/A"
        act = f"{c['actual_avg_score']:.4f}" if c['actual_avg_score'] is not None else "N/A"
        diff = f"{c['difference']:+.4f}" if c['difference'] is not None else "N/A"
        print(f"  {r['config_id']:35s} | {r['case_type']:4s} | {r['source_dataset']:25s} | {kb_s:>10s} | {act:>10s} | {diff:>10s}")

    print("\n" + "=" * 70)
    print("  备注:")
    print("  - KB s_norm 是归一化得分（原始分经 min-max 归一化到 [0,1]）")
    print("  - 实际得分是 3 次 random seed 的平均分")
    print("  - 对于仅有 1 条记录的 dataset，Normalized_Score = Original_Score")
    print("=" * 70)


if __name__ == "__main__":
    main()
