"""
algorithm_registry.py — 算法注册表与模型实例化

提供算法注册、别名映射、参数映射、模型实例化等能力。
从 3_run_configs.py 迁移而来，保持逻辑完全一致。
"""
import math
import os
import logging
import inspect
import numpy as np

logger = logging.getLogger(__name__)

# ===================================================================
# 全局变量：设备与并行
# ===================================================================
_DEVICE = "cpu"    # 由 set_device() 控制
_N_JOBS = 2        # 算法内部并行线程数，由 set_n_jobs() 控制
_N_GPUS = None
_CLAMP_LOG = set()  # learning_rate 钳位日志去重


def set_device(device):
    """设置设备类型（"cpu" 或 "cuda"），影响 XGBoost/CatBoost 的默认训练设备。"""
    global _DEVICE
    _DEVICE = device
    logger.info("设备模式: %s", device)


def get_device():
    """获取当前设备类型。"""
    return _DEVICE


def set_n_jobs(n_jobs):
    """设置算法内部并行线程数，必须在 get_registry() 之前调用。"""
    global _N_JOBS
    _N_JOBS = n_jobs
    logger.info("n_jobs: %d", n_jobs)


def get_n_jobs():
    """获取当前并行线程数。"""
    return _N_JOBS


def detect_gpu_count():
    """检测可用 GPU 数量。"""
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
        return sum(1 for line in r.stdout.split("\n") if line.strip().startswith("GPU "))
    except Exception:
        return 0


def assign_gpu():
    """按 PID 轮询分配 GPU，避免并行 worker 争抢同一张卡。"""
    global _N_GPUS
    if _N_GPUS is None:
        _N_GPUS = detect_gpu_count()
    if _N_GPUS <= 1:
        return
    pid = os.getpid()
    gpu_id = pid % _N_GPUS
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    logger.info("  GPU=%d (PID=%d, total=%d)", gpu_id, pid, _N_GPUS)


# ===================================================================
# 算法注册表
# ===================================================================
def _init_registry():
    """初始化算法注册表与别名映射。"""
    R = {}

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

    R["random_forest"] = (RandomForestClassifier, RandomForestRegressor, {"random_state": 42, "n_jobs": _N_JOBS})
    R["extra_trees"] = (ExtraTreesClassifier, ExtraTreesRegressor, {"random_state": 42, "n_jobs": _N_JOBS})
    R["gradient_boosting"] = (
        HistGradientBoostingClassifier, HistGradientBoostingRegressor,
        {"random_state": 42, "max_iter": 100},
    )
    R["hist_gradient_boosting"] = (
        HistGradientBoostingClassifier, HistGradientBoostingRegressor,
        {"random_state": 42, "max_iter": 100},
    )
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
    R["passive_aggressive"] = (
        PassiveAggressiveClassifier, PassiveAggressiveRegressor, {"random_state": 42},
    )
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

    ALIAS = {
        "RandomForest": "random_forest", "RandomForestClassifier": "random_forest",
        "RandomForestRegressor": "random_forest", "rf": "random_forest", "random_forest": "random_forest",
        "ExtraTrees": "extra_trees", "ExtraTreesClassifier": "extra_trees",
        "ExtraTreesRegressor": "extra_trees", "extra_trees": "extra_trees",
        "GradientBoostingClassifier": "hist_gradient_boosting",
        "GradientBoostingRegressor": "hist_gradient_boosting",
        "GradientBoostingTree": "hist_gradient_boosting",
        "HistGradientBoostingTree": "hist_gradient_boosting",
        "HistGradientBoostingClassifier": "hist_gradient_boosting",
        "HistGradientBoostingRegressor": "hist_gradient_boosting",
        "gradient_boosting": "hist_gradient_boosting",
        "XGBoost": "xgboost", "XGBClassifier": "xgboost", "XGBRegressor": "xgboost",
        "xgboost": "xgboost", "xgb": "xgboost",
        "LightGBM": "lightgbm", "lightgbm": "lightgbm",
        "LGBMClassifier": "lightgbm", "LGBMRegressor": "lightgbm",
        "CatBoost": "catboost", "catboost": "catboost",
        "CatBoostClassifier": "catboost", "CatBoostRegressor": "catboost",
        "DecisionTreeClassifier": "decision_tree",
        "DecisionTreeRegressor": "decision_tree",
        "decision_tree": "decision_tree",
        "AdaBoostClassifier": "adaboost", "AdaBoostRegressor": "adaboost",
        "adaboost": "adaboost",
        "KNeighbors": "k_nearest_neighbors",
        "KNeighborsClassifier": "k_nearest_neighbors",
        "KNeighborsRegressor": "k_nearest_neighbors",
        "k_nearest_neighbors": "k_nearest_neighbors",
        "MLP": "mlp", "MLPClassifier": "mlp", "MLPRegressor": "mlp",
        "mlp": "mlp", "nn": "mlp",
        "FTTransformer": "mlp", "FT Transformer": "mlp",
        "NeuralNetTorch": "mlp", "NeuralNetFastAI": "mlp",
        "Resnet": "mlp", "SAINT": "mlp", "TabPFN": "mlp",
        "SVM": "svm", "SVC": "svm", "SVR": "svm",
        "svm": "svm", "libsvm_svc": "svm",
        "LinearSVC": "linear_svc", "linear_svc": "linear_svc",
        "gaussian_nb": "gaussian_nb", "GaussianNB": "gaussian_nb",
        "bernoulli_nb": "bernoulli_nb", "BernoulliNB": "bernoulli_nb",
        "multinomial_nb": "multinomial_nb", "MultinomialNB": "multinomial_nb",
        "lda": "lda", "LinearDiscriminantAnalysis": "lda",
        "qda": "qda", "QuadraticDiscriminantAnalysis": "qda",
        "LogisticRegression": "linear_model", "LinearRegression": "linear_model",
        "LinearModel": "linear_model", "linear_model": "linear_model",
        "lr": "linear_model",
        "sgd": "sgd", "SGDClassifier": "sgd", "SGDRegressor": "sgd",
        "PassiveAggressiveClassifier": "passive_aggressive",
        "PassiveAggressiveRegressor": "passive_aggressive",
        "passive_aggressive": "passive_aggressive",
    }

    return R, ALIAS


_REGISTRY = None
_ALIAS = None


def get_registry():
    """获取算法注册表（延迟初始化单例）。"""
    global _REGISTRY, _ALIAS
    if _REGISTRY is None:
        _REGISTRY, _ALIAS = _init_registry()
    return _REGISTRY, _ALIAS


# ===================================================================
# 管道参数过滤
# ===================================================================
PIPELINE_PARAMS = {
    "categorical_encoding", "category_coalescence",
    "imputation", "rescaling",
    "scoring",
    "enable_categorical", "cat_features",
    "ag_args", "proc.skew_threshold",
    "lr_scheduler",
    "args__batch_size", "args__data_parallel", "args__early_stopping_rounds",
    "args__epochs", "args__features_low", "args__features_high",
    "args__lr_scheduler", "args__steps", "args__warmup_ratio",
    "data_parallel", "epochs", "warmup_ratio",
    "category_coalescence_minority_coalescer_minimum_fraction",
    "rescaling_quantile_transformer_n_quantiles",
    "rescaling_quantile_transformer_output_distribution",
    "rescaling_robust_scaler_q_max",
    "rescaling_robust_scaler_q_min",
    # Framework-specific non-algorithm params
    "N_ensemble_configurations",
    "use_label_encoder",
    "max_depth_factor",
    "device",
}

# ===================================================================
# 参数映射表
# ===================================================================
PARAM_SYNONYM_MAP = {"iter": "max_iter", "early_stop": "early_stopping"}

ALGO_PARAM_MAP = {
    "mlp": {
        "optimizer": "solver",
        "optimizer__weight_decay": "alpha",
        "learning_rate": "learning_rate_init",
        "max_epochs": "max_iter",
        "module__activation": "activation",
        "lr": "learning_rate_init",
    },
    "xgboost": {"eta": "learning_rate"},
    "hist_gradient_boosting": {"n_estimators": "max_iter"},
}

ALGO_PARAM_DROP = {
    "mlp": {
        "module__n_layers", "module__d_token",
        "module__attention_dropout", "module__d_ffn_factor",
        "module__ffn_dropout", "module__residual_dropout",
        "module__kv_compression", "module__kv_compression_sharing",
        "module__n_heads", "module__prenormalization", "module__token_bias",
        "module__initialization", "use_checkpoints",
        "params__depth", "params__dim", "params__dropout", "params__heads",
        "module__d_embedding", "module__d_layers", "module__dropout",
        "module__d", "module__d_hidden_factor", "module__hidden_dropout",
        "module__normalization",
    },
    "sgd": {"subsample"},
    "svm": {"subsample"},
    "random_forest": {"subsample"},
    "extra_trees": {"subsample"},
}

PARAM_VALUE_MAP = {
    "loss": {"log": "log_loss"},
    "algorithm": {"SAMME.R": "SAMME"},
    "activation": {"reglu": "relu", "gelu": "relu", "elu": "relu"},
    "solver": {"adamw": "adam"},
    "early_stopping": {"train": True, "valid": True, "off": False},
    "penalty": {"L1": "l1", "L2": "l2", "L1L2": "elasticnet", "ELASTICNET": "elasticnet"},
}

PARAM_VALUE_MAP_CONTEXTUAL = {
    "passive_aggressive": {
        "loss": {"squared_hinge": "epsilon_insensitive"},
    },
    "hist_gradient_boosting": {
        "loss": {
            "deviance": "squared_error",
            "exponential": "squared_error",
        },
    },
}


# ===================================================================
# 参数映射逻辑
# ===================================================================
def apply_param_mapping(params, canonical):
    """系统化参数映射（同义词、算法特定映射、管道参数过滤）。"""
    dropped = {}

    for src, dst in PARAM_SYNONYM_MAP.items():
        if src in params and dst not in params:
            params[dst] = params.pop(src)

    algo_map = ALGO_PARAM_MAP.get(canonical, {})
    for src, dst in algo_map.items():
        if src in params:
            params[dst] = params.pop(src)

    algo_drop = ALGO_PARAM_DROP.get(canonical, set())
    for k in algo_drop:
        if k in params:
            dropped[k] = params.pop(k)

    leftover = {k: v for k, v in params.items()
                if k.startswith("module__") or k.startswith("args__") or k.startswith("params__")}
    dropped.update(leftover)
    params = {k: v for k, v in params.items()
              if not k.startswith("module__") and not k.startswith("args__") and not k.startswith("params__")}

    depth = params.pop("hidden_layer_depth", None) or params.pop("depth", None)
    nodes = params.pop("num_nodes_per_layer", None) or params.pop("width", None)
    if depth is not None and nodes is not None:
        params["hidden_layer_sizes"] = tuple([int(nodes)] * int(depth))

    for param_name, value_map in PARAM_VALUE_MAP.items():
        if param_name in params and params[param_name] in value_map:
            params[param_name] = value_map[params[param_name]]

    return params, dropped


# ===================================================================
# 模型实例化
# ===================================================================
def instantiate_model(algo_name, config, is_classification, n_features=None):
    """根据算法名和超参数字典实例化模型。"""
    registry, alias_map = get_registry()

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

    if isinstance(config, dict):
        for k, v in config.items():
            if k not in PIPELINE_PARAMS and not k.startswith("__"):
                params[k] = v

    params, _ = apply_param_mapping(params, canonical)

    for k, v in list(params.items()):
        if isinstance(v, float) and v == int(v):
            params[k] = int(v)
    for k in ("bootstrap", "shuffle", "warm_start", "oob_score",
              "probability", "nesterovs_momentum", "use_label_encoder",
              "fit_intercept", "shrinking"):
        if k in params and isinstance(params[k], (int, np.integer)):
            params[k] = bool(params[k])

    if "criterion" in params and params["criterion"] in ("gini", "entropy"):
        if not is_classification:
            params["criterion"] = "squared_error"
    if "criterion" in params and params["criterion"] in ("squared_error", "mae", "mse"):
        if is_classification:
            params["criterion"] = "gini"

    if canonical == "sgd" and not is_classification:
        if params.get("loss") in ("log_loss", "perceptron", "hinge", "squared_hinge", "modified_huber"):
            params["loss"] = "squared_error"

    if "loss" in params and params["loss"] == "auto":
        params["loss"] = "log_loss" if is_classification else "squared_error"
    if "loss" in params and params["loss"] == "exponential" and is_classification:
        params["loss"] = "log_loss"

    if "average" in params and isinstance(params["average"], (int, np.integer)):
        params["average"] = bool(params["average"])

    if canonical in PARAM_VALUE_MAP_CONTEXTUAL:
        for param_name, value_map in PARAM_VALUE_MAP_CONTEXTUAL[canonical].items():
            if param_name in params and params[param_name] in value_map:
                if not is_classification:
                    params[param_name] = value_map[params[param_name]]

    if canonical == "hist_gradient_boosting" and params.get("loss") == "deviance":
        params["loss"] = "log_loss" if is_classification else "squared_error"

    if not is_classification and params.get("loss") in (
        "log_loss", "exponential", "deviance", "hinge",
        "perceptron", "modified_huber", "squared_hinge",
    ):
        params["loss"] = "squared_error"
    if is_classification and params.get("loss") in (
        "squared_error", "absolute_error", "huber", "quantile",
        "epsilon_insensitive", "squared_epsilon_insensitive",
    ):
        params["loss"] = "log_loss"

    for k, v in list(params.items()):
        if isinstance(v, str):
            try:
                params[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except (ValueError, TypeError):
                pass

    # 对 sklearn 已知大小写敏感的字符串参数做统一小写化
    _CASE_SENSITIVE_STR_PARAMS = {
        "penalty", "loss", "solver", "activation", "kernel",
        "class_weight", "boosting_type", "multi_class",
    }
    for k in _CASE_SENSITIVE_STR_PARAMS:
        if k in params and isinstance(params[k], str):
            params[k] = params[k].lower()

    # LogisticRegression solver/penalty 兼容性修正
    # lbfgs/newton-cg/sag 只支持 l2 或 None；l1/elasticnet 需要 saga 或 liblinear
    # 注意：LogisticRegression 默认 solver 是 lbfgs，即使 params 中没有 solver 也需要检查
    if "penalty" in params:
        _penalty = params["penalty"]
        _solver = params.get("solver", "lbfgs")  # sklearn 默认 solver 是 lbfgs
        if _penalty in ("l1", "elasticnet") and _solver in ("lbfgs", "newton-cg", "sag"):
            logger.info("  修正 solver/penalty 不兼容: solver=%s 不支持 penalty=%s，切换为 saga",
                        _solver, _penalty)
            params["solver"] = "saga"

    # 限制极端参数值
    for lr_key in ("learning_rate", "eta"):
        if lr_key in params and isinstance(params[lr_key], (int, float)):
            if params[lr_key] > 1.0:
                _clamp_key = (lr_key, round(params[lr_key], 6))
                if _clamp_key not in _CLAMP_LOG:
                    _CLAMP_LOG.add(_clamp_key)
                    logger.warning("  clamping %s from %s to 1.0", lr_key, params[lr_key])
                params[lr_key] = 1.0

    if "max_features" in params and isinstance(params["max_features"], (int, float)):
        if params["max_features"] <= 0:
            logger.warning("  clamping max_features from %s to 1", params["max_features"])
            params["max_features"] = 1
    if canonical == "hist_gradient_boosting" and "max_features" in params:
        if params["max_features"] is None:
            params.pop("max_features")
            logger.info("  hist_gb 不支持 max_features=None，已移除")
        elif isinstance(params["max_features"], str) and n_features and n_features > 0:
            _old_val = params["max_features"]
            _nf = float(n_features)
            if _old_val == "sqrt":
                _frac = max(min(1.0 / math.sqrt(_nf), 1.0), 1.0 / _nf)
            elif _old_val == "log2":
                _frac = max(min(math.log2(_nf) / _nf, 1.0), 1.0 / _nf)
            else:
                _frac = 1.0
            params["max_features"] = _frac
            logger.warning("  hist_gb 不支持 max_features='%s'，已按 n_features=%d 换算为 %.4f",
                           _old_val, n_features, _frac)
        elif isinstance(params["max_features"], str):
            _old_val = params["max_features"]
            params["max_features"] = 1.0
            logger.warning("  hist_gb 不支持 max_features='%s'（n_features 未知），已替换为 1.0", _old_val)
    for _key, _min_val in (("min_samples_leaf", 1), ("min_samples_split", 2), ("subsample", 0.1)):
        if _key in params and isinstance(params[_key], (int, float)) and params[_key] < _min_val:
            logger.warning("  clamping %s from %s to %s", _key, params[_key], _min_val)
            params[_key] = _min_val

    if canonical == "xgboost":
        params["device"] = _DEVICE
        if params.get("tree_method") in ("gpu_hist", "gpu_exact"):
            logger.warning("  tree_method='%s' not supported on CPU, falling back to 'hist'", params["tree_method"])
            params["tree_method"] = "hist"
    elif canonical == "catboost":
        params["task_type"] = "GPU" if _DEVICE == "cuda" else "CPU"

    try:
        return cls(**params)
    except TypeError:
        try:
            sig = inspect.signature(cls.__init__)
            valid = set(sig.parameters.keys())
            invalid = {k for k in params if k not in valid and k != "self"}
            for k in invalid:
                params.pop(k, None)
            return cls(**params)
        except Exception:
            return None
    except Exception:
        return None
