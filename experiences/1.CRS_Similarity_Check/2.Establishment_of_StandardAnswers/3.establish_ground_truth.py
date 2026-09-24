"""
3.establish_ground_truth.py - 标准答案建立（第一步）

对每个测试数据集，遍历其在知识库中所有对应的（算法，配置）记录，
在统一环境下进行 train_test_split 评估，记录所有配置的性能得分，
每个数据集单独保存到 QuestionBank/ 目录下。

流程:
  1. 加载候选配置索引 (candidate_index.json)
  2. 初始化算法注册表
  3. 遍历数据集，对其所有历史配置逐一评分
  4. 每个数据集结果保存到 QuestionBank/{数据集名}.json

配置方式: 直接修改下方 ===== 运行配置 ===== 区域的常量。
"""

import os
import sys
import json
import time
import copy
import random
import warnings
import hashlib
import multiprocessing as mp
from datetime import datetime
from collections import defaultdict
from functools import partial

# 限制每个进程的 BLAS 线程数为 1，避免多进程下的 CPU 过度订阅
# 128 个 worker × N 个 BLAS 线程会远超物理核心数，导致上下文切换风暴
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error

warnings.filterwarnings("ignore")

# 路径体系
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../.."))
SOURCE_DATA_DIR = os.path.join(PROJECT_ROOT, "DATA", "SourceDatasets")
OUTPUT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

# ===== 运行配置（直接修改此处，无需命令行参数） =====

# 评估重复次数: 1=快速, 3=完整（3次 train_test_split 取平均）
N_EVAL_REPEATS = 3

# 并行进程数（系统 cgroup 限制 24 CPU，推荐 22 留余量）
N_JOBS = 22

# 显式指定要处理的数据集文件名列表。
# 空列表 [] = 处理 candidate_index 中所有数据集。
# 非空列表 = 只处理列表中的数据集，不在此的自动跳过。
DATASET_NAMES = [
    # "2dplanes_215.csv",
    "Bike_Sharing_Demand_42713.csv",
    # "Contraceptive-Method-Choice_43701.csv",
    # "GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM-2_001_40649.csv",
    # "GTSRB-HOG02_41988.csv",
    # "GesturePhaseSegmentationProcessed_4538.csv",
    # "Higgs_42769.csv",
    # "JapaneseVowels_375.csv",
    # "MiniBooNE_41150.csv",
    # "OVA_Lung_1130.csv",
    # "QSAR-TID-10980_3277.csv",
    # "ada_41156.csv",
    # "adult_1590.csv",
    # "analcatdata_authorship_458.csv",
    # "analcatdata_bankruptcy_476.csv",
    # "analcatdata_cyyoung9302_479.csv",
    # "analcatdata_germangss_475.csv",
    # "analcatdata_supreme_504.csv",
    # "analcatdata_supreme_728.csv",
    # "appendicitis_1456.csv",
    # "arsenic-female-lung_513.csv",
    # "black_friday_41540.csv",
    # "boston_531.csv",
    # "breast-w_15.csv",
    # "breast_45669.csv",
    # "calendarDOW_40663.csv",
    # "car_40975.csv",
    # "car_991.csv",
    # "cars1_40700.csv",
    # "churn_40701.csv",
    # "cleveland-nominal_40711.csv",
    # "cleveland_194.csv",
    # "cmc_23.csv",
    # "colleges_42727.csv",
    # "colleges_aaup_897.csv",
    # "colleges_usnews_538.csv",
    # "collins_40971.csv",
    # "connect-4_1591.csv",
    # "connect-4_40668.csv",
    # "credit-approval_29.csv",
    # "credit-g_31.csv",
    # "delays_zurich_transport_42495.csv",
    # "eeg-eye-state_1471.csv",
    # "elevators_846.csv",
    # "eye_movements_1044.csv",
    # "fabert_41164.csv",
    # "flags_285.csv",
    # "fri_c0_500_5_884.csv",
    # "fri_c2_500_50_920.csv",
    # "fri_c3_500_10_936.csv",
    # "fri_c3_500_50_645.csv",
    # "hayes-roth_329.csv",
    # "heart-statlog_53.csv",
    # "hiva_agnostic_1039.csv",
    # "house_16H_821.csv",
    # "houses_823.csv",
    # "jannis_41168.csv",
    # "kr-vs-k_1481.csv",
    # "labor_4.csv",
    # "lupus_472.csv",
    # "madeline_41144.csv",
    # "mushroom_43923.csv",
    # "musk_1116.csv",
    # "nyc-taxi-green-dec-2016_42729.csv",
    # "oil_spill_311.csv",
    # "okcupid-stem_42734.csv",
    # "one-hundred-plants-margin_1491.csv",
    # "pc1_1068.csv",
    # "pm10_750.csv",
    # "prnn_synth_464.csv",
    # "quake_550.csv",
    # "robert_41165.csv",
    # "seattlecrime6_42496.csv",
    # "segment_40984.csv",
    # "socmob_934.csv",
    # "soybean_42.csv",
    # "spambase_44.csv",
    # "spoken-arabic-digit_1503.csv",
    # "threeOf9_40690.csv",
    # "twonorm_1507.csv",
    # "volcanoes-a2_1528.csv",
    # "volcanoes-e1_1542.csv",
    # "wind_847.csv",
    # "wine-quality-white_40498.csv",
]

# 输出目录：每个数据集的结果保存为 QuestionBank/{数据集名}.json
QUESTION_BANK_DIR = os.path.join(OUTPUT_DIR, "QuestionBank")

# =====================================================

# 文件日志（由 setup_logging 初始化）
_LOG_FILE = None


def setup_logging():
    """创建日志文件，返回日志路径。"""
    global _LOG_FILE
    log_dir = os.path.join(OUTPUT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"ground_truth_{timestamp}.log")
    _LOG_FILE = open(log_path, "w", encoding="utf-8")
    # 记录启动信息
    header = f"{'='*65}\n日志启动: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*65}\n"
    _LOG_FILE.write(header)
    _LOG_FILE.flush()
    return log_path


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    if _LOG_FILE:
        _LOG_FILE.write(line + "\n")
        _LOG_FILE.flush()


# ===================================================================
# 算法注册表
# 将各类算法统一命名，消除不同知识源之间的命名差异。
# 每个条目包含：(分类器类, 回归器类, 默认参数)
# ===================================================================

def _init_registry():
    """初始化算法注册表"""
    R = {}

    from sklearn.ensemble import (
        RandomForestClassifier, RandomForestRegressor,
        ExtraTreesClassifier, ExtraTreesRegressor,
        GradientBoostingClassifier, GradientBoostingRegressor,
        AdaBoostClassifier, AdaBoostRegressor,
        HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    )
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.naive_bayes import GaussianNB, BernoulliNB
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression, LinearRegression, SGDClassifier, SGDRegressor
    from sklearn.linear_model import PassiveAggressiveClassifier, PassiveAggressiveRegressor

    # 树模型
    R["random_forest"] = (RandomForestClassifier, RandomForestRegressor, {"random_state": 42})
    R["extra_trees"] = (ExtraTreesClassifier, ExtraTreesRegressor, {"random_state": 42})
    R["gradient_boosting"] = (GradientBoostingClassifier, GradientBoostingRegressor, {"random_state": 42})
    R["hist_gradient_boosting"] = (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                   {"random_state": 42, "early_stopping": True, "max_iter": 300})
    R["decision_tree"] = (DecisionTreeClassifier, DecisionTreeRegressor, {"random_state": 42})
    R["adaboost"] = (AdaBoostClassifier, AdaBoostRegressor, {"random_state": 42})

    # 近邻 / MLP
    R["k_nearest_neighbors"] = (KNeighborsClassifier, KNeighborsRegressor, {})
    R["mlp"] = (MLPClassifier, MLPRegressor, {"random_state": 42, "max_iter": 300})

    # SVM
    R["svm"] = (SVC, SVR, {"random_state": 42, "probability": True})
    R["libsvm_svc"] = (SVC, SVR, {"random_state": 42, "probability": True})

    # 仅分类
    R["gaussian_nb"] = (GaussianNB, None, {})
    R["bernoulli_nb"] = (BernoulliNB, None, {})
    R["lda"] = (LinearDiscriminantAnalysis, None, {})
    R["qda"] = (QuadraticDiscriminantAnalysis, None, {})

    # 线性模型
    R["sgd"] = (SGDClassifier, SGDRegressor, {"random_state": 42})
    R["passive_aggressive"] = (PassiveAggressiveClassifier, PassiveAggressiveRegressor, {"random_state": 42})
    R["linear_model"] = (LogisticRegression, LinearRegression,
                         {"LogisticRegression": {"max_iter": 1000, "random_state": 42},
                          "LinearRegression": {"n_jobs": -1}})

    # 第三方库（按需导入）
    try:
        import xgboost as xgb
        R["xgboost"] = (xgb.XGBClassifier, xgb.XGBRegressor,
                        {"random_state": 42, "verbosity": 0, "use_label_encoder": False})
    except ImportError:
        log("  ⚠ xgboost 未安装")
    try:
        import lightgbm as lgb
        R["lightgbm"] = (lgb.LGBMClassifier, lgb.LGBMRegressor,
                         {"random_state": 42, "verbose": -1})
    except ImportError:
        log("  ⚠ lightgbm 未安装")
    try:
        import catboost as cb
        R["catboost"] = (cb.CatBoostClassifier, cb.CatBoostRegressor,
                         {"random_state": 42, "verbose": 0})
    except ImportError:
        log("  ⚠ catboost 未安装")

    # 别名映射：将不同知识源的命名统一到注册表短名
    ALIAS = {
        "RandomForest": "random_forest",
        "ExtraTrees": "extra_trees",
        "XGBoost": "xgboost",
        "KNeighbors": "k_nearest_neighbors",
        "LinearModel": "linear_model",
        "GradientBoostingTree": "gradient_boosting",
        "HistGradientBoostingTree": "hist_gradient_boosting",
        "rf": "random_forest", "xgb": "xgboost", "lr": "sgd",
        "nn": "mlp", "MLP": "mlp",
        "FTTransformer": "mlp", "FT Transformer": "mlp",
        "NeuralNetTorch": "mlp", "NeuralNetFastAI": "mlp",
        "Resnet": "mlp", "SAINT": "mlp", "TabPFN": "mlp",
        # sklearn 完整类名（PMLB 等数据源使用）
        "RandomForestClassifier": "random_forest",
        "RandomForestRegressor": "random_forest",
        "ExtraTreesClassifier": "extra_trees",
        "ExtraTreesRegressor": "extra_trees",
        "GradientBoostingClassifier": "gradient_boosting",
        "GradientBoostingRegressor": "gradient_boosting",
        "DecisionTreeClassifier": "decision_tree",
        "DecisionTreeRegressor": "decision_tree",
        "AdaBoostClassifier": "adaboost",
        "AdaBoostRegressor": "adaboost",
        "KNeighborsClassifier": "k_nearest_neighbors",
        "KNeighborsRegressor": "k_nearest_neighbors",
        "MLPClassifier": "mlp", "MLPRegressor": "mlp",
        "SVC": "svm", "SVR": "svm",
        "LogisticRegression": "linear_model",
        "LinearRegression": "linear_model",
        "SGDClassifier": "sgd", "SGDRegressor": "sgd",
        "PassiveAggressiveClassifier": "passive_aggressive",
        "PassiveAggressiveRegressor": "passive_aggressive",
    }
    return R, ALIAS


# 管道参数过滤集：AutoGluon/Auto-sklearn 记录的预处理/框架参数，不属于算法本身的参数
# 注意：这里的参数对所有算法统一过滤，不能包含真实模型参数
PIPELINE_PARAMS = {
    "categorical_encoding", "category_coalescence", "category_coalescence_minority_coalescer_minimum_fraction",
    "imputation", "rescaling", "rescaling_quantile_transformer_n_quantiles",
    "rescaling_quantile_transformer_output_distribution",
    "rescaling_robust_scaler_q_max", "rescaling_robust_scaler_q_min",
    "ag_args", "proc.skew_threshold",
    "early_stop", "scoring",
    "device",
    "args__batch_size", "args__data_parallel", "args__early_stopping_rounds",
    "args__epochs", "args__features_low", "args__features_high",
    "args__lr_scheduler", "args__steps", "args__warmup_ratio",
    "lr_scheduler",
    "enable_categorical", "cat_features", "data_parallel", "epochs", "warmup_ratio",
}

# ===================================================================
# 系统化参数映射框架（方案B）
# 每个算法维护独立的同名映射 + 丢弃列表，解决各知识源参数命名差异。
# ===================================================================

# 全局参数同义词映射（所有算法通用，无副作用）
PARAM_SYNONYM_MAP = {
    "iter": "max_iter",               # HPOBench 用旧版 param 名
}

# 各算法的参数名映射：{知识源参数名: sklearn参数名}
# 覆盖所有 6 个知识源的参数命名差异（AutoSklearn, ExploringOne, TabRepo, WHY, HPOBench, PMLB）
ALGO_PARAM_MAP = {
    "mlp": {
        "optimizer": "solver",
        "optimizer__weight_decay": "alpha",
        "learning_rate": "learning_rate_init",
        "max_epochs": "max_iter",
        "module__activation": "activation",
        "lr": "learning_rate_init",          # WHY 用 lr 表示学习率
    },
    "xgboost": {
        "eta": "learning_rate",              # HPOBench 用 XGBoost 原生名 eta
    },
}

# 各算法需丢弃的参数（无对应 sklearn 参数，或已由 args__/module__ 前缀覆盖）
ALGO_PARAM_DROP = {
    "mlp": {
        "module__n_layers", "module__d_token",
        "module__attention_dropout", "module__d_ffn_factor",
        "module__ffn_dropout", "module__residual_dropout",
        "module__kv_compression", "module__kv_compression_sharing",
        "module__n_heads", "module__prenormalization", "module__token_bias",
        "module__initialization", "use_checkpoints",
        "params__depth", "params__dim", "params__dropout", "params__heads",  # SAINT
        "module__d_embedding", "module__d_layers", "module__dropout",         # WHY MLP
        "module__d", "module__d_hidden_factor", "module__hidden_dropout",     # Resnet
        "module__normalization",
    },
    "sgd": {"subsample"},
    "svm": {"subsample"},
    "random_forest": {"subsample"},
    "extra_trees": {"subsample"},
    "gradient_boosting": {"l2_regularization"},  # AutoSklearn 参数，sklearn GBM 无此参数
}

# 参数值映射：统一各知识源的枚举值差异（所有算法通用）
PARAM_VALUE_MAP = {
    "loss": {"log": "log_loss"},                          # sgd: sklearn 1.4+ 将 'log' 改为 'log_loss'
    "algorithm": {"SAMME.R": "SAMME"},                    # adaboost: sklearn 1.4+ 移除 'SAMME.R'
    "activation": {"reglu": "relu", "gelu": "relu"},      # mlp: WHY 用的非标准激活函数名
    "solver": {"adamw": "adam"},                           # mlp: WHY 用的非标准优化器名
}

# 计算型参数映射：参数值需要根据数据上下文（如 n_features）计算得到实际 sklearn 参数。
# 每条记录为一个函数，接收 (参数值, n_features)，返回 {目标参数: 计算值}
ALGO_COMPUTED_PARAM = {
    ("decision_tree", "max_depth_factor"):
        lambda v, nf: {"max_depth": max(1, int(v * nf))},
}

# 委托型参数映射：参数不属于当前算法类，而属于其子估计器。
# 每条记录为一个函数，接收参数值，返回构造好的子估计器实例。
def _make_adaboost_estimator(max_depth):
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=int(max_depth), random_state=42)

ALGO_DELEGATE_PARAM = {
    ("adaboost", "max_depth"): _make_adaboost_estimator,
}


def _apply_algo_param_mapping(params, canonical, n_features=None):
    """系统化参数映射。返回 (处理后的params, 被丢弃参数字典)。"""

    dropped = {}

    # 1. 全局同义词映射（适用所有算法）
    for src, dst in PARAM_SYNONYM_MAP.items():
        if src in params and dst not in params:
            params[dst] = params.pop(src)

    # 2. 算法特定参数名映射
    algo_map = ALGO_PARAM_MAP.get(canonical, {})
    for src, dst in algo_map.items():
        if src in params:
            params[dst] = params.pop(src)

    # 3. 丢弃无对应关系的参数（并记录日志）
    algo_drop = ALGO_PARAM_DROP.get(canonical, set())
    for k in algo_drop:
        if k in params:
            dropped[k] = params.pop(k)

    # 4. 删除深度学习框架残留参数（module__*、args__* 前缀，未能映射的）
    leftover = {k: v for k, v in params.items()
                if k.startswith("module__") or k.startswith("args__") or k.startswith("params__")}
    dropped.update(leftover)
    params = {k: v for k, v in params.items()
              if not k.startswith("module__") and not k.startswith("args__") and not k.startswith("params__")}

    # 5. hidden_layer_sizes 组合（支持不同知识源的不同命名）
    depth = params.pop("hidden_layer_depth", None) or params.pop("depth", None)
    nodes = params.pop("num_nodes_per_layer", None) or params.pop("width", None)
    if depth is not None and nodes is not None:
        params["hidden_layer_sizes"] = tuple([int(nodes)] * int(depth))

    # 6. 计算型参数映射（需要 n_features 数据上下文）
    if n_features is not None:
        for (algo, param), func in ALGO_COMPUTED_PARAM.items():
            if algo == canonical and param in params:
                computed = func(params.pop(param), n_features)
                params.update(computed)

    # 7. 统一参数值映射（处理枚举值差异）
    for param_name, value_map in PARAM_VALUE_MAP.items():
        if param_name in params and params[param_name] in value_map:
            params[param_name] = value_map[params[param_name]]

    # 8. 委托型参数映射（子估计器参数，如 adaboost.max_depth → estimator）
    for (algo, param), constructor in ALGO_DELEGATE_PARAM.items():
        if algo == canonical and param in params:
            params["estimator"] = constructor(params.pop(param))

    return params, dropped


def instantiate(algo_name, config, is_classification, registry, alias_map, source="unknown", n_features=None):
    """实例化算法模型。

    1. 别名归一化 → 查注册表 → 获取类及默认参数
    2. 合并默认参数与配置参数（过滤管道参数）
    3. 系统化参数映射（同名映射 + 丢弃 + 组合 + 数值映射 + 计算映射 + 委托映射）
    4. 类型兼容（float→int, int→bool, criterion 映射）
    5. 尝试实例化，参数不兼容时自动回退签名过滤

    参数说明：
    -algo_name: 算法名称，支持别名归一化
    -config: 配置参数典，包含模型超参数、数据处理参数等
    -is_classification: 是否为分类任务
    -alias_map: 别名映射字典，用于归一化算法名称
    -source: 数据来源，用于记录日志
    -n_features: 特征数，用于计算型参数映射（如 max_depth_factor）
    返回值说明：
    -实例化后的模型实例（成功则返回，失败则返回 None）
    """

    canonical = alias_map.get(algo_name, algo_name)
    if canonical not in registry:
        return None

    cls_clf, cls_rgr, default_params = registry[canonical]
    cls = cls_clf if is_classification else cls_rgr
    if cls is None:
        if _WORKER:
            _WORKER["eval_error"] = f"no {'classification' if is_classification else 'regression'} support for {canonical}"
        return None

    params = dict(default_params) if isinstance(default_params, dict) else {}
    # 处理嵌套默认参数（如 linear_model 按类名分别设默认值）
    if isinstance(default_params, dict):
        cls_name = cls.__name__
        nested = any(isinstance(v, dict) for v in default_params.values())
        if nested:
            params = dict(default_params.get(cls_name, {}))
        else:
            params = dict(default_params)
    else:
        params = {}
    if isinstance(config, dict):
        for k, v in config.items():
            if k not in PIPELINE_PARAMS and not k.startswith("__"):
                params[k] = v

    # 系统化参数映射（所有算法都经过此流程）
    params, dropped = _apply_algo_param_mapping(params, canonical, n_features=n_features)

    # 若存在丢弃参数，记录日志（每个算法类型只记录一次，避免刷屏）
    if dropped:
        _log_dropped_params(algo_name, canonical, source, dropped)

    # sklearn 1.4+ 类型严格校验：float→int, int→bool, 字符串枚举兼容
    for k, v in list(params.items()):
        if isinstance(v, float) and v == int(v):
            params[k] = int(v)
    for k in ('bootstrap', 'shuffle', 'warm_start', 'oob_score', 'early_stopping',
              'probability', 'nesterovs_momentum', 'use_label_encoder'):
        if k in params:
            if isinstance(params[k], int):
                params[k] = bool(params[k])
            elif isinstance(params[k], str) and k == 'early_stopping':
                # AutoSklearn 使用 "train"/"valid" 作为 early_stopping 策略
                params[k] = True

    # 回归任务中 criterion 映射
    if 'criterion' in params and params['criterion'] in ('gini', 'entropy'):
        if not is_classification:
            params['criterion'] = 'squared_error'

    # 参数值映射（处理知识源中非 sklearn 标准值）
    if 'loss' in params and params['loss'] == 'auto':
        # AutoSklearn 的 GradientBoosting 用 'auto'，sklearn 不接受此值
        if canonical in ('gradient_boosting', 'hist_gradient_boosting'):
            params['loss'] = 'log_loss' if is_classification else 'squared_error'

    # 字符串→数值转换：知识源（如 WHY）将数值参数存为字符串（如 '0.3'），
    # sklearn 1.4+ 严格类型校验会拒绝字符串
    for k, v in list(params.items()):
        if isinstance(v, str):
            try:
                if '.' in v or 'e' in v.lower():
                    params[k] = float(v)
                else:
                    params[k] = int(v)
            except (ValueError, TypeError):
                pass

    try:
        return cls(**params)
    except TypeError as e:
        try:
            import inspect
            sig = inspect.signature(cls.__init__)
            valid = set(sig.parameters.keys())
            invalid = {k for k in params if k not in valid and k != "random_state"}
            if invalid:
                # 记录因参数名不兼容导致回退的配置
                _log_dropped_params(algo_name, canonical, source,
                                    {k: params.pop(k) for k in invalid})
            filtered = {k: v for k, v in params.items() if k in valid or k == "random_state"}
            return cls(**filtered)
        except Exception as e2:
            if _WORKER:
                _WORKER["eval_error"] = f"instantiate({canonical}) even after filtering: {type(e2).__name__}: {e2}"
            return None
    except Exception as e:
        if _WORKER:
            _WORKER["eval_error"] = f"instantiate({canonical}): {type(e).__name__}: {e}"
        return None


# 丢弃参数去重日志（避免同一算法+来源的配置重复打印）
_dropped_logged = set()

def _log_dropped_params(algo_name, canonical, source, dropped):
    """记录被丢弃的参数，同 (canonical, source) 只打印一次。

    在 multiprocessing worker 中: 存入 _WORKER["warnings"] 由主进程统一打印。
    在主进程: 直接用 _dropped_logged 全局集去重。
    """
    key = (canonical, source)

    # Worker 进程：积累到 _WORKER["warnings"]，不直接打印
    if _WORKER:
        worker_warnings = _WORKER.setdefault("warnings", {})
        if key not in worker_warnings:
            worker_warnings[key] = (algo_name, canonical, source, dict(dropped))
        return

    # 主进程：全局去重后直接打印
    global _dropped_logged
    if key in _dropped_logged:
        return
    _dropped_logged.add(key)
    log(f"⚠ [{source}] {algo_name} → {canonical}: 丢弃参数 {json.dumps(dropped)}")


# ===================================================================
# 数据预处理
# target 列默认取最后一列；nunique < 20 判为分类。
# ===================================================================

def preprocess(df, target_col=None):
    """预处理数据集：缺失值填充、类别编码、分类/回归判别"""
    if df is None or df.empty:
        return None, None, None

    df = df.dropna(axis=1, how='all')
    if target_col is None:
        target_col = df.columns[-1]
    if target_col not in df.columns:
        raise ValueError(f"目标列 {target_col} 不存在")

    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()

    for col in X.columns:
        if X[col].dtype == 'object' or str(X[col].dtype) in ('category', 'string', 'str'):
            mode_val = X[col].mode()
            X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        else:
            mean_val = X[col].mean()
            X[col].fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)

    if y.isnull().any():
        if y.dtype == 'object' or str(y.dtype) in ('category', 'string', 'str'):
            mode_val = y.mode()
            y.fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
        else:
            mean_val = y.mean()
            y.fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)

    if y.dtype == 'object' or str(y.dtype) in ('category', 'string', 'str'):
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)

    is_classification = y.nunique() < 20
    if is_classification:
        y = y.astype(int)
    return X, y, is_classification


# ===================================================================
# 评估逻辑
# 3 次 train_test_split（80/20）取平均，替代 K 折交叉验证。
# ===================================================================

def evaluate(model, X, y, is_classification, n_repeats=3):
    """重复 train_test_split 评估，返回 {score_mean, score_std, ...}"""
    if model is None:
        return None

    all_scores = []
    random_states = [42, 7, 15] if n_repeats >= 3 else [42]
    last_error = None

    for rs in random_states[:n_repeats]:
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=rs,
                stratify=y if is_classification else None
            )
            m = copy.deepcopy(model)
            m.fit(X_tr, y_tr)
            y_pred = m.predict(X_te)
            # 检测 NaN/Inf 预测，防止 R² 溢出为荒谬的负值
            if np.any(~np.isfinite(y_pred)):
                last_error = "NaN/Inf predictions"
                continue
            score = accuracy_score(y_te, y_pred) if is_classification else r2_score(y_te, y_pred)
            all_scores.append(score)
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            pass

    if not all_scores:
        _WORKER["eval_error"] = last_error or "unknown"
        return None

    return {
        "score_mean": float(np.mean(all_scores)),
        "score_std": float(np.std(all_scores)),
        "score_min": float(np.min(all_scores)),
        "score_max": float(np.max(all_scores)),
        "n_evals": len(all_scores),
    }


def config_id(algo, cfg):
    """根据算法名+配置生成唯一 ID（MD5 前 12 位）"""
    raw = f"{algo}|{json.dumps(cfg, sort_keys=True)}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


# ===================================================================
# 单个配置评估
# ===================================================================

def eval_config(candidate, is_classification, X, y, n_repeats, registry, alias_map):
    """评估单个候选配置，返回评分结果字典；失败返回 None。
    参数说明：
    - candidate: 候选配置字典，包含算法名、配置、来源等。
    - is_classification: 是否为分类任务。
    - X: 输入特征矩阵。
    - y: 目标变量向量。
    - n_repeats: 评估重复次数。
    - registry: 模型注册器。
    - alias_map: 别名映射字典。
    """


    algo_name = candidate["algorithm"]

    # # TODO: 后续需要支持 MLP 评估时，删除下面 3 行即可恢复
    # if algo_name in ("mlp", "MLP", "MLPClassifier", "MLPRegressor"):
    #     return None

    cfg = candidate.get("config", {})
    cfg_src = candidate.get("source", "unknown")
    cid = config_id(algo_name, cfg)

    model = instantiate(algo_name, cfg, is_classification, registry, alias_map,
                         source=cfg_src, n_features=X.shape[1])
    if model is None:
        _WORKER["eval_error"] = _WORKER.get("eval_error") or f"instantiate({algo_name}) returned None"
        return None

    score = evaluate(model, X, y, is_classification, n_repeats=n_repeats)
    if score is None:
        return None

    # 注意：不返回 config（减少 IPC 数据量），由主进程从 candidate 补上
    return {
        "algorithm": algo_name,
        "config_id": cid,
        "source": cfg_src,
        "score_mean": score["score_mean"],
        "score_std": score["score_std"],
        "score_min": score["score_min"],
        "score_max": score["score_max"],
        "n_evals": score["n_evals"],
        "eval_time_sec": 0.0,
        "train_acc": score.get("train_acc"),
        "train_f1": score.get("train_f1"),
        "train_r2": score.get("train_r2"),
        "train_rmse": score.get("train_rmse"),
    }


# ===================================================================
# 并行评估（multiprocessing）
# 每个 worker 进程持有独立的 registry/alias_map/X/y 副本，
# 避免每评估一个配置就序列化传递一次大数据。
# ===================================================================

# worker 进程全局变量（由 _worker_init 初始化）
_WORKER = {}

def _worker_init(is_cls, X_data, y_data, n_reps, reg, alias):
    """每个 worker 进程启动时调用一次，加载共享数据。"""
    _WORKER["is_cls"] = is_cls
    # 深拷贝 X/y，让每个 worker 拥有独立的内存副本，
    # 避免 fork COW 页表争用导致 128 个 worker 被内核串行化
    _WORKER["X"] = copy.deepcopy(X_data)
    _WORKER["y"] = copy.deepcopy(y_data)
    _WORKER["n_repeats"] = n_reps
    _WORKER["registry"] = reg
    _WORKER["alias_map"] = alias

def _worker_eval(candidate):
    """worker 进程中执行单个配置评估。返回 (result, candidate, warnings_dict)。"""
    _WORKER["warnings"] = {}  # 每次评估前清空，避免携带上一轮的警告
    _WORKER["eval_error"] = None
    try:
        result = eval_config(
            candidate, _WORKER["is_cls"], _WORKER["X"], _WORKER["y"],
            _WORKER["n_repeats"], _WORKER["registry"], _WORKER["alias_map"]
        )
        warnings = _WORKER.get("warnings", {})
        err = _WORKER.get("eval_error")
        return result, candidate, warnings, err
    except Exception as e:
        return None, candidate, {}, f"{type(e).__name__}: {e}"


# ===================================================================
# 主流程
# ===================================================================

def main():
    # ------------------------------------------------------------------
    # 1. 日志和配置显示
    # ------------------------------------------------------------------
    log_path = setup_logging()
    log(f"日志文件: {log_path}")
    log(f"并行进程: {N_JOBS}, 评估重复: {N_EVAL_REPEATS}")
    log(f"QuestionBank: {QUESTION_BANK_DIR}")

    is_quick = "快速" if N_EVAL_REPEATS == 1 else "完整"
    log(f"模式: {is_quick}（{N_EVAL_REPEATS} 次重复）")
    ds_desc = f"仅 {len(DATASET_NAMES)} 个指定数据集" if DATASET_NAMES else "所有数据集"
    log(f"数据集: {ds_desc}")

    log("=" * 60)
    log("第一阶段：逐数据集评估并保存")
    log("=" * 60)

    # ------------------------------------------------------------------
    # 2. 加载候选配置索引
    # ------------------------------------------------------------------
    log(f"\n[1/4] 加载候选配置索引...")
    idx_path = os.path.join(OUTPUT_DIR, "candidate_index.json")
    if not os.path.exists(idx_path):
        log(f"  ✗ 请先运行 2.build_candidate_index.py")
        if _LOG_FILE:
            _LOG_FILE.close()
        return
    with open(idx_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    candidates = index["candidates"]
    total_configs = sum(len(v) for v in candidates.values())
    log(f"  加载完成: {len(candidates)} 个数据集, {total_configs:,} 个候选配置")

    # ------------------------------------------------------------------
    # 3. 初始化算法注册表
    # ------------------------------------------------------------------
    log(f"\n[2/4] 初始化算法注册表...")
    registry, alias_map = _init_registry()
    log(f"  已注册 {len(registry)} 种算法")

    # ------------------------------------------------------------------
    # 4. 确定待处理数据集列表
    # ------------------------------------------------------------------
    all_datasets = sorted(candidates.keys())
    if DATASET_NAMES:
        pending = [d for d in all_datasets if d in DATASET_NAMES]
        skipped = len(all_datasets) - len(pending)
        if skipped:
            log(f"  白名单过滤: 跳过 {skipped} 个未在 DATASET_NAMES 中的数据集")
    else:
        pending = all_datasets

    log(f"  待处理: {len(pending)}/{len(all_datasets)} 个数据集")
    if not pending:
        log("  无待处理数据集，退出")
        return

    # 确保输出目录存在
    os.makedirs(QUESTION_BANK_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 5. 主循环：逐数据集评估 + 独立保存
    # ------------------------------------------------------------------
    log(f"\n[3/4] 开始逐数据集评估...")
    total_start = time.time()

    for ds_idx, dset_name in enumerate(pending):
        dataset_candidates = candidates[dset_name]
        ds_start = time.time()

        log(f"\n  [{ds_idx+1}/{len(pending)}] {dset_name}")
        log(f"    候选配置: {len(dataset_candidates)} 个")

        # 检查是否已存在结果（断点续传）
        result_path = os.path.join(QUESTION_BANK_DIR, dset_name + ".json")
        if os.path.exists(result_path):
            log(f"    ✓ 结果已存在，跳过（如需重新评估请删除对应文件）")
            continue

        # 加载数据集
        csv_path = os.path.join(SOURCE_DATA_DIR, dset_name)
        if not os.path.exists(csv_path):
            log(f"    ⚠ 数据集文件不存在，跳过")
            continue

        try:
            df = pd.read_csv(csv_path)
            X, y, is_cls = preprocess(df)
            log(f"    形状: {X.shape}, {'分类' if is_cls else '回归'}")
        except Exception as e:
            log(f"    ⚠ 加载失败: {e}")
            continue

        # 并行评估该数据集的所有候选配置
        n_total = len(dataset_candidates)
        n_jobs_actual = min(N_JOBS, n_total)

        random.shuffle(dataset_candidates)

        eval_results = []
        best_score = -float('inf')
        best_algo = ""
        loop_start = time.time()
        algo_success = defaultdict(int)
        algo_fail = defaultdict(int)

        pool = mp.Pool(n_jobs_actual, initializer=_worker_init,
                       initargs=(is_cls, X, y, N_EVAL_REPEATS, registry, alias_map))
        interrupted = False
        completed = 0
        all_worker_warnings = {}
        last_progress_time = time.time()
        last_progress_count = 0
        n_fail = 0
        try:
            for result, candidate, warnings_dict, fail_err in pool.imap_unordered(_worker_eval, dataset_candidates, chunksize=4):

                if warnings_dict:
                    for key, w_info in warnings_dict.items():
                        if key not in all_worker_warnings and key not in _dropped_logged:
                            all_worker_warnings[key] = True
                            _dropped_logged.add(key)
                            a_name, can, src, dropped_params = w_info
                            log(f"⚠ [{src}] {a_name} → {can}: 丢弃参数 {json.dumps(dropped_params)}")

                completed += 1

                if result is None:
                    algo_fail[candidate["algorithm"]] += 1
                    n_fail += 1
                    if fail_err:
                        err_key = (candidate["algorithm"], fail_err)
                        if err_key not in all_worker_warnings:
                            all_worker_warnings[err_key] = True
                            log(f"  ✗ [{candidate['source']}] {candidate['algorithm']}: {fail_err}")
                    continue

                result["config"] = candidate.get("config", {})
                algo_success[result["algorithm"]] += 1
                eval_results.append(result)
                if result["score_mean"] > best_score:
                    best_score = result["score_mean"]
                    best_algo = result["algorithm"]
                    log(f"★ #{completed} {best_algo} score={best_score:.4f} ← 新最优")

                now = time.time()
                if completed - last_progress_count >= 200 or now - last_progress_time >= 0.5:
                    last_progress_time = now
                    last_progress_count = completed
                    elapsed = now - loop_start
                    avg_time = elapsed / completed
                    remaining = avg_time * (n_total - completed)
                    if remaining > 3600:
                        remaining_str = f"{remaining/3600:.1f}h"
                    elif remaining > 60:
                        remaining_str = f"{remaining/60:.1f}min"
                    else:
                        remaining_str = f"{remaining:.0f}s"
                    print(f"\r    [{completed}/{n_total}] 成功={len(eval_results)}, 失败={n_fail}, 平均={avg_time:.3f}s, 剩余≈{remaining_str}, 当前最优={best_algo} {best_score:.4f}" + " " * 10, end="", flush=True)

        except KeyboardInterrupt:
            interrupted = True
            log(f"⚡ 用户中断 (已评估 {completed}/{n_total})")
            pool.terminate()
        else:
            pool.close()
        finally:
            pool.join()

        if interrupted:
            if eval_results:
                eval_results.sort(key=lambda x: -x["score_mean"])
                log(f"   当前最优: {eval_results[0]['algorithm']} score={eval_results[0]['score_mean']:.4f}")
            if _LOG_FILE:
                _LOG_FILE.write(f"\n--- 用户中断: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")
                _LOG_FILE.close()
            return

        all_algos = sorted(set(list(algo_success.keys()) + list(algo_fail.keys())))
        for a in all_algos:
            s = algo_success.get(a, 0)
            f = algo_fail.get(a, 0)
            rate = s / (s + f) * 100 if (s + f) > 0 else 0
            log(f"    {a:30s}: {s:>4d}成功 / {f:>4d}失败 ({rate:5.1f}%)")

        ds_elapsed = time.time() - ds_start

        if not eval_results:
            log(f"    无有效评估结果")
            continue

        eval_results.sort(key=lambda x: -x["score_mean"])
        best = eval_results[0]

        # 构建该数据集的完整结果
        record = {
            "dataset": dset_name,
            "task_type": "classification" if is_cls else "regression",
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "n_configs_total": n_total,
            "n_configs_success": len(eval_results),
            "n_repeats": N_EVAL_REPEATS,
            "eval_time_sec": round(ds_elapsed, 1),
            "build_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "best_config": {
                "algorithm": best["algorithm"],
                "config_id": best["config_id"],
                "config": best["config"],
                "score_mean": best["score_mean"],
                "score_std": best["score_std"],
                "source": best["source"],
            },
            "top5": [
                {"rank": i + 1, "algorithm": r["algorithm"], "config_id": r["config_id"],
                 "score_mean": r["score_mean"], "score_std": r["score_std"], "source": r["source"]}
                for i, r in enumerate(eval_results[:5])
            ],
            "all_results": [
                {"rank": i + 1, "algorithm": r["algorithm"], "config_id": r["config_id"],
                 "score_mean": r["score_mean"], "score_std": r["score_std"], "source": r["source"]}
                for i, r in enumerate(eval_results)
            ],
        }

        # 保存到 QuestionBank
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

        log(f"    ✓ 最优: {best['algorithm']} "
            f"(score={best['score_mean']:.4f}±{best['score_std']:.4f}), "
            f"耗时 {ds_elapsed:.1f}s")
        log(f"    ✓ 已保存: {result_path}")

    total_elapsed = time.time() - total_start
    log(f"\n[4/4] 全部完成")
    log(f"  已评估: {ds_idx+1}/{len(pending)} 个数据集")
    log(f"  总耗时: {total_elapsed:.0f}s ({total_elapsed/60:.1f}min)")
    log(f"  输出目录: {QUESTION_BANK_DIR}")

    if _LOG_FILE:
        _LOG_FILE.write(f"\n{'='*65}\n正常结束: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        _LOG_FILE.close()


if __name__ == "__main__":
    main()
