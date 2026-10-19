"""
离散搜索空间 — 将 23 个 sklearn 模型的连续 HP 空间离散化为有限枚举。

按照 AutoCTR 的 SearchSpace 风格 (pruned_search_space.py)，
每个模型只保留最重要的超参数，每个 HP 取 2-5 个离散值。

用法:
    from aCTR.discrete_search_space import (
        DISCRETE_SPACE, SOLUTIONS, N_SOLUTIONS,
        config_to_solution_id, solution_id_to_config, sample_random_config,
    )

    # 获取某个配置的 solution_id
    sid = config_to_solution_id("random_forest", {"n_estimators": 200, "criterion": "gini", ...})

    # 通过 id 还原配置
    model_name, hp_dict = solution_id_to_config(sid)

    # 随机采样
    model_name, hp_dict, sid = sample_random_config()
"""

from __future__ import annotations

import itertools
import json
import random
from typing import Any

# ══════════════════════════════════════════════════════════════
# 离散搜索空间定义
# ══════════════════════════════════════════════════════════════

DISCRETE_SPACE: dict[str, dict[str, list[Any]]] = {
    # ── AdaBoost ──
    "adaboost": {
        "n_estimators": [50, 100, 200, 500],
        "learning_rate": [0.01, 0.1, 1.0, 2.0],
        "max_depth": [1, 3, 5, 10],
    },
    # ── Bernoulli NB (分类专用) ──
    "bernoulli_nb": {
        "alpha": [0.01, 0.1, 1.0, 10, 100],
        "fit_prior": [True, False],
        "binarize": [0.0, 0.5, 1.0],
    },
    # ── CatBoost ──
    "catboost": {
        "iterations": [50, 100, 200, 500],
        "depth": [3, 6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.3],
        "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
        "border_count": [32, 64, 128, 255],
    },
    # ── Decision Tree ──
    "decision_tree": {
        "criterion": ["gini", "entropy"],
        "max_depth_factor": [0.0, 0.5, 1.0, 2.0],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 5, 10, 20],
    },
    # ── ElasticNet (回归专用) ──
    "elastic_net": {
        "alpha": [0.0001, 0.01, 1.0, 10],
        "l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
        "max_iter": [100, 1000, 10000],
    },
    # ── Extra Trees ──
    "extra_trees": {
        "n_estimators": [50, 100, 200, 500],
        "criterion": ["gini", "entropy"],
        "max_features": [0.1, 0.5, 1.0],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 5, 10, 20],
    },
    # ── Gaussian NB (分类专用) ──
    "gaussian_nb": {
        "var_smoothing": [1e-12, 1e-9, 1e-6, 1e-3, 1e-2],
    },
    # ── Gradient Boosting ──
    "gradient_boosting": {
        "n_estimators": [50, 100, 200, 500],
        "learning_rate": [0.01, 0.05, 0.1, 0.3],
        "max_depth": [3, 5, 7, 10],
        "subsample": [0.5, 0.75, 1.0],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 5, 10],
    },
    # ── HistGradientBoosting ──
    "hist_gradient_boosting": {
        "max_iter": [50, 100, 200, 500],
        "learning_rate": [0.01, 0.05, 0.1, 0.3],
        "max_leaf_nodes": [31, 63, 127, 255],
        "min_samples_leaf": [5, 20, 50, 100],
        "l2_regularization": [1e-8, 0.0001, 0.01, 1.0, 10],
    },
    # ── KNN ──
    "k_nearest_neighbors": {
        "n_neighbors": [1, 5, 10, 20, 50, 100],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    # ── LDA (分类专用) ──
    "lda": {
        "shrinkage": ["None", "auto", "manual"],
        "shrinkage_factor": [0.0, 0.5, 1.0],
        "tol": [1e-5, 1e-4, 1e-1],
    },
    # ── LinearSVC/SVR ──
    "liblinear_svc": {
        "penalty": ["l1", "l2"],
        "loss": ["hinge", "squared_hinge"],
        "C": [0.03125, 1.0, 32.768, 32768],
        "tol": [1e-5, 1e-4, 1e-1],
    },
    # ── Kernel SVM ──
    "libsvm_svc": {
        "C": [0.03125, 1.0, 32.768, 32768],
        "kernel": ["rbf", "poly", "sigmoid"],
        "degree": [2, 3, 4, 5],
        "gamma": [3.0517578125e-05, 0.1, 8.0],
        "coef0": [-1.0, 0.0, 1.0],
        "shrinking": [True, False],
    },
    # ── LightGBM ──
    "lightgbm": {
        "n_estimators": [100, 500],
        "max_depth": [-1, 5, 10],
        "learning_rate": [0.01, 0.1, 0.3],
        "num_leaves": [31, 127, 255],
        "subsample": [0.5, 1.0],
    },
    # ── Linear Model (LogisticRegression / LinearRegression) ──
    "linear_model": {
        "C": [0.03125, 1.0, 32.768, 32768],
        "penalty": ["l1", "l2", "elasticnet"],
        "solver": ["lbfgs", "liblinear", "sag", "saga"],
        "fit_intercept": [True, False],
        "max_iter": [100, 1000, 10000],
    },
    # ── MLP ──
    "mlp": {
        "hidden_layer_depth": [1, 2, 3],
        "num_nodes_per_layer": [16, 32, 64, 128, 264],
        "activation": ["tanh", "relu"],
        "alpha": [1e-7, 0.0001, 0.1],
        "learning_rate_init": [0.0001, 0.001, 0.01, 0.1, 0.5],
        "early_stopping": ["valid", "train"],
    },
    # ── Multinomial NB (分类专用) ──
    "multinomial_nb": {
        "alpha": [0.01, 0.1, 1.0, 10, 100],
        "fit_prior": [True, False],
    },
    # ── PassiveAggressive ──
    "passive_aggressive": {
        "C": [1e-5, 0.01, 1.0, 10],
        "loss": ["hinge", "squared_hinge"],
        "tol": [1e-5, 1e-4, 1e-1],
        "max_iter": [100, 1000, 10000],
    },
    # ── QDA (分类专用) ──
    "qda": {
        "reg_param": [0.0, 0.5, 1.0],
        "tol": [1e-6, 1e-4, 1e-1],
    },
    # ── Random Forest ──
    "random_forest": {
        "n_estimators": [50, 100, 200, 500],
        "criterion": ["gini", "entropy"],
        "max_features": [0.1, 0.5, 1.0],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 5, 10, 20],
        "bootstrap": [True, False],
    },
    # ── Ridge ──
    "ridge": {
        "alpha": [0.01, 0.1, 1.0, 10, 100],
        "solver": ["auto", "svd", "cholesky", "lsqr", "sag", "saga"],
    },
    # ── SGD ──
    "sgd": {
        "loss": ["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"],
        "penalty": ["l1", "l2", "elasticnet"],
        "alpha": [1e-7, 0.0001, 0.1],
        "learning_rate": ["optimal", "invscaling", "constant", "adaptive"],
        "eta0": [1e-7, 0.01, 0.1],
    },
    # ── XGBoost ──
    "xgboost": {
        "n_estimators": [100, 500],
        "max_depth": [3, 6, 10],
        "learning_rate": [0.01, 0.1, 0.3],
        "subsample": [0.5, 1.0],
        "colsample_bytree": [0.5, 1.0],
    },
}

# 分类可用的模型列表 (从 DISCRETE_SPACE 中筛选)
CLASSIFICATION_MODELS = sorted([
    "adaboost", "bernoulli_nb", "catboost", "decision_tree",
    "extra_trees", "gaussian_nb", "gradient_boosting",
    "hist_gradient_boosting", "k_nearest_neighbors", "lda",
    "liblinear_svc", "libsvm_svc", "lightgbm", "linear_model",
    "mlp", "multinomial_nb", "passive_aggressive", "qda",
    "random_forest", "ridge", "sgd", "xgboost",
])

# 所有 HP 值可 json 序列化的保证
_SERIALIZABLE_TYPES = (type(None), bool, int, float, str, list, dict, tuple)


def _make_key(model_name: str, hp_dict: dict) -> str:
    """生成配置的唯一 JSON key。"""
    return json.dumps({"m": model_name, **hp_dict}, sort_keys=True)


def _build_solution_index() -> tuple[list, dict]:
    """枚举所有离散配置，构建完整解索引。

    Returns
    -------
    solution_list : list of (model_name, hp_dict)
        按枚举顺序排列的解列表。index 即为 solution_id。
    config_to_id : dict
        json key → solution_id 的映射。
    """
    solution_list: list[tuple[str, dict]] = []
    config_to_id: dict[str, int] = {}

    for model_name in sorted(DISCRETE_SPACE.keys()):
        hps = DISCRETE_SPACE[model_name]
        hp_names = sorted(hps.keys())
        hp_values = [hps[n] for n in hp_names]

        for combo in itertools.product(*hp_values):
            hp_dict = dict(zip(hp_names, combo))
            solution_list.append((model_name, hp_dict))
            key = _make_key(model_name, hp_dict)
            config_to_id[key] = len(solution_list) - 1

    return solution_list, config_to_id


# 模块级预构建
SOLUTIONS: list[tuple[str, dict]] = []
CONFIG_TO_ID: dict[str, int] = {}

try:
    SOLUTIONS, CONFIG_TO_ID = _build_solution_index()
except Exception as e:
    import logging
    logging.getLogger(__name__).warning(
        "Failed to build solution index: %s", e,
    )

N_SOLUTIONS: int = len(SOLUTIONS)
MODEL_NAMES: list[str] = sorted(DISCRETE_SPACE.keys())

# 每个模型的 solution_id 范围 (用于快速筛选)
_MODEL_RANGES: dict[str, tuple[int, int]] = {}
if SOLUTIONS:
    _start = 0
    for model_name in sorted(DISCRETE_SPACE.keys()):
        count = sum(1 for m, _ in SOLUTIONS[_start:] if m == model_name)
        _MODEL_RANGES[model_name] = (_start, _start + count - 1)
        _start += count


def cal_total_solutions() -> int:
    """返回解空间的总大小。"""
    return N_SOLUTIONS


def config_to_solution_id(model_name: str, hp_dict: dict) -> int | None:
    """将 (model_name, hp_dict) 转换为 solution_id。"""
    key = _make_key(model_name, hp_dict)
    return CONFIG_TO_ID.get(key)


def solution_id_to_config(solution_id: int) -> tuple[str, dict]:
    """将 solution_id 还原为 (model_name, hp_dict)。"""
    return SOLUTIONS[solution_id]


def get_model_name(solution_id: int) -> str:
    """返回 solution_id 对应的模型名称。"""
    return SOLUTIONS[solution_id][0]


def sample_random_config(
    model_name: str | None = None,
    rng: random.Random | None = None,
) -> tuple[str, dict, int]:
    """从离散空间中随机采样一个配置。

    Parameters
    ----------
    model_name : str, optional
        指定模型，不指定则随机选择。
    rng : random.Random, optional
        随机数生成器。

    Returns
    -------
    model_name : str
    hp_dict : dict
    solution_id : int
    """
    if rng is None:
        rng = random.Random()

    if model_name is None:
        model_name = rng.choice(MODEL_NAMES)

    hps = DISCRETE_SPACE[model_name]
    hp_dict = {name: rng.choice(values) for name, values in hps.items()}
    sid = config_to_solution_id(model_name, hp_dict)
    return model_name, hp_dict, sid


def sample_random_model_config(
    model_name: str,
    rng: random.Random | None = None,
) -> tuple[dict, int]:
    """在指定模型内随机采样配置。"""
    _, hp_dict, sid = sample_random_config(model_name, rng)
    return hp_dict, sid


def is_valid_config(model_name: str, hp_dict: dict) -> bool:
    """检查配置是否属于离散空间。"""
    key = _make_key(model_name, hp_dict)
    return key in CONFIG_TO_ID


def solution_count_by_model() -> dict[str, int]:
    """返回每个模型的解数量。"""
    counts: dict[str, int] = {}
    for model_name, _ in SOLUTIONS:
        counts[model_name] = counts.get(model_name, 0) + 1
    return counts
