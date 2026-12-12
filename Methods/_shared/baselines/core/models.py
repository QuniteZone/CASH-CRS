"""
模型注册表 - 定义 HPO 可用的分类器与回归器集合，支持分类/回归双任务。
"""

from __future__ import annotations

import dataclasses
import inspect
import os
from typing import Any, Dict, Optional, Type

import numpy as np
from sklearn.base import BaseEstimator

import logging

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
#  双注册表：分类器 + 回归器
# ──────────────────────────────────────────────

_CLS_REGISTRY: Dict[str, Type[BaseEstimator]] = {}
_REG_REGISTRY: Dict[str, Type[BaseEstimator]] = {}

# 不支持 random_state 的模型（按任务）
_CLS_NO_RANDOM_STATE = {
    "k_nearest_neighbors",
    "lda", "qda",
    "gaussian_nb", "multinomial_nb", "bernoulli_nb",
}
_REG_NO_RANDOM_STATE = {
    "k_nearest_neighbors",
    "ridge",  # Ridge/RidgeClassifier 均为闭式解，无 random_state
    "libsvm_svc",  # SVR 无 random_state
    "linear_model",  # LinearRegression 无 random_state
}


def register_model(name: str,
                   cls_class: Optional[Type[BaseEstimator]] = None,
                   reg_class: Optional[Type[BaseEstimator]] = None) -> None:
    """注册一个模型。

    参数
    ----------
    name : str
        模型名称（如 ``"random_forest"``）。
    cls_class : Type[BaseEstimator] 或 None
        分类器类（如 ``RandomForestClassifier``）。分类专用时提供此项。
    reg_class : Type[BaseEstimator] 或 None
        回归器类（如 ``RandomForestRegressor``）。回归专用时提供此项。
    """
    if cls_class is not None:
        _CLS_REGISTRY[name] = cls_class
    if reg_class is not None:
        _REG_REGISTRY[name] = reg_class


def get_model_class(name: str, task_type: str = "classification") -> Type[BaseEstimator]:
    """返回给定模型名称对应任务类型的 sklearn 类。"""
    registry = _CLS_REGISTRY if task_type == "classification" else _REG_REGISTRY
    if name not in registry:
        task_label = "classification" if task_type == "classification" else "regression"
        raise KeyError(
            f"Model '{name}' is not registered for {task_label}. "
            f"Available for {task_label}: {list(registry.keys())}"
        )
    return registry[name]


def get_all_model_names(task_type: Optional[str] = None) -> list[str]:
    """返回所有注册的模型名称，可按任务类型筛选。"""
    if task_type == "classification":
        return list(_CLS_REGISTRY.keys())
    elif task_type == "regression":
        return list(_REG_REGISTRY.keys())
    # 并集（全部）
    return list(set(_CLS_REGISTRY.keys()) | set(_REG_REGISTRY.keys()))


def get_model_names_for_task(task_type: str) -> list[str]:
    """返回指定任务类型可用的模型名称列表。"""
    return get_all_model_names(task_type)


def is_model_deterministic(name: str, task_type: str = "classification") -> bool:
    """判断模型是否确定性的（目前仅检查 random_state 支持）。"""
    no_random = _CLS_NO_RANDOM_STATE if task_type == "classification" else _REG_NO_RANDOM_STATE
    return name not in no_random


# ── 默认模型集合 ──

def _register_default_models():
    # ── sklearn 分类器 ──
    from sklearn.ensemble import (
        AdaBoostClassifier, AdaBoostRegressor,
        ExtraTreesClassifier, ExtraTreesRegressor,
        GradientBoostingClassifier, GradientBoostingRegressor,
        RandomForestClassifier, RandomForestRegressor,
    )
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.linear_model import (
        ElasticNet,
        PassiveAggressiveClassifier, PassiveAggressiveRegressor,
        RidgeClassifier, Ridge,
        SGDClassifier, SGDRegressor,
        LogisticRegression, LinearRegression,
    )
    from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
    from sklearn.discriminant_analysis import (
        LinearDiscriminantAnalysis,
        QuadraticDiscriminantAnalysis,
    )

    # ── 注册（分类 + 回归双用）──
    register_model("adaboost", cls_class=AdaBoostClassifier, reg_class=AdaBoostRegressor)
    register_model("decision_tree", cls_class=DecisionTreeClassifier, reg_class=DecisionTreeRegressor)
    register_model("extra_trees", cls_class=ExtraTreesClassifier, reg_class=ExtraTreesRegressor)
    register_model("gradient_boosting", cls_class=GradientBoostingClassifier, reg_class=GradientBoostingRegressor)
    register_model("k_nearest_neighbors", cls_class=KNeighborsClassifier, reg_class=KNeighborsRegressor)
    register_model("liblinear_svc", cls_class=LinearSVC, reg_class=LinearSVR)
    register_model("libsvm_svc", cls_class=SVC, reg_class=SVR)
    register_model("mlp", cls_class=MLPClassifier, reg_class=MLPRegressor)
    register_model("random_forest", cls_class=RandomForestClassifier, reg_class=RandomForestRegressor)
    register_model("ridge", cls_class=RidgeClassifier, reg_class=Ridge)
    register_model("sgd", cls_class=SGDClassifier, reg_class=SGDRegressor)

    # ── 注册（仅分类）──
    register_model("bernoulli_nb", cls_class=BernoulliNB)
    register_model("gaussian_nb", cls_class=GaussianNB)
    register_model("lda", cls_class=LinearDiscriminantAnalysis)
    register_model("multinomial_nb", cls_class=MultinomialNB)
    register_model("qda", cls_class=QuadraticDiscriminantAnalysis)

    # ── 注册（仅回归）──
    register_model("elastic_net", reg_class=ElasticNet)

    # ── 第三方库模型 ──
    from xgboost import XGBClassifier, XGBRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor
    from catboost import CatBoostClassifier, CatBoostRegressor

    register_model("xgboost", cls_class=XGBClassifier, reg_class=XGBRegressor)
    register_model("lightgbm", cls_class=LGBMClassifier, reg_class=LGBMRegressor)
    register_model("catboost", cls_class=CatBoostClassifier, reg_class=CatBoostRegressor)

    # ── sklearn 内置扩展 ──
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )

    register_model("hist_gradient_boosting",
                   cls_class=HistGradientBoostingClassifier,
                   reg_class=HistGradientBoostingRegressor)
    register_model("linear_model",
                   cls_class=LogisticRegression,
                   reg_class=LinearRegression)
    register_model("passive_aggressive",
                   cls_class=PassiveAggressiveClassifier,
                   reg_class=PassiveAggressiveRegressor)


_register_default_models()


# ──────────────────────────────────────────────
#  Helper: build model from config
# ──────────────────────────────────────────────

def _map_autosklearn_params(choice: str, params: Dict[str, Any],
                            n_features: Optional[int] = None) -> Dict[str, Any]:
    """将 autosklearn 命名的超参数映射为 sklearn 实际参数名。

    autosklearn 0.15 使用自定义的 wrapper 组件，其超参数命名与
    原生 sklearn 不同。Methods 直接调用 sklearn，需要转换。
    仅适用于已注册的旧版算法，新增算法（ridge、elastic_net、
    gradient_boosting）使用原生参数名，无需映射。
    """
    mapped = dict(params)

    # AdaBoost: max_depth 是基学习器的参数，由 build_model_from_config
    #            中的特殊处理创建 DecisionTree 作为 estimator 传入。
    #            algorithm 参数在 _filter_params_for_task 中按任务处理。
    if choice == "adaboost":
        pass  # 无参数名映射需要

    # 条件模式字段仅用于搜索空间，不能传入估计器构造函数。
    for parameter in ("max_depth", "max_leaf_nodes", "max_features", "gamma", "batch_size", "n_iter_no_change"):
        mode_key = parameter + "_mode"
        if mode_key in mapped:
            mode = mapped.pop(mode_key)
            if mode not in ("value", "fraction"):
                mapped[parameter] = mode

    # 保留历史 factor 配置；显式 max_depth 优先。
    if choice == "decision_tree" and "max_depth_factor" in mapped and "max_depth" not in mapped:
        mdf = mapped.pop("max_depth_factor", None)
        if mdf is not None and mdf > 0 and n_features is not None and n_features > 0:
            mapped["max_depth"] = max(1, int(round(mdf * n_features, 0)))
        elif mdf is not None and mdf > 0:
            raise ValueError("max_depth_factor requires positive n_features")
        else:
            mapped["max_depth"] = None

    mapped.pop("max_depth_factor", None)

    # MLP: 等宽层参数转换；显式历史层结构不被覆盖。
    # valid 使用验证集早停，train 仅依据训练损失停止。
    if choice == "mlp":
        depth = mapped.pop("hidden_layer_depth", 1)
        nodes = mapped.pop("num_nodes_per_layer", 32)
        depth = int(depth) if depth is not None else 1
        nodes = int(nodes) if nodes is not None else 32
        mapped.setdefault("hidden_layer_sizes", tuple(nodes for _ in range(depth)))

        # 历史知识库/检索配置可能把整数超参序列化成浮点数（如 32.0）。
        # sklearn 的参数校验只接受 int（batch_size 另可为 "auto"），
        # 这里把整数值的浮点还原为 int；非整数浮点保持原样，让 sklearn
        # 给出明确错误，而不是静默截断。
        for parameter in ("n_iter_no_change", "max_iter", "batch_size"):
            value = mapped.get(parameter)
            if isinstance(value, float) and value.is_integer():
                mapped[parameter] = int(value)

        es = mapped.get("early_stopping")
        if es in ("valid", "train"):
            mapped["early_stopping"] = es == "valid"

    # LDA: autosklearn 用 categorical 选择 shrinkage 模式
    #      "None" → 不用 shrinkage (默认 svd solver)
    #      "auto" → solver=lsqr, shrinkage="auto"
    #      "manual" → solver=lsqr, shrinkage=shrinkage_factor 的值
    if choice == "lda":
        shrinkage = mapped.pop("shrinkage", None)
        shrinkage_factor = mapped.pop("shrinkage_factor", None)
        if shrinkage in ("auto", "lsqr"):
            mapped["shrinkage"] = "auto"
            mapped["solver"] = "lsqr"
        elif shrinkage == "manual" and shrinkage_factor is not None:
            mapped["shrinkage"] = float(shrinkage_factor)
            mapped["solver"] = "lsqr"
        # else: shrinkage=None, 保留默认 solver="svd"

    return mapped


def _filter_params_for_task(choice: str, params: Dict[str, Any],
                            task_type: str,
                            n_classes: Optional[int] = None) -> Dict[str, Any]:
    """根据任务类型过滤专用参数并校验显式超参数。

    搜索空间同时包含分类和回归的参数（如 criterion、loss），
    此函数移除其他任务专用的参数；显式非法值报错，缺失值留给估计器默认值。

    参数
    ----------
    n_classes : int 或 None
        分类任务的类别数。用于过滤某些仅支持二分类的参数（如 exponential loss）。
    """
    mapped = dict(params)

    # ── 树模型的 criterion 过滤（sklearn 1.8 原生命名）──
    tree_models = {"decision_tree", "random_forest", "extra_trees"}
    if choice in tree_models and "criterion" in mapped:
        criterion = mapped["criterion"]
        if task_type == "classification":
            cls_criteria = {"gini", "entropy", "log_loss"}
            if criterion not in cls_criteria:
                raise ValueError(
                    f"{choice}[classification]: criterion={criterion!r} is not legal"
                )
        else:  # regression
            reg_criteria = {"squared_error", "absolute_error", "friedman_mse"}
            if criterion not in reg_criteria:
                raise ValueError(
                    f"{choice}[regression]: criterion={criterion!r} is not legal"
                )

    # ── GradientBoosting ──
    if choice == "gradient_boosting":
        if task_type == "classification":
            cls_losses = {"log_loss", "exponential"}
            if "loss" in mapped and mapped["loss"] not in cls_losses:
                raise ValueError(
                    f"gradient_boosting[classification]: loss={mapped['loss']!r} is not legal"
                )
            if (mapped.get("loss") == "exponential" and n_classes is not None
                    and n_classes > 2):
                raise ValueError(
                    "gradient_boosting[classification]: loss='exponential' "
                    "is only legal for binary classification"
                )
        else:  # regression
            reg_losses = {"squared_error", "huber", "absolute_error", "quantile"}
            if "loss" in mapped and mapped["loss"] not in reg_losses:
                raise ValueError(
                    f"gradient_boosting[regression]: loss={mapped['loss']!r} is not legal"
                )
        # 分类和回归使用相同的 criterion 域。
        criteria = {"friedman_mse", "squared_error"}
        if "criterion" in mapped and mapped["criterion"] not in criteria:
            raise ValueError(
                f"gradient_boosting[{task_type}]: criterion={mapped['criterion']!r} is not legal"
            )

    # ── SGD ──
    if choice == "sgd" and "loss" in mapped:
        if task_type == "classification":
            cls_losses = {"hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"}
            if mapped["loss"] not in cls_losses:
                raise ValueError(
                    f"sgd[classification]: loss={mapped['loss']!r} is not legal"
                )
        else:  # regression
            reg_losses = {"squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"}
            if mapped["loss"] not in reg_losses:
                raise ValueError(
                    f"sgd[regression]: loss={mapped['loss']!r} is not legal"
                )

    # ── LinearSVC / LinearSVR ──
    if choice == "liblinear_svc":
        if task_type == "classification":
            cls_losses = {"hinge", "squared_hinge"}
            if "loss" in mapped and mapped["loss"] not in cls_losses:
                raise ValueError(
                    f"liblinear_svc[classification]: loss={mapped['loss']!r} is not legal"
                )
            mapped.pop("epsilon", None)
        else:  # regression
            reg_losses = {"epsilon_insensitive", "squared_epsilon_insensitive"}
            if "loss" in mapped and mapped["loss"] not in reg_losses:
                raise ValueError(
                    f"liblinear_svc[regression]: loss={mapped['loss']!r} is not legal"
                )
            mapped.pop("multi_class", None)  # LinearSVR 不接受 multi_class
            mapped.pop("penalty", None)      # LinearSVR 不接受 penalty
            # 保留搜索空间的 dual；缺失 loss 时按估计器默认值校验组合。
            if (mapped.get("dual") is False
                    and mapped.get("loss", "epsilon_insensitive") == "epsilon_insensitive"):
                raise ValueError(
                    "liblinear_svc[regression]: dual=False is not legal "
                    "with loss='epsilon_insensitive'"
                )

    # ── LinearModel: LogisticRegression / LinearRegression ──
    if choice == "linear_model":
        if task_type == "regression":
            # LinearRegression 不接受这些分类参数
            popped = []
            for key in ("C", "penalty", "solver", "multi_class", "intercept_scaling",
                        "dual", "class_weight", "warm_start", "l1_ratio", "max_iter"):
                if key in mapped:
                    mapped.pop(key, None)
                    popped.append(key)
            if popped:
                log.debug("linear_model[regression]: popped params=%s", popped)

    # ── HistGradientBoosting ──
    if choice == "hist_gradient_boosting":
        if task_type == "classification":
            # HGB Classifier 的 loss 只能是 "log_loss"
            if "loss" in mapped and mapped["loss"] != "log_loss":
                raise ValueError(
                    f"hist_gradient_boosting[classification]: loss={mapped['loss']!r} is not legal"
                )
        else:
            reg_losses = {"squared_error", "absolute_error", "poisson"}
            if "loss" in mapped and mapped["loss"] not in reg_losses:
                raise ValueError(
                    f"hist_gradient_boosting[regression]: loss={mapped['loss']!r} is not legal"
                )

    # ── AdaBoost ──
    if choice == "adaboost":
        if task_type == "classification":
            # sklearn >= 1.6 只接受 "SAMME"，拒绝 "SAMME.R"
            if "algorithm" in mapped and mapped["algorithm"] != "SAMME":
                raise ValueError(
                    f"adaboost[classification]: algorithm={mapped['algorithm']!r} is not legal"
                )
        else:
            # AdaBoostRegressor 没有 algorithm 参数
            mapped.pop("algorithm", None)
            reg_losses = {"linear", "square", "exponential"}
            if "loss" in mapped and mapped["loss"] not in reg_losses:
                raise ValueError(
                    f"adaboost[regression]: loss={mapped['loss']!r} is not legal"
                )

    # ── PassiveAggressive ──
    if choice == "passive_aggressive":
        if task_type == "regression":
            # PassiveAggressiveRegressor: loss ∈ {epsilon_insensitive, squared_epsilon_insensitive}
            reg_losses = {"epsilon_insensitive", "squared_epsilon_insensitive"}
            if "loss" in mapped and mapped["loss"] not in reg_losses:
                raise ValueError(
                    f"passive_aggressive[regression]: loss={mapped['loss']!r} is not legal"
                )
        else:
            # PassiveAggressiveClassifier: loss ∈ {hinge, squared_hinge}
            cls_losses = {"hinge", "squared_hinge"}
            if "loss" in mapped and mapped["loss"] not in cls_losses:
                raise ValueError(
                    f"passive_aggressive[classification]: loss={mapped['loss']!r} is not legal"
                )

    # ── SVC / SVR ──
    if choice == "libsvm_svc":
        if task_type == "classification":
            # SVC 需要 probability=True 才能使用 predict_proba
            mapped["probability"] = True
            # SVC 不接受 epsilon（SVR 专有）
            mapped.pop("epsilon", None)
        else:
            # SVR 不需要 probability
            mapped.pop("probability", None)

    return mapped


def _sanitize_params(params: Dict[str, Any], choice: str) -> Dict[str, Any]:
    """转换 ConfigSpace 返回值为 sklearn 兼容类型。

    ConfigSpace 将布尔值存储为 ``np.str_("True")`` / ``np.str_("False")``，
    ``None`` 存储为 ``"None"`` 字符串。sklearn 的现代版本要求实际的
    Python 原生类型。此函数进行转换。
    """
    sanitized = {}
    for k, v in params.items():
        if isinstance(v, str):
            if v == "True":
                sanitized[k] = True
            elif v == "False":
                sanitized[k] = False
            elif v == "None":
                sanitized[k] = None
            else:
                sanitized[k] = v
        elif isinstance(v, np.generic):
            sanitized[k] = v.item()
        else:
            sanitized[k] = v
    return sanitized


def _suppress_model_verbosity(choice: str, params: Dict[str, Any]) -> None:
    """Inject silent-mode parameters for third-party models. """
    if choice == 'lightgbm':
        params['verbosity'] = -1
    elif choice == 'xgboost':
        params['verbosity'] = 0
    elif choice == 'catboost':
        params['verbose'] = 0
        # CatBoost 默认在当前工作目录创建 catboost_info/，会在 Methods
        # 顶层留下运行残留；关闭写文件即可，不影响训练结果。
        params.setdefault('allow_writing_files', False)


# GBDT 库各自的线程参数名（各库不同）：XGBoost / LightGBM / CatBoost 的线程数
# 默认都取「全部 CPU 核」，且运行时自行设定，会绕过 OMP_NUM_THREADS 等环境变量。
# 多进程并行时若不管，单个 worker 会开 ~N 核线程，造成「N 进程 × N 核」严重超订
# （历史事故：24 worker × ~95 线程 ≈ 2300 线程挤 48 核，loadavg 冲到 170+）。
# 现在改为统一的、可配置的线程预算，约束为：
#     workers × model_threads ≤ 物理核数（本机 64）
# 映射值按「规范参数名在前、别名在后」排列；任一同义参数已被显式设置时即尊重调用方。
_THREAD_PARAMS: Dict[str, tuple] = {
    "xgboost": ("n_jobs", "nthread"),
    "lightgbm": ("num_threads", "n_jobs"),
    "catboost": ("thread_count",),
}
# sklearn 中真正会从多线程获益的模型（RF/ET 的树互相独立；KNN 的预测可并行）。
# 显式列出而不是扫描构造签名：SGD 等模型虽有 n_jobs 参数，但只影响多分类 OVA，
# 写进去只会让参数快照产生无意义的差异。
_N_JOBS_MODELS = frozenset({"random_forest", "extra_trees", "k_nearest_neighbors"})
# 默认每次 trial 8 线程：RF/ET 的 2000 棵树从 ~14 分钟降到 ~3 分钟；
# 4 个并发 worker 时共 32 线程，远低于 64 个物理核。
_DEFAULT_MODEL_THREADS = 8
_MODEL_THREADS_ENV = "CASH_MODEL_THREADS"


def get_model_threads() -> int:
    """当前 trial 允许使用的 CPU 线程数（环境变量优先，非法值回落默认）。"""
    raw = os.environ.get(_MODEL_THREADS_ENV, "")
    try:
        threads = int(str(raw).strip())
    except (TypeError, ValueError):
        return _DEFAULT_MODEL_THREADS
    return max(1, threads)


def _apply_thread_budget(choice: str, params: Dict[str, Any]) -> None:
    """按统一预算设置模型线程数，避免多进程下的线程超订。

    六种方法（RS / BO / AC / AMG / LLM-CASH / CASH-CRS）都经由
    ``build_model_from_config`` 构建估计器，因此本函数对每个方法的每一次
    trial 施加完全相同的线程预算，不会造成方法间的资源不对等。

    - XGBoost / LightGBM / CatBoost：写入各自的线程参数；
    - RandomForest / ExtraTrees / KNeighbors：写入 ``n_jobs``；
    - 其余模型（单棵树、SVM、MLP 等）本身无法按此并行，保持原样。
    调用方（搜索空间 / 上游）已显式给出线程参数时原样保留、不覆盖。
    """
    threads = get_model_threads()
    aliases = _THREAD_PARAMS.get(choice)
    if aliases is not None:
        if not any(alias in params for alias in aliases):
            params[aliases[0]] = threads
        return
    if choice in _N_JOBS_MODELS and "n_jobs" not in params:
        params["n_jobs"] = threads


def build_model_from_config(choice: str, params: Dict[str, Any],
                            seed: int,
                            task_type: str = "classification",
                            n_features: Optional[int] = None,
                            n_classes: Optional[int] = None) -> BaseEstimator:
    """从选择 + 参数字典创建 sklearn 估计器。

    参数
    ----------
    choice : str
        模型名称（例如 'random_forest'）。
    params : dict
        该模型的超参数（已去除前缀）。
    seed : int
        随机状态。
    task_type : str
        ``"classification"`` 或 ``"regression"``。
    n_features : int 或 None
        训练集的特征数，用于部分参数转换（如 max_depth_factor）。
    n_classes : int 或 None
        分类任务的类别数，用于过滤仅支持二分类的参数。

    返回
    -------
    estimator : BaseEstimator
    """
    cls = get_model_class(choice, task_type)
    params = _sanitize_params(params, choice)
    params = _map_autosklearn_params(choice, params, n_features)
    params = _filter_params_for_task(choice, params, task_type, n_classes=n_classes)

    # 设置随机种子
    no_random = _CLS_NO_RANDOM_STATE if task_type == "classification" else _REG_NO_RANDOM_STATE
    if choice not in no_random:
        params["random_state"] = seed

    # ── Model-specific construction overrides ──
    if choice == "adaboost":
        # AdaBoost 的 max_depth 是基学习器的参数，需要构造 DecisionTree 传入
        max_depth = params.pop("max_depth", None)
        if max_depth is not None:
            from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
            dt_seed = seed if choice not in no_random else None
            dt_cls = DecisionTreeClassifier if task_type == "classification" else DecisionTreeRegressor
            params["estimator"] = dt_cls(
                max_depth=max_depth, random_state=dt_seed,
            )
        # sklearn >= 1.6 移除了构造参数 ``algorithm``（SAMME 成为唯一算法）。
        # 搜索空间仍保留该维度以兼容历史配置，这里按实际签名丢弃。
        if ("algorithm" in params
                and "algorithm" not in inspect.signature(cls.__init__).parameters):
            params.pop("algorithm")

    # ── Suppress third-party model training noise ──
    _suppress_model_verbosity(choice, params)

    # XGBoost 3.2.0 是 CUDA 构建版。即使 CUDA_VISIBLE_DEVICES 未设置、GPU
    # 空闲，也不允许它走 GPU：论文基准必须是同一 CPU 后端；同时避免 GPU
    # 被其他任务占满时 fit() 阻塞。历史 AC 资产可能显式带 device='cuda'，
    # 这里统一覆盖为 CPU（tree_method=gpu_hist 也降级为 hist）。
    if choice == "xgboost":
        params["device"] = "cpu"
        params.pop("gpu_id", None)
        if str(params.get("tree_method", "")).lower() in {"gpu_hist", "gpu_exact"}:
            params["tree_method"] = "hist"

    # ── 按统一预算设置线程数，避免多进程并行时线程超订 ──
    #    必须在 _filter_params_for_task 之后执行（此处已是最后一步），
    #    否则新增参数可能被过滤掉。
    _apply_thread_budget(choice, params)

    return cls(**params)
