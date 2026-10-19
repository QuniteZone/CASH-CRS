"""
搜索空间构建 - 构建包含所有已注册模型及其条件超参数的 ConfigurationSpace。

支持分类/回归双任务：任务类型决定搜索空间中包含哪些模型（分类时排除
回归专用模型，回归时排除分类专用模型）。
"""

from __future__ import annotations

from typing import Optional, Sequence

from ConfigSpace import (
    ConfigurationSpace,
    Constant,
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
    UnParametrizedHyperparameter,
)
from ConfigSpace.conditions import EqualsCondition, InCondition
from ConfigSpace.forbidden import (
    ForbiddenAndConjunction,
    ForbiddenEqualsClause,
)

from baselines.core.models import get_model_names_for_task, get_all_model_names


# ──────────────────────────────────────────────
#  公共入口
# ──────────────────────────────────────────────

def build_search_space(
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    seed: int = 42,
    task_type: Optional[str] = None,
) -> ConfigurationSpace:
    """构建模型的 ConfigurationSpace。

    参数
    ----------
    include : list of str, 可选
        如果提供，*仅*包含这些模型。
    exclude : list of str, 可选
        如果提供，排除这些模型。
    seed : int
        ConfigSpace 的随机种子。
    task_type : str 或 None
        ``"classification"``、``"regression"`` 或 ``None``（不过滤）。
        过滤后仅包含对该任务可用的模型。

    返回
    -------
    ConfigurationSpace
    """
    if include is not None:
        exclude = None
    elif exclude is None:
        exclude = []  # 默认包含所有已注册模型

    # 根据任务类型筛选可用模型
    if task_type is not None:
        all_models = get_model_names_for_task(task_type)
    else:
        all_models = get_all_model_names()

    if include:
        selected = [m for m in all_models if m in include]
    elif exclude:
        selected = [m for m in all_models if m not in exclude]
    else:
        selected = list(all_models)

    if not selected:
        raise ValueError("No models selected for the search space.")

    # ── 选择默认模型 ──
    default = _pick_default(selected)

    cs = ConfigurationSpace(seed=seed)
    choice = CategoricalHyperparameter(
        "__choice__", choices=selected, default_value=default,
    )
    cs.add_hyperparameter(choice)

    # ── 添加每个模型的条件子空间 ──
    for model_name in selected:
        subspace = _build_model_subspace(model_name, task_type)
        cs.add_configuration_space(
            model_name,
            subspace,
            delimiter="__",
            parent_hyperparameter={"parent": choice, "value": model_name},
        )

    return cs


def count_hyperparameters(cs: ConfigurationSpace) -> int:
    """返回 ConfigSpace 中超参数的总数。"""
    return len(cs.get_hyperparameters())


def _pick_default(selected: list[str]) -> str:
    """根据优先级选择默认模型。"""
    priority = ["random_forest", "liblinear_svc", "sgd", "libsvm_svc"]
    for name in priority:
        if name in selected:
            return name
    return selected[0]


# ──────────────────────────────────────────────
#  每个模型的子空间构建器
# ──────────────────────────────────────────────

def _build_model_subspace(
    name: str, task_type: Optional[str] = None,
) -> ConfigurationSpace:
    """构建单个模型的条件超参数子空间。"""
    builder = _SUBSPACE_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"No subspace definition for model '{name}'")
    if name in {
        "adaboost", "decision_tree", "extra_trees", "random_forest",
        "gradient_boosting", "hist_gradient_boosting", "sgd",
        "liblinear_svc", "libsvm_svc", "linear_model", "passive_aggressive",
    }:
        return builder(task_type)
    return builder()


def _task_choices(task_type, classification, regression):
    """未指定任务时保留两个任务的有序并集。"""
    if task_type == "classification":
        return classification
    if task_type == "regression":
        return regression
    return list(dict.fromkeys(classification + regression))


def _add_depth(cs):
    mode = CategoricalHyperparameter("max_depth_mode", ["None", "value"],
                                     default_value="None")
    depth = UniformIntegerHyperparameter("max_depth", 1, 50, default_value=10)
    cs.add_hyperparameters([mode, depth])
    cs.add_condition(EqualsCondition(depth, mode, "value"))


def _add_max_features(cs, default_value=1.0):
    mode = CategoricalHyperparameter(
        "max_features_mode", ["fraction", "sqrt", "log2", "None"],
        default_value="fraction",
    )
    # 下界放宽到 1e-6：HPOBench 的整数指数 0 会投影为 1/n_features，
    # 原始数据集最大特征数为 14,891（≈6.72e-5），0.01 会拒绝这类历史配置。
    fraction = UniformFloatHyperparameter(
        "max_features", 1e-6, 1.0, default_value=default_value,
    )
    cs.add_hyperparameters([mode, fraction])
    cs.add_condition(EqualsCondition(fraction, mode, "fraction"))


def _add_tree_parameters(cs, task_type, regression_criteria, max_features=1.0):
    criteria = _task_choices(
        task_type, ["gini", "entropy", "log_loss"], regression_criteria,
    )
    mode = CategoricalHyperparameter("max_leaf_nodes_mode", ["None", "value"],
                                     default_value="None")
    leaves = UniformIntegerHyperparameter("max_leaf_nodes", 2, 65536,
                                          default_value=31)
    cs.add_hyperparameters([
        CategoricalHyperparameter("criterion", criteria, default_value=criteria[0]),
        UniformIntegerHyperparameter("min_samples_split", 2, 128, default_value=2),
        UniformIntegerHyperparameter("min_samples_leaf", 1, 200, default_value=1),
        Constant("min_weight_fraction_leaf", 0.0),
        UniformFloatHyperparameter("min_impurity_decrease", 0.0, 0.5,
                                   default_value=0.0),
        mode, leaves,
    ])
    cs.add_condition(EqualsCondition(leaves, mode, "value"))
    _add_depth(cs)
    _add_max_features(cs, max_features)


# ── AdaBoost ──

def _adaboost_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("n_estimators", lower=10, upper=500,
                                     default_value=50, log=False),
        UniformFloatHyperparameter("learning_rate", lower=0.01, upper=100,
                                   default_value=0.1, log=True),
        UniformIntegerHyperparameter("max_depth", lower=1, upper=10,
                                     default_value=1, log=False),
    ])
    if task_type != "regression":
        cs.add_hyperparameter(Constant("algorithm", "SAMME"))
    if task_type != "classification":
        cs.add_hyperparameter(CategoricalHyperparameter(
            "loss", ["linear", "square", "exponential"], default_value="linear",
        ))
    return cs


# ── 伯努利朴素贝叶斯（分类专用）──

def _bernoulli_nb_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        # log 尺度要求 lower>0；知识库中存在 alpha=0 的历史配置，
        # sklearn 在该取值下仍可训练，因此改用线性尺度覆盖 0。
        UniformFloatHyperparameter("alpha", lower=0.0, upper=100,
                                   default_value=1, log=False),
        CategoricalHyperparameter("fit_prior", choices=["True", "False"],
                                  default_value="True"),
        UniformFloatHyperparameter("binarize", lower=0.0, upper=1.0,
                                   default_value=0.0),
    ])
    return cs


# ── Decision Tree ──

def _decision_tree_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    _add_tree_parameters(cs, task_type,
                         ["squared_error", "absolute_error", "friedman_mse"])
    return cs


# ── ElasticNet（回归专用）──

def _elastic_net_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformFloatHyperparameter("alpha", lower=1e-4, upper=10,
                                   default_value=1.0, log=True),
        UniformFloatHyperparameter("l1_ratio", lower=0.0, upper=1.0,
                                   default_value=0.5),
        CategoricalHyperparameter("fit_intercept", choices=["True", "False"],
                                  default_value="True"),
        UniformFloatHyperparameter("tol", lower=1e-5, upper=1e-1,
                                   default_value=1e-4, log=True),
        UniformIntegerHyperparameter("max_iter", lower=100, upper=10000,
                                     default_value=1000, log=True),
        CategoricalHyperparameter("selection", choices=["cyclic", "random"],
                                  default_value="cyclic"),
    ])
    return cs


# ── Extra Trees ──

def _extra_trees_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    _add_tree_parameters(cs, task_type,
                         ["squared_error", "absolute_error", "friedman_mse"], 0.5)
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("n_estimators", lower=10, upper=2000,
                                     default_value=100, log=True),
        CategoricalHyperparameter("bootstrap", choices=["True", "False"],
                                  default_value="False"),
    ])
    return cs


# ── 高斯朴素贝叶斯（分类专用，无可调超参数）──

def _gaussian_nb_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameter(
        UniformFloatHyperparameter("var_smoothing", lower=1e-12, upper=1e-2,
                                   default_value=1e-9, log=True),
    )
    return cs


# ── GradientBoosting ──

def _gradient_boosting_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    losses = _task_choices(task_type, ["log_loss"],
                           ["squared_error", "huber", "absolute_error", "quantile"])
    leaf_mode = CategoricalHyperparameter(
        "max_leaf_nodes_mode", ["None", "value"], default_value="None",
    )
    leaves = UniformIntegerHyperparameter(
        "max_leaf_nodes", 2, 65536, default_value=31,
    )
    stopping_mode = CategoricalHyperparameter(
        "n_iter_no_change_mode", ["None", "value"], default_value="None",
    )
    patience = UniformIntegerHyperparameter(
        "n_iter_no_change", 1, 100, default_value=10,
    )
    validation_fraction = UniformFloatHyperparameter(
        "validation_fraction", 0.05, 0.3, default_value=0.1,
    )
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("n_estimators", lower=10, upper=2000,
                                     default_value=100, log=True),
        UniformFloatHyperparameter("learning_rate", lower=1e-5, upper=100,
                                   default_value=0.1, log=True),
        UniformIntegerHyperparameter("max_depth", lower=1, upper=20,
                                     default_value=3, log=False),
        UniformFloatHyperparameter("subsample", lower=0.5, upper=1.0,
                                   default_value=1.0),
        UniformIntegerHyperparameter("min_samples_split", lower=2, upper=100,
                                     default_value=2),
        UniformIntegerHyperparameter("min_samples_leaf", lower=1, upper=200,
                                     default_value=1),
        UniformFloatHyperparameter("min_impurity_decrease", lower=0.0, upper=0.5,
                                   default_value=0.0),
        CategoricalHyperparameter("loss", choices=losses, default_value=losses[0]),
        CategoricalHyperparameter("criterion",
            choices=["friedman_mse", "squared_error"],
            default_value="friedman_mse"),
        leaf_mode, leaves, stopping_mode, patience, validation_fraction,
    ])
    cs.add_condition(EqualsCondition(leaves, leaf_mode, "value"))
    cs.add_condition(EqualsCondition(patience, stopping_mode, "value"))
    cs.add_condition(EqualsCondition(validation_fraction, stopping_mode, "value"))
    _add_max_features(cs)
    return cs


# ── K 近邻 ──

def _k_nearest_neighbors_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("n_neighbors", lower=1, upper=100,
                                     default_value=1, log=True),
        CategoricalHyperparameter("weights", choices=["uniform", "distance"],
                                  default_value="uniform"),
        CategoricalHyperparameter("p", choices=[1, 2], default_value=2),
    ])
    return cs


# ── 线性判别分析（分类专用）──

def _lda_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    shrinkage = CategoricalHyperparameter(
        "shrinkage", choices=["None", "auto", "manual"], default_value="None",
    )
    shrinkage_factor = UniformFloatHyperparameter(
        "shrinkage_factor", lower=0.0, upper=1.0, default_value=0.5,
    )
    tol = UniformFloatHyperparameter("tol", lower=1e-5, upper=1e-1,
                                     default_value=1e-4, log=True)
    cs.add_hyperparameters([shrinkage, shrinkage_factor, tol])
    cs.add_condition(EqualsCondition(shrinkage_factor, shrinkage, "manual"))
    return cs


# ── 线性支持向量机（SVC/SVR）──

def _liblinear_svc_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    regression_losses = ["epsilon_insensitive", "squared_epsilon_insensitive"]
    losses = _task_choices(task_type, ["hinge", "squared_hinge"], regression_losses)
    loss = CategoricalHyperparameter("loss", losses,
        default_value="epsilon_insensitive" if task_type == "regression" else "squared_hinge")
    cs.add_hyperparameters([
        loss,
        UniformFloatHyperparameter("tol", 1e-5, 1e-1, default_value=1e-4, log=True),
        UniformFloatHyperparameter("C", 0.03125, 32768, default_value=1.0, log=True),
        CategoricalHyperparameter("fit_intercept", choices=["True", "False"],
                                  default_value="True"),
        Constant("intercept_scaling", 1),
    ])
    if task_type == "regression":
        cs.add_hyperparameter(Constant("dual", "True"))
    else:
        penalty = CategoricalHyperparameter("penalty", ["l1", "l2"], default_value="l2")
        dual = CategoricalHyperparameter("dual", ["False", "True"], default_value="False")
        multi_class = Constant("multi_class", "ovr")
        cs.add_hyperparameters([penalty, dual, multi_class])
        cs.add_forbidden_clauses([
            ForbiddenAndConjunction(ForbiddenEqualsClause(penalty, "l1"),
                                    ForbiddenEqualsClause(loss, "hinge")),
            ForbiddenAndConjunction(ForbiddenEqualsClause(dual, "False"),
                                    ForbiddenEqualsClause(loss, "hinge")),
            ForbiddenAndConjunction(ForbiddenEqualsClause(penalty, "l1"),
                                    ForbiddenEqualsClause(dual, "True")),
        ])
        if task_type is None:
            for hp in (penalty, multi_class):
                cs.add_condition(InCondition(hp, loss, ["hinge", "squared_hinge"]))
            for regression_loss in regression_losses:
                cs.add_forbidden_clause(ForbiddenAndConjunction(
                    ForbiddenEqualsClause(loss, regression_loss),
                    ForbiddenEqualsClause(dual, "False"),
                ))
    if task_type != "classification":
        epsilon = UniformFloatHyperparameter("epsilon", 1e-5, 1e-1,
                                             default_value=1e-4, log=True)
        cs.add_hyperparameter(epsilon)
        if task_type is None:
            cs.add_condition(InCondition(epsilon, loss, regression_losses))
    return cs


# ── 核支持向量机（SVC/SVR）──

def _libsvm_svc_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    C = UniformFloatHyperparameter("C", lower=0.0078125, upper=32768,
                                   default_value=1.0, log=True)
    kernel = CategoricalHyperparameter("kernel", choices=["rbf", "poly", "sigmoid", "linear"],
                                       default_value="rbf")
    degree = UniformIntegerHyperparameter("degree", lower=2, upper=5,
                                          default_value=3)
    gamma_mode = CategoricalHyperparameter("gamma_mode", ["value", "scale", "auto"],
                                           default_value="value")
    gamma = UniformFloatHyperparameter("gamma", lower=1e-6, upper=1024,
                                       default_value=0.1, log=True)
    coef0 = UniformFloatHyperparameter("coef0", lower=-1, upper=100, default_value=0)
    shrinking = CategoricalHyperparameter("shrinking", choices=["True", "False"],
                                          default_value="True")
    tol = UniformFloatHyperparameter("tol", lower=1e-5, upper=1e-1,
                                     default_value=1e-3, log=True)
    max_iter = UniformIntegerHyperparameter("max_iter", 1000, 10000,
                                            default_value=2000)
    cs.add_hyperparameters([C, kernel, degree, gamma_mode, gamma, coef0,
                           shrinking, tol, max_iter])
    if task_type != "classification":
        cs.add_hyperparameter(UniformFloatHyperparameter(
            "epsilon", lower=1e-5, upper=1.0, default_value=0.1, log=True,
        ))

    # ── Conditions ──
    cs.add_condition(InCondition(gamma_mode, kernel, ["rbf", "poly", "sigmoid"]))
    cs.add_condition(EqualsCondition(gamma, gamma_mode, "value"))
    cs.add_condition(EqualsCondition(degree, kernel, "poly"))
    cs.add_condition(InCondition(coef0, kernel, ["poly", "sigmoid"]))
    return cs


# ── 多层感知机 ──

def _mlp_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("hidden_layer_depth", lower=1, upper=5,
                                     default_value=1),
        UniformIntegerHyperparameter("num_nodes_per_layer", lower=8, upper=1024,
                                     default_value=32, log=True),
        CategoricalHyperparameter("activation", choices=["tanh", "relu"],
                                  default_value="relu"),
        UniformFloatHyperparameter("alpha", lower=1e-8, upper=1.0,
                                   default_value=1e-4, log=True),
        UniformFloatHyperparameter("learning_rate_init", lower=1e-6, upper=1.0,
                                   default_value=1e-3, log=True),
        CategoricalHyperparameter("early_stopping", choices=["valid", "train"],
                                  default_value="valid"),
        Constant("n_iter_no_change", value=32),
        Constant("validation_fraction", value=0.1),
        UnParametrizedHyperparameter("tol", value=1e-4),
        Constant("solver", value="adam"),
        UniformIntegerHyperparameter("max_iter", 1, 1000, default_value=200),
        CategoricalHyperparameter("batch_size_mode", ["auto", "value"],
                                  default_value="auto"),
        UniformIntegerHyperparameter("batch_size", 4, 1024, default_value=200),
        UnParametrizedHyperparameter("shuffle", value="True"),
        UnParametrizedHyperparameter("beta_1", value=0.9),
        UnParametrizedHyperparameter("beta_2", value=0.999),
        UnParametrizedHyperparameter("epsilon", value=1e-8),
    ])
    cs.add_condition(EqualsCondition(cs.get_hyperparameter("batch_size"),
                                     cs.get_hyperparameter("batch_size_mode"), "value"))
    # validation_fraction 仅在 early_stopping="valid" 时相关
    cs.add_condition(
        InCondition(
            cs.get_hyperparameter("validation_fraction"),
            cs.get_hyperparameter("early_stopping"),
            ["valid"],
        )
    )
    return cs


# ── 多项朴素贝叶斯（分类专用）──

def _multinomial_nb_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformFloatHyperparameter("alpha", lower=0.0, upper=100,
                                   default_value=1, log=False),
        CategoricalHyperparameter("fit_prior", choices=["True", "False"],
                                  default_value="True"),
    ])
    return cs


# ── 二次判别分析（分类专用）──

def _qda_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformFloatHyperparameter("reg_param", lower=0.0, upper=1.0,
                                   default_value=0.0),
        UniformFloatHyperparameter("tol", lower=1e-6, upper=1e-1,
                                   default_value=1e-4, log=True),
    ])
    return cs


# ── Ridge ──

def _ridge_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformFloatHyperparameter("alpha", lower=1e-2, upper=100,
                                   default_value=1.0, log=True),
        CategoricalHyperparameter("fit_intercept", choices=["True", "False"],
                                  default_value="True"),
        UniformFloatHyperparameter("tol", lower=1e-5, upper=1e-1,
                                   default_value=1e-4, log=True),
        CategoricalHyperparameter("solver",
            choices=["auto", "svd", "cholesky", "lsqr", "sag", "saga"],
            default_value="auto"),
    ])
    return cs


# ── 随机森林 ──

def _random_forest_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    _add_tree_parameters(cs, task_type, ["squared_error", "absolute_error"], 0.5)
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("n_estimators", lower=10, upper=2000,
                                     default_value=100, log=True),
        CategoricalHyperparameter("bootstrap", choices=["True", "False"],
                                  default_value="True"),
    ])
    return cs


# ── SGD ──

def _sgd_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    losses = _task_choices(
        task_type,
        ["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"],
        ["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"],
    )
    loss = CategoricalHyperparameter(
        "loss", choices=losses,
        default_value="squared_error" if task_type == "regression" else "log_loss",
    )
    penalty = CategoricalHyperparameter("penalty", choices=["l1", "l2", "elasticnet"],
                                        default_value="l2")
    alpha = UniformFloatHyperparameter("alpha", lower=1e-7, upper=1.0,
                                       default_value=0.0001, log=True)
    l1_ratio = UniformFloatHyperparameter("l1_ratio", lower=1e-9, upper=1,
                                          default_value=0.15, log=True)
    fit_intercept = UnParametrizedHyperparameter("fit_intercept", value="True")
    tol = UniformFloatHyperparameter("tol", lower=1e-5, upper=1e-1,
                                     default_value=1e-4, log=True)
    epsilon = UniformFloatHyperparameter("epsilon", lower=1e-5, upper=1e-1,
                                         default_value=1e-4, log=True)
    learning_rate = CategoricalHyperparameter(
        "learning_rate", choices=["optimal", "invscaling", "constant", "adaptive"],
        default_value="invscaling",
    )
    eta0 = UniformFloatHyperparameter("eta0", lower=1e-7, upper=1.0,
                                      default_value=0.01, log=True)
    power_t = UniformFloatHyperparameter("power_t", lower=1e-5, upper=1,
                                         default_value=0.5)
    average = CategoricalHyperparameter("average", choices=["False", "True"],
                                        default_value="False")

    cs.add_hyperparameters([
        loss, penalty, alpha, l1_ratio, fit_intercept, tol,
        learning_rate, eta0, power_t, average,
    ])

    # ── Conditions ──
    cs.add_condition(EqualsCondition(l1_ratio, penalty, "elasticnet"))
    # epsilon 仅用于回归的 Huber / epsilon-insensitive 损失。
    if task_type != "classification":
        cs.add_hyperparameter(epsilon)
        cs.add_condition(InCondition(
            epsilon, loss, ["huber", "epsilon_insensitive", "squared_epsilon_insensitive"],
        ))
    cs.add_condition(EqualsCondition(power_t, learning_rate, "invscaling"))
    # eta0 对所有 learning_rate 模式都有效（optimal/invscaling/constant/adaptive）
    return cs


# ── XGBoost ──

def _xgboost_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("n_estimators", lower=10, upper=2000,
                                     default_value=100, log=True),
        UniformIntegerHyperparameter("max_depth", lower=1, upper=50,
                                     default_value=6),
        UniformFloatHyperparameter("learning_rate", lower=1e-5, upper=100,
                                   default_value=0.1, log=True),
        UniformFloatHyperparameter("subsample", lower=0.0, upper=1.0,
                                   default_value=1.0),
        UniformFloatHyperparameter("colsample_bytree", lower=0.1, upper=1.0,
                                   default_value=1.0),
        UniformFloatHyperparameter("gamma", lower=0.0, upper=50.0,
                                   default_value=0.0),
        UniformFloatHyperparameter("reg_alpha", lower=0.0, upper=100.0,
                                   default_value=0.0),
        UniformFloatHyperparameter("reg_lambda", lower=0.0, upper=1024.0,
                                   default_value=1.0),
        UniformFloatHyperparameter("min_child_weight", lower=0.0, upper=100.0,
                                   default_value=1.0),
    ])
    return cs


# ── LightGBM ──

def _lightgbm_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("n_estimators", lower=10, upper=2000,
                                     default_value=100, log=True),
        UniformIntegerHyperparameter("max_depth", lower=-1, upper=15,
                                     default_value=-1),
        UniformFloatHyperparameter("learning_rate", lower=0.001, upper=1.0,
                                   default_value=0.1, log=True),
        UniformIntegerHyperparameter("num_leaves", lower=2, upper=255,
                                     default_value=31),
        Constant("subsample_freq", value=1),
        UniformFloatHyperparameter("subsample", lower=0.5, upper=1.0,
                                   default_value=1.0),
        UniformFloatHyperparameter("colsample_bytree", lower=0.3, upper=1.0,
                                   default_value=1.0),
        UniformFloatHyperparameter("reg_alpha", lower=0.0, upper=1.0,
                                   default_value=1e-8, log=False),
        UniformFloatHyperparameter("reg_lambda", lower=0.0, upper=1.0,
                                   default_value=1.0, log=False),
        CategoricalHyperparameter("extra_trees", choices=["True", "False"],
                                  default_value="False"),
        UniformIntegerHyperparameter("min_child_samples", lower=1, upper=200,
                                     default_value=20),
    ])
    return cs


# ── CatBoost ──

def _catboost_space() -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("iterations", lower=10, upper=2000,
                                     default_value=100, log=True),
        UniformIntegerHyperparameter("depth", lower=1, upper=10,
                                     default_value=6),
        UniformFloatHyperparameter("learning_rate", lower=0.001, upper=1.0,
                                   default_value=0.1, log=True),
        UniformFloatHyperparameter("l2_leaf_reg", lower=0.01, upper=100.0,
                                   default_value=3.0, log=True),
        UniformIntegerHyperparameter("border_count", lower=32, upper=255,
                                     default_value=128),
    ])
    return cs


# ── HistGradientBoosting ──

def _hist_gradient_boosting_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    losses = _task_choices(task_type, ["log_loss"], ["squared_error", "absolute_error"])
    early_stopping = CategoricalHyperparameter(
        "early_stopping", choices=["auto", "True", "False"],
        default_value="auto",
    )
    validation_fraction = UniformFloatHyperparameter(
        "validation_fraction", lower=0.05, upper=0.3, default_value=0.1,
    )
    cs.add_hyperparameters([
        UniformIntegerHyperparameter("max_iter", lower=10, upper=2000,
                                     default_value=100, log=True),
        UniformFloatHyperparameter("learning_rate", lower=1e-4, upper=2.0,
                                   default_value=0.1, log=True),
        UniformIntegerHyperparameter("max_leaf_nodes", lower=2, upper=255,
                                     default_value=31),
        UniformIntegerHyperparameter("min_samples_leaf", lower=1, upper=200,
                                     default_value=20),
        UniformFloatHyperparameter("l2_regularization", lower=0.0, upper=10,
                                   default_value=1e-8, log=False),
        UniformIntegerHyperparameter("max_bins", lower=32, upper=255,
                                     default_value=255),
        UniformIntegerHyperparameter("n_iter_no_change", lower=5, upper=50,
                                     default_value=10),
        CategoricalHyperparameter("loss", choices=losses, default_value=losses[0]),
        early_stopping,
        validation_fraction,
    ])
    _add_depth(cs)
    # validation_fraction 仅在 early_stopping 启用时有效
    cs.add_condition(
        InCondition(validation_fraction, early_stopping, ["auto", "True"])
    )
    return cs


# ── LinearModel（LogisticRegression / LinearRegression）──

def _linear_model_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    cs.add_hyperparameter(CategoricalHyperparameter(
        "fit_intercept", choices=["True", "False"], default_value="True",
    ))
    if task_type == "regression":
        return cs

    C = UniformFloatHyperparameter("C", lower=0.03125, upper=32768,
                                   default_value=1.0, log=True)
    penalty = CategoricalHyperparameter("penalty",
        choices=["l1", "l2", "elasticnet"], default_value="l2")
    solver = CategoricalHyperparameter("solver",
        choices=["lbfgs", "sag", "saga", "newton-cg", "newton-cholesky"],
        default_value="lbfgs")
    max_iter = UniformIntegerHyperparameter("max_iter", lower=100, upper=10000,
                                            default_value=1000, log=True)
    l1_ratio = UniformFloatHyperparameter("l1_ratio", lower=1e-9, upper=1,
                                          default_value=0.15, log=True)
    cs.add_hyperparameters([C, penalty, solver, max_iter, l1_ratio])
    cs.add_condition(EqualsCondition(l1_ratio, penalty, "elasticnet"))

    # liblinear 被排除后，l1 和 elasticnet 仅支持 saga。
    for penalty_value in ("l1", "elasticnet"):
        for solver_value in ("lbfgs", "sag", "newton-cg", "newton-cholesky"):
            cs.add_forbidden_clause(ForbiddenAndConjunction(
                ForbiddenEqualsClause(penalty, penalty_value),
                ForbiddenEqualsClause(solver, solver_value),
            ))
    return cs


# ── PassiveAggressive ──

def _passive_aggressive_space(task_type=None) -> ConfigurationSpace:
    cs = ConfigurationSpace()
    losses = _task_choices(task_type, ["hinge", "squared_hinge"],
                           ["epsilon_insensitive", "squared_epsilon_insensitive"])
    cs.add_hyperparameters([
        UniformFloatHyperparameter("C", lower=1e-6, upper=1000,
                                   default_value=1.0, log=True),
        CategoricalHyperparameter("loss", choices=losses, default_value=losses[0]),
        UniformFloatHyperparameter("tol", lower=1e-5, upper=1e-1,
                                   default_value=1e-4, log=True),
        UniformIntegerHyperparameter("max_iter", lower=100, upper=10000,
                                     default_value=1000, log=True),
        CategoricalHyperparameter("fit_intercept", choices=["True", "False"],
                                  default_value="True"),
        CategoricalHyperparameter("average", choices=["False", "True"],
                                  default_value="False"),
    ])
    return cs


# ──────────────────────────────────────────────
#  构建器注册表
# ──────────────────────────────────────────────

_SUBSPACE_BUILDERS = {
    # 共计 23 个算法，其中共享（分类+回归）17 个、仅分类 5 个、仅回归 1 个
    # 分类任务可用 22 个，回归任务可用 18 个
    # ── 朴素贝叶斯（分类专用）──
    "bernoulli_nb": _bernoulli_nb_space,
    "gaussian_nb": _gaussian_nb_space,
    "multinomial_nb": _multinomial_nb_space,

    # ── 判别分析（分类专用）──
    "lda": _lda_space,
    "qda": _qda_space,

    # ── 决策树 ──
    "decision_tree": _decision_tree_space,

    # ── 集成树 一类 ──
    "random_forest": _random_forest_space,
    "extra_trees": _extra_trees_space,
    "adaboost": _adaboost_space,
    "gradient_boosting": _gradient_boosting_space,
    "hist_gradient_boosting": _hist_gradient_boosting_space,

    # ── 第三方提升树 ──
    "xgboost": _xgboost_space,
    "lightgbm": _lightgbm_space,
    "catboost": _catboost_space,

    # ── 线性模型 ──
    "linear_model": _linear_model_space,
    "ridge": _ridge_space,
    "sgd": _sgd_space,
    "passive_aggressive": _passive_aggressive_space,
    "elastic_net": _elastic_net_space,

    # ── 支持向量机 ──
    "liblinear_svc": _liblinear_svc_space,
    "libsvm_svc": _libsvm_svc_space,

    # ── 神经网络 ──
    "mlp": _mlp_space,

    # ── 距离模型 ──
    "k_nearest_neighbors": _k_nearest_neighbors_space,
}
