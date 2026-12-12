"""Historical-configuration transfer into the shared Methods search spaces.

This module is the CASH-CRS migration's **core-only** replacement for the
earlier ``baselines.hpo.ac_repro.transfer`` helper.  It is intentionally kept
inside :mod:`baselines.core` so that a retrieval method never has to import
``baselines.Utils``, ``experiences``, ``DATA/Storage`` or ``MetaFeatures``.

The module does not train models, certify provenance, or alter historical CQ
ranking.  It only makes a best-effort representation of a historical
model/configuration in the current, canonical Methods space:

* model availability comes from :mod:`baselines.core.models`;
* each model's legal hyperparameter subspace comes from
  :mod:`baselines.core.search_space`;
* unknown models are rejected rather than silently substituted.

The mapping rules mirror the validated CRS adaptation policy (including the
HPOBench/TabRepo quirks) but every dependency here is local to ``core`` plus
ConfigSpace/numpy.  A returned configuration is a *valid representation*, not a
certification of historical semantics or of CQ reproducibility.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from ConfigSpace.hyperparameters import IntegerHyperparameter
from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.core.models import get_all_model_names
from baselines.core.search_space import _build_model_subspace


ADAPTER_VERSION = "3"

__all__ = [
    "ADAPTER_VERSION",
    "adapt_configuration",
    "adaptation_status",
    "canonical_algorithm",
    "source_task",
    "validate_configuration",
]


def validate_configuration(configuration):
    """Call the validity checker provided by the installed ConfigSpace.

    ConfigSpace 1.x exposes ``check_valid_configuration`` while 0.6.x exposes
    ``is_valid_configuration``; both raise on an invalid configuration.
    """
    checker = getattr(configuration, "check_valid_configuration", None)
    if checker is None:
        checker = getattr(configuration, "is_valid_configuration", None)
    if checker is None:
        raise AttributeError("Configuration exposes no validity checker")
    checker()


# Keep this mapping local: the original Utils registry intentionally maps
# several external neural/tabular models to MLP, which would be a false
# transfer.  Names absent here are *not* silently substituted.
_COMMON_ALIASES = {
    "RandomForest": "random_forest", "RandomForestClassifier": "random_forest",
    "RandomForestRegressor": "random_forest", "rf": "random_forest",
    "ExtraTrees": "extra_trees", "ExtraTreesClassifier": "extra_trees",
    "ExtraTreesRegressor": "extra_trees",
    "DecisionTreeClassifier": "decision_tree", "DecisionTreeRegressor": "decision_tree",
    "AdaBoostClassifier": "adaboost", "AdaBoostRegressor": "adaboost", "AdaBoost": "adaboost",
    "GradientBoostingClassifier": "gradient_boosting",
    "GradientBoostingRegressor": "gradient_boosting",
    "GradientBoostingTree": "gradient_boosting",
    "HistGradientBoostingClassifier": "hist_gradient_boosting",
    "HistGradientBoostingRegressor": "hist_gradient_boosting",
    "HistGradientBoostingTree": "hist_gradient_boosting",
    "KNeighbors": "k_nearest_neighbors", "KNeighborsClassifier": "k_nearest_neighbors",
    "KNeighborsRegressor": "k_nearest_neighbors", "knn": "k_nearest_neighbors",
    "MLP": "mlp", "MLPClassifier": "mlp", "MLPRegressor": "mlp", "nn": "mlp",
    "XGBoost": "xgboost", "XGBClassifier": "xgboost", "XGBRegressor": "xgboost", "xgb": "xgboost",
    "LightGBM": "lightgbm", "LGBMClassifier": "lightgbm", "LGBMRegressor": "lightgbm",
    "CatBoost": "catboost", "CatBoostClassifier": "catboost", "CatBoostRegressor": "catboost",
    "SVC": "libsvm_svc", "SVR": "libsvm_svc", "SVM": "libsvm_svc", "svm": "libsvm_svc",
    "LinearSVC": "liblinear_svc", "linear_svc": "liblinear_svc",
    "GaussianNB": "gaussian_nb", "BernoulliNB": "bernoulli_nb", "MultinomialNB": "multinomial_nb",
    "LinearDiscriminantAnalysis": "lda", "QuadraticDiscriminantAnalysis": "qda",
    "LogisticRegression": "linear_model", "LinearModel": "linear_model",
    "lr": "linear_model",
    "SGDClassifier": "sgd", "SGDRegressor": "sgd",
    "PassiveAggressiveClassifier": "passive_aggressive",
    "PassiveAggressiveRegressor": "passive_aggressive",
}

_SOURCE_TASKS = {
    name: "classification" if name.endswith("Classifier") else "regression"
    for name in _COMMON_ALIASES
    if name.endswith(("Classifier", "Regressor"))
}
_SOURCE_TASKS.update({
    "SVC": "classification", "LinearSVC": "classification",
    "linear_svc": "classification", "SVR": "regression",
    "LogisticRegression": "classification",
    "GaussianNB": "classification", "BernoulliNB": "classification",
    "MultinomialNB": "classification", "LinearDiscriminantAnalysis": "classification",
    "QuadraticDiscriminantAnalysis": "classification",
})

_SOURCE_ALIASES = {
    "hpobench": {"rf": "random_forest", "lr": "sgd", "nn": "mlp", "xgb": "xgboost", "svm": "libsvm_svc"},
    "hpo_bench": {"rf": "random_forest", "lr": "sgd", "nn": "mlp", "xgb": "xgboost", "svm": "libsvm_svc"},
}
_IGNORE = {"seed", "random_state", "n_jobs", "verbosity", "verbose"}
_UNVERIFIED = {
    "framework", "pipeline", "preprocessing", "categorical_encoding",
    "imputation", "rescaling", "scoring", "device",
}
_SYNONYMS = {
    "iter": "max_iter", "eta": "learning_rate",
    "early_stop": "early_stopping", "optimizer__weight_decay": "alpha",
    "module__activation": "activation", "max_epochs": "max_iter", "lr": "learning_rate_init",
    "hidden_layer_depth": "hidden_layer_depth", "depth": "hidden_layer_depth",
    "num_nodes_per_layer": "num_nodes_per_layer", "width": "num_nodes_per_layer",
}

# 跨任务适配：这些字段在两个任务空间里同名，但合法取值不同。
# 只在“历史记录来自另一任务”时启用；映射后的值仍需通过目标空间合法性检查。
_CROSS_TASK_VALUE_MAP = {
    "loss": {
        "regression": {
            "log_loss": "squared_error", "log": "squared_error",
            "deviance": "squared_error",
            "hinge": "epsilon_insensitive",
            "squared_hinge": "squared_epsilon_insensitive",
            "modified_huber": "squared_error", "perceptron": "squared_error",
        },
        "classification": {
            "squared_error": "log_loss", "absolute_error": "log_loss",
            "huber": "log_loss", "quantile": "log_loss",
            "epsilon_insensitive": "hinge",
            "squared_epsilon_insensitive": "squared_hinge",
        },
    },
    "criterion": {
        "regression": {
            "gini": "squared_error", "entropy": "squared_error",
            "log_loss": "squared_error",
        },
        "classification": {
            "squared_error": "gini", "absolute_error": "gini",
            "friedman_mse": "gini", "poisson": "gini",
        },
    },
}


def canonical_algorithm(name: str, source: str = "") -> str:
    """Return a genuine Methods algorithm name, without substituting unknown models."""
    if not isinstance(name, str):
        return name
    source_map = _SOURCE_ALIASES.get(source.lower().replace("-", "_"), {})
    return source_map.get(name, _COMMON_ALIASES.get(name, name))


def source_task(algorithm: str):
    """Return the task implied by a historical raw algorithm alias, if known.

    Some legacy aliases are task-specific even though they map to the same
    canonical family (e.g. ``XGBClassifier`` vs ``XGBRegressor``).  Retrieval
    uses this to drop obviously incompatible records before ranking, instead
    of wasting a queue slot only to reject them during adaptation.
    """
    if not isinstance(algorithm, str):
        return None
    return _SOURCE_TASKS.get(algorithm)


@lru_cache(maxsize=None)
def _space(algorithm: str, task_type=None):
    if task_type not in {None, "classification", "regression"}:
        return None
    if algorithm not in get_all_model_names(task_type):
        return None
    return _build_model_subspace(algorithm, task_type)


def _native(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        if value == "True":
            return True
        if value == "False":
            return False
        if value == "None":
            return None
        try:
            if value.lower() in {"nan", "inf", "+inf", "-inf"}:
                return float(value)
            if "." in value or "e" in value.lower():
                return float(value)
            return int(value)
        except ValueError:
            return value
    return value


def _note(notes, text):
    if text not in notes:
        notes.append(text)


def adaptation_status(notes):
    """Classify representation notes, not semantic equivalence or CQ reproduction.

    Use only after checking that adaptation returned a configuration. Projection
    (including unverified semantics) takes precedence over default filling.
    """
    if any("projected:" in n or "semantics_unverified:" in n
           or "omitted_for_target_space:" in n or "raw n_features" in n for n in notes):
        return "projected"
    if any("default_filled:" in n or "target default transferred" in n for n in notes):
        return "default_filled"
    return "represented"


def _normalize(value, hp):
    """Normalize encodings according to the target HP without rounding or clipping."""
    value = _native(value)
    if hp is None:
        return value
    if isinstance(hp, IntegerHyperparameter) and isinstance(value, float) and value.is_integer():
        return int(value)
    # Constants/UnParametrizedHyperparameters have a value, not choices.
    choices = getattr(hp, "choices", (getattr(hp, "value", hp.default_value),))
    string_boolean = any(isinstance(c, str) and c in {"True", "False"} for c in choices)
    native_boolean = any(isinstance(c, (bool, np.bool_)) for c in choices)
    if string_boolean or native_boolean:
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            value = value.lower() == "true"
        if isinstance(value, (bool, int, float)) and value in (0, 1):
            value = bool(value)
            return str(value) if string_boolean else value
    if value is None and any(isinstance(c, str) and c == "None" for c in choices):
        return "None"
    return value


def _assign(params, key, value):
    if key in params and params[key] != value:
        raise ValueError(f"conflicting values for {key}: {params[key]!r} vs {value!r}")
    params[key] = value


def _map_special(algorithm, params, n_features, notes, cs, source=""):
    p = dict(params)
    if algorithm == "decision_tree" and "max_depth_factor" in p:
        factor = p.pop("max_depth_factor")
        if "max_depth" in p:
            # 与 models.py 的预处理保持一致：显式 max_depth 优先。
            _note(notes, "projected: explicit max_depth took precedence over max_depth_factor")
        elif factor is None or factor <= 0:
            _assign(p, "max_depth", None)
        elif n_features and n_features > 0:
            depth = max(1, int(round(float(factor) * n_features)))
            if depth > 50:
                # 共享空间 max_depth 上界为 50；超出时投影为“无限制”，
                # 避免为了个别历史数据破坏其他模型的统一边界。
                _assign(p, "max_depth_mode", "None")
                _note(notes, "projected: max_depth_factor depth exceeds target max_depth=50; mapped to unlimited")
            else:
                _assign(p, "max_depth", depth)
                _note(notes, "projected: max_depth_factor adapted using raw n_features")
        else:
            return None, "max_depth_factor requires positive n_features"
    if (algorithm in {"random_forest", "extra_trees"}
            and isinstance(p.get("max_features"), (int, float))
            and "max_features_mode" not in p
            and source in {"hpobench", "hpo_bench"}):
        if not n_features or n_features <= 0:
            return None, "HPOBench max_features exponent requires positive n_features"
        exponent = float(p["max_features"])
        if not 0 <= exponent <= 1:
            return None, f"max_features exponent={exponent!r} is not representable"
        p["max_features"] = n_features ** exponent / n_features
        _note(notes, "projected: HPOBench max_features exponent adapted using raw n_features")

    # Encode native historical values before conditional fields are deactivated.
    space_names = {hp.name for hp in cs.get_hyperparameters()}
    for parameter in ("max_depth", "max_leaf_nodes", "max_features", "gamma",
                      "batch_size", "n_iter_no_change"):
        mode_key = parameter + "_mode"
        if mode_key not in space_names or parameter not in p:
            continue
        value = p[parameter]
        if value is None or isinstance(value, str):
            mode = "None" if value is None else value
            if not cs[mode_key].is_legal(mode):
                return None, f"{parameter}={value!r} is not representable"
            _assign(p, mode_key, mode)
            p.pop(parameter)
        elif mode_key not in p:
            if parameter == "max_features" and isinstance(value, int):
                if not n_features or n_features <= 0 or not 1 <= value <= n_features:
                    return None, "integer max_features requires compatible positive n_features"
                p[parameter] = value / n_features
                _note(notes, "projected: integer max_features adapted using raw n_features")
            p[mode_key] = "fraction" if parameter == "max_features" else "value"
    if algorithm == "mlp":
        if "hidden_layer_sizes" in p:
            sizes = p.pop("hidden_layer_sizes")
            if isinstance(sizes, int):
                sizes = (sizes,)
            if not isinstance(sizes, (tuple, list)) or not sizes or len(set(sizes)) != 1:
                return None, "non-uniform hidden_layer_sizes cannot be represented"
            _assign(p, "hidden_layer_depth", len(sizes))
            _assign(p, "num_nodes_per_layer", sizes[0])
            _note(notes, "uniform hidden_layer_sizes adapted to depth/nodes")
        if "early_stopping" in p:
            value = p["early_stopping"]
            if isinstance(value, bool):
                p["early_stopping"] = "valid" if value else "train"
                _note(notes, "semantics_unverified: MLP boolean early_stopping mapped to valid/train; training behavior not verified")
            elif value not in {"valid", "train"}:
                return None, f"early_stopping={value!r} is not representable"
        if (source in {"hpobench", "hpo_bench"}
                and p.get("alpha") == float(np.float32(1e-8))):
            p["alpha"] = 1e-8
            _note(notes, "restored HPOBench MLP alpha float32 boundary rounding to 1e-8")
    if algorithm == "adaboost" and p.get("algorithm") == "SAMME.R":
        # 目标空间只保留 sklearn 新版支持的 SAMME；SAMME.R 的预测语义
        # 不能逐字复现，因此标记为语义未验证的投影。
        p["algorithm"] = "SAMME"
        _note(notes, "semantics_unverified: AdaBoost SAMME.R mapped to target SAMME; training semantics not verified")
    if algorithm == "libsvm_svc" and p.get("max_iter") == -1:
        # 历史配置用 -1 表示“不设上限”；目标空间要求整数区间，
        # 投影到共享空间上界 10000。
        p["max_iter"] = 10000
        _note(notes, "projected: libsvm max_iter=-1 (unbounded) capped to target upper bound 10000")
    if algorithm == "lda" and "shrinkage" in p:
        value = p.pop("shrinkage")
        if value is None or value == "None":
            p["shrinkage"] = "None"
        elif value in ("auto", "manual"):
            p["shrinkage"] = value
        elif isinstance(value, (int, float)) and 0 <= value <= 1:
            p["shrinkage"] = "manual"
            _assign(p, "shrinkage_factor", float(value))
        else:
            return None, f"shrinkage={value!r} is not representable"
    return p, None


def adapt_configuration(algorithm, params, source="", n_features=None, task_type=None,
                        allow_cross_task=False):
    """Return ``(config_params_or_None, notes)`` in the shared target search space.

    ``task_type`` is ``classification``, ``regression``, or ``None`` (legacy
    unfiltered space). A non-None configuration is only a valid representation,
    not certification of historical semantics or CQ reproduction. Check it
    before calling :func:`adaptation_status`.

    ``allow_cross_task`` permits records whose historical task differs from the
    target task. Task-specific categorical values (``loss``, ``criterion``) are
    translated when the target space names the same field; other task-specific
    fields are dropped by the ordinary target-space projection. The result is
    still validated against the target space, so an unmappable value fails.

    Notes identify active defaults, projections, unverified semantics and
    explicit values removed by target conditions. No general clipping is
    performed.
    """
    canonical = canonical_algorithm(algorithm, source)
    source = source.lower().replace("-", "_")
    notes = []
    if not isinstance(params, dict):
        return None, ["historical parameters are not a mapping"]
    source_task = _SOURCE_TASKS.get(algorithm)
    cross_task = (allow_cross_task and task_type in {"classification", "regression"}
                  and source_task is not None and source_task != task_type)
    if (task_type in {"classification", "regression"} and source_task is not None
            and source_task != task_type and not allow_cross_task):
        return None, [f"source task mismatch: {algorithm!r} is {source_task}, target is {task_type}"]
    cs = _space(canonical, task_type)
    if cs is None:
        return None, [f"algorithm {canonical!r} has no target subspace for task {task_type!r}"]
    hyperparameters = {hp.name: hp for hp in cs.get_hyperparameters()}
    mapped = {}
    try:
        for key, raw in params.items():
            key = str(key)
            if key.lower() in _IGNORE:
                _note(notes, f"ignored non-model field {key}")
                continue
            if key.lower() in _UNVERIFIED:
                _note(notes, f"semantics_unverified: omitted historical field {key}={raw!r}")
                continue
            if key.startswith("__"):
                _note(notes, f"projected: omitted_for_target_space: {key}={raw!r}")
                continue
            if "__" in key:
                namespaces = key.split("__")[:-1]
                if (canonical_algorithm(namespaces[0], source) != canonical
                        or any(part.lower() in _UNVERIFIED | {"module", "optimizer"}
                               for part in namespaces)):
                    _note(notes, f"semantics_unverified: historical namespace {key}")
            if canonical == "mlp" and key.rsplit("__", 1)[-1] in {"max_epochs", "depth", "width", "lr"}:
                _note(notes, f"semantics_unverified: historical MLP field {key}; source training semantics not verified")
            if key in _SYNONYMS and key not in {"depth", "width", "lr"}:
                key = _SYNONYMS[key]
            else:
                key = key.split("__", 1)[-1]
                if canonical == "mlp":
                    key = _SYNONYMS.get(key, key)
            if key.lower() in _IGNORE:
                _note(notes, f"ignored non-model field {key}")
                continue
            if canonical == "lightgbm":
                key = {"feature_fraction": "colsample_bytree",
                       "min_data_in_leaf": "min_child_samples"}.get(key, key)
            value = _normalize(raw, hyperparameters.get(key))
            if key == "loss":
                if canonical == "gradient_boosting" and task_type == "classification" and value == "deviance":
                    value = "log_loss"
                    _note(notes, "classification GB loss deviance renamed to log_loss")
                elif canonical == "sgd" and task_type in {None, "classification"} and value == "log":
                    value = "log_loss"
                    _note(notes, "classification SGD loss log renamed to log_loss")
            if cross_task and key in _CROSS_TASK_VALUE_MAP:
                replacement = _CROSS_TASK_VALUE_MAP[key].get(task_type, {}).get(str(value))
                if replacement is not None:
                    _note(notes, f"cross_task: {key}={value!r} ({source_task}) mapped to "
                                 f"{replacement!r} ({task_type})")
                    value = replacement
            if source == "tabrepo" and key == "penalty" and value in ("L1", "L2"):
                value = value.lower()
                _note(notes, "TabRepo penalty L1/L2 normalized to l1/l2")
            _assign(mapped, key, value)
        mapped, failure = _map_special(canonical, mapped, n_features, notes, cs, source)
        if mapped is None:
            return None, notes + [failure]
    except (TypeError, ValueError, OverflowError) as exc:
        return None, notes + [f"configuration adaptation failed: {exc}"]
    for key in list(mapped):
        if key not in hyperparameters:
            value = mapped.pop(key)
            _note(notes, f"projected: omitted_for_target_space: {key}={value!r}")
        else:
            mapped[key] = _normalize(mapped[key], hyperparameters[key])
    values = {name: hp.default_value for name, hp in hyperparameters.items()}
    values.update(mapped)
    try:
        for key, value in mapped.items():
            hp = hyperparameters[key]
            # Enforce literal bounds even if a ConfigSpace version tolerates
            # near-boundary floats. Only the source-specific repair above applies.
            outside_bounds = (isinstance(value, (int, float))
                              and hasattr(hp, "lower") and hasattr(hp, "upper")
                              and not hp.lower <= value <= hp.upper)
            if outside_bounds or not hp.is_legal(value):
                return None, notes + [f"{key}={value!r} is outside target limits"]
        values = deactivate_inactive_hyperparameters(values, cs)
        validate_configuration(values)
    except Exception as exc:
        return None, notes + [f"configuration is not valid in target space: {exc}"]
    config = {name: values[name] for name in values}
    # ConfigSpace 1.2 的 ``Configuration`` 以归一化向量存值，构造
    # （``deactivate_inactive_hyperparameters``）会把浮点值截到约 1e-13 的
    # 归一化精度：实测 mlp__alpha 7.74263710923151e-08 → 7.74264e-08、
    # mlp__learning_rate_init 0.0016681005945429206 → 0.0016681005945。
    # 对 MLP 这类对初值/早停敏感的学习器，这点差别足以让同一知识库配置
    # 的验证分数偏移 0.4 个百分点（dry-bean mlp: 0.0598 vs 0.0639），
    # 从而破坏“同一队列配置逐条可复现”的前提。这里把适配得到的精确值
    # 覆盖回去；仍在 ConfigSpace 目标空间内（上面已逐项 is_legal 检查）。
    for key, value in mapped.items():
        if key not in config:
            continue
        hyperparameter = hyperparameters.get(key)
        if (isinstance(value, float) and not isinstance(value, bool)
                and hasattr(hyperparameter, "lower") and hasattr(hyperparameter, "upper")):
            value = min(max(value, float(hyperparameter.lower)),
                        float(hyperparameter.upper))
            if isinstance(hyperparameter, IntegerHyperparameter):
                value = int(round(value))
        config[key] = value
    for key, value in mapped.items():
        if key not in config:
            _note(notes, f"projected: conditionally inactive model value {key}={value!r}; removed by target conditions")
    for key in config:
        if key not in mapped:
            _note(notes, f"default_filled: missing model value {key}; target default transferred")
    return config, notes
