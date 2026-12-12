"""CASH-CRS：原始两阶段多视图检索 + 仅依赖 core 的配置适配。

方法
----
第一阶段按数据集相似度对知识库排序；第二阶段按 ``config_quality`` 构造
足够宽的候选池，再逐条适配到共享的 ``ConfigurationSpace``。只有**成功入队**
的配置才计入每来源 ``n_push`` 与 canonical 家族 ``algorithm_n_push`` 上限；
适配失败会继续检查后续排名，直到队列达到 ``top_k_config`` 或候选池耗尽。
这样统一 runner 能像 RS / BO / AMG / AC / LLM-CASH 一样评估其队列。

第一阶段支持两种相似度计算方式（``retrieval.similarity_mode``）：

``multi_view``（默认）
    原始多视图指数衰减相似度：六个视图分别计算欧氏距离，再按视图权重
    加权求和。相似度越大越相似。
``weighted_linear_diff``
    旧版加权线性差分：``composite = intercept +
    Σ coefficient_f · |kb_f - target_f|``。composite 越小越相似；为了接入
    统一的“相似度降序”接口，内部返回 ``-composite``。系数来自单配置文件
    （``retrieval.similarity_coeff_path``），可由
    ``experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py``
    从多结果文件中拆分得到。

依赖边界
--------
本方法只引用 ``baselines.core``（类型、模型注册表、搜索空间子空间、历史配置
适配层）以及 ask/tell 协议必需的 ``baselines.hpo.base.HPO``。它**不**引用
``baselines.Utils``、``baselines.hpo.ac_repro``、``DATA/Storage`` 或
``experiences``。读取知识库（SQLite/pickle）与元特征 JSON 文件属于数据访问，
不属于代码复用。

目标元特征可通过项目的 ``MetaFeatures.extractor`` 在运行时实时抽取（这是
用户批准的显式例外）。抽取出的原始值会用知识库构建时相同的固定
SymLog + IQR + MinMax 参数映射到知识库尺度。

第二阶段
--------
:meth:`CASHCRS._second_stage_optimize` 是尚未实现的检索后配置优化所保留的
显式空操作占位。它原样返回 CRS 排序后的候选；审计 JSON 会记录
``second_stage_config_optimization.status == "not_implemented"``。

协议说明
--------
* 目标元特征的解析顺序为：调用方注入的 ``target_features`` → 归一化缓存 →
  实时抽取。实时抽取默认使用原始**训练集**划分（当 runner 提供
  ``raw_training_data`` 时），并用 ``Normalization_Stats_iqr.json`` 归一化；
  缓存条目仍然是**全数据集**元特征。诊断信息会记录实际使用的来源。
* ``meta_feature_source`` 控制解析路径：``auto``（默认）、``cache``
  （从不抽取）或 ``extract``（总是抽取）。
* 默认/随机补充实验属于对照，不是 CRS 推荐，因此被刻意排除
  （``baseline_configs_added=0``），使方法队列与其他基线的“仅方法队列”
  协议保持一致。
* 配置适配不会改变已入队配置之间的历史排序；但无法表示的配置会被跳过，
  并继续检查后续排名，直到队列达到 ``top_k_config`` 或候选池耗尽。也就是说，
  ``top_k_config`` 表示**可执行推荐数**，而不是“适配前截断的候选数”。
* ``n_push`` / ``algorithm_n_push`` 只统计**成功入队**的配置，适配失败不会
  占用来源或算法家族名额；``algorithm_n_push`` 按 canonical 算法家族计数，
  不再按原始别名字符串（``XGBoost`` / ``XGBClassifier`` / ``xgboost`` 视为
  同一家族）。
* 算法资格复现原始知识库的别名语义（包括被折叠进 MLP 家族的外部神经/
  表格模型名）。core 适配层不会为这些名字悄悄替换成另一个模型；已知任务
  不匹配的别名（如回归目标上的 ``XGBClassifier``）会在排序前被过滤，避免
  浪费候选名额。
* pickle 索引必须是可信的本地文件（pickle 反序列化可以执行代码）。
"""
from __future__ import annotations

import io
import json
import math
import os
import pickle
import re
import sqlite3
import sys
import time
import warnings
from array import array
from collections import Counter, OrderedDict
from collections.abc import Mapping
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Optional

import numpy as np
from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.core.historical_config import (
    adapt_configuration,
    adaptation_status,
    canonical_algorithm,
    source_task,
    validate_configuration,
)
from baselines.core.models import get_all_model_names, get_model_threads
from baselines.core.types import TrialInfo, TrialValue
from baselines.hpo.base import HPO

# 该文件位于 Methods/_shared/baselines/hpo/，向上 4 层才是项目根目录，
# 也就是 Config/、DATA/ 所在的位置（_shared 是整理后新增的一层）。
ROOT = Path(__file__).resolve().parents[4]

# 原 CRS 知识库 / Utils 注册表中出现的算法家族对应的 core 规范名。
# 这只是兼容性策略，不是第二份模型注册表：成员资格始终与
# ``baselines.core.models.get_all_model_names(task_type)`` 取交集，
# 因此可用性与模型行为由 core 定义，而不是靠复制的类表。
_ORIGINAL_KB_ALGORITHMS = frozenset({
    "random_forest", "extra_trees", "gradient_boosting", "hist_gradient_boosting",
    "decision_tree", "adaboost", "k_nearest_neighbors", "mlp",
    "libsvm_svc", "liblinear_svc", "gaussian_nb", "bernoulli_nb",
    "multinomial_nb", "lda", "qda", "sgd", "passive_aggressive",
    "linear_model", "xgboost", "lightgbm", "catboost",
    # 这两个族在原始 KB 中有记录，且 core 有真实实现；此前仅因原注册表
    # 未登记而被排除，现按“一切以 core 实现为主”的原则纳入资格集合。
    "ridge", "elastic_net",
})

# 原 Utils 注册表中 LinearSVC 没有对应的回归器。core 为 ``liblinear_svc``
# 定义了回归子空间，因此资格判定现在以 core 为准，而不是历史注册表；
# 只有真正仅支持分类的 core 家族仍被排除在回归目标之外。
_CLASSIFICATION_ONLY = frozenset({
    "gaussian_nb", "bernoulli_nb", "multinomial_nb", "lda", "qda",
})
# 反向：core 只为回归目标实现了 elastic_net，分类目标空间没有它。
_REGRESSION_ONLY = frozenset({"elastic_net"})

# “训练容量 = learning_rate × 树数”只对 Boosting 家族有定义；随机森林/
# 极端随机树的容量由树数量与深度决定，单独用 family_prior 给定先验。
_GBDT_FAMILIES = frozenset({
    "xgboost", "lightgbm", "catboost", "gradient_boosting", "hist_gradient_boosting",
})


def _positive_limit(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _task(task_type):
    if task_type not in ("classification", "regression"):
        raise ValueError("CASHCRS requires task_type='classification' or 'regression'")


def _views(feature_views, weights):
    if not isinstance(feature_views, Mapping):
        raise ValueError("feature_views must be an ordered mapping of YAML views")
    views = []
    for name, view in feature_views.items():
        if name == "feature_nums":
            continue
        if not isinstance(view, Mapping) or not isinstance(view.get("feature"), str):
            raise ValueError(f"Invalid feature view: {name}")
        names = [f.strip() for f in view["feature"].split(",")]
        if not names or not all(names):
            raise ValueError(f"Empty feature name in view: {name}")
        views.append(names)
    if isinstance(weights, (str, bytes, Mapping)):
        raise ValueError("weights must be a sequence of finite signed numbers")
    try:
        weights = list(weights)
    except TypeError as exc:
        raise ValueError("weights must be a sequence") from exc
    if not views or len(weights) != len(views):
        raise ValueError("One weight is required per feature view")
    weights = [float(w) for w in weights]
    if not all(math.isfinite(w) for w in weights):
        raise ValueError("weights must be finite; negative weights are supported")
    return views, weights


def _symlog(value):
    """2.6.FeatureJsonNormalize.py 使用的对称对数压缩。"""
    return math.copysign(math.log1p(abs(value)), value)


def _prepare_extraction_frames(X, y):
    """复现知识库构建脚本 ``clean_dataset`` 的预处理。

    数值列用均值填充；object/类别列用众数填充并做标签编码；字符串目标
    也做标签编码。必须与离线构建保持完全一致，实时抽取的特征才与缓存
    特征具有相同含义。
    """
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder

    # runner 通常传入 DataFrame，但测试和调用方也可能传数组；
    # 抽取器在两种情况下都会把列当作具名特征处理。
    if not hasattr(X, "columns"):
        X = pd.DataFrame(np.asarray(X))
    if not hasattr(y, "isnull"):
        y = pd.Series(np.asarray(y))

    X = X.copy()
    y = y.copy()
    X = X.dropna(axis=1, how="all")
    for column in X.columns:
        dtype = X[column].dtype
        if (pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)):
            mode = X[column].mode()
            X[column] = X[column].fillna(mode.iloc[0] if not mode.empty else "Unknown")
            X[column] = LabelEncoder().fit_transform(X[column].astype(str))
        else:
            mean = X[column].mean()
            X[column] = X[column].fillna(mean if not pd.isna(mean) else 0)
    if y.isnull().any():
        dtype = y.dtype
        if (pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)):
            mode = y.mode()
            y = y.fillna(mode.iloc[0] if not mode.empty else "Unknown")
        else:
            mean = y.mean()
            y = y.fillna(mean if not pd.isna(mean) else 0)
    if (pd.api.types.is_object_dtype(y.dtype)
            or pd.api.types.is_string_dtype(y.dtype)
            or isinstance(y.dtype, pd.CategoricalDtype)):
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    return X, y


def _extract_meta_features(X, y, task_type, seed=42):
    """运行一次项目抽取器，返回其 168 个原始特征。

    抽取器在若干位置会消耗全局 NumPy 随机数状态，因此调用方先设置种子，
    结束后恢复原状态，避免扰动优化器。
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    # extractor.py 在导入时会调用 warnings.filterwarnings("ignore")；
    # 这里恢复调用方的过滤器，避免一次抽取把整个优化器运行的警告都静音。
    saved_filters = warnings.filters[:]
    try:
        from MetaFeatures import extractor as extractor_module
        from MetaFeatures.extractor import MetaFeatureExtractor
    except ImportError as exc:  # pragma: no cover - depends on project layout
        raise ImportError(
            "Real-time meta-feature extraction requires MetaFeatures.extractor. "
            "Run from the repository root or add it to PYTHONPATH."
        ) from exc
    finally:
        warnings.filters[:] = saved_filters
    if not getattr(extractor_module, "PYMFE_AVAILABLE", True):
        warnings.warn(
            "pymfe is not installed, so 34 of 168 meta-features will be zero and "
            "retrieval quality will degrade. Install pymfe==0.4.3.",
            RuntimeWarning, stacklevel=2,
        )
    X, y = _prepare_extraction_frames(X, y)
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            # 抽取器内部的 KNN / 最近邻估计器使用与其他方法相同的线程预算，
            # 保证六种方法（含 CASH-CRS 的检索阶段）遵循同一 CASH_MODEL_THREADS
            # 口径，而不是独占 CPU。
            payload, _ = MetaFeatureExtractor(
                enable_implicit=False, n_jobs=get_model_threads()
            ).run(X, y, task_type=1 if task_type == "classification" else 0)
    finally:
        np.random.set_state(state)
    features = payload.get("meta_features") if isinstance(payload, Mapping) else None
    if not isinstance(features, Mapping) or not features:
        raise RuntimeError("Meta-feature extractor returned no features")
    cleaned = {}
    for key, value in features.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 0.0
        cleaned[str(key)] = number if math.isfinite(number) else 0.0
    return cleaned


def _normalize_meta_features(features, stats, clip_min=0.0, clip_max=1.0):
    """应用知识库固定的 SymLog + IQR + MinMax 映射。

    ``stats`` 中的值是 SymLog 空间里的 ``{lower, upper}`` 边界，与
    2.6.FeatureJsonNormalize.py 写出的格式完全一致。缺少某特征的统计量时，
    使用与离线流程相同的截断 SymLog 回退。
    """
    if not isinstance(stats, Mapping) or not stats:
        raise ValueError("Normalization statistics must be a nonempty mapping")
    if clip_max <= clip_min:
        raise ValueError("clip_max must exceed clip_min")

    def _map(name, value):
        spec = stats.get(name)
        compressed = _symlog(float(value))
        if not isinstance(spec, Mapping) or "lower" not in spec or "upper" not in spec:
            return max(clip_min, min(clip_max, compressed))
        lower, upper = float(spec["lower"]), float(spec["upper"])
        if upper <= lower:
            return (clip_min + clip_max) / 2.0
        return max(clip_min, min(clip_max, (compressed - lower) / (upper - lower)))

    normalized = {name: _map(name, value) for name, value in features.items()}
    # 抽取器只返回部分特征时，缺失项按原始值 0 处理，与下游在目标特征
    # 缺失时采用的零填充保持一致。
    for name in stats:
        normalized.setdefault(name, _map(name, 0.0))
    return normalized


def _safe_float(value):
    if value is None:
        return 0.0
    if isinstance(value, float) and math.isnan(value):
        return 0.0
    return float(value)


def _distance(left, right, features):
    squared = 0.0
    for name in features:
        delta = _safe_float(left.get(name)) - _safe_float(right.get(name))
        squared += delta * delta
    return math.sqrt(squared)


def get_dataset_series(file_name):
    """精确复现原始留一法的数据集系列归一化。"""
    name = str(file_name).replace(".csv", "")
    name = re.sub(r"_\d+$", "", name)
    while True:
        match = re.search(r"(?:[-_][A-Za-z]*\d+[A-Za-z]*|\d+)$", name)
        if not match:
            break
        name = name[:match.start()]
    return name


def compute_sim(target_features, dataset_features, feature_views, weights,
                excluded_names=None, excluded_series=None, decay=0.1):
    """返回原始格式的 (dataset, similarity, {}) 元组，并保持平局稳定。

    Dmax 在排除任何数据集之前基于整个知识库计算。缺失/NaN 值独立置零；
    Dmax 为零时取 1.0。``decay`` 默认 0.1，与原始实现完全一致；
    可通过 CASH-CRS 配置 ``retrieval.similarity_decay`` 覆盖。
    """
    if not isinstance(target_features, Mapping) or not isinstance(dataset_features, Mapping):
        raise ValueError("Target and dataset features must be mappings")
    if (isinstance(decay, bool) or not isinstance(decay, (int, float))
            or not math.isfinite(float(decay)) or float(decay) <= 0):
        raise ValueError("decay must be a positive finite number")
    views, weights = _views(feature_views, weights)
    all_features = list(dataset_features.values())
    maxima = []
    for features in views:
        maximum = 0.0
        for i in range(len(all_features)):
            for j in range(i + 1, len(all_features)):
                distance = _distance(all_features[i], all_features[j], features)
                if distance > maximum:
                    maximum = distance
        maxima.append(maximum if maximum > 0 else 1.0)
    result = []
    for name, features in dataset_features.items():
        if excluded_names and name in excluded_names:
            continue
        if excluded_series and get_dataset_series(name) in excluded_series:
            continue
        similarity = 0.0
        for view, weight, maximum in zip(views, weights, maxima):
            similarity += weight * math.exp(
                -_distance(target_features, features, view) / (float(decay) * maximum)
            )
        result.append((name, similarity, {}))
    result.sort(key=lambda item: item[1], reverse=True)
    return result


_WEIGHT_COEFF_ROOT_KEY = "model_weight_coeff"
_SIMILARITY_MODES = ("multi_view", "weighted_linear_diff")


def _finite_float(value, *, context):
    """把配置中的数值转成有限浮点数；布尔值不算数值。"""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{context} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{context} must be a finite number")
    return number


def _display_path(path):
    """审计文件中的路径优先使用相对项目根目录的形式，便于迁移。"""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except (ValueError, OSError):
        return str(path)


def load_weight_coefficient_config(path):
    """读取拆分后的单配置权重系数文件。

    ``decompose_weight_configs.py`` 生成的格式为::

        {"model_weight_coeff": {
            "name": "...", "type": "linear_weighted_sum",
            "intercept": -0.12, "coefficients": {"diff_nr_attr": 0.7, ...}
        }}

    ``coefficients`` 的键会去掉 ``diff_`` 前缀；缺失特征在下游按 0.0
    处理，与旧版 ``compute_sim1`` 一致。多结果原始文件（顶层含多个键）
    会被拒绝，必须先用拆分脚本拆开，避免静默选错模型。
    """
    path = _path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Weight coefficient file does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as stream:
            raw = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Weight coefficient file is not valid JSON: {path}") from exc
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Weight coefficient file must contain a nonempty JSON object")

    if _WEIGHT_COEFF_ROOT_KEY in raw:
        if len(raw) != 1:
            raise ValueError(
                "Weight coefficient file contains multiple top-level entries; run "
                "experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py "
                f"first: {path}"
            )
        payload = raw[_WEIGHT_COEFF_ROOT_KEY]
    else:
        # 兼容“顶层直接是配置”的单结果格式。
        payload = raw
    if not isinstance(payload, Mapping):
        raise ValueError("model_weight_coeff must be a mapping")

    coefficient_type = payload.get("type", "linear_weighted_sum")
    if coefficient_type != "linear_weighted_sum":
        raise ValueError(
            f"Unsupported weight coefficient type {coefficient_type!r}; "
            "weighted_linear_diff requires linear_weighted_sum. Run "
            "decompose_weight_configs.py to flatten view_stacking configurations."
        )

    raw_coefficients = payload.get("coefficients")
    if not isinstance(raw_coefficients, Mapping) or not raw_coefficients:
        raise ValueError("model_weight_coeff.coefficients must be a nonempty mapping")
    coefficients = {}
    for key, value in raw_coefficients.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Coefficient names must be nonempty strings")
        feature = key[5:] if key.startswith("diff_") else key
        if not feature:
            raise ValueError(f"Invalid coefficient name: {key!r}")
        number = _finite_float(value, context=f"coefficient {key!r}")
        if feature in coefficients and not math.isclose(
                coefficients[feature], number, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Conflicting coefficients for feature {feature!r}")
        coefficients[feature] = number

    return {
        "name": str(payload.get("name") or path.stem),
        "coefficients": coefficients,
        "intercept": _finite_float(payload.get("intercept", 0.0), context="intercept"),
        # 只保留可读元数据；coefficients 单独返回，避免重复写入审计。
        "metadata": {str(key): value for key, value in payload.items()
                     if key != "coefficients"},
        "path": _display_path(path),
    }


def compute_sim_weighted(target_features, dataset_features, coefficients,
                         intercept=0.0, excluded_names=None, excluded_series=None):
    """旧版加权线性差分相似度，返回与 :func:`compute_sim` 相同的三元组。

    ``composite = intercept + Σ coefficient_f · |kb_f - target_f|``。
    原实现按 composite **升序**排序（越小越相似）；这里返回
    ``-composite`` 并按降序排序，保持与多视图模式相同的“越大越靠前”
    接口，排序结果与原实现逐位一致（Python 排序稳定，平局顺序不变）。
    缺失/NaN 特征按 0.0 处理，与旧版 ``compute_sim1`` 完全一致。
    """
    if not isinstance(target_features, Mapping) or not isinstance(dataset_features, Mapping):
        raise ValueError("Target and dataset features must be mappings")
    if not isinstance(coefficients, Mapping) or not coefficients:
        raise ValueError("coefficients must be a nonempty mapping")
    intercept = _finite_float(intercept, context="intercept")
    cleaned = {}
    for feature, value in coefficients.items():
        if not isinstance(feature, str) or not feature:
            raise ValueError("Coefficient names must be nonempty strings")
        cleaned[feature] = _finite_float(value, context=f"coefficient {feature!r}")

    result = []
    for name, features in dataset_features.items():
        if excluded_names and name in excluded_names:
            continue
        if excluded_series and get_dataset_series(name) in excluded_series:
            continue
        composite = intercept
        for feature, coefficient in cleaned.items():
            delta = (_safe_float(features.get(feature))
                     - _safe_float(target_features.get(feature)))
            composite += coefficient * abs(delta)
        result.append((name, -composite, {}))
    result.sort(key=lambda item: item[1], reverse=True)
    return result


def _attach_cached_features(dataset_features, cache, features_to_attach, *, cache_path):
    """用归一化缓存补齐 KB 索引缺失的系数特征。

    当前 ``kb_index.pkl`` 只有 167 维元特征，而权重系数是 168 维（多一个
    ``task_type``）。归一化缓存与 KB 特征同尺度，可以安全补入。若
    ``task_type`` 缺失或取值不在 {0.0, 0.5} 内则直接报错，避免在分类/
    回归任务上静默使用错误特征。其他缺失特征按旧版语义保持缺失（下游
    按 0.0 计算），并写入诊断。
    """
    if not isinstance(cache, Mapping):
        raise ValueError("Normalized metadata cache must map dataset names to features")
    requested = list(features_to_attach)
    enriched = {}
    attached_counts = {feature: 0 for feature in requested}
    unavailable = {feature: [] for feature in requested}
    invalid_task_types = []
    for name, features in dataset_features.items():
        entry = cache.get(name)
        entry = entry if isinstance(entry, Mapping) else {}
        additions = {}
        for feature in requested:
            value = entry.get(feature)
            if value is None:
                unavailable[feature].append(name)
                continue
            number = _safe_float(value)
            if feature == "task_type" and not any(
                    math.isclose(number, allowed, rel_tol=0.0, abs_tol=1e-9)
                    for allowed in (0.0, 0.5)):
                invalid_task_types.append((name, number))
                continue
            additions[feature] = number
            attached_counts[feature] += 1
        enriched[name] = dict(features, **additions) if additions else features

    if invalid_task_types:
        examples = ", ".join(f"{name}={value:g}" for name, value in invalid_task_types[:5])
        raise ValueError(
            "Normalized cache task_type must be 0.0 (regression) or 0.5 "
            f"(classification); invalid entries: {examples}"
        )
    if "task_type" in requested and unavailable["task_type"]:
        names = unavailable["task_type"]
        examples = ", ".join(names[:5])
        raise ValueError(
            f"Normalized cache lacks task_type for {len(names)} KB datasets "
            f"(examples: {examples}); weighted_linear_diff requires it"
        )

    diagnostics = {
        "feature_enrichment": {
            "requested_features": requested,
            "cache_path": _display_path(cache_path),
            "attached_counts": attached_counts,
            "unavailable_counts": {feature: len(names)
                                   for feature, names in unavailable.items()},
        }
    }
    return enriched, diagnostics


def _compatible_algos(algo_types_list, task_type, allow_cross_task=False):
    """按 core 模型解析任务兼容性语义。

    资格由 :func:`baselines.core.models.get_all_model_names` 与知识库中
    确有历史记录的家族取交集决定。``ridge`` 和 ``elastic_net`` 现在被纳入，
    因为 core 实现了它们；原始字符串 ``liblinear_svc`` 也像其他算法名一样
    通过 core 适配层解析。七个外部神经/表格模型已完全不在知识库中，因此
    既不需要、也不允许把它们兼容别名到 MLP。

    ``allow_cross_task=True`` 时，另一任务的家族也进入资格集合（两个任务
    取并集），但只在目标任务确有对应子空间时保留：分类专属的 NB/LDA/QDA
    与回归专属的 elastic_net 仍被排除。已知任务不匹配的原始别名（例如回归
    目标上的 ``XGBClassifier``）在默认模式下提前排除；开启跨任务后不再按
    来源任务过滤，由 ``adapt_configuration(allow_cross_task=True)`` 做值级
    映射与最终合法性校验。
    """
    _task(task_type)
    supported = _ORIGINAL_KB_ALGORITHMS & set(get_all_model_names(task_type))
    if allow_cross_task:
        other_task = "regression" if task_type == "classification" else "classification"
        supported |= _ORIGINAL_KB_ALGORITHMS & set(get_all_model_names(other_task))
    if task_type == "regression":
        supported -= _CLASSIFICATION_ONLY
    else:
        supported -= _REGRESSION_ONLY
    compatible = set()
    for idx, algorithm in enumerate(algo_types_list):
        if not isinstance(algorithm, str):
            continue
        historical_task = source_task(algorithm)
        if (not allow_cross_task and historical_task is not None
                and historical_task != task_type):
            continue
        canonical = canonical_algorithm(algorithm)
        if canonical in supported:
            compatible.add(idx)
    return compatible


def select_candidates(dataset_sim_list, records_by_ds, algo_types_list, task_type,
                      top_k_sim, top_k_config, n_push):
    """原始 Phase 2 选择器：返回七元组，尚未做任何适配/过滤。

    这是为了与旧 ``2_crs_recommend.py`` 逐语句对齐而保留的纯检索函数：
    ``n_push`` 在**排序后立刻**限制单个源数据集入选数，``top_k_config`` 也在
    **适配前**截断。它不感知适配失败，因此不能用来保证队列长度。

    运行时队列使用 :func:`build_candidate_pool` + :meth:`CASHCRS._ensure_ready`
    中的适配后上限与回填逻辑；``algorithm_n_push`` 也在那里按 canonical
    算法家族计数。此函数不提供 ``algorithm_n_push``，以免两套语义混淆。
    """
    top_k_sim = _positive_limit("top_k_sim", top_k_sim)
    top_k_config = _positive_limit("top_k_config", top_k_config)
    n_push = _positive_limit("n_push", n_push)
    compatible = _compatible_algos(algo_types_list, task_type)
    candidates = []
    for ds_name, similarity, _ in dataset_sim_list[:top_k_sim]:
        records = records_by_ds.get(ds_name)
        if not records:
            continue
        qualities = np.asarray(records["config_qualities"], dtype=np.float32)
        ranks = np.asarray(records["ranks"], dtype=np.float32)
        algorithms = np.asarray(records["algos"], dtype=np.int8)
        indices = np.where(np.isin(algorithms, list(compatible)))[0]
        indices = indices[qualities[indices] > 0]
        if not len(indices):
            continue
        eligible = qualities[indices]
        local = (np.arange(len(indices)) if len(indices) <= n_push else
                 np.argpartition(-eligible, n_push - 1)[:n_push])
        for position in local:
            idx = int(indices[position])
            quality = float(qualities[idx])
            candidates.append((quality, records["ids"][idx], ds_name, similarity,
                               int(algorithms[idx]), quality, float(ranks[idx])))
    candidates.sort(key=lambda item: -item[0])
    final = []
    source_count = {}
    for candidate in candidates:
        if len(final) >= top_k_config:
            break
        source = candidate[2]
        count = source_count.get(source, 0)
        if count >= n_push:
            continue
        source_count[source] = count + 1
        final.append(candidate)
    return final


def build_candidate_pool(dataset_sim_list, records_by_ds, algo_types_list, task_type,
                         top_k_sim, per_source_limit, allow_cross_task=False,
                         quality_field="config_quality", per_source_family_limit=None):
    """构造适配前的候选池，供运行时队列回填使用。

    与 :func:`select_candidates` 的关键区别：

    * 每个源数据集最多取 ``per_source_limit`` 条正质量记录，而不是最终
      ``n_push`` 条；多出来的名次用于在适配失败时回填。
    * 不在这里施加 ``top_k_config``、``n_push`` 或 ``algorithm_n_push``。
      这些上限由 :meth:`CASHCRS._ensure_ready` 在**适配成功之后**施加，
      因此失败记录不会占用来源/算法家族名额。
    * 返回的池按第一阶段质量（``quality_field``）全局降序；同一质量时
      保持知识库顺序。

    ``per_source_family_limit`` 开启“按家族取样”：每个源数据集对每个
    canonical 家族各取最好的若干条。这样候选池不会因为某个家族在源数据集
    上恰好排名靠前而挤掉其他家族，融合排序才有真正的家族多样性可选。
    开启后 ``per_source_limit`` 只在显式给出时作为总量上限生效。

    ``quality_field`` 可选 ``config_quality``（旧行为，等于 NPS - 难度）
    或 ``nps``（源数据集内的归一化表现分，跨数据集可比，不含难度偏置）。
    """
    top_k_sim = _positive_limit("top_k_sim", top_k_sim)
    if per_source_limit is not None:
        per_source_limit = _positive_limit("per_source_limit", per_source_limit)
    if per_source_family_limit is not None:
        per_source_family_limit = _positive_limit("per_source_family_limit",
                                                   per_source_family_limit)
    if quality_field not in {"config_quality", "nps"}:
        raise ValueError("quality_field must be 'config_quality' or 'nps'")
    if per_source_limit is None and per_source_family_limit is None:
        raise ValueError("one of per_source_limit / per_source_family_limit is required")
    compatible = _compatible_algos(algo_types_list, task_type,
                                   allow_cross_task=allow_cross_task)
    pool = []
    for ds_name, similarity, _ in dataset_sim_list[:top_k_sim]:
        records = records_by_ds.get(ds_name)
        if not records:
            continue
        qualities = np.asarray(records["config_qualities"], dtype=np.float32)
        ranks = np.asarray(records["ranks"], dtype=np.float32)
        selection = np.asarray(
            records["norms"] if quality_field == "nps" else records["config_qualities"],
            dtype=np.float32,
        )
        algorithms = np.asarray(records["algos"], dtype=np.int8)
        indices = np.where(np.isin(algorithms, list(compatible)))[0]
        indices = indices[selection[indices] > 0]
        if not len(indices):
            continue
        if per_source_family_limit is not None:
            by_family = {}
            for position, idx in enumerate(indices):
                family = canonical_algorithm(algo_types_list[int(algorithms[idx])])
                by_family.setdefault(family, []).append((float(selection[idx]), position, int(idx)))
            chosen = []
            for items in by_family.values():
                items.sort(key=lambda item: (-item[0], item[1]))
                chosen.extend(item[2] for item in items[:per_source_family_limit])
            if per_source_limit is not None and len(chosen) > per_source_limit:
                chosen.sort(key=lambda idx: -selection[idx])
                chosen = chosen[:per_source_limit]
            selected_indices = np.asarray(sorted(chosen), dtype=np.int64)
        else:
            eligible = selection[indices]
            if len(indices) > per_source_limit:
                # stable 排序保证同质量记录仍按知识库原始顺序进入队列。
                local = np.argsort(-eligible, kind="stable")[:per_source_limit]
            else:
                local = np.arange(len(indices))
            selected_indices = indices[local]
        for idx in selected_indices:
            idx = int(idx)
            pool.append((float(selection[idx]), records["ids"][idx], ds_name, similarity,
                         int(algorithms[idx]), float(qualities[idx]), float(ranks[idx])))
    pool.sort(key=lambda item: -item[0])
    return pool


def _config_capacity(canonical, config):
    """Boosting 家族的“训练容量” = learning_rate × 树数。

    只对 :data:`_GBDT_FAMILIES` 有定义；其他家族返回 ``None``，由
    ``family_prior`` 或 0 分处理。该量用于修正跨数据集迁移时的一个稳定
    现象：在源数据集上排名靠前、但学习率/树数组合导致在目标数据集上
    明显欠训练的配置，迁移后同样欠训练。
    """
    if canonical not in _GBDT_FAMILIES or not isinstance(config, Mapping):
        return None
    learning_rate = config.get("learning_rate")
    trees = config.get("n_estimators", config.get("iterations"))
    try:
        value = float(learning_rate) * float(trees)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _capacity_component(capacity, floor, ceiling):
    """把容量映射到 [0, 1]：低于 floor 线性下降，区间内满分，超过上限后衰减。"""
    if capacity is None:
        return None
    if capacity <= 0:
        return 0.0
    if capacity < floor:
        return capacity / floor
    if capacity <= ceiling:
        return 1.0
    # 超出上限按数量级衰减到 0（capacity = ceiling * 10 时为 0）。
    return max(0.0, 1.0 - math.log10(capacity / ceiling))


def _apply_diversity_quota(candidates, details, families, slots, per_source=1):
    """把 ``families`` 中家族的若干候选提到队列最前面，作为“探索名额”。

    融合排序按容量/质量打分，分类任务上会把候选压成清一色的 GBDT 与随机
    森林；但部分目标数据集的最优解是 MLP、线性模型或近邻。这里在保持其余
    名额按融合分排序的前提下，为这些家族预留固定名额：按融合分从高到低
    挑选，同一来源最多 ``per_source`` 条，避免探索名额被单个源占满。

    适配失败的候选在 :meth:`CASHCRS._fusion_rank` 中已被剔除，因此这里
    只处理可执行配置；若之后在队列构建阶段仍被跳过，名额会自然回填给其余
    候选（只统计成功入队的配置）。
    """
    if not candidates or not slots or not families:
        return candidates
    family_set = {str(name) for name in families}
    # 按家族分组，家族内部保持融合分顺序（候选已按分排序）。
    by_family = {}
    for candidate in candidates:
        detail = details.get(candidate[1])
        if detail is None:
            continue
        family = detail.get("canonical_algorithm")
        if family in family_set:
            by_family.setdefault(family, []).append(candidate)
    if not by_family:
        return candidates
    # 家族顺序由其最佳候选的融合分决定，保证优先给“最强的探索家族”名额。
    order = sorted(by_family, key=lambda name: (
        -details[by_family[name][0][1]]["selection_score"],
        by_family[name][0][1]))
    # 轮转分配：先保证每个家族各 1 条，再回填第二轮，避免 MLP/近邻等
    # 高分家族把线性模型、SVM、AdaBoost 等家族的名额全部挤掉。
    picked, picked_ids, source_used = [], set(), {}
    cursor = {name: 0 for name in order}
    remaining = True
    while remaining and len(picked) < slots:
        remaining = False
        for name in order:
            if len(picked) >= slots:
                break
            items = by_family[name]
            while cursor[name] < len(items):
                candidate = items[cursor[name]]
                cursor[name] += 1
                remaining = True
                source = candidate[2]
                if source_used.get(source, 0) >= per_source:
                    continue
                source_used[source] = source_used.get(source, 0) + 1
                picked.append(candidate)
                picked_ids.add(candidate[1])
                details[candidate[1]]["diversity_slot"] = True
                break
    if not picked:
        return candidates
    rest = [candidate for candidate in candidates if candidate[1] not in picked_ids]
    return picked + rest


def _fusion_parameters(retrieval):
    """读取并校验融合排序参数；只在 ``selection_mode='fusion'`` 时调用。"""
    mode = retrieval.get("selection_mode", "quality")
    if mode not in {"quality", "fusion"}:
        raise ValueError("retrieval.selection_mode must be 'quality' or 'fusion'")
    weights = retrieval.get("fusion_weights") or {}
    if not isinstance(weights, Mapping):
        raise ValueError("retrieval.fusion_weights must be a mapping")
    allowed = {"quality", "rank", "similarity", "capacity"}
    unknown = set(weights) - allowed
    if unknown:
        raise ValueError(f"retrieval.fusion_weights has unknown keys: {sorted(unknown)}")
    weights = {key: float(value) for key, value in weights.items()}
    if not all(math.isfinite(value) and value >= 0 for value in weights.values()):
        raise ValueError("retrieval.fusion_weights must be non-negative finite numbers")
    if not weights:
        weights = {"quality": 0.25, "rank": 0.25, "similarity": 0.25, "capacity": 0.25}
    if not any(weights.values()):
        raise ValueError("retrieval.fusion_weights must contain a positive weight")

    floor = float(retrieval.get("capacity_floor", 1.0))
    ceiling = float(retrieval.get("capacity_ceiling", 200.0))
    if not (math.isfinite(floor) and math.isfinite(ceiling)) or floor < 0 or ceiling <= floor:
        raise ValueError("capacity_floor/ceiling must satisfy 0 <= floor < ceiling")

    family_prior = retrieval.get("family_prior") or {}
    if not isinstance(family_prior, Mapping):
        raise ValueError("retrieval.family_prior must be a mapping")
    family_prior = {str(key): float(value) for key, value in family_prior.items()}
    if not all(math.isfinite(value) for value in family_prior.values()):
        raise ValueError("retrieval.family_prior values must be finite")

    algorithm_bonus = retrieval.get("algorithm_bonus") or {}
    if not isinstance(algorithm_bonus, Mapping):
        raise ValueError("retrieval.algorithm_bonus must be a mapping")
    algorithm_bonus = {str(key): float(value) for key, value in algorithm_bonus.items()}
    if not all(math.isfinite(value) for value in algorithm_bonus.values()):
        raise ValueError("retrieval.algorithm_bonus values must be finite")

    diversity_families = retrieval.get("diversity_families") or []
    if not isinstance(diversity_families, (list, tuple)):
        raise ValueError("retrieval.diversity_families must be a list")
    diversity_families = [str(name) for name in diversity_families]
    diversity_slots = int(retrieval.get("diversity_slots", 0) or 0)
    if diversity_slots < 0:
        raise ValueError("retrieval.diversity_slots must be >= 0")
    diversity_per_source = int(retrieval.get("diversity_per_source", 1) or 1)
    if diversity_per_source < 1:
        raise ValueError("retrieval.diversity_per_source must be >= 1")

    return {
        "selection_mode": mode,
        "fusion_weights": weights,
        "capacity_floor": floor,
        "capacity_ceiling": ceiling,
        "family_prior": family_prior,
        "algorithm_bonus": algorithm_bonus,
        "diversity_families": diversity_families,
        "diversity_slots": diversity_slots,
        "diversity_per_source": diversity_per_source,
    }


def _resolve_env_vars(value):
    if isinstance(value, str):
        return re.sub(r'\$\{(\w+)\}', lambda match: os.environ.get(match.group(1), match.group(0)), value)
    if isinstance(value, dict):
        return {key: _resolve_env_vars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(item) for item in value]
    return value


def _path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _read_index(connection, db_path, index_path):
    if index_path is not None and index_path.is_file() and (
        not db_path.exists() or index_path.stat().st_mtime > db_path.stat().st_mtime
    ):
        with index_path.open("rb") as stream:
            index = pickle.load(stream)  # 仅限可信的本地原始格式快照。
        if not isinstance(index, tuple) or len(index) != 4:
            raise ValueError("KB index must contain the original four-element tuple")
        features, records, algorithms, total = index
        if not isinstance(features, Mapping) or not isinstance(records, Mapping) or not isinstance(algorithms, list):
            raise ValueError("Malformed KB index mappings/algorithm list")
        for rows in records.values():
            if not all(key in rows for key in ("ids", "norms", "ranks", "config_qualities", "algos")):
                raise ValueError("KB index lacks original score arrays; disable it to rescan")
            if any(len(rows[key]) != len(rows["ids"]) for key in ("norms", "ranks", "config_qualities", "algos")):
                raise ValueError("KB index contains unequal record-array lengths")
        return index, "trusted_pickle"
    features, records = OrderedDict(), OrderedDict()
    algorithms, algorithm_indices = [], {}
    cursor = connection.execute("SELECT key, value FROM kv_store")
    while True:
        batch = cursor.fetchmany(50000)
        if not batch:
            break
        for key, value in batch:
            try:
                record = json.loads(value)
            except json.JSONDecodeError:
                continue
            metadata = record.get("Dataset_Meta_Info", {})
            name = metadata.get("Name")
            if not name:
                continue
            if name not in features:
                explicit = metadata.get("Meta_Features", {}).get("Explicit", {})
                if not explicit:
                    continue
                features[name] = explicit
            performance = record.get("Performance_Outcomes", {})
            norm = float(performance.get("Normalized_Score", 0.0) or 0.0)
            rank = float(performance.get("Rank_Score", 0.0) or 0.0)
            quality = float(performance.get("Config_Quality", 0.0) or 0.0)
            algorithm = record.get("Algorithm_Configuration", {}).get("Algorithm", "")
            if algorithm not in algorithm_indices:
                if len(algorithms) >= 128:
                    raise ValueError("Original KB signed-byte schema supports at most 128 algorithms")
                algorithm_indices[algorithm] = len(algorithms)
                algorithms.append(algorithm)
            if name not in records:
                records[name] = {"ids": [], "norms": array("f"), "ranks": array("f"),
                                 "config_qualities": array("f"), "algos": array("b")}
            rows = records[name]
            rows["ids"].append(key)
            rows["norms"].append(norm)
            rows["ranks"].append(rank)
            rows["config_qualities"].append(quality)
            rows["algos"].append(algorithm_indices[algorithm])
    return (features, records, algorithms, sum(len(r["ids"]) for r in records.values())), "sqlite_scan"


def _json_safe(value):
    """仅用于审计的转换：非有限数值转成显式字符串，而不是 null。"""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    return value


@dataclass
class CASHCRS(HPO):
    """有限的 CRS 队列；预算与 trial 历史持久化由调用方负责。

    路径为 None 时使用 YAML 默认值；相对路径以仓库根目录为基准；
    index_path=False 禁用可信 pickle 加载。初始化在首次 ask() 时惰性执行。
    raw_training_data 同时向适配器提供 ``n_features``，并在缓存条目不存在时
    提供用于抽取目标元特征的数据行。注入的 target_features 必须已经处于
    知识库尺度。
    """
    config_path: Optional[str] = None
    # 已组合好的配置字典（支持 extends 后的 profile）；优先于 config_path。
    config: Optional[Mapping] = None
    kb_path: Optional[str] = None
    index_path: object = None
    meta_cache_path: Optional[str] = None
    meta_feature_source: Optional[str] = None
    normalization_stats_path: Optional[str] = None
    target_features: Optional[dict] = None
    top_k_sim: Optional[int] = None
    top_k_config: Optional[int] = None
    n_push: Optional[int] = None
    algorithm_n_push: Optional[int] = None
    leave_one_out: Optional[bool] = None
    similarity_decay: Optional[float] = None
    # 第一阶段相似度模式：multi_view（默认）或 weighted_linear_diff。
    similarity_mode: Optional[str] = None
    # weighted_linear_diff 使用的单配置文件路径；multi_view 模式禁止设置。
    similarity_coeff_path: Optional[str] = None
    weights: object = None
    feature_selection: Optional[Mapping] = None
    normalization: Optional[Mapping] = None
    raw_training_data: Optional[tuple] = None
    recommendation: dict = field(default_factory=dict, init=False)
    diagnostics: dict = field(default_factory=dict, init=False)
    _queue: list = field(default_factory=list, init=False, repr=False)
    _position: int = field(default=0, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)
    _second_stage_status: dict = field(default_factory=dict, init=False, repr=False)
    # 归一化元特征缓存惰性加载一次；weighted 模式补 task_type 时需要。
    _normalized_cache: Optional[dict] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        _task(self.exp_config.task_type)
        for name in ("top_k_sim", "top_k_config", "n_push", "algorithm_n_push"):
            value = getattr(self, name)
            if value is not None:
                _positive_limit(name, value)
        if self.leave_one_out is not None and not isinstance(self.leave_one_out, bool):
            raise ValueError("leave_one_out must be boolean")
        if self.similarity_decay is not None:
            value = self.similarity_decay
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or float(value) <= 0):
                raise ValueError("similarity_decay must be a positive finite number")
        if self.similarity_mode is not None:
            if (not isinstance(self.similarity_mode, str)
                    or self.similarity_mode.strip().lower() not in _SIMILARITY_MODES):
                raise ValueError(
                    "similarity_mode must be 'multi_view' or 'weighted_linear_diff'"
                )
        if self.similarity_coeff_path is not None and (
                not isinstance(self.similarity_coeff_path, (str, Path))
                or not str(self.similarity_coeff_path)):
            raise ValueError("similarity_coeff_path must be a nonempty path")
        if self.config is not None and not isinstance(self.config, Mapping):
            raise ValueError("config must be a mapping")
        for name in ("feature_selection", "normalization"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Mapping):
                raise ValueError(f"{name} must be a mapping")
        if self.meta_feature_source is not None:
            if (not isinstance(self.meta_feature_source, str)
                    or self.meta_feature_source.lower()
                    not in {"auto", "cache", "extract", "extract_full"}):
                raise ValueError(
                    "meta_feature_source must be 'auto', 'cache', 'extract' "
                    "or 'extract_full'"
                )
        if self.target_features is not None and (
            not isinstance(self.target_features, Mapping) or not self.target_features or "error" in self.target_features
        ):
            raise ValueError("target_features must be a nonempty feature mapping without an error entry")
        for name in ("config_path", "kb_path", "meta_cache_path",
                     "normalization_stats_path", "index_path"):
            value = getattr(self, name)
            if value is None or (name == "index_path" and value is False):
                continue
            if not isinstance(value, (str, Path)) or not str(value):
                raise ValueError(f"{name} must be a nonempty path")
        if self.raw_training_data is not None:
            if not isinstance(self.raw_training_data, (tuple, list)) or len(self.raw_training_data) != 2:
                raise ValueError("raw_training_data must be (X, y)")
            shape = getattr(self.raw_training_data[0], "shape", ())
            if len(shape) != 2 or shape[1] <= 0:
                raise ValueError("raw_training_data X must have a positive feature dimension")

    def _cache_task_type_matches(self, features):
        """判断缓存条目的 ``task_type`` 是否与本次实验一致。

        元特征提取器对分类/回归使用不同分支：information_theoretic、
        model_structure、complexity 等特征的含义与数值尺度都不同。早期缓存
        在缺少权威任务类型时会按类别基数推断（例如把 102 类的
        ``BachChoralHarmony`` 判成回归、把低基数连续目标判成分类），这些
        条目的特征不能直接用于当前任务。

        归一化缓存把分类编码为 0.5、回归编码为 0.0；原始缓存编码为 1/0。
        因此分类接受 0.5/1.0，回归只接受 0.0。缺少 ``task_type`` 或值非法
        时不做拦截，保持向后兼容。

        返回 ``(matches, cached_task_type)``。
        """
        expected = str(self.exp_config.task_type or "").strip().lower()
        if expected not in ("classification", "regression"):
            return True, None
        cached = features.get("task_type")
        if cached is None:
            return True, None
        try:
            cached_value = float(cached)
        except (TypeError, ValueError):
            return True, None
        # 分类：归一化 0.5 或原始 1；回归：0.0。
        allowed = (0.5, 1.0) if expected == "classification" else (0.0,)
        if any(abs(cached_value - value) <= 1e-6 for value in allowed):
            return True, cached_value
        return False, cached_value

    def _cached_metadata(self, name, paths, *, allow_raw):
        if self.meta_cache_path is not None:
            cache_path = _path(self.meta_cache_path)
            source = "explicit_metadata_cache"
            if not cache_path.is_file():
                raise FileNotFoundError(f"Explicit metadata cache does not exist: {cache_path}")
        else:
            cache_path = _path(paths["meta_norm_cache"])
            source = "normalized_full_dataset_cache"
            if not cache_path.is_file():
                if not allow_raw:
                    return None, {"cache_path": str(cache_path),
                                  "cache_source": "normalized_cache_missing"}
                cache_path = _path(paths["meta_cache"])
                source = "raw_full_dataset_cache"
        with cache_path.open(encoding="utf-8") as stream:
            cache = json.load(stream)
        if not isinstance(cache, Mapping):
            raise ValueError("Metadata cache must map dataset names to feature mappings")
        features = cache.get(name)
        if not isinstance(features, dict) or not features or "error" in features:
            return None, {"cache_path": str(cache_path), "cache_source": source}
        # 缓存的 task_type 与当前任务不一致时，特征语义不可信：放弃缓存，
        # 让调用方用正确的分类/回归分支从原始数据重新抽取。
        matches, cached_task_type = self._cache_task_type_matches(features)
        if not matches:
            warnings.warn(
                f"{name}: cached task_type={cached_task_type:g} does not match "
                f"current task_type={self.exp_config.task_type!r}; re-extracting "
                "target meta-features with the correct task branch.",
                RuntimeWarning, stacklevel=2,
            )
            return None, {
                "cache_path": str(cache_path),
                "cache_source": source,
                "cache_task_type": cached_task_type,
                "expected_task_type": self.exp_config.task_type,
                "cache_rejected_reason": "task_type_mismatch",
            }
        if source == "raw_full_dataset_cache":
            warnings.warn("Normalized CRS meta cache unavailable; using original raw full-dataset cache. "
                          "Its scale may differ from KB features; this is not train-only metadata.",
                          RuntimeWarning, stacklevel=2)
        return dict(features), {"metadata_source": source,
                                "metadata_path": str(cache_path),
                                "train_only_metadata": False}

    def _normalized_metadata_cache(self, paths):
        """惰性加载归一化元特征缓存，用于补齐 KB 索引缺失的系数特征。"""
        if self._normalized_cache is not None:
            return self._normalized_cache
        cache_path = _path(paths["meta_norm_cache"])
        if not cache_path.is_file():
            raise FileNotFoundError(
                "weighted_linear_diff requires the normalized metadata cache: "
                f"{cache_path}. Generate it with the 2.6 normalization pipeline."
            )
        with cache_path.open(encoding="utf-8") as stream:
            cache = json.load(stream)
        if not isinstance(cache, Mapping):
            raise ValueError(
                "Normalized metadata cache must map dataset names to feature mappings"
            )
        self._normalized_cache = cache
        return cache

    def _extraction_frames(self, force_full=False):
        """返回用于实时抽取的 (X, y, source)。

        默认优先使用 runner 提供的原始训练集划分。``force_full=True`` 时
        忽略该划分，直接读取完整 CSV——这是 ``extract_full`` 的口径：与
        知识库 344 个数据集的元特征构建方式（100% 数据、10k 行上限）一致。
        """
        if self.raw_training_data is not None and not force_full:
            X, y = self.raw_training_data
            return X, y, "raw_training_split"
        csv_path = self.exp_config.csv_path
        if not csv_path:
            raise ValueError(
                "Real-time target meta-feature extraction requires raw_training_data "
                "or ExperimentConfig.csv_path"
            )
        import pandas as pd
        frame = pd.read_csv(csv_path)
        drop_cols = [c for c in (self.exp_config.csv_drop_cols or []) if c in frame.columns]
        if drop_cols:
            frame = frame.drop(columns=drop_cols)
        target_col = self.exp_config.csv_target_col
        if target_col is None:
            target_col = frame.columns[-1]
        if target_col not in frame.columns:
            raise KeyError(
                f"Target column {target_col!r} not found in {csv_path}; "
                f"available: {list(frame.columns)}"
            )
        return frame.drop(columns=[target_col]), frame[target_col], "full_dataset"

    def _normalization_stats(self, paths):
        stats_path = _path(
            self.normalization_stats_path
            or Path(paths["raw_sources_data"]) / "Normalization_Stats_iqr.json"
        )
        if not stats_path.is_file():
            raise FileNotFoundError(
                f"Normalization statistics not found: {stats_path}. Generate them "
                "with DATA/raw_sources/pipelines/2.6.FeatureJsonNormalize.py or pass "
                "normalization_stats_path."
            )
        with stats_path.open(encoding="utf-8") as stream:
            stats = json.load(stream)
        if not isinstance(stats, Mapping) or not stats:
            raise ValueError("Normalization statistics must be a nonempty mapping")
        return stats, stats_path

    def _extract_target_metadata(self, paths, clip_min=0.0, clip_max=1.0,
                                 force_full=False):
        start = time.perf_counter()
        X, y, data_source = self._extraction_frames(force_full=force_full)
        features = _extract_meta_features(
            X, y, self.exp_config.task_type, seed=self.exp_config.random_state
        )
        stats, stats_path = self._normalization_stats(paths)
        features = _normalize_meta_features(features, stats,
                                           clip_min=clip_min, clip_max=clip_max)
        split = "train_split" if data_source == "raw_training_split" else "full_dataset"
        return features, {
            "metadata_source": f"extracted_{split}",
            "metadata_path": str(stats_path),
            "train_only_metadata": split == "train_split",
            "fair_isolation_claim": split == "train_split",
            "extraction_data_source": data_source,
            "extraction_seed": self.exp_config.random_state,
            "extracted_feature_count": len(features),
            "normalization": "symlog_iqr_minmax",
            "extraction_time_s": round(time.perf_counter() - start, 6),
        }

    def _target_metadata(self, name, paths, clip_min=0.0, clip_max=1.0):
        if self.target_features is not None:
            return dict(self.target_features), {
                "metadata_source": "caller_injected",
                "train_only_metadata": "not_verified",
            }
        mode = (self.meta_feature_source or "auto").lower()
        cache_info = None
        if mode not in {"extract", "extract_full"}:
            features, cache_info = self._cached_metadata(
                name, paths, allow_raw=(mode == "cache")
            )
            if features is not None:
                return features, cache_info
        if mode == "cache":
            raise ValueError(
                f"No usable metadata for {name!r} in {cache_info['cache_path']}; "
                "provide target_features, use meta_feature_source='extract' or "
                "'extract_full', or add a suitable cache entry"
            )
        features, diagnostics = self._extract_target_metadata(
            paths, clip_min=clip_min, clip_max=clip_max,
            force_full=(mode == "extract_full"),
        )
        if cache_info is not None:
            diagnostics["cache_miss"] = cache_info
        return features, diagnostics

    def _second_stage_optimize(self, candidates, *, n_features=None):
        """第二阶段配置优化占位（尚未实现）。

        原 CASH-CRS 在 Phase 2 之后只按历史 ``config_quality`` 排序并施加同源
        ``n_push`` 约束，没有再对入选配置做局部搜索、迁移或重新调参。本方法
        为后续第二阶段保留稳定接口：接收候选池的七元组并返回同结构候选。
        当前实现原样返回，不改变顺序；适配失败后的回填发生在
        :meth:`_ensure_ready` 的队列构建阶段，而不是这里。

        参数
        ----
        candidates : list[tuple]
            ``(quality, record_id, dataset, similarity, algo_idx, quality,
            historical_rank)``，来自 :func:`build_candidate_pool`。
        n_features : int 或 None
            目标数据集原始特征维度，供未来的局部优化器使用。

        返回
        ----
        list[tuple]
            与 CRS 质量排序一致的七元组列表。
        """
        self._second_stage_status = {
            "stage": "post_retrieval_config_optimization",
            "status": "not_implemented",
            "input_candidates": len(candidates),
            "output_candidates": len(candidates),
            "n_features": n_features,
            "note": ("预留接口：第二阶段配置优化尚未实现；当前按 CRS 质量排序"
                     "原样输出。适配失败由队列构建阶段回填。"),
        }
        return candidates

    def _fusion_rank(self, connection, algorithms, candidates, *, n_features,
                     task_type, allow_cross_task, fusion):
        """对候选池做一次“适配 + 融合打分”，返回重排后的候选。

        打分 = w_quality·config_quality + w_rank·RankScore
             + w_similarity·归一化相似度 + w_capacity·容量分
             + algorithm_bonus[家族]

        容量分：Boosting 家族用 ``learning_rate × 树数`` 映射到 [0, 1]；
        ``family_prior`` 中显式列出的家族直接使用给定先验（随机森林等
        没有“学习率×树数”容量的家族由此覆盖）。

        适配失败的记录直接移出候选池：它们本来也无法入队，提前移除可以
        让有限的名字额留给可执行配置。返回的七元组保持
        :func:`build_candidate_pool` 的结构，队列构建循环会再次适配并做
        最终校验（适配是确定性的，二次调用不会改变结果）。
        """
        if not candidates:
            return candidates, {}, Counter()
        similarities = [item[3] for item in candidates]
        sim_low, sim_high = min(similarities), max(similarities)
        span = sim_high - sim_low
        weights = fusion["fusion_weights"]
        floor = fusion["capacity_floor"]
        ceiling = fusion["capacity_ceiling"]
        family_prior = fusion["family_prior"]
        bonus = fusion["algorithm_bonus"]
        records = []
        failures = Counter()
        known_keys = set(self.cs.keys())
        for retrieval_rank, candidate in enumerate(candidates, 1):
            selection_quality, rid, ds, similarity, algo_idx, quality, historical_rank = candidate
            algorithm = algorithms[algo_idx]
            row = connection.execute(
                "SELECT value FROM kv_store WHERE key = ?", (rid,)).fetchone()
            record = json.loads(row[0]) if row else None
            if record is None:
                failures["missing_record"] += 1
                continue
            params = record.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
            source = record.get("Source", "")
            if not isinstance(source, str):
                failures["invalid_source"] += 1
                continue
            canonical = canonical_algorithm(algorithm, source)
            adapted, _ = adapt_configuration(
                algorithm, params, source=source, n_features=n_features,
                task_type=task_type, allow_cross_task=allow_cross_task,
            )
            if adapted is None:
                failures["adaptation_failed"] += 1
                continue
            values = {"__choice__": canonical}
            values.update({canonical + "__" + key: value for key, value in adapted.items()})
            # 这里只做廉价的名字校验；完整的 ConfigSpace 校验留给真正入队
            # 的那 ~50 条记录（队列构建循环），否则数千条候选的
            # deactivate/validate 会成为检索阶段的主要耗时。
            unknown = set(values) - known_keys
            if unknown:
                failures["not_representable"] += 1
                continue

            capacity = _config_capacity(canonical, adapted)
            capacity_component = family_prior.get(canonical)
            if capacity_component is None:
                capacity_component = _capacity_component(capacity, floor, ceiling)
            if capacity_component is None:
                capacity_component = 0.0
            similarity_component = 0.5 if span <= 0 else (similarity - sim_low) / span
            selection_score = (
                weights.get("quality", 0.0) * selection_quality
                + weights.get("rank", 0.0) * historical_rank
                + weights.get("similarity", 0.0) * similarity_component
                + weights.get("capacity", 0.0) * capacity_component
                + bonus.get(canonical, 0.0)
            )
            records.append({
                "candidate": candidate,
                "config_id": rid,
                "selection_score": float(selection_score),
                "retrieval_rank": retrieval_rank,
                "detail": {
                    "selection_score": round(float(selection_score), 6),
                    "retrieval_rank": retrieval_rank,
                    "selection_quality": round(float(selection_quality), 6),
                    "config_quality": round(float(quality), 6),
                    "rank_score": round(float(historical_rank), 6),
                    "similarity_component": round(float(similarity_component), 6),
                    "capacity": (round(float(capacity), 6) if capacity is not None else None),
                    "capacity_component": round(float(capacity_component), 6),
                    "algorithm_bonus": bonus.get(canonical, 0.0),
                    "canonical_algorithm": canonical,
                    "source_dataset": ds,
                    "task_mismatch": bool(
                        allow_cross_task and source_task(algorithm) is not None
                        and source_task(algorithm) != task_type),
                },
            })
        records.sort(key=lambda item: (-item["selection_score"], item["retrieval_rank"]))
        ordered = [item["candidate"] for item in records]
        details = {item["config_id"]: item["detail"] for item in records}
        return ordered, details, failures

    def _ensure_ready(self):
        if self._initialized:
            return
        if self.config is not None:
            config = dict(self.config)
        else:
            from baselines.core.config import load_config_file
            config = load_config_file(self.config_path or "Config/default.yaml")
        if not isinstance(config, Mapping):
            raise ValueError("CRS YAML must be a mapping")
        config = _resolve_env_vars(config)
        paths, retrieval, meta = config["paths"], config.get("retrieval", {}), config["meta_features"]
        # 分类与回归的最优检索策略不同（例如回归对“训练容量”更敏感），
        # 允许 profile 用 task_overrides 按目标任务覆盖任意 retrieval 字段。
        task_overrides = retrieval.get("task_overrides") or {}
        if not isinstance(task_overrides, Mapping):
            raise ValueError("retrieval.task_overrides must be a mapping")
        task_override = task_overrides.get(self.exp_config.task_type) or {}
        if not isinstance(task_override, Mapping):
            raise ValueError("retrieval.task_overrides.<task> must be a mapping")
        if task_override:
            retrieval = {**retrieval, **task_override}
        defaults = {"top_k_sim": 30, "top_k_config": 25, "n_push": 2}
        limits = {name: _positive_limit(name, getattr(self, name) if getattr(self, name) is not None
                                       else retrieval.get(name, default))
                  for name, default in defaults.items()}
        algorithm_n_push = (
            self.algorithm_n_push if self.algorithm_n_push is not None
            else retrieval.get("algorithm_n_push")
        )
        limits["algorithm_n_push"] = (
            _positive_limit("algorithm_n_push", algorithm_n_push)
            if algorithm_n_push is not None else None
        )
        leave_out = retrieval.get("leave_one_out", True) if self.leave_one_out is None else self.leave_one_out
        if not isinstance(leave_out, bool):
            raise ValueError("leave_one_out must be boolean")

        # 跨任务推荐：允许另一任务的历史记录进入候选池；能否入队取决于
        # adapt_configuration(allow_cross_task=True) 是否能在目标空间里
        # 生成合法配置。适配失败的记录不占来源/算法家族名额。
        cross_task = retrieval.get("cross_task", False)
        if not isinstance(cross_task, bool):
            raise ValueError("retrieval.cross_task must be boolean")
        dedup_configurations = retrieval.get("dedup_configurations", False)
        if not isinstance(dedup_configurations, bool):
            raise ValueError("retrieval.dedup_configurations must be boolean")
        per_source_limit = retrieval.get("per_source_limit")
        if per_source_limit is not None:
            per_source_limit = _positive_limit("per_source_limit", per_source_limit)
        per_source_family_limit = retrieval.get("per_source_family_limit")
        if per_source_family_limit is not None:
            per_source_family_limit = _positive_limit("per_source_family_limit",
                                                      per_source_family_limit)
        quality_field = retrieval.get("quality_field", "config_quality")
        if quality_field not in {"config_quality", "nps"}:
            raise ValueError("retrieval.quality_field must be 'config_quality' or 'nps'")
        fusion = _fusion_parameters(retrieval)
        selection_mode = fusion["selection_mode"]

        # 第一阶段相似度模式：调用方参数优先，其次 YAML retrieval，默认多视图。
        mode = self.similarity_mode if self.similarity_mode is not None else retrieval.get(
            "similarity_mode", "multi_view")
        if not isinstance(mode, str) or mode.strip().lower() not in _SIMILARITY_MODES:
            raise ValueError(
                "retrieval.similarity_mode must be 'multi_view' or 'weighted_linear_diff'"
            )
        mode = mode.strip().lower()
        coeff_path = (self.similarity_coeff_path
                      if self.similarity_coeff_path is not None
                      else retrieval.get("similarity_coeff_path"))
        if mode == "weighted_linear_diff" and not coeff_path:
            raise ValueError(
                "similarity_mode='weighted_linear_diff' requires "
                "retrieval.similarity_coeff_path pointing to a decomposed "
                "single-config JSON file"
            )
        if mode == "multi_view" and coeff_path:
            raise ValueError(
                "retrieval.similarity_coeff_path is only valid with "
                "similarity_mode='weighted_linear_diff'"
            )

        coefficient_config = None
        decay = None
        weights = None
        if mode == "multi_view":
            decay = (self.similarity_decay if self.similarity_decay is not None
                     else retrieval.get("similarity_decay", 0.1))
            if (isinstance(decay, bool) or not isinstance(decay, (int, float))
                    or not math.isfinite(float(decay)) or float(decay) <= 0):
                raise ValueError("similarity_decay must be a positive finite number")
            weights = meta["weights"] if self.weights is None else self.weights
            _, weights = _views(meta["feature_views"], weights)
        else:
            # 只加载一个配置；多结果文件会被明确拒绝。
            coefficient_config = load_weight_coefficient_config(coeff_path)

        identity = self.exp_config.dataset or self.exp_config.csv_path
        if not identity:
            raise ValueError("CASHCRS requires dataset or csv_path for target identity/exclusion")
        name = Path(identity).stem

        normalization = dict(config.get("normalization") or {})
        if self.normalization is not None:
            normalization = dict(self.normalization)
        clip_min = float(normalization.get("clip_min", 0.0))
        clip_max = float(normalization.get("clip_max", 1.0))
        if clip_max <= clip_min:
            raise ValueError("normalization.clip_max must exceed clip_min")

        selection = dict(config.get("feature_selection") or {})
        if self.feature_selection is not None:
            selection = dict(self.feature_selection)
        selection_enabled = bool(selection.get("enabled", True))

        feature_start = time.perf_counter()
        target, metadata_diagnostics = self._target_metadata(
            name, paths, clip_min=clip_min, clip_max=clip_max,
        )
        feature_selection_applied = False

        if mode == "weighted_linear_diff":
            # 原始加权线性差分使用系数特征集合，不再叠加 kept_features。
            # 若配置显式开启，记录并警告，但不改变旧版语义。
            if selection_enabled:
                warnings.warn(
                    "similarity_mode='weighted_linear_diff' uses the coefficient "
                    "feature set; feature_selection is ignored for fidelity with "
                    "the legacy method.",
                    RuntimeWarning, stacklevel=2,
                )
            source = metadata_diagnostics.get("metadata_source")
            if source == "raw_full_dataset_cache":
                raise ValueError(
                    "weighted_linear_diff requires normalized metadata; the raw "
                    "full-dataset cache has a different scale from KB features. "
                    "Generate the normalized cache or provide normalized "
                    "target_features."
                )
            coefficient_features = coefficient_config["coefficients"]
            if "task_type" in coefficient_features:
                if "task_type" not in target:
                    raise ValueError(
                        "weighted_linear_diff coefficients include task_type, but the "
                        "target metadata has no task_type entry; use the normalized "
                        "cache, extract metadata, or inject task_type (0.5=classification, "
                        "0.0=regression)"
                    )
                task_value = _safe_float(target.get("task_type"))
                if not any(math.isclose(task_value, allowed, rel_tol=0.0, abs_tol=1e-9)
                           for allowed in (0.0, 0.5)):
                    raise ValueError(
                        "Target task_type must be normalized to 0.5 (classification) "
                        f"or 0.0 (regression); got {task_value!r}"
                    )
        elif selection_enabled:
            # 顶层 kept_features 优先，保持与原始实现一致。
            kept = config.get("kept_features", selection.get("kept_features", []))
            if not kept:
                warnings.warn(
                    "feature_selection.enabled=true but kept_features is empty; "
                    "all target meta-features will be set to 0.0. Set "
                    "feature_selection.enabled=false or provide kept_features.",
                    RuntimeWarning, stacklevel=2,
                )
            target = {feature: target.get(feature, 0.0) for feature in kept}
            feature_selection_applied = True
        feature_extract_time = time.perf_counter() - feature_start

        excluded_series = {get_dataset_series(name)} if leave_out else None
        db_path = _path(self.kb_path or paths["sqlite_db"])
        index_value = paths.get("kb_index") if self.index_path is None else self.index_path
        index_path = _path(index_value) if index_value else None
        n_features = int(self.raw_training_data[0].shape[1]) if self.raw_training_data is not None else None
        diagnostics = dict(
            metadata_diagnostics,
            fair_isolation_claim=False,
            similarity_mode=mode,
            similarity_ranking_direction=("higher_similarity_first" if mode == "multi_view"
                                          else "lower_composite_first"),
            weights=list(weights) if mode == "multi_view" else None,
            similarity_decay=float(decay) if decay is not None else None,
            feature_selection_applied=feature_selection_applied,
            excluded_names=[name],
            excluded_series=sorted(excluded_series or []),
            supplementary_comparators="intentionally_excluded",
            baseline_generation=("runner evaluates the method queue only; "
                                 "default/random comparators are not CRS recommendations"),
            adaptations=[],
        )
        if coefficient_config is not None:
            diagnostics.update(
                similarity_coeff_name=coefficient_config["name"],
                similarity_coeff_path=coefficient_config["path"],
                similarity_intercept=coefficient_config["intercept"],
                coefficient_count=len(coefficient_config["coefficients"]),
                coefficient_nonzero_count=sum(
                    1 for value in coefficient_config["coefficients"].values()
                    if value != 0.0),
                similarity_coeff_metadata=coefficient_config["metadata"],
            )
        queue = []
        # as_uri 会转义空格和 URI 分隔符；mode=ro 绝不会创建数据库。
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            (features, records, algorithms, total), index_source = _read_index(connection, db_path, index_path)

            enrichment_diagnostics = {}
            if mode == "weighted_linear_diff":
                if not features:
                    raise ValueError("Knowledge base index contains no dataset features")
                kb_feature_names = set(next(iter(features.values())))
                missing_features = [feature for feature in coefficient_config["coefficients"]
                                    if feature not in kb_feature_names]
                if missing_features:
                    cache = self._normalized_metadata_cache(paths)
                    features, enrichment_diagnostics = _attach_cached_features(
                        features, cache, missing_features,
                        cache_path=_path(paths["meta_norm_cache"]),
                    )
                diagnostics["coefficient_features_missing_from_kb"] = missing_features
                diagnostics["coefficient_feature_coverage"] = (
                    len(coefficient_config["coefficients"]) - len(missing_features)
                )
                phase1_start = time.perf_counter()
                similarities = compute_sim_weighted(
                    target, features, coefficient_config["coefficients"],
                    coefficient_config["intercept"],
                    excluded_names={name}, excluded_series=excluded_series,
                )
            else:
                phase1_start = time.perf_counter()
                similarities = compute_sim(
                    target, features, meta["feature_views"], weights,
                    excluded_names={name}, excluded_series=excluded_series,
                    decay=decay,
                )
            phase1_time = time.perf_counter() - phase1_start
            if enrichment_diagnostics:
                diagnostics.update(enrichment_diagnostics)

            phase2_start = time.perf_counter()
            # 候选池必须比最终 n_push 更宽：适配失败时要用同一来源的后排名
            # 记录回填，而不是让 top_k_config 在截断后永久缺额。
            # fusion 模式下容量信号可能排在某个来源的第 20 名之后，因此
            # 通过 per_source_limit 显式放宽每源读取深度。
            pool_per_source = per_source_limit
            if pool_per_source is None and per_source_family_limit is None:
                pool_per_source = max(limits["n_push"], min(limits["top_k_config"], 20))
            candidates = build_candidate_pool(
                similarities, records, algorithms, self.exp_config.task_type,
                top_k_sim=limits["top_k_sim"], per_source_limit=pool_per_source,
                allow_cross_task=cross_task, quality_field=quality_field,
                per_source_family_limit=per_source_family_limit,
            )
            phase2_time = time.perf_counter() - phase2_start

            second_stage_start = time.perf_counter()
            candidates = self._second_stage_optimize(candidates, n_features=n_features)
            fusion_details = {}
            fusion_failures = Counter()
            fusion_time = 0.0
            if selection_mode == "fusion":
                fusion_start = time.perf_counter()
                candidates, fusion_details, fusion_failures = self._fusion_rank(
                    connection, algorithms, candidates, n_features=n_features,
                    task_type=self.exp_config.task_type,
                    allow_cross_task=cross_task, fusion=fusion,
                )
                fusion_time = time.perf_counter() - fusion_start
                # 探索名额：分类任务上容量排序会把队列压成“全 GBDT/树模型”，
                # 而若干目标数据集的最优解是 MLP/线性/近邻。为这些家族保留
                # 固定名额，其余名额仍按融合分排序。
                candidates = _apply_diversity_quota(
                    candidates, fusion_details, fusion["diversity_families"],
                    fusion["diversity_slots"], fusion["diversity_per_source"])
            second_stage_time = time.perf_counter() - second_stage_start

            selected = similarities[:limits["top_k_sim"]]
            compatible = _compatible_algos(algorithms, self.exp_config.task_type,
                                           allow_cross_task=cross_task)
            total_compatible = sum(int(np.isin(np.asarray(records[ds]["algos"], dtype=np.int8),
                                               list(compatible)).sum()) for ds, _, _ in selected if ds in records)
            recommendation = {
                "file_name": identity, "task_type": self.exp_config.task_type, "status": "completed",
                "feature_extract_time_s": round(feature_extract_time, 6),
                "phase1_time_s": round(phase1_time, 6),
                "phase2_time_s": round(phase2_time, 6),
                "second_stage_time_s": round(second_stage_time, 6),
                "output_build_time_s": 0.0,
                "n_candidate_datasets": len(similarities),
                "similarity_score_definition": (
                    "s_sim = -composite, composite = intercept + "
                    "sum(coefficient * abs(kb_feature - target_feature)); "
                    "higher s_sim is more similar"
                    if mode == "weighted_linear_diff" else
                    "s_sim = weighted sum of per-view exponential-decay similarities; "
                    "higher is more similar"
                ),
                "retrieval_parameters": {
                    "top_k_sim": limits["top_k_sim"],
                    "top_k_config": limits["top_k_config"],
                    "n_push": limits["n_push"],
                    "algorithm_n_push": limits["algorithm_n_push"],
                    "leave_one_out": leave_out,
                    "similarity_mode": mode,
                    "similarity_decay": (float(decay) if decay is not None else None),
                    "similarity_coeff_path": (coefficient_config["path"]
                                              if coefficient_config is not None else None),
                    "similarity_coeff_name": (coefficient_config["name"]
                                              if coefficient_config is not None else None),
                    "view_weights": (list(weights) if mode == "multi_view" else None),
                    "cross_task": cross_task,
                    "selection_mode": selection_mode,
                    "fusion_weights": (dict(fusion["fusion_weights"])
                                       if selection_mode == "fusion" else None),
                    "capacity_floor": (fusion["capacity_floor"]
                                       if selection_mode == "fusion" else None),
                    "capacity_ceiling": (fusion["capacity_ceiling"]
                                         if selection_mode == "fusion" else None),
                    "family_prior": (dict(fusion["family_prior"])
                                     if selection_mode == "fusion" else None),
                    "algorithm_bonus": (dict(fusion["algorithm_bonus"])
                                        if selection_mode == "fusion" else None),
                    "per_source_limit": pool_per_source,
                    "per_source_family_limit": per_source_family_limit,
                    "quality_field": quality_field,
                    "dedup_configurations": dedup_configurations,
                    "diversity_families": (list(fusion["diversity_families"])
                                           if selection_mode == "fusion" else None),
                    "diversity_slots": (fusion["diversity_slots"]
                                        if selection_mode == "fusion" else None),
                    "diversity_per_source": (fusion["diversity_per_source"]
                                             if selection_mode == "fusion" else None),
                },
                "top_k_sim": limits["top_k_sim"],
                "selected_datasets": [{"name": ds, "s_sim": round(sim, 6)} for ds, sim, _ in selected],
                "total_compat_records": total_compatible, "top_k_configs": limits["top_k_config"],
                "n_push": limits["n_push"], "selected_configs_count": 0,
                "candidate_pool_count": len(candidates),
                "baseline_configs_added": 0, "kb_dataset_excluded": name,
                "second_stage_config_optimization": dict(self._second_stage_status),
                "recommended_configs": [], "config_details": {},
            }
            output_start = time.perf_counter()
            target = limits["top_k_config"]
            source_count = {}
            algorithm_count = {}
            skip_reasons = Counter()
            seen_configs = set()
            examined = 0
            source_saturated = 0
            for rank, (score, rid, ds, similarity, algo_idx, quality, historical_rank) in enumerate(candidates, 1):
                if len(queue) >= target:
                    break
                # 来源已满时无需读库/适配；这些记录不计入 examined，避免
                # “回填扫描”污染审计与 ranked_count。
                if source_count.get(ds, 0) >= limits["n_push"]:
                    skip_reasons["source_cap"] += 1
                    source_saturated += 1
                    continue
                examined += 1
                algorithm = algorithms[algo_idx]
                row = connection.execute("SELECT value FROM kv_store WHERE key = ?", (rid,)).fetchone()
                record = json.loads(row[0]) if row else None
                params = record.get("Algorithm_Configuration", {}).get("Hyperparameters", {}) if record else {}
                source = record.get("Source", "") if record else ""
                audit = {"config_id": rid, "original_rank": rank, "source": source,
                         "original_algorithm": algorithm, "original_hyperparams": params, "status": "skipped"}
                diagnostics["adaptations"].append(audit)
                if record is None:
                    audit["reason"] = "Ranked record missing from SQLite"
                    skip_reasons["missing_record"] += 1
                    continue
                if not isinstance(source, str):
                    audit["reason"] = "Historical Source must be a string for source-aware adaptation"
                    skip_reasons["invalid_source"] += 1
                    continue

                canonical = canonical_algorithm(algorithm, source)
                audit["canonical_algorithm"] = canonical
                if rid in fusion_details:
                    audit["selection"] = fusion_details[rid]

                # 上限只统计成功入队的配置：适配失败不占来源/算法家族名额，
                # 后续排名可以继续回填。算法上限按 canonical 家族计数。
                algorithm_cap = limits["algorithm_n_push"]
                if (algorithm_cap is not None
                        and algorithm_count.get(canonical, 0) >= algorithm_cap):
                    audit["reason"] = (
                        f"algorithm cap reached: {canonical!r} already contributed "
                        f"{algorithm_count[canonical]} executable config(s) "
                        f"(algorithm_n_push={algorithm_cap})"
                    )
                    skip_reasons["algorithm_cap"] += 1
                    continue

                adapted, notes = adapt_configuration(algorithm, params, source=source,
                                                     n_features=n_features,
                                                     task_type=self.exp_config.task_type,
                                                     allow_cross_task=cross_task)
                audit["notes"] = notes
                if adapted is None:
                    audit["reason"] = "Unsupported or unrepresentable historical configuration"
                    skip_reasons["adaptation_failed"] += 1
                    continue
                audit.update(adapted_params=adapted, adaptation_status=adaptation_status(notes))
                values = {"__choice__": canonical}
                values.update({canonical + "__" + key: value for key, value in adapted.items()})
                try:
                    unknown = set(values) - set(self.cs.keys())
                    if unknown:
                        raise ValueError(f"Parameters absent from supplied space: {sorted(unknown)}")
                    complete = {hp.name: hp.default_value for hp in self.cs.values()}
                    complete.update(values)
                    executable = deactivate_inactive_hyperparameters(complete, self.cs)
                    validate_configuration(executable)
                    # ConfigSpace 1.2 的 Configuration 以归一化向量存值，构造时
                    # 会截掉约 1e-13 的归一化精度（mlp alpha 7.7426371e-08 →
                    # 7.74264e-08）。对 MLP 等对初值/早停敏感的模型足以改变
                    # 结果，因此把适配得到的精确值覆盖回队列配置。
                    executable = {
                        name: (adapted[name[len(canonical) + 2:]]
                               if name.startswith(canonical + "__")
                               and name[len(canonical) + 2:] in adapted
                               else executable[name])
                        for name in executable
                    }
                except (TypeError, ValueError) as exc:
                    audit["reason"] = f"Not representable in supplied ConfigurationSpace: {exc}"
                    skip_reasons["not_representable"] += 1
                    continue
                if dedup_configurations:
                    # 同一可执行参数可能由多个源数据集的默认配置产生；重复
                    # 评估只会浪费预算，因此在计数来源/算法名额之前去重。
                    fingerprint = json.dumps(executable, sort_keys=True, default=str)
                    if fingerprint in seen_configs:
                        audit["reason"] = "duplicate executable configuration already queued"
                        skip_reasons["duplicate_config"] += 1
                        continue
                    seen_configs.add(fingerprint)
                audit.update(status="queued", queue_index=len(queue), configuration=dict(executable))
                queue.append(executable)
                source_count[ds] = source_count.get(ds, 0) + 1
                algorithm_count[canonical] = algorithm_count.get(canonical, 0) + 1
                entry = {
                    "config_id": rid, "dataset_name": ds, "crs_score": round(score, 6),
                    "s_sim": round(similarity, 6), "s_config_quality": round(quality, 6),
                    "s_rank": round(historical_rank, 6), "rank": rank,
                    "queue_index": len(queue) - 1, "source_type": "crs_recommendation",
                }
                if rid in fusion_details:
                    entry["selection"] = fusion_details[rid]
                recommendation["recommended_configs"].append(entry)
                recommendation["config_details"].setdefault(rid, {
                    "algorithm_type": algorithm, "hyperparams": params, "dataset_name": ds,
                    "canonical_algorithm": canonical,
                })
            recommendation["selected_configs_count"] = len(queue)
            recommendation["queue_shortfall"] = max(0, target - len(queue))
            recommendation["output_build_time_s"] = round(time.perf_counter() - output_start, 6)
        diagnostics.update(
            index_source=index_source, total_kb_records=total,
            # ranked_count 沿用“进入适配检查的排名数”语义：
            # ranked_count == queued_count + skipped_count。
            ranked_count=examined,
            candidate_pool_count=len(candidates),
            examined_count=examined,
            queued_count=len(queue),
            skipped_count=examined - len(queue),
            source_saturated_count=source_saturated,
            unexamined_count=len(candidates) - examined - source_saturated,
            queue_target=target,
            queue_shortfall=max(0, target - len(queue)),
            queue_filled=len(queue) >= target,
            skip_reasons=dict(skip_reasons),
            source_counts=dict(source_count),
            algorithm_counts=dict(algorithm_count),
            second_stage_config_optimization=dict(self._second_stage_status),
            cross_task=cross_task,
            selection_mode=selection_mode,
            fusion_time_s=round(fusion_time, 6),
            fusion_failures=dict(fusion_failures),
            fusion_weights=(dict(fusion["fusion_weights"])
                            if selection_mode == "fusion" else None),
            capacity_floor=(fusion["capacity_floor"]
                            if selection_mode == "fusion" else None),
            capacity_ceiling=(fusion["capacity_ceiling"]
                              if selection_mode == "fusion" else None),
            family_prior=(dict(fusion["family_prior"])
                          if selection_mode == "fusion" else None),
            algorithm_bonus=(dict(fusion["algorithm_bonus"])
                             if selection_mode == "fusion" else None),
            per_source_limit=pool_per_source,
            per_source_family_limit=per_source_family_limit,
            quality_field=quality_field,
            dedup_configurations=dedup_configurations,
        )
        self.recommendation = _json_safe(recommendation)
        self.diagnostics = _json_safe(diagnostics)
        self._queue = queue
        self._initialized = True

    def ask(self) -> TrialInfo:
        self._ensure_ready()
        if self._position >= len(self._queue):
            raise StopIteration("CASHCRS recommendation queue exhausted")
        configuration = self._queue[self._position]
        self._position += 1
        return TrialInfo(config=configuration, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """不学习、不写历史：评估结果无法改变 CRS 队列。"""
        pass
