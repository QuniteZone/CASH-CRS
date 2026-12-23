"""把 LLM 给出的 ``{family, hyperparameters}`` 实例化成可执行配置。

与 ``KTG-CASH.instantiate`` 的区别：这里没有底座节点与区间档位，LLM 直接
写参数值；失败必须返回**具体原因**，供一次修复提示词使用，绝不静默替换
（类别参数不做“最近值”替换，未知参数直接作废）。

顺序固定（设计方案 §步骤四）：

1. 族名解析：精确匹配 → 别名表；不做模糊匹配；
2. 参数存在性：``family__<name>`` 必须在 ``ConfigurationSpace`` 中；
3. 数值处理：整数四舍五入后裁剪，浮点裁剪到区间；log 参数给 ≤0 直接报错；
4. 条件参数开关由代码补齐；``*_mode`` 由 LLM 写回时报错；
5. ``deactivate_inactive_hyperparameters`` + 校验；
6. 显式写出的参数若被条件开关静默关掉，整条作废。
"""
from __future__ import annotations

import math
from importlib import import_module
from typing import Any, Mapping, Optional

from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    NormalFloatHyperparameter,
    NormalIntegerHyperparameter,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.core.historical_config import validate_configuration

# 只接受**无歧义**的常见写法；目标族不在当前任务的可用族里时同样作废。
ALIASES = {
    "lgbm": "lightgbm",
    "light_gbm": "lightgbm",
    "lightgbmclassifier": "lightgbm",
    "lightgbmregressor": "lightgbm",
    "xgb": "xgboost",
    "xgbclassifier": "xgboost",
    "xgbregressor": "xgboost",
    "catboostclassifier": "catboost",
    "catboostregressor": "catboost",
    "rf": "random_forest",
    "randomforest": "random_forest",
    "randomforestclassifier": "random_forest",
    "randomforestregressor": "random_forest",
    "et": "extra_trees",
    "extratrees": "extra_trees",
    "extratreesclassifier": "extra_trees",
    "extratreesregressor": "extra_trees",
    "gbdt": "gradient_boosting",
    "gbm": "gradient_boosting",
    "gradientboostingclassifier": "gradient_boosting",
    "hist_gb": "hist_gradient_boosting",
    "histgb": "hist_gradient_boosting",
    "hgb": "hist_gradient_boosting",
    "knn": "k_nearest_neighbors",
    "kneighbors": "k_nearest_neighbors",
    "kneighborsclassifier": "k_nearest_neighbors",
    "svm": "libsvm_svc",
    "svc": "libsvm_svc",
    "svr": "libsvm_svc",
    "libsvm": "libsvm_svc",
    "logistic": "linear_model",
    "logistic_regression": "linear_model",
    "logreg": "linear_model",
    "sgdclassifier": "sgd",
    "sgdregressor": "sgd",
    "mlpclassifier": "mlp",
    "mlpregressor": "mlp",
    "decisiontree": "decision_tree",
    "decisiontreeclassifier": "decision_tree",
    "dt": "decision_tree",
    "adaboostclassifier": "adaboost",
    "naive_bayes": "gaussian_nb",
    "naivebayes": "gaussian_nb",
    "gaussiannb": "gaussian_nb",
    "multinomialnb": "multinomial_nb",
    "bernoullinb": "bernoulli_nb",
    "passiveaggressive": "passive_aggressive",
    "elasticnet": "elastic_net",
}


def _norm(name: Any) -> str:
    return str(name or "").strip().lower().replace(" ", "_").replace("-", "_")


def resolve_family(name: Any, available: list[str]) -> tuple[Optional[str], Optional[str]]:
    """返回 ``(family, error)``；别名只在目标族确实可用时生效。"""
    key = _norm(name)
    if not key:
        return None, "family 不能为空"
    allowed = set(available)
    if key in allowed:
        return key, None
    target = ALIASES.get(key)
    if target and target in allowed:
        return target, None
    listing = "、".join(sorted(allowed))
    # 别名认出来了但目标族不在本任务的可用族里：把这条信息写进修复提示词，
    # 比只说“族名不对”更有用（LLM 会知道不是拼写问题）。
    hint = f"（{str(name)!r} 解析为 {target!r}，但该族本次不可用）" if target else ""
    return None, (f"族 {str(name)!r} 不在本次允许的族中{hint}；"
                  f"可用族：{listing}")


def _describe(hp) -> str:
    if isinstance(hp, (UniformFloatHyperparameter, NormalFloatHyperparameter)):
        log = " (log)" if getattr(hp, "log", False) else ""
        return f"float [{hp.lower}, {hp.upper}]{log}"
    if isinstance(hp, (UniformIntegerHyperparameter, NormalIntegerHyperparameter)):
        return f"int [{hp.lower}, {hp.upper}]"
    if isinstance(hp, CategoricalHyperparameter):
        return "one of " + str([str(c) for c in hp.choices if c is not None])
    if isinstance(hp, OrdinalHyperparameter):
        return "one of " + str([str(v) for v in hp.sequence])
    if isinstance(hp, Constant):
        return f"fixed {hp.value}"
    return "unknown"


def coerce_value(hp, value: Any) -> tuple[Any, Optional[str]]:
    """返回 ``(合法值, 错误)``。数值做裁剪，类别只接受精确匹配。"""
    if isinstance(hp, Constant):
        # 常量参数不能改：旧实现静默替换成正确值，会让“LLM 写了某个值”
        # 与实际执行的配置悄悄不一致。按内容比对，不一致直接作废。
        if value == hp.value or str(value) == str(hp.value):
            return hp.value, None
        return None, f"该参数固定为 {hp.value!r}，不能改成 {value!r}"

    if isinstance(hp, (UniformFloatHyperparameter, NormalFloatHyperparameter)):
        if isinstance(value, bool) or value is None:
            return None, f"需要浮点数，收到 {value!r}"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"需要浮点数，收到 {value!r}"
        if not math.isfinite(number):
            return None, f"需要有限浮点数，收到 {value!r}"
        if getattr(hp, "log", False) and number <= 0:
            # 裁剪到 1e-5 会得到毫无意义的点，按设计直接作废。
            return None, f"对数尺度的参数必须 > 0，收到 {number}"
        number = min(float(hp.upper), max(float(hp.lower), number))
        q = getattr(hp, "q", None)
        if q:
            number = min(float(hp.upper),
                         max(float(hp.lower), round(number / q) * q))
        return float(number), None

    if isinstance(hp, (UniformIntegerHyperparameter, NormalIntegerHyperparameter)):
        if isinstance(value, bool) or value is None:
            return None, f"需要整数，收到 {value!r}"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"需要整数，收到 {value!r}"
        if not math.isfinite(number):
            return None, f"需要有限整数，收到 {value!r}"
        return int(round(min(float(hp.upper), max(float(hp.lower), number)))), None

    if isinstance(hp, CategoricalHyperparameter):
        for choice in hp.choices:
            if choice == value or str(choice) == str(value):
                return choice, None
        return None, f"取值 {value!r} 不在允许集合 {_describe(hp)} 中"

    if isinstance(hp, OrdinalHyperparameter):
        for choice in hp.sequence:
            if choice == value or str(choice) == str(value):
                return choice, None
        return None, f"取值 {value!r} 不在允许集合 {_describe(hp)} 中"

    return None, f"不支持的参数类型 {type(hp).__name__}"


def _has_hyperparameter(cs, name: str) -> bool:
    """ConfigSpace 0.6.1 的 ``in`` 会走 ``__getitem__`` 并抛异常，不能直接用。"""
    try:
        cs[name]
    except Exception:  # noqa: BLE001 - 未知参数按“不存在”处理
        return False
    return True


def guard_value(cs, name: str) -> Any:
    """条件参数开关的取值；``False`` 表示该族无法表达（整条作废）。"""
    guard_name = f"{name}_mode"
    if not _has_hyperparameter(cs, guard_name):
        return None
    choices = [str(choice) for choice in getattr(cs[guard_name], "choices", ())]
    if "fraction" in choices:
        return "value" if "value" in choices else "fraction"
    if "value" in choices:
        return "value"
    return False


def build_config(cs, family: str,
                 hyperparameters: Mapping[str, Any]) -> tuple[Optional[dict], list[str]]:
    """构造可执行配置；失败返回 ``(None, 具体错误列表)``。"""
    if not isinstance(hyperparameters, Mapping):
        return None, ["hyperparameters 必须是对象"]
    if not hyperparameters:
        return None, ["hyperparameters 不能为空"]

    prefix = f"{family}__"
    values = {hp.name: hp.default_value for hp in cs.values()}
    values["__choice__"] = family
    errors: list[str] = []
    written: dict[str, Any] = {}

    for raw_name, raw_value in hyperparameters.items():
        short = str(raw_name).strip()
        if short.endswith("_mode"):
            errors.append(f"{short} 是条件开关，由系统自动设置，请删除")
            continue
        name = prefix + short
        if not _has_hyperparameter(cs, name):
            errors.append(f"{short} 不是族 {family} 的参数")
            continue
        coerced, error = coerce_value(cs[name], raw_value)
        if error is not None:
            errors.append(f"{short}: {error}")
            continue
        guard = guard_value(cs, name)
        if guard is False:
            errors.append(f"{short}: 该族的条件开关无法自动设置")
            continue
        if guard is not None:
            values[f"{name}_mode"] = guard
        values[name] = coerced
        written[name] = coerced

    if errors:
        return None, errors

    try:
        # ConfigSpace 1.x 返回 Configuration（自身带合法性检查器），
        # 必须先校验再转 dict——先转 dict 会让 validate_configuration 找不到检查器。
        configuration = deactivate_inactive_hyperparameters(values, cs)
        validate_configuration(configuration)
        executable = dict(configuration)
    except Exception as exc:  # noqa: BLE001 - 非法组合直接作废
        return None, [f"配置无法通过校验：{type(exc).__name__}: {exc}"]

    dropped = [name.split("__", 1)[-1] for name in written
               if name not in executable]
    if dropped:
        return None, [f"参数 {dropped} 被条件开关关闭了，请检查它与其它参数的组合"]
    if executable.get("__choice__") != family:
        return None, [f"族被解析成了 {executable.get('__choice__')!r}"]
    return executable, []


def _short_view(family: str, config: Mapping[str, Any]) -> dict:
    prefix = f"{family}__"
    return {name[len(prefix):]: value for name, value in config.items()
            if name.startswith(prefix) and not name.endswith("_mode")}


def difference(family: str, config: Mapping[str, Any],
               best: Optional[Mapping[str, Any]]) -> tuple[int, list[str]]:
    """与当前最优相比有多少个参数不同（跨族按“对方没有该参数”计为不同）。"""
    if not best or best.get("config") is None:
        return 0, []
    best_family = str(best.get("family") or "")
    mine = _short_view(family, config)
    other = _short_view(best_family, best.get("config") or {})
    names = set(mine) | set(other)
    moved = sorted(name for name in names
                   if name not in mine or name not in other
                   or str(mine[name]) != str(other[name]))
    return len(moved), moved


def novelty_errors(family: str, config: Mapping[str, Any], slot_type: str,
                   best: Optional[Mapping[str, Any]],
                   threshold: int = 3) -> list[str]:
    """槽位约束：``switch`` 必须换族，``explore`` 必须与最优差 ≥threshold 个参数。"""
    slot = str(slot_type or "").strip().lower()
    if best is None or best.get("config") is None:
        return []
    if slot == "switch":
        if family == str(best.get("family") or ""):
            return [f"switch 槽必须换一个族，不能继续用 {family}"]
        return []
    if slot == "explore":
        count, _ = difference(family, config, best)
        if count < int(threshold):
            return [f"explore 槽要求与当前最优至少 {threshold} 个参数不同，"
                    f"当前只有 {count} 个"]
    return []


# 族默认配置的构造与缓存与 KTG-CASH 完全相同，直接复用。
family_default = import_module("baselines.hpo.CASH-CRS-KAMG-v11.ktg_instantiate").family_default
