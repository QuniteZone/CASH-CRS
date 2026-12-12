"""KT-CASH 离线知识层公共工具。

本模块只做**纯统计分析**所需的两件事：

1. 从共享搜索空间自动导出每个算法族的**参数区间定义**
   （``intervals.yaml`` 的结构），保证离线分桶与在线 ``ADJUST`` 使用同一套
   边界和代表值；
2. 提供分桶、代表值、区间对、规则 ID 等纯函数。

这里不读取知识库、不训练模型、不调用 LLM。知识库统计逻辑在
``build_rule_table.py``，区间导出入口在 ``derive_intervals.py``。

目录层级：本文件位于 ``DATA/Knowledge/kt_cash/build/``，
``parents[4]`` 才是项目根目录（``Config/``、``Methods/`` 所在位置）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

ROOT = Path(__file__).resolve().parents[4]
SHARED = ROOT / "Methods" / "_shared"
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

import yaml  # noqa: E402

INTERVALS_PATH = ROOT / "DATA" / "Knowledge" / "kt_cash" / "intervals.yaml"

# 23 个规范族：分类 22 + 回归 18 的并集。成员资格始终来自 core 的模型
# 注册表，这里不做第二份硬编码清单。
TASK_TYPES = ("classification", "regression")


# ══════════════════════════════════════════════════════════════════════════
#  YAML / 路径
# ══════════════════════════════════════════════════════════════════════════

def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 根节点必须是映射: {path}")
    return data


def dump_yaml(data: Mapping[str, Any], path: str | Path, header: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        if header:
            for line in header.strip().splitlines():
                stream.write(f"# {line}\n")
            stream.write("\n")
        yaml.safe_dump(dict(data), stream, sort_keys=False,
                       allow_unicode=True, default_flow_style=False)
    return path


# ══════════════════════════════════════════════════════════════════════════
#  算法族与搜索空间
# ══════════════════════════════════════════════════════════════════════════

def family_task_types() -> dict[str, list[str]]:
    """返回 ``{family: [task_type, ...]}``，覆盖全部 23 个规范族。"""
    from baselines.core.models import get_all_model_names

    mapping: dict[str, list[str]] = {}
    for task in TASK_TYPES:
        for name in get_all_model_names(task):
            mapping.setdefault(name, [])
            if task not in mapping[name]:
                mapping[name].append(task)
    return {name: mapping[name] for name in sorted(mapping)}


def family_subspaces() -> dict[str, dict[str, Any]]:
    """``{family: {task_type: ConfigurationSpace}}``（无条件子空间）。"""
    from baselines.core.search_space import _build_model_subspace

    result: dict[str, dict[str, Any]] = {}
    for family, tasks in family_task_types().items():
        result[family] = {task: _build_model_subspace(family, task) for task in tasks}
    return result


def _condition_guards(cs) -> dict[str, dict[str, Any]]:
    """从 ConfigSpace 条件自动推导 ``{child: {guard_param, values}}``。

    目标参数字典里的 ``*_mode`` 转义参数不需要单独建规则：它只是决定
    父参数是否激活，因此把守卫条件折叠进父参数的 ``guard`` 字段。
    """
    guards: dict[str, dict[str, Any]] = {}
    for condition in cs.get_conditions():
        child = getattr(condition, "child", None)
        parent = getattr(condition, "parent", None)
        if child is None or parent is None:
            continue
        values = getattr(condition, "values", None)
        if values is None:
            value = getattr(condition, "value", None)
            values = [value]
        entry = guards.setdefault(child.name, {"param": parent.name, "values": []})
        if entry["param"] != parent.name:
            # 多个守护参数（例如 libsvm degree 只受 kernel 控制，不会出现）
            # 时保留第一个：分桶规则只支持单守护，其余情况降级为 no_rule。
            continue
        for value in values:
            if value not in entry["values"]:
                entry["values"].append(value)
    return guards


def _is_helper(name: str, candidates: Iterable[str]) -> bool:
    """``max_depth_mode`` 之类的辅助参数：由父参数的 guard 表达。"""
    return name.endswith("_mode") and name[: -len("_mode")] in set(candidates)


def _use_log_scale(lower: float, upper: float, declared_log: bool) -> bool:
    """决定分桶用对数还是线性尺度。

    ``declared_log`` 来自共享搜索空间的声明，优先采纳。对**未声明对数**但
    跨度极大的参数（``min_samples_leaf`` 1–200、``max_leaf_nodes`` 2–65536），
    线性等分会把几乎所有历史取值压进第一桶，规则无从估计，因此改为对数
    分桶。上界不超过 1 的比例型参数（``max_features``、``subsample``）保持
    线性，避免 1e-6 下界把有效区间挤到最右端。
    """
    if declared_log and lower > 0:
        return True
    return lower > 0 and upper > 1.0 and upper / lower >= 20.0


def _numeric_edges(lower: float, upper: float, buckets: int, log: bool,
                   integer: bool) -> list[float]:
    """在参数自身尺度上等距切分，返回 ``buckets + 1`` 个边界。"""
    if not (math.isfinite(lower) and math.isfinite(upper)) or upper <= lower:
        return []
    if log and lower > 0:
        lo, hi = math.log(lower), math.log(upper)
        raw = [math.exp(lo + (hi - lo) * i / buckets) for i in range(buckets + 1)]
    else:
        raw = [lower + (upper - lower) * i / buckets for i in range(buckets + 1)]
    edges = [raw[0]]
    for value in raw[1:]:
        if integer:
            value = float(round(value))
        if value > edges[-1]:
            edges.append(float(value))
    if integer:
        edges[0] = float(math.ceil(lower))
        edges[-1] = float(math.floor(upper))
    if len(edges) < 3:
        return []
    return edges


def _representatives(edges: list[float], scale: str, integer: bool,
                     lower: float, upper: float) -> list[float]:
    """每个区间的代表值：在线 ``ADJUST`` 推进一档时实际写入的数值。

    对数参数取几何中点，线性参数取算术中点；整数参数取整并夹到区间内，
    保证代表值既合法又仍落在同一桶里。
    """
    reps: list[float] = []
    for index in range(len(edges) - 1):
        left, right = edges[index], edges[index + 1]
        last = index == len(edges) - 2
        if scale == "log" and left > 0 and right > 0:
            value = math.sqrt(left * right)
        else:
            value = (left + right) / 2.0
        if integer:
            value = float(round(value))
            low = float(math.ceil(left))
            high = float(math.floor(right - 1e-9)) if not last else float(math.floor(right))
            if high < low:
                high = low
            value = min(max(value, low), high)
        value = min(max(value, lower), upper)
        reps.append(float(value))
    return reps


def _labels(edges: list[float], integer: bool) -> list[str]:
    labels = []
    for index in range(len(edges) - 1):
        left, right = edges[index], edges[index + 1]
        last = index == len(edges) - 2
        bracket = "]" if last else ")"
        if integer:
            labels.append(f"[{int(left)},{int(right)}{bracket}")
        else:
            labels.append(f"[{left:.4g},{right:.4g}{bracket}")
    return labels


def _choice_key(value: Any) -> str:
    """把 ConfigSpace 的类别取值映射为稳定的字符串键。"""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def build_param_specs(cs, buckets: int = 5) -> dict[str, dict[str, Any]]:
    """把一个子空间转换成参数区间定义。

    * 数值参数 → ``kind: numeric``，带 ``scale / edges / labels / representative``；
    * 类别参数 → ``kind: categorical``，带 ``categories``；
    * 被 ``*_mode`` 辅助参数守卫的数值参数 → ``kind: mixed``：数值部分 +
      ``categories``（即守卫参数的**其余**取值，如 ``max_depth`` 的 ``None``）；
    * 被真实类别参数守卫的数值参数（``degree`` ← ``kernel``）→ ``kind: numeric``
      加 ``guard``；
    * ``Constant`` / ``UnParametrizedHyperparameter`` / 辅助 ``*_mode`` 不建规则。
    """
    from ConfigSpace.hyperparameters import (
        CategoricalHyperparameter,
        IntegerHyperparameter,
        UniformFloatHyperparameter,
        UniformIntegerHyperparameter,
    )

    names = [hp.name for hp in cs.get_hyperparameters()]
    by_name = {hp.name: hp for hp in cs.get_hyperparameters()}
    guards = _condition_guards(cs)
    specs: dict[str, dict[str, Any]] = {}
    for hp in cs.get_hyperparameters():
        name = hp.name
        if name == "__choice__" or _is_helper(name, names):
            continue
        if not isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter,
                               IntegerHyperparameter, CategoricalHyperparameter)):
            continue
        guard = guards.get(name)
        spec: dict[str, Any] = {}
        if isinstance(hp, CategoricalHyperparameter):
            categories = [_choice_key(choice) for choice in hp.choices]
            if len(categories) < 2:
                continue
            spec.update(kind="categorical", categories=categories,
                        default=_choice_key(hp.default_value), guard=None)
            specs[name] = spec
            continue
        integer = isinstance(hp, (UniformIntegerHyperparameter, IntegerHyperparameter))
        lower, upper = float(hp.lower), float(hp.upper)
        scale_log = _use_log_scale(lower, upper, bool(getattr(hp, "log", False)))
        edges = _numeric_edges(lower, upper, buckets, scale_log, integer)
        if len(edges) < 3:
            continue
        spec.update(kind="numeric", categories=None, guard=None)
        numeric = {
            "scale": "log" if scale_log else "linear",
            "edges": edges,
            "labels": _labels(edges, integer),
            # _representatives 的第二个参数是缩放名字符串（"log"/"linear"），
            # 之前误传布尔值，导致对数参数也用了算术中点：例如 xgboost
            # learning_rate 的 [0.158,3.98) 代表值成了 2.07，在线评估直接
            # 发散（NaN/Inf）。这里传字符串，对数桶取几何中点（0.794）。
            "representative": _representatives(
                edges, "log" if scale_log else "linear", integer, lower, upper),
            "integer": integer,
            "lower": lower,
            "upper": upper,
            "default": float(hp.default_value),
        }
        if guard is not None:
            spec["guard"] = {"param": guard["param"],
                             "values": [_choice_key(value) for value in guard["values"]]}
            guard_hp = by_name.get(guard["param"])
            if guard["param"].endswith("_mode") and guard_hp is not None:
                # ``*_mode`` 辅助参数的其余取值等价于“该参数取常量”的类别桶。
                allowed = {_choice_key(value) for value in guard["values"]}
                extras = [_choice_key(choice) for choice in getattr(guard_hp, "choices", [])
                          if _choice_key(choice) not in allowed]
                if extras:
                    spec.update(kind="mixed", categories=extras)
        spec["numeric"] = numeric
        specs[name] = spec
    return specs


def derive_interval_spec(buckets: int = 5) -> dict[str, Any]:
    """导出全部算法族的参数区间定义（``intervals.yaml`` 的内容）。"""
    families = family_task_types()
    subspaces = family_subspaces()
    payload: dict[str, Any] = {
        "version": 1,
        "buckets": buckets,
        "description": (
            "KT-CASH 参数区间定义：由共享搜索空间自动导出，"
            "离线分桶与在线 ADJUST 共用同一套边界与代表值。"
        ),
        "families": {},
    }
    for family in sorted(families):
        per_task: dict[str, dict[str, Any]] = {}
        for task, cs in subspaces[family].items():
            per_task[task] = build_param_specs(cs, buckets=buckets)

        merged: dict[str, dict[str, Any]] = {}
        skipped: dict[str, str] = {}
        for task, specs in per_task.items():
            for param, spec in specs.items():
                if param not in merged:
                    merged[param] = {**spec, "task_scope": task,
                                     "categories_by_task": {task: spec.get("categories")}}
                    continue
                current = merged[param]
                same_numeric = (
                    (current.get("numeric") or {}).get("edges")
                    == (spec.get("numeric") or {}).get("edges")
                    and current.get("kind") == spec.get("kind")
                )
                if not same_numeric:
                    skipped[param] = "分类/回归子空间边界不同，不建跨任务规则"
                    continue
                current["task_scope"] = "shared"
                current["categories_by_task"][task] = spec.get("categories")
        for param in skipped:
            merged.pop(param, None)

        for param, spec in merged.items():
            scope = spec["task_scope"]
            per_task_categories = {
                task: values for task, values in spec.get("categories_by_task", {}).items()
                if values is not None
            }
            spec.pop("categories_by_task", None)
            spec["task_scope"] = ([scope] if scope != "shared"
                                  else list(families[family]))
            if per_task_categories and len({tuple(values) for values in per_task_categories.values()}) > 1:
                spec["categories_by_task"] = per_task_categories
                union: list[str] = []
                for values in per_task_categories.values():
                    for value in values:
                        if value not in union:
                            union.append(value)
                spec["categories"] = union

        payload["families"][family] = {
            "task_types": families[family],
            "params": merged,
            "skipped_params": skipped,
        }
    return payload



# ══════════════════════════════════════════════════════════════════════════
#  分桶
# ══════════════════════════════════════════════════════════════════════════

# 同名历史别名：只收录“语义等价、只是改了名字”的取值。
_CATEGORY_ALIASES = {
    "deviance": "log_loss",
    "log": "log_loss",
    "squared": "squared_error",
    "mse": "squared_error",
    "mae": "absolute_error",
}


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def numeric_bucket(spec: Mapping[str, Any], value: float) -> Optional[int]:
    """返回数值参数所属的桶下标；越界值夹到首/末桶。"""
    edges = spec["numeric"]["edges"]
    if not edges:
        return None
    if value < edges[0] or value > edges[-1]:
        # 明显越界通常意味着历史记录与目标空间语义不同（例如 HPOBench 的
        # max_features 指数）。夹紧而不是丢弃，保持覆盖，但在证据里记一条。
        return 0 if value < edges[0] else len(edges) - 2
    for index in range(len(edges) - 1):
        if edges[index] <= value < edges[index + 1]:
            return index
    return len(edges) - 2


def bucket_key(spec: Mapping[str, Any], value: Any) -> Optional[str]:
    """把原始历史值映射为桶键：``b3`` 或 ``c:sqrt``。

    只做**同名历史别名**的归一（``deviance``→``log_loss``、``0/1``→
    ``False/True``）；语义确实不同的取值（历史 ``exponential`` 损失）不映射，
    直接丢弃，避免把两种损失混进同一个桶。
    """
    kind = spec.get("kind")
    categories = spec.get("categories") or []
    if kind in {"categorical", "mixed"}:
        text = value if isinstance(value, str) else _choice_key(value)
        if text not in categories:
            alias = _CATEGORY_ALIASES.get(str(text))
            if alias in categories:
                text = alias
            elif isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and value in (0, 1) and "True" in categories and "False" in categories:
                text = "True" if value else "False"
        if text in categories:
            return f"c:{text}"
        if kind == "categorical":
            return None
    number = _as_float(value)
    if number is not None:
        index = numeric_bucket(spec, number)
        return None if index is None else f"b{index}"
    return None


def bucket_label(spec: Mapping[str, Any], key: str) -> str:
    if key.startswith("c:"):
        return key[2:]
    index = int(key[1:])
    labels = spec.get("numeric", {}).get("labels") or []
    return labels[index] if index < len(labels) else key


def bucket_representative(spec: Mapping[str, Any], key: str) -> Any:
    """桶的代表值：类别桶返回类目，数值桶返回数值。"""
    if key.startswith("c:"):
        return key[2:]
    index = int(key[1:])
    return spec["numeric"]["representative"][index]


def iter_bucket_pairs(spec: Mapping[str, Any]) -> list[tuple[str, str]]:
    """规则对应的区间对。

    数值参数只建**相邻**区间对：在线动作是“推进一档”，跨两档的效应无法
    由一次评估验证。类别参数两两配对（无顺序可言）。
    """
    kind = spec.get("kind")
    pairs: list[tuple[str, str]] = []
    if kind in {"numeric", "mixed"}:
        edges = spec.get("numeric", {}).get("edges") or []
        for index in range(max(0, len(edges) - 2)):
            pairs.append((f"b{index}", f"b{index + 1}"))
    if kind in {"categorical", "mixed"}:
        categories = [f"c:{value}" for value in spec.get("categories", [])]
        for index, left in enumerate(categories):
            for right in categories[index + 1:]:
                pairs.append((left, right))
    return pairs


def rule_id(family: str, param: str, pair: tuple[str, str]) -> str:
    return f"{family}|{param}|{pair[0]}>{pair[1]}"


def parse_rule_id(value: str) -> tuple[str, str, str, str]:
    family, param, move = value.split("|", 2)
    source, target = move.split(">", 1)
    return family, param, source, target


def load_intervals(path: str | Path = INTERVALS_PATH) -> dict[str, Any]:
    payload = load_yaml(path)
    families = payload.get("families")
    if not isinstance(families, dict) or not families:
        raise ValueError(f"intervals.yaml 没有 families: {path}")
    return payload


def param_spec(intervals: Mapping[str, Any], family: str,
               param: str) -> Optional[dict[str, Any]]:
    return ((intervals.get("families") or {}).get(family) or {}).get(
        "params", {}).get(param)


def invert_normalization(normalized: float, stats: Mapping[str, Any],
                         clip_min: float = 0.0, clip_max: float = 1.0) -> Optional[float]:
    """把知识库里的归一化元特征反解回原始量纲。

    知识库构建流程是 ``symlog → IQR 截断 → MinMax``；``Normalization_Stats_iqr.json``
    保存了 symlog 空间里的 ``lower/upper`` 与 ``raw_min/raw_max``。这里按同一
    公式反解，用于 (a) HPOBench 的 max_features 指数换算，(b) 条件规则的行数。
    归一化值被截断在边界时反解只能得到饱和值，调用方需知道这一点。
    """
    if stats is None:
        return None
    number = _as_float(normalized)
    if number is None:
        return None
    lower, upper = float(stats.get("lower", 0.0)), float(stats.get("upper", 0.0))
    if upper <= lower:
        return float(stats.get("raw_min", 0.0))
    clamped = min(max(number, clip_min), clip_max)
    compressed = clamped * (upper - lower) + lower
    value = math.copysign(math.expm1(abs(compressed)), compressed)
    raw_min = float(stats.get("raw_min", value))
    raw_max = float(stats.get("raw_max", value))
    return min(max(value, raw_min), raw_max)
