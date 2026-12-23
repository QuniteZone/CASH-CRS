"""把 LLM 生成的候选实例化成可执行配置。

输入是 ``Candidate``（模式 + 族 + 底座节点 + edits），输出是共享
``ConfigurationSpace`` 里的合法配置。任何一步失败都返回**明确原因**，
绝不用随机配置静默顶替（实现规划 §4.6）。

实例化顺序：

1. 族默认配置（ConfigSpace 默认值 + ``__choice__``）；
2. 底座节点（``base_node``）的区间组合 → 代表值；
3. 逐条应用 edits（数值档位取代表值，类别档位取合法 choices）；
4. 条件参数随编辑自动置位，未激活参数由 ConfigSpace 删除；
5. 校验：越界截断到最近合法值、类别就近替换，并记录 ``substituted``；
6. 规范化指纹去重与差异度检查。
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional

from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.core.historical_config import validate_configuration


def fingerprint(config: Mapping[str, Any]) -> str:
    return json.dumps(dict(config), sort_keys=True, default=str)


def _choice_key(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def resolve_choice(cs, name: str, key: str):
    hp = cs[name]
    for choice in getattr(hp, "choices", []):
        if _choice_key(choice) == str(key):
            return choice
    return None


# 每个族的默认配置与搜索空间绑定，且在一次运行内不变。ConfigSpace 的
# ``deactivate_inactive_hyperparameters`` 需要遍历全部超参数（约 1 秒），
# 而每轮会多次用到默认配置，按搜索空间缓存一次即可。ConfigurationSpace
# 不可哈希（自定义 __eq__），所以用 id + 身份校验；最多保留 8 个空间。
_DEFAULT_CACHE: dict[int, tuple[Any, dict[str, Optional[dict]]]] = {}


def _cache_for(cs) -> dict:
    entry = _DEFAULT_CACHE.get(id(cs))
    if entry is None or entry[0] is not cs:
        if len(_DEFAULT_CACHE) >= 8:
            _DEFAULT_CACHE.clear()
        entry = (cs, {})
        _DEFAULT_CACHE[id(cs)] = entry
    return entry[1]


def family_default(family: str, cs) -> Optional[dict]:
    cache = _cache_for(cs)
    if family in cache:
        value = cache[family]
        return dict(value) if value is not None else None
    try:
        values = {hp.name: hp.default_value for hp in cs.values()}
        values["__choice__"] = family
        executable = deactivate_inactive_hyperparameters(values, cs)
        validate_configuration(executable)
        cache[family] = dict(executable)
    except Exception:  # noqa: BLE001 - 默认配置不可用时该族不可生成
        cache[family] = None
    value = cache[family]
    return dict(value) if value is not None else None


def apply_combo(family: str, combo: Mapping[str, str], config: Mapping[str, Any],
                landscape, cs) -> tuple[Optional[dict], list[str]]:
    """把区间组合写成具体参数值（数值取代表值，类别取合法 choice）。"""
    values = dict(config)
    notes = []
    for param, bucket in combo.items():
        spec = landscape.spec(family, param)
        if spec is None:
            notes.append(f"{param}:unknown_param")
            continue
        if str(bucket).startswith("c:"):
            key = str(bucket)[2:]
            guard = spec.get("guard")
            if guard and str(spec.get("kind")) == "mixed":
                name = f"{family}__{guard['param']}"
                choice = resolve_choice(cs, name, key)
                if choice is None:
                    notes.append(f"{param}:unknown_choice")
                    continue
                values[name] = choice
            else:
                name = f"{family}__{param}"
                choice = resolve_choice(cs, name, key)
                if choice is None:
                    notes.append(f"{param}:unknown_choice")
                    continue
                values[name] = choice
            continue
        text = str(bucket).strip()
        # LLM 偶尔会把参数名或别的字符串写进 to（实测出现过 "distance"），
        # 直接 int() 会让整个数据集崩掉；这里按“该编辑不可用”处理。
        if len(text) < 2 or text[0] != "b" or not text[1:].isdigit():
            notes.append(f"{param}:invalid_bucket")
            continue
        index = int(text[1:])
        numeric = spec.get("numeric") or {}
        representatives = numeric.get("representative") or []
        if not 0 <= index < len(representatives):
            notes.append(f"{param}:bucket_out_of_range")
            continue
        value = float(representatives[index])
        if numeric.get("integer"):
            value = int(round(value))
        name = f"{family}__{param}"
        hp = cs[name]
        if not hp.is_legal(value):
            value = min(max(value, float(hp.lower)), float(hp.upper))
            if numeric.get("integer"):
                value = int(round(value))
            notes.append(f"{param}:clipped")
        values[name] = value
        guard = spec.get("guard")
        if guard and str(spec.get("kind")) == "mixed":
            guard_name = f"{family}__{guard['param']}"
            first = str((guard.get("values") or ["value"])[0])
            choice = resolve_choice(cs, guard_name, first)
            if choice is not None:
                values[guard_name] = choice
    try:
        complete = {hp.name: hp.default_value for hp in cs.values()}
        complete.update(values)
        executable = deactivate_inactive_hyperparameters(complete, cs)
        validate_configuration(executable)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"validation:{type(exc).__name__}")
        return None, notes
    return dict(executable), notes


def instantiate(candidate, activated: Optional[Mapping[str, Any]], landscape, cs,
                *, evaluated: Optional[set[str]] = None,
                current_combo: Optional[str] = None) -> tuple[Optional[dict], dict]:
    """返回 ``(config, detail)``；config 为 None 时 detail 含失败原因。"""
    detail = {
        "mode": candidate.mode, "family": candidate.family,
        "substituted": [], "notes": [], "base_node": candidate.base_node,
        "distance": None,
    }
    if not landscape.task_ok(candidate.family):
        detail["error"] = f"族 {candidate.family!r} 不支持当前任务"
        return None, detail

    config = family_default(candidate.family, cs)
    if config is None:
        detail["error"] = f"族 {candidate.family!r} 的默认配置不可用"
        return None, detail

    # 底座节点：候选显式给出 → 激活块内最近节点 → 块内记录最多的节点。
    base_combo = None
    if activated is not None:
        key, distance = landscape.nearest_node(
            activated, candidate.base_node or None)
        detail["base_node"] = key
        detail["distance"] = distance
        if key is not None:
            base_combo = activated["nodes"][key]["combo"]
            config, notes = apply_combo(candidate.family, base_combo, config,
                                        landscape, cs)
            detail["notes"].extend(notes)
            if config is None:
                detail["error"] = "底座节点的区间组合无法实例化"
                return None, detail

    base_config = dict(config)
    values: dict[str, Any] = {}
    for edit in candidate.edits:
        spec = landscape.spec(candidate.family, edit.param)
        if spec is None:
            detail["notes"].append(f"{edit.param}:unknown_param")
            continue
        target = edit.target_bucket
        if not target:
            detail["notes"].append(f"{edit.param}:missing_target")
            continue
        # 兜底格式检查：LLM 偶尔把参数名或说明文字写进 to（实测出现过
        # "distance"），这种编辑直接作废，而不是让后续实例化抛异常。
        text = str(target).strip()
        if not ((text.startswith("c:") and len(text) > 2)
                or (text.startswith("b") and text[1:].isdigit())):
            detail["notes"].append(f"{edit.param}:invalid_bucket")
            continue
        values[edit.param] = target
    if not values:
        detail["error"] = "没有可应用的 edits"
        return None, detail

    config, notes = apply_combo(candidate.family, values, config, landscape, cs)
    detail["notes"].extend(notes)
    if config is None:
        detail["error"] = "edits 应用后无法通过 ConfigSpace 校验"
        return None, detail

    detail["substituted"] = list(detail["notes"])

    # 差异度：与底座配置比较，避免“生成了一条等于已有配置的候选”。
    changed = [name for name, value in dict(config).items()
               if name != "__choice__"
               and _choice_key(value) != _choice_key(base_config.get(name))]
    detail["n_changed"] = len(changed)
    if candidate.mode == "explore" and len(changed) < 2:
        detail["error"] = "explore 候选与底座配置的差异不足 2 个参数"
        return None, detail
    if candidate.mode == "same_family_coarse" and len(
            {edit.param for edit in candidate.edits}) < 2:
        detail["error"] = "粗粒度候选的差异不足 2 个参数"
        return None, detail

    if current_combo and candidate.mode.startswith("same_family"):
        combo = landscape.combo_from_config(activated, config) if activated else None
        detail["combo"] = combo
        if combo is not None and combo == current_combo:
            detail["error"] = "同族候选与当前节点落在同一个节点"
            return None, detail

    if evaluated and fingerprint(config) in evaluated:
        detail["error"] = "配置已评估（指纹重复）"
        return None, detail
    return config, detail


def deterministic_fallback(activated: Optional[Mapping[str, Any]], landscape, cs,
                           current_combo: Optional[str],
                           evaluated: Optional[set[str]] = None) -> tuple[Optional[dict], dict]:
    """LLM 候选全部不可用时的地形兜底。

    只在**激活块内**选一条可用边上最好的目标节点，绝不退化成随机配置。
    """
    detail = {"mode": "terrain_fallback", "notes": [], "substituted": []}
    if activated is None or not activated["nodes"]:
        detail["error"] = "没有可用的地形块"
        return None, detail
    family = activated["family"]
    base = family_default(family, cs)
    if base is None:
        detail["error"] = f"族 {family!r} 的默认配置不可用"
        return None, detail
    candidates = []
    for edge in activated["edges"]:
        if not edge.get("usable") or edge["src"] != current_combo:
            continue
        candidates.append(edge)
    candidates.sort(key=lambda edge: -float(edge["dz"]))
    for edge in candidates:
        target = activated["nodes"].get(edge["dst"])
        if target is None:
            continue
        config, notes = apply_combo(family, target["combo"], base, landscape, cs)
        if config is None:
            continue
        if evaluated and fingerprint(config) in evaluated:
            continue
        detail.update(family=family, base_node=edge["dst"], source="edge",
                      expected_dz=edge["dz"], notes=notes)
        return config, detail
    # 没有可用边：按块内平均 z 降序尝试节点，跳过已评估的组合。
    ranked = sorted(activated["nodes"].items(),
                    key=lambda item: (-item[1]["mean_z"], -item[1]["n_records"]))
    for key, node in ranked:
        config, notes = apply_combo(family, node["combo"], base, landscape, cs)
        if config is None:
            continue
        if evaluated and fingerprint(config) in evaluated:
            continue
        detail.update(family=family, base_node=key, source="best_node",
                      notes=notes)
        return config, detail
    detail["error"] = "块内所有节点都已评估或无法实例化"
    return None, detail
