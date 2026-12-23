"""KRG-CASH 规则表：加载、当前桶判定、单步 ADJUST。

规则表是**离线冻结**的产物（``DATA/Knowledge/kt_cash/v1/rule_table.holdout.json``
+ ``intervals.yaml``）。本模块只做四件事：

1. 读入两张表，按 ``(family, param)`` 建索引；
2. 判断**当前配置**落在哪个桶——包括 ``max_depth_mode="None"`` 这类
   “参数未激活”的情况，此时当前桶是常量桶 ``c:None``；
3. 把一条 ``from→to`` 规则应用到配置上（推进一档，处理守卫参数）；
4. 按任务类型过滤规则（``task_scope`` 与 ``categories_by_task``）。

分桶公式必须与离线构建一致：``intervals.yaml`` 里的 ``edges`` 是
**左闭右开**，末桶含上界，越界值夹到首/末桶。离线侧实现见
``DATA/Knowledge/kt_cash/build/kt_common.py``；两边的契约由
``Methods/_tests/test_krg_cash_rules.py`` 用代表值交叉校验。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from ConfigSpace.util import deactivate_inactive_hyperparameters
from baselines.core.historical_config import validate_configuration

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_RULE_TABLE = ROOT / "DATA" / "Knowledge" / "kt_cash" / "v1" / "rule_table.holdout.json"
DEFAULT_INTERVALS = ROOT / "DATA" / "Knowledge" / "kt_cash" / "intervals.yaml"

# 规则状态对候选排序的权重：conflicted 仍然展示给 LLM（VERIFY 的用途），
# 但默认不参与 ADJUST。
STATUS_WEIGHT = {"confirmed": 1.0, "tentative": 0.55, "conflicted": 0.20, "no_rule": 0.0}


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def choice_key(value: Any) -> str:
    """配置取值 → 规则表里的桶键文本。"""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def numeric_bucket(spec: Mapping[str, Any], value: float) -> int:
    edges = spec["numeric"]["edges"]
    if value < edges[0]:
        return 0
    if value > edges[-1]:
        return len(edges) - 2
    for index in range(len(edges) - 1):
        if edges[index] <= value < edges[index + 1]:
            return index
    return len(edges) - 2


class RuleTable:
    """冻结规则表 + 参数区间定义。"""

    def __init__(self, payload: Mapping[str, Any], intervals: Mapping[str, Any]):
        self.payload = dict(payload)
        self.intervals = dict(intervals)
        self.rules: list[dict] = list(payload.get("rules") or [])
        self.conditions: dict[str, dict] = dict(payload.get("conditions") or {})
        self._index: dict[tuple[str, str], list[dict]] = {}
        for rule in self.rules:
            self._index.setdefault((rule["family"], rule["param"]), []).append(rule)
        self._by_id = {rule["rule_id"]: rule for rule in self.rules}

    # ── 加载 ──────────────────────────────────────────────────────────
    @classmethod
    def load(cls, rule_table_path: Optional[str | Path] = None,
             intervals_path: Optional[str | Path] = None) -> "RuleTable":
        table_path = Path(rule_table_path or DEFAULT_RULE_TABLE)
        interval_path = Path(intervals_path or DEFAULT_INTERVALS)
        if not table_path.is_file():
            raise FileNotFoundError(
                f"KRG-CASH 规则表不存在: {table_path}；"
                "请先运行 DATA/Knowledge/kt_cash/build/build_rule_table.py")
        if not interval_path.is_file():
            raise FileNotFoundError(f"KRG-CASH 参数区间不存在: {interval_path}")
        with table_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        import yaml

        with interval_path.open("r", encoding="utf-8") as stream:
            intervals = yaml.safe_load(stream) or {}
        return cls(payload, intervals)

    # ── 查询 ──────────────────────────────────────────────────────────
    def spec(self, family: str, param: str) -> Optional[dict]:
        entry = (self.intervals.get("families") or {}).get(family) or {}
        return (entry.get("params") or {}).get(param)

    def rule(self, rule_id: str) -> Optional[dict]:
        return self._by_id.get(rule_id)

    def families(self) -> list[str]:
        return sorted((self.intervals.get("families") or {}))

    def _task_allows(self, rule: Mapping[str, Any], task_type: str) -> bool:
        scope = rule.get("task_scope") or []
        return not scope or task_type in scope

    def _categories(self, spec: Mapping[str, Any], task_type: str) -> list[str]:
        by_task = spec.get("categories_by_task") or {}
        if task_type in by_task:
            return list(by_task[task_type])
        return list(spec.get("categories") or [])

    def rules_for(self, family: str, task_type: str) -> list[dict]:
        """某算法族在当前任务下可用的全部规则（含条件规则）。"""
        return [rule for (fam, _param), rules in self._index.items() if fam == family
                for rule in rules if self._task_allows(rule, task_type)]

    def params_for(self, family: str, task_type: str) -> list[str]:
        entry = self.spec_family(family)
        return [name for name, spec in (entry.get("params") or {}).items()
                if task_type in (spec.get("task_scope") or [task_type])]

    def spec_family(self, family: str) -> dict:
        return (self.intervals.get("families") or {}).get(family) or {}

    # ── 当前桶 ────────────────────────────────────────────────────────
    def current_bucket(self, family: str, param: str, config: Mapping[str, Any],
                       task_type: str) -> Optional[str]:
        """当前配置在该参数上的桶键；参数未激活时返回常量桶或 ``None``。"""
        spec = self.spec(family, param)
        if spec is None:
            return None
        guard = spec.get("guard")
        if guard:
            guard_name = f"{family}__{guard['param']}"
            raw = config.get(guard_name)
            if raw is None:
                return None
            key = choice_key(raw)
            allowed = [str(value) for value in guard.get("values") or []]
            if key not in allowed:
                if spec.get("kind") == "mixed":
                    return f"c:{key}"
                return None
        hp_name = f"{family}__{param}"
        value = config.get(hp_name)
        if value is None:
            return None
        kind = spec.get("kind")
        if kind in {"categorical", "mixed"}:
            key = choice_key(value)
            categories = self._categories(spec, task_type)
            if kind == "categorical" or key in categories:
                return f"c:{key}"
        number = _as_float(value)
        if number is None:
            return None
        return f"b{numeric_bucket(spec, number)}"

    def bucket_label(self, family: str, param: str, key: str) -> str:
        spec = self.spec(family, param) or {}
        if key.startswith("c:"):
            return key[2:]
        labels = (spec.get("numeric") or {}).get("labels") or []
        index = int(key[1:])
        return labels[index] if index < len(labels) else key

    def condition_bucket(self, dimension: str, value: Optional[float]) -> Optional[str]:
        """按 ``rule_table.json`` 里的切点把当前任务的元特征分到条件层。"""
        spec = self.conditions.get(dimension) or {}
        cuts = spec.get("cuts") or []
        labels = spec.get("labels") or []
        if not cuts or value is None or value <= 0:
            return None
        log_value = math.log10(float(value))
        for index, cut in enumerate(cuts):
            if log_value <= cut:
                return labels[index] if index < len(labels) else None
        return labels[-1] if labels else None

    # ── 候选 ──────────────────────────────────────────────────────────
    def candidates_for(self, family: str, config: Mapping[str, Any], task_type: str,
                       effects: Mapping[str, float], min_effect: float = 0.02,
                       condition: Optional[str] = None,
                       limit: Optional[int] = None) -> list[dict]:
        """当前配置上“推进一档”的规则候选。

        ``effects`` 是账本给出的收缩效应 ``{rule_id: E}``；``E <= min_effect``
        的规则不产生 ADJUST——方向不明时宁可不动。``condition`` 用于筛掉
        与当前任务元特征不符的条件规则。
        """
        result = []
        # 同一 (family, param, 区间对) 可能同时存在无条件规则和命中的条件规则；
        # 条件规则优先，避免两条同义候选同时进池。
        conditional_bases = {rule["rule_id"].split("@", 1)[0] for rule in self.rules
                             if rule.get("condition") and rule["condition"] == condition}
        for (fam, param), rules in self._index.items():
            if fam != family:
                continue
            current = self.current_bucket(family, param, config, task_type)
            if current is None:
                continue
            for rule in rules:
                if not self._task_allows(rule, task_type):
                    continue
                # no_rule = 证据不足（支持数据集不够或效应低于离线阈值），
                # 不产生任何动作；conflicted 保留，供策略层降级成 VERIFY。
                if rule.get("status") == "no_rule":
                    continue
                if rule.get("condition"):
                    if condition is None or rule["condition"] != condition:
                        continue
                elif rule["rule_id"] in conditional_bases:
                    continue
                effect = float(effects.get(rule["rule_id"], rule.get("effect_z") or 0.0))
                # 规则只存一个方向（from→to）的带符号效应。当前配置已经在 to
                # 桶时，“回到 from”方向的效应是 -effect；否则末桶永远没有可用
                # 的逆向动作。
                if rule["from_bucket"] == current:
                    position, target = "advance", rule["to_bucket"]
                elif rule["to_bucket"] == current:
                    position, target, effect = "at_target", rule["from_bucket"], -effect
                else:
                    continue
                if effect <= min_effect:
                    continue
                result.append({
                    "rule_id": rule["rule_id"],
                    "rule": rule,
                    "family": family,
                    "param": param,
                    "current_bucket": current,
                    "current_label": self.bucket_label(family, param, current),
                    "target_bucket": target,
                    "target_label": self.bucket_label(family, param, target),
                    "effect": effect,
                    "status": rule.get("status", "no_rule"),
                    "support": rule.get("support_datasets", 0),
                    "consistency": rule.get("sign_consistency", 0.0),
                    "position": position,
                    "condition": rule.get("condition", ""),
                })
        result.sort(key=lambda item: (
            -abs(item["effect"]) * STATUS_WEIGHT.get(item["status"], 0.0),
            item["position"] != "advance",
            -item["support"]), )
        seen: set[str] = set()
        unique = []
        for item in result:
            if item["rule_id"] in seen:
                continue
            seen.add(item["rule_id"])
            unique.append(item)
        return unique[:limit] if limit else unique

    # ── 应用 ──────────────────────────────────────────────────────────
    def _resolve_choice(self, cs, name: str, key: str):
        hp = cs[name]
        for choice in getattr(hp, "choices", []):
            if choice_key(choice) == str(key):
                return choice
        return None

    def apply_rule(self, family: str, param: str, target_bucket: str,
                   config: Mapping[str, Any], cs) -> Optional[dict]:
        """把配置在该参数上推进到 ``target_bucket``，返回可执行配置。"""
        spec = self.spec(family, param)
        if spec is None:
            return None
        values = dict(config)
        guard = spec.get("guard")
        guard_name = f"{family}__{guard['param']}" if guard else None
        hp_name = f"{family}__{param}"
        try:
            if target_bucket.startswith("c:"):
                category = target_bucket[2:]
                if guard_name and str(spec.get("kind")) == "mixed":
                    choice = self._resolve_choice(cs, guard_name, category)
                    if choice is None:
                        return None
                    values[guard_name] = choice
                else:
                    choice = self._resolve_choice(cs, hp_name, category)
                    if choice is None:
                        return None
                    values[hp_name] = choice
            else:
                index = int(target_bucket[1:])
                numeric = spec["numeric"]
                representative = numeric["representative"][index]
                if numeric.get("integer"):
                    representative = int(round(float(representative)))
                hp = cs[hp_name]
                if not hp.is_legal(representative):
                    representative = hp.default_value
                values[hp_name] = representative
                if guard_name and str(spec.get("kind")) == "mixed":
                    first = str((guard.get("values") or ["value"])[0])
                    choice = self._resolve_choice(cs, guard_name, first)
                    if choice is None:
                        return None
                    values[guard_name] = choice
            complete = {hp.name: hp.default_value for hp in cs.values()}
            complete.update(values)
            executable = deactivate_inactive_hyperparameters(complete, cs)
            validate_configuration(executable)
        except (KeyError, TypeError, ValueError):
            return None
        return dict(executable)

    # ── 诊断 ──────────────────────────────────────────────────────────
    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for rule in self.rules:
            bucket = "conditional" if rule.get("condition") else rule.get("status", "?")
            counts[bucket] = counts.get(bucket, 0) + 1
        values = [abs(float(rule.get("effect_z") or 0.0))
                  for rule in self.rules if not rule.get("condition")]
        values.sort()
        return {
            "rule_table": self.payload.get("dataset_scope", "unknown"),
            "n_rules": len(self.rules),
            "n_families": len(self.families()),
            "counts": counts,
            "median_abs_effect": (values[len(values) // 2] if values else 0.0),
            "conditions": sorted(self.conditions),
        }


def load(config_path: Optional[str] = None,
         intervals_path: Optional[str] = None) -> RuleTable:
    return RuleTable.load(config_path, intervals_path)


def usable_rules(table: RuleTable, task_type: str,
                 statuses: Iterable[str] = ("confirmed", "tentative")) -> list[dict]:
    """按任务与状态筛出可参与 ADJUST 的规则。"""
    wanted = set(statuses)
    return [rule for rule in table.rules
            if table._task_allows(rule, task_type) and rule.get("status") in wanted]
