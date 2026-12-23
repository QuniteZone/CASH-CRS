"""KT-CASH 每轮候选池与选择策略。

一轮 = ``n_candidates_per_round`` 条待评估配置，默认 4 条：

* 2 条**规则驱动**（ADJUST，或证据不足时的 VERIFY）；
* 1 条**跨族跳转**（JUMP，换到推荐队列里另一个算法族）；
* 1 条**探索**（EXPLORE，随机配置，保证不偏离随机搜索的可比基线）。

LLM 只在这张候选表上做选择（``KT-CASH/llm.py``）。LLM 不可用、输出非法、
或命中消融开关时，用确定性贪心顺序补位，保证 50 次预算一定跑满。

消融开关（``method_options.ablation``）：

* ``none``：完整方案；
* ``no_knowledge``：不用规则表、不调用 LLM，四条全部随机/队列配置；
* ``no_llm``：规则表照用，但用贪心排序代替 LLM 选择；
* ``shuffle_rules``：结构不变，把 ``effect_z`` 在规则之间随机置换（检验
  “方向信息”本身是否有用）；
* ``family_only``：只保留 JUMP 与 EXPLORE，不做参数级 ADJUST。
"""
from __future__ import annotations

import json
import random
from typing import Any, Iterable, Mapping, Optional, Sequence

from ConfigSpace.util import deactivate_inactive_hyperparameters
from baselines.core.historical_config import validate_configuration

from importlib import import_module

_rules_module = import_module("baselines.hpo.CASH-CRS-KAMG-v10.kt_rules")
RuleTable = _rules_module.RuleTable

ABLATIONS = ("none", "no_knowledge", "no_llm", "shuffle_rules", "family_only")
STATUS_WEIGHT = _rules_module.STATUS_WEIGHT


def config_family(config: Mapping[str, Any]) -> str:
    return str(config.get("__choice__", ""))


def fingerprint(config: Mapping[str, Any]) -> str:
    return json.dumps(dict(config), sort_keys=True, default=str)


def family_default(family: str, cs) -> Optional[dict]:
    """某算法族的默认配置（未激活参数由 ConfigSpace 条件去掉）。"""
    try:
        values = {hp.name: hp.default_value for hp in cs.values()}
        values["__choice__"] = family
        executable = deactivate_inactive_hyperparameters(values, cs)
        validate_configuration(executable)
    except Exception:  # noqa: BLE001 - 默认配置不可用时跳过该族
        return None
    return dict(executable)


def random_config(cs, rng: random.Random, excluded: set[str],
                  retries: int = 40) -> Optional[dict]:
    for _ in range(retries):
        try:
            config = cs.sample_configuration()
        except Exception:  # noqa: BLE001
            return None
        executable = dict(config)
        if fingerprint(executable) not in excluded:
            return executable
    return None


def perturb_config(config: Mapping[str, Any], cs, rng: random.Random,
                   excluded: set[str], retries: int = 30) -> Optional[dict]:
    """在最优配置上随机扰动一个数值参数（探索名额的兜底）。"""
    numeric = [hp for hp in cs.values()
               if hp.name.startswith(f"{config_family(config)}__")
               and hasattr(hp, "lower") and hasattr(hp, "upper")]
    if not numeric:
        return None
    for _ in range(retries):
        hp = rng.choice(numeric)
        values = dict(config)
        proposal = cs.sample_configuration()
        # 条件超参数（例如 linear_model__l1_ratio 只在 penalty=l1 时激活）
        # 在采样配置里可能不存在，跳过而不是抛 KeyError。
        # 注意：Configuration.__contains__ 在这个 ConfigSpace 版本里会无限
        # 递归（RecursionError），必须用 keys() 判断。
        if hp.name not in proposal.keys():
            continue
        values[hp.name] = proposal[hp.name]
        try:
            executable = deactivate_inactive_hyperparameters(values, cs)
            validate_configuration(executable)
        except Exception:  # noqa: BLE001
            continue
        executable = dict(executable)
        if fingerprint(executable) not in excluded:
            return executable
    return None


# ══════════════════════════════════════════════════════════════════════════
#  消融
# ══════════════════════════════════════════════════════════════════════════

def apply_ablation(table: RuleTable, ablation: str,
                   rng: random.Random) -> RuleTable:
    """按消融模式返回（可能改写过的）规则表副本。"""
    if ablation not in ABLATIONS:
        raise ValueError(f"未知消融模式 {ablation!r}；可选 {ABLATIONS}")
    if ablation != "shuffle_rules":
        return table
    # 规则字典必须逐条复制：RuleTable 只做 list() 浅拷贝，直接改写
    # shuffled.rules[i] 会连带改掉原始冻结表（同一进程内的下一次运行）。
    payload = dict(table.payload)
    payload["rules"] = [dict(rule) for rule in table.rules]
    shuffled = RuleTable(payload, table.intervals)
    effects = [float(rule.get("effect_z") or 0.0) for rule in shuffled.rules]
    rng.shuffle(effects)
    for rule, effect in zip(shuffled.rules, effects):
        rule["effect_z"] = effect
    return shuffled


# ══════════════════════════════════════════════════════════════════════════
#  候选池
# ══════════════════════════════════════════════════════════════════════════

def rule_candidates(table: RuleTable, ledger, config: Mapping[str, Any],
                    task_type: str, condition: Optional[str],
                    min_effect: float, limit: int = 6,
                    include_verify: bool = True) -> list[dict]:
    family = config_family(config)
    if not family:
        return []
    rules = [rule for rule in table.rules if rule["family"] == family]
    effects = ledger.effects(rules)
    items = table.candidates_for(family, config, task_type, effects,
                                 min_effect=min_effect, condition=condition,
                                 limit=None)
    pool = []
    for item in items:
        # advance（当前在 from 桶）与 at_target（当前在 to 桶，反向推进）
        # 都是合法的单参数动作；后者保证末桶仍有可用规则。
        status = ledger.status(item["rule"])
        action = "ADJUST"
        if status.startswith("locally_conflicted") or item["status"] in {
                "tentative", "conflicted"}:
            if not include_verify:
                continue
            action = "VERIFY"
        pool.append({
            "action": action,
            "family": family,
            "param": item["param"],
            "rule_id": item["rule_id"],
            "rule": item["rule"],
            "current_label": item["current_label"],
            "target_label": item["target_label"],
            "target_bucket": item["target_bucket"],
            "effect": item["effect"],
            "support": item["support"],
            "consistency": item["consistency"],
            "status": status,
            "position": item["position"],
            "note": f"{item['current_label']} → {item['target_label']}",
        })
    # 同一参数只保留效应最强的一条，避免一轮里出现两个相反方向的自相矛盾动作。
    chosen: dict[str, dict] = {}
    for item in pool:
        current = chosen.get(item["param"])
        if current is None or abs(item["effect"]) > abs(current["effect"]):
            chosen[item["param"]] = item
    ordered = sorted(chosen.values(),
                     key=lambda item: (-abs(item["effect"])
                                       * STATUS_WEIGHT.get(
                                           str(item["status"]).split("+")[0], 0.3),
                                       -item["support"]))
    return ordered[:limit]


def jump_candidates(families: Iterable[str], table: RuleTable, cs,
                    queue: Sequence[Mapping[str, Any]],
                    queue_used: set[int], evaluated: set[str],
                    attempts: Mapping[str, int], task_type: str,
                    limit: int = 4) -> list[dict]:
    """跨族跳转候选：优先用推荐队列里该族尚未评估的配置。"""
    pool = []
    available = set(families)
    for index, config in enumerate(queue):
        if index in queue_used:
            continue
        family = config_family(config)
        if family not in available:
            continue
        if fingerprint(config) in evaluated:
            continue
        pool.append({
            "action": "JUMP",
            "family": family,
            "config": dict(config),
            "queue_index": index,
            "note": f"推荐队列 #{index}（{family}）尚未评估",
            "attempts": attempts.get(family, 0),
        })
        if len(pool) >= limit * 2:
            break
    seen = {item["family"] for item in pool}
    for family in sorted(families):
        if len(pool) >= limit * 2:
            break
        if family in seen:
            continue
        config = family_default(family, cs)
        if config is None or fingerprint(config) in evaluated:
            continue
        pool.append({
            "action": "JUMP",
            "family": family,
            "config": config,
            "queue_index": None,
            "note": f"{family} 的默认配置（队列中无该族）",
            "attempts": attempts.get(family, 0),
        })
        seen.add(family)
    pool.sort(key=lambda item: (item["attempts"], item["queue_index"] is None,
                                item["queue_index"] or 0))
    return pool[:limit]


def explore_candidates(config: Mapping[str, Any], cs, rng: random.Random,
                       evaluated: set[str], tried: set[str],
                       limit: int = 2) -> list[dict]:
    pool = []
    candidate = perturb_config(config, cs, rng, evaluated)
    if candidate is not None:
        pool.append({"action": "EXPLORE", "family": config_family(candidate),
                     "config": candidate,
                     "note": "在当前最优配置上随机扰动一个参数"})
    candidate = random_config(cs, rng, evaluated)
    if candidate is not None:
        family = config_family(candidate)
        note = ("从未尝试过的算法族" if family not in tried
                else "随机抽样配置")
        pool.append({"action": "EXPLORE", "family": family, "config": candidate,
                     "note": note})
    return pool[:limit]


def assign_ids(pool: Sequence[Mapping[str, Any]]) -> list[dict]:
    return [dict(item, candidate_id=f"C{index}") for index, item in enumerate(pool, 1)]


# ══════════════════════════════════════════════════════════════════════════
#  选择
# ══════════════════════════════════════════════════════════════════════════

def greedy_select(pool: Sequence[Mapping[str, Any]], n_rule: int,
                  n_jump: int) -> list[str]:
    """确定性补位：按候选表原有顺序取满配额。"""
    rules = [item["candidate_id"] for item in pool
             if item["action"] in {"ADJUST", "VERIFY"}]
    jumps = [item["candidate_id"] for item in pool if item["action"] == "JUMP"]
    return rules[:n_rule] + jumps[:n_jump]


def complete_selection(pool: Sequence[Mapping[str, Any]],
                       selected: Iterable[str], n_rule: int,
                       n_jump: int) -> list[str]:
    """校验 LLM 选择并补齐：去掉非法/重复，缺的用贪心顺序补上。"""
    by_id = {item["candidate_id"]: item for item in pool}

    def kind(candidate_id):
        item = by_id.get(candidate_id)
        if item is None:
            return None
        return "rule" if item["action"] in {"ADJUST", "VERIFY"} else "jump"

    chosen: list[str] = []
    counts = {"rule": 0, "jump": 0}
    quotas = {"rule": n_rule, "jump": n_jump}
    for candidate_id in selected:
        candidate_id = str(candidate_id)
        if candidate_id in chosen:
            continue
        bucket = kind(candidate_id)
        if bucket is None or counts[bucket] >= quotas[bucket]:
            continue
        chosen.append(candidate_id)
        counts[bucket] += 1
    for candidate_id in greedy_select(pool, n_rule, n_jump):
        if len(chosen) >= n_rule + n_jump:
            break
        if candidate_id in chosen:
            continue
        bucket = kind(candidate_id)
        if bucket is None or counts[bucket] >= quotas[bucket]:
            continue
        chosen.append(candidate_id)
        counts[bucket] += 1
    # 配额没填满时（例如候选池里没有 JUMP），允许另一类补足总条数。
    for item in pool:
        if len(chosen) >= n_rule + n_jump:
            break
        if item["candidate_id"] not in chosen:
            chosen.append(item["candidate_id"])
    return chosen


def materialize(table: RuleTable, item: Mapping[str, Any],
                config: Mapping[str, Any], cs) -> Optional[dict]:
    """把候选动作变成可执行配置。"""
    if item["action"] in {"ADJUST", "VERIFY"}:
        return table.apply_rule(item["family"], item["param"],
                                item["target_bucket"], config, cs)
    if item["action"] in {"JUMP", "EXPLORE"}:
        candidate = dict(item["config"])
        try:
            complete = {hp.name: hp.default_value for hp in cs.values()}
            complete.update(candidate)
            executable = deactivate_inactive_hyperparameters(complete, cs)
            validate_configuration(executable)
        except Exception:  # noqa: BLE001
            return None
        return dict(executable)
    return None
