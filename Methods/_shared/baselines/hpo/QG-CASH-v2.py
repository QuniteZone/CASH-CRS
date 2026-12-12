"""QG-CASH v2：在 V5-C 之上加四组**可独立开关**的改进。

V5-C（``QG-CASH.py``）不动：默认配置下 v2 与它逐位相同（见各开关的缺省
值）。v2 只把四个假设做成参数，便于做消融：

1. **选择去偏（A）** ``selection_mode``
   * ``loss_first``（缺省，与 V5-C 相同）：``(1 - accuracy, log_loss)``；
   * ``logloss_first``：分类改按 ``(log_loss, 1 - accuracy)`` 选；
   * ``one_se``：先取最优准确率，再在 ``best + 1 SE`` 的带内按 log_loss 选。
   依据：分类准确率在小验证集上是离散量，100 次 argmin 偏向“碰巧多对两个
   样本”的配置；QG 的分类验证→测试 gap 中位 0.0065，CASH-CRS 只有 0.0037。

2. **队列补位槽（B）** ``queue_slots`` / ``queue_slot_policy``
   在不增加总预算的前提下，把 85 个生成槽里的 ``queue_slots`` 个换成
   “下一条未评估的检索队列配置”（确定性动作，不调用 LLM）。依据：QG 输给
   CASH-CRS 的四个分类数据集，CRS 的最优配置出现在它第 33/33/34/41 次评估，
   而 QG 的 15 条热启动最深只摸到队列第 17 位。
   ``queue_slot_policy``：``even``（全程均匀，缺省）或 ``late``（后半程）。

3. **换族覆盖（C）** ``switch_rule`` / ``family_cap``
   * ``any``（缺省，与 V5-C 相同）：switch 槽在“非最优族”里任选；
   * ``least_evaluated``：只允许评估次数最少的那些族，保证被冷落的族一定
     被再试一次。依据：obesity 上 lightgbm 29 次 / extra_trees 2 次，而
     最终赢家是 extra_trees。
   * ``family_cap``（缺省 0=关闭）：单族累计评估数不得超过 ``cap × 已服务``，
     防止整段预算堆在一个族上。

4. **精修锚点（E）** ``exploit_anchor``
   * ``best``（缺省，与 V5-C 相同）：精修当前验证最优；
   * ``queue``：精修“队列来源的验证最优”，把检索证据引到精修起点上。

槽位配比（D）由 ``cycle_classification`` / ``cycle_regression`` 覆盖，缺省
沿用 V5-C（分类 2:2:1、回归 3:1:1）。值可以是符号列表，也可以是
``"3:1:1"`` 这类比例串（仅支持已实测过的 2:2:1 与 3:1:1）。

5. **两段式预算（默认行为）** ``warm_mode: full_queue``
   * 第一阶段：按 ``queue_index`` 顺序把 CASH-CRS 推荐队列**整条**评估完
     （预算 50 条）；不施加 V5-C 的同族≤2/同源≤2 筛选。
   * 队列全部评估结束之后，才进入第二阶段：剩余预算全部交给 LLM 生成。
   * incumbent（验证集最优配置）从第一条队列配置开始维护，跨阶段延续；
     判据与最终对比表一致——分类 accuracy、回归 r2（等价于 MSE）。
   * ``warm_mode: diverse`` 可退回 V5-C 的 15 条多样性热启动。
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Mapping, Optional

_QG = import_module("baselines.hpo.QG-CASH")
QGCASH = _QG.QGCASH
_SLOTS = import_module("baselines.hpo.QG-CASH.slots")

_SLOT_TYPES = frozenset({"exploit", "switch", "explore"})

# 只承认实测过的两种比例串；其它比例请显式写符号列表，避免“猜一个排布”。
_RATIO_CYCLES = {
    "2:2:1": tuple(_SLOTS.CYCLE_CLASSIFICATION),
    "3:1:1": tuple(_SLOTS.CYCLE_REGRESSION),
}

_SELECTION_MODES = frozenset({"loss_first", "logloss_first", "one_se"})
_SWITCH_RULES = frozenset({"any", "least_evaluated"})
_ANCHORS = frozenset({"best", "queue"})
_POLICIES = frozenset({"even", "late"})
# diverse = V5-C 的 15 条多样性热启动；full_queue = 整条队列严格评估完。
_WARM_MODES = frozenset({"diverse", "full_queue"})
# 晋级门：tie=只在严格更优时替换（并列回队列）；one_se=分类按 1 SE 动态
# margin；relative=按 floor_cost 的相对比例；paired=runner 在同一验证集上
# 对 floor/best 做配对检验（分类 McNemar、回归配对 t），统计量 >= z 才接受。
_PROMOTION_MODES = frozenset({"tie", "one_se", "relative", "paired"})


def _check_choice(name: str, value: Any, choices: frozenset) -> None:
    """取值校验：构造参数与 YAML 两条入口共用，避免拼写错误被静默吞掉。"""
    if value is not None and str(value).strip().lower() not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}；收到 {value!r}")


def least_evaluated(allowed: list[str],
                    counts: Mapping[str, int]) -> list[str]:
    """只保留评估次数最少的族；并列时全部保留（让 LLM 仍有选择空间）。"""
    if not allowed:
        return []
    least = min(int(counts.get(name, 0)) for name in allowed)
    return [name for name in allowed if int(counts.get(name, 0)) == least]


def apply_family_cap(allowed: list[str], counts: Mapping[str, int],
                     names: list[str], cap: float,
                     served: int) -> list[str]:
    """单族累计评估数不得超过 ``cap × 已服务``；全部触顶时退回最少评估族。"""
    if cap <= 0 or served <= 0 or not allowed:
        return allowed
    ceiling = max(2, int(math.ceil(cap * served)))
    roomy = [name for name in allowed
             if int(counts.get(name, 0)) < ceiling]
    if roomy:
        return roomy
    candidates = [name for name in names if name]
    if not candidates:
        return allowed
    return least_evaluated(candidates, counts)


def parse_cycle(raw: Any, task_type: str) -> Optional[tuple[str, ...]]:
    """把 YAML 里的周期配置解析成符号元组；``None`` 表示沿用默认。"""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in _RATIO_CYCLES:
            return _RATIO_CYCLES[text]
        raise ValueError(
            f"cycle 比例串 {raw!r} 未定义；可选 {sorted(_RATIO_CYCLES)}，"
            f"或直接用符号列表（exploit/switch/explore）")
    if isinstance(raw, (list, tuple)):
        cycle = tuple(str(item).strip().lower() for item in raw)
        if not cycle:
            raise ValueError(f"{task_type} 的 cycle 不能为空")
        unknown = [item for item in cycle if item not in _SLOT_TYPES]
        if unknown:
            raise ValueError(
                f"{task_type} 的 cycle 含未知槽位 {unknown}；"
                f"只允许 {sorted(_SLOT_TYPES)}")
        return cycle
    raise ValueError(f"{task_type} 的 cycle 必须是列表或比例串，收到 {raw!r}")


@dataclass
class QGCASHV2(QGCASH):
    """QG-CASH v2：V5-C + 选择去偏 / 队列补位 / 族覆盖 / 精修锚点。"""

    # ── v2 开关（全部可选；缺省值 = V5-C 行为）──
    queue_slots: Optional[int] = None
    queue_slot_policy: Optional[str] = None
    queue_slot_patience: Optional[int] = None
    cycle_classification: Optional[object] = None
    cycle_regression: Optional[object] = None
    switch_rule: Optional[str] = None
    family_cap: Optional[float] = None
    exploit_anchor: Optional[str] = None
    selection_mode: Optional[str] = None
    warm_family_cap: Optional[int] = None
    warm_source_cap: Optional[int] = None
    # "diverse"（V5-C 行为）或 "full_queue"（两段式：整条队列先评估完）。
    warm_mode: Optional[str] = None
    # 晋级门：LLM 配置必须显著优于队列最优才允许替换。
    # tie=并列回队列；one_se=分类按 1 SE；relative=按相对 cost margin。
    promotion_mode: Optional[str] = None
    promotion_margin: Optional[float] = None
    promotion_z: Optional[float] = None

    # ── 运行期状态 ──
    # runner 在数据切分后写入验证集大小；只供数据依赖的晋级门使用。
    _n_val: Optional[int] = field(default=None, init=False, repr=False)
    _qg_v2_patched: bool = field(default=False, init=False, repr=False)
    _qg_queue_slots_used: int = field(default=0, init=False, repr=False)
    _qg_queue_plan: list = field(default_factory=list, init=False, repr=False)
    _qg_queue_plan_set: set = field(default_factory=set, init=False, repr=False)
    _qg_queue_log: list = field(default_factory=list, init=False, repr=False)
    _qg_queue_slot_stale: int = field(default=0, init=False, repr=False)
    _qg_queue_closed: bool = field(default=False, init=False, repr=False)
    _qg_cycles: dict = field(default_factory=dict, init=False, repr=False)
    _qg_warm_family_cap_effective: int = field(default=2, init=False,
                                               repr=False)
    _qg_warm_source_cap_effective: int = field(default=2, init=False,
                                               repr=False)
    _qg_warm_mode_effective: str = field(default="diverse", init=False,
                                         repr=False)
    # incumbent 轨迹：只在验证集最优被刷新时追加，跨队列/LLM 两阶段。
    _qg_incumbent_trail: list = field(default_factory=list, init=False,
                                      repr=False)

    def __post_init__(self):
        super().__post_init__()
        if self.queue_slots is not None and (
                isinstance(self.queue_slots, bool)
                or not isinstance(self.queue_slots, int)
                or self.queue_slots < 0):
            raise ValueError("queue_slots must be a non-negative integer")
        _check_choice("queue_slot_policy", self.queue_slot_policy,
                      _POLICIES)
        if self.queue_slot_patience is not None and (
                isinstance(self.queue_slot_patience, bool)
                or not isinstance(self.queue_slot_patience, int)
                or self.queue_slot_patience < 0):
            raise ValueError("queue_slot_patience must be a non-negative integer")
        _check_choice("switch_rule", self.switch_rule, _SWITCH_RULES)
        _check_choice("exploit_anchor", self.exploit_anchor, _ANCHORS)
        _check_choice("selection_mode", self.selection_mode, _SELECTION_MODES)
        _check_choice("warm_mode", self.warm_mode, _WARM_MODES)
        _check_choice("promotion_mode", self.promotion_mode, _PROMOTION_MODES)
        if self.promotion_margin is not None:
            margin = float(self.promotion_margin)
            if not math.isfinite(margin) or margin < 0:
                raise ValueError("promotion_margin must be a non-negative finite number")
        if self.promotion_z is not None:
            z = float(self.promotion_z)
            if not math.isfinite(z) or z <= 0:
                raise ValueError("promotion_z must be a positive finite number")
        if self.family_cap is not None:
            cap = float(self.family_cap)
            if not 0.0 <= cap <= 1.0:
                raise ValueError("family_cap must be within [0, 1]")
        for name in ("warm_family_cap", "warm_source_cap"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, int)
                                      or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        # 周期在构造期就校验一次，避免跑到中途才因为拼写错误崩掉。
        parse_cycle(self.cycle_classification, "classification")
        parse_cycle(self.cycle_regression, "regression")

    # ══════════════════════════════════════════════════════════════════
    #  设置
    # ══════════════════════════════════════════════════════════════════
    def _stage2_settings(self):
        settings = super()._stage2_settings()
        raw = dict((self._resolved_config or {}).get("second_stage") or {})

        def pick(attr, key, default):
            value = getattr(self, attr)
            return raw.get(key, default) if value is None else value

        queue_slots = int(pick("queue_slots", "queue_slots", 0) or 0)
        if queue_slots < 0:
            raise ValueError("queue_slots must be non-negative")
        self._qg_warm_family_cap_effective = int(
            pick("warm_family_cap", "warm_family_cap", 2))
        self._qg_warm_source_cap_effective = int(
            pick("warm_source_cap", "warm_source_cap", 2))
        self._qg_warm_mode_effective = str(
            pick("warm_mode", "warm_mode", "diverse")).strip().lower()
        promotion_mode = str(
            pick("promotion_mode", "promotion_mode", "tie")).strip().lower()

        settings.update({
            "qg_queue_slots": queue_slots,
            "qg_queue_slot_policy": str(pick(
                "queue_slot_policy", "queue_slot_policy", "even")).lower(),
            "qg_queue_slot_patience": int(pick(
                "queue_slot_patience", "queue_slot_patience", 0) or 0),
            "qg_cycle_classification": pick(
                "cycle_classification", "cycle_classification", None),
            "qg_cycle_regression": pick(
                "cycle_regression", "cycle_regression", None),
            "qg_switch_rule": str(pick(
                "switch_rule", "switch_rule", "any")).lower(),
            "qg_family_cap": float(pick("family_cap", "family_cap", 0) or 0.0),
            "qg_exploit_anchor": str(pick(
                "exploit_anchor", "exploit_anchor", "best")).lower(),
            "qg_selection_mode": str(pick(
                "selection_mode", "selection_mode", "loss_first")).lower(),
            "qg_warm_family_cap": self._qg_warm_family_cap_effective,
            "qg_warm_source_cap": self._qg_warm_source_cap_effective,
            "qg_warm_mode": self._qg_warm_mode_effective,
            "qg_promotion_mode": promotion_mode,
            "qg_promotion_margin": float(pick(
                "promotion_margin", "promotion_margin", 0.0) or 0.0),
            # paired 模式的默认阈值取 97.5% 单侧（z=1.96）；one_se/relative
            # 仍沿用 1.0，保持旧实验可复现。
            "qg_promotion_z": float(pick(
                "promotion_z", "promotion_z",
                1.96 if promotion_mode == "paired" else 1.0)),
        })
        # YAML 是真实实验的主入口，拼写错误必须当场报错（而不是悄悄退回
        # V5-C 行为，让消融实验得出“开关无效”的错误结论）。
        _check_choice("queue_slot_policy", settings["qg_queue_slot_policy"],
                      _POLICIES)
        _check_choice("switch_rule", settings["qg_switch_rule"], _SWITCH_RULES)
        _check_choice("exploit_anchor", settings["qg_exploit_anchor"], _ANCHORS)
        _check_choice("selection_mode", settings["qg_selection_mode"],
                      _SELECTION_MODES)
        _check_choice("warm_mode", settings["qg_warm_mode"], _WARM_MODES)
        _check_choice("promotion_mode", settings["qg_promotion_mode"],
                      _PROMOTION_MODES)
        if settings["qg_promotion_margin"] < 0:
            raise ValueError("promotion_margin must be non-negative")
        if settings["qg_promotion_z"] <= 0:
            raise ValueError("promotion_z must be positive")
        return settings

    # ══════════════════════════════════════════════════════════════════
    #  初始化后的 v2 计划
    # ══════════════════════════════════════════════════════════════════
    def _ensure_stage2(self):
        super()._ensure_stage2()
        if self._qg_v2_patched:
            return
        self._qg_v2_patched = True
        options = self._stage2_options or {}
        total = int(options.get("n_free") or 0)
        planned = min(int(options.get("qg_queue_slots") or 0), max(total, 0))
        self._qg_queue_plan = self._build_queue_plan(
            planned, total, options.get("qg_queue_slot_policy"))
        self._qg_queue_plan_set = set(self._qg_queue_plan)

        task_type = str(self.exp_config.task_type or "")
        cycle = self._qg_cycle(task_type)
        audit = self._stage2_audit
        if isinstance(audit, dict):
            slot_policy = audit.setdefault("slot_policy", {})
            slot_policy["cycle"] = list(cycle)
            slot_policy["source"] = ("v2 override"
                                     if self._has_cycle_override(task_type)
                                     else "V5-C default")
            audit["v2"] = {
                "queue_slots": planned,
                "queue_slot_policy": str(
                    options.get("qg_queue_slot_policy") or "even"),
                "queue_slot_positions": list(self._qg_queue_plan),
                "queue_slot_patience": int(
                    options.get("qg_queue_slot_patience") or 0),
                "switch_rule": str(options.get("qg_switch_rule") or "any"),
                "family_cap": float(options.get("qg_family_cap") or 0.0),
                "exploit_anchor": str(options.get("qg_exploit_anchor") or "best"),
                "selection_mode": str(
                    options.get("qg_selection_mode") or "loss_first"),
                "warm_caps": {
                    "family": self._qg_warm_family_cap_effective,
                    "source": self._qg_warm_source_cap_effective,
                },
                "llm_slots": max(0, total - planned),
                "note": ("队列补位槽从生成预算中划出，总预算不变；"
                         "队列耗尽时该槽退回 LLM 生成。"),
            }
            initial = len(getattr(self, "_initial_indices", None) or [])
            audit["two_phase"] = {
                "warm_mode": self._qg_warm_mode_effective,
                "queue_configs_available": len(self._queue),
                "queue_configs_selected": initial,
                "switch_after_evaluations": initial,
                "llm_slots": total,
                # incumbent 判据与最终对比表一致：分类 accuracy、回归 r2。
                "selection_basis": (
                    "accuracy"
                    if str(task_type).strip().lower() == "classification"
                    else "r2"),
                "incumbent_trail": list(self._qg_incumbent_trail),
                "note": ("队列全部评估完才进入 LLM；incumbent 从第一条队列"
                         "配置开始维护并跨阶段延续。"),
            }
        self._update_stage2_diagnostics()

    @staticmethod
    def _build_queue_plan(count: int, total: int, policy: Any) -> list[int]:
        """生成槽的 1-based 位置：把 ``count`` 个补位槽均匀铺开。"""
        if count <= 0 or total <= 0:
            return []
        count = min(int(count), int(total))
        if str(policy or "even").lower() == "late":
            start = total // 2
            span = total - start
        else:
            start = 0
            span = total
        count = min(count, span)
        positions = {
            start + max(1, int(round((index + 0.5) * span / count)))
            for index in range(count)
        }
        return sorted(position for position in positions
                      if 1 <= position <= total)

    def _has_cycle_override(self, task_type: str) -> bool:
        options = self._stage2_options or {}
        key = ("qg_cycle_regression"
               if str(task_type).strip().lower() == "regression"
               else "qg_cycle_classification")
        return options.get(key) is not None

    def _qg_cycle(self, task_type: str) -> tuple[str, ...]:
        key = str(task_type or "").strip().lower()
        if key in self._qg_cycles:
            return self._qg_cycles[key]
        options = self._stage2_options or {}
        raw = (options.get("qg_cycle_regression")
               if key == "regression"
               else options.get("qg_cycle_classification"))
        cycle = parse_cycle(raw, key) or tuple(_SLOTS.cycle_for(task_type))
        self._qg_cycles[key] = cycle
        return cycle

    def _qg_slot(self, call_index: int, task_type: str) -> dict:
        cycle = self._qg_cycle(task_type)
        index = max(1, int(call_index))
        length = len(cycle)
        return {
            "type": cycle[(index - 1) % length],
            "position": (index - 1) % length + 1,
            "slots_per_cycle": length,
            "cycle_index": (index - 1) // length + 1,
            "call": index,
        }

    # ══════════════════════════════════════════════════════════════════
    #  WARM：可调的多样性上限
    # ══════════════════════════════════════════════════════════════════
    def _select_initial(self, count: int) -> list[int]:
        if self._qg_warm_mode_effective == "full_queue":
            return self._select_full_queue(count)
        family_cap = self._qg_warm_family_cap_effective
        source_cap = self._qg_warm_source_cap_effective
        if (family_cap, source_cap) == (2, 2):
            return super()._select_initial(count)
        chosen: list[int] = []
        if count <= 0:
            self._qg_relax_level = 0
            return chosen
        seen: set[str] = set()
        passes = (
            {"family": family_cap, "source": source_cap},
            {"family": family_cap + 1, "source": source_cap + 1},
            {"family": 99, "source": 99},
        )
        for level, caps in enumerate(passes):
            family_count: Counter = Counter()
            source_count: Counter = Counter()
            for index in chosen:
                family_count[self._family(self._queue[index])] += 1
                source_count[self._queue_sources[index]] += 1
            for index, config in enumerate(self._queue):
                if index in chosen:
                    continue
                fingerprint = self._fingerprint(config)
                if fingerprint in seen:
                    continue
                family = self._family(config)
                source = self._queue_sources[index]
                if family_count[family] >= caps["family"]:
                    continue
                if source is not None and source_count[source] >= caps["source"]:
                    continue
                chosen.append(index)
                seen.add(fingerprint)
                family_count[family] += 1
                if source is not None:
                    source_count[source] += 1
                if len(chosen) >= count:
                    self._qg_relax_level = level
                    return sorted(chosen[:count])
        self._qg_relax_level = len(passes) - 1
        return sorted(chosen[:count])

    def _select_full_queue(self, count: int) -> list[int]:
        """严格按 ``queue_index`` 取整条队列，不施加同族/同源上限。

        ``count`` 是配置的 WARM 预算；队列不足 ``count`` 条时返回实际条数，
        剩余预算由 ``_ensure_stage2`` 自动转给 LLM（不补随机配置）。
        去重只防同一可执行配置重复评估，不改变队列顺序。
        """
        if count <= 0:
            self._qg_relax_level = -1
            return []
        chosen: list[int] = []
        seen: set[str] = set()
        for index, config in enumerate(self._queue):
            if len(chosen) >= count:
                break
            fingerprint = self._fingerprint(config)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            chosen.append(index)
        # -1 表示“完整队列”而非某个多样性放宽等级，便于审计区分。
        self._qg_relax_level = -1
        return chosen

    # ══════════════════════════════════════════════════════════════════
    #  生成：队列补位槽 / 槽位预算
    # ══════════════════════════════════════════════════════════════════
    def _qg_queue_slot_due(self, need: int) -> bool:
        options = self._stage2_options or {}
        if need != 1:
            return False
        count = int(options.get("qg_queue_slots") or 0)
        if self._qg_queue_closed:
            return False
        if count <= 0 or self._qg_queue_slots_used >= count:
            return False
        total = int(options.get("n_free") or 0)
        if total <= 0:
            return False
        position = int(self._free_served) + int(self._qg_queue_slots_used) + 1
        return position in self._qg_queue_plan_set

    def _qg_start_round(self, need: int):
        """到点先出一条队列补位；其余情况完全走 V5-C 的生成循环。"""
        options = self._stage2_options or {}
        if str(options.get("policy")) != "qgen" or not self._qg_queue_slot_due(need):
            return super()._qg_start_round(need)

        used = set(self._evaluated) | {item["fingerprint"]
                                       for item in self._pending}
        entry = self._next_queue_candidate(used)
        if entry is None:
            # 队列已耗尽：把这个位置让回 LLM，不消耗补位配额，也不留空槽。
            return super()._qg_start_round(need)

        self._qg_queue_slots_used += 1
        self._round_index += 1
        entry["action"] = "QUEUE"
        entry["round"] = self._round_index
        entry["queue_replenish"] = True
        entry.setdefault("detail", {})["queue_slot"] = True
        entry["note"] = str(entry.get("note") or "") + "（v2 队列补位槽）"
        self._pending.append(entry)
        self._qg_queue_log.append({
            "round": self._round_index,
            "slot": entry.get("slot"),
            "family": entry.get("family"),
            "queue_index": entry.get("queue_index"),
            "source_dataset": entry.get("source_dataset"),
        })
        self._round_log.append({
            "round": self._round_index,
            "policy": "qgen_v2",
            "phase": "queue_replenish",
            "expected_modes": {"free": 0, "queue": 1},
            "candidates": [{
                "slot": entry.get("slot"), "action": "QUEUE",
                "family": entry.get("family"),
                "detail": {"queue_slot": True},
                "configuration": entry["config"],
            }],
            "pending": 1,
        })
        self._ladder_stats["rounds"] = self._ladder_stats.get("rounds", 0) + 1
        self._update_stage2_diagnostics()

    def _qg_free_candidate(self, used, in_flight: Optional[list] = None):
        options = self._stage2_options or {}
        limit = int(options.get("n_free") or 0)
        consumed = int(self._free_served) + int(self._qg_queue_slots_used)
        if limit <= 0 or consumed >= limit:
            return None
        return super()._qg_free_candidate(used, in_flight)

    # ══════════════════════════════════════════════════════════════════
    #  上下文：族覆盖规则 / 精修锚点
    # ══════════════════════════════════════════════════════════════════
    def _qg_queue_best(self) -> Optional[dict]:
        best = None
        for entry in self._served_candidates:
            if entry.get("action") not in ("INITIAL", "QUEUE"):
                continue
            cost = entry.get("cost")
            if cost is None:
                continue
            try:
                value = float(cost)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            if best is None or value < best["cost"]:
                best = {
                    "cost": value,
                    "family": entry.get("family"),
                    "slot": entry.get("slot"),
                    "config": dict(entry.get("config") or {}),
                }
        return best

    def _qg_context(self, slot, in_flight: Optional[list] = None) -> dict:
        context = super()._qg_context(slot, in_flight)
        options = self._stage2_options or {}
        slot_type = str(slot.get("type") or "").strip().lower()
        counts = Counter(entry.get("family")
                         for entry in self._served_candidates)
        counts.pop(None, None)
        served = sum(counts.values())
        allowed = list(context.get("allowed_families") or [])

        if (slot_type == "switch"
                and str(options.get("qg_switch_rule")) == "least_evaluated"
                and allowed):
            allowed = least_evaluated(allowed, counts)

        cap = float(options.get("qg_family_cap") or 0.0)
        if cap > 0 and served >= 10:
            names = [str(row.get("family")) for row in
                     (self._qg_family_stats().get("rows") or [])]
            allowed = apply_family_cap(allowed, counts, names, cap, served)

        if (slot_type == "exploit"
                and str(options.get("qg_exploit_anchor")) == "queue"):
            anchor = self._qg_queue_best()
            family = (anchor or {}).get("family")
            if family and dict(context.get("best") or {}).get("family") != family:
                allowed = [family]
                context["best"] = {
                    "family": family,
                    "loss": (anchor or {}).get("cost"),
                    "source": "queue_best",
                    "hyperparameters": self._unprefixed(
                        family, (anchor or {}).get("config") or {}),
                }
                context["anchor"] = "queue_best"

        context["allowed_families"] = allowed
        return context

    # ══════════════════════════════════════════════════════════════════
    #  队列补位的耐心：连续 K 条没刷新最优就永久关闭，剩余预算还给 LLM
    # ══════════════════════════════════════════════════════════════════
    def tell(self, info, value, save: bool = True) -> None:
        candidate = self._inflight
        before = (float(self._best.get("cost", math.inf))
                  if self._best else math.inf)
        super().tell(info, value, save=save)
        if candidate is None:
            return
        after = (float(self._best.get("cost", math.inf))
                 if self._best else math.inf)
        if after < before - 1e-12:
            action = str(candidate.get("action") or "").upper()
            self._qg_incumbent_trail.append({
                "evaluation": int(getattr(self, "_served", 0) or 0),
                "phase": ("queue" if action in ("INITIAL", "QUEUE") else "llm"),
                "action": action,
                "slot": candidate.get("slot"),
                "family": candidate.get("family"),
                "cost": float(after),
                "source": self._qg_best_source(),
            })
            # 最后一次评估也要进审计：父类的 update 发生在本方法之前。
            self._update_stage2_diagnostics()
        if not candidate.get("queue_replenish"):
            return
        patience = int((self._stage2_options or {}).get(
            "qg_queue_slot_patience") or 0)
        if patience <= 0 or self._qg_queue_closed:
            return
        if after < before - 1e-12:
            self._qg_queue_slot_stale = 0
        else:
            self._qg_queue_slot_stale += 1
        if self._qg_queue_slot_stale >= patience:
            self._qg_queue_closed = True
            self._update_stage2_diagnostics()

    # ══════════════════════════════════════════════════════════════════
    #  晋级门：队列最优做下界，LLM 必须显著更好才替换
    # ══════════════════════════════════════════════════════════════════
    def _is_classification_task(self) -> bool:
        task = str(getattr(self.exp_config, "task_type", "") or "").lower()
        if task in {"classification", "regression"}:
            return task == "classification"
        return str(getattr(self.exp_config, "metric", "") or "").lower() == "accuracy"

    def selection_gate(self) -> Optional[dict]:
        """返回 Stage A（队列来源）成员与相对 cost margin。

        runner 会在 Stage A 内用自己的 ``(loss, log_loss/mae)`` 键重算队列
        最优；只有 Stage B 的最好配置相对该最优值超过 ``margin`` 才接受。
        ``tie`` 模式 margin=0：准确率并列时 Stage B 的 cost 不变，strict
        ``<`` 判断会回退到队列最优，正好修掉 obesity/ova 的并列改选。

        ``one_se`` 模式只用于分类：把绝对 1 SE 换算成相对 cost margin
        ``z * SE / floor_cost``。回归 cost 是 MSE，标准误不能由准确率公式
        推出，故退回 ``tie``（或显式 ``relative``），不假装有 1-SE。

        ``paired`` 模式把配对检验交给 runner：runner 用同一验证集重训
        floor/best 两个配置，分类做 McNemar、回归做逐样本平方误差配对 t，
        统计量 >= ``z_crit`` 才接受。这样分类与回归共用一套门，只是统计量
        随任务类型切换，避免回归沿用 ``tie`` 时误接受验证改善。
        """
        self._ensure_stage2()
        options = self._stage2_options or {}
        rows = []
        for row in self._served_candidates:
            if str(row.get("action", "")).upper() not in {"INITIAL", "QUEUE"}:
                continue
            cost = row.get("cost")
            if isinstance(cost, bool) or not isinstance(cost, (int, float)):
                continue
            if not math.isfinite(float(cost)):
                continue
            rows.append(row)
        if not rows:
            return None
        floor = min(rows, key=lambda row: float(row["cost"]))
        floor_cost = float(floor["cost"])
        mode = str(options.get("qg_promotion_mode") or "tie").strip().lower()
        margin = 0.0
        se = None
        if mode == "one_se" and self._is_classification_task():
            n_val = int(self._n_val or 0)
            if n_val > 0:
                p = min(max(1.0 - floor_cost, 1e-9), 1.0 - 1e-9)
                se = math.sqrt(p * (1.0 - p) / n_val)
                z = float(options.get("qg_promotion_z") or 1.0)
                margin = z * se / max(floor_cost, 1e-12)
        elif mode == "relative":
            margin = float(options.get("qg_promotion_margin") or 0.0)
        return {
            "margin": margin,
            "paired": mode == "paired",
            "z_crit": float(options.get("qg_promotion_z") or 1.96),
            "n_stage_a": len(rows),
            "stage_a": [
                {"key": json.dumps(dict(row["config"]), sort_keys=True,
                                   default=str),
                 "slot": row.get("slot"), "family": row.get("family")}
                for row in rows
            ],
            "floor_cost": floor_cost,
            "floor_slot": floor.get("slot"),
            "floor_family": floor.get("family"),
            "mode": mode,
            "n_val": self._n_val,
            "se": se,
            "rule": ("tie/one_se/relative: Stage B must beat the queue floor "
                     "by the configured margin; paired: runner's paired test "
                     "on the same validation split must reach z_crit."),
        }

    # ══════════════════════════════════════════════════════════════════
    #  最终选择口径（runner 读取；缺省返回 None = 完全沿用旧口径）
    # ══════════════════════════════════════════════════════════════════
    def selection_policy(self) -> Optional[dict]:
        """返回最终选择规则；``loss_first`` 时返回 None（保持旧行为）。"""
        self._ensure_stage2()
        mode = str((self._stage2_options or {}).get("qg_selection_mode")
                   or "loss_first").lower()
        if mode not in {"logloss_first", "one_se"}:
            return None
        return {"rule": mode, "method": "QG-CASH-V2"}

    # ══════════════════════════════════════════════════════════════════
    #  审计
    # ══════════════════════════════════════════════════════════════════
    def _update_stage2_diagnostics(self):
        super()._update_stage2_diagnostics()
        if not self._stage2_ready:
            return
        audit = self.diagnostics.get("second_stage_config_optimization")
        if not isinstance(audit, dict):
            return
        audit["queue_slots"] = {
            "used": int(self._qg_queue_slots_used),
            "planned": len(self._qg_queue_plan),
            "positions": list(self._qg_queue_plan),
            "closed": bool(self._qg_queue_closed),
            "stale": int(self._qg_queue_slot_stale),
            "entries": list(self._qg_queue_log),
        }
        two_phase = audit.setdefault("two_phase", {})
        two_phase["incumbent_trail"] = list(self._qg_incumbent_trail)
        if self._best and self._best.get("cost") is not None:
            two_phase["final_incumbent"] = {
                "slot": self._best.get("slot"),
                "family": self._best.get("family"),
                "cost": float(self._best.get("cost")),
                "source": self._qg_best_source(),
            }
        else:
            two_phase["final_incumbent"] = None
        gate = self.selection_gate()
        audit["promotion_gate"] = (
            None if gate is None else
            {key: gate.get(key) for key in
             ("mode", "margin", "paired", "z_crit", "floor_cost",
              "floor_slot", "floor_family", "n_stage_a", "n_val", "se",
              "rule")}
        )
        self.diagnostics["promotion_gate"] = audit["promotion_gate"]
        if isinstance(getattr(self, "recommendation", None), dict):
            self.recommendation["promotion_gate"] = audit["promotion_gate"]
        progress = audit.get("progress")
        if isinstance(progress, dict):
            progress["queue_slots_used"] = int(self._qg_queue_slots_used)
        self.diagnostics["second_stage"] = audit
        if isinstance(getattr(self, "recommendation", None), dict):
            self.recommendation["second_stage_config_optimization"] = audit


__all__ = ["QGCASHV2", "parse_cycle", "least_evaluated", "apply_family_cap"]
