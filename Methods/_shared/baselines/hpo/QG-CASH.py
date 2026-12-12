"""QG-CASH（QGen-CASH）：队列热启动 + LLM 自由生成的 CASH。

设计方案：``第二阶段求解CASH问题优化设计方案V5-C.md``。

与 KTG-CASH v6 的区别只有三处，其余（检索第一阶段、实例化工具、LLM
调用层、runner 选择口径）全部复用：

1. **预算形状 15 / 85**。前 15 槽评估 CASH-CRS 推荐队列（同族 ≤2、来源
   ≤2、按 queue_index 升序），后 85 槽全部由 LLM 写完整配置；没有覆盖
   阶段、没有确定性算子（SCALE/PERTURB/joint）、没有晋级门。依据：v6 的
   前 50 槽队列在 33/34 数据集上第 50 次时就已锁定最优族，后 50 次只换来
   0.4%–0.7% 的相对验证改善；AMG 用 100 次生成在回归上打平了队列方案。
2. **上下文只给本任务证据**。族排行榜（收缩后排序）、当前最优、最近 8 条
   实测、检索队列余项。没有地形块、没有节点/边、没有预指定换族。
3. **槽位调度**。每 5 个生成槽一个周期；分类 2 精修 : 2 换族 : 1 探索，
   回归 3 : 1 : 1（依据 V4 的验证→测试相关：分类 −0.76 / 回归 +0.43）。
   槽位只约束“本次调用的目的”，不约束改几个参数。

失败处理：提议不可执行（解析/族越界/参数不存在/数值非法/重复/新颖度
不足）时带原因修复一次；仍失败则用**下一条未评估的队列配置补位**，不用
随机配置顶替（随机回退是 AMG 已知的浪费）。
"""
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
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

_KTGCASH = import_module("baselines.hpo.KTG-CASH").KTGCASH

_KTG_MODULES = ("schema", "landscape", "prompt", "generate", "instantiate",
                "taskledger")
_QG_MODULES = ("prompt", "slots", "instantiate", "generate")


def _int_option(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, int) and value >= 0)


@dataclass
class QGCASH(_KTGCASH):
    """QGen-CASH：15 条 WARM 队列 + 85 次槽位化 LLM 生成。"""

    # ── 上下文规模（全部可选，缺省读 YAML ``second_stage``）──
    # 最近实测的滚动窗口；设计值 8。超过时只保留最近 N 条，避免提示词里
    # 早期噪声稀释“当前最优 + 最近失败原因”。
    recent_window: Optional[int] = None
    # 参考队列的最大条数；设计值 25，超出从尾部截断。
    queue_reference: Optional[int] = None
    # 排行榜展示的族数上限；搜索空间永不截断。设计值 12。
    family_top: Optional[int] = None
    # explore 槽要求与当前最优至少相差多少个参数；设计值 3。
    explore_novelty: Optional[int] = None

    # ── 运行期状态 ──
    _qg_family_cache: object = field(default=None, init=False, repr=False)
    _qg_queue_meta_cache: object = field(default=None, init=False, repr=False)
    _qg_patched: bool = field(default=False, init=False, repr=False)
    _qg_relax_level: int = field(default=0, init=False, repr=False)
    # 队列与生成槽都耗尽、而预算还没花完时置真（例如 LLM 连续失败且
    # 备用队列用尽）。审计里如实记录缺口，不用随机配置伪装成 QG-CASH。
    _qg_stopped_early: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        for name in ("recent_window", "queue_reference", "family_top",
                     "explore_novelty"):
            value = getattr(self, name)
            if value is not None and not _int_option(value):
                raise ValueError(f"{name} must be a non-negative integer")

    # ══════════════════════════════════════════════════════════════════
    #  设置
    # ══════════════════════════════════════════════════════════════════
    @staticmethod
    def _stage2_modules():
        modules = {name: import_module(f"baselines.hpo.KTG-CASH.{name}")
                   for name in _KTG_MODULES}
        modules.update({name: import_module(f"baselines.hpo.QG-CASH.{name}")
                        for name in _QG_MODULES})
        return modules

    def _stage2_settings(self):
        """父类设置 + QG 的预算形状。

        父类的 ``queue_ladder`` 要求每轮至少一个名额，而 QG-CASH 的每轮
        名额完全由槽位调度器决定（每轮 1 条生成）。这里在传给父类之前
        补一个 ``n_terrain_per_round=1`` 仅用于通过参数校验，拿到结果后
        立即把三个配额全部清零。
        """
        resolved = dict(self._resolved_config or {})
        raw = dict(resolved.get("second_stage") or {})
        raw.setdefault("policy", "queue_ladder")

        # 预算形状必须在调用父类之前定好：父类会先校验 ``n_free > budget``
        # 并直接报错，届时再裁剪已经来不及（预算 50 配默认 85 就会崩）。
        budget = int(getattr(self.exp_config, "max_iterations", 100) or 100)
        # 默认 15 / 85；构造参数优先于 YAML，YAML 优先于默认。
        n_initial_raw = (self.n_initial if self.n_initial is not None
                         else raw.get("n_initial", 15))
        n_initial = max(0, min(int(n_initial_raw), budget))
        n_free_raw = (self.n_free if self.n_free is not None
                      else raw.get("n_free"))
        n_free = (budget - n_initial if n_free_raw is None
                  else int(n_free_raw))
        n_free = max(0, min(n_free, budget - n_initial))
        raw["n_initial"] = n_initial
        raw["n_free"] = n_free

        if (int(raw.get("n_queue_per_round", 1) or 0)
                + int(raw.get("n_perturb_per_round", 1) or 0)
                + int(raw.get("n_terrain_per_round", 0) or 0)) <= 0:
            raw["n_terrain_per_round"] = 1
        resolved["second_stage"] = raw

        original = self._resolved_config
        original_n_initial, original_n_free = self.n_initial, self.n_free
        self._resolved_config = resolved
        # 父类的 pick() 让构造参数优先于 YAML；这里已经把它算进 raw，
        # 临时置空以免父类读到未裁剪的原始值。
        self.n_initial = None
        self.n_free = None
        try:
            base = super()._stage2_settings()
        finally:
            self._resolved_config = original
            self.n_initial = original_n_initial
            self.n_free = original_n_free

        def pick(attr, key, default):
            value = getattr(self, attr)
            return raw.get(key, default) if value is None else value

        settings = dict(base)
        settings.update({
            "policy": "qgen",
            "n_initial": n_initial,
            "n_free": n_free,
            "n_queue_per_round": 0,
            "n_perturb_per_round": 0,
            "n_terrain_per_round": 0,
            "n_candidates_per_round": 1,
            "n_rounds": n_free,
            "coverage_evals": 0,
            "coverage_family_cap": 0,
            "coverage_all_families": False,
            "exploit_families": 0,
            "queue_patience": 0,
            "queue_limit": None,
            "enable_joint": False,
            "enable_recombine": False,
            "scale_first": False,
            "edge_first": False,
            "free_first": True,
            "free_families": 0,
            "selection_rule": "argmin",
            "qg_recent_window": int(pick("recent_window", "recent_window", 8)),
            "qg_queue_reference": int(pick("queue_reference",
                                           "queue_reference", 25)),
            "qg_family_top": int(pick("family_top", "family_top", 12)),
            "qg_explore_novelty": int(pick("explore_novelty",
                                           "explore_novelty", 3)),
        })
        return settings

    def _ensure_stage2(self):
        super()._ensure_stage2()
        if self._qg_patched:
            return
        self._qg_patched = True
        slots = self._stage2_modules()["slots"]
        options = self._stage2_options
        # 生成槽 = 总预算 - 实际进入 WARM 的条数。队列比 n_initial 短时，
        # 剩余预算仍然交给 LLM 生成，而不是掉进父类的随机补位。
        # QG 没有确定性算子，所以 n_free 在运行期只由预算形状决定。
        budget = int(options.get("budget") or self.exp_config.max_iterations)
        requested = int(options.get("n_initial") or 0)
        initial = len(getattr(self, "_initial_indices", None) or [])
        # 实际进入 WARM 的条数可能少于配置值（队列短/去重后不足）；
        # 审计与后续配额都以实际值为准，否则预算账会对不上。
        if initial:
            options["n_initial"] = initial
        options["n_free"] = max(0, budget - initial)
        options["n_rounds"] = int(options["n_free"])
        task_type = str(self.exp_config.task_type or "")
        self._stage2_audit.update({
            "stage": "queue_seeded_generative_cash",
            "method": "QG-CASH",
            "design": "QGen-CASH（V5-C）",
            "engine": "qgen",
            "slot_policy": {
                "cycle": list(slots.cycle_for(task_type)),
                "slots_per_cycle": slots.SLOTS_PER_CYCLE,
                "classification": list(slots.CYCLE_CLASSIFICATION),
                "regression": list(slots.CYCLE_REGRESSION),
            },
            "generation": {
                "n_slots": int(options.get("n_free") or 0),
                "n_cycles": int(options.get("n_free") or 0)
                // slots.SLOTS_PER_CYCLE,
                "temperature": options.get("free_temperature"),
                "recent_window": options.get("qg_recent_window"),
                "queue_reference": options.get("qg_queue_reference"),
                "family_top": options.get("qg_family_top"),
                "explore_novelty": options.get("qg_explore_novelty"),
                "fallback": "queue",
            },
            "budget_split": {
                "warm": int(options.get("n_initial") or 0),
                "generate": int(options.get("n_free") or 0),
            },
            "note": ("WARM：检索队列按同族≤2/来源≤2 取 15 条；GENERATE："
                     "每槽一次 LLM 调用写完整配置，失败带原因修复一次，仍失败"
                     "用下一条未评估队列配置补位。"),
        })
        selection = self._stage2_audit.setdefault("initial_selection", {})
        selection["relax_level"] = self._qg_relax_level
        selection["requested"] = requested
        selection["selected"] = initial
        self._update_stage2_diagnostics()

    # ══════════════════════════════════════════════════════════════════
    #  WARM：起点选择
    # ══════════════════════════════════════════════════════════════════
    def _select_initial(self, count: int) -> list[int]:
        """同族 ≤2、同来源 ≤2、按 queue_index 升序；不足时逐级放宽。

        去重按配置指纹做：某些 profile 会关掉全局 ``dedup_configurations``，
        此时队列里可能出现逐字段相同的两条推荐，重复评估等于白烧预算。
        """
        chosen: list[int] = []
        if count <= 0:
            self._qg_relax_level = 0
            return chosen
        seen: set[str] = set()
        passes = ({"family": 2, "source": 2}, {"family": 3, "source": 3},
                  {"family": 99, "source": 99})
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
                    # 恰好填满时才停在当前放宽等级；否则会多报一级。
                    self._qg_relax_level = level
                    return sorted(chosen[:count])
        self._qg_relax_level = len(passes) - 1
        return sorted(chosen[:count])

    # ══════════════════════════════════════════════════════════════════
    #  生成：一轮一条
    # ══════════════════════════════════════════════════════════════════
    def _fill_pending(self):
        """父类在生成失败时用随机配置补位；QG-CASH 不允许。

        设计上每一个非 WARM 预算都必须由 LLM 写出，生成失败时用未评估的
        队列配置补位。随机配置会把这个方法悄悄变成随机搜索，所以这里把
        父类最后一道兜底过滤掉，并把预算缺口记进审计。
        """
        super()._fill_pending()
        if not self._pending:
            return
        kept = [item for item in self._pending
                if item.get("fallback_reason") != "random_budget_fill"]
        if len(kept) != len(self._pending):
            self._qg_stopped_early = True
            self._pending = kept
            self._update_stage2_diagnostics()

    def _start_round(self, need: int):
        if str((self._stage2_options or {}).get("policy")) != "qgen":
            return super()._start_round(need)
        self._qg_start_round(need)

    def _qg_start_round(self, need: int):
        self._round_index += 1
        used = set(self._evaluated) | {item["fingerprint"]
                                       for item in self._pending}
        generated: list[dict] = []
        record = {
            "round": self._round_index,
            "policy": "qgen",
            "expected_modes": {"free": 0, "queue": 0},
            "candidates": [],
            "pending": 0,
        }
        while len(generated) < need:
            before_log = len(self._free_log)
            entry = self._qg_free_candidate(used, generated)
            if entry is None:
                # 只看这一次调用新写的日志；配额耗尽时 _free_log 不增长，
                # 不能把上一槽的传输失败误判成这一次的。
                log = (self._free_log[-1]
                       if len(self._free_log) > before_log else {})
                # 让父类的 llm_failures / round_stats[].llm_error 统计到
                # 真实的生成失败，而不是永远为零。
                if log:
                    record["llm_error"] = (log.get("error")
                                           or "; ".join(log.get("errors") or [])
                                           or log.get("status") or "生成失败")
                transport = bool(log.get("transport_error")) or (
                    log.get("status") == "exception")
                if transport and (self._stage2_options or {}).get(
                        "on_llm_failure") == "abort":
                    # 传输层失败（超时/鉴权/网络）不是“提议不可执行”：按
                    # on_llm_failure 中止，避免整轮静默退化成纯队列实验。
                    raise RuntimeError(
                        f"QG-CASH 第 {self._round_index} 个生成槽的 LLM 调用"
                        f"失败: {log.get('error')}")
                # 内容不可执行（解析/族越界/参数非法/重复/新颖度不足）：不烧
                # 额外评估预算，用下一条未评估的队列配置补位（不用随机配置）。
                entry = self._next_queue_candidate(used)
                if entry is not None:
                    entry["action"] = "QUEUE"
                    entry["fallback_source"] = "queue"
                    entry["note"] = (str(entry.get("note") or "")
                                     + "（生成失败，队列补位）")
            if entry is None:
                break
            generated.append(entry)
            used.add(entry["fingerprint"])
            record["expected_modes"]["queue" if entry["action"] == "QUEUE"
                                    else "free"] += 1
            record["candidates"].append({
                "slot": entry["slot"], "action": entry["action"],
                "family": entry.get("family"),
                "detail": entry.get("detail"),
                "configuration": entry["config"],
            })
        self._pending.extend(generated)
        record["pending"] = len(generated)
        record["phase"] = "generate"
        self._round_log.append(record)
        self._ladder_stats["rounds"] = self._ladder_stats.get("rounds", 0) + 1
        self._update_stage2_diagnostics()

    # ── 槽位（子类可覆盖周期；默认即 V5-C 的固定周期）────────────────
    def _qg_slot(self, call_index: int, task_type: str) -> dict:
        """第 ``call_index`` 次生成调用的槽位定义。

        抽成方法是为了让子类（QG-CASH v2）可以替换周期配比，而不复制
        ``_qg_free_candidate`` 的其余逻辑。默认实现与 V5-C 逐位相同。
        """
        return self._stage2_modules()["slots"].slot_at(call_index, task_type)

    # ── 当前上下文 ────────────────────────────────────────────────────
    def _qg_families(self) -> list[str]:
        """当前任务的可用族；默认配置无法构造的族不进入候选池。"""
        if self._qg_family_cache is not None:
            return list(self._qg_family_cache)
        instantiate = self._stage2_modules()["instantiate"]
        families = [family for family in sorted(self._configspace_families())
                    if instantiate.family_default(family, self.cs) is not None]
        self._qg_family_cache = families
        return list(families)

    def _qg_param_space(self, family: str) -> list[str]:
        """``名字: 类型 区间 默认值``，剔除 ``*_mode`` 开关。"""
        prefix = f"{family}__"
        rows: list[str] = []
        for name in sorted(self.cs.keys()):
            if not name.startswith(prefix) or name.endswith("_mode"):
                continue
            hp = self.cs[name]
            short = name[len(prefix):]
            default = self._qg_default(hp)
            if isinstance(hp, (UniformFloatHyperparameter,
                               NormalFloatHyperparameter)):
                log = " (log)" if getattr(hp, "log", False) else ""
                rows.append(f"{short}: float [{hp.lower}, {hp.upper}]{log} "
                            f"默认 {default}")
            elif isinstance(hp, (UniformIntegerHyperparameter,
                                 NormalIntegerHyperparameter)):
                rows.append(f"{short}: int [{hp.lower}, {hp.upper}] 默认 {default}")
            elif isinstance(hp, CategoricalHyperparameter):
                choices = [str(choice) for choice in hp.choices
                           if choice is not None]
                rows.append(f"{short}: one of {choices} 默认 {default}")
            elif isinstance(hp, OrdinalHyperparameter):
                rows.append(f"{short}: one of {[str(v) for v in hp.sequence]} "
                            f"默认 {default}")
            elif isinstance(hp, Constant):
                rows.append(f"{short}: fixed {default}")
        return rows

    @staticmethod
    def _qg_default(hp) -> str:
        value = getattr(hp, "default_value", None)
        if isinstance(value, float):
            text = f"{value:.6g}"
        else:
            text = str(value)
        return text

    def _qg_meta(self) -> dict:
        """训练分区的轻量画像；只读 ``raw_training_data``。"""
        meta = {
            "data_name": self.exp_config.dataset,
            "task_type": self.exp_config.task_type,
            "metric": self.exp_config.metric,
        }
        data = self.raw_training_data
        if data is None:
            return meta
        try:
            X, y = data
            meta["n_train"] = int(X.shape[0])
            meta["n_features"] = int(X.shape[1])
        except Exception:  # noqa: BLE001 - 画像缺失不影响提议
            return meta

        try:
            import pandas as pd
            if hasattr(X, "dtypes"):
                numeric = int(sum(1 for dtype in X.dtypes
                                  if pd.api.types.is_numeric_dtype(dtype)))
                meta["n_numeric"] = numeric
                meta["n_categorical"] = int(X.shape[1] - numeric)
                meta["missing_ratio"] = round(float(X.isna().mean().mean()), 4)
        except Exception:  # noqa: BLE001
            pass
        if "n_numeric" not in meta:
            try:
                import numpy as np
                array = np.asarray(X)
                meta["n_numeric"] = int(array.shape[1])
                meta["n_categorical"] = 0
                if array.dtype.kind == "f":
                    meta["missing_ratio"] = round(float(np.isnan(array).mean()), 4)
            except Exception:  # noqa: BLE001
                pass

        try:
            import numpy as np
            target = np.asarray(y).reshape(-1)
            if str(self.exp_config.task_type) == "regression":
                meta.update(target_mean=round(float(target.mean()), 5),
                            target_std=round(float(target.std()), 5),
                            target_min=round(float(target.min()), 5),
                            target_max=round(float(target.max()), 5))
            else:
                _, counts = np.unique(target, return_counts=True)
                total = float(counts.sum())
                meta.update(n_classes=int(len(counts)),
                            max_class_share=round(float(counts.max() / total), 4),
                            minority_share=round(float(counts.min() / total), 4))
        except Exception:  # noqa: BLE001
            pass
        return meta

    def _qg_family_stats(self) -> dict:
        """族级战绩 + 经验贝叶斯收缩。

        ``n_evals`` 含失败试次（失败也说明这个族被看过），``n_success`` 只
        计有有限损失的试次。收缩用 ``n_success``：一条崩溃记录不应该让
        另一个族的唯一成功点获得高权重。

        ``prior`` 取**全部已评估损失的中位数**，不是全局最优——向最优收缩
        会把只有 1 条记录的差族往最好处拉，方向正好相反。
        """
        options = self._stage2_options or {}
        lam = float(options.get("shrinkage_lambda") or 3.0)
        n_evals: Counter = Counter()
        costs: dict[str, list[float]] = defaultdict(list)
        for entry in self._served_candidates:
            family = entry.get("family") or self._family(
                entry.get("config") or {})
            if not family:
                continue
            n_evals[family] += 1
            cost = entry.get("cost")
            if cost is None:
                continue
            try:
                value = float(cost)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            costs[family].append(value)

        finite = [value for values in costs.values() for value in values]
        prior = float(statistics.median(finite)) if finite else None
        rows = []
        # 只看 costs 会让“评估过但全部失败”的族整族消失：排行榜里看不到，
        # 被判成“尚未评估”，explore 槽还会把它当成全新族。这里取并集，
        # 失败族保留一行 n_success=0，排序放到最后。
        for family in sorted(set(n_evals) | set(costs)):
            values = costs.get(family, [])
            n = len(values)
            if n:
                best = min(values)
                median = statistics.median(values)
                shrunk = best
                if prior is not None and n + lam > 0:
                    shrunk = ((n / (n + lam)) * best
                              + (lam / (n + lam)) * prior)
            else:
                best = median = shrunk = None
            rows.append({
                "family": family,
                "n_evals": int(n_evals.get(family, 0)),
                "n_success": n,
                "best_loss": best,
                "median_loss": median,
                "last3": list(values[-3:]),
                "shrunk": shrunk,
            })
        rows.sort(key=lambda row: (row["shrunk"] if row["shrunk"] is not None
                                   else math.inf, row["family"]))
        return {"rows": rows,
                "by_family": {row["family"]: row for row in rows},
                "prior": prior}

    def _qg_recent(self) -> list[dict]:
        limit = int((self._stage2_options or {}).get("qg_recent_window") or 8)
        rows = []
        for entry in self._served_candidates[-limit:]:
            family = entry.get("family") or self._family(
                entry.get("config") or {})
            rows.append({
                "slot": entry.get("slot"),
                "action": entry.get("action"),
                "family": family,
                "loss": entry.get("cost"),
                "status": entry.get("status"),
                "hyperparameters": self._unprefixed(
                    family, entry.get("config") or {}),
            })
        return rows

    def _qg_pending(self, in_flight: Optional[list]) -> list[dict]:
        rows = []
        for entry in list(self._pending[-5:]) + list(in_flight or [])[-5:]:
            family = entry.get("family") or self._family(
                entry.get("config") or {})
            rows.append({
                "family": family,
                "hyperparameters": self._unprefixed(
                    family, entry.get("config") or {}),
            })
        return rows

    def _qg_queue_meta(self) -> dict:
        if self._qg_queue_meta_cache is not None:
            return self._qg_queue_meta_cache
        rows: dict[int, dict] = {}
        for entry in (self.recommendation or {}).get("recommended_configs") or []:
            try:
                index = int(entry.get("queue_index"))
            except (TypeError, ValueError):
                continue
            rows[index] = {
                "source_dataset": entry.get("dataset_name"),
                "crs_score": entry.get("crs_score"),
            }
        self._qg_queue_meta_cache = rows
        return rows

    def _qg_reference(self) -> list[dict]:
        limit = int((self._stage2_options or {}).get("qg_queue_reference") or 25)
        meta = self._qg_queue_meta()
        rows = []
        for index, config in enumerate(self._queue):
            if len(rows) >= limit:
                break
            if self._fingerprint(config) in self._evaluated:
                continue
            family = self._family(config)
            info = meta.get(index) or {}
            rows.append({
                "queue_index": index,
                "family": family,
                "source_dataset": info.get("source_dataset"),
                "crs_score": info.get("crs_score"),
                "hyperparameters": self._unprefixed(family, config),
            })
        return rows

    def _qg_context(self, slot: Mapping[str, Any],
                    in_flight: Optional[list] = None) -> dict:
        slots = self._stage2_modules()["slots"]
        options = self._stage2_options or {}
        families = self._qg_families()
        stats = self._qg_family_stats()
        best = self._best or {}
        best_family = (best.get("family")
                       if best.get("config") is not None else None)
        allowed = slots.allowed_families(
            slot.get("type"), stats["rows"], families, best_family)
        leaderboard = stats["rows"]
        top = int(options.get("qg_family_top") or 12)
        if top > 0 and len(leaderboard) > top:
            leaderboard = leaderboard[:top]
        budget = int(self.exp_config.max_iterations)
        return {
            "task": {
                "dataset": self.exp_config.dataset or self.exp_config.csv_path,
                "task_type": self.exp_config.task_type,
                "metric": self.exp_config.metric,
                "loss_name": ("1 - accuracy"
                              if str(self.exp_config.task_type) == "classification"
                              else "MSE"),
                "budget": budget,
                "served": int(self._served),
                "remaining": max(0, budget - int(self._served)),
            },
            "task_type": str(self.exp_config.task_type or ""),
            "meta": self._qg_meta(),
            "families": [{
                "family": family,
                "stats": stats["by_family"].get(family),
                "params": self._qg_param_space(family),
            } for family in families],
            "leaderboard": leaderboard,
            "untested_families": [family for family in families
                                  if family not in stats["by_family"]],
            "best": ({
                "family": best_family,
                "loss": best.get("cost"),
                "source": self._qg_best_source(),
                "hyperparameters": self._unprefixed(
                    best_family or "", best.get("config") or {}),
            } if best.get("config") is not None else None),
            "recent": self._qg_recent(),
            "pending": self._qg_pending(in_flight),
            "queue_reference": self._qg_reference(),
            "allowed_families": allowed,
            "slot": dict(slot),
            "explore_novelty": int(options.get("qg_explore_novelty") or 3),
        }

    def _qg_best_source(self) -> Optional[str]:
        slot = (self._best or {}).get("slot")
        if slot is None:
            return None
        for entry in self._served_candidates:
            if entry.get("slot") != slot:
                continue
            if entry.get("action") in ("INITIAL", "QUEUE"):
                # ``_served_candidates`` 只保留固定字段，queue_index 不在其中；
                # 用指纹回查队列（最多 50 条）比给父类的记账结构加字段更稳。
                target = self._fingerprint(entry.get("config") or {})
                for index, config in enumerate(self._queue):
                    if self._fingerprint(config) == target:
                        return f"queue_index={index}"
                return "queue"
            call = (entry.get("detail") or {}).get("call")
            return f"free#{call}" if call is not None else str(slot)
        return str(slot)

    # ── 单次生成 ──────────────────────────────────────────────────────
    def _qg_free_candidate(self, used, in_flight: Optional[list] = None):
        options = self._stage2_options or {}
        limit = int(options.get("n_free") or 0)
        if limit <= 0 or self._free_served >= limit:
            return None
        self._free_served += 1
        call_index = self._free_served
        slot = self._qg_slot(call_index, self.exp_config.task_type)
        context = self._qg_context(slot, in_flight)
        allowed = list(context["allowed_families"])
        entry_log: dict[str, Any] = {
            "call": call_index, "slot": slot["type"],
            "cycle": slot["cycle_index"], "position": slot["position"],
            "status": "error", "allowed": allowed,
        }
        self._free_log.append(entry_log)
        if not allowed:
            entry_log["status"] = "no_family"
            return None

        instantiate = self._stage2_modules()["instantiate"]
        best = self._best or {}
        threshold = int(options.get("qg_explore_novelty") or 3)

        def validate(payload: Mapping[str, Any]):
            family, error = instantiate.resolve_family(
                payload.get("family"), allowed)
            if error is not None:
                return None, [error]
            config, errors = instantiate.build_config(
                self.cs, family, payload.get("hyperparameters") or {})
            if errors:
                return None, errors
            errors = instantiate.novelty_errors(
                family, config, slot["type"], best, threshold)
            if errors:
                return None, errors
            if self._fingerprint(config) in used:
                return None, ["该配置与已评估或本轮已提出的配置完全重复"]
            return config, []

        try:
            result = self._stage2_modules()["generate"].generate_free(
                context, call_index,
                temperature=options.get("free_temperature", 0.8),
                seed=options.get("llm_seed"), validate=validate)
        except Exception as exc:  # noqa: BLE001 - LLM 层异常不中断运行
            entry_log.update(status="exception",
                             error=f"{type(exc).__name__}: {exc}")
            return None

        payload = dict(result.get("payload") or {})
        entry_log.update(family=payload.get("family"),
                         error=result.get("error"),
                         errors=list(result.get("errors") or []),
                         mode=result.get("mode"),
                         transport_error=bool(result.get("transport_error")))
        config = result.get("config")
        if config is None:
            # 只有传输层失败算 llm_error；内容不可执行（未知参数、越界、
            # 重复、新颖度不足）一律记 invalid_config，便于审计调用质量。
            entry_log["status"] = ("llm_error"
                                   if result.get("transport_error")
                                   else "invalid_config")
            entry_log["proposed"] = dict(payload.get("hyperparameters") or {})
            return None

        family = str(config.get("__choice__") or "")
        reference = self._best or {}
        ref_config = reference.get("config") or {}
        prefix = f"{family}__"
        # 只统计“两边都有、取值不同”的参数；换族时对方没有同名前缀，
        # 全算成改动会把机制指标（改了几个参数）虚高成参数总数。
        moved = [str(short) for short in (payload.get("hyperparameters") or {})
                 if prefix + str(short) in ref_config
                 and ref_config[prefix + str(short)]
                 != config.get(prefix + str(short))]
        switched = bool(ref_config) and ref_config.get("__choice__") != family
        n_changed = len(moved) + (1 if switched else 0)
        entry_log.update(status="accepted", n_changed=n_changed,
                         requested=len(payload.get("hyperparameters") or {}),
                         moved=moved, family_switch=switched,
                         improved_best=False)
        entry = self._make_candidate(
            "FREE", family, config,
            note=(f"LLM 自由提议 #{call_index}（{slot['type']} 槽，族 {family}，"
                  f"相对当前最优改动 {n_changed} 个参数）"),
            detail={
                "call": call_index,
                "slot_type": slot["type"],
                "cycle": slot["cycle_index"],
                "position": slot["position"],
                "n_changed": n_changed,
                "moved": moved,
                "family_switch": switched,
                "requested": len(payload.get("hyperparameters") or {}),
                "llm_mode": result.get("mode"),
                "proposed": dict(payload.get("hyperparameters") or {}),
                "base": payload.get("base"),
                "changes": payload.get("changes"),
                "expectation": payload.get("expectation"),
            })
        entry["lineage_family"] = family
        entry["ladder_action"] = "FREE"
        return entry

    # ══════════════════════════════════════════════════════════════════
    #  结果记账
    # ══════════════════════════════════════════════════════════════════
    def tell(self, info, value, save: bool = True) -> None:
        candidate = self._inflight
        before = (float(self._best.get("cost", math.inf))
                  if self._best else math.inf)
        super().tell(info, value, save=save)
        if candidate is None or candidate.get("action") != "FREE":
            return
        after = (float(self._best.get("cost", math.inf))
                 if self._best else math.inf)
        improved = after < before - 1e-12
        call = (candidate.get("detail") or {}).get("call")
        for entry in reversed(self._free_log):
            if entry.get("call") == call:
                entry["improved_best"] = bool(improved)
                break
        self._update_stage2_diagnostics()

    def _qg_slot_stats(self) -> dict:
        rows: dict[str, dict] = {}
        for entry in self._free_log:
            kind = str(entry.get("slot") or "unknown")
            row = rows.setdefault(kind, {
                "calls": 0, "accepted": 0, "llm_error": 0,
                "invalid_config": 0, "no_family": 0, "exception": 0,
                "family_switch": 0, "improved_best": 0, "n_changed": [],
            })
            row["calls"] += 1
            status = str(entry.get("status") or "unknown")
            if status in row:
                row[status] += 1
            if status == "accepted":
                row["family_switch"] += int(bool(entry.get("family_switch")))
                row["n_changed"].append(int(entry.get("n_changed") or 0))
            if entry.get("improved_best"):
                row["improved_best"] += 1
        for row in rows.values():
            values = row.pop("n_changed")
            row["changed_median"] = (statistics.median(values) if values
                                     else None)
        return rows

    def _update_stage2_diagnostics(self):
        super()._update_stage2_diagnostics()
        if not self._stage2_ready:
            return
        audit = self.diagnostics.get("second_stage_config_optimization")
        if not isinstance(audit, dict):
            return
        audit["slot_stats"] = self._qg_slot_stats()
        progress = audit.setdefault("progress", {})
        if isinstance(progress, dict):
            budget = int(self.exp_config.max_iterations)
            progress["stopped_early"] = bool(self._qg_stopped_early)
            progress["budget_shortfall"] = max(0, budget - int(self._served))
        self.diagnostics["second_stage"] = audit
        if isinstance(getattr(self, "recommendation", None), dict):
            self.recommendation["second_stage_config_optimization"] = audit
