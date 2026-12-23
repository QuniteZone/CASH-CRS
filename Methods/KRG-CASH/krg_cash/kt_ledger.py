"""KRG-CASH 任务账本：局部效应、收缩更新与局部冲突。

全局规则表 ``R_K`` 离线构建后**冻结**；当前任务维护独立的账本 ``R_T``：:

    E = n0/(n0+n) · effect_z  +  n/(n0+n) · mean_local_delta

* ``effect_z``：离线跨数据集中位数效应（先验）；
* ``mean_local_delta``：本任务上真正的“同族、单参数、推进一档”配对差值，
  用任务内 z 标准化后的 Δz 表示；
* ``n0``：先验强度（等价于“看过多少个数据集的证据”），默认 3；
* ``n``：本任务已验证次数。

同一规则最近两次局部证据方向相反时标记 ``locally_conflicted``，效应按
``conflict_penalty`` 打折——先验说往东、实测往西时不再硬推。

**口径说明**：任务内质量 ``q = 1 − cost``（cost 越小越好），
``z = (q − μ_T)/σ_T``，μ_T/σ_T 由当前任务已评估的成功 trial 估计。
这与离线 ``Config_Quality`` 的 z 不是同一个量纲，因此只用于同一任务内的
配对比较，不与 ``effect_z`` 直接相加——收缩公式已经分别加权。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional


class Ledger:
    """一个任务（数据集 + 划分 + 种子）的规则证据账本。"""

    def __init__(self, n0: float = 3.0, min_local_obs: int = 3,
                 conflict_penalty: float = 0.35, conflict_threshold: float = 0.02):
        self.n0 = float(n0)
        self.min_local_obs = int(min_local_obs)
        self.conflict_penalty = float(conflict_penalty)
        self.conflict_threshold = float(conflict_threshold)
        self.qualities: list[float] = []
        self.observations: dict[str, list[float]] = {}
        self.records: list[dict] = []

    # ── 任务内标准化 ──────────────────────────────────────────────────
    def stats(self) -> tuple[float, float]:
        """当前任务的质量均值与标准差；样本不足时返回 ``(0, 0)``。"""
        values = self.qualities
        if len(values) < 2:
            return (values[0] if values else 0.0, 0.0)
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return mean, math.sqrt(max(variance, 0.0))

    def z(self, quality: float) -> Optional[float]:
        mean, sigma = self.stats()
        if sigma <= 1e-9:
            return None
        return (quality - mean) / sigma

    # ── 记录 ──────────────────────────────────────────────────────────
    def add_evaluation(self, cost: float, candidate_id: str,
                       record: Optional[Mapping[str, Any]] = None) -> None:
        if not (isinstance(cost, (int, float)) and math.isfinite(float(cost))):
            return
        self.qualities.append(1.0 - float(cost))
        entry = {"candidate_id": candidate_id, "cost": float(cost),
                 "quality": 1.0 - float(cost)}
        if record:
            entry.update({key: record[key] for key in
                          ("family", "rule_id", "kind", "parent_id")
                          if key in record})
        self.records.append(entry)

    def add_pair(self, rule_id: str, parent_quality: float,
                 child_quality: float, candidate_id: str = "") -> Optional[float]:
        """记录一次“父配置 → 子配置”的局部 Δz。

        只有在同一族、只推进一个参数时才有意义；调用方负责保证这一点。
        """
        parent_z = self.z(parent_quality)
        child_z = self.z(child_quality)
        if parent_z is None or child_z is None:
            return None
        delta = child_z - parent_z
        self.observations.setdefault(rule_id, []).append(delta)
        self.records.append({"candidate_id": candidate_id, "rule_id": rule_id,
                             "local_delta_z": delta})
        return delta

    # ── 效应 ──────────────────────────────────────────────────────────
    def local_n(self, rule_id: str) -> int:
        return len(self.observations.get(rule_id, ()))

    def local_mean(self, rule_id: str) -> Optional[float]:
        values = self.observations.get(rule_id)
        if not values:
            return None
        return sum(values) / len(values)

    def locally_conflicted(self, rule_id: str) -> bool:
        """最近两条局部证据方向相反（且都不在噪声带内）。"""
        values = self.observations.get(rule_id) or []
        if len(values) < 2:
            return False
        last, previous = values[-1], values[-2]
        if abs(last) < self.conflict_threshold or abs(previous) < self.conflict_threshold:
            return False
        return (last > 0) != (previous > 0)

    def effect(self, rule: Mapping[str, Any]) -> float:
        """收缩后的规则效应 ``E``。"""
        prior = float(rule.get("effect_z") or 0.0)
        rule_id = rule["rule_id"]
        values = self.observations.get(rule_id) or []
        n = len(values)
        if n == 0:
            return prior
        local = sum(values) / n
        weight_prior = self.n0 / (self.n0 + n)
        effect = weight_prior * prior + (1.0 - weight_prior) * local
        if self.locally_conflicted(rule_id):
            effect *= self.conflict_penalty
        return effect

    def effects(self, rules) -> dict[str, float]:
        return {rule["rule_id"]: self.effect(rule) for rule in rules}

    def status(self, rule: Mapping[str, Any]) -> str:
        """展示给 LLM 的状态：离线状态 + 局部证据。"""
        base = rule.get("status", "no_rule")
        rule_id = rule["rule_id"]
        n = self.local_n(rule_id)
        if self.locally_conflicted(rule_id):
            return "locally_conflicted"
        if n >= self.min_local_obs:
            return f"{base}+verified({n})"
        if n:
            return f"{base}+local({n})"
        return base

    # ── 诊断 ──────────────────────────────────────────────────────────
    def summary(self) -> dict:
        mean, sigma = self.stats()
        verified = {rule_id: values for rule_id, values in self.observations.items()
                    if len(values) >= self.min_local_obs}
        conflicted = [rule_id for rule_id in self.observations
                      if self.locally_conflicted(rule_id)]
        return {
            "n_evaluations": len(self.qualities),
            "task_mean_quality": round(mean, 6),
            "task_sigma": round(sigma, 6),
            "n_rules_observed": len(self.observations),
            "n_rules_verified": len(verified),
            "locally_conflicted": sorted(conflicted),
            "observations": {rule_id: [round(value, 4) for value in values]
                             for rule_id, values in sorted(self.observations.items())},
        }
