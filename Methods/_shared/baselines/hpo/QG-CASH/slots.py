"""QG-CASH 的槽位调度：每 5 个生成槽一个周期。

槽位只约束**本次调用的目的**（精修 / 换族 / 探索），不约束参数改动的
形态——具体选哪个族、改哪些参数仍由 LLM 决定。配比来自 V4 实测的
验证→测试相关系数：

* 分类 −0.76：围绕验证最优做精修有相当概率是在拟合噪声，所以
  精修 2 : 换族 2 : 探索 1；
* 回归 +0.43：验证最优的传导更可靠，精修多给一个名额，
  精修 3 : 换族 1 : 探索 1。

回归周期里三个 ``exploit`` 被 ``switch`` / ``explore`` 拆开，避免连续
三次在同一族上做局部微调——那正是 v6 的 FREE 通道退化成“单点微调”的
形态。
"""
from __future__ import annotations

from typing import Mapping

SLOTS_PER_CYCLE = 5

CYCLE_CLASSIFICATION = ("exploit", "switch", "exploit", "switch", "explore")
CYCLE_REGRESSION = ("exploit", "switch", "exploit", "explore", "exploit")

_TASK_CYCLES = {
    "classification": CYCLE_CLASSIFICATION,
    "regression": CYCLE_REGRESSION,
}


def cycle_for(task_type: str) -> tuple[str, ...]:
    """任务类型 → 一个周期的槽位序列；未知任务按分类处理（偏保守）。"""
    return _TASK_CYCLES.get(str(task_type or "").strip().lower(),
                            CYCLE_CLASSIFICATION)


def slot_at(call_index: int, task_type: str) -> dict:
    """第 ``call_index`` 次生成（从 1 开始）对应的槽位。

    ``call_index`` 是**发起过的**生成次数，不是被接受的次数：一次提议即使
    最后被修复或回退，也消耗了一个槽位。这样 85 个槽恰好对应 17 个完整
    周期，配比不会因为失败而漂移。
    """
    cycle = cycle_for(task_type)
    index = max(1, int(call_index))
    position = (index - 1) % len(cycle)
    return {
        "type": cycle[position],
        "position": position + 1,
        "slots_per_cycle": len(cycle),
        "cycle_index": (index - 1) // len(cycle) + 1,
        "call": index,
    }


def allowed_families(slot_type: str, rows: list[Mapping], available: list[str],
                     best_family: str | None) -> list[str]:
    """该槽位允许提议的族。

    * ``exploit``：当前最优所在族；还没有最优时放开全部族。
    * ``switch``：排行榜里有记录但不是最优的族 + 尚未评估的族。
    * ``explore``：本任务已评估 ≤1 次的族；一个都没有时按已评估次数升序
      放开全部族（并把这层放宽记录在上下文里，便于事后审计）。

    ``rows`` 是 ``_qg_family_stats`` 的排行榜行（含 ``n_evals`` 与
    ``n_success``），已按收缩分排序。
    """
    names = list(available)
    counts = {str(row.get("family")): row for row in rows}
    slot = str(slot_type or "").strip().lower()

    if slot == "exploit":
        if best_family and best_family in names:
            return [best_family]
        return names

    if slot == "switch":
        return [name for name in names if name != best_family]

    if slot == "explore":
        fresh = [name for name in names
                 if int(counts.get(name, {}).get("n_evals") or 0) <= 1]
        if fresh:
            return fresh
        return sorted(names, key=lambda name: (
            int(counts.get(name, {}).get("n_evals") or 0), name))

    return names
