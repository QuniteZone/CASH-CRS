"""KTG-CASH 运行期数据契约。

LLM 每轮输出的结构（实现规划 §4.5）::

    {"round": 3,
     "candidates": [
       {"mode": "same_family",
        "landscape_id": "dataset|family",
        "base_node": "b0,b1,b2,b0",
        "family": "xgboost",
        "edits": [{"param": "max_depth", "from": "b0", "to": "b1",
                   "reference": "E(...)|D(...)|null", "reason": "..."}],
        "hypothesis": "...", "question": "..."}
     ],
     "next_round_family": {"family": "catboost", "reason": "..."}}

确定性代码只接受这些字段；任何缺项、越界或未知模式都在 ``validate_round``
里被拒绝，交给 ``generate`` 的重试/修复循环处理。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

MODES = ("same_family", "same_family_coarse", "cross_family", "explore")

# 每轮各模式的名额（与实现规划 §4.3 一致）。
ROUND_PLAN = {
    "first": {"same_family": 3, "cross_family": 0, "explore": 1},
    "later": {"same_family": 2, "cross_family": 1, "explore": 1},
}

# 提示词截断上限（§4.4）。
PROMPT_LIMITS = {
    "edges": 8,
    "unadjusted_edges": 2,
    "dependence": 3,
    "untested_nodes": 3,
    "composite_sources": 3,
    "max_tokens": 3000,
}


@dataclass
class Edit:
    param: str
    source_bucket: Optional[str] = None
    target_bucket: Optional[str] = None
    reference: str = ""
    reason: str = ""


@dataclass
class Candidate:
    mode: str
    family: str
    landscape_id: str = ""
    base_node: str = ""
    edits: list[Edit] = field(default_factory=list)
    hypothesis: str = ""
    question: str = ""

    def as_dict(self) -> dict:
        return {
            "mode": self.mode, "family": self.family,
            "landscape_id": self.landscape_id, "base_node": self.base_node,
            "edits": [vars(edit) for edit in self.edits],
            "hypothesis": self.hypothesis, "question": self.question,
        }


@dataclass
class ActivatedBlock:
    """一次激活的地形块（主块或复合块）。"""

    landscape_id: str
    family: str
    task: str
    nodes: dict[str, dict]
    edges: list[dict]
    sources: list[dict]
    composite: bool = False
    prior_only: bool = False
    main_dataset: Optional[str] = None

    def summary(self) -> dict:
        return {
            "landscape_id": self.landscape_id,
            "family": self.family,
            "task": self.task,
            "composite": self.composite,
            "prior_only": self.prior_only,
            "n_nodes": len(self.nodes),
            "n_edges": len(self.edges),
            "n_usable_edges": sum(1 for edge in self.edges if edge.get("usable")),
            "sources": self.sources,
            "main_dataset": self.main_dataset,
        }


def validate_round(payload: Any, expected_modes: Mapping[str, int],
                   round_index: int) -> tuple[list[Candidate], Optional[str]]:
    """校验 LLM 输出，返回 ``(candidates, error)``。

    只做结构校验；引用是否存在、底座是否一致由 ``generate``/``instantiate``
    结合激活块判断。
    """
    if not isinstance(payload, Mapping):
        return [], "顶层不是 JSON 对象"
    if "candidates" not in payload or not isinstance(payload["candidates"], list):
        return [], "缺少 candidates 列表"
    raw = payload["candidates"]
    total_expected = sum(expected_modes.values())
    if len(raw) != total_expected:
        return [], f"candidates 数量为 {len(raw)}，应为 {total_expected}"
    candidates: list[Candidate] = []
    counts: dict[str, int] = {}
    for index, entry in enumerate(raw, 1):
        if not isinstance(entry, Mapping):
            return [], f"第 {index} 条候选不是对象"
        mode = str(entry.get("mode", "")).strip()
        if mode not in MODES:
            return [], f"第 {index} 条候选的 mode={mode!r} 不合法"
        family = str(entry.get("family", "")).strip()
        if not family:
            return [], f"第 {index} 条候选缺少 family"
        edits_raw = entry.get("edits") or []
        if not isinstance(edits_raw, list):
            return [], f"第 {index} 条候选的 edits 不是列表"
        edits: list[Edit] = []
        for edit in edits_raw:
            if not isinstance(edit, Mapping):
                return [], f"第 {index} 条候选的 edits 含非对象项"
            param = str(edit.get("param", "")).strip()
            if not param:
                return [], f"第 {index} 条候选的 edit 缺少 param"
            target = edit.get("to")
            edits.append(Edit(
                param=param,
                source_bucket=(str(edit["from"]) if edit.get("from") is not None else None),
                target_bucket=(str(target) if target is not None else None),
                reference=str(edit.get("reference", "") or ""),
                reason=str(edit.get("reason", "") or "")[:300],
            ))
        if mode in {"same_family", "same_family_coarse", "cross_family"} and not edits:
            return [], f"第 {index} 条候选 mode={mode} 但没有 edits"
        if mode == "explore" and len(edits) < 2:
            return [], f"第 {index} 条 explore 候选至少要改 2 个参数"
        if mode == "same_family_coarse" and len({edit.param for edit in edits}) < 2:
            return [], f"第 {index} 条粗粒度候选至少要改 2 个参数"
        counts[mode] = counts.get(mode, 0) + 1
        candidates.append(Candidate(
            mode=mode, family=family,
            landscape_id=str(entry.get("landscape_id", "") or ""),
            base_node=str(entry.get("base_node", "") or ""),
            edits=edits,
            hypothesis=str(entry.get("hypothesis", "") or "")[:300],
            question=str(entry.get("question", "") or "")[:300],
        ))

    # same_family 与 same_family_coarse 共享“同族”名额。
    same = counts.get("same_family", 0) + counts.get("same_family_coarse", 0)
    if same != expected_modes["same_family"]:
        return [], (f"同族候选 {same} 条，应为 {expected_modes['same_family']} 条")
    if counts.get("cross_family", 0) != expected_modes["cross_family"]:
        return [], (f"跨族候选 {counts.get('cross_family', 0)} 条，"
                    f"应为 {expected_modes['cross_family']} 条")
    if counts.get("explore", 0) != expected_modes["explore"]:
        return [], (f"探索候选 {counts.get('explore', 0)} 条，"
                    f"应为 {expected_modes['explore']} 条")

    next_family = payload.get("next_round_family") or {}
    if not isinstance(next_family, Mapping) or not str(next_family.get("family", "")).strip():
        return [], "缺少 next_round_family.family"
    return candidates, None


def next_family_of(payload: Any) -> Optional[dict]:
    if not isinstance(payload, Mapping):
        return None
    entry = payload.get("next_round_family")
    if not isinstance(entry, Mapping):
        return None
    family = str(entry.get("family", "")).strip()
    if not family:
        return None
    return {"family": family, "reason": str(entry.get("reason", ""))[:300]}
