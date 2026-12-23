"""State-conditioned KT rules (KRG-CASH).

V7 injected all 51 confirmed, unconditional rules every round.  V8 keeps the
same offline rule table but selects what enters the prompt:

* task filter: ``[classification only]`` / ``[regression only]`` are enforced;
* family filter: only families that are actually competing this round;
* interval filter: only rules at / next to the current bucket; when the
  current value falls in a gap between two rules, both sides are shown and
  labelled as a local curve;
* per-rule task evidence (A-tier direct tests, B-tier confounded attempts) is
  attached, never used to delete a rule unless ``policy=filter``.

Rule identity is the table's ``rule_id`` (``family|param|from>to``).  Rendering
never uses the ``direction`` field, because it is a bucket verb rather than an
effect sign; all ordering uses ``effect_z``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_RULE_PATH = ROOT / "DATA" / "Knowledge" / "kt_cash" / "v1" / "rule_table.holdout.json"

READING_GUIDE = """[How to read]
- The rules below are a relevance-filtered subset of the 51 confirmed, unconditional KT rules; rules for other tasks, inactive families, and far-away intervals are omitted.
- Each rule describes how configuration quality changes when one parameter of a family moves from one interval to another. A positive dz means moving to the right interval is better; a negative dz means it is worse. Values are average changes in block standard-deviation units.
- Support is the number of datasets validating the rule; agreement is the same-sign fraction. Higher values are more reliable.
- [local] marks a rule at or next to the current value of that parameter; [reverse] means the current value is already at the rule's target interval and the opposite move is shown; [spans] means the current value lies between the two intervals, so read the two sides as a local curve rather than as one direct move.
- [this task: ...] is evidence measured on the current dataset. "direct" counts configurations that changed only this parameter across the rule's two buckets; "confounded" counts multi-parameter changes. A conflict annotation means the direct tests on this task did not improve; it does not delete the rule unless the run is explicitly configured to filter.
- The direction is averaged over {n_datasets} datasets and does not necessarily hold for the current dataset; when it conflicts with history, follow history."""

_SCOPE_UNKNOWN = frozenset()


def _num(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _signed_num(value: Any) -> str:
    try:
        return f"{float(value):+.3f}"
    except (TypeError, ValueError):
        return str(value)


def _bucket_index(key: Any) -> Optional[int]:
    text = str(key or "")
    if text.startswith("b") and text[1:].isdigit():
        return int(text[1:])
    return None


def _scope_values(rule: Mapping[str, Any]) -> set[str]:
    scope = rule.get("task_scope") or []
    if isinstance(scope, str):
        scope = [scope]
    return {str(item).strip().lower() for item in scope if str(item).strip()}


def _scope_allows(rule: Mapping[str, Any], task_type: Optional[str]) -> bool:
    if not task_type:
        return True
    scope = _scope_values(rule)
    return not scope or str(task_type).strip().lower() in scope


def _scope_tag(rule: Mapping[str, Any]) -> str:
    scope = _scope_values(rule)
    if scope == {"classification"}:
        return "  [classification only]"
    if scope == {"regression"}:
        return "  [regression only]"
    return ""


def _rule_id(rule: Mapping[str, Any]) -> str:
    existing = str(rule.get("rule_id") or "").strip()
    if existing:
        return existing
    return (f"{rule.get('family')}|{rule.get('param')}|"
            f"{rule.get('from_bucket')}>{rule.get('to_bucket')}")


def load_rules(path: Optional[object] = None,
               task_type: Optional[str] = None) -> dict:
    """Load confirmed unconditional rules, optionally filtered by task."""
    location = Path(str(path)) if path else DEFAULT_RULE_PATH
    if not location.is_file():
        raise FileNotFoundError(f"KAMG-CASH rule table not found: {location}")
    payload = json.loads(location.read_text(encoding="utf-8"))
    rows = payload.get("rules") or []
    all_selected = [
        dict(rule) for rule in rows
        if str(rule.get("status") or "").strip().lower() == "confirmed"
        and not str(rule.get("condition") or "").strip()
    ]
    for rule in all_selected:
        rule["rule_id"] = _rule_id(rule)
    selected = [rule for rule in all_selected
                if _scope_allows(rule, task_type)]
    selected.sort(key=lambda rule: (
        str(rule.get("family") or ""),
        str(rule.get("param") or ""),
        str(rule.get("from_bucket") or ""),
        str(rule.get("to_bucket") or ""),
    ))
    n_datasets = int(payload.get("n_datasets") or 0)
    n_excluded = int(payload.get("n_excluded_benchmark") or 0)
    return {
        "rules": selected,
        "n_rules": len(selected),
        "n_all": len(all_selected),
        "n_datasets": n_datasets,
        "n_excluded": n_excluded,
        "task_type": task_type,
        "path": str(location),
    }


def _current_for(current_buckets: Optional[Mapping[str, Any]],
                 family: str, param: str) -> Optional[str]:
    if not current_buckets:
        return None
    family_map = current_buckets.get(family) or {}
    return family_map.get(param)


def rule_relevance(rule: Mapping[str, Any],
                   current_buckets: Optional[Mapping[str, Any]]) -> tuple[int, str]:
    """0 direct, 1 reverse, 2 spans, 3 adjacent, 4 family-only, 5 distant."""
    family = str(rule.get("family") or "")
    param = str(rule.get("param") or "")
    current = _current_for(current_buckets, family, param)
    if current is None:
        return 4, "family"
    source = str(rule.get("from_bucket") or "")
    target = str(rule.get("to_bucket") or "")
    if current == source:
        return 0, "direct"
    if current == target:
        return 1, "reverse"
    ci, si, ti = _bucket_index(current), _bucket_index(source), _bucket_index(target)
    if None in (ci, si, ti):
        return 4, "family"
    if min(si, ti) < ci < max(si, ti):
        return 2, "spans"
    if abs(ci - si) == 1 or abs(ci - ti) == 1:
        return 3, "adjacent"
    return 5, "distant"


def _evidence_note(evidence: Optional[Mapping[str, Any]],
                   rule_id: str) -> str:
    if not evidence:
        return ""
    item = evidence.get(rule_id) or {}
    status = str(item.get("status") or "")
    attempts = int(item.get("direct_attempts") or 0)
    better = int(item.get("direct_better") or 0)
    confounded = int(item.get("confounded_attempts") or 0)
    if status == "conflict":
        return (f"  [this task: {attempts} direct test(s), {better} better; "
                f"conflicts with history]")
    if status == "supported":
        return f"  [this task: {attempts} direct test(s), {better} better]"
    if confounded:
        return (f"  [this task: {attempts} direct, {confounded} confounded "
                f"test(s); insufficient direct evidence]")
    return ""


def _render_one(rule: Mapping[str, Any], relation: str,
                evidence: Optional[Mapping[str, Any]]) -> str:
    param = str(rule.get("param") or "")
    source = str(rule.get("from_label") or "")
    target = str(rule.get("to_label") or "")
    effect = float(rule.get("effect_z") or 0.0)
    if relation == "reverse":
        source, target = target, source
        effect = -effect
    tag = {
        "direct": "  [local]",
        "reverse": "  [reverse]",
        "spans": "  [spans current interval]",
        "adjacent": "  [adjacent]",
    }.get(relation, "")
    note = _evidence_note(evidence, _rule_id(rule))
    return (f"  {param} {source} -> {target}  "
            f"dz={_signed_num(effect)}  "
            f"support={int(rule.get('support_datasets') or 0)}  "
            f"agreement={_num(rule.get('sign_consistency'))}"
            f"{_scope_tag(rule)}{tag}{note}")


def render_rules(book: Mapping[str, Any],
                 context: Optional[Mapping[str, Any]] = None,
                 evidence: Optional[Mapping[str, Any]] = None
                 ) -> tuple[str, dict]:
    """Render the relevant rule subset and return ``(text, audit)``."""
    context = context or {}
    rules = list(book.get("rules") or [])
    family_filter = bool(context.get("family_filter", True))
    interval_filter = bool(context.get("interval_filter", True))
    max_rules = max(1, int(context.get("max_rules") or 18))
    active = {str(name) for name in (context.get("active_families") or [])
              if str(name)}
    current_buckets = context.get("current_buckets") or {}

    audit: dict[str, Any] = {
        "n_total": len(rules),
        "n_family": 0,
        "n_rendered": 0,
        "n_omitted": 0,
        "omitted_reasons": {},
        "active_families": sorted(active),
        "current_buckets": {str(f): dict(m) for f, m in current_buckets.items()},
    }
    family_filtered: list[tuple[int, str, dict]] = []
    for rule in rules:
        family = str(rule.get("family") or "")
        if family_filter and active and family not in active:
            audit["omitted_reasons"]["inactive_family"] = (
                audit["omitted_reasons"].get("inactive_family", 0) + 1)
            continue
        rank, relation = rule_relevance(rule, current_buckets)
        family_filtered.append((rank, relation, rule))
    audit["n_family"] = len(family_filtered)

    selected = family_filtered
    if interval_filter:
        local = [item for item in family_filtered if item[0] <= 3]
        distant = [item for item in family_filtered if item[0] >= 5]
        # If a family/parameter has no local rule, keep at most its two
        # nearest rules (one on each side when possible) so a gap is readable.
        if not local:
            nearest = sorted(
                distant,
                key=lambda item: (item[0], -abs(
                    float(item[2].get("effect_z") or 0.0))))
            kept: list[tuple[int, str, dict]] = []
            per_param: dict[tuple[str, str], int] = {}
            for item in nearest:
                key = (str(item[2].get("family") or ""),
                       str(item[2].get("param") or ""))
                if per_param.get(key, 0) >= 2:
                    continue
                per_param[key] = per_param.get(key, 0) + 1
                kept.append(item)
            local = kept
        selected = local
        if distant and local:
            audit["omitted_reasons"]["distant_interval"] = len(distant)

    selected.sort(key=lambda item: (
        item[0], -abs(float(item[2].get("effect_z") or 0.0)),
        str(item[2].get("family") or ""), str(item[2].get("param") or ""),
        str(item[2].get("from_bucket") or "")))
    if len(selected) > max_rules:
        audit["omitted_reasons"]["max_rules"] = len(selected) - max_rules
        selected = selected[:max_rules]

    lines = [READING_GUIDE.format(n_datasets=book.get("n_datasets") or 0), ""]
    if not selected:
        lines.append("No common-knowledge rule is locally relevant this round; "
                     "rely on history and local knowledge.")
    else:
        lines.append(
            f"Below are {len(selected)} of {len(rules)} rules relevant to this "
            f"round (active families and current intervals).")
    current_family = None
    for rank, relation, rule in selected:
        family = str(rule.get("family") or "")
        if family != current_family:
            lines.append("")
            lines.append(family)
            current_family = family
        lines.append(_render_one(rule, relation, evidence))
    audit["n_rendered"] = len(selected)
    audit["n_omitted"] = len(rules) - len(selected)
    return "\n".join(lines), audit


def rule_ids_for_config(book: Mapping[str, Any], family: str,
                        config: Mapping[str, Any],
                        current_buckets: Optional[Mapping[str, Any]] = None
                        ) -> list[str]:
    """Rules relevant to a proposed configuration (family + local interval)."""
    family = str(family or "")
    prefix = f"{family}__"
    present = {name[len(prefix):] for name in config if name.startswith(prefix)}
    ids: list[str] = []
    for rule in book.get("rules") or []:
        if str(rule.get("family") or "") != family:
            continue
        param = str(rule.get("param") or "")
        if param not in present:
            continue
        current = _current_for(current_buckets, family, param)
        source = str(rule.get("from_bucket") or "")
        target = str(rule.get("to_bucket") or "")
        if current is None:
            continue
        if current in {source, target}:
            ids.append(_rule_id(rule))
            continue
        ci, si, ti = _bucket_index(current), _bucket_index(source), _bucket_index(target)
        if None not in (ci, si, ti) and (abs(ci - si) <= 1 or abs(ci - ti) <= 1):
            ids.append(_rule_id(rule))
    return ids


__all__ = ["load_rules", "render_rules", "rule_relevance",
           "rule_ids_for_config", "READING_GUIDE"]
