"""The 51 confirmed, unconditional KT rules rendered as English text."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_RULE_PATH = ROOT / "DATA" / "Knowledge" / "kt_cash" / "v1" / "rule_table.holdout.json"

READING_GUIDE = """[How to read]
- Each rule describes how configuration quality changes when one parameter of a family moves from one interval to another.
- A positive dz means moving to the right interval is better; a negative dz means it is worse. Values are average changes in block standard-deviation units.
- Support is the number of datasets validating the rule; agreement is the same-sign fraction. Higher values are more reliable.
- Rules marked [classification only] / [regression only] apply only to that task; unmarked rules apply to both.
- The direction is averaged over {n_datasets} datasets and does not necessarily hold for the current dataset; when it conflicts with history, follow history."""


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


def _scope_tag(rule: Mapping[str, Any]) -> str:
    scope = rule.get("task_scope") or []
    if isinstance(scope, str):
        scope = [scope]
    scope = {str(item) for item in scope}
    if scope == {"classification"}:
        return "  [classification only]"
    if scope == {"regression"}:
        return "  [regression only]"
    return ""


def load_rules(path: Optional[object] = None) -> dict:
    """Load and filter to ``confirmed`` rules with no condition."""
    location = Path(str(path)) if path else DEFAULT_RULE_PATH
    if not location.is_file():
        raise FileNotFoundError(f"KAMG-CASH rule table not found: {location}")
    payload = json.loads(location.read_text(encoding="utf-8"))
    rows = payload.get("rules") or []
    selected = [
        dict(rule) for rule in rows
        if str(rule.get("status") or "").strip().lower() == "confirmed"
        and not str(rule.get("condition") or "").strip()
    ]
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
        "n_datasets": n_datasets + n_excluded if n_datasets else 0,
        "path": str(location),
    }


def render_rules(book: Mapping[str, Any]) -> str:
    """Render the reading guide and all rules, grouped by family."""
    rules = list(book.get("rules") or [])
    lines = [READING_GUIDE.format(n_datasets=book.get("n_datasets") or "the source"),
             "", f"Below are all {len(rules)} rules, grouped by family."]
    current = None
    width_param = max([len(str(rule.get("param") or "")) for rule in rules] + [12])
    width_from = max([len(str(rule.get("from_label") or "")) for rule in rules] + [8])
    width_to = max([len(str(rule.get("to_label") or "")) for rule in rules] + [8])
    for rule in rules:
        family = str(rule.get("family") or "")
        if family != current:
            lines.append("")
            lines.append(family)
            current = family
        param = str(rule.get("param") or "").ljust(width_param)
        source = str(rule.get("from_label") or "").ljust(width_from)
        target = str(rule.get("to_label") or "").ljust(width_to)
        lines.append(
            f"  {param} {source} -> {target}  "
            f"dz={_signed_num(rule.get('effect_z'))}  "
            f"support={int(rule.get('support_datasets') or 0)}  "
            f"agreement={_num(rule.get('sign_consistency'))}{_scope_tag(rule)}"
        )
    return "\n".join(lines)
