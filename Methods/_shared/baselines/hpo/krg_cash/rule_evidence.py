"""Per-rule evidence on the current task (KRG-CASH).

The KT rule table is an offline average over datasets; it must not be trusted
blindly on a new task.  This module replays the task's own history and counts
two evidence tiers:

* **A-tier (direct)**: a configuration that differs from the family's incumbent
  in exactly one parameter and whose bucket moves across the rule's
  ``from -> to`` pair.  This is the only tier that can mark a rule as
  ``conflict`` and, under ``policy=filter``, remove it.
* **B-tier (confounded)**: a configuration that changed several parameters but
  still moved this rule's parameter across the rule's pair.  It is reported as
  a weak signal only, because the outcome can be caused by the other changes.

The default policy is ``annotate``: rules are never deleted by a single
counterexample.  ``filter`` removes only A-tier conflicts with at least
``min_direct`` attempts.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

_EPS = 1e-12


def _cost(row: Mapping[str, Any]) -> Optional[float]:
    if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
        return None
    try:
        value = float(row.get("cost"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _prefix_params(config: Mapping[str, Any], family: str) -> dict[str, Any]:
    prefix = f"{family}__"
    return {name[len(prefix):]: value for name, value in config.items()
            if name.startswith(prefix) and not name.endswith("_mode")}


def _changed(left: Mapping[str, Any], right: Mapping[str, Any],
             family: str) -> set[str]:
    lparams = _prefix_params(left, family)
    rparams = _prefix_params(right, family)
    names = set(lparams) | set(rparams)
    return {name for name in names
            if name in lparams and name in rparams
            and str(lparams[name]) != str(rparams[name])}


def _bucket(landscape, family: str, param: str, value: Any) -> Optional[str]:
    if value is None:
        return None
    spec = landscape.spec(family, param) or {}
    try:
        return landscape.bucket_key(spec, value)
    except Exception:  # noqa: BLE001 - missing spec -> no evidence
        return None


def _bucket_index(key: Optional[str]) -> Optional[int]:
    text = str(key or "")
    if text.startswith("b") and text[1:].isdigit():
        return int(text[1:])
    return None


def _moves_rule(landscape, family: str, rule: Mapping[str, Any],
                before: Mapping[str, Any], after: Mapping[str, Any]
                ) -> tuple[bool, bool]:
    """Return (matches_rule, is_direct_candidate)."""
    param = str(rule.get("param") or "")
    before_bucket = _bucket(landscape, family, param,
                            before.get(f"{family}__{param}"))
    after_bucket = _bucket(landscape, family, param,
                           after.get(f"{family}__{param}"))
    if before_bucket is None or after_bucket is None:
        return False, False
    source = str(rule.get("from_bucket") or "")
    target = str(rule.get("to_bucket") or "")
    pair = {before_bucket, after_bucket}
    return pair == {source, target}, True


def assess_rules(rules: Sequence[Mapping[str, Any]],
                 rows: Sequence[Mapping[str, Any]],
                 landscape,
                 min_direct: int = 2,
                 min_confounded: int = 2) -> dict[str, dict]:
    """Replay task history and return evidence keyed by ``rule_id``."""
    by_family: dict[str, list[Mapping[str, Any]]] = {}
    for rule in rules:
        by_family.setdefault(str(rule.get("family") or ""), []).append(rule)
    result: dict[str, dict] = {
        str(rule.get("rule_id")): {
            "rule_id": str(rule.get("rule_id")),
            "direct_attempts": 0,
            "direct_better": 0,
            "direct_worse": 0,
            "confounded_attempts": 0,
            "confounded_better": 0,
            "confounded_worse": 0,
            "status": "insufficient",
            "examples": [],
        }
        for rule in rules
    }

    ordered = sorted(rows, key=lambda row: (
        int(row.get("trial") or 0), int(row.get("round") or 0)))
    incumbent: dict[str, tuple[float, Mapping[str, Any]]] = {}
    for row in ordered:
        family = str(row.get("family") or "")
        if not family:
            continue
        if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
            continue
        current = _cost(row)
        config = dict(row.get("config") or {})
        previous = incumbent.get(family)
        if previous is not None:
            prev_cost, prev_config = previous
            changed = _changed(prev_config, config, family)
            for rule in by_family.get(family, []):
                rid = str(rule.get("rule_id"))
                matched, _ = _moves_rule(
                    landscape, family, rule, prev_config, config)
                if not matched:
                    continue
                item = result[rid]
                if len(changed) == 1:
                    item["direct_attempts"] += 1
                    if current is None or current >= prev_cost - _EPS:
                        item["direct_worse"] += 1
                    else:
                        item["direct_better"] += 1
                    if len(item["examples"]) < 3:
                        item["examples"].append({
                            "trial": row.get("trial"),
                            "delta": (None if current is None
                                      else round(current - prev_cost, 6)),
                        })
                elif len(changed) > 1:
                    item["confounded_attempts"] += 1
                    if current is None or current >= prev_cost - _EPS:
                        item["confounded_worse"] += 1
                    else:
                        item["confounded_better"] += 1
        if current is not None and (
                previous is None or current < previous[0] - _EPS):
            incumbent[family] = (current, config)

    for item in result.values():
        direct = int(item["direct_attempts"])
        better = int(item["direct_better"])
        worse = int(item["direct_worse"])
        confounded = int(item["confounded_attempts"])
        c_worse = int(item["confounded_worse"])
        c_better = int(item["confounded_better"])
        if direct >= min_direct and better == 0 and worse >= 1:
            item["status"] = "conflict"
        elif better >= 1:
            item["status"] = "supported"
        elif confounded >= min_confounded and c_better == 0 and c_worse >= 1:
            item["status"] = "weak_conflict"
        else:
            item["status"] = "insufficient"
    return result


def filter_ids(evidence: Mapping[str, Mapping[str, Any]],
               policy: str = "annotate", min_direct: int = 2) -> set[str]:
    """Rule ids removed under ``policy=filter`` (A-tier conflicts only)."""
    if str(policy or "").strip().lower() != "filter":
        return set()
    return {str(rule_id) for rule_id, item in evidence.items()
            if item.get("status") == "conflict"
            and int(item.get("direct_attempts") or 0) >= min_direct}


def summary(evidence: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    counts = {"conflict": 0, "supported": 0, "weak_conflict": 0,
              "insufficient": 0}
    for item in evidence.values():
        status = str(item.get("status") or "insufficient")
        counts[status] = counts.get(status, 0) + 1
    return counts


__all__ = ["assess_rules", "filter_ids", "summary"]
