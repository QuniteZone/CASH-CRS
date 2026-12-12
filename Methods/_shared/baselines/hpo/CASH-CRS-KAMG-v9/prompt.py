"""English prompt templates for KAMG-CASH.

Every block is fixed text assembled from measured values; no LLM writes or
rewrites prompt content.  The seven user sections follow design section 3.2.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = """You are an AutoML assistant for tabular data. Your goal is to find the configuration with the lowest validation loss within a limited budget, not to list common models.

Each round you receive the search space, training-set profile, evaluated configurations, per-family statistics, common knowledge, and local knowledge.

[Evidence priority]
This dataset's history > local knowledge > common knowledge. If any knowledge conflicts with history, follow history.
Local knowledge comes from similar datasets and is valid only for parameters that appear in the blocks; when the terrain says "no usable direction", do not invent a direction from it.
Common knowledge below is already filtered to the current task, the active families, and the intervals at or next to the current value. A rule marked [this task: ... conflicts with history] has direct tests on this dataset that did not improve; follow history and treat that rule as unreliable. A rule with [local] is directly applicable; [reverse] means the useful move is the opposite of the printed direction; [spans current interval] is a local curve, not a one-step move.
Common knowledge is the average direction across datasets. Use it only to judge the direction of a move when historical evidence is insufficient; do not use it to override history.

[Selection policy]
1. Look at history first: the currently best family is usually worth further investment. Most proposals should make evidence-based local changes around the family of the current best configuration; only a minority should switch families or explore uncovered regions. Do not sacrifice quality to cover more families.
2. The terrain reports the effect of changing exactly one parameter by one bucket; it is not the effect of changing two parameters at once. If a terrain line says a move spans more than one bucket, it is a coarse direction, not a one-step move. When a terrain conclusion recommends trying a pair, follow it.
3. The terrain reference point is chosen in this order: the best evaluated configuration of that family in the whole history if the terrain nodes cover it; otherwise the best coverable configuration; otherwise a measured one-parameter, one-bucket neighbour. The block states which case applies. If the reference is not the global best, follow the global best when they conflict.
4. Reliability: rule support is the number of datasets; terrain "records" are scan density, not the number of datasets. Read "datasets / effective datasets" for cross-dataset reliability, not raw record counts.
5. The 5 proposals in one round must be distinct from each other and from all previously evaluated configurations.

[Hard constraints]
Use only the models, parameters, and values listed in the search space; do not prefix parameter names with the model name; only include active parameters; omitted parameters take their default values; do not write switches ending in `_mode`. Any out-of-range item will be discarded entirely.

[Output]
Return exactly the JSON structure given in the User message. Do not output explanations, prefixes/suffixes, or Markdown code fences.
Each `why` must state whether the evidence comes from history, common knowledge, or local knowledge; `source` must be one of `history`, `common`, `local`, `explore`, consistent with `why`. If evidence is insufficient, make a small exploratory step within the search space; do not fabricate intervals, parameters, conclusions, or historical results."""

OUTPUT_EXAMPLE = """Example (format only; the values are not recommendations):
{
  "analysis": "...",
  "configs": [
    {"model": "xgboost",
     "hyperparameters": {"n_estimators": 900, "learning_rate": 0.05, "max_depth": 6},
     "why": "common: more trees help; local: depth is already near its peak",
     "source": "common"}
  ]
}"""


def _num(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number or not math.isfinite(number):
        return str(value)
    return f"{number:.{digits}f}"


def _short_config(family: str, config: Mapping[str, Any]) -> str:
    prefix = f"{family}__"
    values = {
        name[len(prefix):]: value for name, value in config.items()
        if name.startswith(prefix) and not name.endswith("_mode")
    }
    return json.dumps(values, ensure_ascii=False, sort_keys=True, default=str)


def _metrics(row: Mapping[str, Any], task_type: str) -> str:
    if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
        return f"FAILED ({row.get('status') or 'unknown'})"
    if str(task_type) == "classification":
        parts = []
        if row.get("accuracy") is not None:
            parts.append(f"accuracy={_num(row.get('accuracy'))}")
        if row.get("log_loss") is not None:
            parts.append(f"log_loss={_num(row.get('log_loss'))}")
        if not parts and row.get("cost") is not None:
            parts.append(f"loss={_num(row.get('cost'))}")
        return ", ".join(parts) or "result unavailable"
    parts = []
    if row.get("mse") is not None:
        parts.append(f"mse={_num(row.get('mse'))}")
    if row.get("mae") is not None:
        parts.append(f"mae={_num(row.get('mae'))}")
    if not parts and row.get("cost") is not None:
        parts.append(f"loss={_num(row.get('cost'))}")
    return ", ".join(parts) or "result unavailable"


def _trial_line(row: Mapping[str, Any], task_type: str) -> str:
    family = str(row.get("family") or "")
    config = dict(row.get("config") or {})
    return (f"- trial {row.get('trial')}: model={family}, "
            f"{_metrics(row, task_type)}, "
            f"hyperparameters={_short_config(family, config)}")


def build_history_block(rows: Sequence[Mapping[str, Any]],
                        task_type: str) -> str:
    rows = [dict(row) for row in rows]
    lines = ["Best 10 by loss (lowest first; the first line is the current best):"]
    successful = [row for row in rows
                  if str(row.get("status") or "SUCCESS").upper() == "SUCCESS"
                  and row.get("cost") is not None]
    successful.sort(key=lambda row: (
        float(row["cost"]),
        float(row["log_loss"]) if row.get("log_loss") is not None else math.inf,
        float(row["mae"]) if row.get("mae") is not None else math.inf))
    if successful:
        lines.extend(_trial_line(row, task_type) for row in successful[:10])
    else:
        lines.append("- (no successful evaluation yet)")
    lines.append("")
    lines.append("Most recent 10 (chronological):")
    if rows:
        lines.extend(_trial_line(row, task_type) for row in rows[-10:])
    else:
        lines.append("- (no evaluation yet)")
    return "\n".join(lines)


def build_family_block(rows: Sequence[Mapping[str, Any]],
                       shrinkage: float = 3.0,
                       available_families: Sequence[str] | None = None) -> str:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("family") or ""), []).append(dict(row))
    stats = []
    for family, items in grouped.items():
        successful = [item for item in items
                      if str(item.get("status") or "SUCCESS").upper() == "SUCCESS"
                      and item.get("cost") is not None]
        costs = sorted(float(item["cost"]) for item in successful)
        best = costs[0] if costs else None
        median = (costs[len(costs) // 2] if len(costs) % 2
                  else (costs[len(costs) // 2 - 1] + costs[len(costs) // 2]) / 2.0) \
            if costs else None
        quality = 1.0 / (1.0 + median) if median is not None else 0.0
        reliability = (len(successful) / (len(successful) + max(shrinkage, 1e-9))
                       * quality)
        last3 = items[-3:]
        stats.append((reliability, family, len(items), len(successful),
                      best, median, last3))
    stats.sort(key=lambda item: (-item[0], item[1]))
    lines = ["This table is measured on the current dataset; it is sorted by "
             "shrunk reliability, not by best loss.",
             "- family | evaluated n | successful n | best loss | median loss | last 3"]
    if not stats:
        lines.append("- (no family has been evaluated yet)")
    for _reliability, family, n_eval, n_success, best, median, last3 in stats:
        recent = []
        for item in last3:
            if (str(item.get("status") or "SUCCESS").upper() != "SUCCESS"
                    or item.get("cost") is None):
                recent.append("FAILED")
            else:
                recent.append(_num(item.get("cost")))
        lines.append(
            f"- {family} | {n_eval} | {n_success} | "
            f"{'—' if best is None else _num(best)} | "
            f"{'—' if median is None else _num(median)} | "
            f"{', '.join(recent) if recent else '—'}")
    if available_families:
        missing = sorted({str(name) for name in available_families
                          if name and str(name) not in grouped})
        if missing:
            lines.append("- (not evaluated) " + ", ".join(missing))
    return "\n".join(lines)


def build_user_prompt(context: Mapping[str, Any]) -> str:
    task_type = str(context.get("task_type") or "classification")
    return f"""I have a {task_type} problem using dataset {context.get('dataset')}. Recommend 5 models and their hyperparameters.
At least 3 of the 5 should be used to improve the family with the best historical performance; at most 2 may try other families. Do not sacrifice quality just to cover more families.

1. Actual experimental search space

{context.get('search_space_block')}

Parameters not written take their default values. A proposal that contains a parameter not belonging to its family is discarded entirely.
Do not write switches ending in `_mode`; the system sets them automatically.

Stay within the search space:
1. Use only the models, parameters, and values listed above;
2. Parameter names in `hyperparameters` must not carry the model prefix (write `max_depth`, not `xgboost__max_depth`);
3. Only give currently active parameters;
4. Omitted active parameters take their default values;
5. Respect all conditions and forbidden combinations.

2. Training-set profile

{context.get('dataset_profile')}

3. Evaluated configurations

There are {context.get('n_eval')} evaluations. The best 10 by loss are listed first (the first line is the current best), followed by the 10 most recent.
{context.get('history_block')}

4. Per-family evaluation summary

{context.get('family_block')}

Reliability note: the rule table's support counts datasets; the terrain's record counts are scan density within a dataset, not the number of datasets. The terrain header reports both "datasets" and "effective datasets".

5. Common knowledge (cross-dataset rules; filtered to the current task, active families, and current intervals; positive = better)

{context.get('rules_block')}

6. Local knowledge (single-parameter measurements on similar datasets; reference = best coverable configuration; gain positive = better)

{context.get('terrain_block')}

7. Output requirements

{OUTPUT_EXAMPLE}

Models already recommended: {context.get('tried_models')}
If there are model families not yet tried, consider them.

Return JSON only:
{{
  "analysis": "what reference information this round uses and what it plans to verify (<=120 characters)",
  "configs": [
    {{"model": "model name",
     "hyperparameters": {{"parameter name": value}},
     "why": "<=40 characters",
     "source": "history|common|local|explore"}}
  ]
}}"""


def build_repair_prompt(issues: Sequence[str]) -> str:
    body = "\n".join(f"- {issue}" for issue in issues)
    return f"""The following items could not be executed:
{body}

Return only those items again, same count and structure.
Return JSON only, no explanation."""
