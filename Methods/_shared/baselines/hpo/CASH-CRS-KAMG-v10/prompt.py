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


def _compact_value(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        rounded = float(f"{value:.5g}")
        if rounded.is_integer() and abs(rounded) < 1e16:
            return int(rounded)
        return rounded
    return value


def build_tried_block(rows: Sequence[Mapping[str, Any]],
                      scope: str = "all") -> str:
    """Compact memory of evaluated configurations for duplicate avoidance."""
    use_rows = list(rows)
    if str(scope or "all").lower() == "llm":
        use_rows = [row for row in use_rows
                    if str(row.get("action") or "").upper().startswith("LLM")]
    if not use_rows:
        return ""
    header = ("All configurations already evaluated. Do not repeat any of these exact configurations; "
              "small refinements/neighbouring values around them (especially around the best result) "
              "are allowed and encouraged:")
    if str(scope or "all").lower() == "llm":
        header = ("Your previous LLM proposals. Do not repeat any of these exact configurations; "
                  "small refinements/neighbouring values around them (especially around the best result) "
                  "are allowed and encouraged:")
    lines = [header]
    for row in use_rows:
        family = str(row.get("family") or "")
        config = dict(row.get("config") or {})
        prefix = f"{family}__"
        values = {
            name[len(prefix):]: _compact_value(value)
            for name, value in config.items()
            if name.startswith(prefix) and not name.endswith("_mode")
        }
        short = json.dumps(values, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
        lines.append(f"- trial {row.get('trial')}: {family} {short}")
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

{context.get('tried_block') or ''}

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


# ── V10 lean/free prompt variant ────────────────────────────────────────
LEAN_SYSTEM_PROMPT = """You are an expert machine-learning engineer and AutoML optimizer for tabular data. Your goal is to find the model family and hyperparameters with the lowest validation loss within a strict evaluation budget.

You receive the complete search space, the training-set profile, and the evaluated configurations so far. Use your knowledge of ML models and hyperparameter tuning together with the measured results on this dataset to propose strong configurations.

[Guidelines]
- Follow the exact output schema in the user message and return JSON only.
- Use only model families, parameter names, and values listed in the search space. Omitted parameters take their default values.
- You are free to choose any model family in the search space. Consider the strongest families for this kind of tabular task and vary hyperparameters meaningfully.
- Each round, include a mix of: (a) at least one strong refinement/exploitation of the best configurations so far, and (b) other configurations that explore promising alternative families or substantially different hyperparameter regimes.
- Do not repeat any configuration that has already been evaluated or that appears earlier in the same round.
- Prefer configurations likely to minimize validation loss; do not propose weak models just for diversity.
- Keep each `why` short and concrete. Use `source` = history for evidence from evaluated trials, and `explore` for your own ML knowledge."""


def build_lean_user_prompt(context: Mapping[str, Any]) -> str:
    expected = int(context.get("n_candidates") or 5)
    return f"""I have a {str(context.get('task_type') or 'classification')} problem using dataset {context.get('dataset')}. Recommend {expected} distinct model configurations and their hyperparameters for the next round.

1. Search space

{context.get('search_space_block')}

Stay within the search space:
- Use only the models, parameters, and values listed above;
- Parameter names in `hyperparameters` must not carry the model prefix (write `max_depth`, not `xgboost__max_depth`);
- Only give currently active parameters; omitted active parameters take their default values;
- Do not write switches ending in `_mode`; the system sets them automatically;
- Respect all parameter ranges and forbidden combinations.

2. Training-set profile

{context.get('dataset_profile')}

3. Evaluated configurations ({context.get('n_eval')} so far; current best first)

{context.get('history_block')}

{context.get('tried_block') or ''}

4. Per-family evaluation summary

{context.get('family_block')}

5. Output requirements

Return JSON only (no Markdown code fences, no extra text), with exactly this structure:
{{
  "analysis": "brief plan for this round (<=160 characters)",
  "configs": [
    {{"model": "model name from the search space",
     "hyperparameters": {{"parameter name": value}},
     "why": "short concrete reason (<=60 characters)",
     "source": "history|explore"}}
  ]
}}
Give exactly {expected} items in `configs`, all distinct from each other and from every evaluated configuration above.
Models already tried: {context.get('tried_models')}
"""


def build_full_repair_prompt(original_user: str, issues: Sequence[str],
                             expected: int = 5) -> str:
    body = "\n".join(f"- {issue}" for issue in issues)
    return f"""{original_user}

---
[Repair request]
Your previous response had the following problems:
{body}

Return a complete corrected JSON object with the same schema (analysis + configs). Provide exactly {expected} valid configurations, all distinct from each other and from all evaluated configurations listed above. Do not include Markdown fences or any text outside the JSON object."""


# ── V10 structured slot plan + programmatic reflection ──────────────────
SLOTS_SYSTEM_PROMPT = LEAN_SYSTEM_PROMPT + """

[Slot-aware search control]
Each round you receive a slot table derived from measured history. Treat it as guidance to balance exploitation and exploration: produce one configuration per slot where possible, following its family and base-configuration constraints. If the measured history clearly contradicts a suggested base, follow the history and explain briefly in `why`. Never propose a configuration that already appears in the evaluated list."""


def _best_rows_by_family(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict]:
    best: dict[str, dict] = {}
    for row in rows:
        if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
            continue
        if row.get("cost") is None:
            continue
        try:
            cost = float(row["cost"])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(cost):
            continue
        family = str(row.get("family") or "")
        if not family:
            continue
        prev = best.get(family)
        if prev is None or cost < float(prev.get("cost")):
            best[family] = dict(row)
    return best


def _short_row_config(row: Mapping[str, Any]) -> str:
    family = str(row.get("family") or "")
    config = dict(row.get("config") or {})
    prefix = f"{family}__"
    values = {
        name[len(prefix):]: _compact_value(value)
        for name, value in config.items()
        if name.startswith(prefix) and not name.endswith("_mode")
    }
    return json.dumps(values, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def build_reflection_block(rows: Sequence[Mapping[str, Any]],
                           limit: int = 3) -> str:
    best = _best_rows_by_family(rows)
    if not best:
        return "- (no successful evaluation yet)"
    ranked = sorted(best.items(), key=lambda item: float(item[1].get("cost")))
    lines: list[str] = []
    for family, best_row in ranked[:max(1, int(limit))]:
        fam_rows = [dict(row) for row in rows
                    if str(row.get("family") or "") == family]
        good = [row for row in fam_rows
                if str(row.get("status") or "SUCCESS").upper() == "SUCCESS"
                and row.get("cost") is not None]
        good.sort(key=lambda row: float(row["cost"]))
        prev = good[1] if len(good) > 1 else None
        changed = ""
        if prev is not None:
            prev_vals = json.loads(_short_row_config(prev))
            best_vals = json.loads(_short_row_config(best_row))
            diffs = []
            for key in sorted(set(prev_vals) | set(best_vals)):
                if prev_vals.get(key) != best_vals.get(key):
                    diffs.append(f"{key}:{prev_vals.get(key)}->{best_vals.get(key)}")
            changed = "; ".join(diffs[:4]) or "no parameter change"
        recent = []
        for row in fam_rows[-3:]:
            if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
                recent.append("FAILED")
            else:
                recent.append(_num(row.get("cost")))
        detail = dict(best_row.get("detail") or {})
        why = str(detail.get("why") or "").strip().replace("\n", " ")[:120]
        source = str(detail.get("source") or "").strip()
        line = (f"- {family}: best={_num(best_row.get('cost'))} (trial {best_row.get('trial')}); "
                f"prev_best={'—' if prev is None else _num(prev.get('cost'))}; "
                f"changed={changed or '—'}; recent=[{', '.join(recent)}]")
        if why:
            line += f"; why={why!r}"
            if source:
                line += f" ({source})"
        lines.append(line)
    return "\n".join(lines)


def build_slot_block(rows: Sequence[Mapping[str, Any]], task_type: str,
                     available_families: Sequence[str]) -> str:
    best = _best_rows_by_family(rows)
    families = [str(name) for name in available_families if name]
    if not families:
        families = sorted({str(row.get("family") or "") for row in rows
                           if row.get("family")})
    evaluated = {str(row.get("family") or "") for row in rows
                 if row.get("family")}
    family_counts: dict[str, int] = {}
    for row in rows:
        fam = str(row.get("family") or "")
        if fam:
            family_counts[fam] = family_counts.get(fam, 0) + 1
    if not best:
        # No successful row yet: ask for diverse strong families.
        preferred = [f for f in ("lightgbm", "xgboost", "catboost",
                                 "extra_trees", "random_forest", "mlp") if f in families]
        picks = (preferred + [f for f in families if f not in preferred])[:5]
        lines = ["- No successful trial yet; propose one strong configuration for each family: "
                 + ", ".join(picks)]
        return "\n".join(lines)
    ranked = sorted(best.items(), key=lambda item: float(item[1].get("cost")))
    best_family, best_row = ranked[0]
    costs = [float(row.get("cost")) for _, row in ranked]
    lo, hi = min(costs), max(costs)
    total = max(1, len(rows))
    priority: list[tuple[float, str, dict]] = []
    for family, row in ranked:
        cost = float(row.get("cost"))
        quality = 1.0 if hi <= lo else 1.0 - (cost - lo) / (hi - lo)
        n = max(1, family_counts.get(family, 1))
        bonus = 0.35 * math.sqrt(math.log(total + 2.0) / (n + 1.0))
        priority.append((quality + bonus, family, row))
    priority.sort(key=lambda item: (-item[0], item[1]))
    alt_families = [family for _, family, _ in priority if family != best_family]
    e2_family = alt_families[0] if alt_families else best_family
    e2_row = best[e2_family]
    if e2_family == best_family:
        fam_good = sorted([row for row in rows
                           if str(row.get("family") or "") == best_family
                           and str(row.get("status") or "SUCCESS").upper() == "SUCCESS"
                           and row.get("cost") is not None],
                          key=lambda row: float(row["cost"]))
        e2_row = fam_good[1] if len(fam_good) > 1 else best_row
    remaining_alts = [family for family in alt_families if family != e2_family]
    s1_family = remaining_alts[0] if remaining_alts else None
    if s1_family is None:
        untried_pref = [f for f in ("lightgbm", "xgboost", "catboost",
                                    "extra_trees", "random_forest",
                                    "hist_gradient_boosting", "mlp") if f in families]
        untried = [f for f in untried_pref + families
                   if f not in evaluated and f not in {best_family, e2_family}]
        if untried:
            s1_family = untried[0]
        else:
            s1_family = next((f for f in families if f not in {best_family, e2_family}),
                             best_family)
    s1_row = best.get(s1_family)
    used = {best_family, e2_family, s1_family}
    untried_pref = [f for f in ("lightgbm", "xgboost", "catboost",
                                "extra_trees", "random_forest",
                                "hist_gradient_boosting", "gradient_boosting",
                                "mlp", "ridge", "elastic_net", "k_nearest_neighbors",
                                "libsvm_svc") if f in families]
    untried = [f for f in untried_pref + families
               if f not in evaluated and f not in used]
    if untried:
        r1_family = untried[0]
    else:
        candidates = [f for f in families if f not in used]
        if not candidates:
            candidates = list(families)
        r1_family = min(candidates, key=lambda f: (family_counts.get(f, 0), f))
    lines = [
        "Measured family priority (PUCT-like = normalized best quality + exploration bonus; higher is better): " +
        ", ".join(f"{family}({priority_value:.2f}, n={family_counts.get(family, 0)})"
                  for priority_value, family, _ in priority[:8]),
        "Slot plan (produce one new distinct configuration per slot; follow the family/base guidance unless history clearly says otherwise):",
        f"- E1 [exploit best] family={best_family}; base=trial {best_row.get('trial')} {_short_row_config(best_row)}; make a small 1-2 parameter refinement around this base.",
        f"- E2 [exploit strong alternative] family={e2_family}; base=trial {e2_row.get('trial')} {_short_row_config(e2_row)}; refine or improve this base with 1-3 parameter changes.",
        f"- X1 [bold same-family explore] family={best_family}; base=trial {best_row.get('trial')}; make at least 3 parameter changes or move to a clearly different region within this family.",
        f"- S1 [switch family] family={s1_family}; " +
        (f"base=trial {s1_row.get('trial')} {_short_row_config(s1_row)}; improve it." if s1_row else "no successful base yet; propose a strong configuration for this family."),
        f"- R1 [distant/novel explore] family={r1_family}; " +
        ("untried family; propose a strong configuration." if r1_family not in evaluated else "least-evaluated family; propose a configuration far from previous points."),
    ]
    lines.append("Output items MUST include the slot label (`E1`, `E2`, `X1`, `S1`, `R1`) in order.")
    return "\n".join(lines)


def build_slots_user_prompt(context: Mapping[str, Any]) -> str:
    expected = int(context.get("n_candidates") or 5)
    return f"""I have a {str(context.get('task_type') or 'classification')} problem using dataset {context.get('dataset')}. Recommend {expected} distinct model configurations and their hyperparameters for the next round, following the slot plan.

1. Search space

{context.get('search_space_block')}

Stay within the search space:
- Use only the models, parameters, and values listed above;
- Parameter names in `hyperparameters` must not carry the model prefix;
- Only give currently active parameters; omitted active parameters take their default values;
- Do not write switches ending in `_mode`; the system sets them automatically;
- Respect all parameter ranges and forbidden combinations.

2. Training-set profile

{context.get('dataset_profile')}

3. Evaluated configurations ({context.get('n_eval')} so far; current best first)

{context.get('history_block')}

{context.get('tried_block') or ''}

4. Per-family evaluation summary

{context.get('family_block')}

5. Programmatic reflection on recent progress

{context.get('reflection_block') or '- (none yet)'}

6. Slot plan for this round

{context.get('slot_block') or '- (no slot plan)'}

7. Output requirements

Return JSON only (no Markdown code fences, no extra text), with exactly this structure:
{{
  "analysis": "brief plan for this round (<=160 characters)",
  "configs": [
    {{"slot": "E1",
     "model": "model name from the search space",
     "hyperparameters": {{"parameter name": value}},
     "why": "short concrete reason (<=60 characters)",
     "source": "history|explore"}}
  ]
}}
Give exactly {expected} items in `configs`, all distinct from each other and from every evaluated configuration above.
Models already tried: {context.get('tried_models')}
"""
