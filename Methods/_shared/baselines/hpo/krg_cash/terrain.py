"""State-conditioned family terrain (KRG-CASH).

The terrain selects the source blocks, the displayed families, and the reference
configuration from the same queue window, and aggregated blocks by raw record
count.  The implementation separates three decisions:

* the **window** only decides which source blocks are emphasised (and can be
  expanded with the most similar sources);
* the **family slots** are allocated by competitiveness (best loss and number
  of successes), with one reserved exploration slot; a family with no usable
  direction yields its slot to the next candidate instead of printing an empty
  block;
* the **reference configuration** follows a degradation chain: the global best
  if the terrain nodes cover it, else the best coverable configuration, else a
  measured one-parameter one-bucket neighbour, else the family is skipped.

Aggregation weights use dataset-level similarity (``s_sim``) and a record cap:
within a block, node/edge weights are capped and normalised to one dataset
vote; across blocks, each dataset contributes at most its similarity weight.
``effective_datasets`` is the Kish effective sample size of those weights.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

_NO_DIRECTION = ("No usable single-parameter direction is available for this "
                 "family.")

READING_GUIDE = """[How to read the terrain]
- Each terrain aggregates blocks of the same algorithm family measured on similar datasets; it only describes measured single-parameter directions.
- "Reference configuration" is chosen in this order: the best evaluated configuration of the family in the whole history if the terrain nodes cover it; otherwise the best coverable configuration; otherwise a measured one-parameter, one-bucket neighbour. The block states which case applies and gives the cost and rank when available.
- "datasets" is the number of source datasets in the terrain; "effective datasets" is the similarity-weighted effective count. "records" is scan density inside a dataset, not the number of datasets; do not read a large record count as broad dataset support.
- Each direction changes exactly one parameter; a line that says "one bucket" is a one-step move, while a line that says "N buckets" is a coarse direction. Positive gain means the direction is better, negative means worse.
- Rank is the quality rank of the reference node among the measured nodes of this family.
- A single-parameter direction describes only that one move; changing two parameters together may give a different result.
- Sparse regions (at most 2 records) are exploration hints only, not primary evidence.
- Only parameters covered by the block have evidence; do not infer directions for uncovered parameters.
- A family with no usable direction is omitted from the terrain and its slot is given to a family with evidence; omitted families are listed at the end of the block."""


# ── small helpers ──────────────────────────────────────────────────────
def queue_window(queue_len: int, round_index: int, size: int = 10,
                 step: int = 5) -> list[int]:
    """Queue indices used by round ``round_index`` (1-based)."""
    if queue_len <= 0:
        return []
    size = max(0, int(size))
    step = max(1, int(step))
    result: list[int] = []
    for offset in range(size):
        index = (step * (max(1, int(round_index)) - 1) + offset) % queue_len
        if index not in result:
            result.append(index)
    return result


def _hamming(left: Mapping[str, Any], right: Mapping[str, Any]) -> int:
    return sum(1 for name in left
               if name in right and str(left[name]) != str(right[name]))


def _bucket_index(key: Any) -> Optional[int]:
    text = str(key or "")
    if text.startswith("b") and text[1:].isdigit():
        return int(text[1:])
    return None


def _bucket_distance(landscape, family: str, param: str,
                     source: Any, target: Any) -> int:
    """Absolute bucket distance.

    Numeric buckets count interval steps; two different categorical values
    count as one switch; a numeric-to-categorical move is not a one-step move.
    """
    if str(source) == str(target):
        return 0
    left, right = _bucket_index(source), _bucket_index(target)
    if left is not None and right is not None:
        return abs(left - right)
    if str(source).startswith("c:") and str(target).startswith("c:"):
        return 1
    return 99


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer() and abs(number) < 1e16:
        return str(int(number))
    return f"{number:.4g}"


def _cost(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _sim_of(source_sim: Optional[Mapping[str, Any]],
            dataset: Optional[str]) -> Optional[float]:
    if not source_sim or dataset is None:
        return None
    value = source_sim.get(str(dataset))
    if isinstance(value, (tuple, list)):
        value = value[1] if len(value) > 1 else value[0]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(number, 0.0) if math.isfinite(number) else None


def _rank_of(source_rank: Mapping[str, Any], dataset: Optional[str]) -> float:
    value = source_rank.get(str(dataset)) if dataset is not None else None
    if isinstance(value, (tuple, list)) and value:
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def _selection_key(row: Mapping[str, Any], task_type: str) -> tuple:
    cost = _cost(row.get("cost"))
    if cost is None:
        return float("inf"), float("inf")
    secondary = row.get("log_loss") if str(task_type) == "classification" \
        else row.get("mae")
    try:
        secondary = float(secondary) if secondary is not None else float("inf")
    except (TypeError, ValueError):
        secondary = float("inf")
    if not math.isfinite(secondary):
        secondary = float("inf")
    return cost, secondary


def _effective_size(weights: Sequence[float]) -> float:
    total = sum(weights)
    square = sum(weight * weight for weight in weights)
    if square <= 0:
        return 0.0
    return (total * total) / square


def _covered_params(nodes: Mapping[str, dict]) -> set[str]:
    """Parameters that appear in at least one measured node of the terrain."""
    return {str(param) for node in nodes.values()
            for param in (node.get("combo") or {})}


def _combo(landscape, family: str, config: Mapping[str, Any],
           project: bool = False) -> Optional[str]:
    """Map a config to a node key.

    ``project=True`` fills an inactive/omitted parameter with the family's
    default value so the best-coverable anchor chain can still locate a node.
    The projection is explicit: the rendered reference says "best coverable",
    not "exact position".
    """
    try:
        key = landscape.combo_from_config({"family": family}, config)
    except Exception:  # noqa: BLE001 - missing/invalid value -> no anchor
        key = None
    if key is not None or not project:
        return key
    combos: dict[str, str] = {}
    try:
        defaults = landscape.family_default_combo(family)
    except Exception:  # noqa: BLE001 - not every test landscape implements it
        defaults = {}
    for param in landscape.active_params(family):
        spec = landscape.spec(family, param) or {}
        value = config.get(f"{family}__{param}")
        if value is None:
            # Inactive/omitted parameter: project to the family default bucket
            # (an explicit assumption, reported as "best coverable").
            bucket = defaults.get(param)
        else:
            bucket = landscape.bucket_key(spec, value)
        if bucket is None:
            return None
        combos[param] = bucket
    return ",".join(combos[name] for name in sorted(combos)) if combos else None


def _combo_labels(landscape, family: str,
                  combo: Mapping[str, Any]) -> str:
    parts = []
    for param in sorted(combo):
        label = landscape.bucket_label(family, param, str(combo[param]))
        parts.append(f"{param} in {label}")
    return ", ".join(parts)


def _direction_verb(landscape, family: str, param: str,
                    src_key: str, dst_key: str) -> str:
    if src_key.startswith("b") and dst_key.startswith("b"):
        try:
            src = int(src_key[1:])
            dst = int(dst_key[1:])
        except (ValueError, IndexError):
            return "move to"
        if dst > src:
            return "raise to"
        if dst < src:
            return "lower to"
        return "move to"
    return "switch to"


# ── aggregation ────────────────────────────────────────────────────────
def _aggregate(landscape, family: str, sources: Sequence[str], *,
               source_sim: Optional[Mapping[str, Any]] = None,
               weight_mode: str = "similarity",
               record_cap: int = 200) -> tuple[dict, list[dict], list[dict]]:
    """Aggregate blocks with dataset-level weights and a per-block record cap."""
    source_sim = source_sim or {}
    cap = int(record_cap or 0)
    similarity = str(weight_mode or "similarity").strip().lower() == "similarity"

    def _capped(value: Any) -> float:
        number = max(float(value or 0), 1.0)
        return min(number, float(cap)) if cap > 0 else number
    available = [value for value in
                 (_sim_of(source_sim, dataset) for dataset in sources)
                 if value is not None]
    default_sim = (sum(available) / len(available)) if available else 1.0

    node_acc: dict[str, dict] = {}
    edge_acc: dict[tuple, dict] = {}
    members: list[dict] = []
    for dataset in sources:
        block = landscape.block(dataset, family)
        if not block or int(block.get("n_records") or 0) <= 0:
            continue
        sim = _sim_of(source_sim, dataset)
        block_weight = (default_sim if sim is None else sim) if similarity else 1.0
        if block_weight <= 0:
            block_weight = 1e-9
        members.append(dict(block, dataset=dataset,
                            similarity=(sim if sim is not None else default_sim),
                            block_weight=block_weight))

        nodes = landscape.nodes(dataset, family)
        node_raw = {key: _capped(node.get("n_records"))
                    for key, node in nodes.items()}
        node_total = sum(node_raw.values()) or 1.0
        for key, node in nodes.items():
            raw = node_raw[key]
            weight = block_weight * (raw / node_total) if similarity else raw
            cell = node_acc.setdefault(key, {
                "combo": node["combo"], "n_records": 0.0, "z_sum": 0.0,
                "percentile_sum": 0.0, "percentile_n": 0,
                "weight_sum": 0.0, "weights": [], "n_datasets": 0,
            })
            cell["n_records"] += float(node.get("n_records") or 0)
            cell["z_sum"] += float(node.get("mean_z") or 0.0) * weight
            cell["weight_sum"] += weight
            cell["weights"].append(weight)
            cell["n_datasets"] += 1
            if node.get("percentile") is not None:
                cell["percentile_sum"] += (float(node["percentile"])
                                           * weight)
                cell["percentile_n"] += weight

        edges = landscape.edges(dataset, family)
        edge_raw = {id(edge): min(
            _capped(edge.get("n_src")), _capped(edge.get("n_dst")))
            for edge in edges}
        edge_total = sum(edge_raw.values()) or 1.0
        for edge in edges:
            key = (edge["param"], edge["src"], edge["dst"])
            raw = edge_raw[id(edge)]
            weight = block_weight * (raw / edge_total) if similarity else raw
            cell = edge_acc.setdefault(key, {
                "param": edge["param"], "src": edge["src"], "dst": edge["dst"],
                "weight": 0.0, "dz_sum": 0.0, "n_src": 0, "n_dst": 0,
                "usable_members": 0, "agreement_sum": 0.0, "members": 0,
                "weights": [], "n_datasets": 0,
            })
            cell["weight"] += weight
            cell["dz_sum"] += float(edge.get("dz") or 0.0) * weight
            cell["n_src"] += int(edge.get("n_src") or 0)
            cell["n_dst"] += int(edge.get("n_dst") or 0)
            cell["usable_members"] += int(bool(edge.get("usable")))
            cell["agreement_sum"] += (float(edge.get("sign_agreement") or 0.0)
                                      * weight)
            cell["members"] += 1
            cell["weights"].append(weight)
            cell["n_datasets"] += 1

    nodes: dict[str, dict] = {}
    for key, cell in node_acc.items():
        weight = cell["weight_sum"]
        nodes[key] = {
            "combo": cell["combo"],
            "n_records": int(round(cell["n_records"])),
            "n_datasets": int(cell["n_datasets"]),
            "effective_datasets": round(_effective_size(cell["weights"]), 4),
            "mean_z": (cell["z_sum"] / weight if weight > 0 else 0.0),
            "percentile": (cell["percentile_sum"] / cell["percentile_n"]
                           if cell["percentile_n"] else None),
            "dataset": "composite", "family": family,
        }
    edges: list[dict] = []
    for cell in edge_acc.values():
        if cell["src"] not in nodes or cell["dst"] not in nodes:
            continue
        weight = max(cell["weight"], 1e-12)
        edges.append({
            "param": cell["param"], "src": cell["src"], "dst": cell["dst"],
            "dz": cell["dz_sum"] / weight,
            "n_src": cell["n_src"], "n_dst": cell["n_dst"],
            "sign_agreement": cell["agreement_sum"] / weight,
            "n_sources": cell["members"],
            "n_datasets": int(cell["n_datasets"]),
            "effective_datasets": round(_effective_size(cell["weights"]), 4),
            "usable": int(cell["usable_members"] > 0),
        })
    return nodes, edges, members


def _single(landscape, family: str, dataset: str) -> tuple[dict, list[dict], list[dict]]:
    block = landscape.block(dataset, family)
    if not block:
        return {}, [], []
    nodes = dict(landscape.nodes(dataset, family))
    edges = [dict(edge) for edge in landscape.edges(dataset, family)]
    return nodes, edges, [dict(block, dataset=dataset, similarity=1.0,
                               block_weight=1.0)]


# ── rendering ──────────────────────────────────────────────────────────
def _reference_line(landscape, family: str, config: Mapping[str, Any],
                    *, anchor_source: str = "global_best",
                    anchor_cost: Optional[float] = None,
                    anchor_rank: Optional[int] = None,
                    anchor_total: Optional[int] = None,
                    anchor_combo: Optional[Mapping[str, Any]] = None) -> str:
    active = landscape.active_params(family)
    parts = []
    for param in active:
        value = config.get(f"{family}__{param}")
        if value is None:
            continue
        text = f"{param}={_fmt(value)}"
        spec = landscape.spec(family, param) or {}
        key = landscape.bucket_key(spec, value)
        if key and str(key).startswith("b"):
            text += f" (interval {landscape.bucket_label(family, param, key)})"
        parts.append(text)
    if anchor_source == "neighbor" and anchor_combo:
        detail = _combo_labels(landscape, family, anchor_combo)
    else:
        detail = ", ".join(parts) if parts else "unavailable"
    if anchor_source == "global_best":
        head = "Reference configuration of this family (best evaluated configuration in the whole history)"
    elif anchor_source == "best_coverable":
        head = ("The globally best configuration of this family is not covered "
                "by the terrain nodes. Reference below is the best coverable "
                "configuration")
    elif anchor_source == "neighbor":
        head = ("The reference point is a measured neighbour, not the family's "
                "best configuration; it differs in exactly one parameter and "
                "one bucket")
    elif anchor_source == "none":
        head = ("No coverable reference configuration is available for this "
                "family")
    else:
        head = ("Reference configuration of this family (best evaluated "
                "configuration in this round's window)")
    suffix = ""
    cost_value = _cost(anchor_cost)
    if cost_value is not None:
        suffix += f"; cost={cost_value:.6g}"
    if anchor_rank is not None and anchor_total:
        suffix += f"; rank {anchor_rank}/{anchor_total} measured nodes"
    return f"  {head}{suffix}: {detail}"


def _fixed_params_line(landscape, family: str,
                       covered: set[str]) -> Optional[str]:
    """Family parameters that this block does not estimate."""
    fixed = [name for name in landscape.active_params(family)
             if name not in covered]
    if not fixed:
        return None
    return ("  " + " / ".join(fixed) + " are fixed within this block and are "
            "not estimated by the terrain.")


def _directions(landscape, family: str, nodes: Mapping[str, dict],
                edges: Sequence[dict], anchor_key: Optional[str],
                anchor_combo: Optional[Mapping[str, Any]],
                config: Mapping[str, Any], max_directions: int,
                strict_one_bucket: bool = True) -> tuple[list[str], dict]:
    """Return (rendered lines, audit info)."""
    audit: dict[str, Any] = {
        "reference_is_anchor": True, "reference_node": anchor_key,
        "n_usable_from_anchor": 0, "non_unit_edges": 0,
        "fallback_rejected": 0,
    }
    if anchor_key is None or anchor_combo is None:
        return [], audit
    outgoing = [edge for edge in edges
                if edge.get("src") == anchor_key and edge.get("usable")]
    audit["n_usable_from_anchor"] = len(outgoing)
    reference_key = anchor_key
    reference_combo = dict(anchor_combo)
    if not outgoing:
        # Only a measured node that differs in exactly one parameter AND one
        # bucket may be shown as a reference point; never substitute an
        # arbitrary better node.
        candidates = []
        rejected = 0
        for key, node in nodes.items():
            if key == anchor_key:
                continue
            if _hamming(node["combo"], anchor_combo) != 1:
                continue
            changed = [name for name in node["combo"]
                       if str(node["combo"].get(name)) != str(anchor_combo.get(name))]
            if len(changed) != 1:
                continue
            distance = _bucket_distance(
                landscape, family, changed[0],
                anchor_combo.get(changed[0]), node["combo"].get(changed[0]))
            if distance != 1:
                rejected += 1
                continue
            usable = [edge for edge in edges
                      if edge.get("src") == key and edge.get("usable")]
            if usable:
                candidates.append((float(node.get("mean_z") or 0.0), key, node))
        audit["fallback_rejected"] = rejected
        if not candidates:
            return [], audit
        candidates.sort(key=lambda item: (-item[0], item[1]))
        _, reference_key, reference_node = candidates[0]
        reference_combo = dict(reference_node["combo"])
        outgoing = [edge for edge in edges
                    if edge.get("src") == reference_key and edge.get("usable")]
        audit["reference_is_anchor"] = False
        audit["reference_node"] = reference_key

    outgoing.sort(key=lambda edge: -abs(float(edge.get("dz") or 0.0)))
    lines: list[str] = []
    direction_audit: list[dict] = []
    for edge in outgoing[:max(0, int(max_directions))]:
        param = str(edge["param"])
        dst_key = str(edge["dst"])
        dst_combo = nodes.get(dst_key, {}).get("combo") or {}
        dst_bucket = dst_combo.get(param)
        if dst_bucket is None:
            continue
        distance = _bucket_distance(
            landscape, family, param,
            reference_combo.get(param), dst_bucket)
        if strict_one_bucket and distance != 1:
            audit["non_unit_edges"] += 1
            continue
        target = landscape.bucket_label(family, param, str(dst_bucket))
        if reference_key == anchor_key:
            current_value = config.get(f"{family}__{param}")
            current = _fmt(current_value) if current_value is not None else str(reference_combo.get(param, ""))
        else:
            current = landscape.bucket_label(
                family, param, str(reference_combo.get(param, "")))
        verb = _direction_verb(landscape, family, param,
                               str(reference_combo.get(param, "")), str(dst_bucket))
        gain = -float(edge.get("dz") or 0.0)
        if gain > 1e-9:
            verdict = "better"
        elif gain < -1e-9:
            verdict = "worse"
        else:
            verdict = "neutral"
        step = ("one bucket" if distance == 1
                else f"{distance} buckets (coarse)")
        lines.append(
            f"  {param} {current} -> {verb} {target}   "
            f"gain={gain:+.3f}   {verdict}   [{step}]")
        direction_audit.append({
            "param": param, "from": str(reference_combo.get(param, "")),
            "to": str(dst_bucket), "gain": round(gain, 6), "verdict": verdict,
            "bucket_distance": distance, "coarse": distance != 1,
            "n_datasets": int(edge.get("n_datasets") or 0),
            "effective_datasets": float(edge.get("effective_datasets") or 0.0),
        })
    audit["directions"] = direction_audit
    return lines, audit


def _dependence_lines(landscape, family: str,
                      covered: set[str]) -> list[str]:
    rows = landscape.dependence_for(
        family, landscape.active_params(family), limit=12)
    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        pair = tuple(sorted((str(row.get("param_i")), str(row.get("param_j")))))
        pairs.setdefault(pair, row)
    if not pairs:
        return []
    ordered = sorted(
        pairs.items(),
        key=lambda item: -(abs(float(item[1].get("delta2") or 0.0))
                           + float(item[1].get("consistency") or 0.0)))
    warnings = []
    for (left, right), _row in ordered[:3]:
        missing = [name for name in (left, right) if name not in covered]
        if missing:
            warnings.append(
                f"{left} and {right} have a confirmed interaction, but this "
                f"block does not cover {', '.join(missing)}, so no direction "
                f"is inferred")
        else:
            warnings.append(
                f"{left} and {right} have a confirmed interaction; test them "
                f"together rather than one at a time")
    return ["  Dependencies: " + "; ".join(warnings) + "."]


def _conclusion(rank: Optional[int], anchor_covered: bool,
                directions: Sequence[dict], top_diff: int,
                single_block: bool) -> str:
    if not directions:
        if not anchor_covered:
            return ("  Conclusion: the reference configuration is not covered "
                    "by the available terrain nodes; no terrain-based direction "
                    "is available for this family.")
        if rank == 1:
            return ("  Conclusion: the reference position is the best measured "
                    "node in this family; no single-parameter move is available. "
                    "Keep it or make a combined change.")
        text = ("  Conclusion: this family has no usable single-parameter "
                "direction; do not adjust it based on the terrain. To continue "
                "using it, make a combined change rather than a single-parameter "
                "tweak.")
        if top_diff >= 2:
            text += (f" The top-ranked node differs in {top_diff} parameters; "
                     "moving toward it is a possible but unverified attempt.")
        return text
    better = [item for item in directions if item.get("verdict") == "better"]
    if better:
        return ("  Conclusion: the listed moves with positive gain are better; "
                "single-parameter effects only, combined changes may differ.")
    text = "  Conclusion: all listed single-parameter moves are worse."
    if top_diff >= 2:
        text += (f" The top-ranked node differs in {top_diff} parameters; moving "
                 "toward it is a possible but unverified attempt.")
    elif single_block:
        text += (" The block covers only the listed parameters; other "
                 "parameters have no evidence.")
    else:
        text += " Keep the current position or make a combined change."
    return text


def _sparse_lines(landscape, family: str, nodes: Mapping[str, dict],
                  covered: set[str], limit: int) -> list[str]:
    sparse = [(key, node) for key, node in nodes.items()
              if int(node.get("n_records") or 0) <= 2 and key not in covered]
    sparse.sort(key=lambda item: (-float(item[1].get("mean_z") or 0.0), item[0]))
    if not sparse:
        return ["Sparse regions: none."]
    lines = ["Sparse regions (at most 2 records; exploration only):"]
    for _key, node in sparse[:max(0, int(limit))]:
        lines.append(f"  {_combo_labels(landscape, family, node['combo'])}   "
                     f"{int(node.get('n_records') or 0)} records")
    return lines


def _choose_anchor(landscape, family: str, successes: Sequence[Mapping[str, Any]],
                   nodes: Mapping[str, dict], edges: Sequence[dict],
                   task_type: str, policy: str
                   ) -> tuple[Optional[dict], Optional[str], str]:
    """Return ``(anchor_row, anchor_key, anchor_source)``.

    ``anchor_source`` is one of ``window``, ``global_best``,
    ``best_coverable``, ``neighbor``.
    """
    if not successes:
        return None, None, "none"
    ordered = sorted(successes, key=lambda row: _selection_key(row, task_type))
    if str(policy).strip().lower() == "window":
        row = ordered[0]
        key = _combo(landscape, family, dict(row.get("config") or {}),
                        project=True)
        return (row, key, "window") if key in nodes else (None, None, "none")
    # 1) global best, if the terrain nodes cover it.  A projected combo
    #    (some inactive parameter filled with its default) is reported as
    #    "best_coverable", not as an exact global-best position.
    active = landscape.active_params(family)
    for index, row in enumerate(ordered):
        config = dict(row.get("config") or {})
        key = _combo(landscape, family, config, project=True)
        if key in nodes:
            exact = all(config.get(f"{family}__{param}") is not None
                        for param in active)
            source = ("global_best" if index == 0 and exact
                      else "best_coverable")
            return row, key, source
    # 2) one-parameter, one-bucket neighbour with a usable outgoing edge.
    active = sorted(landscape.active_params(family))
    for row in ordered:
        key = _combo(landscape, family, dict(row.get("config") or {}),
                        project=True)
        if key is None or len(key.split(",")) != len(active):
            continue
        target = dict(zip(active, key.split(",")))
        node_key, distance = landscape.nearest_node(
            {"family": family, "nodes": nodes}, key)
        if node_key is None or distance != 1:
            continue
        changed = [name for name in nodes[node_key]["combo"]
                   if str(nodes[node_key]["combo"].get(name))
                   != str(target.get(name))]
        if len(changed) != 1:
            continue
        if _bucket_distance(landscape, family, changed[0],
                            nodes[node_key]["combo"].get(changed[0]),
                            target.get(changed[0])) != 1:
            continue
        if not any(edge.get("src") == node_key and edge.get("usable")
                   for edge in edges):
            continue
        return ({"config": dict(row.get("config") or {}),
                 "cost": row.get("cost"), "neighbor": True},
                node_key, "neighbor")
    return None, None, "none"


# ── public entry point ─────────────────────────────────────────────────
def summarize(*, landscape, rows: Sequence[Mapping[str, Any]],
              queue: Sequence[Mapping[str, Any]], round_index: int,
              task_type: str, window: int = 10, step: int = 5,
              max_families: int = 3, max_directions: int = 8,
              max_sparse_regions: int = 2,
              source_rank: Optional[Mapping[str, Any]] = None,
              source_sim: Optional[Mapping[str, Any]] = None,
              all_rows: Optional[Sequence[Mapping[str, Any]]] = None,
              family_policy: str = "competitive",
              anchor_policy: str = "best_coverable",
              explore_slots: int = 1,
              aggregate_weight: str = "similarity",
              record_cap: int = 200,
              source_policy: str = "window",
              source_top_k: int = 6,
              skip_empty_families: bool = True) -> tuple[str, dict]:
    """Render one round's terrain block and return ``(text, audit)``."""
    source_rank = source_rank or {}
    source_sim = source_sim if source_sim is not None else source_rank
    all_rows = list(all_rows if all_rows is not None else rows)
    by_index: dict[int, dict] = {}
    seen_fp: set[str] = set()
    for row in all_rows:
        index = row.get("queue_index")
        if index is None:
            continue
        try:
            index = int(index)
        except (TypeError, ValueError):
            continue
        fingerprint = str(row.get("fingerprint") or row.get("config"))
        if fingerprint in seen_fp:
            continue
        seen_fp.add(fingerprint)
        by_index[index] = dict(row)

    indices = queue_window(len(queue), round_index, window, step)
    subset = [by_index[index] for index in indices if index in by_index]
    audit: dict[str, Any] = {
        "round": int(round_index),
        "window_indices": indices,
        "n_window_rows": len(subset),
        "families": [],
        "omitted_families": [],
        "family_policy": str(family_policy),
        "anchor_policy": str(anchor_policy),
        "aggregate_weight": str(aggregate_weight),
        "record_cap": int(record_cap),
        "rendered": False,
    }
    if not subset:
        text = ("No queue configurations have been evaluated for this round's "
                "window; no terrain is available.")
        audit["reason"] = "empty_window"
        return text, audit

    family_rows_all: dict[str, list[Mapping[str, Any]]] = {}
    for row in all_rows:
        family = str(row.get("family") or "")
        if family:
            family_rows_all.setdefault(family, []).append(dict(row))
    family_rows_window: dict[str, list[Mapping[str, Any]]] = {}
    for row in subset:
        family = str(row.get("family") or "")
        if family:
            family_rows_window.setdefault(family, []).append(dict(row))

    def family_sources(family: str) -> list[str]:
        window_sources = []
        for row in family_rows_window.get(family, []):
            dataset = row.get("source_dataset")
            if dataset and str(dataset) not in window_sources:
                window_sources.append(str(dataset))
        window_sources = [dataset for dataset in window_sources
                          if landscape.has_block(dataset, family)]
        if str(source_policy).strip().lower() != "expanded":
            return window_sources
        extra = []
        for row in family_rows_all.get(family, []):
            dataset = row.get("source_dataset")
            if dataset and str(dataset) not in window_sources + extra:
                extra.append(str(dataset))
        extra = [dataset for dataset in extra
                 if landscape.has_block(dataset, family)]
        extra.sort(key=lambda dataset: (_rank_of(source_rank, dataset), dataset))
        merged = list(window_sources)
        for dataset in extra:
            if len(merged) >= max(1, int(source_top_k)):
                break
            if dataset not in merged:
                merged.append(dataset)
        return merged

    # ── candidate families ──
    stats = {}
    for family, items in family_rows_all.items():
        if not family or not landscape.task_ok(family):
            continue
        successes = [row for row in items
                     if str(row.get("status") or "SUCCESS").upper() == "SUCCESS"
                     and _cost(row.get("cost")) is not None]
        if not successes:
            continue
        best_row = min(successes, key=lambda row: _selection_key(row, task_type))
        stats[family] = {
            "best_cost": _selection_key(best_row, task_type)[0],
            "best_row": best_row,
            "n_success": len(successes),
            "n_eval": len(items),
        }
    if str(family_policy).strip().lower() == "window":
        counts = Counter(str(row.get("family") or "") for row in subset)
        ordered_families = [family for family, _ in counts.most_common()
                            if family in stats]
    else:
        ranked = sorted(stats, key=lambda family: (
            stats[family]["best_cost"], -stats[family]["n_success"], family))
        n_explore = max(0, min(int(explore_slots), max(0, int(max_families) - 1)))
        core_n = max(0, int(max_families) - n_explore)
        core = ranked[:core_n]
        remaining = [family for family in ranked if family not in core]
        exploration = sorted(remaining, key=lambda family: (
            stats[family]["n_eval"], stats[family]["best_cost"], family))
        ordered_families = core + exploration[:n_explore]
        if len(ordered_families) < int(max_families):
            ordered_families += [family for family in remaining
                                 if family not in ordered_families]

    blocks: list[str] = []
    for display_index, family in enumerate(ordered_families, start=1):
        if len(blocks) >= max(0, int(max_families)):
            break
        sources = family_sources(family)
        if not sources:
            audit["omitted_families"].append({
                "family": family, "reason": "no_block"})
            continue
        nodes, edges, members = _aggregate(
            landscape, family, sources,
            source_sim=source_sim, weight_mode=aggregate_weight,
            record_cap=record_cap)
        usable_edges = sum(1 for edge in edges if edge.get("usable"))
        single = False
        reason = None
        if len(nodes) < 3 or usable_edges < 4:
            single = True
            reason = f"nodes={len(nodes)}, usable_edges={usable_edges}"
            best_source = min(
                sources,
                key=lambda dataset: (_rank_of(source_rank, dataset),
                                     -int((landscape.block(dataset, family) or {}).get("n_records") or 0),
                                     dataset))
            nodes, edges, members = _single(landscape, family, best_source)
            if not nodes:
                audit["omitted_families"].append({
                    "family": family, "reason": "single_block_empty"})
                continue
            usable_edges = sum(1 for edge in edges if edge.get("usable"))

        all_family_rows = family_rows_all.get(family, [])
        window_rows = family_rows_window.get(family, [])
        anchor_pool = window_rows if str(anchor_policy).strip().lower() == "window" \
            else all_family_rows
        successes = [row for row in anchor_pool
                     if str(row.get("status") or "SUCCESS").upper() == "SUCCESS"
                     and _cost(row.get("cost")) is not None]
        if not successes:
            audit["omitted_families"].append({
                "family": family, "reason": "no_success"})
            continue
        anchor, anchor_key, anchor_source = _choose_anchor(
            landscape, family, successes, nodes, edges, task_type, anchor_policy)
        if anchor is None:
            audit["omitted_families"].append({
                "family": family, "reason": "no_coverable_anchor"})
            if skip_empty_families:
                continue
        config = dict((anchor or {}).get("config") or {})
        anchor_combo = (dict(nodes[anchor_key]["combo"])
                        if anchor_key is not None else None)
        rank = None
        anchor_node = None
        top_key = None
        if anchor_key is not None:
            ordered_nodes = sorted(nodes.items(),
                                   key=lambda item: (-float(item[1].get("mean_z") or 0.0),
                                                     item[0]))
            rank = next(index for index, (key, _node) in enumerate(ordered_nodes, 1)
                        if key == anchor_key)
            anchor_node = nodes[anchor_key]
            top_key = ordered_nodes[0][0]
        top_diff = 0
        if top_key is not None and anchor_combo is not None:
            top_diff = _hamming(nodes[top_key]["combo"], anchor_combo)

        directions, direction_audit = _directions(
            landscape, family, nodes, edges, anchor_key, anchor_combo,
            config, max_directions)
        if not directions and skip_empty_families:
            audit["omitted_families"].append({
                "family": family, "reason": "no_direction"})
            continue

        total_records = sum(int(block.get("n_records") or 0) for block in members)
        weights = [float(block.get("block_weight") or 1.0) for block in members]
        effective = _effective_size(weights) if weights else 0.0
        covered_here = _covered_params(nodes)
        header = (
            f"[Family terrain {len(blocks) + 1}] {family} (datasets: "
            f"{len({block.get('dataset') for block in members})} / "
            f"{len(members)} block(s) / {total_records} records (scan density) / "
            f"effective_datasets={effective:.2f}"
            + ("; single_block=true" if single else "") + ")")
        lines = [header, _reference_line(
            landscape, family, config, anchor_source=anchor_source,
            anchor_cost=(anchor or {}).get("cost"),
            anchor_rank=rank, anchor_total=len(nodes),
            anchor_combo=anchor_combo)]
        fixed = _fixed_params_line(landscape, family, covered_here)
        if fixed:
            lines.append(fixed)
        if anchor_node is not None:
            lines.append(
                f"  This position has {int(anchor_node.get('n_records') or 0)} "
                f"records (scan density), {int(anchor_node.get('n_datasets') or 0)} "
                f"dataset(s), effective_datasets="
                f"{float(anchor_node.get('effective_datasets') or 0.0):.2f}; "
                f"it ranks {rank} of {len(nodes)} measured nodes in this family.")
        else:
            lines.append(
                "  The reference position is not covered by the aggregated "
                "terrain nodes; record count and rank are unavailable.")
        if directions:
            lines.append("Single-parameter measurements on similar datasets:")
            lines.extend(directions)
        else:
            lines.append("  " + _NO_DIRECTION)
        if not direction_audit.get("reference_is_anchor", True):
            lines.append(
                "  Note: the reference point above is not the position of this "
                "family's reference configuration; it is a measured neighbour "
                "that differs in exactly one parameter and one bucket.")
        lines.append(_conclusion(rank, anchor_node is not None,
                                 direction_audit.get("directions") or [],
                                 top_diff, single))
        lines.extend(_dependence_lines(landscape, family, covered_here))
        covered = {_combo(landscape, family, dict(row.get("config") or {}))
                   for row in all_family_rows}
        covered.discard(None)
        lines.extend(_sparse_lines(landscape, family, nodes, covered,
                                   max_sparse_regions))
        blocks.append("\n".join(lines))
        sparse_available = sum(
            1 for key, node in nodes.items()
            if int(node.get("n_records") or 0) <= 2 and key not in covered)
        sparse_count = min(sparse_available, max(0, int(max_sparse_regions)))
        audit["families"].append({
            "family": family,
            "n_configs_in_window": len(family_rows_window.get(family, [])),
            "sources": list(sources),
            "n_blocks": len(members),
            "n_records": total_records,
            "n_datasets": len({block.get("dataset") for block in members}),
            "effective_datasets": round(effective, 4),
            "n_nodes": len(nodes),
            "n_usable_edges": usable_edges,
            "single_block": single,
            "single_block_reason": reason,
            "anchor_family": family,
            "anchor_source": anchor_source,
            "anchor_cost": _cost((anchor or {}).get("cost")),
            "anchor_rank": rank,
            "anchor_covered": anchor_node is not None,
            "n_measured_nodes": len(nodes),
            "n_directions": len(direction_audit.get("directions") or []),
            "reference_is_anchor": direction_audit.get("reference_is_anchor", True),
            "fallback_rejected": direction_audit.get("fallback_rejected", 0),
            "non_unit_edges": direction_audit.get("non_unit_edges", 0),
            "sparse_regions": sparse_count,
            "sparse_nodes_available": sparse_available,
        })

    audit["rendered"] = bool(blocks)
    if not blocks:
        audit["reason"] = "no_family_with_usable_terrain"
        omitted = ", ".join(item["family"] for item in audit["omitted_families"])
        return ("No terrain knowledge is available for this round: no candidate "
                "family has a coverable reference with a usable direction"
                + (f" (omitted: {omitted})." if omitted else ".")), audit
    text = READING_GUIDE + "\n\n" + "\n\n".join(blocks)
    if audit["omitted_families"]:
        text += ("\n\nFamilies omitted because they have no usable direction: "
                 + ", ".join(f"{item['family']} ({item['reason']})"
                             for item in audit["omitted_families"]) + ".")
    return text, audit
