"""Aggregate KTG terrain blocks into per-family terrain for one queue window.

Design section 2.2:

* the round window selects 10 queue configurations (step 5, wrapping);
* each distinct ``(family, source dataset)`` pair contributes one block;
* task-mismatched blocks are ignored;
* same-family blocks are aggregated: nodes weighted by record count, edges by
  ``min(n_src, n_dst)``, confirmed dependence warnings merged and de-duplicated;
* at most three families are shown; a family with fewer than 3 nodes or fewer
  than 4 usable edges falls back to its single best-matching original block.

The rendered text uses values and intervals only (never internal bucket ids),
never writes ``z`` or percentiles, and defines ``gain = -dz`` (positive is
better).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

_NO_DIRECTION = ("No usable single-parameter direction is available for this "
                 "family.")

READING_GUIDE = """[How to read the terrain]
- Each terrain aggregates blocks of the same algorithm family measured on similar datasets; it only describes measured single-parameter directions.
- "Reference configuration of this family" is the best evaluated configuration of that family within this round's window; the terrain never substitutes another node for its position.
- Each direction changes exactly one parameter by one bucket; positive gain means the direction is better, negative means worse.
- Rank is the quality rank of the reference node among the measured nodes of this family; records is the node's sample size.
- A single-parameter direction describes only that one move; changing two parameters together may give a different result.
- Sparse regions (at most 2 records) are exploration hints only, not primary evidence.
- Only parameters covered by the block have evidence; do not infer directions for uncovered parameters."""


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


def _rank_of(source_rank: Mapping[str, Any], dataset: Optional[str]) -> float:
    value = source_rank.get(str(dataset)) if dataset is not None else None
    if isinstance(value, (tuple, list)) and value:
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def _covered_params(nodes: Mapping[str, dict]) -> set[str]:
    """Parameters that appear in at least one measured node of the terrain."""
    return {str(param) for node in nodes.values()
            for param in (node.get("combo") or {})}


def _combo(landscape, family: str, config: Mapping[str, Any]) -> Optional[str]:
    try:
        return landscape.combo_from_config({"family": family}, config)
    except Exception:  # noqa: BLE001 - missing/invalid value -> no anchor
        return None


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
def _aggregate(landscape, family: str,
               sources: Sequence[str]) -> tuple[dict, list[dict], list[dict]]:
    node_acc: dict[str, dict] = {}
    edge_acc: dict[tuple, dict] = {}
    members: list[dict] = []
    for dataset in sources:
        block = landscape.block(dataset, family)
        if not block or int(block.get("n_records") or 0) <= 0:
            continue
        members.append(dict(block, dataset=dataset))
        for key, node in landscape.nodes(dataset, family).items():
            cell = node_acc.setdefault(key, {
                "combo": node["combo"], "n_records": 0.0, "z_sum": 0.0,
                "percentile_sum": 0.0, "percentile_n": 0,
            })
            count = float(node["n_records"])
            cell["n_records"] += count
            cell["z_sum"] += float(node["mean_z"]) * count
            if node.get("percentile") is not None:
                cell["percentile_sum"] += float(node["percentile"])
                cell["percentile_n"] += 1
        for edge in landscape.edges(dataset, family):
            key = (edge["param"], edge["src"], edge["dst"])
            cell = edge_acc.setdefault(key, {
                "param": edge["param"], "src": edge["src"], "dst": edge["dst"],
                "weight": 0.0, "dz_sum": 0.0, "n_src": 0, "n_dst": 0,
                "usable_members": 0, "agreement_sum": 0.0, "members": 0,
            })
            weight = max(float(min(edge["n_src"], edge["n_dst"])), 1.0)
            cell["weight"] += weight
            cell["dz_sum"] += float(edge["dz"]) * weight
            cell["n_src"] += int(edge["n_src"])
            cell["n_dst"] += int(edge["n_dst"])
            cell["usable_members"] += int(bool(edge.get("usable")))
            cell["agreement_sum"] += float(edge.get("sign_agreement") or 0.0) * weight
            cell["members"] += 1

    nodes: dict[str, dict] = {}
    for key, cell in node_acc.items():
        count = max(cell["n_records"], 1.0)
        nodes[key] = {
            "combo": cell["combo"],
            "n_records": int(round(cell["n_records"])),
            "mean_z": cell["z_sum"] / count,
            "percentile": (cell["percentile_sum"] / cell["percentile_n"]
                           if cell["percentile_n"] else None),
            "dataset": "composite", "family": family,
        }
    edges: list[dict] = []
    for cell in edge_acc.values():
        if cell["src"] not in nodes or cell["dst"] not in nodes:
            continue
        weight = max(cell["weight"], 1.0)
        edges.append({
            "param": cell["param"], "src": cell["src"], "dst": cell["dst"],
            "dz": cell["dz_sum"] / weight,
            "n_src": cell["n_src"], "n_dst": cell["n_dst"],
            "sign_agreement": cell["agreement_sum"] / weight,
            "n_sources": cell["members"],
            "usable": int(cell["usable_members"] > 0),
        })
    return nodes, edges, members


def _single(landscape, family: str, dataset: str) -> tuple[dict, list[dict], list[dict]]:
    block = landscape.block(dataset, family)
    if not block:
        return {}, [], []
    nodes = dict(landscape.nodes(dataset, family))
    edges = [dict(edge) for edge in landscape.edges(dataset, family)]
    return nodes, edges, [dict(block, dataset=dataset)]


# ── rendering ──────────────────────────────────────────────────────────
def _reference_line(landscape, family: str, config: Mapping[str, Any]) -> str:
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
    return ("  Reference configuration of this family (best in this round's "
            "window): " + (", ".join(parts) if parts else "unavailable"))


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
                config: Mapping[str, Any], max_directions: int) -> tuple[list[str], dict]:
    """Return (rendered lines, audit info)."""
    audit: dict[str, Any] = {
        "reference_is_anchor": True, "reference_node": anchor_key,
        "n_usable_from_anchor": 0,
    }
    if anchor_key is None or anchor_combo is None:
        return [], audit
    outgoing = [edge for edge in edges
                if edge.get("src") == anchor_key and edge.get("usable")]
    audit["n_usable_from_anchor"] = len(outgoing)
    reference_key = anchor_key
    reference_combo = dict(anchor_combo)
    if not outgoing:
        # The anchor has no usable outgoing edge.  Only a measured node that
        # differs in exactly one parameter and one bucket may be shown as a
        # reference point; never substitute an arbitrary better node.
        candidates = []
        for key, node in nodes.items():
            if key == anchor_key:
                continue
            if _hamming(node["combo"], anchor_combo) != 1:
                continue
            usable = [edge for edge in edges
                      if edge.get("src") == key and edge.get("usable")]
            if usable:
                candidates.append((float(node.get("mean_z") or 0.0), key, node))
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
        lines.append(
            f"  {param} {current} -> {verb} {target}   "
            f"gain={gain:+.3f}   {verdict}")
        direction_audit.append({
            "param": param, "from": str(reference_combo.get(param, "")),
            "to": str(dst_bucket), "gain": round(gain, 6), "verdict": verdict,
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


# ── public entry point ─────────────────────────────────────────────────
def summarize(*, landscape, rows: Sequence[Mapping[str, Any]],
              queue: Sequence[Mapping[str, Any]], round_index: int,
              task_type: str, window: int = 10, step: int = 5,
              max_families: int = 3, max_directions: int = 8,
              max_sparse_regions: int = 2,
              source_rank: Optional[Mapping[str, Any]] = None) -> tuple[str, dict]:
    """Render one round's terrain block and return ``(text, audit)``."""
    source_rank = source_rank or {}
    by_index: dict[int, dict] = {}
    seen_fp: set[str] = set()
    for row in rows:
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
        "rendered": False,
    }
    if not subset:
        text = ("No queue configurations have been evaluated for this round's "
                "window; no terrain is available.")
        audit["reason"] = "empty_window"
        return text, audit

    counts = Counter(str(row.get("family") or "") for row in subset)
    candidates = []
    for family, count in counts.items():
        if not family or not landscape.task_ok(family):
            continue
        family_rows = [row for row in subset if row.get("family") == family]
        sources = []
        for row in family_rows:
            dataset = row.get("source_dataset")
            if dataset and str(dataset) not in sources:
                sources.append(str(dataset))
        sources = [dataset for dataset in sources
                   if landscape.has_block(dataset, family)]
        if not sources:
            continue
        candidates.append((count, family, family_rows, sources))
    candidates.sort(key=lambda item: (-item[0], item[1]))

    if not candidates:
        audit["reason"] = "no_blocks"
        return ("No terrain knowledge is available for this round: none of the "
                "queue configurations maps to a matching source-dataset block."), audit

    blocks: list[str] = []
    for display_index, (_count, family, family_rows, sources) in enumerate(
            candidates[:max(0, int(max_families))], start=1):
        nodes, edges, members = _aggregate(landscape, family, sources)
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
                continue
            usable_edges = sum(1 for edge in edges if edge.get("usable"))

        successes = [row for row in family_rows
                     if str(row.get("status") or "SUCCESS").upper() == "SUCCESS"
                     and _cost(row.get("cost")) is not None]
        if not successes:
            continue
        if str(task_type) == "classification":
            anchor = min(successes, key=lambda row: (
                _cost(row.get("cost")),
                _cost(row.get("log_loss")) if row.get("log_loss") is not None
                else float("inf")))
        else:
            anchor = min(successes, key=lambda row: (
                _cost(row.get("cost")),
                _cost(row.get("mae")) if row.get("mae") is not None
                else float("inf")))
        config = dict(anchor.get("config") or {})
        anchor_key = _combo(landscape, family, config)
        if anchor_key not in nodes:
            anchor_key = None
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

        total_records = sum(int(block.get("n_records") or 0) for block in members)
        covered_here = _covered_params(nodes)
        header = (
            f"[Family terrain {display_index}] {family} (sources: "
            f"{len({block.get('dataset') for block in members})} dataset(s) / "
            f"{len(members)} block(s) / {total_records} records"
            + ("; single_block=true" if single else "") + ")")
        lines = [header, _reference_line(landscape, family, config)]
        fixed = _fixed_params_line(landscape, family, covered_here)
        if fixed:
            lines.append(fixed)
        if anchor_node is not None:
            lines.append(
                f"  This position has {int(anchor_node.get('n_records') or 0)} "
                f"records; it ranks {rank} of {len(nodes)} measured nodes in "
                f"this family.")
            if rank != 1 and top_key is not None:
                lines.append(
                    "  The top-ranked aggregated node: "
                    + _combo_labels(landscape, family,
                                    nodes[top_key]["combo"]) + ".")
        else:
            lines.append(
                "  This position is not covered by the aggregated terrain "
                "nodes; record count and rank are unavailable.")
        if directions:
            lines.append("Single-parameter measurements on similar datasets:")
            lines.extend(directions)
        else:
            lines.append("  " + _NO_DIRECTION)
        if not direction_audit.get("reference_is_anchor", True):
            lines.append(
                "  Note: the reference point above is not the position of this "
                "family's reference configuration; it is a measured neighbor "
                "that differs in exactly one parameter and one bucket.")
        lines.append(_conclusion(rank, anchor_node is not None,
                                 direction_audit.get("directions") or [],
                                 top_diff, single))
        lines.extend(_dependence_lines(landscape, family, covered_here))

        covered = {_combo(landscape, family, dict(row.get("config") or {}))
                   for row in family_rows}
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
            "n_configs_in_window": int(_count),
            "sources": list(sources),
            "n_blocks": len(members),
            "n_records": total_records,
            "n_nodes": len(nodes),
            "n_usable_edges": usable_edges,
            "single_block": single,
            "single_block_reason": reason,
            "anchor_family": family,
            "anchor_cost": _cost(anchor.get("cost")),
            "anchor_rank": rank,
            "n_measured_nodes": len(nodes),
            "n_directions": len(direction_audit.get("directions") or []),
            "reference_is_anchor": direction_audit.get("reference_is_anchor", True),
            "sparse_regions": sparse_count,
            "sparse_nodes_available": sparse_available,
        })

    audit["rendered"] = bool(blocks)
    if not blocks:
        audit["reason"] = "no_family_with_success"
        return ("No terrain knowledge is available for this round: none of the "
                "families in the queue window has a successful evaluation and "
                "a matching terrain block."), audit
    return READING_GUIDE + "\n\n" + "\n\n".join(blocks), audit
