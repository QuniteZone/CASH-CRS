#!/usr/bin/env python
"""Check one KAMG-CASH-V8 run against the V8 contract.

Usage::

    python check_kamg_v8_run.py --run-dir runs/<exp>/KAMG-CASH-V8/<dataset>/seed_42/attempt_1

It prints a compact audit: budget shape, rule block size, rule evidence,
terrain anchors/empty-family slots, one-bucket violations, and final test
metrics.  No API calls, no model fitting.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rule_block_chars(prompt: str) -> int:
    start = prompt.find("5. Common knowledge")
    end = prompt.find("6. Local knowledge")
    if start < 0 or end < 0 or end <= start:
        return 0
    return end - start


def _prompt_stats(prompt_dir: Path) -> Dict[str, Any]:
    files = sorted(glob.glob(str(prompt_dir / "kamg_cash_v8_round_*.txt")))
    if not files:
        files = sorted(glob.glob(str(prompt_dir / "kamg_cash_round_*.txt")))
    sizes = []
    rule_chars = []
    markers = {"local": 0, "reverse": 0, "spans": 0, "task_evidence": 0}
    for name in files:
        text = Path(name).read_text(encoding="utf-8")
        sizes.append(len(text))
        rule_chars.append(_rule_block_chars(text))
        markers["local"] += text.count("[local]")
        markers["reverse"] += text.count("[reverse]")
        markers["spans"] += text.count("[spans current interval]")
        markers["task_evidence"] += text.count("[this task:")
    return {
        "n_prompts": len(files),
        "prompt_chars_mean": int(sum(sizes) / len(sizes)) if sizes else 0,
        "rule_block_chars_mean": int(sum(rule_chars) / len(rule_chars)) if rule_chars else 0,
        "markers": markers,
    }


def _final_metrics(run_dir: Path) -> Dict[str, Any]:
    files = glob.glob(str(run_dir / "result" / "*.final.csv.gz"))
    if not files:
        return {}
    frame = pd.read_csv(files[0])
    if frame.empty:
        return {}
    row = frame.iloc[0]
    keys = ["status", "dataset", "seed", "metric", "accuracy", "r2",
            "log_loss", "mse", "n_evals", "n_unique_configs",
            "n_successful", "selection_rule", "algorithm"]
    return {key: row.get(key) for key in keys}


def check(run_dir: Path, v7_prompt_dir: Optional[Path] = None) -> Dict[str, Any]:
    rec_files = glob.glob(str(run_dir / "result" / "*.recommendation.json"))
    if not rec_files:
        raise FileNotFoundError(f"no recommendation.json under {run_dir}")
    payload = _load_json(Path(rec_files[0]))
    rec = payload.get("recommendation") or payload
    audit = rec.get("kamg_cash") or {}
    v8 = audit.get("v8") or {}
    rounds: List[Dict[str, Any]] = list(audit.get("rounds") or [])
    trials: List[Dict[str, Any]] = list(audit.get("trials") or [])

    terrain_families = []
    omitted = []
    rule_rendered = []
    rule_omitted = []
    for entry in rounds:
        terrain = entry.get("terrain") or {}
        for family in terrain.get("families") or []:
            terrain_families.append({
                "round": entry.get("round"),
                "family": family.get("family"),
                "anchor_source": family.get("anchor_source"),
                "anchor_cost": family.get("anchor_cost"),
                "anchor_rank": family.get("anchor_rank"),
                "n_directions": family.get("n_directions"),
                "effective_datasets": family.get("effective_datasets"),
                "single_block": family.get("single_block"),
                "fallback_rejected": family.get("fallback_rejected", 0),
                "non_unit_edges": family.get("non_unit_edges", 0),
            })
        omitted.extend(terrain.get("omitted_families") or [])
        rules = entry.get("rules") or {}
        rule_rendered.append(int(rules.get("n_rendered") or 0))
        rule_omitted.append(int(rules.get("n_omitted") or 0))

    llm_trials = [row for row in trials if row.get("action") in {"LLM", "LLM_REPAIR"}]
    with_rule_ids = [row for row in llm_trials if row.get("rule_ids")]
    non_unit = sum(int(item.get("non_unit_edges") or 0) for item in terrain_families)
    rejected = sum(int(item.get("fallback_rejected") or 0) for item in terrain_families)
    empty_direction = sum(1 for item in terrain_families
                          if int(item.get("n_directions") or 0) == 0)
    prompt_stats = _prompt_stats(run_dir / "prompts")
    if v7_prompt_dir:
        v7 = _prompt_stats(Path(v7_prompt_dir))
        prompt_stats["v7_rule_block_chars_mean"] = v7["rule_block_chars_mean"]
        if v7["rule_block_chars_mean"]:
            prompt_stats["rule_block_reduction_pct"] = round(
                100.0 * (1 - prompt_stats["rule_block_chars_mean"]
                         / v7["rule_block_chars_mean"]), 2)

    return {
        "run_dir": str(run_dir),
        "stage": audit.get("stage"),
        "budget": audit.get("budget"),
        "progress": audit.get("progress"),
        "action_counts": audit.get("action_counts"),
        "rules": audit.get("rules"),
        "v8_switches": v8.get("switches"),
        "rule_evidence": v8.get("rule_evidence"),
        "rules_audit_mean": {
            "n_rendered": round(sum(rule_rendered) / len(rule_rendered), 2)
            if rule_rendered else 0,
            "n_omitted": round(sum(rule_omitted) / len(rule_omitted), 2)
            if rule_omitted else 0,
        },
        "prompt_stats": prompt_stats,
        "terrain": {
            "n_family_blocks": len(terrain_families),
            "anchor_sources": pd.Series(
                [item["anchor_source"] for item in terrain_families]).value_counts().to_dict()
            if terrain_families else {},
            "empty_direction_blocks": empty_direction,
            "omitted_families": len(omitted),
            "omitted_reasons": pd.Series(
                [item.get("reason") for item in omitted]).value_counts().to_dict()
            if omitted else {},
            "non_unit_edges": non_unit,
            "fallback_rejected": rejected,
        },
        "rule_ids": {
            "llm_trials": len(llm_trials),
            "with_rule_ids": len(with_rule_ids),
            "coverage_pct": round(100.0 * len(with_rule_ids) / len(llm_trials), 2)
            if llm_trials else 0.0,
        },
        "final": _final_metrics(run_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--v7-prompt-dir", type=Path, default=None,
                        help="optional V7 prompt dir for rule-block size comparison")
    args = parser.parse_args()
    result = check(args.run_dir, args.v7_prompt_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
