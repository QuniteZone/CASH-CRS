#!/usr/bin/env python
"""Paper-standard aggregation for the V3 seven-method comparison.

This is intentionally separate from ``aggregate_results.py`` (which keeps the
historical success-only behaviour).  It implements:

* a completeness gate against the plan's expected (method, dataset, seed) matrix;
* seed completeness (default: require all seeds) and an explicit missing-cell
  policy (``worst_rank`` by default, ``drop`` or ``censored`` for sensitivity);
* per-dataset ranks, mean rank, mean metric and top-1 counts;
* Friedman test, Nemenyi critical difference, and pairwise Wilcoxon-Holm.

Usage::

    PYTHONNOUSERSITE=1 .../python paper_aggregate.py \
      --plan configs/paper_30ds_3seeds_b300.yaml \
      --catalog Config/datasets_benchmark_v3.yaml \
      --experiment paper_30ds_3seeds_b300_v3 \
      --policy worst_rank

The script never changes run artifacts; it only reads manifest/final files.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

try:
    from common import METHOD_REGISTRY, canonical_method_name, load_catalog
except Exception:  # pragma: no cover - direct import fallback
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import METHOD_REGISTRY, canonical_method_name, load_catalog  # type: ignore


Q_ALPHA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
           7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
ROOT = Path(__file__).resolve().parents[2]


def _canonical(name: str) -> str:
    return METHOD_REGISTRY.get(name, {}).get("display", name)


def _plan(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _latest_manifest(results_dir: Path) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    path = results_dir / "manifest.jsonl"
    latest: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["method"], row["dataset"], int(row["seed"]))
        old = latest.get(key)
        if old is None or int(row.get("attempt") or 0) >= int(old.get("attempt") or 0):
            latest[key] = row
    return latest


def _final_metric(run_dir: Path) -> Tuple[float, str] | Tuple[None, str]:
    files = sorted((run_dir / "result").glob("*.final.csv.gz")) if run_dir.is_dir() else []
    if not files:
        return None, "no_final"
    try:
        with gzip.open(files[-1], "rt", encoding="utf-8", newline="") as stream:
            rows = list(pd.read_csv(stream).to_dict("records"))
    except Exception as exc:  # noqa: BLE001
        return None, f"final_read_error:{exc}"
    if not rows:
        return None, "empty_final"
    row = rows[-1]
    metric = str(row.get("metric") or "").lower()
    value = row.get("accuracy") if metric == "accuracy" else row.get("r2")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "non_numeric_metric"
    if not math.isfinite(number):
        return None, "non_finite_metric"
    return number, "ok"


def _seed_status(row: Mapping[str, Any] | None, run_dir: Path,
                 policy: str) -> Tuple[float | None, str]:
    if row is None:
        return None, "missing_manifest"
    status = str(row.get("status") or "")
    value, reason = _final_metric(run_dir)
    if status == "success" and value is not None:
        return value, "success"
    if policy == "censored" and value is not None:
        return value, f"censored:{status}"
    return None, f"missing:{status or reason}"


def _rank_row(values: Mapping[str, float | None], k: int,
              policy: str) -> Dict[str, float]:
    present = {name: value for name, value in values.items() if value is not None}
    result = {name: float(k) for name in values}
    if not present:
        return result
    if policy == "drop":
        names = list(present)
        ranks = rankdata([-present[name] for name in names], method="average")
        return {name: float(rank) for name, rank in zip(names, ranks)}
    names = list(present)
    ranks = rankdata([-present[name] for name in names], method="average")
    for name, rank in zip(names, ranks):
        result[name] = float(rank)
    return result


def _holm(pvalues: Sequence[float]) -> List[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [1.0] * len(pvalues)
    running = 0.0
    m = len(pvalues)
    for rank, index in enumerate(order):
        value = (m - rank) * pvalues[index]
        running = max(running, value)
        adjusted[index] = min(1.0, running)
    return adjusted


def aggregate(plan_path: Path, catalog_path: Path, experiment: str,
              results_dir: Path, out_dir: Path, policy: str,
              min_seeds: int, allow_partial: bool) -> Dict[str, Any]:
    plan = _plan(plan_path)
    catalog = load_catalog(catalog_path)
    methods = [canonical_method_name(m) for m in (plan.get("default_methods") or [])]
    seeds = [int(s) for s in plan.get("seeds") or []]
    datasets = list((plan.get("datasets") or {}).get("all") or [])
    latest = _latest_manifest(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # task -> dataset -> method -> [seed values]
    values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    cell_reasons: Dict[str, Dict[str, Dict[str, str]]] = {}
    expected_cells: List[Tuple[str, str, str, int]] = []
    observed_cells = 0
    missing_cells: List[Dict[str, Any]] = []

    for dataset in datasets:
        task = str(catalog[dataset].get("task_type") or "auto").lower()
        values.setdefault(task, {}).setdefault(dataset, {})
        cell_reasons.setdefault(task, {}).setdefault(dataset, {})
        for method in methods:
            registry = METHOD_REGISTRY.get(method, {})
            if task not in (registry.get("task_types") or set()):
                continue
            values[task][dataset].setdefault(method, [])
            for seed in seeds:
                expected_cells.append((task, dataset, method, seed))
                row = latest.get((method, dataset, seed))
                run_dir = ROOT / str(row.get("run_dir") or "") if row else Path("/nonexistent")
                value, reason = _seed_status(row, run_dir, policy)
                if value is not None:
                    values[task][dataset][method].append(value)
                    observed_cells += 1
                else:
                    cell_reasons[task][dataset][method] = reason
                    missing_cells.append({"task": task, "dataset": dataset,
                                          "method": method, "seed": seed,
                                          "reason": reason})

    # Complete cells: require min_seeds unless allow_partial.
    mean_values: Dict[str, Dict[str, Dict[str, float]]] = {}
    for task, by_dataset in values.items():
        mean_values[task] = {}
        for dataset, by_method in by_dataset.items():
            mean_values[task][dataset] = {}
            for method, vals in by_method.items():
                if len(vals) >= (min_seeds if not allow_partial else 1):
                    mean_values[task][dataset][method] = float(np.mean(vals))

    summaries: Dict[str, pd.DataFrame] = {}
    rank_rows: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {"policy": policy, "min_seeds": min_seeds,
                             "allow_partial": allow_partial,
                             "expected_cells": len(expected_cells),
                             "observed_seed_cells": observed_cells,
                             "missing_cells": missing_cells,
                             "tasks": {}}
    for task, by_dataset in mean_values.items():
        applicable = [m for m in methods
                      if task in (METHOD_REGISTRY.get(m, {}).get("task_types") or set())]
        k = len(applicable)
        ranks_by_dataset: Dict[str, Dict[str, float]] = {}
        for dataset, metrics in by_dataset.items():
            # Pass all applicable methods, including missing ones, so
            # worst_rank can assign k to missing cells.  ``metrics`` itself
            # only contains complete cells.
            all_metrics = {m: metrics.get(m) for m in applicable}
            if not any(v is not None for v in all_metrics.values()):
                continue
            row = _rank_row(all_metrics, k, policy)
            ranks_by_dataset[dataset] = row
            for method, rank in row.items():
                rank_rows.append({"task": task, "dataset": dataset,
                                  "method": method, "rank": rank,
                                  "metric": all_metrics.get(method)})
        if not ranks_by_dataset:
            continue
        frame = pd.DataFrame(ranks_by_dataset).T[applicable]
        # ``frame`` has a rank for every method (missing = k), so presence
        # must be tracked separately; rank==k can also be a real last place.
        present = pd.DataFrame({
            dataset: {method: method in by_dataset[dataset]
                      for method in applicable}
            for dataset in ranks_by_dataset
        }).T[applicable]
        mean_rank = frame.mean(axis=0)
        top1 = (frame == 1).sum(axis=0)
        metric_mean = {
            method: float(np.mean([by_dataset[d][method] for d in by_dataset
                                   if method in by_dataset[d]]))
            for method in applicable
        }
        summary = pd.DataFrame({
            "method": [METHOD_REGISTRY.get(m, {}).get("display", m)
                       for m in applicable],
            "n_datasets": [int(present[m].sum()) for m in applicable],
            "mean_rank": [float(mean_rank[m]) for m in applicable],
            "mean_metric": [metric_mean[m] for m in applicable],
            "top1": [int(top1[m]) for m in applicable],
            "missing_cells": [int((~present[m]).sum()) for m in applicable],
        }).sort_values(["mean_rank", "method"]).reset_index(drop=True)
        summary.to_csv(out_dir / f"paper_summary_{task}.csv", index=False)
        summaries[task] = summary
        # Friedman + Nemenyi on the rank matrix (missing = worst rank).
        task_stats: Dict[str, Any] = {"k": k, "n_datasets": int(len(frame))}
        if len(frame) >= 3 and k >= 2:
            try:
                stat, p = friedmanchisquare(*[frame[m].to_numpy() for m in applicable])
                q = Q_ALPHA.get(k, Q_ALPHA[max(Q_ALPHA)])
                cd = q * math.sqrt(k * (k + 1) / (6.0 * len(frame)))
                task_stats.update({"friedman_stat": float(stat),
                                   "friedman_p": float(p),
                                   "nemenyi_cd": float(cd)})
            except Exception as exc:  # noqa: BLE001
                task_stats["friedman_error"] = str(exc)
        stats["tasks"][task] = task_stats

    rank_frame = pd.DataFrame(rank_rows)
    rank_frame.to_csv(out_dir / "paper_ranks.csv", index=False)

    # Pairwise Wilcoxon-Holm on complete pairs (metric differences).
    pairs: List[Dict[str, Any]] = []
    for task, by_dataset in mean_values.items():
        applicable = [m for m in methods
                      if task in (METHOD_REGISTRY.get(m, {}).get("task_types") or set())]
        for i, a in enumerate(applicable):
            for b in applicable[i + 1:]:
                diffs = []
                for dataset, metrics in by_dataset.items():
                    if a in metrics and b in metrics:
                        diffs.append(metrics[a] - metrics[b])
                if len(diffs) < 3 or all(abs(x) < 1e-12 for x in diffs):
                    pairs.append({"task": task, "method_a": METHOD_REGISTRY.get(a, {}).get("display", a), "method_b": METHOD_REGISTRY.get(b, {}).get("display", b),
                                  "n": len(diffs), "p_raw": None, "p_holm": None})
                    continue
                try:
                    p = float(wilcoxon(diffs, zero_method="wilcox").pvalue)
                except Exception:  # noqa: BLE001
                    p = None
                pairs.append({"task": task, "method_a": METHOD_REGISTRY.get(a, {}).get("display", a), "method_b": METHOD_REGISTRY.get(b, {}).get("display", b),
                              "n": len(diffs), "p_raw": p})
    for task in {row["task"] for row in pairs}:
        idx = [i for i, row in enumerate(pairs) if row["task"] == task]
        raw = [pairs[i]["p_raw"] if pairs[i]["p_raw"] is not None else 1.0 for i in idx]
        adjusted = _holm(raw)
        for i, p in zip(idx, adjusted):
            pairs[i]["p_holm"] = float(p)
    pd.DataFrame(pairs).to_csv(out_dir / "paper_pairwise_holm.csv", index=False)

    (out_dir / "paper_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report.
    lines = ["# Paper-standard aggregation", "",
             f"- experiment: `{experiment}`",
             f"- policy: `{policy}`",
             f"- expected seed cells: {len(expected_cells)}",
             f"- observed seed cells: {observed_cells}",
             f"- missing seed cells: {len(missing_cells)}", ""]
    for task, frame in summaries.items():
        s = stats["tasks"][task]
        lines += [f"## {task}", "",
                  f"- k={s.get('k')}, N={s.get('n_datasets')}, "
                  f"Friedman p={s.get('friedman_p')}, CD={s.get('nemenyi_cd')}",
                  "", "| method | n_datasets | mean_rank | mean_metric | top1 | missing |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for _, row in frame.iterrows():
            lines.append(
                f"| {row['method']} | {int(row['n_datasets'])} | "
                f"{row['mean_rank']:.4f} | {row['mean_metric']:.6f} | "
                f"{int(row['top1'])} | {int(row['missing_cells'])} |")
        lines.append("")
    (out_dir / "paper_report.md").write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")
    return {"stats": stats, "summaries": summaries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--policy", choices=["worst_rank", "drop", "censored"],
                        default="worst_rank")
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="return non-zero if any expected seed cell is missing")
    args = parser.parse_args()
    results_dir = args.results_dir or (ROOT / "experiences" /
                                       "4.Baseline_Comparison_Results" /
                                       "results" / args.experiment)
    out_dir = args.out_dir or results_dir / f"paper_{args.policy}"
    result = aggregate(args.plan, args.catalog, args.experiment,
                       results_dir, out_dir, args.policy,
                       args.min_seeds, args.allow_partial)
    print(json.dumps(result["stats"], ensure_ascii=False, indent=2))
    print(f"outputs: {out_dir}")
    if args.strict and result["stats"]["missing_cells"]:
        print(f"STRICT: {len(result['stats']['missing_cells'])} missing seed cells")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
