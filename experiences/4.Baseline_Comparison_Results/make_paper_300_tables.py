#!/usr/bin/env python
"""Build per-dataset tables for paper_30ds_3seeds_b300_v3.

Reads ``aggregate/per_dataset.csv`` (success-only per-dataset means across
available seeds) and ``Config/datasets_benchmark_v3.yaml``; writes wide CSV
and Markdown tables under ``results/paper_30ds_3seeds_b300_v3/tables/``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXPERIENCE = ROOT / "experiences" / "4.Baseline_Comparison_Results"
EXPERIMENT = "paper_30ds_3seeds_b300_v3"
RESULTS_DIR = EXPERIENCE / "results" / EXPERIMENT
OUT_DIR = RESULTS_DIR / "tables"
CATALOG = ROOT / "Config" / "datasets_benchmark_v3.yaml"
PLAN = EXPERIENCE / "configs" / "paper_30ds_3seeds_b300.yaml"

ALIASES = {"CASH-CRS-KAMG-v9": "CASH-CRS-KAMG-V9"}
ORDER = ["RS", "BO", "AC", "AMG", "LLM-CASH", "LB-MCTS", "CASH-CRS-KAMG-V9"]
STATUS_CN = {"timeout": "超时", "failed": "失败"}


def _load_inputs():
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    datasets = list(plan["datasets"]["all"])
    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))["datasets"]
    frame = pd.read_csv(RESULTS_DIR / "aggregate" / "per_dataset.csv")
    frame["method"] = frame["entity"].map(lambda m: ALIASES.get(m, m))
    return datasets, catalog, frame


def _manifest_status(datasets: List[str]) -> Dict[tuple, dict]:
    """Per (method, dataset) terminal-status counts in the current round + baselines."""
    counts: Dict[tuple, Dict[str, int]] = {}
    path = RESULTS_DIR / "manifest.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        method = ALIASES.get(str(row.get("method")), str(row.get("method")))
        ds = str(row.get("dataset"))
        key = (method, ds)
        counts.setdefault(key, {})
        status = str(row.get("status"))
        counts[key][status] = counts[key].get(status, 0) + 1
    return counts


def _fmt_cell(mean: float, n: int) -> str:
    if not np.isfinite(mean) or n <= 0:
        return "—"
    return f"{mean:.4f} ({n})"


def _missing_note(counts: Dict[str, int], task: str, method: str) -> str:
    if not counts:
        return ""
    if method == "AC" and task == "regression":
        return ""
    if counts.get("success", 0) >= 3:
        return ""
    parts = []
    if counts.get("timeout"):
        parts.append(f"超时×{counts['timeout']}")
    if counts.get("failed"):
        parts.append(f"失败×{counts['failed']}")
    if counts.get("success", 0) and counts.get("success", 0) < 3:
        parts.append(f"成功×{counts['success']}")
    return ",".join(parts)


def build_task_table(datasets, catalog, frame, task: str, metric_col: str,
                     methods: List[str], md_title: str, md_note: str,
                     higher_is_better: bool = True, tie_round: int | None = 4):
    sub = frame[frame["task_type"] == task].copy()
    task_datasets = [d for d in datasets
                     if str(catalog[d].get("task_type")).lower() == task]
    value = pd.DataFrame(index=task_datasets, columns=methods, dtype=float)
    nseeds = pd.DataFrame(index=task_datasets, columns=methods, dtype=float)
    ranks = pd.DataFrame(index=task_datasets, columns=methods, dtype=float)
    for row in sub.itertuples():
        if row.method in methods and row.dataset in value.index:
            value.loc[row.dataset, row.method] = float(getattr(row, metric_col))
            nseeds.loc[row.dataset, row.method] = float(row.n_seeds)
            ranks.loc[row.dataset, row.method] = float(row.rank)

    value.index.name = "dataset"
    nseeds.index.name = "dataset"
    ranks.index.name = "dataset"
    value.to_csv(OUT_DIR / f"{task}_{metric_col}_mean.csv")
    nseeds.to_csv(OUT_DIR / f"{task}_{metric_col}_n_seeds.csv")
    ranks.to_csv(OUT_DIR / f"{task}_{metric_col}_seed_rank.csv")

    lines = [f"# {md_title}", "", md_note, "",
             "| 数据集 | " + " | ".join(methods) + " | 最优方法 |",
             "| --- | " + " | ".join(["---:"] * len(methods)) + " | --- |"]
    best_rows = []
    for ds in task_datasets:
        vals = value.loc[ds]
        avail = vals.dropna()
        best_names: List[str] = []
        best_val = np.nan
        if len(avail):
            best_val = float(avail.max() if higher_is_better else avail.min())
            if tie_round is not None:
                shown = {m: round(float(avail[m]), tie_round) for m in avail.index}
                best_shown = max(shown.values()) if higher_is_better else min(shown.values())
                best_names = [m for m, v in shown.items() if v == best_shown]
            else:
                best_names = [m for m in avail.index if abs(float(avail[m]) - best_val) <= 1e-9]
        cells = []
        for m in methods:
            v = vals.get(m, np.nan)
            n = nseeds.loc[ds, m]
            n_int = int(n) if pd.notna(n) else 0
            cell = _fmt_cell(float(v) if pd.notna(v) else np.nan, n_int)
            if best_names and m in best_names:
                cell = f"**{cell}**"
            cells.append(cell)
        lines.append("| " + ds + " | " + " | ".join(cells) + " | " + ("/".join(best_names) if best_names else "—") + " |")
        best_rows.append({"task": task, "dataset": ds,
                          "best_method": "/".join(best_names) if best_names else "",
                          "best_value": best_val,
                          "n_methods_with_value": int(len(avail))})

    mean_cells = []
    for m in methods:
        v = value[m].dropna()
        mean_cells.append(_fmt_cell(float(v.mean()) if len(v) else np.nan, int(len(v))))
    lines.append("| **均值（可用数据集）** | " + " | ".join(mean_cells) + " | — |")
    lines.append("")
    (OUT_DIR / f"{task}_{metric_col}_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return best_rows


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets, catalog, frame = _load_inputs()
    status_counts = _manifest_status(datasets)

    # Dataset overview.
    overview_rows = []
    for ds in datasets:
        meta = catalog[ds]
        overview_rows.append({
            "dataset": ds,
            "task_type": str(meta.get("task_type")).lower(),
            "n_rows": meta.get("n_rows"),
            "n_features": meta.get("n_features"),
            "domain": meta.get("domain"),
            "n_missing_cells": meta.get("n_missing_cells"),
            "n_duplicate_rows": meta.get("n_duplicate_rows"),
        })
    pd.DataFrame(overview_rows).to_csv(OUT_DIR / "dataset_overview.csv", index=False)

    cls_methods = [m for m in ORDER if m != "CASH-CRS-KAMG-V9" or True]
    reg_methods = [m for m in ORDER if m != "AC"]
    cls_note = ("分类任务：单元格为测试集 **Accuracy** 的 3-seed 均值（括号内为成功 seed 数），"
                "最优方法按 4 位小数显示值比较（并列均列出）。`—` 表示无成功 final。"
                "AC 仅支持分类；CASH-CRS-KAMG-V9 仅 17/90 成功，只在部分数据集有值。"
                "**均值行是各方法在可用数据集上的 success-only 均值（括号内为数据集数）；V9 仅 4 个分类数据集，均值不可与全覆盖方法直接比较。**")
    reg_note = ("回归任务：单元格为测试集 **R²** 的 3-seed 均值（括号内为成功 seed 数），"
                "最优方法按 4 位小数显示值比较（并列均列出）；`—` 表示无成功 final。AC 不支持回归。"
                "CASH-CRS-KAMG-V9 仅 17/90 成功，只在部分数据集有值。"
                "**均值行是 success-only 均值（括号内为数据集数）：V9 仅 8 个回归数据集，且 AMG/LB-MCTS/RS 部分数据集只覆盖 1–2 个 seed。**")
    best_cls = build_task_table(datasets, catalog, frame, "classification", "accuracy",
                                cls_methods, "分类任务 14 数据集逐项结果（测试 Accuracy）", cls_note)
    best_reg = build_task_table(datasets, catalog, frame, "regression", "r2",
                                reg_methods, "回归任务 16 数据集逐项结果（测试 R²）", reg_note)
    best_mse = build_task_table(datasets, catalog, frame, "regression", "mse",
                                reg_methods, "回归任务 16 数据集逐项结果（测试 MSE）",
                                "回归任务：单元格为测试集 **MSE** 的 3-seed 均值（括号内为成功 seed 数）；粗体为该数据集 MSE 最小的方法。`—` 表示无成功 final。AC 不支持回归。",
                                higher_is_better=False, tie_round=None)
    pd.DataFrame(best_cls + best_reg).to_csv(OUT_DIR / "per_dataset_best_methods.csv", index=False)

    # Missing / incomplete cells summary (from manifest statuses).
    miss_rows = []
    for ds in datasets:
        task = str(catalog[ds].get("task_type")).lower()
        for m in ORDER:
            if m == "AC" and task == "regression":
                continue
            counts = status_counts.get((m, ds), {})
            ok = counts.get("success", 0)
            if ok < 3:
                miss_rows.append({
                    "dataset": ds,
                    "task_type": task,
                    "method": m,
                    "n_success_seeds": ok,
                    "n_timeout": counts.get("timeout", 0),
                    "n_failed": counts.get("failed", 0),
                    "note": _missing_note(counts, task, m),
                })
    pd.DataFrame(miss_rows).to_csv(OUT_DIR / "missing_or_incomplete_cells.csv", index=False)

    # Combined Markdown note.
    lines = ["# paper_30ds_3seeds_b300_v3 30 数据集逐项结果", "",
             "- 数据来源：`results/paper_30ds_3seeds_b300_v3/aggregate/per_dataset.csv`（成功 run 的 seed 均值）。",
             "- 每格：均值 (成功 seed 数)；`—` = 无成功 final。",
             "- 论文标准聚合（worst-rank、要求 3 seeds 完整）见 `results/paper_30ds_3seeds_b300_v3/paper_worst_rank/paper_report.md`。",
             "", "## 分类（测试 Accuracy）", ""]
    lines += (OUT_DIR / "classification_accuracy_table.md").read_text(encoding="utf-8").splitlines()[2:]
    lines += ["", "## 回归（测试 R²）", ""]
    lines += (OUT_DIR / "regression_r2_table.md").read_text(encoding="utf-8").splitlines()[2:]
    lines += ["", "## 回归（测试 MSE）", ""]
    lines += (OUT_DIR / "regression_mse_table.md").read_text(encoding="utf-8").splitlines()[2:]
    (OUT_DIR / "30datasets_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("tables:", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
