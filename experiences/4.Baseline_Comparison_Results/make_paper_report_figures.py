#!/usr/bin/env python
"""Report figures for the paper-standard 30-dataset x 3-seed x 300-eval experiment.

Adapted from ``make_v8_report_figures.py`` for ``paper_30ds_3seeds_b300_v3``
(7 methods: RS / BO / AC / AMG / LLM-CASH / LB-MCTS / CASH-CRS-KAMG-V9).

Outputs (default: results/paper_30ds_3seeds_b300_v3/figures_report/):
  - fig_paper_style_avg_validation_rank.png
  - fig_paper_style_avg_validation_performance.png
  - fig_paper_style_cd_nemenyi.png
  - fig_avg_validation_rank_vs_budget_combined.png
  - fig_avg_validation_rank_vs_budget.png
  - fig_avg_validation_performance_vs_budget.png
  - fig_cd_nemenyi.png
  - fig_final_rank_bars.png
  - fig_final_test_performance_bars.png
  - fig_anytime_by_dataset_classification.png
  - fig_anytime_by_dataset_regression.png
  - final_ranks.csv

The script only reads run histories and aggregate outputs; it never changes
run artifacts.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
EXPERIENCE = ROOT / "experiences" / "4.Baseline_Comparison_Results"
EXPERIMENT = "paper_30ds_3seeds_b300_v3"
RUNS_ROOT = EXPERIENCE / "runs" / EXPERIMENT
RESULTS_DIR = EXPERIENCE / "results" / EXPERIMENT
CATALOG = ROOT / "Config" / "datasets_benchmark_v3.yaml"
PLAN = EXPERIENCE / "configs" / "paper_30ds_3seeds_b300.yaml"

# Display label -> (manifest method key / run directory name)
METHODS: Dict[str, str] = {
    "RS": "RS",
    "BO": "BO",
    "AC": "AC",
    "AMG": "AMG",
    "LLM-CASH": "LLMCASH",
    "LB-MCTS": "LB-MCTS",
    "CASH-CRS-KAMG-V9": "CASH-CRS-KAMG-V9",
}
# Some aggregate outputs use the registry display "CASH-CRS-KAMG-v9".
DISPLAY_ALIASES = {
    "CASH-CRS-KAMG-v9": "CASH-CRS-KAMG-V9",
}
CLASSIFICATION = ["CASH-CRS-KAMG-V9", "RS", "BO", "AC", "AMG", "LLM-CASH", "LB-MCTS"]
REGRESSION = [name for name in CLASSIFICATION if name != "AC"]

COLORS = {
    "CASH-CRS-KAMG-V9": "#d62728",
    "LB-MCTS": "#9467bd",
    "AMG": "#1f77b4",
    "LLM-CASH": "#2ca02c",
    "BO": "#ff7f0e",
    "AC": "#8c564b",
    "RS": "#7f7f7f",
}
MARKERS = {
    "CASH-CRS-KAMG-V9": "o",
    "LB-MCTS": "s",
    "AMG": "^",
    "LLM-CASH": "D",
    "BO": "v",
    "AC": "P",
    "RS": "X",
}
Q_ALPHA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
           7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def _load_plan() -> tuple[List[str], str]:
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    datasets = list(plan["datasets"]["all"])
    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))["datasets"]
    return datasets, catalog


def _latest_success_manifest() -> Dict[tuple, dict]:
    latest: Dict[tuple, dict] = {}
    path = RESULTS_DIR / "manifest.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("method") not in set(METHODS.values()):
            continue
        key = (row["method"], row["dataset"], int(row["seed"]))
        old = latest.get(key)
        if old is None or int(row.get("attempt") or 0) >= int(old.get("attempt") or 0):
            latest[key] = row
    return latest


def _history_file(run_dir: Path) -> Optional[Path]:
    files = sorted(glob.glob(str(run_dir / "result" / "*.csv.gz")))
    files = [name for name in files if not name.endswith(".final.csv.gz")]
    if not files:
        return None
    return Path(max(files, key=lambda name: Path(name).stat().st_size))


def _load_run(row: dict, budget: int, task_type: str) -> Optional[dict]:
    run_dir = ROOT / str(row.get("run_dir") or "")
    history = _history_file(run_dir)
    if history is None:
        return None
    try:
        frame = pd.read_csv(history, usecols=["score", "status", "accuracy", "r2"])
    except Exception:  # noqa: BLE001
        return None
    if frame.empty:
        return None
    scores = pd.to_numeric(frame["score"], errors="coerce").to_numpy(dtype=float)
    accuracy = pd.to_numeric(frame["accuracy"], errors="coerce").to_numpy(dtype=float)
    r2 = pd.to_numeric(frame["r2"], errors="coerce").to_numpy(dtype=float)
    success = frame["status"].astype(str).str.upper().to_numpy() == "SUCCESS"
    scores = np.where(success & np.isfinite(scores), scores, np.nan)
    accuracy = np.where(success & np.isfinite(accuracy), accuracy, np.nan)
    r2 = np.where(success & np.isfinite(r2), r2, np.nan)
    best = np.full(budget, np.nan, dtype=float)
    best_acc = np.full(budget, np.nan, dtype=float)
    best_r2 = np.full(budget, np.nan, dtype=float)
    current = math.inf
    current_acc = -math.inf
    current_r2 = -math.inf
    for index in range(min(len(scores), budget)):
        value = scores[index]
        if np.isfinite(value):
            current = min(current, float(value))
        if np.isfinite(accuracy[index]):
            current_acc = max(current_acc, float(accuracy[index]))
        if np.isfinite(r2[index]):
            current_r2 = max(current_r2, float(r2[index]))
        if np.isfinite(current):
            best[index] = current
        if np.isfinite(current_acc):
            best_acc[index] = current_acc
        if np.isfinite(current_r2):
            best_r2[index] = current_r2
    return {"task_type": task_type, "best": best, "best_acc": best_acc,
            "best_r2": best_r2, "run_dir": str(run_dir)}


def collect(datasets: List[str], catalog: dict, budget: int) -> Dict[tuple, dict]:
    latest = _latest_success_manifest()
    data: Dict[tuple, dict] = {}
    for label, dir_name in METHODS.items():
        for dataset in datasets:
            task_type = str(catalog[dataset].get("task_type") or "classification").lower()
            if task_type != "classification" and label == "AC":
                # AC is classification-only; skip any unexpected regression cells.
                continue
            for seed in (42, 43, 44):
                row = latest.get((dir_name, dataset, seed))
                if row is None or str(row.get("status")) != "success":
                    continue
                run = _load_run(row, budget, task_type)
                if run is not None:
                    data[(label, dataset, seed)] = run
        print(f"loaded {label}: {sum(1 for key in data if key[0] == label)} runs")
    return data


def average_rank_curves(data: Dict[tuple, dict], datasets: List[str],
                        catalog: dict, budget: int):
    result = {}
    for task, methods in (("classification", CLASSIFICATION),
                          ("regression", REGRESSION)):
        curves = {method: [] for method in methods}
        counts = []
        task_datasets = [d for d in datasets
                         if str(catalog[d].get("task_type") or "").lower() == task]
        for trial in range(budget):
            rank_sums = {method: 0.0 for method in methods}
            method_counts = {method: 0 for method in methods}
            n_used = 0
            for dataset in task_datasets:
                values = {}
                for method in methods:
                    seed_values = []
                    for seed in (42, 43, 44):
                        run = data.get((method, dataset, seed))
                        if run is None:
                            continue
                        value = run["best"][trial] if trial < len(run["best"]) else np.nan
                        if np.isfinite(value):
                            seed_values.append(float(value))
                    if seed_values:
                        values[method] = float(np.mean(seed_values))
                if len(values) < 2:
                    continue
                names = list(values)
                # Validation loss: lower is better, so rank ascending.
                ranks = rankdata([values[name] for name in names], method="average")
                for name, rank in zip(names, ranks):
                    rank_sums[name] += float(rank)
                    method_counts[name] += 1
                n_used += 1
            for method in methods:
                curves[method].append(rank_sums[method] / method_counts[method]
                                      if method_counts[method] else np.nan)
            counts.append(n_used)
        result[task] = {"curves": curves, "n_datasets": counts}
    return result


def plot_rank_curves(curves, output: Path, order: Sequence[str], labels: dict,
                     budget: int):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, task, title in (
            (axes[0], "classification", "Classification (14 datasets)"),
            (axes[1], "regression", "Regression (16 datasets)")):
        payload = curves[task]
        x = np.arange(1, len(payload["curves"][CLASSIFICATION[0]]) + 1)
        for method in order:
            if method not in payload["curves"]:
                continue
            values = payload["curves"][method]
            ax.plot(x, values, label=labels.get(method, method),
                    color=COLORS.get(method),
                    marker=MARKERS.get(method), markersize=2.5, linewidth=1.6,
                    markevery=max(1, len(x) // 10))
        ax.axvline(50, color="#999999", linestyle="--", linewidth=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Number of Evaluated Configurations")
        ax.set_ylabel("Average Validation Rank (lower is better)")
        ax.grid(alpha=0.25)
        ax.set_xlim(1, len(x))
        ax.invert_yaxis()
    handles, labels_out = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_out, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, 0.005, "* CASH-CRS-KAMG-V9 uses only its successful runs (cls 4 datasets / reg 8 datasets); "
             "its rank is averaged over datasets where it has data.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_combined_rank_curve(curves, output: Path, order: Sequence[str],
                             labels: dict, datasets: List[str], catalog: dict):
    """Single-panel version (AC omitted because it is classification-only)."""
    methods = [name for name in order if name != "AC"]
    n_cls = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "classification")
    n_reg = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "regression")
    x = np.arange(1, len(curves["classification"]["curves"][methods[0]]) + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method in methods:
        cls = np.asarray(curves["classification"]["curves"][method], dtype=float)
        reg = np.asarray(curves["regression"]["curves"][method], dtype=float)
        values = (cls * n_cls + reg * n_reg) / (n_cls + n_reg)
        ax.plot(x, values, label=labels.get(method, method),
                color=COLORS.get(method),
                marker=MARKERS.get(method), markersize=2.5, linewidth=1.6,
                markevery=max(1, len(x) // 10))
    ax.axvline(50, color="#999999", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Number of Evaluated Configurations", fontweight="bold")
    ax.set_ylabel("Average Validation Rank", fontweight="bold")
    ax.set_xlim(1, len(x))
    ax.set_ylim(1, len(methods) + 0.5)
    ax.invert_yaxis()
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", ncol=3, frameon=False,
              bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def average_performance_curves(data: Dict[tuple, dict], datasets: List[str],
                               catalog: dict, budget: int):
    result = {}
    for task, methods, key in (
            ("classification", CLASSIFICATION, "best_acc"),
            ("regression", REGRESSION, "best_r2")):
        curves = {method: [] for method in methods}
        task_datasets = [d for d in datasets
                         if str(catalog[d].get("task_type")).lower() == task]
        for trial in range(budget):
            for method in methods:
                per_dataset = []
                for dataset in task_datasets:
                    seed_values = []
                    for seed in (42, 43, 44):
                        run = data.get((method, dataset, seed))
                        if run is None:
                            continue
                        value = run[key][trial] if trial < len(run[key]) else np.nan
                        if np.isfinite(value):
                            value = float(value)
                            if task == "regression":
                                value = max(-1.0, min(1.0, value))
                            seed_values.append(value)
                    if seed_values:
                        per_dataset.append(float(np.mean(seed_values)))
                curves[method].append(float(np.mean(per_dataset))
                                      if per_dataset else np.nan)
        result[task] = curves
    return result


def plot_performance_curves(curves, output: Path, order: Sequence[str], labels: dict,
                            budget: int):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    specs = (("classification", "Classification (14 datasets)",
              "Average Best-so-far Validation Accuracy", "Accuracy"),
             ("regression", "Regression (16 datasets)",
              "Average Best-so-far Validation R² (clipped to [-1,1])", "R²"))
    for ax, (task, title, ylabel, _metric) in zip(axes, specs):
        for method in order:
            if method not in curves[task]:
                continue
            ax.plot(np.arange(1, len(curves[task][method]) + 1),
                    curves[task][method], label=labels.get(method, method),
                    color=COLORS.get(method), marker=MARKERS.get(method),
                    markersize=2.5, linewidth=1.6,
                    markevery=max(1, len(curves[task][method]) // 10))
        ax.axvline(50, color="#999999", linestyle="--", linewidth=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Number of Evaluated Configurations")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.set_xlim(1, budget)
    handles, labels_out = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_out, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, 0.005, "* CASH-CRS-KAMG-V9 uses only its successful runs (cls 4 datasets / reg 8 datasets); "
             "its average is over those datasets only.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_paper_rank_tables():
    """Load paper-standard (worst_rank) mean ranks and success-only means."""
    result = {}
    for task in ("classification", "regression"):
        path = RESULTS_DIR / "paper_worst_rank" / f"paper_summary_{task}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run paper_aggregate.py first")
        frame = pd.read_csv(path)
        frame["label"] = frame["method"].map(lambda m: DISPLAY_ALIASES.get(m, m))
        result[task] = frame
    return result


def _overall_order(rank_tables: dict, datasets: List[str], catalog: dict):
    """Overall worst-rank weighted mean across the 30 datasets (AC included)."""
    n_cls = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "classification")
    n_reg = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "regression")
    methods = set()
    for task in ("classification", "regression"):
        methods |= set(rank_tables[task]["label"])
    score = {}
    for method in methods:
        total = 0.0
        weight = 0
        for task, n in (("classification", n_cls), ("regression", n_reg)):
            frame = rank_tables[task]
            row = frame[frame["label"] == method]
            if row.empty:
                continue
            value = float(row.iloc[0]["mean_rank"])
            if np.isfinite(value):
                total += value * n
                weight += n
        if weight:
            score[method] = total / weight
    return sorted(score, key=lambda name: score[name]), score


def plot_final_rank_bars(rank_tables, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, task, title in (
            (axes[0], "classification", "Classification (14 datasets, k=7)"),
            (axes[1], "regression", "Regression (16 datasets, k=6)")):
        frame = rank_tables[task].copy()
        frame = frame[np.isfinite(frame["mean_rank"].astype(float))]
        frame = frame.sort_values("mean_rank")
        labels = [f"{row.label} ({row.mean_rank:.2f}, complete n={int(row.n_datasets)})"
                  for row in frame.itertuples()]
        y = np.arange(len(frame))
        ax.barh(y, frame["mean_rank"].astype(float),
                color=[COLORS.get(name, "#888888") for name in frame["label"]])
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Average Test Rank (worst-rank policy; lower is better)")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_success_only_test_metrics():
    """Per-dataset success-only means from aggregate/per_dataset.csv."""
    path = RESULTS_DIR / "aggregate" / "per_dataset.csv"
    frame = pd.read_csv(path)
    frame["label"] = frame["entity"].map(lambda m: DISPLAY_ALIASES.get(m, m))
    result = {}
    for task, methods, key in (
            ("classification", CLASSIFICATION, "accuracy"),
            ("regression", REGRESSION, "r2")):
        result[task] = {}
        for method in methods:
            subset = frame[(frame["task_type"] == task) & (frame["label"] == method)]
            vals = pd.to_numeric(subset[key], errors="coerce").dropna().to_numpy(dtype=float)
            result[task][method] = {
                "mean": float(np.mean(vals)) if len(vals) else np.nan,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n": int(len(vals)),
            }
    return result


def plot_test_performance_bars(metrics, rank_tables, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, task, title, xlabel in (
            (axes[0], "classification", "Classification (14 datasets)",
             "Test Accuracy (higher is better)"),
            (axes[1], "regression", "Regression (16 datasets)",
             "Test R² (higher is better)")):
        frame = rank_tables[task].copy()
        frame = frame[np.isfinite(frame["mean_rank"].astype(float))]
        frame = frame.sort_values("mean_rank")
        methods = [m for m in frame["label"] if m in metrics[task]
                   and np.isfinite(metrics[task][m]["mean"])]
        ranks = {row.label: row.mean_rank for row in frame.itertuples()}
        y = np.arange(len(methods))
        means = [metrics[task][name]["mean"] for name in methods]
        stds = [metrics[task][name]["std"] for name in methods]
        ns = [metrics[task][name]["n"] for name in methods]
        ax.barh(y, means, xerr=stds, color=[COLORS.get(name, "#888888") for name in methods],
                error_kw={"elinewidth": 0.8, "capsize": 2})
        ax.set_yticks(y)
        ax.set_yticklabels([f"{name} (rank {ranks.get(name, float('nan')):.2f}, n={n})"
                            for name, n in zip(methods, ns)], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _cd_plot(ax, mean_rank: Dict[str, float], n_datasets: int, title: str):
    methods = sorted([name for name, value in mean_rank.items()
                      if np.isfinite(value)], key=lambda name: mean_rank[name])
    k = len(methods)
    q = Q_ALPHA.get(k, Q_ALPHA[max(Q_ALPHA)])
    cd = q * math.sqrt(k * (k + 1) / (6.0 * max(n_datasets, 2)))
    ranks = [mean_rank[name] for name in methods]
    for index, (name, rank) in enumerate(zip(methods, ranks)):
        ax.plot([rank, rank], [index + 1, k + 1], color=COLORS.get(name, "#888888"),
                linewidth=1.2)
        ax.plot(rank, index + 1, marker="o", color=COLORS.get(name, "#888888"),
                markersize=6)
        ax.text(rank + 0.08, index + 1, f"{name} [{rank:.2f}]",
                va="center", fontsize=8)
    groups = []
    for start in range(k):
        end = start
        while end + 1 < k and ranks[end + 1] - ranks[start] <= cd:
            end += 1
        if end > start:
            groups.append((start, end))
    groups = [group for group in groups
              if not any(other[0] <= group[0] and group[1] <= other[1]
                         and other != group for other in groups)]
    for index, (start, end) in enumerate(groups):
        y_pos = k + 1.0 + index * 0.45
        ax.plot([ranks[start], ranks[end]], [y_pos, y_pos], color="black",
                linewidth=1.2)
        ax.plot([ranks[start], ranks[start]], [y_pos - 0.12, y_pos + 0.12],
                color="black", linewidth=1.2)
        ax.plot([ranks[end], ranks[end]], [y_pos - 0.12, y_pos + 0.12],
                color="black", linewidth=1.2)
    ax.set_xlim(0.8, k + 0.2)
    ax.set_ylim(k + 1.5 + max(0.6, len(groups) * 0.45), 0.5)
    ax.set_yticks([])
    ax.set_xlabel("Average Test Rank")
    ax.set_title(f"{title}\nNemenyi CD = {cd:.2f} (k={k}, N={n_datasets}, alpha=0.05)",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.25)


def _rank_dict_from_frame(frame: pd.DataFrame) -> Dict[str, float]:
    return {row.label: float(row.mean_rank) for row in frame.itertuples()}


def plot_cd(rank_tables, output: Path, datasets, catalog):
    n_class = sum(1 for name in datasets if str(catalog[name].get("task_type")).lower() == "classification")
    n_reg = sum(1 for name in datasets if str(catalog[name].get("task_type")).lower() == "regression")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    _cd_plot(axes[0], _rank_dict_from_frame(rank_tables["classification"]),
             n_class, "Classification")
    _cd_plot(axes[1], _rank_dict_from_frame(rank_tables["regression"]),
             n_reg, "Regression")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _smooth(values: Sequence[float], window: int = 5) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    return series.rolling(window, center=True, min_periods=1).mean().to_numpy()


def _paper_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })


def plot_paper_rank_curve(curves, output: Path, order: Sequence[str], labels: dict,
                          datasets: List[str], catalog: dict):
    """LB-MCTS Figure 3a style: one panel, smoothed average validation rank."""
    _paper_style()
    methods = [name for name in order if name != "AC"]
    n_cls = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "classification")
    n_reg = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "regression")
    x = np.arange(0, len(curves["classification"]["curves"][methods[0]]))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method in methods:
        cls = np.asarray(curves["classification"]["curves"][method], dtype=float)
        reg = np.asarray(curves["regression"]["curves"][method], dtype=float)
        values = (cls * n_cls + reg * n_reg) / (n_cls + n_reg)
        ax.plot(x, _smooth(values), label=labels.get(method, method),
                color=COLORS.get(method), marker=MARKERS.get(method),
                markersize=4, linewidth=1.6, markevery=10)
    ax.set_xlim(0, len(x) - 1)
    ax.set_ylim(1, len(methods) + 0.5)
    ax.set_xlabel("Number of Evaluated Configurations", fontweight="bold")
    ax.set_ylabel("Average Validation Rank", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", ncol=3, frameon=False,
              bbox_to_anchor=(0.5, 1.16))
    fig.text(0.5, 0.005, "* CASH-CRS-KAMG-V9: successful runs only (cls 4 / reg 8 datasets).",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paper_performance_curve(data: Dict[tuple, dict], datasets: List[str],
                                 catalog: dict, output: Path,
                                 order: Sequence[str], labels: dict, budget: int):
    """Best-so-far validation performance, min-max normalized per dataset."""
    _paper_style()
    methods = [name for name in order if name != "AC"]
    per_task = {}
    for task, key in (("classification", "best_acc"),
                      ("regression", "best_r2")):
        curves = {method: [] for method in methods}
        task_datasets = [d for d in datasets
                         if str(catalog[d].get("task_type")).lower() == task]
        for method in methods:
            dataset_curves = []
            for dataset in task_datasets:
                seed_curves = []
                for seed in (42, 43, 44):
                    run = data.get((method, dataset, seed))
                    if run is not None:
                        seed_curves.append(np.asarray(run[key], dtype=float))
                if not seed_curves:
                    continue
                values = np.nanmean(np.vstack(seed_curves), axis=0)
                all_values = []
                for other in methods:
                    other_curves = []
                    for seed in (42, 43, 44):
                        run = data.get((other, dataset, seed))
                        if run is not None:
                            other_curves.append(np.asarray(run[key], dtype=float))
                    if other_curves:
                        other_mean = np.nanmean(np.vstack(other_curves), axis=0)
                        if task == "regression":
                            other_mean = np.clip(other_mean, -1.0, 1.0)
                        all_values.extend(other_mean)
                if task == "regression":
                    values = np.clip(values, -1.0, 1.0)
                all_values = np.asarray(all_values, dtype=float)
                lo = float(np.nanmin(all_values))
                hi = float(np.nanmax(all_values))
                if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
                    continue
                dataset_curves.append((values - lo) / (hi - lo))
            curves[method] = (np.nanmean(np.vstack(dataset_curves), axis=0)
                              if dataset_curves else np.full(budget, np.nan))
        per_task[task] = curves
    n_cls = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "classification")
    n_reg = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "regression")
    x = np.arange(0, budget)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method in methods:
        values = (per_task["classification"][method] * n_cls
                  + per_task["regression"][method] * n_reg) / (n_cls + n_reg)
        ax.plot(x, _smooth(values), label=labels.get(method, method),
                color=COLORS.get(method), marker=MARKERS.get(method),
                markersize=4, linewidth=1.6, markevery=10)
    ax.set_xlim(0, budget - 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of Evaluated Configurations", fontweight="bold")
    ax.set_ylabel("Normalized Best-so-far Validation Performance",
                  fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    fig.text(0.5, 0.005, "* CASH-CRS-KAMG-V9: successful runs only (cls 4 / reg 8 datasets).",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paper_cd(rank_tables, output: Path, datasets: List[str], catalog: dict):
    """Single-panel test-rank CD (AC omitted, N=30)."""
    _paper_style()
    n_cls = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "classification")
    n_reg = sum(1 for d in datasets if str(catalog[d].get("task_type")).lower() == "regression")
    methods = [name for name in _rank_dict_from_frame(rank_tables["classification"]) if name != "AC"]
    overall = {}
    for method in methods:
        total = 0.0
        weight = 0
        for task, n in (("classification", n_cls), ("regression", n_reg)):
            row = rank_tables[task][rank_tables[task]["label"] == method]
            if row.empty:
                continue
            value = float(row.iloc[0]["mean_rank"])
            if np.isfinite(value):
                total += value * n
                weight += n
        overall[method] = total / weight if weight else np.nan
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _cd_plot(ax, overall, len(datasets), "Average Test Rank")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_grid(data: Dict[tuple, dict], datasets: List[str], catalog: dict,
                      budget: int, output: Path, task: str):
    """Small multiples: per-dataset best-so-far validation curves."""
    plt.rcParams.update({"font.size": 8})
    spec = {"classification": (CLASSIFICATION, "best_acc"),
            "regression": (REGRESSION, "best_r2")}
    methods, key = spec[task]
    task_datasets = [d for d in datasets
                     if str(catalog[d].get("task_type")).lower() == task]
    n = len(task_datasets)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.0 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    x = np.arange(1, budget + 1)
    for ax, dataset in zip(axes, task_datasets):
        for method in methods:
            seed_curves = []
            for seed in (42, 43, 44):
                run = data.get((method, dataset, seed))
                if run is not None:
                    series = np.asarray(run[key], dtype=float)
                    if task == "regression":
                        series = np.clip(series, -1.0, 1.0)
                    seed_curves.append(series)
            if not seed_curves:
                continue
            mean_curve = np.nanmean(np.vstack(seed_curves), axis=0)
            ax.plot(x, mean_curve, label=method,
                    color=COLORS.get(method), linewidth=1.0)
        ax.axvline(50, color="#bbbbbb", linestyle="--", linewidth=0.6)
        ax.set_title(dataset, fontsize=8.5)
        ax.grid(alpha=0.2)
        ax.set_xlim(1, budget)
    for ax in axes[n:]:
        ax.axis("off")
    ylabel = ("Best-so-far Validation Accuracy" if task == "classification"
              else "Best-so-far Validation R² (clipped)")
    for row in range(nrows):
        axes[row * ncols].set_ylabel(ylabel, fontsize=8)
    for col in range(ncols):
        axes[(nrows - 1) * ncols + col].set_xlabel("Evaluated Configurations", fontsize=8)
    handles, labels_out = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_out, loc="lower center", ncol=7,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=RESULTS_DIR / "figures_report")
    parser.add_argument("--budget", type=int, default=300)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    datasets, catalog = _load_plan()
    data = collect(datasets, catalog, args.budget)
    curves = average_rank_curves(data, datasets, catalog, args.budget)

    rank_tables = load_paper_rank_tables()
    order, overall = _overall_order(rank_tables, datasets, catalog)
    labels = {method: f"{method}{('*' if method == 'CASH-CRS-KAMG-V9' else '')} ({overall[method]:.2f})" for method in order}

    plot_rank_curves(curves, args.output_dir / "fig_avg_validation_rank_vs_budget.png",
                     order, labels, args.budget)
    plot_combined_rank_curve(
        curves, args.output_dir / "fig_avg_validation_rank_vs_budget_combined.png",
        order, labels, datasets, catalog)
    performance = average_performance_curves(data, datasets, catalog, args.budget)
    plot_performance_curves(
        performance, args.output_dir / "fig_avg_validation_performance_vs_budget.png",
        order, labels, args.budget)

    metrics = load_success_only_test_metrics()
    plot_test_performance_bars(
        metrics, rank_tables, args.output_dir / "fig_final_test_performance_bars.png")
    plot_final_rank_bars(rank_tables, args.output_dir / "fig_final_rank_bars.png")
    plot_cd(rank_tables, args.output_dir / "fig_cd_nemenyi.png", datasets, catalog)

    plot_paper_rank_curve(
        curves, args.output_dir / "fig_paper_style_avg_validation_rank.png",
        order, labels, datasets, catalog)
    plot_paper_performance_curve(
        data, datasets, catalog,
        args.output_dir / "fig_paper_style_avg_validation_performance.png",
        order, labels, args.budget)
    plot_paper_cd(rank_tables, args.output_dir / "fig_paper_style_cd_nemenyi.png",
                  datasets, catalog)

    plot_dataset_grid(data, datasets, catalog, args.budget,
                      args.output_dir / "fig_anytime_by_dataset_classification.png",
                      "classification")
    plot_dataset_grid(data, datasets, catalog, args.budget,
                      args.output_dir / "fig_anytime_by_dataset_regression.png",
                      "regression")

    # final_ranks.csv: paper-standard worst-rank primary + success-only sensitivity.
    rows = []
    agg = pd.read_csv(RESULTS_DIR / "aggregate" / "per_dataset.csv")
    agg["label"] = agg["entity"].map(lambda m: DISPLAY_ALIASES.get(m, m))
    for task in ("classification", "regression"):
        frame = rank_tables[task]
        for row in frame.itertuples():
            method = row.label
            sub = agg[(agg["task_type"] == task) & (agg["label"] == method)]
            rows.append({
                "task": task,
                "method": method,
                "mean_rank": float(row.mean_rank),
                "n_datasets": int(row.n_datasets),
                "missing_cells": int(row.missing_cells),
                "mean_metric": (float(row.mean_metric) if pd.notna(row.mean_metric) else ""),
                "top1": int(row.top1),
                "mean_rank_success_only": float(sub["rank"].mean()) if len(sub) else "",
                "n_datasets_success_only": int(sub["dataset"].nunique()),
            })
    pd.DataFrame(rows).to_csv(args.output_dir / "final_ranks.csv", index=False)
    print("figures:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
