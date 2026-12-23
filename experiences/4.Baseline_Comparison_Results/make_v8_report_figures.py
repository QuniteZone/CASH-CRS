#!/usr/bin/env python
"""Report figures for KAMG-CASH-V8 vs the six baselines.

Produces:
  1. average validation rank vs. number of evaluated configurations
     (classification and regression panels);
  2. a Nemenyi critical-difference (CD) diagram per task;
  3. a final-rank bar chart per task.

The per-trial curves use the history CSV of every successful run.  Ranks are
computed among the methods that have a finite validation loss for that
(dataset, seed, trial); AC is excluded from regression because it does not
support it.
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
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
EXPERIENCE = ROOT / "experiences" / "4.Baseline_Comparison_Results"
RUNS = EXPERIENCE / "runs"

# canonical method label -> (run root, directory name)
METHODS = {
    "KAMG-CASH-v8": (RUNS / "kamg_cash_v8_30ds_3seeds_b100", "KAMG-CASH-V8"),
    "RS": (RUNS / "baseline_5methods_35ds_3seeds_b100", "RS"),
    "BO": (RUNS / "baseline_5methods_35ds_3seeds_b100", "BO"),
    "AC": (RUNS / "baseline_5methods_35ds_3seeds_b100", "AC"),
    "AMG": (RUNS / "baseline_5methods_35ds_3seeds_b100", "AMG"),
    "LLM-CASH": (RUNS / "baseline_5methods_35ds_3seeds_b100", "LLMCASH"),
    "LB-MCTS": (RUNS / "lb_mcts_30ds_3seeds_b100", "LB-MCTS"),
}
CLASSIFICATION = ["KAMG-CASH-v8", "RS", "BO", "AC", "AMG", "LLM-CASH", "LB-MCTS"]
REGRESSION = [name for name in CLASSIFICATION if name != "AC"]
COLORS = {
    "KAMG-CASH-v8": "#d62728",
    "LB-MCTS": "#9467bd",
    "AMG": "#1f77b4",
    "LLM-CASH": "#2ca02c",
    "BO": "#ff7f0e",
    "AC": "#8c564b",
    "RS": "#7f7f7f",
}
MARKERS = {"KAMG-CASH-v8": "o", "LB-MCTS": "s", "AMG": "^", "LLM-CASH": "D",
           "BO": "v", "AC": "P", "RS": "X"}

# Nemenyi q_alpha at alpha=0.05 (two-sided).
Q_ALPHA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
           7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def _successful_attempts(root: Path, dataset: str) -> List[Path]:
    pattern = root / dataset / "seed_*" / "attempt_*"
    result = []
    for attempt in sorted(glob.glob(str(pattern))):
        done = Path(attempt) / "done.json"
        if not done.is_file():
            continue
        try:
            payload = json.loads(done.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if str(payload.get("status", "")).lower() == "success":
            result.append(Path(attempt))
    return result


def _history_file(attempt: Path) -> Optional[Path]:
    files = sorted(glob.glob(str(attempt / "result" / "*.csv.gz")))
    files = [name for name in files if not name.endswith(".final.csv.gz")]
    if not files:
        return None
    # Prefer the largest history file if an attempt contains several.
    return Path(max(files, key=lambda name: Path(name).stat().st_size))


def load_run(root: Path, directory: str, dataset: str, seed: int,
             budget: int = 100) -> Optional[dict]:
    attempts = [item for item in _successful_attempts(root / directory, dataset)
                if item.parent.name == f"seed_{seed}"]
    if not attempts:
        return None
    attempt = attempts[-1]
    history = _history_file(attempt)
    if history is None:
        return None
    try:
        frame = pd.read_csv(history, usecols=["score", "status", "accuracy", "r2"])
    except Exception:  # noqa: BLE001 - malformed history is skipped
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
    task_type = "regression" if str(dataset) in REGRESSION_DATASETS else "classification"
    return {"task_type": task_type, "best": best, "best_acc": best_acc,
            "best_r2": best_r2, "run_dir": str(attempt)}


def _datasets() -> List[str]:
    plan = EXPERIENCE / "configs" / "kamg_cash_v8_30ds_3seeds_b100.yaml"
    text = plan.read_text(encoding="utf-8")
    begin = text.index("  all:")
    end = text.index("  pilot:", begin)
    names = []
    for line in text[begin:end].splitlines():
        line = line.strip()
        if line.startswith("- "):
            names.append(line[2:].strip())
    return names


DATASETS = _datasets()
REGRESSION_DATASETS = {
    "apartment-rent", "wine-reviews", "tetouan-power", "beijing-pm25",
    "gas-turbine", "delays_zurich_transport_42495", "superconduct_43174",
    "houses_537", "appliances-energy", "elevators_216", "pol_201",
    "seoul-bike", "parkinsons-telemonitoring", "airfoil_self_noise_44957",
    "socmob_541", "concrete_compressive_strength_44959",
}


def collect(budget: int = 100) -> Dict[tuple, dict]:
    data: Dict[tuple, dict] = {}
    for method, (root, directory) in METHODS.items():
        for dataset in DATASETS:
            for seed in (42, 43, 44):
                run = load_run(root, directory, dataset, seed, budget)
                if run is not None:
                    data[(method, dataset, seed)] = run
        print(f"loaded {method}: {sum(1 for key in data if key[0] == method)} runs")
    return data


def average_rank_curves(data: Dict[tuple, dict], budget: int = 100):
    result = {}
    for task, methods in (("classification", CLASSIFICATION),
                          ("regression", REGRESSION)):
        curves = {method: [] for method in methods}
        counts = []
        for trial in range(budget):
            rank_sums = {method: 0.0 for method in methods}
            n_used = 0
            for dataset in DATASETS:
                task_of = ("regression" if dataset in REGRESSION_DATASETS
                           else "classification")
                if task_of != task:
                    continue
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
                        # One vote per dataset: average the seeds first.
                        values[method] = float(np.mean(seed_values))
                if len(values) < 2:
                    continue
                names = list(values)
                # Validation loss: lower is better, so rank ascending.
                ranks = rankdata([values[name] for name in names], method="average")
                for name, rank in zip(names, ranks):
                    rank_sums[name] += float(rank)
                n_used += 1
            if n_used:
                for method in methods:
                    curves[method].append(rank_sums[method] / n_used)
            else:
                for method in methods:
                    curves[method].append(np.nan)
            counts.append(n_used)
        result[task] = {"curves": curves, "n_datasets": counts}
    return result


def plot_rank_curves(curves, output: Path, order: Sequence[str], labels: dict):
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
        ax.axvline(50, color="#999999", linestyle="--", linewidth=0.8,
                   label="V8 queue warm-up ends")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Number of Evaluated Configurations")
        ax.set_ylabel("Average Validation Rank (lower is better)")
        ax.grid(alpha=0.25)
        ax.set_xlim(1, len(x))
        ax.invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_combined_rank_curve(curves, output: Path, order: Sequence[str],
                             labels: dict):
    """Single-panel version (AC omitted because it is classification-only)."""
    methods = [name for name in order if name != "AC"]
    n_cls = sum(1 for name in DATASETS if name not in REGRESSION_DATASETS)
    n_reg = sum(1 for name in DATASETS if name in REGRESSION_DATASETS)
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
    ax.axvline(50, color="#999999", linestyle="--", linewidth=0.8,
               label="V8 queue warm-up ends")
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


def final_ranks(data: Dict[tuple, dict]):
    result = {}
    for task, methods in (("classification", CLASSIFICATION),
                          ("regression", REGRESSION)):
        scores = {method: [] for method in methods}
        for dataset in DATASETS:
            task_of = ("regression" if dataset in REGRESSION_DATASETS
                       else "classification")
            if task_of != task:
                continue
            values = {}
            for method in methods:
                for seed in (42, 43, 44):
                    run = data.get((method, dataset, seed))
                    if run is None:
                        continue
                    value = run["best"][-1]
                    if np.isfinite(value):
                        values[method] = min(values.get(method, math.inf), float(value))
            if len(values) < 2:
                continue
            names = list(values)
            ranks = rankdata([values[name] for name in names], method="average")
            for name, rank in zip(names, ranks):
                scores[name].append(float(rank))
        result[task] = {
            "mean_rank": {method: (float(np.mean(values)) if values else np.nan)
                          for method, values in scores.items()},
            "n_datasets": {method: len(values) for method, values in scores.items()},
        }
    return result


def load_test_ranks() -> dict:
    """Average ranks from final test metrics (the report's ranking)."""
    v8_path = (EXPERIENCE / "results" / "kamg_cash_v8_30ds_3seeds_b100" /
               "aggregate_3seed" / "per_dataset_mean_pm_std.csv")
    base_path = (EXPERIENCE / "results" / "kamg_cash_v8_30ds_3seeds_b100" /
                 "aggregate_3seed" /
                 "baselines_plus_lbmcts_per_dataset_mean_pm_std.csv")
    frames = [pd.read_csv(v8_path), pd.read_csv(base_path)]
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[frame["dataset"].isin(DATASETS)]
    result = {}
    for task, methods in (("classification", CLASSIFICATION),
                          ("regression", REGRESSION)):
        rank_values = {method: [] for method in methods}
        for dataset in DATASETS:
            task_of = ("regression" if dataset in REGRESSION_DATASETS
                       else "classification")
            if task_of != task:
                continue
            subset = frame[(frame["dataset"] == dataset) &
                           (frame["method"].isin(methods))]
            values = {}
            for _, row in subset.iterrows():
                value = row.get("metric_mean")
                if pd.notna(value):
                    values[str(row["method"])] = float(value)
            if len(values) < 2:
                continue
            # Match the report's dense ranking: rank = 1 + number of
            # distinct displayed values that are better.
            displayed = {name: round(float(value), 4)
                         for name, value in values.items()}
            unique = sorted(set(displayed.values()), reverse=True)
            for name, value in displayed.items():
                rank_values[name].append(
                    float(1 + sum(1 for item in unique if item > value)))
        result[task] = {
            "mean_rank": {method: (float(np.mean(values)) if values else np.nan)
                          for method, values in rank_values.items()},
            "n_datasets": {method: len(values) for method, values in rank_values.items()},
        }
    return result


def plot_final_rank_bars(ranks, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6),
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, task, title in (
            (axes[0], "classification", "Classification (14 datasets)"),
            (axes[1], "regression", "Regression (16 datasets)")):
        values = ranks[task]["mean_rank"]
        methods = sorted([name for name, value in values.items()
                          if np.isfinite(value)], key=lambda name: values[name])
        y = np.arange(len(methods))
        ax.barh(y, [values[name] for name in methods],
                color=[COLORS.get(name, "#888888") for name in methods])
        ax.set_yticks(y)
        ax.set_yticklabels([f"{name} ({values[name]:.2f})" for name in methods])
        ax.invert_yaxis()
        ax.set_xlabel("Average Test Rank (lower is better)")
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
    y = np.arange(1, k + 1)
    for index, (name, rank) in enumerate(zip(methods, ranks)):
        ax.plot([rank, rank], [index + 1, k + 1], color=COLORS.get(name, "#888888"),
                linewidth=1.2)
        ax.plot(rank, index + 1, marker="o", color=COLORS.get(name, "#888888"),
                markersize=6)
        ax.text(rank + 0.08, index + 1, f"{name} [{rank:.2f}]",
                va="center", fontsize=8)
    # Maximal cliques of methods whose rank difference is within CD.
    groups = []
    for start in range(k):
        end = start
        while end + 1 < k and ranks[end + 1] - ranks[start] <= cd:
            end += 1
        if end > start:
            groups.append((start, end))
    # Keep maximal groups only.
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
    ax.set_xlim(1, k)
    ax.set_ylim(k + 1.5 + max(0.6, len(groups) * 0.45), 0.5)
    ax.set_yticks([])
    ax.set_xlabel("Average Test Rank")
    ax.set_title(f"{title}\nNemenyi CD = {cd:.2f} (k={k}, N={n_datasets}, alpha=0.05)",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.25)


def plot_cd(ranks, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    n_class = sum(1 for name in DATASETS if name not in REGRESSION_DATASETS)
    n_reg = sum(1 for name in DATASETS if name in REGRESSION_DATASETS)
    _cd_plot(axes[0], ranks["classification"]["mean_rank"], n_class,
             "Classification")
    _cd_plot(axes[1], ranks["regression"]["mean_rank"], n_reg,
             "Regression")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _overall_order(ranks: dict):
    methods = set()
    for task in ("classification", "regression"):
        methods |= {name for name, value in ranks[task]["mean_rank"].items()
                    if np.isfinite(value)}
    score = {}
    for method in methods:
        total = 0.0
        weight = 0
        for task in ("classification", "regression"):
            value = ranks[task]["mean_rank"].get(method, np.nan)
            n = ranks[task]["n_datasets"].get(method, 0)
            if np.isfinite(value) and n:
                total += float(value) * n
                weight += n
        if weight:
            score[method] = total / weight
    return sorted(score, key=lambda name: score[name]), score


def average_performance_curves(data: Dict[tuple, dict], budget: int = 100):
    result = {}
    for task, methods, key in (
            ("classification", CLASSIFICATION, "best_acc"),
            ("regression", REGRESSION, "best_r2")):
        curves = {method: [] for method in methods}
        for trial in range(budget):
            for method in methods:
                per_dataset = []
                for dataset in DATASETS:
                    task_of = ("regression" if dataset in REGRESSION_DATASETS
                               else "classification")
                    if task_of != task:
                        continue
                    seed_values = []
                    for seed in (42, 43, 44):
                        run = data.get((method, dataset, seed))
                        if run is None:
                            continue
                        value = run[key][trial] if trial < len(run[key]) else np.nan
                        if np.isfinite(value):
                            value = float(value)
                            if task == "regression":
                                # A few validation fits explode to -1e16 R²;
                                # clip for a readable report curve.
                                value = max(-1.0, min(1.0, value))
                            seed_values.append(value)
                    if seed_values:
                        per_dataset.append(float(np.mean(seed_values)))
                curves[method].append(float(np.mean(per_dataset))
                                      if per_dataset else np.nan)
        result[task] = curves
    return result


def plot_performance_curves(curves, output: Path, order: Sequence[str],
                            labels: dict):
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
        ax.set_xlim(1, len(curves[task][order[0]]) if order else 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_test_metrics() -> dict:
    v8_path = (EXPERIENCE / "results" / "kamg_cash_v8_30ds_3seeds_b100" /
               "aggregate_3seed" / "per_dataset_mean_pm_std.csv")
    base_path = (EXPERIENCE / "results" / "kamg_cash_v8_30ds_3seeds_b100" /
                 "aggregate_3seed" /
                 "baselines_plus_lbmcts_per_dataset_mean_pm_std.csv")
    frame = pd.concat([pd.read_csv(v8_path), pd.read_csv(base_path)],
                      ignore_index=True)
    frame = frame[frame["dataset"].isin(DATASETS)]
    result = {}
    for task, methods in (("classification", CLASSIFICATION),
                          ("regression", REGRESSION)):
        result[task] = {}
        for method in methods:
            values = []
            for dataset in DATASETS:
                task_of = ("regression" if dataset in REGRESSION_DATASETS
                           else "classification")
                if task_of != task:
                    continue
                row = frame[(frame["dataset"] == dataset) &
                            (frame["method"] == method)]
                if row.empty:
                    continue
                value = row.iloc[0].get("metric_mean")
                if pd.notna(value):
                    values.append(float(value))
            result[task][method] = {
                "mean": float(np.mean(values)) if values else np.nan,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "n": len(values),
            }
    return result


def plot_test_performance_bars(metrics, ranks, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, task, title, xlabel in (
            (axes[0], "classification", "Classification (14 datasets)",
             "Test Accuracy (higher is better)"),
            (axes[1], "regression", "Regression (16 datasets)",
             "Test R² (higher is better)")):
        methods = [name for name in ranks[task]["mean_rank"]
                   if np.isfinite(ranks[task]["mean_rank"][name])]
        methods.sort(key=lambda name: ranks[task]["mean_rank"][name])
        y = np.arange(len(methods))
        means = [metrics[task][name]["mean"] for name in methods]
        stds = [metrics[task][name]["std"] for name in methods]
        ax.barh(y, means, xerr=stds, color=[COLORS.get(name, "#888888")
                                           for name in methods],
                error_kw={"elinewidth": 0.8, "capsize": 2})
        ax.set_yticks(y)
        ax.set_yticklabels([f"{name} ({ranks[task]['mean_rank'][name]:.2f})"
                            for name in methods])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.25)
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


def plot_paper_rank_curve(curves, output: Path, order: Sequence[str], labels: dict):
    """LB-MCTS Figure 3a style: one panel, smoothed average validation rank."""
    _paper_style()
    methods = [name for name in order if name != "AC"]
    n_cls = sum(1 for name in DATASETS if name not in REGRESSION_DATASETS)
    n_reg = sum(1 for name in DATASETS if name in REGRESSION_DATASETS)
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
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paper_performance_curve(data: Dict[tuple, dict], output: Path,
                                 order: Sequence[str], labels: dict):
    """Best-so-far validation performance, min-max normalized per dataset."""
    _paper_style()
    methods = [name for name in order if name != "AC"]
    per_task = {}
    for task, key in (("classification", "best_acc"),
                      ("regression", "best_r2")):
        curves = {method: [] for method in methods}
        for method in methods:
            dataset_curves = []
            for dataset in DATASETS:
                task_of = ("regression" if dataset in REGRESSION_DATASETS
                           else "classification")
                if task_of != task:
                    continue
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
                        all_values.extend(np.nanmean(np.vstack(other_curves), axis=0))
                all_values = np.asarray(all_values, dtype=float)
                lo = float(np.nanmin(all_values))
                hi = float(np.nanmax(all_values))
                if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
                    continue
                dataset_curves.append((values - lo) / (hi - lo))
            curves[method] = (np.nanmean(np.vstack(dataset_curves), axis=0)
                              if dataset_curves else np.full(100, np.nan))
        per_task[task] = curves
    n_cls = sum(1 for name in DATASETS if name not in REGRESSION_DATASETS)
    n_reg = sum(1 for name in DATASETS if name in REGRESSION_DATASETS)
    x = np.arange(0, 100)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method in methods:
        values = (per_task["classification"][method] * n_cls
                  + per_task["regression"][method] * n_reg) / (n_cls + n_reg)
        ax.plot(x, _smooth(values), label=labels.get(method, method),
                color=COLORS.get(method), marker=MARKERS.get(method),
                markersize=4, linewidth=1.6, markevery=10)
    ax.set_xlim(0, 99)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of Evaluated Configurations", fontweight="bold")
    ax.set_ylabel("Normalized Best-so-far Validation Performance",
                  fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paper_cd(ranks, output: Path):
    """Single-panel test-rank CD (AC omitted, classification-only)."""
    _paper_style()
    methods = [name for name in ranks["classification"]["mean_rank"]
               if name != "AC"]
    overall = {}
    for method in methods:
        total = 0.0
        weight = 0
        for task in ("classification", "regression"):
            value = ranks[task]["mean_rank"].get(method, np.nan)
            n = ranks[task]["n_datasets"].get(method, 0)
            if np.isfinite(value) and n:
                total += float(value) * n
                weight += n
        overall[method] = total / weight if weight else np.nan
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _cd_plot(ax, overall, len(DATASETS), "Average Test Rank")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=EXPERIENCE / "results" /
                        "kamg_cash_v8_30ds_3seeds_b100" / "figures_report")
    parser.add_argument("--budget", type=int, default=100)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = collect(args.budget)
    curves = average_rank_curves(data, args.budget)
    ranks = load_test_ranks()
    order, overall = _overall_order(ranks)
    labels = {method: f"{method} ({overall[method]:.2f})" for method in order}
    plot_rank_curves(curves, args.output_dir / "fig_avg_validation_rank_vs_budget.png",
                     order, labels)
    plot_combined_rank_curve(
        curves, args.output_dir / "fig_avg_validation_rank_vs_budget_combined.png",
        order, labels)
    performance = average_performance_curves(data, args.budget)
    plot_performance_curves(
        performance, args.output_dir / "fig_avg_validation_performance_vs_budget.png",
        order, labels)
    test_metrics = load_test_metrics()
    plot_test_performance_bars(
        test_metrics, ranks, args.output_dir / "fig_final_test_performance_bars.png")
    plot_final_rank_bars(ranks, args.output_dir / "fig_final_rank_bars.png")
    plot_cd(ranks, args.output_dir / "fig_cd_nemenyi.png")
    plot_paper_rank_curve(
        curves, args.output_dir / "fig_paper_style_avg_validation_rank.png",
        order, labels)
    plot_paper_performance_curve(
        data, args.output_dir / "fig_paper_style_avg_validation_performance.png",
        order, labels)
    plot_paper_cd(ranks, args.output_dir / "fig_paper_style_cd_nemenyi.png")
    pd.DataFrame([
        {"task": task, "method": method,
         "mean_rank": value,
         "n_datasets": ranks[task]["n_datasets"].get(method, 0)}
        for task in ("classification", "regression")
        for method, value in ranks[task]["mean_rank"].items()
    ]).to_csv(args.output_dir / "final_ranks.csv", index=False)
    print("figures:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
