#!/usr/bin/env python
"""把多 seed 基线结果汇总成 ``均值 ± 标准差`` 表格。

输入是 ``aggregate_results.py`` 生成的 ``results/<experiment>/aggregate/per_run.csv``，
输出到 ``results/<experiment>/aggregate_3seed/``：

- ``per_dataset_mean_pm_std.csv``：每方法每数据集的 metric / score / 耗时统计；
- ``per_run_selected.csv``：三个 seed 的逐次原始值；
- ``timing_mean_pm_std.csv``：耗时汇总；
- ``table_classification.md`` / ``table_regression.md``：论文用表；
- ``summary_mean_pm_std.md`` / ``.csv``：方法级汇总。

误差口径：同一方法、同一数据集在多个 seed 上的样本标准差（ddof=1）。
分类主指标为 Accuracy，回归主指标为 R²；统一 ``score`` 仅用于数据集内排名。
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

METHOD_ORDER = ["RS", "BO", "AC", "AMG", "LLM-CASH", "QG-CASH-V2", "KAMG-CASH"]
TASK_METRIC = {"classification": "accuracy", "regression": "r2"}
TASK_METRIC_LABEL = {"classification": "Accuracy", "regression": "R²"}
TASK_LABEL = {"classification": "分类", "regression": "回归"}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def _fmt_pm(mean: Any, std: Any, digits: int = 4) -> str:
    if mean is None or (isinstance(mean, float) and not math.isfinite(mean)):
        return "-"
    if std is None or (isinstance(std, float) and not math.isfinite(std)):
        return _fmt(mean, digits)
    return f"{float(mean):.{digits}f} ± {float(std):.{digits}f}"


def _std(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def load_catalog(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return dict((yaml.safe_load(handle) or {}).get("datasets") or {})


def build_per_dataset(per_run: pd.DataFrame, catalog: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    frame = per_run.copy()
    frame["entity"] = frame["entity"].astype(str)
    frame["dataset"] = frame["dataset"].astype(str)
    frame["task_type"] = frame.apply(
        lambda row: str(row["task_type"]) if pd.notna(row.get("task_type"))
        else str(catalog.get(row["dataset"], {}).get("task_type") or "unknown"),
        axis=1,
    )
    if catalog:
        frame = frame[frame["dataset"].isin(catalog)]

    rows: List[Dict[str, Any]] = []
    for (task_type, dataset, method), group in frame.groupby(
        ["task_type", "dataset", "entity"], dropna=False, sort=False,
    ):
        metric = TASK_METRIC.get(task_type)
        if not metric:
            continue
        metric_values = pd.to_numeric(group.get(metric), errors="coerce").dropna()
        if metric_values.empty:
            continue
        score_values = pd.to_numeric(group.get("score"), errors="coerce").dropna()
        elapsed_values = pd.to_numeric(group.get("elapsed_seconds"), errors="coerce").dropna()
        seeds = sorted(int(s) for s in group["seed"].dropna().unique())
        seed_pairs = []
        for _, row in group.sort_values("seed").iterrows():
            value = pd.to_numeric(pd.Series([row.get(metric)]), errors="coerce").iloc[0]
            if pd.notna(value):
                seed_pairs.append(f"seed{int(row['seed'])}={float(value):.6f}")
        rows.append({
            "task_type": task_type,
            "dataset": dataset,
            "n_rows": int(catalog.get(dataset, {}).get("n_rows") or 0),
            "method": method,
            "metric_name": TASK_METRIC_LABEL.get(task_type, metric),
            "n_seeds": int(metric_values.size),
            "seeds": ",".join(str(s) for s in seeds),
            "metric_mean": float(metric_values.mean()),
            "metric_std": _std(metric_values.tolist()),
            "metric_median": float(metric_values.median()),
            "metric_min": float(metric_values.min()),
            "metric_max": float(metric_values.max()),
            "score_mean": float(score_values.mean()) if not score_values.empty else np.nan,
            "score_std": _std(score_values.tolist()) if not score_values.empty else np.nan,
            "elapsed_seconds_mean": float(elapsed_values.mean()) if not elapsed_values.empty else np.nan,
            "elapsed_seconds_std": _std(elapsed_values.tolist()) if not elapsed_values.empty else np.nan,
            "seed_values": "; ".join(seed_pairs),
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    # 数据集内按主指标均值排名，越高越好；并列取平均名次。
    result["rank"] = (
        result.groupby(["task_type", "dataset"])["metric_mean"]
        .rank(ascending=False, method="average")
    )
    # “严格第一”只统计没有并列的 rank=1；并列第一不计入。
    tie_count = result.groupby(["task_type", "dataset"])["rank"].transform(
        lambda values: int((values == 1).sum())
    )
    result["is_strict_win"] = (result["rank"] == 1) & (tie_count == 1)
    return result.sort_values(["task_type", "n_rows", "dataset", "method"]).reset_index(drop=True)


def write_markdown_table(
    path: Path,
    *,
    task_type: str,
    per_dataset: pd.DataFrame,
    experiment: str,
) -> None:
    sub = per_dataset[per_dataset["task_type"] == task_type].copy()
    if sub.empty:
        path.write_text(f"# {TASK_LABEL[task_type]}结果\n\n_无数据_\n", encoding="utf-8")
        return

    methods = [m for m in METHOD_ORDER if m in set(sub["method"])]
    n_rows_by_dataset = (
        sub[["dataset", "n_rows"]].drop_duplicates("dataset")
        .set_index("dataset")["n_rows"].to_dict()
    )
    datasets = (
        sub[["dataset", "n_rows"]].drop_duplicates()
        .sort_values(["n_rows", "dataset"], ascending=[False, True])["dataset"]
        .tolist()
    )
    n_seeds = int(sub["n_seeds"].max()) if not sub.empty else 0
    by_key = {(row["dataset"], row["method"]): row for _, row in sub.iterrows()}
    ranks_by_dataset = {
        dataset: sorted(
            {float(row["rank"]) for (name, _m), row in by_key.items() if name == dataset}
        )
        for dataset in datasets
    }

    lines = [
        f"# {TASK_LABEL[task_type]}：{TASK_METRIC_LABEL[task_type]}（越高越好，{n_seeds} seeds）\n",
        f"- 实验：`{experiment}`",
        f"- 单元格：**均值 ± 标准差**（同一方法同一数据集在 {n_seeds} 个 seed 上的样本标准差，ddof=1）",
        f"- 粗体：该数据集均值最优；下划线：次优；并列最优全部加粗。",
        "",
        "| 数据集 | 行数 | " + " | ".join(methods) + " |",
        "| --- | ---: | " + " | ".join(["---"] * len(methods)) + " |",
    ]
    for dataset in datasets:
        cells = []
        for method in methods:
            row = by_key.get((dataset, method))
            if row is None:
                cells.append("-")
                continue
            text = _fmt_pm(row["metric_mean"], row["metric_std"], 4)
            rank = float(row["rank"])
            best = ranks_by_dataset[dataset][0] if ranks_by_dataset[dataset] else None
            second = ranks_by_dataset[dataset][1] if len(ranks_by_dataset[dataset]) > 1 else None
            if best is not None and math.isclose(rank, best):
                text = f"**{text}**"
            elif second is not None and math.isclose(rank, second):
                text = f"<u>{text}</u>"
            cells.append(text)
        n_rows = int(n_rows_by_dataset.get(dataset, 0))
        lines.append(f"| {dataset} | {n_rows} | " + " | ".join(cells) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_summary(per_dataset: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for task_type, group in per_dataset.groupby("task_type", sort=False):
        for method, method_group in group.groupby("method", sort=False):
            rows.append({
                "task_type": task_type,
                "method": method,
                "n_datasets": int(method_group["dataset"].nunique()),
                "metric_name": TASK_METRIC_LABEL.get(task_type, TASK_METRIC.get(task_type, "")),
                "metric_mean_across_datasets": float(method_group["metric_mean"].mean()),
                "metric_std_across_datasets": _std(method_group["metric_mean"].tolist()),
                "rank_mean": float(method_group["rank"].mean()),
                "rank_std": _std(method_group["rank"].tolist()),
                "strict_wins": int(method_group["is_strict_win"].sum()),
                "elapsed_minutes_mean": float(method_group["elapsed_seconds_mean"].mean() / 60.0),
                "elapsed_minutes_std": _std((method_group["elapsed_seconds_mean"] / 60.0).tolist()),
            })
    return pd.DataFrame(rows).sort_values(
        ["task_type", "rank_mean", "method"], kind="stable",
    ).reset_index(drop=True)


def write_summary_markdown(
    path: Path,
    *,
    experiment: str,
    summary: pd.DataFrame,
) -> None:
    lines = [
        f"# 3-seed 基线汇总：{experiment}\n",
        "- 误差口径：同一方法同一数据集在 3 个 seed 上的样本标准差（ddof=1）。",
        "- 分类主指标：Accuracy；回归主指标：R²；统一 `score` 仅用于数据集内排名。",
        "- 方法级“主指标均值/名次”是在数据集之间取平均，误差为数据集间标准差，"
        "不是 seed 间标准差。",
        "- AC 只支持分类，回归行不参与比较。",
        "",
    ]
    for task_type in ["classification", "regression"]:
        sub = summary[summary["task_type"] == task_type]
        if sub.empty:
            continue
        lines.extend([
            f"## {TASK_LABEL[task_type]}（{len(sub)} 个方法）\n",
            "| 方法 | 数据集数 | 主指标均值 ± 数据集间std | 平均名次 ± 名次std | 严格第一 | 耗时/数据集(分钟) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['method']} | {int(row['n_datasets'])} | "
                f"{_fmt_pm(row['metric_mean_across_datasets'], row['metric_std_across_datasets'], 4)} | "
                f"{_fmt_pm(row['rank_mean'], row['rank_std'], 2)} | "
                f"{int(row['strict_wins'])} | "
                f"{_fmt_pm(row['elapsed_minutes_mean'], row['elapsed_minutes_std'], 1)} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 3-seed 均值±标准差表格")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--results-dir", default=None,
                        help="默认 <experience>/results/<experiment>")
    parser.add_argument("--catalog", default=None,
                        help="默认 Config/datasets_benchmark_v2.yaml")
    parser.add_argument("--output-dir", default=None,
                        help="默认 <results-dir>/aggregate_3seed")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    root = _project_root()
    results_dir = (
        Path(args.results_dir).expanduser().resolve()
        if args.results_dir
        else (script_dir / "results" / args.experiment).resolve()
    )
    catalog_path = (
        Path(args.catalog).expanduser().resolve()
        if args.catalog
        else (root / "Config" / "datasets_benchmark_v2.yaml").resolve()
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else results_dir / "aggregate_3seed"
    )

    per_run_path = results_dir / "aggregate" / "per_run.csv"
    if not per_run_path.is_file():
        raise FileNotFoundError(
            f"找不到 {per_run_path}；请先运行 aggregate_results.py --kind method "
            f"--experiment {args.experiment}"
        )
    catalog = load_catalog(catalog_path)
    per_run = pd.read_csv(per_run_path)
    per_dataset = build_per_dataset(per_run, catalog)
    if per_dataset.empty:
        raise RuntimeError("per_run.csv 中没有可汇总的 metric 数据")

    output_dir.mkdir(parents=True, exist_ok=True)
    per_dataset.to_csv(output_dir / "per_dataset_mean_pm_std.csv", index=False)

    raw_columns = [
        "task_type", "dataset", "entity", "method", "seed", "score",
        "accuracy", "mse", "rmse", "mae", "r2", "elapsed_seconds",
        "n_trials", "n_success_trials",
    ]
    raw = per_run[[c for c in raw_columns if c in per_run.columns]].copy()
    raw.to_csv(output_dir / "per_run_selected.csv", index=False)

    timing = per_dataset[[
        "task_type", "dataset", "n_rows", "method", "n_seeds",
        "elapsed_seconds_mean", "elapsed_seconds_std",
    ]].copy()
    timing["elapsed_minutes_mean"] = timing["elapsed_seconds_mean"] / 60.0
    timing["elapsed_minutes_std"] = timing["elapsed_seconds_std"] / 60.0
    timing.to_csv(output_dir / "timing_mean_pm_std.csv", index=False)

    summary = build_summary(per_dataset)
    summary.to_csv(output_dir / "summary_mean_pm_std.csv", index=False)
    write_summary_markdown(
        output_dir / "summary_mean_pm_std.md",
        experiment=args.experiment,
        summary=summary,
    )
    for task_type, filename in [
        ("classification", "table_classification.md"),
        ("regression", "table_regression.md"),
    ]:
        write_markdown_table(
            output_dir / filename,
            task_type=task_type,
            per_dataset=per_dataset,
            experiment=args.experiment,
        )

    print(f"输出目录: {output_dir}")
    print(f"数据集-方法统计: {len(per_dataset)} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
