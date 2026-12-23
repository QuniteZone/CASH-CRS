#!/usr/bin/env python
"""把六方法基准、KT-CASH 与 KTG-CASH 的逐数据集结果合并成八方法对照。

输入是各实验 ``aggregate/per_dataset.csv``（列含 dataset / task_type /
entity / score / accuracy / r2 / elapsed_seconds）。输出统一写到
``experiences/6.KTG_CASH_Results/analysis/``：

- ``per_dataset_8methods.csv``：逐数据集 × 方法的长表；
- ``ranks_8methods.csv``：每个数据集内的名次（分类按 accuracy 降序，
  回归按 R² 降序；并列取平均名次）；
- ``summary_8methods.csv``：分任务的平均名次、严格第一名次数；
- ``pairwise_wilcoxon_8methods.csv``：KTG-CASH 对其余方法的配对检验
  （任务内、数据集为独立单位，Holm 校正）；
- ``tables_8methods.md``：可直接粘贴进报告的 Markdown 表。

口径说明
--------
* 名次只在**同一口径**的方法之间计算：五种固定方法（100 次预算）、
  CASH-CRS(全量)、KT-CASH(全量)、KTG-CASH（均 50 次预算）。
  旧 CASH-CRS / 旧 KT-CASH 只作为参考列，不参与名次。
* 分类与回归分别排名，不跨任务平均原始指标。
* AC 只跑分类，回归名次里按缺失处理。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = Path(__file__).resolve().parent

# 参与主排名的八方法 → (per_dataset.csv 路径, 该文件里的 entity 名)
DEFAULT_SOURCES = {
    "RS": ("experiences/4.Baseline_Comparison_Results/results/"
           "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv", "RS"),
    "BO": ("experiences/4.Baseline_Comparison_Results/results/"
           "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv", "BO"),
    "AC": ("experiences/4.Baseline_Comparison_Results/results/"
           "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv", "AC"),
    "AMG": ("experiences/4.Baseline_Comparison_Results/results/"
            "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv", "AMG"),
    "LLM-CASH": ("experiences/4.Baseline_Comparison_Results/results/"
                 "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv",
                 "LLM-CASH"),
    # 按用户要求，CASH-CRS 与 KT-CASH 直接沿用 6 方法文档中的既有结果，
    # 不做 100% 元特征口径复跑（口径差异在报告里显式声明）。
    # v2 文档的 CASH-CRS 主列是“新配方”（fusion_final = 当前 default），
    # 逐数据集结果在 cash_crs_tuning/new_recipe_vs_baselines.csv。
    "CASH-CRS": ("experiences/4.Baseline_Comparison_Results/cash_crs_tuning/"
                 "new_recipe_vs_baselines.csv", "CASH-CRS"),
    "KT-CASH": ("experiences/5.KT_CASH_Results/results/aggregate/"
                "per_dataset.csv", "KT-CASH"),
    "KTG-CASH": ("experiences/6.KTG_CASH_Results/results/ktg_cash_35ds/aggregate/"
                 "per_dataset.csv", "KTG-CASH"),
}

REFERENCE_SOURCES = {
    "CASH-CRS(旧)": ("experiences/4.Baseline_Comparison_Results/results/"
                     "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv",
                     "CASH-CRS"),
    "KT-CASH(旧)": ("experiences/5.KT_CASH_Results/results/aggregate/"
                    "per_dataset.csv", "KT-CASH"),
}

METRIC_COLUMNS = ["score", "accuracy", "mse", "rmse", "mae", "r2",
                  "elapsed_seconds", "n_trials", "n_success_trials"]


def load_sources(root: Path, sources: Mapping[str, tuple[str, str]],
                 *, label: str) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for display, (rel_path, entity) in sources.items():
        path = root / rel_path
        if not path.is_file():
            raise FileNotFoundError(f"{label}: 缺少 {display} 的结果 {path}")
        table = pd.read_csv(path)
        if "new_score" in table.columns:
            # new_recipe_vs_baselines.csv：accuracy% 为百分数，r2 已是小数。
            table = table.rename(columns={"task": "task_type"})
            table["accuracy"] = table["accuracy%"] / 100.0
        else:
            table = table[table["entity"].astype(str) == entity].copy()
        if table.empty:
            raise ValueError(f"{label}: {path} 里没有 entity={entity!r}")
        rows = table[["dataset", "task_type"]].copy()
        rows["method"] = display
        for column in METRIC_COLUMNS:
            rows[column] = table[column].to_numpy() if column in table else np.nan
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def win_metric(frame: pd.DataFrame) -> pd.Series:
    """分类用 accuracy（越大越好），回归用 R²（越大越好）。"""
    classification = frame["task_type"] == "classification"
    return np.where(classification, frame["accuracy"], frame["r2"])


def add_ranks(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["metric"] = win_metric(frame)
    ranks = []
    for _, group in frame.groupby("dataset"):
        values = group["metric"].astype(float)
        # 缺失（AC 不跑回归）不参与排名。
        order = (-values).rank(method="average", na_option="keep")
        ranks.append(order)
    frame["rank"] = pd.concat(ranks).sort_index()
    return frame


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, task), group in frame.groupby(["method", "task_type"]):
        valid = group.dropna(subset=["metric"])
        rows.append({
            "method": method,
            "task_type": task,
            "n_datasets": len(valid),
            "mean_rank": valid["rank"].mean(),
            "strict_wins": int((valid["rank"] == 1.0).sum()),
            "mean_elapsed_seconds": valid["elapsed_seconds"].mean(),
        })
    summary = pd.DataFrame(rows)
    # 与 v2 六方法文档一致：总体名次 = 分类与回归名次的算术平均
    # （AC 只有分类，总体即分类名次）。
    overall = (summary.groupby("method")["mean_rank"].mean()
               .rename("mean_rank_overall").reset_index())
    return summary.merge(overall, on="method", how="left")


def holm(pvalues: Sequence[float]) -> List[float]:
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    for position, index in enumerate(order):
        candidate = min(1.0, values[index] * (total - position))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def pairwise(frame: pd.DataFrame, reference: str) -> pd.DataFrame:
    from scipy.stats import wilcoxon

    rows = []
    for task in ("classification", "regression"):
        subset = frame[frame["task_type"] == task]
        pivot = subset.pivot_table(index="dataset", columns="method",
                                   values="metric", aggfunc="first")
        if reference not in pivot:
            continue
        for other in pivot.columns:
            if other == reference:
                continue
            paired = pivot[[reference, other]].dropna()
            if len(paired) < 5:
                continue
            delta = paired[reference] - paired[other]
            if np.allclose(delta, 0):
                statistic, pvalue = np.nan, 1.0
            else:
                statistic, pvalue = wilcoxon(paired[reference], paired[other])
            rows.append({
                "task_type": task, "a": reference, "b": other,
                "n_pairs": len(paired), "a_wins": int((delta > 0).sum()),
                "b_wins": int((delta < 0).sum()),
                "ties": int(np.isclose(delta, 0).sum()),
                "statistic": statistic, "p_value": pvalue,
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_holm"] = holm(result["p_value"].tolist())
    return result


def _fmt(value: float, digits: int = 4) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}"


def markdown_tables(frame: pd.DataFrame, summary: pd.DataFrame,
                    tests: pd.DataFrame) -> str:
    lines = ["# 八方法逐数据集指标（自动生成）", ""]
    for task, title, column, digits in (
            ("classification", "分类（准确率 / %）", "accuracy", 2),
            ("regression", "回归（R²）", "r2", 4)):
        subset = frame[frame["task_type"] == task]
        pivot = subset.pivot_table(index="dataset", columns="method",
                                   values=column, aggfunc="first")
        ranks = subset.pivot_table(index="dataset", columns="method",
                                   values="rank", aggfunc="first")
        methods = [m for m in DEFAULT_SOURCES if m in pivot.columns]
        pivot = pivot.reindex(columns=methods)
        ranks = ranks.reindex(columns=methods)
        if task == "classification":
            pivot = pivot * 100.0
        lines.append(f"## {title}")
        lines.append("")
        header = "| 数据集 | " + " | ".join(methods) + " |"
        lines.append(header)
        lines.append("| --- | " + " | ".join("---" for _ in methods) + " |")
        for dataset in pivot.index:
            cells = []
            for method in methods:
                value = pivot.at[dataset, method]
                rank = ranks.at[dataset, method]
                text = _fmt(value, digits)
                if pd.notna(rank) and rank == 1.0:
                    text = f"**{text}**"
                elif pd.notna(rank) and rank == 2.0:
                    text = f"<u>{text}</u>"
                cells.append(text)
            lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## 汇总（名次越小越好）")
    lines.append("")
    lines.append("| 方法 | 分类平均名次 | 回归平均名次 | 总体平均名次 | 分类第一 | 回归第一 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    order = (summary.drop_duplicates("method")
             .sort_values("mean_rank_overall"))
    for _, row in order.iterrows():
        method = row["method"]
        cls = summary[(summary["method"] == method)
                      & (summary["task_type"] == "classification")]
        reg = summary[(summary["method"] == method)
                      & (summary["task_type"] == "regression")]
        lines.append(
            f"| {method} | {_fmt(cls['mean_rank'].iloc[0] if len(cls) else np.nan, 2)} "
            f"| {_fmt(reg['mean_rank'].iloc[0] if len(reg) else np.nan, 2)} "
            f"| {_fmt(row['mean_rank_overall'], 2)} "
            f"| {int(cls['strict_wins'].iloc[0]) if len(cls) else 0} "
            f"| {int(reg['strict_wins'].iloc[0]) if len(reg) else 0} |")
    lines.append("")

    if not tests.empty:
        lines.append("## 配对检验（KTG-CASH 为参照，Holm 校正）")
        lines.append("")
        lines.append("| 任务 | 对比 | 配对数 | 胜/负/平 | p | p(Holm) |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for _, row in tests.iterrows():
            lines.append(
                f"| {row['task_type']} | {row['a']} vs {row['b']} "
                f"| {int(row['n_pairs'])} "
                f"| {int(row['a_wins'])}/{int(row['b_wins'])}/{int(row['ties'])} "
                f"| {row['p_value']:.4g} | {row['p_holm']:.4g} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--include-reference", action="store_true",
                        help="同时输出旧 CASH-CRS / 旧 KT-CASH 参考列")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    frame = load_sources(root, DEFAULT_SOURCES, label="主对照")
    frame = add_ranks(frame)
    summary = summarize(frame)
    tests = pairwise(frame, "KTG-CASH")

    frame.to_csv(out / "per_dataset_8methods.csv", index=False)
    frame[["dataset", "task_type", "method", "metric", "rank"]].to_csv(
        out / "ranks_8methods.csv", index=False)
    summary.to_csv(out / "summary_8methods.csv", index=False)
    tests.to_csv(out / "pairwise_wilcoxon_8methods.csv", index=False)
    (out / "tables_8methods.md").write_text(
        markdown_tables(frame, summary, tests), encoding="utf-8")

    if args.include_reference:
        reference = load_sources(root, REFERENCE_SOURCES, label="参考口径")
        reference.to_csv(out / "per_dataset_reference.csv", index=False)

    print(summary.sort_values("mean_rank_overall").to_string(index=False))
    if not tests.empty:
        print(tests[["task_type", "b", "n_pairs", "a_wins", "b_wins",
                     "p_value", "p_holm"]].to_string(index=False))
    print(f"输出目录: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
