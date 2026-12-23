#!/usr/bin/env python
"""Paired comparison of the completed qwen4 b100 baselines with V11/V10/V9.

Baselines experiment: paper_30ds_3seeds_b100_qwen4_baselines
References: paper_30ds_3seeds_b100_qwen4_v11 / v10 / v9
Runs are paired on (dataset, seed) with successful final rows only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

EXP_ROOT = Path(__file__).resolve().parent
RESULTS = EXP_ROOT / "results"
BASELINE = "paper_30ds_3seeds_b100_qwen4_baselines"
REFS = [
    ("V11", "paper_30ds_3seeds_b100_qwen4_v11"),
    ("V10", "paper_30ds_3seeds_b100_qwen4_v10"),
    ("V9", "paper_30ds_3seeds_b100_qwen4_v9"),
]
METHOD_ORDER = ["AMG", "LLM-CASH", "LB-MCTS", "RS", "BO", "AC"]
METHOD_KEYS = {"AMG": "AMG", "LLM-CASH": "LLM-CASH", "LB-MCTS": "LB-MCTS",
               "RS": "RS", "BO": "BO", "AC": "AC"}


def load(exp: str) -> pd.DataFrame:
    p = RESULTS / exp / "aggregate" / "per_run.csv"
    if not p.is_file():
        raise SystemExit(f"missing {p}")
    df = pd.read_csv(p)
    df["method_label"] = df["method_label"].astype(str)
    # Normalize entities from reference experiments to readable labels.
    if exp.endswith("v11"):
        df["method_label"] = "V11"
    elif exp.endswith("v10"):
        df["method_label"] = "V10"
    elif exp.endswith("v9"):
        df["method_label"] = "V9"
    return df


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, bool):
                cells.append(str(v))
            elif isinstance(v, float):
                cells.append(format(v, ".6g"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default=str(EXP_ROOT / "baselines_vs_v11_v10_v9_comparison.md"))
    args = ap.parse_args()
    base = load(BASELINE)
    # Baselines per_run uses method_label = AMG / LLM-CASH / LB-MCTS / RS / BO / AC.
    base_label = base["method_label"].map(lambda x: "LLM-CASH" if x in ("LLMCASH", "LLM-CASH") else x)
    base = base.assign(method_label=base_label)
    refs = {label: load(exp) for label, exp in REFS}

    rows = []
    ds_rows = []
    for metric_method in METHOD_ORDER:
        b_all = base[base["method_label"] == metric_method]
        if b_all.empty:
            continue
        for ref_label, ref_all in refs.items():
            merged = b_all.merge(
                ref_all[["dataset", "seed", "task_type", "accuracy", "r2", "score", "validation_score"]],
                on=["dataset", "seed"], suffixes=("_b", "_r"))
            if merged.empty:
                continue
            merged["task_type"] = merged["task_type_b"]
            merged["metric_b"] = merged["accuracy_b"].where(merged["task_type"] == "classification", merged["r2_b"])
            merged["metric_r"] = merged["accuracy_r"].where(merged["task_type"] == "classification", merged["r2_r"])
            merged["metric_delta"] = merged["metric_b"] - merged["metric_r"]
            merged["loss_rel_pct"] = (merged["score_r"] - merged["score_b"]) / merged["score_r"].abs().replace(0, pd.NA) * 100
            for task in ("classification", "regression"):
                sub = merged[merged["task_type"] == task]
                if sub.empty:
                    continue
                # dataset-level averages across paired seeds
                ds = sub.groupby("dataset").agg(
                    metric_b=("metric_b", "mean"),
                    metric_r=("metric_r", "mean"),
                    loss_b=("score_b", "mean"),
                    loss_r=("score_r", "mean"),
                    loss_rel=("loss_rel_pct", "mean"),
                ).reset_index()
                ds["delta"] = ds["metric_b"] - ds["metric_r"]
                wins = int((ds["delta"] > 1e-12).sum())
                losses = int((ds["delta"] < -1e-12).sum())
                ties = int(len(ds) - wins - losses)
                vals = ds["delta"].dropna()
                try:
                    pval = float(stats.wilcoxon(vals, alternative="two-sided").pvalue) if len(vals) >= 5 else float("nan")
                except Exception:
                    pval = float("nan")
                rows.append({
                    "baseline_method": metric_method,
                    "reference": ref_label,
                    "task": task,
                    "n_runs": len(sub),
                    "n_datasets": len(ds),
                    "baseline_metric_mean": float(sub["metric_b"].mean()),
                    "reference_metric_mean": float(sub["metric_r"].mean()),
                    "delta_metric": float(sub["metric_delta"].mean()),
                    "dataset_wins": wins,
                    "dataset_ties": ties,
                    "dataset_losses": losses,
                    "rel_loss_improvement_pct_mean": float(sub["loss_rel_pct"].mean()),
                    "rel_loss_improvement_pct_median": float(sub["loss_rel_pct"].median()),
                    "wilcoxon_p": pval,
                })
                for _, r in ds.iterrows():
                    ds_rows.append({
                        "baseline_method": metric_method,
                        "reference": ref_label,
                        "task": task,
                        "dataset": r["dataset"],
                        "n_pairs": int((sub["dataset"] == r["dataset"]).sum()),
                        "baseline_metric": float(r["metric_b"]),
                        "reference_metric": float(r["metric_r"]),
                        "delta": float(r["delta"]),
                        "baseline_loss": float(r["loss_b"]),
                        "reference_loss": float(r["loss_r"]),
                        "rel_loss_improvement_pct": float(r["loss_rel"]),
                    })

    summary = pd.DataFrame(rows)
    detail = pd.DataFrame(ds_rows)
    summary_path = EXP_ROOT / "paired_baselines_vs_refs_summary.csv"
    detail_path = EXP_ROOT / "paired_baselines_vs_refs_per_dataset.csv"
    summary.to_csv(summary_path, index=False)
    detail.to_csv(detail_path, index=False)

    lines = ["# Qwen4 B100 基线实验 vs V11/V10/V9 配对对比\n",
             f"- 基线实验：`{BASELINE}`（含复制来的 RS/BO/AC 旧 100 轮成功结果）",
             "- 配对方式：同一 dataset + seed 的成功 run 内连接；baseline 与 reference 均只取共同存在的格。",
             "- 指标：分类用 Accuracy（越高越好），回归用 R²（越高越好）；`Δ = baseline - reference`；`数据集胜/平/负`按数据集 3-seed（或共同 seed）均值与 reference 比较。",
             "- `rel_loss_improvement_pct`：`(reference_score - baseline_score) / |reference_score| * 100`，正值表示 baseline loss 更低（更好）。\n"]

    for task in ("classification", "regression"):
        sub = summary[summary["task"] == task].copy()
        if sub.empty:
            continue
        disp = pd.DataFrame({
            "baseline_method": sub["baseline_method"],
            "reference": sub["reference"],
            "n_runs": sub["n_runs"],
            "n_datasets": sub["n_datasets"],
            "baseline_metric": sub["baseline_metric_mean"],
            "reference_metric": sub["reference_metric_mean"],
            "delta": sub["delta_metric"],
            "胜/平/负": sub.apply(lambda r: f"{int(r['dataset_wins'])}/{int(r['dataset_ties'])}/{int(r['dataset_losses'])}", axis=1),
            "rel_loss_pct_mean": sub["rel_loss_improvement_pct_mean"],
            "wilcoxon_p": sub["wilcoxon_p"],
        })
        lines.append(f"## {task} 配对汇总\n")
        lines.append(_md_table(disp))
        lines.append("")

    lines.append("## 备注\n")
    lines.append("- 参考 V11/V10/V9 均为完整 90 runs（30 数据集 × 3 seeds）。")
    lines.append("- 基线中 RS 90、BO 88、AC 38 成功 run 来自复制；AC 缺 52 格、BO 缺 2 格，因此 AC/BO 配对时会自动只取共同格。")
    lines.append("- AMG 80 成功 +10 超时；LLM-CASH 88 成功 +2 超时；LB-MCTS 87 成功 +3 失败。")
    lines.append("- 回归 mean loss 受 `houses_537` 量级（约 2e9）主导，排名和配对胜负/中位数比 mean loss 更稳健。")
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print("\nwrote", args.out_md)
    print("wrote", summary_path)
    print("wrote", detail_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
