#!/usr/bin/env python
"""Paired comparison of V10 full run vs V9 baseline (after aggregate_results)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from scipy import stats

EXP_ROOT = Path(__file__).resolve().parent
RESULTS = EXP_ROOT / "results"



def _md_table(df: pd.DataFrame, floatfmt: str = ".6g") -> str:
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
                cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load(exp: str) -> pd.DataFrame:
    p = RESULTS / exp / "aggregate" / "per_run.csv"
    if not p.is_file():
        raise SystemExit(f"missing {p}; run aggregate_results.py first")
    df = pd.read_csv(p)
    # normalize method label ambiguity
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="paper_30ds_3seeds_b100_qwen4_v9")
    ap.add_argument("--v10", default="paper_30ds_3seeds_b100_qwen4_v10")
    ap.add_argument("--out", default=str(EXP_ROOT / "v10_vs_v9_comparison.md"))
    args = ap.parse_args()
    base = load(args.baseline)
    new = load(args.v10)
    keys = ["dataset", "seed"]
    merged = base.merge(new, on=keys, suffixes=("_base", "_v10"))
    print(f"paired runs: {len(merged)} / baseline={len(base)} v10={len(new)}")
    if len(merged) == 0:
        return 1
    for col in ("score", "validation_score", "accuracy", "r2", "mse", "elapsed_seconds"):
        merged[col + "_base"] = pd.to_numeric(merged.get(col + "_base"), errors="coerce")
        merged[col + "_v10"] = pd.to_numeric(merged.get(col + "_v10"), errors="coerce")
    merged["task_type"] = merged["task_type_base"].fillna(merged.get("task_type_v10"))
    merged["rel_loss"] = (merged["score_base"] - merged["score_v10"]) / merged["score_base"] * 100
    merged["rel_val"] = (merged["validation_score_base"] - merged["validation_score_v10"]) / merged["validation_score_base"] * 100
    merged["d_acc"] = merged["accuracy_v10"] - merged["accuracy_base"]
    merged["d_r2"] = merged["r2_v10"] - merged["r2_base"]

    lines = []
    new_label = Path(args.v10).name
    base_label = Path(args.baseline).name
    lines.append(f"# {new_label} vs {base_label}：配对对比报告\n")
    lines.append(f"- 基线：`{args.baseline}`；新方法：`{args.v10}`")
    lines.append(f"- 配对成功 runs：{len(merged)} / {len(base)} / {len(new)}\n")

    # per-run aggregate stats by task
    summary_rows = []
    for task in ("classification", "regression", "all"):
        df = merged if task == "all" else merged[merged["task_type"] == task]
        if df.empty:
            continue
        if task == "classification":
            primary_base = df["accuracy_base"].mean(); primary_v10 = df["accuracy_v10"].mean()
            metric_name = "accuracy"
        elif task == "regression":
            primary_base = df["r2_base"].mean(); primary_v10 = df["r2_v10"].mean()
            metric_name = "R²"
        else:
            primary_base = primary_v10 = float("nan"); metric_name = "-"
        row = {
            "task": task,
            "n_runs": len(df),
            "metric": metric_name,
            "base_metric": primary_base,
            "v10_metric": primary_v10,
            "base_score": df["score_base"].mean(),
            "v10_score": df["score_v10"].mean(),
            "rel_loss_mean_pct": df["rel_loss"].mean(),
            "rel_loss_median_pct": df["rel_loss"].median(),
            "rel_val_mean_pct": df["rel_val"].mean(),
            "rel_val_median_pct": df["rel_val"].median(),
            "runs_better_loss": int((df["rel_loss"] > 1e-9).sum()),
            "runs_worse_loss": int((df["rel_loss"] < -1e-9).sum()),
            "runs_tie_loss": int((df["rel_loss"].abs() <= 1e-9).sum()),
        }
        summary_rows.append(row)
    sdf = pd.DataFrame(summary_rows)
    sdf = sdf.rename(columns={
        "base_metric": "baseline_metric",
        "v10_metric": "new_method_metric",
        "base_score": "baseline_loss",
        "v10_score": "new_method_loss",
    })
    lines.append("## 1. 汇总指标（按 run 平均）\n")
    lines.append(_md_table(sdf))
    lines.append("")

    # per-dataset averaged comparison + wilcoxon/t-test at dataset level
    ds_rows = []
    for (task, ds), g in merged.groupby(["task_type", "dataset"]):
        if task == "classification":
            pb = g["accuracy_base"].mean(); pn = g["accuracy_v10"].mean(); delta = pn - pb
            metric = "accuracy"
            better = delta > 1e-12; worse = delta < -1e-12
        else:
            pb = g["r2_base"].mean(); pn = g["r2_v10"].mean(); delta = pn - pb
            metric = "r2"
            better = delta > 1e-12; worse = delta < -1e-12
        ds_rows.append({
            "task": task, "dataset": ds, "metric": metric,
            "base_val": pb, "v10_val": pn, "delta": delta,
            "base_test_loss": g["score_base"].mean(), "v10_test_loss": g["score_v10"].mean(),
            "rel_test_loss_pct": g["rel_loss"].mean(),
            "base_val_loss": g["validation_score_base"].mean(), "v10_val_loss": g["validation_score_v10"].mean(),
            "rel_val_loss_pct": g["rel_val"].mean(),
            "better": bool(better), "worse": bool(worse),
            "base_elapsed_s": g["elapsed_seconds_base"].mean(), "v10_elapsed_s": g["elapsed_seconds_v10"].mean(),
        })
    ddf = pd.DataFrame(ds_rows).sort_values(["task", "dataset"])
    ddf_disp = ddf.rename(columns={
        "base_val": "baseline_val",
        "v10_val": "new_method_val",
        "base_test_loss": "baseline_test_loss",
        "v10_test_loss": "new_method_test_loss",
        "base_val_loss": "baseline_validation_loss",
        "v10_val_loss": "new_method_validation_loss",
        "base_elapsed_s": "baseline_elapsed_s",
        "v10_elapsed_s": "new_method_elapsed_s",
        "better": "new_better",
        "worse": "new_worse",
    })
    lines.append("## 2. 逐数据集（3 seeds 平均）\n")
    lines.append(_md_table(ddf_disp))
    lines.append("")

    lines.append("## 3. 数据集级别胜负与统计检验\n")
    for task in ("classification", "regression"):
        df = ddf[ddf["task"] == task]
        if df.empty:
            continue
        wins = int(df["better"].sum()); losses = int(df["worse"].sum()); ties = len(df) - wins - losses
        diffs = df["delta"].to_numpy()
        try:
            w = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            wp = float(w.pvalue)
        except Exception:
            wp = float("nan")
        try:
            t = stats.ttest_rel(df["v10_val"].to_numpy(), df["base_val"].to_numpy())
            tp = float(t.pvalue)
        except Exception:
            tp = float("nan")
        lines.append(f"- **{task}**（{len(df)} 数据集）：按 3-seed 平均主指标，新方法更好 **{wins}** / 更差 **{losses}** / 持平 **{ties}**；"
                     f"Wilcoxon signed-rank p={wp:.4g}；paired t-test p={tp:.4g}；"
                     f"平均 Δ(主指标)={diffs.mean():.6g}，中位 Δ={pd.Series(diffs).median():.6g}；"
                     f"平均相对测试 loss 变化={df['rel_test_loss_pct'].mean():.3f}%，平均相对验证 loss 变化={df['rel_val_loss_pct'].mean():.3f}%")
    lines.append("")

    # run-level paired tests on relative loss
    lines.append("## 4. run 级配对检验（相对 loss 改善%）\n")
    for task in ("classification", "regression"):
        df = merged[merged["task_type"] == task]
        if df.empty:
            continue
        vals = df["rel_loss"].dropna().to_numpy()
        try:
            wp = float(stats.wilcoxon(vals, alternative="two-sided").pvalue)
        except Exception:
            wp = float("nan")
        try:
            tp = float(stats.ttest_1samp(vals, 0.0).pvalue)
        except Exception:
            tp = float("nan")
        lines.append(f"- **{task}**（{len(vals)} runs）：相对 loss 改善 mean={vals.mean():.3f}% median={pd.Series(vals).median():.3f}%；"
                     f"Wilcoxon p={wp:.4g}；one-sample t p={tp:.4g}")
    lines.append("")

    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
