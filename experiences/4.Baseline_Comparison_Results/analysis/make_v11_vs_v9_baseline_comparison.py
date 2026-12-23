#!/usr/bin/env python
"""Build baseline comparison tables and figures for CASH-CRS-KAMG (read-only aggregates)."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import wilcoxon
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiences/4.Baseline_Comparison_Results/results"
OUT_FIG = ROOT / "文档资料/图/CASH-CRS-KAMG_实验对比"
OUT_CSV = ROOT / "experiences/4.Baseline_Comparison_Results/analysis"
OUT_FIG.mkdir(parents=True, exist_ok=True)

OURS = "CASH-CRS-KAMG"
BASE = "CASH-CRS-KAMG-Base"
METHOD_ORDER_CLS = [OURS, BASE, "AMG", "LLM-CASH", "LB-MCTS", "RS", "BO", "AC"]
METHOD_ORDER_REG = [OURS, BASE, "AMG", "LLM-CASH", "LB-MCTS", "RS", "BO"]
EXP_FILES = [
    ("paper_30ds_3seeds_b100_qwen4_v11", "V11"),
    ("paper_30ds_3seeds_b100_qwen4_v9", "V9"),
    ("paper_30ds_3seeds_b100_qwen4_baselines", None),
]

plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_runs() -> pd.DataFrame:
    parts = []
    for exp, label in EXP_FILES:
        df = pd.read_csv(RES / exp / "aggregate/per_run.csv")
        df = df.copy()
        if label is not None:
            df["method_std"] = label
        else:
            df["method_std"] = df["method"].replace({"LLMCASH": "LLM-CASH"})
        df["method_std"] = df["method_std"].replace({"V11": OURS, "V9": BASE})
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    runs = load_runs()
    # per-dataset mean / std
    rows = []
    for (m, task, ds), g in runs.groupby(["method_std", "task_type", "dataset"]):
        metric = "accuracy" if task == "classification" else "r2"
        vals = pd.to_numeric(g[metric], errors="coerce").dropna()
        if len(vals) == 0:
            continue
        rows.append({
            "method": m, "task_type": task, "dataset": ds,
            "n_seeds": int(len(vals)),
            "n_runs": int(len(g)),
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
            "median_elapsed_s": float(pd.to_numeric(g["elapsed_seconds"], errors="coerce").median()),
            "mean_elapsed_s": float(pd.to_numeric(g["elapsed_seconds"], errors="coerce").mean()),
        })
    ds = pd.DataFrame(rows)
    ds["mean_display"] = ds["mean"].round(4)
    ds["rank"] = ds.groupby(["task_type", "dataset"])["mean_display"].rank(ascending=False, method="min")
    ds.to_csv(OUT_CSV / "v11_vs_v9_baselines_per_dataset.csv", index=False)

    # method summary
    summary = []
    for task, order in (("classification", METHOD_ORDER_CLS), ("regression", METHOD_ORDER_REG)):
        sub = ds[ds.task_type == task]
        for m in order:
            g = sub[sub.method == m]
            if g.empty:
                continue
            elapsed = pd.to_numeric(
                runs[(runs.method_std == m) & (runs.task_type == task)]["elapsed_seconds"],
                errors="coerce",
            )
            summary.append({
                "task_type": task, "method": m,
                "n_datasets": int(len(g)),
                "n_runs": int(g.n_runs.sum()),
                "mean_metric": float(g["mean"].mean()),
                "mean_rank": float(g["rank"].mean()),
                "top1": int((g["rank"] == 1).sum()),
                "top2_or_better": int((g["rank"] <= 2).sum()),
                "top3_or_better": int((g["rank"] <= 3).sum()),
                "median_min": float(elapsed.median() / 60.0),
                "mean_min": float(elapsed.mean() / 60.0),
                "total_h": float(elapsed.sum() / 3600.0),
            })
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT_CSV / "v11_vs_v9_baselines_method_summary.csv", index=False)

    # paired tests: only baselines (the method-vs-base contrast is reported separately)
    paired = []
    baseline_sets = {
        "classification": ["AMG", "LLM-CASH", "LB-MCTS", "RS", "BO", "AC"],
        "regression": ["AMG", "LLM-CASH", "LB-MCTS", "RS", "BO"],
    }
    for ref in (OURS, BASE):
        for task, metric in (("classification", "accuracy"), ("regression", "r2")):
            piv = ds[(ds.task_type == task) & (ds.method == ref)].set_index("dataset")["mean"]
            for base in baseline_sets[task]:
                b = ds[(ds.task_type == task) & (ds.method == base)].set_index("dataset")["mean"]
                common = piv.index.intersection(b.index)
                if len(common) == 0:
                    continue
                diff = piv[common] - b[common]
                try:
                    p = float(wilcoxon(diff).pvalue)
                except Exception:
                    p = float("nan")
                paired.append({
                    "reference": ref, "baseline": base, "task": task,
                    "n_datasets": int(len(common)),
                    "reference_mean": float(piv[common].mean()),
                    "baseline_mean": float(b[common].mean()),
                    "delta": float(diff.mean()),
                    "wins": int((diff > 1e-12).sum()),
                    "ties": int((abs(diff) <= 1e-12).sum()),
                    "losses": int((diff < -1e-12).sum()),
                    "wilcoxon_p": p,
                })
    pv = pd.DataFrame(paired)
    # Holm within each (reference, task) family
    holm = []
    for (ref, task), g in pv.groupby(["reference", "task"]):
        g = g.sort_values("wilcoxon_p").copy()
        m = len(g)
        passed = True
        for i, idx in enumerate(g.index):
            adj = min(1.0, float(g.loc[idx, "wilcoxon_p"]) * (m - i))
            ok = passed and (float(g.loc[idx, "wilcoxon_p"]) <= 0.05 / (m - i))
            if not ok:
                passed = False
            g.loc[idx, "holm_adjusted_p"] = adj
            g.loc[idx, "holm_significant"] = bool(ok)
        holm.append(g)
    pv = pd.concat(holm).sort_values(["task", "reference", "baseline"])
    pv.to_csv(OUT_CSV / "v11_vs_v9_baselines_paired.csv", index=False)

    # direct method vs base contrast
    direct_rows = []
    for task, metric in (("classification", "accuracy"), ("regression", "r2")):
        a = ds[(ds.task_type == task) & (ds.method == OURS)].set_index("dataset")["mean"]
        b = ds[(ds.task_type == task) & (ds.method == BASE)].set_index("dataset")["mean"]
        common = a.index.intersection(b.index)
        diff = a[common] - b[common]
        direct_rows.append({
            "comparison": f"{OURS} vs {BASE}", "task": task, "n_datasets": int(len(common)),
            "method_mean": float(a[common].mean()), "base_mean": float(b[common].mean()),
            "delta": float(diff.mean()),
            "wins": int((diff > 1e-12).sum()), "ties": int((abs(diff) <= 1e-12).sum()),
            "losses": int((diff < -1e-12).sum()),
            "wilcoxon_p": float(wilcoxon(diff).pvalue),
        })
    pd.DataFrame(direct_rows).to_csv(OUT_CSV / "v11_vs_v9_direct_paired.csv", index=False)

    # Figures
    colors = {OURS: "#b22222", BASE: "#1f77b4"}
    base_color = "#8c8c8c"
    light_color = "#bdbdbd"

    # Fig 1: primary metrics
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, task, order, xlabel, title in [
        (axes[0], "classification", METHOD_ORDER_CLS, "Accuracy（越高越好）", "分类：平均 Accuracy"),
        (axes[1], "regression", METHOD_ORDER_REG, "$R^2$（越高越好）", "回归：平均 $R^2$"),
    ]:
        sub = sm[sm.task_type == task].set_index("method")
        vals = [sub.loc[m, "mean_metric"] for m in order]
        y = np.arange(len(order))
        cols = [colors.get(m, base_color if i % 2 == 0 else light_color) for i, m in enumerate(order)]
        bars = ax.barh(y, vals, color=cols, height=0.68, edgecolor="white")
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=12)
        lo = min(vals) * 0.995 if task == "classification" else min(vals) - 0.01
        hi = max(vals) * 1.005 if task == "classification" else max(vals) + 0.02
        if task == "classification":
            ax.set_xlim(0.86, 0.895)
        else:
            ax.set_xlim(0.70, 0.80)
        for i, (b, v) in enumerate(zip(bars, vals)):
            fmt = f"{v:.4f}"
            ax.text(v + (hi - lo) * 0.008, b.get_y() + b.get_height() / 2, fmt,
                    va="center", fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig1_primary_metric_bars.png", dpi=300)
    plt.close(fig)

    # Fig 2: average rank (lower better) + top1 counts
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, task, order, title, xmax in [
        (axes[0], "classification", METHOD_ORDER_CLS, "分类：平均名次（越低越好）", 8.5),
        (axes[1], "regression", METHOD_ORDER_REG, "回归：平均名次（越低越好）", 7.5),
    ]:
        sub = sm[sm.task_type == task].set_index("method")
        sub = sub.loc[sorted(order, key=lambda m: sub.loc[m, "mean_rank"])]
        methods = list(sub.index)
        vals = [float(sub.loc[m, "mean_rank"]) for m in methods]
        y = np.arange(len(methods))
        cols = [colors.get(m, base_color if i % 2 == 0 else light_color) for i, m in enumerate(methods)]
        bars = ax.barh(y, vals, color=cols, height=0.68, edgecolor="white")
        ax.set_yticks(y)
        ax.set_yticklabels(methods)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_xlabel("平均名次（越低越好）")
        ax.set_title(title, fontsize=12)
        for b, m, v in zip(bars, methods, vals):
            t1 = int(sub.loc[m, "top1"])
            ax.text(v + 0.08, b.get_y() + b.get_height() / 2,
                    f"{v:.2f}（Top-1: {t1}）", va="center", fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig2_average_rank_bars.png", dpi=300)
    plt.close(fig)

    # Fig 3: delta vs baselines for V11 and V9
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, task, baselines, xlabel, title in [
        (axes[0], "classification", ["AMG", "LLM-CASH", "LB-MCTS", "RS", "BO", "AC"],
         "Δ Accuracy（参考方法 − 基线，pp）", "分类：相对各基线的平均提升"),
        (axes[1], "regression", ["AMG", "LLM-CASH", "LB-MCTS", "RS", "BO"],
         "Δ $R^2$（参考方法 − 基线）", "回归：相对各基线的平均提升"),
    ]:
        x = np.arange(len(baselines))
        width = 0.35
        for j, ref in enumerate((OURS, BASE)):
            diffs = []
            for base in baselines:
                row = pv[(pv.reference == ref) & (pv.task == task) & (pv.baseline == base)]
                val = float(row["delta"].iloc[0]) if len(row) else np.nan
                diffs.append(val * 100 if task == "classification" else val)
            ax.bar(x + (j - 0.5) * width, diffs, width, label=ref,
                   color=colors[ref], edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(baselines)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig3_delta_vs_baselines.png", dpi=300)
    plt.close(fig)

    # Markdown main tables with bold / underline
    def mark_rows(task: str, order, metric_name: str) -> str:
        sub = ds[ds.task_type == task]
        datasets = sorted(sub["dataset"].unique())
        lines = []
        header = "| 数据集 | " + " | ".join(order) + " |"
        sep = "| --- | " + " | ".join(["---"] * len(order)) + " |"
        lines.extend([header, sep])
        table = sub.pivot(index="dataset", columns="method", values="mean")
        std_table = sub.pivot(index="dataset", columns="method", values="std")
        ns_table = sub.pivot(index="dataset", columns="method", values="n_seeds")
        for d in datasets:
            vals = {m: table.loc[d, m] for m in order if m in table.columns and pd.notna(table.loc[d, m])}
            if not vals:
                continue
            uniq = sorted(set(round(float(v), 10) for v in vals.values()), reverse=True)
            # formatting uses displayed 4 decimals; ranking per V8 display-value rule
            disp = {m: round(float(v), 4) for m, v in vals.items()}
            disp_uniq = sorted(set(disp.values()), reverse=True)
            best = disp_uniq[0] if disp_uniq else None
            second = disp_uniq[1] if len(disp_uniq) > 1 else None
            cells = []
            for m in order:
                if m not in vals:
                    cells.append("—")
                    continue
                v = float(vals[m])
                s = std_table.loc[d, m]
                n = int(ns_table.loc[d, m]) if pd.notna(ns_table.loc[d, m]) else 0
                txt = f"{v:.4f}"
                if pd.notna(s):
                    txt += f" ± {float(s):.4f}"
                if n < 3:
                    txt += "†"
                cd = disp[m]
                if cd == best:
                    txt = f"**{txt}**"
                elif second is not None and cd == second:
                    txt = f"<u>{txt}</u>"
                cells.append(txt)
            lines.append(f"| {d} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    cls_table = mark_rows("classification", METHOD_ORDER_CLS, "accuracy")
    reg_table = mark_rows("regression", METHOD_ORDER_REG, "r2")

    # method summary markdown
    def summary_md(task: str, order) -> str:
        sub = sm[sm.task_type == task].set_index("method")
        lines = ["| 方法 | 数据集数 | 成功 runs | 平均得分 | 平均名次 | Top-1 次数 | 前二次数 | 前三次数 | 单次中位耗时（min） | 累计（h） |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        disp = {m: round(float(sub.loc[m, "mean_metric"]), 4) for m in order}
        uniq = sorted(set(disp.values()), reverse=True)
        best = uniq[0] if uniq else None
        second = uniq[1] if len(uniq) > 1 else None
        for m in sorted(order, key=lambda x: sub.loc[x, "mean_rank"]):
            r = sub.loc[m]
            mtxt = f"{r.mean_metric:.4f}"
            if disp[m] == best:
                mtxt = f"**{mtxt}**"
            elif second is not None and disp[m] == second:
                mtxt = f"<u>{mtxt}</u>"
            lines.append(f"| {m} | {int(r.n_datasets)} | {int(r.n_runs)} | {mtxt} | "
                         f"{r.mean_rank:.2f} | {int(r.top1)} | {int(r.top2_or_better)} | "
                         f"{int(r.top3_or_better)} | {r.median_min:.2f} | {r.total_h:.1f} |")
        return "\n".join(lines)

    cls_summary = summary_md("classification", METHOD_ORDER_CLS)
    reg_summary = summary_md("regression", METHOD_ORDER_REG)

    # paired md
    def paired_md(task: str) -> str:
        sub = pv[pv.task == task].copy()
        lines = ["| 参考方法 | 基线 | 数据集数 | 参考均值 | 基线均值 | Δ | 胜/平/负 | Wilcoxon p | Holm 校正 p | Holm 显著 |",
                 "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |"]
        for ref in (OURS, BASE):
            for base in baseline_sets[task]:
                r = sub[(sub.reference == ref) & (sub.baseline == base)]
                if r.empty:
                    continue
                r = r.iloc[0]
                delta = r.delta * 100 if task == "classification" else r.delta
                delta_s = f"{delta:+.4f}pp" if task == "classification" else f"{delta:+.4f}"
                lines.append(f"| {ref} | {base} | {int(r.n_datasets)} | {r.reference_mean:.6f} | "
                             f"{r.baseline_mean:.6f} | {delta_s} | {int(r.wins)}/{int(r.ties)}/{int(r.losses)} | "
                             f"{r.wilcoxon_p:.4g} | {r.holm_adjusted_p:.4g} | {'是' if r.holm_significant else '否'} |")
        return "\n".join(lines)

    payload = {
        "classification_table": cls_table,
        "regression_table": reg_table,
        "classification_summary": cls_summary,
        "regression_summary": reg_summary,
        "classification_paired": paired_md("classification"),
        "regression_paired": paired_md("regression"),
    }
    (OUT_CSV / "v11_vs_v9_baselines_markdown.txt").write_text(
        "\n\n".join([f"## {k}\n{v}" for k, v in payload.items()]), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in payload.items()}, ensure_ascii=False))
    print("figures in", OUT_FIG)
    print(sm.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
