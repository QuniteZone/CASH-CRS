#!/usr/bin/env python
"""汇总 5×5 检索矩阵的 best@k，并把 RS（随机搜索）作为对照加入。

指标约定（与既有实验一致）：
  * 分类：accuracy（越高越好），另附 roc_auc
  * 回归：r2（越高越好）
  * best@k = 前 k 个 trial 中的历史最优

输出
----
results/cash_crs_5x5_breadth_20x50/aggregate/best_at_k.csv    逐 run 明细
results/cash_crs_5x5_breadth_20x50/aggregate/summary_*.csv    5×5 汇总
results/cash_crs_5x5_breadth_20x50/aggregate/vs_baseline.csv  配对比较

用法
----
    python experiences/4.Baseline_Comparison_Results/aggregate_5x5.py
    python experiences/4.Baseline_Comparison_Results/aggregate_5x5.py --allow-partial
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

EXPERIENCE_ROOT = Path(__file__).resolve().parent
RUNS = EXPERIENCE_ROOT / "runs"
EXPERIMENT = "cash_crs_5x5_breadth_20x50"
OUT = EXPERIENCE_ROOT / "results" / EXPERIMENT / "aggregate"

KS = (1, 3, 5, 10, 15, 25, 50)

# RS 结果来源：18 个 50-trial 的历史运行 + 2 个 15-trial 补跑
RS_SOURCES = [
    (RUNS / "five_method_comparison_20x50" / "RS", 50),
    (RUNS / "rs_rerun15" / "RS", 15),
]


def _trial_file(run_dir: Path) -> Path | None:
    files = [f for f in glob.glob(str(run_dir / "*.csv.gz"))
             if not f.endswith(".final.csv.gz")]
    return Path(files[0]) if files else None


def _scores(path: Path) -> Tuple[str, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    metric = str(df["metric"].iloc[0]).lower()
    task = "classification" if metric in {
        "accuracy", "roc_auc", "f1", "log_loss"} else "regression"
    prim = pd.to_numeric(df["accuracy" if task == "classification" else "r2"],
                         errors="coerce").values
    auc = pd.to_numeric(df.get("roc_auc", pd.Series([])), errors="coerce").values
    if task == "regression":
        auc = np.full_like(prim, np.nan)
    return task, prim, auc


def _cummax(values: np.ndarray, k: int) -> Tuple[float, float]:
    """前 k 个 trial 的最优值。

    k 超过实际 trial 数时返回 NaN —— 不能用更少的 trial 冒充 best@k，
    否则会把“没跑到”当成“跑到了但没更好”。
    """
    if len(values) < k:
        return float("nan"), float(len(values) / k) if k else 0.0
    head = values[:k]
    head = head[~np.isnan(head)]
    if head.size == 0:
        return float("nan"), 0.0
    return float(np.max(head)), float(head.size / k)


def collect(root: Path, levels: int = 2) -> List[Dict]:
    """levels=2: root/<候选>/<数据集>/seed_*/attempt_*/result（CASH-CRS）
       levels=1: root/<数据集>/seed_*/attempt_*/result（RS 单方法目录）"""
    rows: List[Dict] = []
    sub = "*/" * levels
    pattern = str(root / sub / "seed_*/attempt_*/result")
    for run in sorted(glob.glob(pattern)):
        run_dir = Path(run)
        attempt = run_dir.parent.name
        seed = int(re.search(r"seed_(\d+)", run_dir.parent.parent.name).group(1))
        dataset = run_dir.parent.parent.parent.name
        candidate = run_dir.parent.parent.parent.parent.name
        f = _trial_file(run_dir)
        if f is None:
            rows.append({"candidate": candidate, "dataset": dataset,
                         "seed": seed, "attempt": attempt, "n": 0})
            continue
        task, prim, auc = _scores(f)
        row = {"candidate": candidate, "dataset": dataset, "task": task,
               "seed": seed, "attempt": attempt, "n": len(prim)}
        for k in KS:
            v, cov = _cummax(prim, k)
            row[f"best@{k}"] = v
            row[f"cov@{k}"] = cov
            if task == "classification":
                a, _ = _cummax(auc, k)
                row[f"auc@{k}"] = a
        rows.append(row)
    return rows


def collect_rs() -> List[Dict]:
    rows: List[Dict] = []
    for root, budget in RS_SOURCES:
        for r in collect(root, levels=1):
            r["candidate"] = "RS"
            r["rs_budget"] = budget
            rows.append(r)
    return rows


def build_detail(allow_partial: bool) -> pd.DataFrame:
    rows = collect(RUNS / EXPERIMENT / "CASH-CRS") + collect_rs()
    df = pd.DataFrame(rows)
    # 同一 (candidate, dataset, seed) 多次 attempt 时取最新已完成的
    df = df.sort_values(["candidate", "dataset", "seed", "attempt"])
    ok = df[df["n"].fillna(0) > 0].drop_duplicates(
        ["candidate", "dataset", "seed"], keep="last")
    missing = df[df["n"].fillna(0) == 0].drop_duplicates(
        ["candidate", "dataset", "seed"], keep="last")
    if not allow_partial and not missing.empty:
        print(f"[INFO] 尚未完成的 run: {len(missing)} 个（汇总时忽略）")
    return ok


def summarize(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for task in ("classification", "regression"):
        sub = df[df["task"] == task].copy()
        if sub.empty:
            continue
        cols = [f"best@{k}" for k in KS]
        mean_tab = sub.groupby(["candidate", "dataset"])[cols].mean().reset_index()
        out[f"per_dataset_{task}"] = mean_tab
        agg = mean_tab.groupby("candidate")[cols].mean()
        out[f"mean_{task}"] = agg
        # 回归的 R² 有极端负值，中位数更稳健
        med = sub.groupby(["candidate", "dataset"])[cols].median().reset_index()
        out[f"median_{task}"] = med.groupby("candidate")[cols].median()

        # 5×5 矩阵：行=A（相似度权重），列=B（检索广度）
        parsed = mean_tab.copy()
        parsed[["A", "B"]] = parsed["candidate"].apply(
            lambda x: pd.Series(parse_candidate(x)))
        for k in (5, 10, 15, 50):
            out[f"matrix_{task}_best@{k}"] = parsed.pivot_table(
                index="A", columns="B", values=f"best@{k}", aggfunc="mean")
        # 边际效应
        out[f"marginal_A_{task}"] = parsed.groupby("A")[
            [f"best@{k}" for k in KS]].mean()
        out[f"marginal_B_{task}"] = parsed.groupby("B")[
            [f"best@{k}" for k in KS]].mean()
    return out


def parse_candidate(name: str) -> Tuple[str, str]:
    if name == "RS":
        return "RS", "random_search"
    if "__" in name:
        a, b = name.split("__", 1)
        return a, b
    return name, ""


def paired_vs(df: pd.DataFrame, baseline: str, k: int) -> pd.DataFrame:
    rows = []
    for task in ("classification", "regression"):
        sub = df[(df["task"] == task) & (df[f"best@{k}"].notna())]
        pivot = sub.pivot_table(index="dataset", columns="candidate",
                                values=f"best@{k}", aggfunc="mean")
        if baseline not in pivot.columns:
            continue
        for cand in pivot.columns:
            if cand == baseline:
                continue
            pair = pivot[[cand, baseline]].dropna()
            if pair.empty:
                continue
            d = pair[cand] - pair[baseline]
            rows.append({
                "task": task, "k": k, "candidate": cand, "baseline": baseline,
                "n": len(pair), "mean_delta": d.mean(), "median_delta": d.median(),
                "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                "ties": int((d == 0).sum()),
            })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = build_detail(args.allow_partial)
    df.to_csv(OUT / "best_at_k.csv", index=False)
    print(f"明细: {len(df)} 行 -> {OUT / 'best_at_k.csv'}")

    tabs = summarize(df)
    for name, tab in tabs.items():
        tab.round(4).to_csv(OUT / f"{name}.csv")
        print(f"\n=== {name} ===")
        print(tab.round(4).to_string())

    frames = []
    for base in ("R1__top100", "RS"):
        for k in (5, 10, 15):
            frames.append(paired_vs(df, base, k))
    frames = [f for f in frames if not f.empty]
    if frames:
        vs = pd.concat(frames, ignore_index=True)
        vs.round(4).to_csv(OUT / "vs_baseline.csv", index=False)
        print(f"\n配对比较 -> {OUT / 'vs_baseline.csv'} ({len(vs)} 行)")

    meta = {
        "experiment": EXPERIMENT,
        "runs_with_trials": int(len(df)),
        "candidates": sorted(df["candidate"].unique().tolist()),
        "datasets": sorted(df["dataset"].unique().tolist()),
    }
    (OUT / "summary_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
