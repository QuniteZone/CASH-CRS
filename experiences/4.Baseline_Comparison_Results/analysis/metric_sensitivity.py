#!/usr/bin/env python
"""换指标会不会改变排名：把已跑完的 6 方法 × 35 数据集按不同指标重新排名。

前提（重要）：所有方法都已经跑完，每个 (方法, 数据集) 只有一个**被选中的配置**，
换指标只是把同一批测试集预测换一种打分方式重新排名，**不涉及重新优化**。
每个方法仍然是按 accuracy（分类）/ MSE（回归）选出配置的。

指标口径
--------
* 分类：Accuracy / F1 / ROC-AUC，越大越好。
  - F1：二分类 average='binary'（pos_label=较大的标签），多分类 macro；
  - ROC-AUC：二分类直接算，多分类 one-vs-rest + macro。
* 回归：R²（越大越好）、MAE / RMSE（越小越好）、RMAE（越小越好）。
  - RMAE = MAE / σ(y_test)。**σ(y_test) 是数据集级常数**，所以任何这样
    定义的 RMAE，在数据集内部的名次与 MAE 完全相同 —— RMAE 不构成
    一个新的排序依据，等价于“相对 MAE”。表里仍列出，用于说明这一点。
  - σ 由 rmse/(1−R²) 反解；用 rmse 而不是 mse 是因为落盘时 mse 被四舍
    五入到 6 位小数，在 5e-06 量级上相当于 20% 误差，rmse 只剩 0.04%。

关于 mse 的 6 位小数截断
------------------------
score == mse（回归）且落盘为 6 位小数。像 elevators_216 这种 MSE≈5e-06
的数据集，三个方法的 mse 都被截成 5e-06 而并列，按 mse 排序会把
AMG / LLM-CASH / CASH-CRS 判成并列第 2；按 R²（保留 6 位小数，相对精度
好得多）则能区分。因此本脚本的回归名次一律按 R² 算，并单独报告这处并列。

输出
----
analysis/metric_sensitivity_ranks.csv   逐 (方法, 数据集) 的各指标值
analysis/metric_sensitivity_summary.csv 各指标下的平均名次 / 第一次数
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CMP = "cash_comparison_35ds_v2_b100c50"
PER_DS = ROOT / "results" / CMP / "aggregate" / "per_dataset.csv"
PER_DS_CASH = (ROOT / "results" / "cash_crs_tuning_fusion_final_all"
               / "aggregate" / "per_dataset.csv")

# (run 根目录, {目录名: 汇总表方法名}, 只收该任务的数据集或 None)
# CASH-CRS 新配方分两个目录重跑，每个目录里都留着另一任务的旧 run，
# 必须按任务过滤，否则旧结果会覆盖新结果。
SOURCES = [
    (ROOT / "runs" / CMP,
     {"RS": "RS", "BO": "BO", "AC": "AC", "AMG": "AMG", "LLMCASH": "LLM-CASH"},
     None),
    (ROOT / "runs" / "cash_crs_tuning_fusion_final", {"CASH-CRS": "CASH-CRS"},
     "classification"),
    (ROOT / "runs" / "cash_crs_tuning_fusion_final_reg", {"CASH-CRS": "CASH-CRS"},
     "regression"),
]

COLS = ["accuracy", "f1", "roc_auc", "r2", "mae", "rmse", "mse"]
HIGHER = {"accuracy": True, "f1": True, "roc_auc": True, "r2": True,
          "mae": False, "rmse": False, "rmae": False, "mse": False}
METHODS = ["CASH-CRS", "AMG", "LLM-CASH", "BO", "RS", "AC"]


def task_map() -> dict[str, str]:
    per = pd.read_csv(PER_DS)
    per = per[(per["kind"] == "method") & (per["entity"] != "CASH-CRS")]
    cash = pd.read_csv(PER_DS_CASH)
    out = dict(zip(per["dataset"], per["task_type"]))
    out.update(dict(zip(cash["dataset"], cash["task_type"])))
    return out


def finals() -> pd.DataFrame:
    task_of = task_map()
    rows = []
    for root, mapping, only_task in SOURCES:
        if not root.is_dir():
            continue
        for ddir in sorted(root.glob("*/")):
            if ddir.name not in mapping:
                continue
            for d in sorted(ddir.iterdir()):
                if not d.is_dir():
                    continue
                if only_task is not None and task_of.get(d.name) != only_task:
                    continue
                fs = sorted(d.glob("seed_42/attempt_*/result/*.final.csv.gz"))
                if not fs:
                    continue
                # 同一 run 可能有多个 attempt（如 fusion_final 补 capacity_floor
                # 后的重跑），取结果文件最新的那个，与汇总表口径一致。
                x = pd.read_csv(max(fs, key=lambda p: p.stat().st_mtime))
                r = {"method": mapping[ddir.name], "dataset": d.name}
                for c in COLS:
                    r[c] = float(x.loc[0, c]) if c in x.columns else np.nan
                rows.append(r)
    df = pd.DataFrame(rows)
    df = df[df["dataset"].isin(set(task_of))]
    df["task_type"] = df["dataset"].map(task_of)
    return df.drop_duplicates(["method", "dataset"])


def add_rmae(df: pd.DataFrame) -> pd.DataFrame:
    """RMAE = MAE / σ(y_test)，σ 为数据集级常数（取各方法反解值的中位数）。"""
    df["sigma_y"] = np.nan
    reg = df["task_type"] == "regression"
    # rmse 精度远好于 mse（落盘都是 6 位小数）：σ² = rmse² / (1 − R²)
    var = df["rmse"] ** 2 / (1 - df["r2"]).replace(0, np.nan)
    df["sigma_y"] = np.where(reg, np.sqrt(var), np.nan)
    sig = df.groupby("dataset")["sigma_y"].transform("median")
    df["rmae"] = np.where(reg, df["mae"] / sig, np.nan)
    return df


def ranks(df: pd.DataFrame, metric: str) -> pd.Series:
    g = df.dropna(subset=[metric])
    return g.groupby("dataset")[metric].rank(method="average",
                                             ascending=not HIGHER[metric])


def summarise(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    out = []
    for metric in metrics:
        rk = ranks(df, metric)
        g = df.loc[rk.index].copy()
        g["rank"] = rk
        for (task, method), sub in g.groupby(["task_type", "method"]):
            out.append({"metric": metric, "task": task, "method": method,
                        "n": len(sub), "mean_rank": sub["rank"].mean(),
                        "firsts": int((sub["rank"] == 1).sum()),
                        "median_value": sub[metric].median()})
    return pd.DataFrame(out)


def pivot(summ: pd.DataFrame, task: str, value: str,
          metrics: list[str]) -> pd.DataFrame:
    p = summ[summ["task"] == task].pivot(
        index="method", columns="metric", values=value)
    return p.reindex(METHODS)[metrics]


def main() -> int:
    df = add_rmae(finals())
    df.to_csv(ROOT / "analysis" / "metric_sensitivity_ranks.csv", index=False)

    cls_metrics = ["accuracy", "f1", "roc_auc"]
    reg_metrics = ["r2", "mae", "rmae"]
    summ = summarise(df, cls_metrics + ["r2", "mae", "rmae"])
    summ.to_csv(ROOT / "analysis" / "metric_sensitivity_summary.csv",
                index=False)

    pd.set_option("display.width", 200)
    print(f"rows={len(df)}  "
          f"cls={int((df.task_type == 'classification').sum())}  "
          f"reg={int((df.task_type == 'regression').sum())}")

    print("\n=== 分类：平均名次（越小越好）")
    print(pivot(summ, "classification", "mean_rank", cls_metrics)
          .round(3).to_string())
    print("\n=== 分类：第一名次数（/18）")
    print(pivot(summ, "classification", "firsts", cls_metrics).to_string())

    print("\n=== 回归：平均名次（越小越好）")
    print(pivot(summ, "regression", "mean_rank", reg_metrics)
          .round(3).to_string())
    print("\n=== 回归：第一名次数（/17）")
    print(pivot(summ, "regression", "firsts", reg_metrics).to_string())

    print("\n=== 综合（分类名次 + 回归名次）/ 2；AC 无回归，只报分类名次")
    print("指标组合".ljust(20) + "".join(m.rjust(10) for m in METHODS))
    for cm in cls_metrics:
        for rm in ("r2", "mae"):
            row = []
            for m in METHODS:
                cc = summ[(summ.metric == cm) & (summ.method == m)
                          & (summ.task == "classification")]["mean_rank"]
                rr = summ[(summ.metric == rm) & (summ.method == m)
                          & (summ.task == "regression")]["mean_rank"]
                if len(cc) and len(rr):
                    row.append(f"{(cc.iloc[0] + rr.iloc[0]) / 2:10.3f}")
                else:
                    row.append(f"{cc.iloc[0]:10.3f}")
            print(f"{cm + ' / ' + rm:<20}" + "".join(row))

    # ── 逐数据集：换指标后名次是升是降 ──
    print("\n=== CASH-CRS 逐数据集名次变化（负数=名次前进）")
    for task, pairs in (("classification", [("accuracy", "f1"),
                                            ("accuracy", "roc_auc")]),
                        ("regression", [("r2", "mae")])):
        sub = df[df.task_type == task]
        rk = pd.DataFrame({m: ranks(sub, m) for m in {a for p in pairs
                                                      for a in p}})
        rk["method"] = sub["method"].to_numpy()
        for a, b in pairs:
            rk["d"] = rk[b] - rk[a]          # 负数 = 名次前进
            print(f"{a:>9} → {b}")
            for meth in METHODS:
                v = rk.loc[rk.method == meth, "d"]
                if v.empty:
                    continue
                print(f"{'':>18}{meth:<9} 平均 Δ名次 {v.mean():+.3f}   "
                      f"前进 {int((v < 0).sum())} / 后退 "
                      f"{int((v > 0).sum())} / 不变 {int((v == 0).sum())}")

    print("\n=== 落盘截断导致的并列（回归 mse 6 位小数）")
    reg = df[df.task_type == "regression"].dropna(subset=["r2"])
    tie = reg.groupby("dataset").apply(
        lambda g: (g["mse"].nunique() < g["r2"].nunique()), include_groups=False)
    tie = [d for d, v in tie.items() if v]
    print(f"按 mse 会少区分的数据集：{tie}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
