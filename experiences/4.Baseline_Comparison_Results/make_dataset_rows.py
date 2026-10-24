#!/usr/bin/env python
"""生成“数据集 × 方法”对照表（每个数据集一行），并加排名得分行。

输出
----
results/cash_crs_5x5_breadth_20x50/dataset_rows_curated.md

格式约定
--------
* 每行最高值 **加粗**，次高值 <u>下划线</u>（只在 7 个 CASH-CRS 方法之间比较）。
* RS 列固定为该数据集上 **RS 全预算最优分**（= best@50；只有 15 个 trial 的
  两个回归数据集取 15 轮最优）。因此 RS 这一列在 best@5/10/15/50 四张表里
  完全相同，仅作外部参照，不随 k 变化、不参与排名与加粗。
* 排名得分 = 每个数据集内对 CASH 方法排名（并列取平均名次）后求均值，
  **越小越好**；排名只在覆盖 ≥19/20 的方法的公共支撑上计算。

用法
----
    python experiences/4.Baseline_Comparison_Results/make_dataset_rows.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
EXPERIMENT = "cash_crs_5x5_breadth_20x50"
AGG = ROOT / "results" / EXPERIMENT / "aggregate"
OUT = ROOT / "results" / EXPERIMENT / "dataset_rows_curated.md"

CLS = [
    "ionosphere_59", "scene_312", "BachChoralHarmony_4552",
    "meta_stream_intervals.arff_279", "analcatdata_lawsuit_450",
    "analcatdata_supreme_728", "clean2_40666", "thyroid-new_40682",
    "wholesale-customers_1511", "default-of-credit-card-clients_42477",
]
REG = [
    "pol_201", "concrete_compressive_strength_44959", "seattlecrime6_42496",
    "2dplanes_215", "elevators_216", "house_16H_574", "visualizing_soil_688",
    "superconduct_43174", "airfoil_self_noise_44957", "forest_fires_44962",
]
ORDER = CLS + REG

COLS = [
    "RS", "R1__top100", "rank_ridge__top50", "rank_ridge__top25",
    "multi_view__top50", "BB__top50", "r1_pos__top10", "r1_pos__top25",
]
CASH = [c for c in COLS if c != "RS"]
HEAD = {"RS": "RS（满预算）"}
for _c in CASH:
    HEAD[_c] = _c

KS = (5, 10, 15, 50)


def fmt(v: float) -> str:
    return "—" if pd.isna(v) else f"{v:.4f}"


def mark(vals: dict, cols: list[str] | None = None,
         lower_is_better: bool = False) -> dict:
    """cols 内最高值加粗、次高值下划线；lower_is_better 时改为最低值。

    cols 之外的值（如 RS 参照列）只原样显示，不参与加粗/下划线。
    """
    out = {c: fmt(vals.get(c)) for c in vals}
    cols = list(vals) if cols is None else cols
    ok = {c: vals[c] for c in cols if c in vals and pd.notna(vals[c])}
    uniq = sorted({round(v, 10) for v in ok.values()}, reverse=not lower_is_better)
    if len(uniq) < 2:
        return out
    best, second = uniq[0], uniq[1]
    for c, v in ok.items():
        r = round(v, 10)
        s = f"{v:.4f}"
        if r == best:
            out[c] = f"**{s}**"
        elif r == second:
            out[c] = f"<u>{s}</u>"
    return out


def ranks_for_row(vals: dict, cols: list[str]) -> dict:
    ok = [c for c in cols if pd.notna(vals.get(c))]
    if len(ok) < 2:
        return {}
    r = rankdata([-vals[c] for c in ok], method="average")
    return dict(zip(ok, r))


def build(agg: Path) -> str:
    df = pd.read_csv(agg / "best_at_k.csv")
    df = df[df["n"].fillna(0) > 0]

    # RS 参照分：每个数据集上 RS 全预算的最优分。因为 best@k 单调不减，
    # 取四列的 max 就等于“RS 跑完所有 trial 后的最好成绩”
    # （两个 15-trial 补跑的数据集则为其 15 轮最优）。
    rs = df[df["candidate"] == "RS"].set_index("dataset")
    rs_ref = rs[[f"best@{k}" for k in KS]].max(axis=1)

    L: list[str] = []
    L.append(f"""# CASH-CRS 5×5：数据集 × 方法 对照表（20 数据集，budget=50）

指标：分类 **Accuracy** / 回归 **R²**（0~1，越大越好）。`best@k` = 前 k 次评估内的历史最优。
CASH-CRS 统一 budget=50、seed=42，因此 best@k（k≤50）在同一次 run 内截断得到。

**读表约定**

- **RS 列是固定参照**：显示该数据集上 RS 跑满预算后的最优分（best@50；
  两个只跑了 15 个 trial 的回归数据集取 15 轮最优）。它在四张表里**完全一样**，
  用来回答“CASH-CRS 只花 k 次评估，能不能追上 RS 花满预算的成绩”。
- **粗体 / 下划线只在 7 个 CASH-CRS 方法之间比较**，RS 参照列不参与。
  如果某个数据集上 RS 满预算仍高于所有 CASH-CRS 组合，该 RS 数值后标 **†**。
  （RS 的**数值**在四张表里完全相同；**†** 是逐 k 的比较结果，会随 k 变化。）
- **排名得分** = 每个数据集内先对 CASH 方法排名（并列取平均名次），再跨数据集取均值；
  **越小越好**，1.0 表示每行都第一。该行加粗的是**最小值**。
  排名只在“覆盖 ≥19/20 的方法”的公共支撑上计算，避免缺 run 的方法
  被少数几个容易的数据集抬分（`r1_pos__top10` 在 best@50 有 4 个未完成 run）。
- **击败 RS 次数** = 该方法在该 k 下超过 RS 满预算最优分的数据集个数。
- **夺冠次数** = 公共支撑上取得（并列）最高的 CASH 方法次数。
- 均值 / 中位数行与排名用同一个公共支撑，覆盖不足的列记 `—`；
  分类与回归不跨任务混算。
- `—` 表示该 run 未完成或未跑满 k 轮，不参与排名（覆盖情况见每节末尾的说明）。
- **25格最优** = 同一数据集上 25 个 CASH-CRS 组合的最大值，作为可达上界参考。
- 回归的 R² 存在极端负值（如 `forest_fires`），均值会被单点主导，**优先看中位数**。
""")

    for k in KS:
        piv = df.pivot_table(index="dataset", columns="candidate",
                             values=f"best@{k}", aggfunc="mean").reindex(ORDER)
        cash = df[df["candidate"] != "RS"].pivot_table(
            index="dataset", columns="candidate", values=f"best@{k}")
        ub = cash.max(axis=1).reindex(ORDER)

        L.append(f"\n## best@{k}\n")
        L.append("| 数据集 | 任务 | " + " | ".join(HEAD[c] for c in COLS)
                 + " | 25格最优 |")
        L.append("|---|---|" + "|".join([":---:"] * len(COLS)) + "|:---:|")

        rank_cols = [c for c in CASH if piv[c].notna().sum() >= 19]
        common = [ds for ds in ORDER
                  if all(pd.notna(piv.loc[ds, c]) for c in rank_cols)
                  and pd.notna(rs_ref.get(ds, np.nan))]
        ranks_all = {c: [] for c in COLS}
        ranks_cls = {c: [] for c in COLS}
        ranks_reg = {c: [] for c in COLS}
        wins = {c: 0 for c in COLS}
        beat = {c: 0 for c in COLS}

        for ds in ORDER:
            vals = {c: (rs_ref.get(ds, np.nan) if c == "RS"
                        else (piv.loc[ds, c] if c in piv.columns else np.nan))
                    for c in COLS}
            cells = mark(vals, cols=CASH)
            # RS 满预算仍然打赢所有 CASH 组合时标记 †，否则这一行的“最优”
            # 会落在未加粗的 RS 上，看起来像漏标。
            cash_vals = [vals[c] for c in CASH if pd.notna(vals[c])]
            if cash_vals and pd.notna(vals["RS"]) and vals["RS"] > max(cash_vals):
                cells["RS"] = f"{vals['RS']:.4f} †"
            if ds in common:
                rr = ranks_for_row(vals, rank_cols)
                bucket = ranks_cls if ds in CLS else ranks_reg
                for c, r in rr.items():
                    ranks_all[c].append(r)
                    bucket[c].append(r)
                mx = max(vals[c] for c in rr)
                for c in rr:
                    if abs(vals[c] - mx) < 1e-12:
                        wins[c] += 1
                for c in rank_cols:
                    if vals[c] > rs_ref.loc[ds]:
                        beat[c] += 1
            b = ub.loc[ds]
            L.append(f"| {ds} | {'分类' if ds in CLS else '回归'} | "
                     + " | ".join(cells[c] for c in COLS)
                     + f" | {fmt(b)} |")

        # 汇总行同样只用公共支撑，且要求该列在公共支撑上全覆盖。
        common_c = [ds for ds in common if ds in CLS]
        common_r = [ds for ds in common if ds in REG]
        for nm, g in (("分类均值", common_c), ("分类中位", common_c),
                      ("回归均值", common_r), ("回归中位", common_r)):
            fn = "mean" if "均值" in nm else "median"
            vals = {}
            for c in COLS:
                s = rs_ref.loc[g] if c == "RS" else piv.loc[g, c]
                vals[c] = getattr(s, fn)() if s.notna().all() else np.nan
            cells = mark(vals, cols=CASH)
            ubv = getattr(ub.loc[g], fn)()
            L.append(f"| **{nm}** | | " + " | ".join(cells[c] for c in COLS)
                     + f" | {ubv:.4f} |")

        n_common = len(common)
        n_c = len(ranks_cls[rank_cols[0]]) if rank_cols else 0
        n_r = len(ranks_reg[rank_cols[0]]) if rank_cols else 0
        ar = {c: (float(np.mean(ranks_all[c])) if ranks_all[c] else np.nan)
              for c in COLS}
        ar_c = {c: (float(np.mean(ranks_cls[c])) if ranks_cls[c] else np.nan)
                for c in COLS}
        ar_r = {c: (float(np.mean(ranks_reg[c])) if ranks_reg[c] else np.nan)
                for c in COLS}
        cells = mark(ar, cols=rank_cols, lower_is_better=True)
        L.append(f"| **排名得分（{n_common} 个公共数据集，越小越好）** | | "
                 + " | ".join(cells[c] for c in COLS) + " | — |")
        cells = mark(ar_c, cols=rank_cols, lower_is_better=True)
        L.append(f"| *排名得分（分类 {n_c} 个）* | | "
                 + " | ".join(cells[c] for c in COLS) + " | — |")
        cells = mark(ar_r, cols=rank_cols, lower_is_better=True)
        L.append(f"| *排名得分（回归 {n_r} 个）* | | "
                 + " | ".join(cells[c] for c in COLS) + " | — |")
        L.append(f"| *夺冠次数（/{n_common}，并列计入）* | | "
                 + " | ".join(str(wins[c]) if c in rank_cols else "—"
                              for c in COLS) + " | — |")
        L.append(f"| *击败 RS 次数（/{n_common}）* | | "
                 + " | ".join(str(beat[c]) if c in rank_cols else "—"
                              for c in COLS) + " | — |")

        notes = [f"RS 列固定为满预算最优（best@{KS[-1]}），四张表数值完全相同，"
                 f"不参与排名与加粗（† 为逐 k 比较结果，可随 k 变化）"]
        if n_common < len(ORDER):
            miss = [f"`{c}`({int(pd.isna(piv[c]).sum())})"
                    for c in rank_cols if pd.isna(piv[c]).any()]
            notes.append(f"公共支撑 {n_common}/20"
                         + (f"（缺 run：{'、'.join(miss)}）" if miss else ""))
        excluded = [c for c in CASH if c not in rank_cols]
        if excluded:
            notes.append("以下列覆盖不足，表中显示数值但**不参与排名**："
                         + "、".join(f"`{c}`({int(piv[c].notna().sum())}/20)"
                                     for c in excluded))
        L.append("\n> " + "；".join(notes) + "。排名得分不可跨 k 直接比较。\n")

    return "\n".join(L)


def main() -> int:
    OUT.write_text(build(AGG), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
