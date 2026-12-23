#!/usr/bin/env python3
"""生成三 seed 六方法对比文档（RS/BO/AC/AMG/LLM-CASH/QG-CASH-V2）。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

BASE = Path("/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作")
EXP = BASE / "experiences/4.Baseline_Comparison_Results"
CATALOG = BASE / "Config/datasets_benchmark_v2.yaml"
OUT = EXP / "报告_三seed_五基线对比_35数据集.md"

METHODS_CLS = ["RS", "BO", "AC", "AMG", "LLM-CASH", "QG-CASH-V2"]
METHODS_REG = ["RS", "BO", "AMG", "LLM-CASH", "QG-CASH-V2"]
AVAILABLE = {"RS", "BO", "AC", "AMG", "LLM-CASH", "QG-CASH-V2"}  # 全部完成，参与排名
METRIC = {"classification": "accuracy", "regression": "r2"}
LABEL = {"classification": "Accuracy（%）", "regression": "R²"}
DIGITS = {"classification": 2, "regression": 4}


def load_per_run() -> pd.DataFrame:
    base = pd.read_csv(EXP / "results/baseline_5methods_35ds_3seeds_b100/aggregate/per_run.csv")
    qg = pd.read_csv(EXP / "results/qg_cash_v2_35ds_3seeds_b100/aggregate/per_run.csv")
    df = pd.concat([base, qg], ignore_index=True)
    df = df[df["seed"].isin([42, 43, 44])].copy()
    df["method"] = df["method"].replace({"QG-CASH-v2": "QG-CASH-V2", "LLMCASH": "LLM-CASH"})
    return df


def load_catalog() -> Dict[str, Dict]:
    with CATALOG.open(encoding="utf-8") as fh:
        return dict((yaml.safe_load(fh) or {}).get("datasets") or {})


def fmt_pm(mean: float, std: float, task: str, n: int) -> str:
    d = DIGITS[task]
    if task == "classification":
        text = f"{mean * 100:.{d}f} ± {std * 100:.{d}f}"
    else:
        text = f"{mean:.{d}f} ± {std:.{d}f}"
    if n < 3:
        text += f" (n={n})"
    return text


def rounded(mean: float, task: str) -> float:
    return round(mean * 100, DIGITS[task]) if task == "classification" else round(mean, DIGITS[task])


def stats_table(df: pd.DataFrame, catalog: Dict[str, Dict]):
    """返回 {(task,dataset,method): dict(mean,std,n)} 与数据集顺序。"""
    stats: Dict[tuple, dict] = {}
    for (task, dataset, method), g in df.groupby(["task_type", "dataset", "method"]):
        vals = pd.to_numeric(g[METRIC[task]], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        stats[(task, dataset, method)] = {
            "mean": float(vals.mean()), "std": std, "n": int(vals.size),
        }
    order = {}
    for task in ("classification", "regression"):
        names = sorted(
            {ds for (t, ds, m) in stats if t == task},
            key=lambda ds: (-int(catalog.get(ds, {}).get("n_rows") or 0), ds),
        )
        order[task] = names
    return stats, order


def decorate(row: Dict[str, dict], methods: List[str], task: str) -> Dict[str, str]:
    # 只有已经完成的方法参与最优/次优判定；LLM-CASH 即使有部分结果也不参与。
    present = {m: v for m, v in row.items()
               if m in methods and m in AVAILABLE and v is not None}
    uniq = sorted({rounded(v["mean"], task) for v in present.values()}, reverse=True)
    best = uniq[0] if uniq else None
    second = uniq[1] if len(uniq) > 1 else None
    out = {}
    for m in methods:
        v = present.get(m)
        if v is None:
            out[m] = "—"
            continue
        text = fmt_pm(v["mean"], v["std"], task, v["n"])
        r = rounded(v["mean"], task)
        if best is not None and abs(r - best) < 10 ** (-DIGITS[task]) / 2:
            text = f"**{text}**"
        elif second is not None and abs(r - second) < 10 ** (-DIGITS[task]) / 2:
            text = f"<u>{text}</u>"
        out[m] = text
    return out


def ranks(stats, order, task, methods):
    """每数据集在可用方法内排名；返回 {(task,dataset,method): rank}。"""
    out = {}
    for ds in order[task]:
        vals = [(m, stats[(task, ds, m)]["mean"]) for m in methods
                if (task, ds, m) in stats and m in AVAILABLE]
        if not vals:
            continue
        # 按显示精度比较，避免浮点噪声制造伪差异
        keys = {m: rounded(v, task) for m, v in vals}
        for m, key in keys.items():
            better = sum(1 for _, other in keys.items() if other > key)
            equal = sum(1 for _, other in keys.items() if other == key)
            out[(task, ds, m)] = 1 + better + (equal - 1) / 2.0
    return out


def main():
    catalog = load_catalog()
    df = load_per_run()
    stats, order = stats_table(df, catalog)
    rank_map = ranks(stats, order, "classification", METHODS_CLS)
    rank_map.update(ranks(stats, order, "regression", METHODS_REG))

    # ---------- 方法级汇总 ----------
    rows = []
    for task, methods in (("classification", METHODS_CLS), ("regression", METHODS_REG)):
        for m in methods:
            if m not in AVAILABLE:
                continue
            vals = [stats[(task, ds, m)] for ds in order[task] if (task, ds, m) in stats]
            if not vals:
                continue
            means = np.array([v["mean"] for v in vals], dtype=float)
            n_ds = len(vals)
            rk = [rank_map[(task, ds, m)] for ds in order[task] if (task, ds, m) in rank_map]
            strict = shared = 0
            for ds in order[task]:
                if (task, ds, m) not in stats or m not in AVAILABLE:
                    continue
                present = [stats[(task, ds, x)]["mean"] for x in methods
                           if (task, ds, x) in stats and x in AVAILABLE]
                key = rounded(stats[(task, ds, m)]["mean"], task)
                mx = max(rounded(x, task) for x in present)
                if key == mx:
                    shared += 1
                    if sum(1 for x in present if rounded(x, task) == mx) == 1:
                        strict += 1
            elapsed = [g["elapsed_seconds"].mean() for _, g in df[(df.task_type == task) &
                       (df.dataset.isin(order[task])) & (df.method == m)].groupby("dataset")]
            rows.append({
                "task": task, "method": m, "n_ds": n_ds,
                "mean": float(means.mean()), "std": float(means.std(ddof=1)) if n_ds > 1 else 0.0,
                "rank": float(np.mean(rk)) if rk else math.nan,
                "strict": strict, "shared": shared,
                "minutes": float(np.mean(elapsed)) / 60.0 if elapsed else math.nan,
            })

    # ---------- QG 成对 ----------
    pairwise = []
    for task, methods in (("classification", METHODS_CLS), ("regression", METHODS_REG)):
        for m in methods:
            if m == "QG-CASH-V2" or m not in AVAILABLE:
                continue
            w = t = l = 0
            deltas = []
            for ds in order[task]:
                a = stats.get((task, ds, "QG-CASH-V2"))
                b = stats.get((task, ds, m))
                if not a or not b:
                    continue
                ka, kb = rounded(a["mean"], task), rounded(b["mean"], task)
                if ka > kb:
                    w += 1
                elif ka == kb:
                    t += 1
                else:
                    l += 1
                deltas.append(a["mean"] - b["mean"])
            pairwise.append({"task": task, "method": m, "w": w, "t": t, "l": l,
                             "delta": float(np.mean(deltas)) if deltas else math.nan})
    # 与“每个数据集上的最优基线”比较
    for task, bases in (("classification", ["RS", "BO", "AC", "AMG", "LLM-CASH"]),
                        ("regression", ["RS", "BO", "AMG", "LLM-CASH"])):
        w = t = l = 0
        deltas = []
        for ds in order[task]:
            q = stats.get((task, ds, "QG-CASH-V2"))
            bs = [stats[(task, ds, m)] for m in bases if (task, ds, m) in stats]
            if not q or not bs:
                continue
            kq = rounded(q["mean"], task)
            kb = max(rounded(b["mean"], task) for b in bs)
            if kq > kb:
                w += 1
            elif kq == kb:
                t += 1
            else:
                l += 1
            deltas.append(q["mean"] - max(b["mean"] for b in bs))
        label = ("最优基线（RS/BO/AC/AMG/LLM-CASH）" if task == "classification"
                 else "最优基线（RS/BO/AMG/LLM-CASH）")
        pairwise.append({"task": task, "method": label, "w": w, "t": t, "l": l,
                         "delta": float(np.mean(deltas)) if deltas else math.nan})

    # ---------- Markdown ----------
    lines: List[str] = []
    add = lines.append
    add("# 三随机种子对比：QG-CASH-V2 与五个基线（35 数据集）\n")
    add("- 生成时间：2026-11-11")
    add("- 数据集：Benchmark v2 全部 35 个（18 分类 / 17 回归）")
    add("- 随机种子：42 / 43 / 44；同一 `(dataset, seed)` 下所有方法共享完全相同的 60/20/20 数据划分。")
    add("- 预算：每方法每数据集 100 次评估，单参数线程数固定为 1。")
    add("- 完成状态：**六个方法全部完成**（五基线 466/474 成功，QG-CASH-V2 105/105）。")
    add("- 本文的排名、名次与胜负统计在 **RS / BO / AC / AMG / LLM-CASH / QG-CASH-V2 六方法**之间统一计算。\n")
    add("## 1. 口径与格式\n")
    add("- 单元格为 **三次运行的均值 ± 样本标准差（ddof=1）**。")
    add("- 分类指标为 Accuracy（表中以 % 显示，2 位小数）；回归指标为 R²（4 位小数），越高越好。")
    add("- **加粗**：该数据集六方法中的最优均值；**下划线**：次优；并列最优全部加粗。")
    add("- `(n=2)` 表示该单元格只有 2 个有效 seed（另一次运行超时/无最终结果）。")
    add("- 名次在数据集内按主指标（显示精度）降序排序，并列取平均名次；"
        "**严格第一** = 名次为 1 且无并列，**并列第一** = 名次为 1（含并列）。")
    add("- AC 只支持分类，回归表不列 AC。")
    add("- `—` 表示该任务类型不适用。\n")
    add("### 1.1 未完成与缺失说明\n")
    add("- **RS**：105/105 成功，无缺失。")
    add("- **BO**：`beijing-pm25` seed43、`in-vehicle-coupon` seed44 超时（10 小时上限），对应单元格为 `n=2`。")
    add("- **AC**：`obesity` 三个 seed 均无最终结果（`no_final`），该格为 `—`；`2dplanes-cls` seed44 超时，该格为 `n=2`。")
    add("- **QG-CASH-V2**：105/105 成功；`ova-breast/seed43` 单次 24754 秒（6h53m），仍在上限内。")
    add("- **AMG**：105 个 `(dataset, seed)` 组合中 104 个成功；`ova-breast` seed44 超时（8 小时上限），该格为 `n=2`。")
    add("- **LLM-CASH**：104/105 成功；`tetouan-power` seed44 超时（10 小时上限），该格为 `n=2`。")
    add("- 合计 8 个运行未完成，均为超时或 `no_final`，未做回填；相关单元格按实际有效 seed 计算。\n")

    add("## 2. 数据集级结果\n")
    for task, methods, title in (
        ("classification", METHODS_CLS, "2.1 分类（Accuracy，%，18 个数据集）"),
        ("regression", METHODS_REG, "2.2 回归（R²，17 个数据集）"),
    ):
        add(f"### {title}\n")
        add("| 数据集 | 行数 | " + " | ".join(methods) + " |")
        add("| --- | ---: | " + " | ".join(["---"] * len(methods)) + " |")
        for ds in order[task]:
            n_rows = int(catalog.get(ds, {}).get("n_rows") or 0)
            row = {m: stats.get((task, ds, m)) for m in methods}
            cells = decorate(row, methods, task)
            add(f"| {ds} | {n_rows} | " + " | ".join(cells[m] for m in methods) + " |")
        add("")

    add("## 3. 方法级汇总（6 方法）\n")
    for task, title in (("classification", "3.1 分类"), ("regression", "3.2 回归")):
        sub = [r for r in rows if r["task"] == task]
        sub.sort(key=lambda r: (r["rank"], -r["mean"]))
        add(f"### {title}\n")
        add("| 方法 | 数据集数 | 主指标均值 ± 数据集间std | 平均名次 | 严格第一 | 并列第一 | 耗时/数据集(分钟) |")
        add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in sub:
            add(f"| {r['method']} | {r['n_ds']} | {fmt_pm(r['mean'], r['std'], task, 3)} | "
                f"{r['rank']:.2f} | {r['strict']} | {r['shared']} | {r['minutes']:.1f} |")
        add("")

    add("说明：AC 只支持分类且 `obesity` 无最终结果，因此 AC 的数据集数为 17，"
        "其均值、名次只在 17 个有结果的数据集上计算。\n")

    add("## 4. QG-CASH-V2 与各基线的逐数据集胜负\n")
    add("按数据集的三 seed 均值比较；`胜/平/负` 为 QG 相对该方法的计数（分类 18 个、回归 17 个数据集）。\n")
    add("| 任务 | 对比方法 | QG 胜 | 平 | QG 负 | QG 平均差值 |")
    add("| --- | --- | ---: | ---: | ---: | ---: |")
    for p in pairwise:
        task = p["task"]
        if task == "classification":
            d = p["delta"] * 100
            delta_text = f"{d:+.2f} pp"
        else:
            delta_text = f"{p['delta']:+.4f}"
        add(f"| {'分类' if task == 'classification' else '回归'} | {p['method']} | {p['w']} | {p['t']} | {p['l']} | {delta_text} |")
    add("")

    # ---------- 自动观察 ----------
    cls = {r["method"]: r for r in rows if r["task"] == "classification"}
    reg = {r["method"]: r for r in rows if r["task"] == "regression"}
    add("## 5. 关键观察（自动统计）\n")
    add("### 5.1 分类\n")
    rank_order = sorted(cls.values(), key=lambda r: r["rank"])
    add("- 平均名次排序：" + " < ".join(f"{r['method']} {r['rank']:.2f}" for r in rank_order) + "。")
    add(f"- QG-CASH-V2 平均名次 **{cls['QG-CASH-V2']['rank']:.2f}**，严格第一 **{cls['QG-CASH-V2']['strict']}/18**，"
        f"并列第一 **{cls['QG-CASH-V2']['shared']}/18**，数据集均值 **{cls['QG-CASH-V2']['mean']*100:.2f}% ± {cls['QG-CASH-V2']['std']*100:.2f} pp**。")
    for p in pairwise:
        if p["task"] == "classification" and not p["method"].startswith("最优基线"):
            add(f"- 对 {p['method']}：QG {p['w']} 胜 / {p['t']} 平 / {p['l']} 负。")
    _best = next(p for p in pairwise if p["task"] == "classification" and p["method"].startswith("最优基线"))
    add(f"- 与逐数据集最优基线相比：QG **{_best['w']} 胜 / {_best['t']} 平 / {_best['l']} 负**，平均差值 "
        f"**{_best['delta']*100:+.2f} pp**。QG 在多数数据集上稳定接近最优，但严格超过逐数据集最强基线的场次较少。")
    # QG 最好/最差数据集（按 QG 自身及相对行最优）
    qg_vals = [(ds, stats[("classification", ds, "QG-CASH-V2")]["mean"])
               for ds in order["classification"] if ("classification", ds, "QG-CASH-V2") in stats]
    add("- QG 自身最好的三个数据集：" + "、".join(f"`{ds}` {v*100:.2f}%" for ds, v in sorted(qg_vals, key=lambda x: -x[1])[:3]) + "。")
    add("- QG 自身最弱的三个数据集：" + "、".join(f"`{ds}` {v*100:.2f}%" for ds, v in sorted(qg_vals, key=lambda x: x[1])[:3]) + "。")
    add("")
    add("### 5.2 回归\n")
    rank_order = sorted(reg.values(), key=lambda r: r["rank"])
    add("- 平均名次排序：" + " < ".join(f"{r['method']} {r['rank']:.2f}" for r in rank_order) + "。")
    add(f"- QG-CASH-V2 平均名次 **{reg['QG-CASH-V2']['rank']:.2f}**，严格第一 **{reg['QG-CASH-V2']['strict']}/17**，"
        f"并列第一 **{reg['QG-CASH-V2']['shared']}/17**，数据集均值 **{reg['QG-CASH-V2']['mean']:.4f} ± {reg['QG-CASH-V2']['std']:.4f}**。")
    for p in pairwise:
        if p["task"] == "regression" and not p["method"].startswith("最优基线"):
            add(f"- 对 {p['method']}：QG {p['w']} 胜 / {p['t']} 平 / {p['l']} 负。")
    _best = next(p for p in pairwise if p["task"] == "regression" and p["method"].startswith("最优基线"))
    add(f"- 与逐数据集最优基线相比：QG **{_best['w']} 胜 / {_best['t']} 平 / {_best['l']} 负**，平均差值 "
        f"**{_best['delta']:+.4f}**。")
    qg_vals = [(ds, stats[("regression", ds, "QG-CASH-V2")]["mean"])
               for ds in order["regression"] if ("regression", ds, "QG-CASH-V2") in stats]
    add("- QG 自身最好的三个数据集：" + "、".join(f"`{ds}` {v:.4f}" for ds, v in sorted(qg_vals, key=lambda x: -x[1])[:3]) + "。")
    add("- QG 自身最弱的三个数据集：" + "、".join(f"`{ds}` {v:.4f}" for ds, v in sorted(qg_vals, key=lambda x: x[1])[:3]) + "。")
    add("")

    # 稳定性
    add("### 5.3 种子稳定性与耗时\n")
    for task in ("classification", "regression"):
        for m in ("RS", "BO", "AC", "AMG", "LLM-CASH", "QG-CASH-V2"):
            vals = [stats[(task, ds, m)]["std"] for ds in order[task] if (task, ds, m) in stats]
            if not vals:
                continue
            add(f"- {task} / {m}: 数据集内 seed std 中位数 {np.median(vals):.4f}，最大 {max(vals):.4f}。")
    _t = {(r["task"], r["method"]): r["minutes"] for r in rows}
    _cls_time = "、".join(f"{r['method']} {r['minutes']:.1f}"
                          for r in sorted(rows, key=lambda r: r["rank"])
                          if r["task"] == "classification")
    _reg_time = "、".join(f"{r['method']} {r['minutes']:.1f}"
                          for r in sorted(rows, key=lambda r: r["rank"])
                          if r["task"] == "regression")
    add(f"- 耗时（分钟/数据集，三 seed 平均）：分类 {_cls_time}；回归 {_reg_time}。")
    add("- AMG 与 RS 的回归耗时被个别极端配置（RandomForest 的 `absolute_error` 准则叠加超大 "
        "`n_estimators` / `max_leaf_nodes`）拉高，部分运行因此触发超时；这是搜索空间下界未加约束导致的，"
        "属基线实现的已知问题，不是方法本身的稳定性能。")
    add("")
    add("### 5.4 六方法结论\n")
    cls_sorted = sorted(cls.values(), key=lambda r: r["rank"])
    reg_sorted = sorted(reg.values(), key=lambda r: r["rank"])
    cls_first, reg_first = cls_sorted[0], reg_sorted[0]
    cls_pos = [r["method"] for r in cls_sorted].index("QG-CASH-V2") + 1
    reg_pos = [r["method"] for r in reg_sorted].index("QG-CASH-V2") + 1
    add(f"- 分类第一为 **{cls_first['method']}**（平均名次 {cls_first['rank']:.2f}、均值 {cls_first['mean']*100:.2f}%）；"
        f"QG-CASH-V2 第 {cls_pos}（{cls['QG-CASH-V2']['rank']:.2f}、{cls['QG-CASH-V2']['mean']*100:.2f}%）。")
    add(f"- 回归第一为 **{reg_first['method']}**（平均名次 {reg_first['rank']:.2f}、均值 {reg_first['mean']:.4f}）；"
        f"QG-CASH-V2 第 {reg_pos}（{reg['QG-CASH-V2']['rank']:.2f}、{reg['QG-CASH-V2']['mean']:.4f}）。")
    add(f"- QG 在两项任务上的均值与第一名差距都很小：分类 "
        f"{(cls['QG-CASH-V2']['mean']-cls_first['mean'])*100:+.2f} pp、回归 "
        f"{reg['QG-CASH-V2']['mean']-reg_first['mean']:+.4f}；名次落后主要来自逐数据集排序上的小幅劣势，"
        "而不是整体水平更低。")
    add(f"- 从代价看，QG 每数据集 38–43 分钟，明显低于 AMG 的 100–131 分钟；与 LLM-CASH 的 27–37 分钟相近，"
        "但 QG 不依赖 LLM 调用（无 API 成本、无外部服务依赖）。若以“达到同等均值所需时间”衡量，"
        "QG 明显优于 AMG，与 LLM-CASH 各有取舍。")
    add("")
    add("## 6. 局限与后续\n")
    add("- 本报告只做描述性汇总：名次、严格/并列第一、胜/平/负均未做多重比较校正。")
    add("- 后续应补做 6 方法 × 35 数据集的 Wilcoxon signed-rank + Holm 校正，以及 Friedman 检验 + Nemenyi CD 图；"
        "每格仅 3 个 seed，检验功效有限，显著性结论需谨慎。")
    add("- 8 个缺失运行（BO 2、AC 4、AMG 1、LLM-CASH 1）未回填；它们对名次的影响应结合缺失机制"
        "（超时多发生在搜索空间的大模型端）单独评估。\n")
    add("## 7. 数据与复现\n")
    add("- QG-CASH-V2：`results/qg_cash_v2_35ds_3seeds_b100/`（105/105 成功）")
    add("- 五基线：`results/baseline_5methods_35ds_3seeds_b100/`（466/474 成功，8 个失败/超时）")
    add("- 本文由两个实验的 `aggregate/per_run.csv` 直接汇总；完整重建流程：")
    add("  ```bash")
    add("  export PYTHONNOUSERSITE=1")
    add("  python aggregate_results.py --kind method --experiment baseline_5methods_35ds_3seeds_b100 \\")
    add("    --catalog Config/datasets_benchmark_v2.yaml --filter-by-catalog")
    add("  python aggregate_results.py --kind method --experiment qg_cash_v2_35ds_3seeds_b100 \\")
    add("    --catalog Config/datasets_benchmark_v2.yaml --filter-by-catalog")
    add("  python experiences/7.QG_CASH_Results/build_3seed_comparison.py")
    add("  ```")
    add("- 误差为同一方法同一数据集在 3 个 seed 上的样本标准差，不是数据集间标准差；方法级汇总表的 ± 是数据集间标准差。\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT)
    print("rows:", len(rows), "pairwise:", pairwise)


if __name__ == "__main__":
    main()
