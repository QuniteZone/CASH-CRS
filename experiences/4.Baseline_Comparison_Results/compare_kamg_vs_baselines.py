#!/usr/bin/env python
"""把 KAMG-CASH 的多 seed 结果与 3-seed 基线合并成一张对比表。

输入（均为 ``aggregate_3seed/per_dataset_mean_pm_std.csv``）：
  - KAMG-CASH 实验（可能有 n_seeds < 3 的数据集）
  - 基线实验（RS / BO / AC / AMG / LLM-CASH，以及可选的 LB-MCTS；均为 3 seeds）

输出：一份 Markdown 报告，包含
  - 分类 / 回归逐数据集表：均值 ± 标准差，最优加粗、次优下划线；
  - KAMG 不足 3 seeds 的单元格加 ``†`` 标注并在脚注列出；
  - 方法级汇总：全 35 数据集 + 仅 KAMG 满 3 seeds 的“公平子集”；
  - 运行时间：单次墙钟均值/中位、累计时间、相对 KAMG 的倍率（读同目录
    ``timing_mean_pm_std.csv``，可用 ``--kamg-timing``/``--baseline-timing`` 覆盖）。

排名与加粗均基于显示值（四舍五入到 4 位小数），保证视觉上并列的单元格
标记一致。
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

BASELINE_METHODS = ["RS", "BO", "AC", "AMG", "LLM-CASH"]
ACTIVE_BASELINES = list(BASELINE_METHODS)
PRIMARY_METHOD = "KAMG-CASH"
PRIMARY_LABEL = "KAMG-CASH"
METHODS = [PRIMARY_METHOD] + ACTIVE_BASELINES
TASK_LABEL = {"classification": "分类（Accuracy，越高越好）",
              "regression": "回归（R²，越高越好）"}
TASK_SHORT = {"classification": "分类", "regression": "回归"}


def fmt_cell(row: Dict[str, Any] | None) -> str:
    if not row:
        return "-"
    mean = row["metric_mean"]
    std = row["metric_std"]
    n = int(row["n_seeds"])
    if n >= 2:
        text = f"{mean:.4f} ± {std:.4f}"
    else:
        text = f"{mean:.4f}"
    if n < 3:
        text += "†"
    return text


def mark(row: Dict[str, Any], best: float, second: float | None) -> str:
    text = fmt_cell(row)
    value = round(float(row["metric_mean"]), 4)
    if math.isclose(value, best, abs_tol=1e-12):
        return f"**{text}**"
    if second is not None and math.isclose(value, second, abs_tol=1e-12):
        return f"<u>{text}</u>"
    return text


def build_table(
    table: Dict[tuple[str, str], Dict[str, Any]],
    datasets: List[str],
    n_rows: Dict[str, int],
    methods: List[str],
) -> List[str]:
    lines = [
        "| 数据集 | 行数 | " + " | ".join(methods) + " |",
        "| --- | ---: | " + " | ".join(["---"] * len(methods)) + " |",
    ]
    for dataset in datasets:
        present = [(m, table[(dataset, m)]) for m in methods if (dataset, m) in table]
        if not present:
            continue
        values = sorted({round(float(r["metric_mean"]), 4) for _, r in present},
                        reverse=True)
        best = values[0]
        second = values[1] if len(values) > 1 else None
        cells = []
        for method in methods:
            row = table.get((dataset, method))
            cells.append(mark(row, best, second) if row else "-")
        lines.append(f"| {dataset} | {n_rows.get(dataset, 0)} | "
                     + " | ".join(cells) + " |")
    lines.append("")
    return lines


def build_summary(
    table: Dict[tuple[str, str], Dict[str, Any]],
    datasets_by_task: Dict[str, List[str]],
    methods: List[str],
    *,
    require_full_kamg: bool,
) -> List[str]:
    lines = [
        "| 方法 | 数据集数 | 主指标均值 ± 数据集间std | 平均名次 ± std | 最优次数 | 次优次数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = []
    for method in methods:
        metrics: List[float] = []
        ranks: List[float] = []
        best_n = second_n = 0
        for _task, datasets in datasets_by_task.items():
            for dataset in datasets:
                present = {m: table[(dataset, m)] for m in methods if (dataset, m) in table}
                row = present.get(method)
                if row is None:
                    continue
                metrics.append(float(row["metric_mean"]))
                values = sorted({round(float(r["metric_mean"]), 4)
                                 for r in present.values()}, reverse=True)
                value = round(float(row["metric_mean"]), 4)
                rank = 1 + sum(1 for v in values if v > value)
                ranks.append(float(rank))
                if math.isclose(value, values[0], abs_tol=1e-12):
                    best_n += 1
                elif len(values) > 1 and math.isclose(value, values[1], abs_tol=1e-12):
                    second_n += 1
        if not metrics:
            continue
        mean = sum(metrics) / len(metrics)
        std = (sum((m - mean) ** 2 for m in metrics) / (len(metrics) - 1)) ** 0.5 \
            if len(metrics) > 1 else 0.0
        rmean = sum(ranks) / len(ranks)
        rstd = (sum((r - rmean) ** 2 for r in ranks) / (len(ranks) - 1)) ** 0.5 \
            if len(ranks) > 1 else 0.0
        rows.append((rmean, method, len(metrics), mean, std, best_n, second_n))
    for rmean, method, n, mean, std, best_n, second_n in sorted(rows):
        lines.append(f"| {method} | {n} | {mean:.4f} ± {std:.4f} | "
                     f"{rmean:.2f} ± {rstd:.2f} | {best_n} | {second_n} |")
    lines.append("")
    return lines


def build_rank_section(
    table: Dict[tuple[str, str], Dict[str, Any]],
    datasets_by_task: Dict[str, List[str]],
    methods: List[str],
) -> List[str]:
    """每个方法的“第 k 名”次数分布，以及 KAMG 的逐数据集名次。"""
    lines = ["## 排名分布\n"]
    for task in ["classification", "regression"]:
        dist: Dict[str, Dict[int, int]] = {}
        kamg_rank: List[tuple[str, int, str, float]] = []
        max_rank = 0
        for dataset in datasets_by_task[task]:
            present = {m: table[(dataset, m)] for m in methods
                       if (dataset, m) in table}
            if not present:
                continue
            values = sorted({round(float(r["metric_mean"]), 4)
                             for r in present.values()}, reverse=True)
            max_rank = max(max_rank, len(values))
            for method, row in present.items():
                value = round(float(row["metric_mean"]), 4)
                rank = 1 + sum(1 for v in values if v > value)
                dist.setdefault(method, {}).setdefault(rank, 0)
                dist[method][rank] += 1
                if method == PRIMARY_METHOD:
                    top = [m for m, r in present.items()
                           if math.isclose(round(float(r["metric_mean"]), 4),
                                           values[0], abs_tol=1e-12)]
                    kamg_rank.append((dataset, rank, "/".join(top),
                                      value - values[0]))
        if not dist:
            continue
        header = " | ".join(f"第{k}" for k in range(1, max_rank + 1))
        lines.append(f"**{TASK_SHORT[task]}（{len(datasets_by_task[task])} 个数据集）**\n")
        lines.append(f"| 方法 | {header} | 平均名次 |")
        lines.append("| --- | " + " | ".join(["---:"] * max_rank) + " | ---: |")
        rows = []
        for method in methods:
            counts = dist.get(method)
            if not counts:
                continue
            total = sum(counts.values())
            mean_rank = sum(k * v for k, v in counts.items()) / total
            rows.append((mean_rank, method, counts, total))
        for mean_rank, method, counts, total in sorted(rows):
            cells = " | ".join(str(counts.get(k, 0)) if counts.get(k) else "-"
                               for k in range(1, max_rank + 1))
            lines.append(f"| {method} | {cells} | {mean_rank:.2f} |")
        lines.append("")
        lines.append(f"{PRIMARY_LABEL} 在{TASK_SHORT[task]}上的逐数据集名次：\n")
        lines.append("| 数据集 | 名次 | 该数据集最优方法 | 与最优差距 |")
        lines.append("| --- | ---: | --- | ---: |")
        for dataset, rank, top, gap in sorted(kamg_rank, key=lambda x: (x[1], x[0])):
            lines.append(f"| {dataset} | {rank} | {top} | {gap:+.4f} |")
        lines.append("")
    return lines


def build_significance(
    table: Dict[tuple[str, str], Dict[str, Any]],
    datasets_by_task: Dict[str, List[str]],
    methods: List[str],
) -> List[str]:
    """KAMG-CASH 与各基线的逐数据集配对 Wilcoxon 符号秩检验。"""
    try:
        from scipy.stats import wilcoxon
    except Exception:  # scipy 缺失时跳过本节
        return ["## 配对显著性检验\n", "> 未安装 scipy，跳过本节。\n"]

    lines = [f"## 配对显著性检验（{PRIMARY_LABEL} vs 各基线，逐数据集配对）\n"]
    lines.append("| 任务 | 对比 | 数据集数 | 胜/平/负 | 平均 Δ | Wilcoxon p |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for task in ["classification", "regression"]:
        for method in methods[1:]:
            pairs = []
            for dataset in datasets_by_task[task]:
                a = table.get((dataset, PRIMARY_METHOD))
                other = table.get((dataset, method))
                if a is None or other is None:
                    continue
                pairs.append(float(a["metric_mean"]) - float(other["metric_mean"]))
            if len(pairs) < 5:
                continue
            wins = sum(1 for d in pairs if d > 1e-12)
            losses = sum(1 for d in pairs if d < -1e-12)
            ties = len(pairs) - wins - losses
            nonzero = [d for d in pairs if abs(d) > 1e-12]
            try:
                p = wilcoxon(nonzero).pvalue
                p_text = f"{p:.3g}" if p >= 1e-3 else f"{p:.2e}"
            except Exception:
                p_text = "n/a"
            mean_delta = sum(pairs) / len(pairs)
            tag = "**" if p_text != "n/a" and float(p_text) < 0.05 else ""
            lines.append(f"| {TASK_SHORT[task]} | vs {method} | {len(pairs)} | "
                         f"{wins} / {ties} / {losses} | {mean_delta:+.4f} | "
                         f"{tag}{p_text}{tag} |")
    lines.append("")
    lines.append(f"- Δ 为同一数据集上 {PRIMARY_LABEL} 减该基线的均值差；"
                 "分类为 Accuracy，回归为 R²，正值表示 KAMG 更好。")
    lines.append("- 仅对非零差值做 Wilcoxon 符号秩检验；未做多重比较校正，"
                 "p 值应视为名义值。")
    lines.append("- 每个任务只有十几对样本，检验功效有限，"
                 "不显著不等于无差异。")
    lines.append("")
    return lines


def load(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise RuntimeError(f"{path} 为空")
    return frame


def build_timing(
    timing: pd.DataFrame,
    kamg_rows: pd.DataFrame,
    methods: List[str],
) -> List[str]:
    """运行时间小节：单次墙钟均值/中位、累计、相对 KAMG 的倍率。"""
    frame = timing[timing["method"].isin(methods)].copy()
    frame["minutes"] = frame["elapsed_seconds_mean"] / 60.0
    pivot = frame.pivot_table(index="dataset", columns="method", values="minutes")
    kamg = pivot.get(PRIMARY_METHOD)

    lines = ["## 运行时间（墙钟，含 LLM 调用与最终 refit/test）\n"]
    lines.append("| 方法 | 数据集数 | 单次均值 | 单次中位 | 全集×3seeds 累计"
                 " | KAMG/该方法 中位倍率 | KAMG 更快的数据集 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    rows = []
    for method in methods:
        group = frame[frame["method"] == method]
        if group.empty:
            continue
        total_h = group["elapsed_seconds_mean"].sum() * 3 / 3600.0
        if method == PRIMARY_METHOD or kamg is None:
            ratio, faster = "-", "-"
        else:
            pair = (kamg / pivot[method]).dropna()
            ratio = f"{pair.median():.2f}×"
            faster = f"{int((pair < 1).sum())}/{len(pair)}"
        rows.append((group["minutes"].mean(), method, len(group),
                     group["minutes"].median(), total_h, ratio, faster))
    for mean_min, method, n, med_min, total_h, ratio, faster in sorted(rows):
        lines.append(f"| {method} | {n} | {mean_min:.1f} min | {med_min:.1f} min | "
                     f"{total_h:.1f} h | {ratio} | {faster} |")
    lines.append("")

    slow = kamg_rows.nlargest(5, "elapsed_seconds_mean")
    lines.append(f"{PRIMARY_LABEL} 最慢的 5 个数据集（单次 = 一个 seed）：\n")
    lines.append("| 数据集 | 单次墙钟 |")
    lines.append("| --- | ---: |")
    for _, row in slow.iterrows():
        lines.append(f"| {row['dataset']} | {row['elapsed_seconds_mean'] / 3600:.1f} h "
                     f"（{row['elapsed_seconds_mean'] / 60:.0f} min） |")
    lines.append("")
    lines.append("- 单次墙钟 = 一个 (dataset, seed) 从开始到落盘的完整时间，"
                 "含数据加载、100 次评估、最终 refit 与测试集评估；"
                 f"{PRIMARY_LABEL} 的额外 LLM 往返时间也计入在内。")
    lines.append("- 同一数据集上各方法使用相同的数据划分与 100 次评估预算，"
                 "但模型配置不同，因此墙钟差异来自被选中的配置本身。")
    lines.append("- 所有运行并发执行（35 workers × 1 线程）；"
                 "`累计` 是串行等价的单进程时间之和，不是批次墙钟。")
    lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kamg", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kamg-timing", type=Path,
                        help="默认取 --kamg 同目录下的 timing_mean_pm_std.csv")
    parser.add_argument("--baseline-timing", type=Path,
                        help="默认取 --baseline 同目录下的 timing_mean_pm_std.csv")
    parser.add_argument("--method", default="KAMG-CASH",
                        help="主方法在聚合 CSV 的 method 列；V8 用 KAMG-CASH-v8")
    parser.add_argument("--label", default=None,
                        help="报告中的主方法名称；默认与 --method 相同")
    parser.add_argument("--extra-baselines", default="",
                        help="额外基线方法（逗号分隔），例如 LB-MCTS；需在合并后的基线 CSV 中")
    parser.add_argument("--kamg-experiment", default="kamg_cash_35ds_3seeds_b100")
    parser.add_argument("--baseline-experiment",
                        default="baseline_5methods_35ds_3seeds_b100")
    parser.add_argument("--drop-datasets", default="",
                        help="逗号分隔的数据集名，从报告中剔除；只影响本报告，"
                             "不改动任何运行或聚合结果")
    parser.add_argument("--subset-note", default="",
                        help="写入报告头部的子集说明（剔除依据等）")
    args = parser.parse_args()

    global PRIMARY_METHOD, PRIMARY_LABEL, METHODS, ACTIVE_BASELINES
    PRIMARY_METHOD = str(args.method)
    PRIMARY_LABEL = str(args.label or args.method)
    extras = [item.strip() for item in str(args.extra_baselines).split(",")
              if item.strip()]
    ACTIVE_BASELINES = list(BASELINE_METHODS) + [
        name for name in extras if name not in BASELINE_METHODS]
    METHODS = [PRIMARY_METHOD] + list(ACTIVE_BASELINES)

    kamg = load(args.kamg)
    baseline = load(args.baseline)
    dropped = [d.strip() for d in args.drop_datasets.split(",") if d.strip()]
    if dropped:
        kamg = kamg[~kamg["dataset"].astype(str).isin(dropped)]
        baseline = baseline[~baseline["dataset"].astype(str).isin(dropped)]
    frame = pd.concat([kamg, baseline], ignore_index=True)
    frame = frame[frame["method"].isin(METHODS)]

    table: Dict[tuple[str, str], Dict[str, Any]] = {}
    for _, row in frame.iterrows():
        key = (str(row["dataset"]), str(row["method"]))
        # 若同一 (dataset, method) 出现两次，保留 n_seeds 更大的记录。
        old = table.get(key)
        if old is None or int(row["n_seeds"]) > int(old["n_seeds"]):
            table[key] = row.to_dict()

    n_rows = (frame.drop_duplicates("dataset")
              .set_index("dataset")["n_rows"].astype(int).to_dict())
    datasets_by_task: Dict[str, List[str]] = {}
    for task in ["classification", "regression"]:
        subset = frame[frame["task_type"] == task].drop_duplicates("dataset")
        ordered = subset.sort_values(["n_rows", "dataset"],
                                     ascending=[False, True])["dataset"].astype(str)
        datasets_by_task[task] = ordered.tolist()

    kamg_partial = sorted(
        str(row["dataset"]) for _, row in kamg.iterrows()
        if int(row["n_seeds"]) < 3
    )
    full_kamg = sorted(
        str(row["dataset"]) for _, row in kamg.iterrows()
        if int(row["n_seeds"]) == 3
    )
    n_kamg_runs = int(kamg["n_seeds"].sum())
    all_datasets = set(datasets_by_task["classification"]) | set(
        datasets_by_task["regression"])
    missing = sorted(all_datasets - set(kamg["dataset"].astype(str)))

    lines: List[str] = []
    scope = "阶段性报告" if missing or kamg_partial else "最终报告"
    lines.append(f"# {PRIMARY_LABEL} 与 {len(ACTIVE_BASELINES)} 个 3-seed 基线对比（{scope}）\n")
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    n_datasets = len(set(kamg["dataset"].astype(str)))
    if dropped:
        lines.append(f"- **数据集子集**：本报告只含 {n_datasets} 个数据集；"
                     + "、".join(f"`{d}`" for d in dropped)
                     + f"（共 {len(dropped)} 个）已从 35 个基准数据集中剔除")
        if args.subset_note:
            lines.append(f"- **剔除依据**：{args.subset_note}")
        lines.append("- **口径提醒**：这是非完整的基准子集，不能与"
                     "“35 个数据集全量”口径直接并列；全量结果见同目录 "
                     "`report_KAMG_vs_5baselines_35ds_105runs.md`。")
    lines.append(f"- {PRIMARY_LABEL} 实验：`{args.kamg_experiment}`，"
                 f"已成功 {n_kamg_runs} 次运行 / {n_kamg_runs} 个 "
                 f"(dataset, seed) 任务")
    baseline_names = " / ".join(ACTIVE_BASELINES)
    lines.append(f"- 基线：{baseline_names}；五基线实验 `{args.baseline_experiment}`"
                 f"（{n_datasets} 数据集 × 3 seeds；个别单元格因运行失败只有 2 seeds），"
                 "LB-MCTS 来自独立实验并合并到同一张表。")
    lines.append("- 单元格：**均值 ± 标准差**（seed 间样本标准差，ddof=1）；"
                 "分类指标 Accuracy，回归指标 R²，均为越高越好。")
    lines.append("- **粗体** = 该数据集最优；<u>下划线</u> = 次优；并列最优全部加粗。")
    lines.append("- `†` = 该单元格不足 3 个 seed，其均值只基于已完成的 seed。")
    lines.append("")
    partial_cells = []
    for (dataset, method), row in sorted(table.items()):
        if int(row["n_seeds"]) < 3:
            partial_cells.append((dataset, method, row))
    if partial_cells:
        lines.append("**不足 3 seeds 的单元格：**\n")
        for dataset, method, row in partial_cells:
            lines.append(f"- `{dataset}` / {method}：n_seeds = {int(row['n_seeds'])}"
                         f"（seeds: {row['seeds']}）")
        lines.append("")
    if missing:
        lines.append(f"**{PRIMARY_LABEL} 完全没有结果的数据集：** "
                     + ", ".join(f"`{d}`" for d in missing) + "\n")

    for task in ["classification", "regression"]:
        lines.append(f"## {TASK_LABEL[task]}\n")
        lines.extend(build_table(
            table, datasets_by_task[task], n_rows, METHODS))

    lines.append(f"## 方法级汇总（参与比较的 {n_datasets} 个数据集，"
                 f"{PRIMARY_LABEL} 用可用 seeds）\n")
    lines.extend(build_summary(table, datasets_by_task, METHODS,
                               require_full_kamg=False))
    if kamg_partial:
        lines.append(f"> 注：该汇总中 {PRIMARY_LABEL} 的部分数据集只有 1–2 个 seed，"
                     "与其他方法的 3-seed 均值不完全同口径，仅作参考；"
                     "公平对比见下一节。\n")
    else:
        lines.append(f"> 注：{PRIMARY_LABEL} 在本报告的 {n_datasets} 个数据集上均为 3 seeds；"
                     "覆盖差异只来自基线侧的 2-seed 单元格，公平对比见下一节。\n")

    full_set = set(full_kamg)
    # 真正同口径：KAMG 有 3 seeds，且该数据集上所有出现的方法都有 3 seeds。
    strict_fair = set()
    for task, ds in datasets_by_task.items():
        for dataset in ds:
            if dataset not in full_set:
                continue
            present = [table[(dataset, m)] for m in METHODS
                       if (dataset, m) in table]
            if present and all(int(r["n_seeds"]) == 3 for r in present):
                strict_fair.add(dataset)
    fair_by_task = {task: [d for d in ds if d in strict_fair]
                    for task, ds in datasets_by_task.items()}
    excluded = sorted(full_set - strict_fair)
    lines.append(f"## 方法级汇总（公平子集：全单元格 3 seeds 的 "
                 f"{len(strict_fair)} 个数据集）\n")
    lines.extend(build_summary(table, fair_by_task, METHODS,
                               require_full_kamg=True))
    fair_note = ("> 注：公平子集中每个方法的每个单元格都恰好 3 seeds"
                 "（AC 只支持分类，回归不参与 AC 的比较）")
    fair_note += ("；但它是在人工剔除后的子集上再取的子集，"
                  "不能当作与基线论文口径可比的汇总。" if dropped
                  else "；这是目前唯一可直接与基线论文口径对比的汇总。")
    lines.append(fair_note)
    if excluded:
        lines.append(f"> 从 {PRIMARY_LABEL} 满 3 seeds 的 {len(full_kamg)} 个数据集中再剔除 "
                     + "、".join(f"`{d}`" for d in excluded)
                     + "（基线侧有 2-seed 单元格）。")
    lines.append("")

    lines.extend(build_rank_section(table, datasets_by_task, METHODS))
    lines.extend(build_significance(table, datasets_by_task, METHODS))

    kamg_timing = args.kamg_timing or (args.kamg.parent / "timing_mean_pm_std.csv")
    baseline_timing = (args.baseline_timing
                       or (args.baseline.parent / "timing_mean_pm_std.csv"))
    if kamg_timing.exists() and baseline_timing.exists():
        timing = pd.concat([load(kamg_timing), load(baseline_timing)],
                           ignore_index=True)
        if dropped:
            timing = timing[~timing["dataset"].astype(str).isin(dropped)]
        lines.extend(build_timing(timing, kamg, METHODS))
    else:
        lines.append("## 运行时间\n")
        lines.append(f"> 未找到 timing 文件（{kamg_timing.name} / "
                     f"{baseline_timing.name}），跳过本节。\n")

    lines.append("## 口径说明\n")
    lines.append("- 所有方法共享同一 60/20/20 数据划分（`split_seed = seed + fold`，fold=0），"
                 "测试集只在最终配置上评估一次。")
    lines.append(f"- {PRIMARY_LABEL}：前 50 条 CASH-CRS 队列严格按序 + 10 轮 × 5 条 LLM 配置，"
                 "共 100 次评估；无晋级门，按验证集 J 选最优后重训测试。")
    lines.append(f"- 基线：{' / '.join(ACTIVE_BASELINES)}，100 次评估，3 seeds（额外基线为独立实验）。")
    lines.append("- 五基线中 AC 只支持分类，因此回归表无 AC 列。")
    lines.append("- 排名与加粗基于显示值（4 位小数），显示值并列的单元格标记一致。")
    lines.append("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"写入 {args.output}")
    print(f"{PRIMARY_LABEL} 已成功 {n_kamg_runs} 次；满 3 seeds 数据集 {len(full_kamg)} 个；"
          f"部分 seeds 数据集 {len(kamg_partial)} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
