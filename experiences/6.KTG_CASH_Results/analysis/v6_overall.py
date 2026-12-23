#!/usr/bin/env python
"""KTG-CASH v6（两阶段 50/50 + 晋级门）在 35 数据集上的整体对照。

主表只对照**五个基本基线**（RS / BO / AC / AMG / LLM-CASH）——这是用户
指定的口径；CASH-CRS(新) 与 P7'@100 作为参考行单列，不参与主排名。

名次口径（与既有报告一致）：
  * 分类按 accuracy、回归按 R²，两者都是越高越好，``rank`` 降序；
  * 并列取平均名次（``method="average"``）；
  * 回归没有 AC（该实现只支持分类），故回归是 5 方排名。

输出（``analysis/v6_overall/``）：
  * ``per_dataset.csv``     逐数据集全部分数 + 名次 + 门控决策；
  * ``summary.csv``         分任务平均名次 / 严格第一 / 均值（主口径 + 参考口径）；
  * ``pairwise.csv``        v6 对每个基线的胜/平/负、均值差、Wilcoxon（Holm）；
  * ``gate_report.csv``     每个数据集晋级门是否生效、是否回退、族是否改变；
  * ``v6_overall.md``       可直接读的报告。

用法（项目根目录）::

    PYTHONPATH=Methods/_shared python3 \\
        experiences/6.KTG_CASH_Results/analysis/v6_overall.py
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

EXPERIENCE = Path(__file__).resolve().parents[1]
WIDE = EXPERIENCE / "analysis" / "v43_vs_all" / "v43_vs_all_wide.csv"
OUT = Path(__file__).resolve().parent / "v6_overall"

V6_RUNS = "ktg_v6_full_35ds_b100"
P7_RUNS = "ktg_p7_llm_primary_35ds_b100"

BASELINES = ["RS", "BO", "AC", "AMG", "LLM-CASH"]
REFERENCE = ["CASH-CRS(新)", "P7'@100", "v6@100"]
ARM = "v6@100"


# ── 读结果 ────────────────────────────────────────────────────────────
def _latest_paths(runs: str, suffix: str) -> list[str]:
    """每个数据集只取**编号最大**的 attempt。

    ``--force`` 重跑会在已有 attempt 之上新建 attempt_N，被叫停的旧批次结果
    仍然留在磁盘上。若按 ``attempt_*`` 全量匹配，同一数据集会出现两行，
    名次与胜负统计都会被静默污染。
    """
    pattern = (EXPERIENCE / "runs" / runs / "KTG-CASH" / "*" / "seed_42"
               / "attempt_*" / "result" / suffix)
    latest: dict[str, tuple[int, str]] = {}
    for path in glob.glob(str(pattern)):
        parts = Path(path).parts
        dataset = parts[-5]
        try:
            attempt = int(parts[-3].rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if dataset not in latest or attempt > latest[dataset][0]:
            latest[dataset] = (attempt, path)
    return [path for _, path in sorted(latest.values())]


def load_arm(runs: str) -> pd.DataFrame:
    rows = []
    for path in _latest_paths(runs, "*.final.csv.gz"):
        dataset = path.split("/")[-5]
        with gzip.open(path, "rt") as stream:
            record = list(csv.DictReader(stream))[0]
        task = record["task_type"]
        rows.append({
            "dataset": dataset, "task_type": task,
            "value": float(record["accuracy"] if task == "classification"
                           else record["r2"]),
            "algorithm": record.get("algorithm"),
            "n_evals": int(float(record.get("n_evals") or 0)),
            "validation_score": float(record.get("validation_score") or "nan"),
        })
    return pd.DataFrame(rows)


def load_gate(runs: str) -> pd.DataFrame:
    """从 recommendation.json 里取晋级门与 FREE 账本。"""
    rows = []
    for path in _latest_paths(runs, "*.recommendation.json"):
        dataset = path.split("/")[-5]
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        gate = payload.get("selection_gate") or {}
        diag = payload.get("diagnostics") or {}
        stage = diag.get("second_stage_config_optimization") or {}
        progress = stage.get("progress") or {}
        free_log = stage.get("free_log") or []
        accepted = [row for row in free_log
                    if row.get("status") == "accepted"]
        rows.append({
            "dataset": dataset,
            "gate_active": bool(gate),
            "gate_reverted": bool(gate.get("reverted")),
            "gate_accepted": bool(gate.get("accepted")),
            "margin": gate.get("margin"),
            "floor_cost": gate.get("floor_cost"),
            "stage_b_best_cost": gate.get("stage_b_best_cost"),
            "threshold": gate.get("threshold"),
            "floor_family": gate.get("floor_family"),
            "stage_b_family": gate.get("stage_b_family"),
            "n_stage_a": gate.get("n_stage_a"),
            "n_evals": progress.get("served"),
            "queue_size": progress.get("queue_size"),
            "free_calls": len(free_log),
            "free_accepted": len(accepted),
            "free_family_switch": sum(1 for row in free_log
                                      if row.get("family_switch")),
            "free_changed_median": (statistics.median(
                [int(row.get("n_changed") or 0) for row in accepted])
                if accepted else None),
        })
    return pd.DataFrame(rows)


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(pvalues) - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def ranks_for(frame: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    out = []
    for task in ("classification", "regression"):
        mask = frame["task_type"] == task
        # 回归没有 AC（该实现只支持分类）：该任务内整列为空的方法不参与排名，
        # 否则 pandas 会把 AC 的 rank 记成 NaN、被误算成“从未第一”。
        usable = [method for method in methods
                  if frame.loc[mask, method].notna().any()]
        block = frame.loc[mask, usable]
        block_ranks = block.rank(axis=1, ascending=False, method="average")
        for method in usable:
            out.append(pd.DataFrame({
                "dataset": frame.loc[mask, "dataset"],
                "task_type": task, "method": method,
                "rank": block_ranks[method].values,
            }))
    return pd.concat(out, ignore_index=True)


def summarize(common: pd.DataFrame, methods: list[str],
              label: str) -> pd.DataFrame:
    long = ranks_for(common, methods)
    summary = (long.groupby(["task_type", "method"], as_index=False)
               .agg(n=("rank", "size"), mean_rank=("rank", "mean")))
    firsts = []
    means = []
    for task in ("classification", "regression"):
        mask = common["task_type"] == task
        usable = [method for method in methods
                  if common.loc[mask, method].notna().any()]
        block = common.loc[mask, usable]
        best = block.max(axis=1)
        for method in usable:
            firsts.append({"task_type": task, "method": method,
                           "strict_first": int((block[method] >= best - 1e-4).sum())})
            means.append({"task_type": task, "method": method,
                          "mean_value": float(common.loc[mask, method].mean())})
    summary = summary.merge(pd.DataFrame(firsts), on=["task_type", "method"])
    summary = summary.merge(pd.DataFrame(means), on=["task_type", "method"])
    summary.insert(0, "board", label)
    return summary.sort_values(["task_type", "mean_rank"])


def pairwise(common: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in ("classification", "regression"):
        mask = common["task_type"] == task
        for method in BASELINES:
            diff = (common.loc[mask, ARM] - common.loc[mask, method]).values
            diff = diff[np.isfinite(diff)]
            if len(diff) < 5:
                continue
            try:
                _, pvalue = wilcoxon(diff, zero_method="wilcox",
                                     alternative="two-sided")
            except ValueError:
                pvalue = 1.0
            rows.append({
                "arm": ARM, "task_type": task, "method": method,
                "n": len(diff),
                "wins": int((diff > 1e-12).sum()),
                "ties": int((np.abs(diff) <= 1e-12).sum()),
                "losses": int((diff < -1e-12).sum()),
                "mean_diff": float(diff.mean()),
                "median_diff": float(np.median(diff)),
                "p_raw": float(pvalue),
            })
    frame = pd.DataFrame(rows)
    for task in ("classification", "regression"):
        mask = frame["task_type"] == task
        frame.loc[mask, "p_holm"] = holm(
            frame.loc[mask, "p_raw"].tolist())
    return frame


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wide = pd.read_csv(WIDE)

    v6 = load_arm(V6_RUNS).rename(columns={"value": ARM,
                                           "algorithm": f"{ARM}_family",
                                           "n_evals": f"{ARM}_n_evals",
                                           "validation_score": f"{ARM}_val"})
    p7 = load_arm(P7_RUNS).rename(columns={"value": "P7'@100"})
    frame = wide.merge(v6, on=["dataset", "task_type"], how="left")
    frame = frame.merge(p7[["dataset", "P7'@100"]], on="dataset", how="left")
    frame = frame.merge(load_gate(V6_RUNS), on="dataset", how="left")

    common = frame.dropna(subset=[ARM]).copy()
    print(f"v6 数据集: {len(common)} / {len(frame)}")

    summary_main = summarize(common, BASELINES + [ARM], "五基线口径")
    summary_ref = summarize(
        common, BASELINES + ["CASH-CRS(新)", "P7'@100", ARM], "参考口径")
    summary = pd.concat([summary_main, summary_ref], ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False)

    tests = pairwise(common)
    tests.to_csv(OUT / "pairwise.csv", index=False)

    gate = frame[["dataset", "task_type", f"{ARM}_family", "gate_active",
                  "gate_reverted", "gate_accepted", "margin", "floor_cost",
                  "stage_b_best_cost", "threshold", "floor_family",
                  "stage_b_family", "n_stage_a", "queue_size", "free_calls",
                  "free_accepted", "free_family_switch",
                  "free_changed_median"]].copy()
    gate.to_csv(OUT / "gate_report.csv", index=False)
    frame.to_csv(OUT / "per_dataset.csv", index=False)

    # ── Markdown ──
    n_cls = int((common["task_type"] == "classification").sum())
    n_reg = int((common["task_type"] == "regression").sum())
    lines = ["# KTG-CASH v6（两阶段 50/50 + 晋级门）整体对照", "",
             f"数据集 {len(common)} 个（分类 {n_cls} / 回归 {n_reg}）。"
             "主表只对照五个基本基线；CASH-CRS 与 P7' 单列为参考。", ""]

    for label, frame_summary in (("主表：v6 vs 五个基本基线", summary_main),
                                 ("参考：加入 CASH-CRS(新) 与 P7'@100",
                                  summary_ref)):
        lines.append(f"## {label}")
        lines.append("")
        for task, title in (("classification", "分类（accuracy）"),
                            ("regression", "回归（R²）")):
            block = frame_summary[frame_summary.task_type == task]
            if block.empty:
                continue
            lines.append(f"### {title}")
            lines.append("")
            lines.append("| 方法 | n | 平均名次 | 严格第一 | 均值 |")
            lines.append("|---|---|---|---|---|")
            for _, row in block.iterrows():
                lines.append(f"| {row.method} | {int(row.n)} | "
                             f"{row.mean_rank:.3f} | {int(row.strict_first)} | "
                             f"{row.mean_value:.5f} |")
            lines.append("")

    lines.append("## v6 对基线的配对检验（Wilcoxon，任务内 Holm）")
    lines.append("")
    lines.append("| 任务 | 对照 | 胜/平/负 | 均值差 | 中位差 | p_holm |")
    lines.append("|---|---|---|---|---|---|")
    for _, row in tests.iterrows():
        lines.append(f"| {row.task_type[:4]} | {row.method} | "
                     f"{int(row.wins)}/{int(row.ties)}/{int(row.losses)} | "
                     f"{row.mean_diff:+.5f} | {row.median_diff:+.5f} | "
                     f"{row.p_holm:.4g} |")
    lines.append("")

    active = gate[gate.gate_active.fillna(False).astype(bool)]
    reverted = gate[gate.gate_reverted.fillna(False).astype(bool)]
    switched = active[active.floor_family.astype(str)
                      != active.stage_b_family.astype(str)]
    lines.append("## 晋级门")
    lines.append("")
    lines.append(f"- 门控生效（分类）：{len(active)} / "
                 f"{n_cls} 个分类数据集")
    lines.append(f"- 回退到队列最优：{len(reverted)} / {len(active)}")
    lines.append(f"- Stage B 换族：{len(switched)} / {len(active)}")
    if len(reverted):
        lines.append("- 回退的数据集：" + "、".join(
            sorted(reverted.dataset.tolist())))
    lines.append("")
    lines.append("| 数据集 | 队列最优族 | Stage B 最优族 | 回退 | 队列最优损失 | "
                 "Stage B 损失 |")
    lines.append("|---|---|---|---|---|---|")
    for _, row in active.sort_values("dataset").iterrows():
        lines.append(f"| {row.dataset} | {row.floor_family} | "
                     f"{row.stage_b_family} | "
                     f"{'是' if row.gate_reverted else '否'} | "
                     f"{row.floor_cost:.5f} | {row.stage_b_best_cost:.5f} |")
    lines.append("")

    lines.append("## FREE 通道")
    lines.append("")
    lines.append("| 数据集 | 调用 | 接受 | 接受率 | 换族 | 改动中位 |")
    lines.append("|---|---|---|---|---|---|")
    for _, row in gate.sort_values("dataset").iterrows():
        calls = row.free_calls
        if pd.isna(calls):
            # 还没跑完的数据集没有 recommendation.json，整行是 NaN。
            lines.append(f"| {row.dataset} | — | — | — | — | — |")
            continue
        rate = (row.free_accepted / calls) if calls else float("nan")
        lines.append(f"| {row.dataset} | {int(calls)} | "
                     f"{int(row.free_accepted)} | {rate:.3f} | "
                     f"{int(row.free_family_switch)} | "
                     f"{row.free_changed_median} |")
    lines.append("")
    (OUT / "v6_overall.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
