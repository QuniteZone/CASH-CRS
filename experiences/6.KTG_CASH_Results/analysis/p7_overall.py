#!/usr/bin/env python
"""P7（FREE 通道）在 35 数据集上的整体对照。

把 ``P7'@100`` / ``P7''@100`` 两个臂并入既有的八方法宽表，输出：

- ``summary.csv``：分任务的平均名次、严格第一名次数、均值；
- ``wilcoxon.csv``：各 P7 臂对其余方法的配对 Wilcoxon（任务内 Holm 校正）；
- ``per_dataset.csv``：逐数据集分数；
- ``free_mechanism.csv``：FREE 通道的接受率、改动参数数、族切换；
- ``p7_overall.md``：可直接读的整体报告。

名次只在**共同数据集**上计算（P7' 因 apartment-rent 超时缺 1 个数据集），
分类按 accuracy、回归按 R² 分别排名，并列取平均名次。
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

EXPERIENCE = Path(__file__).resolve().parents[1]
WIDE = EXPERIENCE / "analysis" / "v43_vs_all" / "v43_vs_all_wide.csv"
OUT = Path(__file__).resolve().parent / "p7_overall"

ARMS = {
    "P7'@100": "ktg_p7_llm_primary_35ds_b100",
    "P7''@100": "ktg_p7b_free_all_families_35ds_b100",
}
BASELINES = ["RS", "BO", "AC", "AMG", "LLM-CASH", "CASH-CRS(新)",
             "KT-CASH", "KTG-CASH(v4.3)"]
RANKED = BASELINES + list(ARMS)


def load_arm(runs: str) -> pd.DataFrame:
    pattern = (EXPERIENCE / "runs" / runs / "KTG-CASH" / "*" / "seed_42"
               / "attempt_*" / "result" / "*.final.csv.gz")
    rows = []
    for path in sorted(glob.glob(str(pattern))):
        dataset = path.split("/")[-5]
        import csv as _csv
        import gzip
        with gzip.open(path, "rt") as stream:
            record = list(_csv.DictReader(stream))[0]
        task = record["task_type"]
        rows.append({
            "dataset": dataset, "task_type": task,
            "value": float(record["accuracy"] if task == "classification"
                           else record["r2"]),
            "n_evals": int(float(record["n_evals"])),
        })
    return pd.DataFrame(rows)


def free_mechanism(runs: str) -> dict:
    status: dict[str, int] = {}
    changed: list[int] = []
    switches = 0
    calls = 0
    datasets = 0
    for path in sorted(glob.glob(str(
            EXPERIENCE / "runs" / runs / "KTG-CASH" / "*" / "seed_42"
            / "attempt_*" / "result" / "*.recommendation.json"))):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        stage = (payload.get("recommendation") or {}).get(
            "second_stage_config_optimization") or {}
        if "free_log" not in stage:
            continue
        datasets += 1
        for row in stage.get("free_log") or []:
            calls += 1
            key = row.get("status") or "unknown"
            status[key] = status.get(key, 0) + 1
            if key == "accepted":
                changed.append(int(row.get("n_changed") or 0))
                switches += 1 if row.get("family_switch") else 0
    return {
        "datasets": datasets, "calls": calls, "accepted": status.get("accepted", 0),
        "accept_rate": (status.get("accepted", 0) / calls) if calls else float("nan"),
        "status": status, "changed_median": statistics.median(changed) if changed else None,
        "changed_min": min(changed) if changed else None,
        "changed_max": max(changed) if changed else None,
        "changed_ge3": sum(1 for value in changed if value >= 3),
        "n_accepted": len(changed), "family_switch": switches,
    }


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(pvalues) - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wide = pd.read_csv(WIDE)
    wide = wide.rename(columns={"KTG-CASH(v4.3)": "KTG-CASH(v4.3)"})

    for name, runs in ARMS.items():
        arm = load_arm(runs).rename(columns={"value": name})
        wide = wide.merge(arm[["dataset", name]], on="dataset", how="left")

    common = wide.dropna(subset=list(ARMS)).copy()
    print(f"共同数据集: {len(common)} / {len(wide)}")

    # 逐数据集名次（任务内、并列平均），再按方法展开成长表
    rank_long = []
    for task in ("classification", "regression"):
        mask = common["task_type"] == task
        block = common.loc[mask, RANKED]
        block_ranks = block.rank(axis=1, ascending=False, method="average")
        for method in RANKED:
            rank_long.append(pd.DataFrame({
                "dataset": common.loc[mask, "dataset"],
                "task_type": task, "method": method,
                "rank": block_ranks[method].values,
            }))
    rank_long = pd.concat(rank_long, ignore_index=True)

    summary = (rank_long.groupby(["task_type", "method"], as_index=False)
               .agg(n=("rank", "size"), mean_rank=("rank", "mean")))
    # 严格第一名次数
    firsts = []
    for task in ("classification", "regression"):
        mask = common["task_type"] == task
        block = common.loc[mask, RANKED]
        best = block.max(axis=1)
        for method in RANKED:
            firsts.append({"task_type": task, "method": method,
                           "strict_first": int(
                               ((block[method] >= best - 1e-4)).sum())})
    firsts = pd.DataFrame(firsts)
    summary = summary.merge(firsts, on=["task_type", "method"])
    means = []
    for task in ("classification", "regression"):
        mask = common["task_type"] == task
        for method in RANKED:
            means.append({"task_type": task, "method": method,
                          "mean_value": float(common.loc[mask, method].mean())})
    summary = summary.merge(pd.DataFrame(means), on=["task_type", "method"])
    summary = summary.sort_values(["task_type", "mean_rank"])
    summary.to_csv(OUT / "summary.csv", index=False)

    # Wilcoxon：每个 P7 臂 vs 其余方法（任务内配对，Holm）
    rows = []
    for arm in ARMS:
        for task in ("classification", "regression"):
            mask = common["task_type"] == task
            for method in BASELINES:
                diff = (common.loc[mask, arm] - common.loc[mask, method]).values
                diff = diff[np.isfinite(diff)]
                if len(diff) < 5:
                    continue
                try:
                    stat, pvalue = wilcoxon(diff, zero_method="wilcox",
                                            alternative="two-sided")
                except ValueError:
                    pvalue = 1.0
                rows.append({
                    "arm": arm, "task_type": task, "method": method,
                    "n": len(diff),
                    "wins": int((diff > 1e-12).sum()),
                    "ties": int((np.abs(diff) <= 1e-12).sum()),
                    "losses": int((diff < -1e-12).sum()),
                    "mean_diff": float(diff.mean()),
                    "p_raw": float(pvalue),
                })
    tests = pd.DataFrame(rows)
    for arm in ARMS:
        for task in ("classification", "regression"):
            mask = (tests["arm"] == arm) & (tests["task_type"] == task)
            tests.loc[mask, "p_holm"] = holm(
                tests.loc[mask, "p_raw"].tolist())
    tests.to_csv(OUT / "wilcoxon.csv", index=False)

    common.to_csv(OUT / "per_dataset.csv", index=False)
    mech = []
    for arm, runs in ARMS.items():
        record = {"arm": arm, **free_mechanism(runs)}
        mech.append(record)
    pd.DataFrame(mech).to_csv(OUT / "free_mechanism.csv", index=False)

    # Markdown 报告
    lines = ["# P7 整体对照（FREE 通道，预算 100）", ""]
    lines.append(f"共同数据集 {len(common)} 个（P7' 因 apartment-rent 超时缺 1 个）。")
    lines.append("")
    for task, label in (("classification", "分类（accuracy）"),
                        ("regression", "回归（R²）")):
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| 方法 | n | 平均名次 | 严格第一 | 均值 |")
        lines.append("|---|---|---|---|---|")
        for _, row in summary[summary.task_type == task].iterrows():
            lines.append(f"| {row.method} | {int(row.n)} | "
                         f"{row.mean_rank:.3f} | {int(row.strict_first)} | "
                         f"{row.mean_value:.5f} |")
        lines.append("")
    lines.append("## P7 相对各方法的 Wilcoxon（Holm 校正后 p）")
    lines.append("")
    lines.append("| 臂 | 任务 | 对照 | 胜/平/负 | 均值差 | p_holm |")
    lines.append("|---|---|---|---|---|---|")
    for _, row in tests.iterrows():
        lines.append(f"| {row.arm} | {row.task_type[:4]} | {row.method} | "
                     f"{int(row.wins)}/{int(row.ties)}/{int(row.losses)} | "
                     f"{row.mean_diff:+.5f} | {row.p_holm:.4g} |")
    lines.append("")
    lines.append("## FREE 机制")
    lines.append("")
    lines.append("| 臂 | 数据集 | 调用 | 接受 | 接受率 | 改动中位 | ≥3 改动 | 族切换 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for record in mech:
        lines.append(
            f"| {record['arm']} | {record['datasets']} | {record['calls']} | "
            f"{record['accepted']} | {record['accept_rate']:.3f} | "
            f"{record['changed_median']} | {record['changed_ge3']}/"
            f"{record['n_accepted']} | {record['family_switch']} |")
    lines.append("")
    (OUT / "p7_overall.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
