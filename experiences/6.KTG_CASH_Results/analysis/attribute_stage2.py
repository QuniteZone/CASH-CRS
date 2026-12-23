#!/usr/bin/env python
"""逐 trial 复盘 KTG-CASH 与 KT-CASH 的第二阶段产出（文档 §8 的证据）。

对每个数据集的最近一次成功 attempt，读取 ``*.recommendation.json`` 里的
``diagnostics.second_stage.trials``，统计：

1. 初始 10 条的质量、最终最佳、第二阶段相对初始最佳的提升（中位）；
2. 每个动作的刷新历史最优比例、相对当时最优的代价比；
3. 最终最佳配置来自哪个动作（KT-CASH 用来区分“队列续取 / 局部扰动 / 规则”）；
4. 只用队列配置（INITIAL+JUMP）能拿到的提升。

输出 ``stage2_attribution.csv`` 与 ``stage2_action_stats.csv``。

用法::

    python experiences/6.KTG_CASH_Results/analysis/attribute_stage2.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

EXPERIENCE = Path(__file__).resolve().parents[1]
DEFAULT_KTG = EXPERIENCE / "runs" / "ktg_cash_35ds" / "KTG-CASH"
DEFAULT_KT = (EXPERIENCE.parent / "5.KT_CASH_Results" / "runs"
              / "kt_cash_35ds" / "KT-CASH")


def latest_stage(root: Path) -> Dict[str, Dict[str, Any]]:
    """数据集 → 最近一次成功 attempt 的 second_stage 诊断。"""
    stages: Dict[str, Dict[str, Any]] = {}
    for dataset in sorted(os.listdir(root)):
        files = sorted(glob.glob(
            f"{root}/{dataset}/seed_*/attempt_*/result/*.recommendation.json"))
        if not files:
            continue
        with open(files[-1], "r", encoding="utf-8") as stream:
            payload = json.load(stream)
        stages[dataset] = payload["diagnostics"]["second_stage"]
    return stages


def slot_index(trial: Dict[str, Any]) -> int:
    return int(str(trial["slot"]).lstrip("T"))


def summarize_dataset(dataset: str, stage: Dict[str, Any]) -> Dict[str, Any]:
    trials = sorted((t for t in stage["trials"] if t.get("status") == "SUCCESS"),
                    key=slot_index)
    if not trials:
        return {}
    initial = [t for t in trials if t["action"] == "INITIAL"]
    best = min(trials, key=lambda t: float(t["cost"]))
    best_initial = min(float(t["cost"]) for t in initial)
    # 纯队列配置：KT-CASH 的 INITIAL+JUMP / KTG v1 的 INITIAL /
    # KTG v2 的 INITIAL+QUEUE。
    queue_like = [t for t in trials
                  if t["action"] in ("INITIAL", "JUMP", "QUEUE")]
    queue_best = min(float(t["cost"]) for t in queue_like)
    rel = lambda value: (best_initial - value) / best_initial
    return {
        "dataset": dataset,
        "best": float(best["cost"]),
        "best_slot": best["slot"],
        "best_action": best["action"],
        "best_initial": best_initial,
        "initial_gain_abs": best_initial - float(best["cost"]),
        "initial_gain_rel": rel(float(best["cost"])),
        "queue_only_gain_rel": rel(queue_best),
        "stage2_new_bests": _count_new_bests(trials),
    }


def _count_new_bests(trials: List[Dict[str, Any]]) -> int:
    running = np.inf
    count = 0
    for trial in trials:
        value = float(trial["cost"])
        if value < running - 1e-12:
            count += 1
            running = value
    return count


def action_table(stages: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """动作 → 刷新最优比例 / 相对当时最优的代价比。"""
    records: List[Dict[str, Any]] = []
    for dataset, stage in stages.items():
        running = np.inf
        for trial in sorted((t for t in stage["trials"]
                             if t.get("status") == "SUCCESS"), key=slot_index):
            value = float(trial["cost"])
            if trial["action"] != "INITIAL" and np.isfinite(running):
                records.append({"dataset": dataset, "action": trial["action"],
                                "ratio": value / running,
                                "new_best": value < running - 1e-12})
            running = min(running, value)
    frame = pd.DataFrame(records)
    table = frame.groupby("action").agg(
        trials=("new_best", "size"),
        new_bests=("new_best", "sum"),
        new_best_rate=("new_best", "mean"),
        median_ratio=("ratio", "median"),
        worse_by_5pct=("ratio", lambda s: float((s > 1.05).mean())),
    ).reset_index()
    table["new_best_rate"] = table["new_best_rate"].round(4)
    table["median_ratio"] = table["median_ratio"].round(3)
    table["worse_by_5pct"] = table["worse_by_5pct"].round(3)
    return table


def best_source(stages: Dict[str, Dict[str, Any]]) -> pd.Series:
    counts: Dict[str, int] = {}
    for stage in stages.values():
        trials = [t for t in stage["trials"] if t.get("status") == "SUCCESS"]
        if not trials:
            continue
        best = min(trials, key=lambda t: float(t["cost"]))
        counts[best["action"]] = counts.get(best["action"], 0) + 1
    return pd.Series(counts).sort_values(ascending=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ktg-runs", default=str(DEFAULT_KTG))
    parser.add_argument("--kt-runs", default=str(DEFAULT_KT))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    ktg = latest_stage(Path(args.ktg_runs))
    kt = latest_stage(Path(args.kt_runs))
    both = sorted(set(ktg) & set(kt))
    print(f"datasets: KTG {len(ktg)}, KT {len(kt)}, 共同 {len(both)}")

    rows = []
    for dataset in both:
        a = summarize_dataset(dataset, ktg[dataset])
        b = summarize_dataset(dataset, kt[dataset])
        if not a or not b:
            continue
        rows.append({
            "dataset": dataset,
            "ktg_best_action": a["best_action"],
            "kt_best_action": b["best_action"],
            "ktg_gain_rel": a["initial_gain_rel"],
            "kt_gain_rel": b["initial_gain_rel"],
            "kt_queue_only_gain_rel": b["queue_only_gain_rel"],
            "ktg_initial_better": a["best_initial"] < b["best_initial"],
            "kt_initial_better": b["best_initial"] < a["best_initial"],
            "ktg_final_better": a["best"] < b["best"],
            "kt_final_better": b["best"] < a["best"],
        })
    detail = pd.DataFrame(rows)
    detail.to_csv(out / "stage2_attribution.csv", index=False)

    ktg_actions = action_table(ktg).assign(method="KTG-CASH")
    kt_actions = action_table(kt).assign(method="KT-CASH")
    pd.concat([ktg_actions, kt_actions], ignore_index=True).to_csv(
        out / "stage2_action_stats.csv", index=False)

    print("\n[初始/最终对比]")
    print(f"  初始更好: KTG {int(detail.ktg_initial_better.sum())} / "
          f"KT {int(detail.kt_initial_better.sum())} / "
          f"持平 {int((~detail.ktg_initial_better & ~detail.kt_initial_better).sum())}")
    print(f"  最终更好: KTG {int(detail.ktg_final_better.sum())} / "
          f"KT {int(detail.kt_final_better.sum())} / "
          f"持平 {int((~detail.ktg_final_better & ~detail.kt_final_better).sum())}")
    print(f"  第二阶段提升(中位): KTG {detail.ktg_gain_rel.median():.4f} / "
          f"KT {detail.kt_gain_rel.median():.4f}")
    print(f"  纯队列配置提升(中位, KT): {detail.kt_queue_only_gain_rel.median():.4f}")
    wins = detail[detail.kt_final_better]
    print(f"  KT 获胜的 {len(wins)} 个数据集: KT {wins.kt_gain_rel.median():.4f} / "
          f"KTG {wins.ktg_gain_rel.median():.4f}")

    print("\n[最终最佳来源]")
    print("  KTG-CASH:", best_source(ktg).to_dict())
    print("  KT-CASH :", best_source(kt).to_dict())

    print("\n[动作统计]")
    print(pd.concat([ktg_actions, kt_actions], ignore_index=True)
          .assign(method=lambda d: d.method)
          .to_string(index=False))
    print(f"\n输出: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
