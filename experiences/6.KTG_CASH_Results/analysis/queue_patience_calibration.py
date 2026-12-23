#!/usr/bin/env python
"""用 v4.3@50 的实际轨迹标定队列耐心阈值。

问题：当“队列连续 K 条都没刷新全局最优”就该停止取队列。K 该取多少？

对每个 v4.3@50 的运行，按评估顺序（slot）回放 trials，统计：

* 最终最优是在第几条 **队列** 评估上拿到的（``best_queue_rank``，1 起）；
* 拿到它之前，连续多少条队列评估没有刷新最优（``stale_before_best``）——
  这正是耐心阈值需要超过的量；
* 最优之后队列还在继续，但已无收益（``queue_after_best``）。

若多数数据集 ``stale_before_best`` 很小，说明队列很快饱和，耐心阈值可以设小；
若有数据集它很大，说明该数据集的答案深在队列里，阈值设小会直接损失。

用法::

    python experiences/6.KTG_CASH_Results/analysis/queue_patience_calibration.py \
        ktg_cash_v43_35ds
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

EXPERIENCE = Path(__file__).resolve().parents[1]


def slot_key(slot: str) -> int:
    try:
        return int(str(slot).lstrip("T"))
    except ValueError:
        return 10 ** 6


def analyse(path: str) -> dict | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    second = payload.get("diagnostics", {}).get("second_stage", {})
    trials = sorted(second.get("trials") or [], key=lambda t: slot_key(t.get("slot", "")))
    dataset = str(path).split("/KTG-CASH/")[1].split("/")[0]
    best = math.inf
    stale = 0
    n_queue = 0
    best_queue_rank = 0
    stale_before_best = 0
    queue_after_best = 0
    best_cost = None
    for trial in trials:
        cost = trial.get("cost")
        is_queue = str(trial.get("action", "")).upper() == "QUEUE"
        if is_queue:
            n_queue += 1
        valid = cost is not None and math.isfinite(float(cost))
        if valid and float(cost) < best:
            best = float(cost)
            stale_before_best = stale
            stale = 0
            if is_queue:
                best_queue_rank = n_queue
                queue_after_best = 0
            else:
                best_queue_rank = n_queue  # 最优来自局部算子
                queue_after_best = 0
        elif is_queue:
            stale += 1
            if best_queue_rank:
                queue_after_best += 1
    best_cost = None if best is math.inf else best
    if best_cost is None:
        return None
    return {
        "dataset": dataset,
        "task": payload.get("recommendation", {}).get("task_type", "?"),
        "n_queue": n_queue,
        "best_cost": best_cost,
        "best_queue_rank": best_queue_rank,
        "stale_before_best": stale_before_best,
        "queue_after_best": queue_after_best,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--root", default=str(EXPERIENCE / "runs"))
    args = parser.parse_args()

    for name in args.runs:
        pattern = (Path(args.root) / name / "KTG-CASH" / "*" / "seed_42"
                   / "attempt_*" / "result" / "*.recommendation.json")
        rows = [r for r in (analyse(p) for p in sorted(glob.glob(str(pattern)))) if r]
        print("=" * 92)
        print(f"{name}  ({len(rows)} 个结果)")
        print(f"{'dataset':34s} {'task':5s} {'nQ':>3s} {'best@Q':>7s} "
              f"{'stale_b/f':>9s} {'Q_after':>7s} {'best':>12s}")
        for row in sorted(rows, key=lambda r: r["stale_before_best"], reverse=True):
            print(f"{row['dataset']:34s} {row['task'][:5]:5s} {row['n_queue']:3d} "
                  f"{row['best_queue_rank']:7d} {row['stale_before_best']:9d} "
                  f"{row['queue_after_best']:7d} {row['best_cost']:12.6g}")
        stale = sorted(r["stale_before_best"] for r in rows)
        rank = sorted(r["best_queue_rank"] for r in rows)
        after = sorted(r["queue_after_best"] for r in rows)
        n = len(rows)
        if n:
            print(f"  汇总：stale_before_best 中位 {stale[n//2]}，"
                  f"75% 分位 {stale[min(n-1, int(0.75*n))]}，最大 {stale[-1]}")
            print(f"        best@queue 中位 {rank[n//2]}；最优之后仍在取队列 中位 {after[n//2]}")


if __name__ == "__main__":
    main()
