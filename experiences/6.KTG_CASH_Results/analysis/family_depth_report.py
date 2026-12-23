#!/usr/bin/env python
"""族级证据量诊断：50 次预算下，LLM 到底有没有统计能力区分族。

对每个 ``*.recommendation.json`` 的 ``diagnostics.second_stage.trials``：

* 每族的评估次数 n、族内最优 cost；
* 族内最优与全局最优的差距（族是否被误判）；
* ``n>=4`` 的族有几个（这是能形成可信排序的最低门槛）；
* 在“全局最优所在族”上花了多少次评估。

目的是回答：P3 把族决策权交给 LLM 之后之所以没涨分，是不是因为
50 次预算下每族只有 2-4 条证据，leaderboard 的排序本身在噪声里。

用法::

    python experiences/6.KTG_CASH_Results/analysis/family_depth_report.py \
        runs/ktg_p0_llm_10ds runs/ktg_p3_family_choice_10ds
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

EXPERIENCE = Path(__file__).resolve().parents[1]

# 族间验证差距中位约 3.6%（见 p1 注释）。少于这个次数时，族均值的
# 标准误与族间差距同量级，排序不可信。
MIN_EVIDENCE = 4


def load(runs_dir: Path) -> list[dict]:
    pattern = runs_dir / "KTG-CASH" / "*" / "seed_42" / "attempt_*" / "result" / "*.recommendation.json"
    rows = []
    for path in sorted(glob.glob(str(pattern))):
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        dataset = str(path).split("/KTG-CASH/")[1].split("/")[0]
        second = payload.get("diagnostics", {}).get("second_stage", {})
        trials = second.get("trials") or []
        per_family: dict[str, list[float]] = defaultdict(list)
        failures: dict[str, int] = defaultdict(int)
        for trial in trials:
            family = trial.get("family") or "-"
            cost = trial.get("cost")
            if cost is None or not math.isfinite(float(cost)):
                failures[family] += 1
                continue
            per_family[family].append(float(cost))
        if not per_family:
            continue
        best_family = min(per_family, key=lambda f: min(per_family[f]))
        best_cost = min(per_family[best_family])
        ranks = sorted(per_family, key=lambda f: min(per_family[f]))
        second_best = min(per_family[ranks[1]]) if len(ranks) > 1 else None
        rows.append({
            "dataset": dataset,
            "task": payload.get("recommendation", {}).get("task_type", "?"),
            "n_trials": len(trials),
            "n_families": len(per_family),
            "n_with_evidence": sum(1 for f in per_family if len(per_family[f]) >= MIN_EVIDENCE),
            "best_family": best_family,
            "best_cost": best_cost,
            "best_family_n": len(per_family[best_family]),
            "gap_to_second": (second_best - best_cost) if second_best is not None else None,
            "per_family": {f: (len(v), min(v)) for f, v in per_family.items()},
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--root", default=str(EXPERIENCE / "runs"))
    args = parser.parse_args()

    for name in args.runs:
        rows = load(Path(args.root) / name)
        print("=" * 96)
        print(f"{name}  ({len(rows)} 个结果)")
        print(f"{'dataset':34s} {'task':5s} {'fam':>3s} {'>=4':>4s} "
              f"{'best_family':>20s} {'n':>3s} {'best':>12s} {'gap2':>10s}")
        for row in rows:
            gap = "-" if row["gap_to_second"] is None else f"{row['gap_to_second']:.6g}"
            print(f"{row['dataset']:34s} {row['task'][:5]:5s} {row['n_families']:3d} "
                  f"{row['n_with_evidence']:4d} {row['best_family']:>20s} "
                  f"{row['best_family_n']:3d} {row['best_cost']:12.6g} {gap:>10s}")
        if rows:
            fams = [r["n_families"] for r in rows]
            ev = [r["n_with_evidence"] for r in rows]
            gaps = [r["gap_to_second"] for r in rows if r["gap_to_second"] is not None]
            print(f"  汇总：参与族 中位数 {sorted(fams)[len(fams)//2]}；"
                  f"n>={MIN_EVIDENCE} 的族 中位数 {sorted(ev)[len(ev)//2]}；"
                  f"冠军族领先第二名 中位数 "
                  f"{(sorted(gaps)[len(gaps)//2] if gaps else float('nan')):.6g}")
        print("  每族明细（族: n / best）：")
        for row in rows:
            detail = "  ".join(
                f"{f}:{n}/{best:.5g}"
                for f, (n, best) in sorted(row["per_family"].items(),
                                           key=lambda kv: kv[1][1]))
            print(f"    {row['dataset']:34s} {detail}")


if __name__ == "__main__":
    main()
