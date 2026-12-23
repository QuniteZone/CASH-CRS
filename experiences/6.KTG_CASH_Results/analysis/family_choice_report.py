#!/usr/bin/env python
"""检查 v5 族仲裁是否真的生效。

对每个 ``*.recommendation.json`` 输出：

* ``same_family`` 在 10 轮里的取值序列与去重个数（P0 的失败模式是只有 1 个）；
* ``family_attempts`` 的集中度（最大族占比、参与族数）；
* LLM 轮数 / 失败轮数；
* 每轮 ``same_family_choice``（LLM 指定的下一轮族）。

用法::

    python experiences/6.KTG_CASH_Results/analysis/family_choice_report.py \
        runs/ktg_p0_llm_10ds runs/ktg_p3_family_choice_10ds
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

EXPERIENCE = Path(__file__).resolve().parents[1]


def load_rows(runs_dir: Path) -> list[dict]:
    pattern = runs_dir / "KTG-CASH" / "*" / "seed_42" / "attempt_*" / "result" / "*.recommendation.json"
    rows = []
    for path in sorted(glob.glob(str(pattern))):
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        dataset = str(path).split("/KTG-CASH/")[1].split("/")[0]
        second = payload.get("diagnostics", {}).get("second_stage", {})
        rounds = second.get("rounds") or []
        families = [entry.get("same_family") for entry in rounds
                    if entry.get("same_family")]
        choices = [((entry.get("same_family_choice") or {}) or {}).get("family")
                   if isinstance(entry.get("same_family_choice"), dict)
                   else entry.get("same_family_choice")
                   for entry in rounds]
        attempts = second.get("family_attempts") or {}
        total = sum(attempts.values()) or 1
        top_family, top_count = ("-", 0)
        if attempts:
            top_family, top_count = max(attempts.items(), key=lambda item: item[1])
        rows.append({
            "dataset": dataset,
            "task": payload.get("recommendation", {}).get("task_type", "?"),
            "rounds": len(rounds),
            "llm_failures": sum(1 for entry in rounds if entry.get("llm_error")),
            "same_family_seq": families,
            "n_distinct_same": len(set(families)),
            "n_attempt_families": len(attempts),
            "top_family": top_family,
            "top_share": top_count / total,
            "choices": choices,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="runs 目录名（相对 experiences/6.KTG_CASH_Results/runs）")
    parser.add_argument("--root", default=str(EXPERIENCE / "runs"))
    args = parser.parse_args()

    for name in args.runs:
        rows = load_rows(Path(args.root) / name)
        print("=" * 78)
        print(f"{name}  ({len(rows)} 个结果)")
        if not rows:
            print("  没有可读的 recommendation.json")
            continue
        print(f"{'dataset':34s} {'task':5s} {'rnd':>3s} {'fail':>4s} "
              f"{'distinct':>8s} {'n_fam':>5s} {'top':>18s} {'share':>6s}")
        for row in rows:
            print(f"{row['dataset']:34s} {row['task'][:5]:5s} {row['rounds']:3d} "
                  f"{row['llm_failures']:4d} {row['n_distinct_same']:8d} "
                  f"{row['n_attempt_families']:5d} {row['top_family']:>18s} "
                  f"{row['top_share']:6.1%}")
        print("  same_family 序列：")
        for row in rows:
            print(f"    {row['dataset']:34s} {'→'.join(row['same_family_seq'])}")
        if any(any(choice for choice in row["choices"]) for row in rows):
            print("  LLM 指定的下一轮族：")
            for row in rows:
                seq = [str(choice or "-") for choice in row["choices"]]
                print(f"    {row['dataset']:34s} {'→'.join(seq)}")
        distinct = [row["n_distinct_same"] for row in rows]
        shares = [row["top_share"] for row in rows]
        print(f"  汇总：same_family 去重 中位数 {sorted(distinct)[len(distinct)//2]}，"
              f"最大族占比 中位数 {sorted(shares)[len(shares)//2]:.1%}")


if __name__ == "__main__":
    main()
