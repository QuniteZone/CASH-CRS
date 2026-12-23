#!/usr/bin/env python
"""诊断 KTG-CASH v3 与「全方法最优」的差距来自哪里。

对每个数据集回答三个问题：

1. 距 top-1 的差距有多大（相对分数差）？是噪声量级还是真实差距？
2. 拿到 top-1 的那个方法，用的是**哪个算法族**？KTG-CASH 的 50 次评估里
   到底有没有评估过这个族？
   - 没评估过 → 族覆盖缺失（队列/局部搜索的方向问题）
   - 评估过 → 参数或选择问题（同族之内没找到更好的配置）
3. KTG-CASH 每个数据集实际覆盖了几个族、各族的 50 次预算怎么分。

数据来源（全部只读既有结果）：

* ``v3_vs_all_wide.csv``           各方法逐数据集分数（compare_v3_vs_all_methods.py 产出）
* ``runs/ktg_cash_v3_35ds/.../*.recommendation.json``  KTG 的 50 次评估审计（trials 含 family/cost）
* ``experiences/4.Baseline_Comparison_Results/runs/cash_comparison_35ds_v2_b100c50/<方法>/...``
  其它方法的 final.csv.gz（含最终 config，可取族名）

用法::

    python experiences/6.KTG_CASH_Results/analysis/diagnose_top1_gap.py
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
from pathlib import Path

import pandas as pd

EXPERIENCE = Path(__file__).resolve().parents[1]
PROJECT = EXPERIENCE.parents[1]
BASE_RUNS = (PROJECT / "experiences" / "4.Baseline_Comparison_Results" / "runs"
             / "cash_comparison_35ds_v2_b100c50")
METHOD_DIRS = {"AMG": "AMG", "RS": "RS", "BO": "BO", "LLM-CASH": "LLMCASH", "AC": "AC"}


def ktg_trials() -> dict[str, list[dict]]:
    out = {}
    pattern = (EXPERIENCE / "runs" / "ktg_cash_v3_35ds" / "KTG-CASH" / "*" / "seed_42"
               / "attempt_*" / "result" / "*.recommendation.json")
    for path in glob.glob(str(pattern)):
        dataset = path.split("/")[-5]
        diagnostics = json.load(open(path, encoding="utf-8"))["diagnostics"]
        out[dataset] = diagnostics["second_stage"]["trials"]
    return out


def ktg_final_values() -> dict[str, float]:
    out = {}
    pattern = (EXPERIENCE / "runs" / "ktg_cash_v3_35ds" / "KTG-CASH" / "*" / "seed_42"
               / "attempt_*" / "result" / "*.final.csv.gz")
    for path in glob.glob(str(pattern)):
        record = list(csv.DictReader(gzip.open(path, "rt")))[0]
        dataset = record["dataset"]
        value = (float(record["accuracy"])
                 if record["task_type"] == "classification" else float(record["r2"]))
        out[dataset] = value
    return out


def method_family(method: str, dataset: str) -> str:
    pattern = (BASE_RUNS / METHOD_DIRS[method] / dataset / "seed_42" / "attempt_*"
               / "result" / "*.final.csv.gz")
    paths = sorted(glob.glob(str(pattern)))
    for path in reversed(paths):          # 取最后一次 attempt
        record = list(csv.DictReader(gzip.open(path, "rt")))[0]
        if record.get("status") != "SUCCESS":
            continue
        try:
            return json.loads(record["config"]).get("__choice__", "?")
        except Exception:                  # noqa: BLE001 - 审计脚本，坏记录直接跳过
            continue
    return "?"


def main() -> int:
    wide = pd.read_csv(EXPERIENCE / "analysis" / "v3_vs_all" / "v3_vs_all_wide.csv")
    trials = ktg_trials()
    finals = ktg_final_values()

    others = ["RS", "BO", "AC", "AMG", "LLM-CASH", "CASH-CRS(新)", "KT-CASH"]
    rows = []
    for _, row in wide.iterrows():
        dataset, task = row["dataset"], row["task_type"]
        ktg = finals.get(dataset, float("nan"))
        best_value, best_method = -float("inf"), "?"
        for method in others:
            value = row.get(method)
            if pd.notna(value) and value > best_value:
                best_value, best_method = value, method
        gap = (best_value - ktg) / abs(best_value) * 100 if best_value > 0 else float("nan")
        record = {"dataset": dataset, "task_type": task, "ktg": ktg,
                  "best_other": best_value, "best_method": best_method,
                  "rel_gap_pct": gap}
        if dataset in trials:
            families = {}
            for trial in trials[dataset]:
                if trial.get("status") != "SUCCESS":
                    continue
                family = trial.get("family", "?")
                families.setdefault(family, []).append(trial["cost"])
            record["n_families"] = len(families)
            record["families"] = ",".join(sorted(families))
            record["evals_per_family"] = ",".join(
                f"{k}:{len(v)}" for k, v in sorted(families.items(),
                                                   key=lambda kv: -len(kv[1])))
            winner_family = (method_family(best_method, dataset)
                             if best_method in METHOD_DIRS else
                             _crs_family(best_method, dataset))
            record["winner_method"] = best_method
            record["winner_family"] = winner_family
            record["winner_family_tried"] = winner_family in families
            if winner_family in families:
                same = min(families[winner_family])
                record["ktg_best_same_family"] = same
                record["same_family_gap_pct"] = (
                    (best_value - same) / abs(best_value) * 100 if best_value > 0 else None)
        rows.append(record)

    frame = pd.DataFrame(rows).sort_values("rel_gap_pct")
    out = EXPERIENCE / "analysis" / "v3_vs_all" / "top1_gap_diagnosis.csv"
    frame.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    cols = ["dataset", "task_type", "best_method", "rel_gap_pct", "n_families",
            "winner_family", "winner_family_tried", "same_family_gap_pct",
            "evals_per_family"]
    print(frame[cols].to_string(index=False))
    print()
    top1 = frame[frame["rel_gap_pct"] <= 0.0001]
    print(f"top-1（并列）：{len(top1)}/{len(frame)}")
    for bound in (0.005, 0.01, 0.02, 0.05):
        print(f"  差距 <= {bound*100:.1f}%：{(frame['rel_gap_pct'] <= bound*100).sum()}")
    miss = frame[frame["rel_gap_pct"] > 0.0001]
    print(f"未拿 top-1 的 {len(miss)} 个里：")
    print("  族没评估过：", (~miss["winner_family_tried"].astype(bool)).sum())
    print("  族评估过：", miss["winner_family_tried"].astype(bool).sum())
    print("  族评估过且同族差距 <2%：",
          ((miss["winner_family_tried"].astype(bool)) &
           (miss["same_family_gap_pct"].fillna(99) < 2)).sum())
    print("平均覆盖族数：%.1f" % frame["n_families"].mean())
    return 0


def _crs_family(method: str, dataset: str) -> str:
    """CASH-CRS / KT-CASH 的 final.csv.gz 位于各自的 runs 目录。

    CASH-CRS 新配方的分类与回归分成两个 runs 目录跑，这里两个都要找。
    """
    roots = {
        "CASH-CRS(新)": [PROJECT / "experiences" / "4.Baseline_Comparison_Results" / "runs"
                         / "cash_crs_tuning_fusion_final",
                         PROJECT / "experiences" / "4.Baseline_Comparison_Results" / "runs"
                         / "cash_crs_tuning_fusion_final_reg"],
        "KT-CASH": [PROJECT / "experiences" / "5.KT_CASH_Results" / "runs" / "kt_cash_35ds"],
    }
    for root in roots.get(method, []):
        pattern = root / "*" / dataset / "seed_42" / "attempt_*" / "result" / "*.final.csv.gz"
        for path in reversed(sorted(glob.glob(str(pattern)))):
            record = list(csv.DictReader(gzip.open(path, "rt")))[0]
            try:
                return json.loads(record["config"]).get("__choice__", "?")
            except Exception:              # noqa: BLE001
                continue
    return "?"


if __name__ == "__main__":
    raise SystemExit(main())
