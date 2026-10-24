#!/usr/bin/env python
"""对比 CASH-CRS 队列最优验证分与获胜基线的 100 次试验最优验证分。

两者使用同一验证划分（seed=42），因此验证分可直接比较。若 CASH 的
验证分明显更差，瓶颈在“候选配置质量”；若接近但测试分更差，瓶颈在
“验证-测试选择噪声”。

用法::

    python validation_gap.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs"
BASE_RUNS = RUNS / "cash_comparison_35ds_v2_b100c50"
HEADROOM = HERE / "headroom_per_dataset.csv"
OUT = HERE / "validation_gap.csv"

METHOD_DIR = {"LLM-CASH": "LLMCASH"}


def read_gz(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip")


def selection_key(frame: pd.DataFrame, task: str):
    if task == "classification":
        secondary = frame["log_loss"].astype(float)
    else:
        secondary = frame["mae"].astype(float)
    secondary = secondary.where(np.isfinite(secondary), np.inf)
    return list(zip(frame["score"].astype(float), secondary))


def baseline_values(method: str, dataset: str, task: str):
    method_dir = METHOD_DIR.get(method, method)
    ds_dir = BASE_RUNS / method_dir / dataset
    trials = [p for p in glob.glob(str(ds_dir / "seed_42/attempt_*/result/*.csv.gz"))
              if "final" not in Path(p).name]
    finals = glob.glob(str(ds_dir / "seed_42/attempt_*/result/*.final.csv.gz"))
    if not trials or not finals:
        return None
    frame = read_gz(Path(sorted(trials)[-1]))
    frame = frame[frame["status"] == "SUCCESS"].reset_index(drop=True)
    if not len(frame):
        return None
    keys = selection_key(frame, task)
    best_idx = min(range(len(keys)), key=lambda i: keys[i])
    # 预算对齐：同一份历史的前 50 次试验（评估顺序即 CSV 行序）
    first = frame.iloc[:50].reset_index(drop=True)
    first_keys = selection_key(first, task)
    first_best = min(range(len(first_keys)), key=lambda i: first_keys[i]) if len(first) else None
    final = read_gz(Path(sorted(finals)[-1])).iloc[0]
    return {
        "baseline_best_validation": float(frame.loc[best_idx, "score"]),
        "baseline_best_secondary": float(keys[best_idx][1]),
        "baseline_best_validation_at50": (
            float(first.loc[first_best, "score"]) if first_best is not None else np.nan),
        "baseline_best_secondary_at50": (
            float(first_keys[first_best][1]) if first_best is not None else np.nan),
        "baseline_selected_validation": float(final["validation_score"]),
        "baseline_test": float(final["score"]),
        "baseline_n_evals": int(len(frame)),
    }


def main() -> None:
    head = pd.read_csv(HEADROOM)
    rows = []
    for _, row in head.iterrows():
        method = row["best_other_method"]
        if not isinstance(method, str):
            continue
        values = baseline_values(method, row["dataset"], row["task"])
        if values is None:
            print(f"[skip] {row['dataset']} / {method}")
            continue
        rows.append({
            "task": row["task"],
            "dataset": row["dataset"],
            "win": bool(row["win"]),
            "best_other_method": method,
            "cash_selected_algo": row["cash_selected_algo"],
            "best_other_algo": row["best_other_algo"],
            "cash_best_validation": float(row["queue_best_validation"]),
            "cash_test": float(row["cash_test"]),
            "best_other": float(row["best_other"]),
            **values,
        })
    out = pd.DataFrame(rows)
    out["val_gap"] = out.cash_best_validation - out.baseline_best_validation
    out["val_gap_rel"] = out.val_gap / out.baseline_best_validation.abs().clip(lower=1e-12)
    out["val_gap_at50"] = out.cash_best_validation - out.baseline_best_validation_at50
    out["val_gap_at50_rel"] = (
        out.val_gap_at50 / out.baseline_best_validation_at50.abs().clip(lower=1e-12))
    out["test_gap"] = out.cash_test - out.best_other
    out["test_gap_rel"] = out.test_gap / out.best_other.abs().clip(lower=1e-12)
    out["val_better"] = out.val_gap < 0
    out["val_better_at50"] = out.val_gap_at50 < 0
    out["test_better"] = out.test_gap <= 1e-12
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT} rows={len(out)}")

    for task, group in out.groupby("task"):
        print(f"\n=== {task} ===")
        print(f"n={len(group)} | CASH 验证分更好 {int(group.val_better.sum())} | "
              f"测试分更好/持平 {int(group.test_better.sum())}")
        print(f"验证分相对差（对基线100次） median={group.val_gap_rel.median():.3%} "
              f"mean={group.val_gap_rel.mean():.3%}")
        print(f"CASH 验证分更好（对100次） {int(group.val_better.sum())}/{len(group)}；"
              f"（对前50次） {int(group.val_better_at50.sum())}/{len(group)}")
        print(f"验证分相对差（对齐50次） median={group.val_gap_at50_rel.median():.3%} "
              f"mean={group.val_gap_at50_rel.mean():.3%}")
        print(f"测试分相对差 median={group.test_gap_rel.median():.3%} "
              f"mean={group.test_gap_rel.mean():.3%}")
        for label, column in [("100次", "val_gap_rel"), ("前50次", "val_gap_at50_rel")]:
            if group[column].notna().sum() > 2:
                rho = np.corrcoef(group[column], group.test_gap_rel)[0, 1]
                print(f"验证差（{label}） vs 测试差 相关: {rho:.3f}")
        both = int((group.val_better & group.test_better).sum())
        val_only = int((group.val_better & ~group.test_better).sum())
        test_only = int((~group.val_better & group.test_better).sum())
        neither = int((~group.val_better & ~group.test_better).sum())
        print(f"2x2（验证更好, 测试更好）: both={both} val_only={val_only} "
              f"test_only={test_only} neither={neither}")

    losses = out[~out.win]
    print("\n=== 败场：验证分差距 ===")
    print(losses.groupby("task").agg(
        n=("dataset", "size"),
        cash_val_better=("val_better", "sum"),
        median_val_gap_rel=("val_gap_rel", "median"),
        median_test_gap_rel=("test_gap_rel", "median"),
    ).to_string())
    print("\n败场明细：")
    cols = ["task", "dataset", "cash_best_validation", "baseline_best_validation",
            "val_gap_rel", "cash_test", "best_other", "test_gap_rel",
            "cash_selected_algo", "best_other_algo", "baseline_n_evals"]
    print(losses[cols].sort_values(["task", "test_gap_rel"], ascending=[True, False])
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
