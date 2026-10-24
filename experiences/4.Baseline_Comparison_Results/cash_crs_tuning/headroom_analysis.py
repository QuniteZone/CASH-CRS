#!/usr/bin/env python
"""诊断新版 CASH-CRS 的性能瓶颈：队列覆盖、排序、验证选择噪声。

只读取既有运行产物，不重新训练模型。输出：
  * headroom_per_dataset.csv —— 逐数据集的机会分解
  * 控制台摘要 —— 输给基线时的瓶颈归类

用法::

    python headroom_analysis.py
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs"
CASH_CLS = RUNS / "cash_crs_tuning_fusion_final/CASH-CRS"
CASH_REG = RUNS / "cash_crs_tuning_fusion_final_reg/CASH-CRS"
RESULTS = ROOT / "experiences/4.Baseline_Comparison_Results/results"
BASELINE = RESULTS / "cash_comparison_35ds_v2_b100c50/aggregate/per_dataset.csv"
ALL_ARMS = HERE / "all_arms.csv"
NEW = HERE / "new_recipe_vs_baselines.csv"
DIAG = HERE / "diag_final_algo.csv"
OUT = HERE / "headroom_per_dataset.csv"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Methods/_shared"))
from baselines.core.historical_config import canonical_algorithm  # noqa: E402

FIXED = ["RS", "BO", "AC", "AMG", "LLM-CASH"]


def read_gz(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt") as fh:
        return pd.read_csv(fh)


def load_run(ds_dir: Path):
    result_dir = ds_dir / "seed_42/attempt_1/result"
    rec_paths = glob.glob(str(result_dir / "*.recommendation.json"))
    trial_paths = [p for p in glob.glob(str(result_dir / "*.csv.gz"))
                   if "final" not in os.path.basename(p)]
    final_paths = glob.glob(str(result_dir / "*.final.csv.gz"))
    if not (rec_paths and trial_paths and final_paths):
        return None
    rec = json.load(open(rec_paths[0]))["recommendation"]
    queued = {int(c["queue_index"]): c for c in rec["recommended_configs"]}
    trials = read_gz(Path(trial_paths[0]))
    trials = trials[trials["status"] == "SUCCESS"].reset_index(drop=True)
    final = read_gz(Path(final_paths[0])).iloc[0]
    return rec, queued, trials, final


def config_key(text: str):
    try:
        return json.dumps(json.loads(text), sort_keys=True)
    except Exception:
        return str(text)


def analyse_dataset(ds_dir: Path, task: str) -> dict | None:
    loaded = load_run(ds_dir)
    if loaded is None:
        return None
    rec, queued, trials, final = loaded
    n = min(len(trials), len(queued))
    records = []
    for qi in range(n):
        entry = queued.get(qi)
        if entry is None:
            continue
        trial = trials.iloc[qi]
        detail = entry.get("selection", {})
        records.append({
            "queue_index": qi,
            "algorithm": detail.get("canonical_algorithm") or trial["algorithm"],
            "source_dataset": entry.get("dataset_name"),
            "source_type": entry.get("source_type"),
            "task_mismatch": bool(detail.get("task_mismatch", False)),
            "diversity_slot": bool(detail.get("diversity_slot", False)),
            "validation_score": float(trial["score"]),
            "config_key": config_key(trial["config"]),
            "capacity": detail.get("capacity"),
            "selection_score": detail.get("selection_score"),
        })
    frame = pd.DataFrame(records)
    final_key = config_key(final["config"])
    matched = frame[frame.config_key == final_key]
    if len(matched):
        selected = matched.iloc[0]
        selected_validation = float(selected.validation_score)
    else:
        selected_validation = float(final["validation_score"])
        selected = frame.loc[frame.validation_score.idxmin()]
    best_validation = float(frame.validation_score.min())
    # 前缀验证最优：前 k 个队列名额能拿到的最优验证分（用于判断尾部名额价值）
    prefix = {}
    for k in (10, 20, 30, 40, 50):
        topk = frame[frame.queue_index < k]
        prefix[f"val_best_top{k}"] = (
            float(topk.validation_score.min()) if len(topk) else float("nan"))
    return {
        "task": task,
        "dataset": final["dataset"],
        "cash_test": float(final["score"]),
        "cash_selected_algo": canonical_algorithm(str(final["algorithm"])),
        "cash_selected_validation": selected_validation,
        "selected_queue_index": int(selected.queue_index),
        "queue_best_validation": best_validation,
        **prefix,
        "selected_is_queue_best": bool(
            abs(selected_validation - best_validation) <= 1e-12
            or selected_validation <= best_validation + 1e-9),
        "selected_rank_by_validation": int(
            (frame.validation_score < selected_validation - 1e-12).sum() + 1),
        "n_queue": int(len(frame)),
        "n_families": int(frame.algorithm.nunique()),
        "families": "|".join(sorted(frame.algorithm.dropna().unique())),
        "cross_task_count": int(frame.task_mismatch.sum()),
        "diversity_count": int(frame.diversity_slot.sum()),
        "selected_is_diversity": bool(selected.diversity_slot),
        "queue_family_counts": "|".join(
            f"{k}:{v}" for k, v in frame.algorithm.value_counts().items()),
    }


def main() -> None:
    new = pd.read_csv(NEW)
    diag = pd.read_csv(DIAG)
    diag = diag.drop_duplicates("dataset")
    diag_idx = diag.set_index("dataset")

    rows = []
    for _, row in new.iterrows():
        task = row["task"]
        base = CASH_CLS if task == "classification" else CASH_REG
        ds_dir = base / row["dataset"]
        record = analyse_dataset(ds_dir, task)
        if record is None:
            print(f"[skip] no run for {row['dataset']}")
            continue
        record.update({
            "new_rank": row["new_rank"],
            "best_other": row["best_other"],
            "win": bool(row["new_score"] <= row["best_other"] + 1e-12),
            "strict_first": bool(row["strict_first"]),
        })
        if row["dataset"] in diag_idx.index:
            drow = diag_idx.loc[row["dataset"]]
            record["best_other_method"] = drow["other_m"]
            record["best_other_algo"] = canonical_algorithm(str(drow["b_algo"]))
        else:
            record["best_other_method"] = None
            record["best_other_algo"] = None
        family = record["best_other_algo"]
        family_rows = None
        if family:
            # queue family membership from queue_family_counts
            counts = dict(
                item.split(":") for item in record["queue_family_counts"].split("|"))
            record["other_family_in_queue"] = family in counts
            record["other_family_queue_count"] = int(counts.get(family, 0))
        else:
            record["other_family_in_queue"] = None
            record["other_family_queue_count"] = 0
        rows.append(record)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT} rows={len(out)}")

    print("\n=== 总体 ===")
    for task, group in out.groupby("task"):
        print(f"{task}: n={len(group)} wins={int(group.win.sum())} "
              f"mean_rank={group.new_rank.mean():.4f}")
        losses = group[~group.win]
        print(f"  败场 {len(losses)}：获胜家族在队列中 "
              f"{int(losses.other_family_in_queue.sum())}/{len(losses)}；"
              f"选中即队列验证最优 {int(losses.selected_is_queue_best.sum())}/{len(losses)}")

    print("\n=== 败场瓶颈分类 ===")
    losses = out[~out.win].copy()
    family_in = losses.other_family_in_queue.fillna(False).astype(bool)
    same_family = (losses.cash_selected_algo == losses.best_other_algo)
    losses["same_family_selected"] = same_family
    losses["bucket"] = np.where(
        ~family_in,
        "A_获胜家族未进队列",
        np.where(losses.selected_is_queue_best,
                 "B_家族在队列且选对了但仍输",
                 "C_家族在队列但选了别的"),
    )
    print(losses.groupby(["task", "bucket"]).size().to_string())
    print("\n败场是否选中了获胜家族：")
    print(losses.groupby(["task", "same_family_selected"]).size().to_string())
    print("\n败场明细：")
    cols = ["task", "dataset", "new_rank", "best_other", "cash_test",
            "best_other_method", "best_other_algo", "other_family_in_queue",
            "other_family_queue_count", "cash_selected_algo",
            "same_family_selected", "selected_queue_index", "n_families",
            "cross_task_count", "diversity_count", "bucket"]
    print(losses[cols].sort_values(["task", "new_rank"]).to_string(index=False))

    print("\n=== 选中配置在队列中的位置 / 尾部名额价值 ===")
    for task, group in out.groupby("task"):
        idx = group.selected_queue_index
        print(f"{task}: 选中位置 median={idx.median():.0f} "
              f"p75={idx.quantile(.75):.0f} max={idx.max()}")
        for k in (10, 20, 30, 40, 50):
            print(f"  前{k:>2}名内含最终选中: "
                  f"{(idx < k).mean():.0%}；"
                  f"前{k:>2}名验证最优=全局最优: "
                  f"{(group[f'val_best_top{k}'] <= group.queue_best_validation + 1e-12).mean():.0%}")
        # 前20名之外的名额把验证分降低了多少（相对值）
        gain = (group.val_best_top20 - group.queue_best_validation) / group.queue_best_validation.abs().clip(lower=1e-12)
        print(f"  前20→50 的验证分相对改善: median={gain.median():.4%} "
              f"mean={gain.mean():.4%} p90={gain.quantile(.9):.4%} "
              f"最大={gain.max():.4%}")

    print("\n=== 队列构成（按任务平均） ===")
    print(out.groupby("task").agg(
        n=("dataset", "size"),
        n_families=("n_families", "mean"),
        cross_task=("cross_task_count", "mean"),
        diversity=("diversity_count", "mean"),
        selected_diversity=("selected_is_diversity", "mean"),
        family_in_queue=("other_family_in_queue", "mean"),
    ).to_string())

    # 验证-测试选择噪声：用 12 个变体作为同一数据集上的重复采样
    if ALL_ARMS.exists():
        arms = pd.read_csv(ALL_ARMS)
        noise = []
        for (task, ds), group in arms.groupby(["task_type", "dataset"]):
            if len(group) < 5:
                continue
            val = group["validation_score"].to_numpy(float)
            test = group["score"].to_numpy(float)
            val_best = int(np.argmin(val))
            test_best = int(np.argmin(test))
            # Spearman（无 scipy 时用秩相关）
            val_rank = pd.Series(val).rank().to_numpy()
            test_rank = pd.Series(test).rank().to_numpy()
            rho = float(np.corrcoef(val_rank, test_rank)[0, 1])
            noise.append({
                "task": task, "dataset": ds, "n_arms": len(group),
                "spearman_val_test": rho,
                "val_best_is_test_best": val_best == test_best,
                "regret": float(test[val_best] - test[test_best]),
                "relative_regret": float(
                    (test[val_best] - test[test_best]) / max(abs(test[test_best]), 1e-12)),
            })
        noise = pd.DataFrame(noise)
        noise.to_csv(HERE / "selection_noise.csv", index=False)
        print("\n=== 选择噪声（12 变体，按数据集） ===")
        print(noise.groupby("task").agg(
            n=("dataset", "size"),
            median_spearman=("spearman_val_test", "median"),
            val_best_hit=("val_best_is_test_best", "mean"),
            median_regret=("regret", "median"),
            mean_relative_regret=("relative_regret", "mean"),
        ).to_string())
        print(f"wrote {HERE / 'selection_noise.csv'}")


if __name__ == "__main__":
    main()
