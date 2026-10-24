#!/usr/bin/env python
"""把 v2b CASH-CRS 已评估的队列展开成一行一个配置的分析表。

只读取既有运行产物，不重新训练任何模型：
  * runs/.../CASH-CRS/<ds>/seed_42/attempt_1/result/*.recommendation.json
  * runs/.../CASH-CRS/<ds>/seed_42/attempt_1/result/*.csv.gz
  * DATA/Storage/kb_index.pkl（源数据集记录数、NPS）
  * DATA/Storage/cash_kb.db（记录的原始 metric / Source，用于推断源任务类型）

输出：queue_table.csv
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "experiences/4.Baseline_Comparison_Results/runs/cash_comparison_35ds_v2_b100c50/CASH-CRS"
KB_INDEX = ROOT / "DATA/Storage/kb_index.pkl"
KB_DB = ROOT / "DATA/Storage/cash_kb.db"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Methods/_shared"))
from baselines.core.historical_config import canonical_algorithm  # noqa: E402


def load_kb():
    with open(KB_INDEX, "rb") as fh:
        return pickle.load(fh)


def main():
    features, records, algorithms, total = load_kb()
    conn = sqlite3.connect(KB_DB)
    rows = []
    for ds_dir in sorted(RUNS.iterdir()):
        if not ds_dir.is_dir():
            continue
        rec_paths = glob.glob(str(ds_dir / "seed_42/attempt_1/result/*.recommendation.json"))
        csv_paths = [p for p in glob.glob(str(ds_dir / "seed_42/attempt_1/result/*.csv.gz"))
                     if "final" not in os.path.basename(p)]
        if not rec_paths or not csv_paths:
            continue
        rec = json.load(open(rec_paths[0]))["recommendation"]
        queued = {int(c["queue_index"]): c for c in rec["recommended_configs"]}
        trials = pd.read_csv(csv_paths[0])
        trials = trials[trials["status"] == "SUCCESS"].reset_index(drop=True)
        if len(trials) != len(queued):
            print(f"[skip] {ds_dir.name}: {len(trials)} trials vs {len(queued)} queued")
            continue
        target_task = rec["task_type"]
        for qi, trow in trials.iterrows():
            entry = queued.get(qi)
            if entry is None:
                continue
            rid = entry["config_id"]
            src_ds = entry["dataset_name"]
            detail = rec["config_details"][str(rid)]
            src_records = records.get(src_ds, {})
            ids = list(src_records.get("ids", []))
            nps = None
            if rid in ids:
                pos = ids.index(rid)
                nps = float(src_records["norms"][pos])
            src_row = None
            try:
                src_row = conn.execute(
                    "SELECT value FROM kv_store WHERE key = ?", (rid,)
                ).fetchone()
            except sqlite3.Error:
                pass
            source_name, metric, raw_alg, raw_hp = "", "", "", {}
            if src_row:
                doc = json.loads(src_row[0])
                source_name = doc.get("Source", "")
                metric = str(doc.get("Performance_Outcomes", {}).get("Original_Metric", ""))
                raw_alg = str(doc.get("Algorithm_Configuration", {}).get("Algorithm", ""))
                raw_hp = doc.get("Algorithm_Configuration", {}).get("Hyperparameters", {})
            ml = metric.lower()
            if any(k in ml for k in ("accuracy", "f1", "auc", "log_loss", "precision", "recall",
                                     "balanced_accuracy", "brier")):
                src_task = "classification"
            elif any(k in ml for k in ("rmse", "mse", "mae", "r2", "r_squared", "mape")):
                src_task = "regression"
            else:
                src_task = "unknown"
            cfg = json.loads(trow["config"]) if isinstance(trow["config"], str) else trow["config"]
            gb = {}
            for key, value in cfg.items():
                short = key.rsplit("__", 1)[-1]
                if short in {"learning_rate", "n_estimators", "max_depth", "num_leaves",
                             "iterations", "max_leaf_nodes", "min_samples_leaf",
                             "min_child_samples", "subsample", "colsample_bytree",
                             "reg_lambda", "reg_alpha", "l2_leaf_reg"}:
                    gb[short] = value
            rows.append({
                "target": ds_dir.name,
                "target_task": target_task,
                "queue_index": qi,
                "config_id": rid,
                "source_dataset": src_ds,
                "source_n_records": len(ids),
                "source_metric": metric,
                "source_task": src_task,
                "source_name": source_name,
                "source_raw_algorithm": raw_alg,
                "similarity": entry["s_sim"],
                "config_quality": entry["s_config_quality"],
                "rank_score": entry["s_rank"],
                "nps": nps,
                "difficulty": (nps - entry["s_config_quality"]) if nps is not None else None,
                "canonical_algorithm": detail["canonical_algorithm"],
                "executed_algorithm": trow["algorithm"],
                "score": float(trow["score"]),
                "elapsed_seconds": float(trow["elapsed_seconds"]),
                "n_features_target": None,
                "executed_config": json.dumps(cfg, sort_keys=True),
                "gb_params": json.dumps(gb, sort_keys=True),
                **{f"gb_{k}": v for k, v in gb.items()},
            })
    df = pd.DataFrame(rows)
    out = Path(__file__).resolve().parent / "queue_table.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} rows={len(df)} targets={df.target.nunique()}")


if __name__ == "__main__":
    main()
