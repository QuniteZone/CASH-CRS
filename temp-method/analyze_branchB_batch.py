#!/usr/bin/env python
"""Compare a branch-B batch (variants x 10 screen datasets, seed42) with V11.

Usage:
  python temp-method/analyze_branchB_batch.py --batch-dir temp-method/prototype_results/branchB/branchB_batch1

Reads batch_status.json (and finals) from batch-dir and V11 aggregate per_run.csv.
Writes comparison_seed42.csv and summary_vs_v11.json into batch-dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V11_PER_RUN = (
    ROOT
    / "experiences/4.Baseline_Comparison_Results/results/"
    "paper_30ds_3seeds_b100_qwen4_v11/aggregate/per_run.csv"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v11-per-run", default=str(V11_PER_RUN))
    args = ap.parse_args()
    bdir = Path(args.batch_dir)
    status_path = bdir / "batch_status.json"
    if not status_path.is_file():
        raise SystemExit(f"missing {status_path}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status_jobs = status.get("jobs", {})
    data = pd.read_csv(args.v11_per_run)
    data = data[data["seed"] == args.seed].set_index("dataset")
    rows = []
    variants = list(status.get("variant_names") or [])
    datasets = list(status.get("datasets") or [])
    for vname in variants:
        for ds in datasets:
            cell = bdir / vname / f"seed_{args.seed}" / ds / f"seed_{args.seed}" / "attempt_1"
            finals = list((cell / "result").glob("*.final.csv.gz"))
            job = status_jobs.get(f"{vname}/{ds}", {})
            if not finals:
                rows.append({
                    "variant": vname, "dataset": ds, "status": job.get("status", "missing"),
                    "task_type": None, "test_metric_name": None, "test_metric": None,
                    "v11_test_metric": None, "test_delta": None,
                    "validation_score": None, "v11_validation_score": None, "val_delta": None,
                    "final_file": None,
                })
                continue
            final = sorted(finals, key=lambda p: p.stat().st_mtime)[-1]
            r = pd.read_csv(final).iloc[0]
            task = str(r["task_type"])
            if ds not in data.index:
                continue
            v = data.loc[ds]
            if isinstance(v, pd.DataFrame):
                v = v.iloc[0]
            v11_metric = float(v["accuracy"] if task == "classification" else v["r2"])
            metric = float(r["accuracy"] if task == "classification" else r["r2"])
            rows.append({
                "variant": vname, "dataset": ds, "status": job.get("status", "success"),
                "task_type": task,
                "test_metric_name": "accuracy" if task == "classification" else "r2",
                "test_metric": metric,
                "v11_test_metric": v11_metric,
                "test_delta": metric - v11_metric,
                "validation_score": float(r["validation_score"]),
                "v11_validation_score": float(v["validation_score"]),
                "val_delta": float(r["validation_score"]) - float(v["validation_score"]),
                "final_file": str(final),
            })
    df = pd.DataFrame(rows)
    df.to_csv(bdir / "comparison_seed42.csv", index=False)

    summary = {"batch": bdir.name, "phase": status.get("phase"), "variants": {}}
    for vname in variants:
        s = df[(df["variant"] == vname) & df["test_metric"].notna()]
        clf = s[s["task_type"] == "classification"]
        reg = s[s["task_type"] == "regression"]
        wins = s["test_delta"] > 1e-12
        ties = s["test_delta"].abs() <= 1e-12
        losses = s["test_delta"] < -1e-12
        summary["variants"][vname] = {
            "n_finals": int(len(s)),
            "classification_mean_accuracy": float(clf["test_metric"].mean()) if len(clf) else None,
            "regression_mean_r2": float(reg["test_metric"].mean()) if len(reg) else None,
            "classification_mean_validation_score": float(clf["validation_score"].mean()) if len(clf) else None,
            "regression_mean_validation_score": float(reg["validation_score"].mean()) if len(reg) else None,
            "test_wins_ties_losses": [int(wins.sum()), int(ties.sum()), int(losses.sum())],
        }
    # V11 reference
    v11 = data.loc[[d for d in datasets if d in data.index]]
    vclf = v11[v11["task_type"] == "classification"]
    vreg = v11[v11["task_type"] == "regression"]
    summary["v11"] = {
        "classification_mean_accuracy": float(vclf["accuracy"].mean()),
        "regression_mean_r2": float(vreg["r2"].mean()),
        "classification_mean_validation_score": float(vclf["validation_score"].mean()),
        "regression_mean_validation_score": float(vreg["validation_score"].mean()),
    }
    (bdir / "summary_vs_v11.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nPer-dataset:")
    cols = ["variant", "dataset", "task_type", "test_metric_name", "test_metric",
            "v11_test_metric", "test_delta", "validation_score", "v11_validation_score"]
    print(df[cols].round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
