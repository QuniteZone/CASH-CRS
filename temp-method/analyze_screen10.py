#!/usr/bin/env python
"""Read-only comparison of the 5 prototype screen vs V11 on the 10 screen datasets (seed 42).

Outputs:
  temp-method/prototype_results/screen_comparison_seed42.csv
  temp-method/prototype_results/screen_summary_vs_v11.json
  Markdown tables to stdout.
No credentials, no prompt contents, no experiment modification.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROTO_RESULTS = ROOT / "prototype_results"
V11_PER_RUN = (
    ROOT.parent
    / "experiences/4.Baseline_Comparison_Results/results/"
    "paper_30ds_3seeds_b100_qwen4_v11/aggregate/per_run.csv"
)
PROTOS = ["metaprior_cash", "policy_cash", "calib_cash", "opencash"]
DATASETS = [
    "online-shoppers",
    "diabetic-retinopathy",
    "support2",
    "scene_312",
    "in-vehicle-coupon",
    "pol_201",
    "elevators_216",
    "socmob_541",
    "airfoil_self_noise_44957",
    "wine-reviews",
]


def load_v11() -> pd.DataFrame:
    df = pd.read_csv(V11_PER_RUN)
    df = df[(df["seed"] == 42) & (df["dataset"].isin(DATASETS))].copy()
    return df.set_index("dataset")


def load_proto(proto: str) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        finals = list(
            (
                PROTO_RESULTS
                / proto
                / "seed_42"
                / ds
                / "seed_42"
            ).glob("attempt_*/result/*.final.csv.gz")
        )
        if not finals:
            raise FileNotFoundError(f"missing final for {proto}/{ds}")
        final = sorted(finals, key=lambda p: p.stat().st_mtime)[-1]
        row = pd.read_csv(final).iloc[0]
        rec_files = sorted(final.parent.glob("*.recommendation.json"))
        rec = json.loads(rec_files[0].read_text()) if rec_files else {}
        rows.append(
            {
                "prototype": proto,
                "dataset": ds,
                "task_type": str(row["task_type"]),
                "status": str(row["status"]),
                "test_metric_name": (
                    "accuracy"
                    if str(row["task_type"]) == "classification"
                    else "r2"
                ),
                "test_metric": float(
                    row["accuracy"]
                    if str(row["task_type"]) == "classification"
                    else row["r2"]
                ),
                "test_score": float(row["score"]),
                "validation_score": float(row["validation_score"]),
                "algorithm": str(row.get("algorithm", "")),
                "hpo_method": str(row.get("hpo_method", "")),
                "final_file": str(final),
                "diagnostics": rec.get("diagnostics", {}),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    v11 = load_v11()
    all_rows = []
    proto_dfs = {}
    for proto in PROTOS:
        pdf = load_proto(proto)
        proto_dfs[proto] = pdf
        for _, r in pdf.iterrows():
            v = v11.loc[r["dataset"]]
            metric_name = r["test_metric_name"]
            v11_metric = float(
                v["accuracy"] if v["task_type"] == "classification" else v["r2"]
            )
            all_rows.append(
                {
                    "prototype": proto,
                    "dataset": r["dataset"],
                    "task_type": r["task_type"],
                    "test_metric_name": metric_name,
                    "test_metric": r["test_metric"],
                    "v11_test_metric": v11_metric,
                    "test_delta": r["test_metric"] - v11_metric,
                    "test_better": (
                        r["test_metric"] > v11_metric
                        if abs(r["test_metric"] - v11_metric) > 1e-12
                        else None
                    ),
                    "test_score": r["test_score"],
                    "validation_score": r["validation_score"],
                    "v11_validation_score": float(v["validation_score"]),
                    "val_delta": r["validation_score"] - float(v["validation_score"]),
                    "val_better": (
                        r["validation_score"] < float(v["validation_score"])
                        if abs(r["validation_score"] - float(v["validation_score"])) > 1e-12
                        else None
                    ),
                    "algorithm": r["algorithm"],
                    "status": r["status"],
                }
            )
    comp = pd.DataFrame(all_rows)
    comp.to_csv(PROTO_RESULTS / "screen_comparison_seed42.csv", index=False)

    summary = {"v11": {}, "prototypes": {}, "selection": {}}
    clf_v = v11[v11["task_type"] == "classification"]
    reg_v = v11[v11["task_type"] == "regression"]
    summary["v11"] = {
        "classification_mean_accuracy": float(clf_v["accuracy"].mean()),
        "classification_median_accuracy": float(clf_v["accuracy"].median()),
        "regression_mean_r2": float(reg_v["r2"].mean()),
        "regression_median_r2": float(reg_v["r2"].median()),
        "classification_mean_validation_score": float(
            clf_v["validation_score"].mean()
        ),
        "classification_median_validation_score": float(
            clf_v["validation_score"].median()
        ),
        "regression_mean_validation_score": float(
            reg_v["validation_score"].mean()
        ),
        "regression_median_validation_score": float(
            reg_v["validation_score"].median()
        ),
    }
    for proto in PROTOS:
        s = comp[comp["prototype"] == proto]
        clf = s[s["task_type"] == "classification"]
        reg = s[s["task_type"] == "regression"]
        wins = s["test_delta"] > 1e-12
        ties = s["test_delta"].abs() <= 1e-12
        losses = s["test_delta"] < -1e-12
        vwins = s["val_delta"] < -1e-12
        vties = s["val_delta"].abs() <= 1e-12
        vlosses = s["val_delta"] > 1e-12
        summary["prototypes"][proto] = {
            "classification_mean_accuracy": float(clf["test_metric"].mean()),
            "classification_median_accuracy": float(clf["test_metric"].median()),
            "regression_mean_r2": float(reg["test_metric"].mean()),
            "regression_median_r2": float(reg["test_metric"].median()),
            "classification_mean_validation_score": float(
                clf["validation_score"].mean()
            ),
            "classification_median_validation_score": float(
                clf["validation_score"].median()
            ),
            "regression_mean_validation_score": float(
                reg["validation_score"].mean()
            ),
            "regression_median_validation_score": float(
                reg["validation_score"].median()
            ),
            "test_wins_ties_losses": [
                int(wins.sum()),
                int(ties.sum()),
                int(losses.sum()),
            ],
            "val_loss_wins_ties_losses": [
                int(vwins.sum()),
                int(vties.sum()),
                int(vlosses.sum()),
            ],
        }

    audit_path = PROTO_RESULTS / "selection_cash/seed_42/selection_audit.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text())
        for ds, v in audit.items():
            summary["selection"][ds] = {
                "primary_trial": v.get("primary_trial"),
                "primary_family": v.get("primary_family"),
                "primary_validation_score": v.get("primary_validation_score"),
                "selected_trials": v.get("selected_trials"),
                "selected_families": v.get("selected_families"),
                "weights": v.get("weights"),
            }
    (PROTO_RESULTS / "screen_summary_vs_v11.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )

    print("=== aggregate ===")
    print(json.dumps(summary["v11"], ensure_ascii=False, indent=2))
    for proto in PROTOS:
        print(proto, json.dumps(summary["prototypes"][proto], ensure_ascii=False, indent=2))

    for task in ["classification", "regression"]:
        print(f"\n=== {task} ===")
        s = comp[comp["task_type"] == task]
        metric_name = "accuracy" if task == "classification" else "r2"
        piv = s.pivot(index="dataset", columns="prototype", values="test_metric").reindex(DATASETS)
        vv = s.groupby("dataset")["v11_test_metric"].first().reindex(DATASETS)
        print(piv.assign(V11=vv)[["V11"] + PROTOS].to_string())
        pvl = s.pivot(index="dataset", columns="prototype", values="validation_score").reindex(DATASETS)
        vvl = s.groupby("dataset")["v11_validation_score"].first().reindex(DATASETS)
        print("validation_score:")
        print(pvl.assign(V11=vvl)[["V11"] + PROTOS].to_string())


if __name__ == "__main__":
    main()
