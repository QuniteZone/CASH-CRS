#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download / stage candidate datasets for the v2 CASH benchmark.

OpenML is unreachable from this host, so candidates come from two sources:
  * UCI Machine Learning Repository (``ucimlrepo`` or static zip/csv)
  * the local ``DATA/SourceDatasets`` corpus (OpenML-derived CSV snapshots)

Each candidate is written to ``candidates/<label>/data.csv``; a profile is
written next to it as ``profile.json``.  The script never edits the current
benchmark; selection happens after profiling + a model probe.

Usage:
    python tools/fetch_candidates.py                 # all candidates
    python tools/fetch_candidates.py --only covertype,ct-slices
    python tools/fetch_candidates.py --list
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

import re

import numpy as np
import pandas as pd

_NUMERIC_TOKEN = re.compile(r'^[+-]?\d+(?:\.\d+)?$')

ROOT = Path(__file__).resolve().parents[1]          # DATA/Benchmark_v2
CAND = ROOT / "candidates"
DOWNLOADS = ROOT / "downloads"
PROJECT = ROOT.parents[1]
LOCAL_SRC = PROJECT / "DATA" / "SourceDatasets"


# ---------------------------------------------------------------------------
# Candidate definitions
# ---------------------------------------------------------------------------
# source: "uci" (ucimlrepo), "uci_zip" (static archive), "local" (CSV)
# target: target column after loading
# drop: columns removed before saving (IDs, leakage, alternate targets)
# task: classification / regression
CANDIDATES: list[dict[str, Any]] = [
    # ---- classification, large ----
    {"label": "census-income-kdd", "source": "uci", "id": 117, "task": "classification", "target": "income"},
    {"label": "cdc-diabetes", "source": "uci", "id": 891, "task": "classification", "target": "Diabetes_binary", "drop": ["ID"]},
    {"label": "diabetes-130us", "source": "uci", "id": 296, "task": "classification", "target": "readmitted", "drop": ["encounter_id", "patient_nbr"]},
    {"label": "connect-4", "source": "uci", "id": 26, "task": "classification", "target": "class"},
    {"label": "bank-marketing", "source": "uci", "id": 222, "task": "classification", "target": "y"},
    {"label": "secondary-mushroom", "source": "uci", "id": 848, "task": "classification", "target": "class"},
    {"label": "dota2", "source": "uci", "id": 367, "task": "classification", "target": "win"},
    {"label": "road-safety", "source": "local", "file": "road-safety_42803.csv", "task": "classification", "target": "Accident_Severity"},
    # ---- classification, medium ----
    {"label": "isolet", "source": "uci", "id": 54, "task": "classification", "target": "class"},
    {"label": "musk-v2", "source": "uci", "id": 75, "task": "classification", "target": "class", "drop": ["molecule_name", "conformation_name"]},
    {"label": "optical-digits", "source": "uci", "id": 80, "task": "classification", "target": "class"},
    {"label": "landsat", "source": "uci", "id": 146, "task": "classification", "target": "class"},
    {"label": "letter-recognition", "source": "uci", "id": 59, "task": "classification", "target": "lettr"},
    {"label": "dry-bean", "source": "uci", "id": 602, "task": "classification", "target": "Class"},
    {"label": "online-shoppers", "source": "uci", "id": 468, "task": "classification", "target": "Revenue"},
    {"label": "wine-quality", "source": "uci", "id": 186, "task": "classification", "target": "quality"},
    {"label": "pendigits", "source": "uci", "id": 81, "task": "classification", "target": "Class"},
    {"label": "qsar-oral", "source": "uci_zip", "zip": "508.zip", "member": "qsar_oral_toxicity.csv",
     "task": "classification", "target": "class", "sep": ";", "headerless": True, "n_features": 1024},
    # ---- classification, small / high-dim ----
    {"label": "mice-protein", "source": "uci", "id": 342, "task": "classification", "target": "class"},
    {"label": "pima-diabetes", "source": "local", "file": "Pima-Indians-Diabetes-Dataset_43483.csv", "task": "classification", "target": "Outcome"},
    {"label": "compas-two-years", "source": "local", "file": "compas-two-years_42192.csv", "task": "classification", "target": "two_year_recid"},
    {"label": "eeg-eye-state", "source": "uci", "id": 264, "task": "classification", "target": "eyeDetection"},
    {"label": "magic-gamma", "source": "uci", "id": 159, "task": "classification", "target": "class"},
    {"label": "spambase", "source": "uci", "id": 94, "task": "classification", "target": "Class"},
    # ---- non-KB classification candidates (UCI 2018+) ----
    {"label": "in-vehicle-coupon", "source": "uci", "id": 603, "task": "classification", "target": "Y"},
    {"label": "students-dropout", "source": "uci", "id": 697, "task": "classification", "target": "Target"},
    {"label": "taiwanese-bankruptcy", "source": "uci", "id": 572, "task": "classification", "target": "Bankrupt?"},
    {"label": "support2", "source": "uci", "id": 880, "task": "classification", "target": "death",
     "drop": ["hospdead", "sfdm2"]},
    {"label": "obesity", "source": "uci", "id": 544, "task": "classification", "target": "NObeyesdad"},
    {"label": "maternal-health", "source": "uci", "id": 863, "task": "classification", "target": "RiskLevel"},
    {"label": "diabetic-retinopathy", "source": "uci", "id": 329, "task": "classification", "target": "Class"},
    {"label": "website-phishing", "source": "uci", "id": 379, "task": "classification", "target": "Result"},
    {"label": "iranian-churn", "source": "uci", "id": 563, "task": "classification", "target": "Churn"},
    {"label": "raisin", "source": "uci", "id": 850, "task": "classification", "target": "Class"},
    {"label": "appendicitis", "source": "uci", "id": 938, "task": "classification", "target": "Diagnosis",
     "drop": ["Management", "Severity"]},
    {"label": "accelerometer", "source": "uci", "id": 755, "task": "classification", "target": "Activity",
     "drop": ["timestamp"]},
    {"label": "meta-stream", "source": "local", "file": "meta_stream_intervals.arff_279.csv",
     "task": "classification", "target": "class"},
    {"label": "clean1", "source": "local", "file": "clean1_40665.csv",
     "task": "classification", "target": "class"},
    {"label": "fri-c3-1000-25", "source": "local", "file": "fri_c3_1000_25_715.csv",
     "task": "classification", "target": "binaryClass"},
    {"label": "collins", "source": "local", "file": "collins_987.csv",
     "task": "classification", "target": "binaryClass"},
    # ---- regression, large ----
    {"label": "ct-slices", "source": "uci_zip", "zip": "206.zip", "member": "slice_localization_data.csv",
     "task": "regression", "target": "reference", "drop": ["patientId"]},
    {"label": "wave-energy-farm", "source": "uci_zip", "zip": "882.zip", "member": "WEC_Perth_49.csv",
     "task": "regression", "target": "Total_Power",
     "drop": ["qW"] + [f"Power{i}" for i in range(1, 50)]},
    {"label": "online-news-popularity", "source": "uci", "id": 332, "task": "regression", "target": " shares", "drop": ["url"]},
    {"label": "gas-turbine", "source": "uci", "id": 551, "task": "regression", "target": "NOX", "drop": ["CO", "TEY"]},
    {"label": "beijing-pm25", "source": "uci", "id": 381, "task": "regression", "target": "pm2.5"},
    {"label": "metro-traffic", "source": "uci", "id": 492, "task": "regression", "target": "traffic_volume", "drop": ["date_time"]},
    {"label": "tetouan-power", "source": "uci", "id": 849, "task": "regression", "target": "Zone 1 Power Consumption",
     "drop": ["DateTime", "Zone 2  Power Consumption", "Zone 3  Power Consumption"]},
    # ---- regression, medium ----
    {"label": "appliances-energy", "source": "uci", "id": 374, "task": "regression", "target": "Appliances", "drop": ["date"]},
    {"label": "bike-sharing", "source": "uci", "id": 275, "task": "regression", "target": "cnt", "drop": ["dteday", "casual", "registered"]},
    {"label": "parkinsons-telemonitoring", "source": "uci", "id": 189, "task": "regression", "target": "total_UPDRS", "drop": ["motor_UPDRS", "subject#"]},
    {"label": "communities-crime", "source": "uci", "id": 183, "task": "regression", "target": "ViolentCrimesPerPop",
     "drop": ["state", "county", "community", "communityname", "fold"]},
    {"label": "ailerons", "source": "local", "file": "Ailerons_296.csv", "task": "regression", "target": "climbRate"},
    {"label": "combined-cycle", "source": "uci", "id": 294, "task": "regression", "target": "PE"},
    # ---- non-KB regression candidates ----
    {"label": "seoul-bike", "source": "uci", "id": 560, "task": "regression", "target": "Rented Bike Count",
     "drop": ["Date", "Functioning Day"]},
    {"label": "apartment-rent", "source": "uci", "id": 555, "task": "regression", "target": "price",
     "drop": ["title", "body", "amenities", "address", "price_display", "currency", "time"]},
    {"label": "garment-productivity", "source": "uci", "id": 597, "task": "regression", "target": "actual_productivity"},
    {"label": "infrared-thermography", "source": "uci", "id": 925, "task": "regression", "target": "aveOralM",
     "drop": ["aveOralF"]},
    {"label": "kdd98", "source": "local", "file": "KDD98_42343.csv", "task": "classification", "target": "TARGET_B",
     "drop": ["TARGET_D"]},
    {"label": "ova-breast", "source": "local", "file": "OVA_Breast_1128.csv", "task": "classification", "target": "Tissue"},
    {"label": "2dplanes-cls", "source": "local", "file": "2dplanes_727.csv", "task": "classification", "target": "binaryClass"},
    {"label": "2dplanes-reg", "source": "local", "file": "2dplanes_215.csv", "task": "regression", "target": "y"},
    {"label": "wine-reviews", "source": "local", "file": "wine_43259.csv", "task": "regression", "target": "points",
     "drop": ["description", "designation", "winery", "title"]},
    {"label": "cars-price", "source": "local", "file": "cars_46914.csv", "task": "regression", "target": "Price"},
    {"label": "kaggle-bike", "source": "local", "file": "Kaggle_bike_sharing_demand_challange_1414.csv",
     "task": "regression", "target": "count", "drop": ["time"]},
    {"label": "particulate-pm25", "source": "local", "file": "particulate-matter-ukair-2017_42207.csv",
     "task": "regression", "target": "PM.sub.2.5..sub..particulate.matter..Hourly.measured.",
     "drop": ["datetime", "PM.sub.10..sub..particulate.matter..Hourly.measured."]},
    {"label": "colleges-usnews", "source": "local", "file": "colleges_usnews_538.csv", "task": "regression", "target": "Average_Combined_SAT_score"},
    # ---- regression, small ----
    {"label": "student-performance", "source": "uci", "id": 320, "task": "regression", "target": "G3", "drop": ["G1", "G2"]},
    {"label": "real-estate", "source": "uci", "id": 477, "task": "regression", "target": "Y house price of unit area"},
]


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # UCI occasionally ships a leading space in the target name.
    return df


def _sanitize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Make every column acceptable to the shared benchmark preprocessor.

    * object / mixed columns become strings with an explicit ``missing`` token
      (OrdinalEncoder cannot mix floats and strings);
    * all-NaN columns are dropped;
    * infinities in numeric columns become NaN (the imputer handles them).
    """
    df = df.copy()
    for column in df.columns:
        series = df[column]
        if series.dtype == object or str(series.dtype) in {"string", "category"}:
            values = series.astype("string").fillna("missing").astype(str)
            # A CSV round-trip lets pandas re-infer "0"/"1" as numbers inside
            # an otherwise textual column, producing mixed int/str arrays that
            # OrdinalEncoder rejects.  Prefix numeric-looking tokens so the
            # column is unambiguously textual when the benchmark reloads it.
            values = values.map(
                lambda v: f"n_{v}" if _NUMERIC_TOKEN.match(v) else v
            )
            df[column] = values
        else:
            df[column] = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
    empty = [column for column in df.columns if df[column].isna().all()]
    if empty:
        df = df.drop(columns=empty)
    return df


def _from_uci(spec: dict[str, Any]) -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo
    data = fetch_ucirepo(id=spec["id"])
    X = data.data.features
    y = data.data.targets
    if X is None:
        raise ValueError("ucimlrepo returned no features")
    X = _clean_columns(X)
    if y is not None:
        y = _clean_columns(y)
        df = pd.concat([X, y], axis=1)
    else:
        df = X
    return df


def _from_uci_zip(spec: dict[str, Any]) -> pd.DataFrame:
    zpath = DOWNLOADS / spec["zip"]
    if not zpath.exists():
        raise FileNotFoundError(zpath)
    with zipfile.ZipFile(zpath) as zf:
        with zf.open(spec["member"]) as fh:
            if spec.get("headerless"):
                df = pd.read_csv(fh, sep=spec.get("sep", ","), header=None)
                n = spec.get("n_features")
                if n is None:
                    raise ValueError("n_features required for headerless data")
                df.columns = [f"f{i:04d}" for i in range(n)] + ["class"]
            else:
                df = pd.read_csv(fh, sep=spec.get("sep", ","))
    return _clean_columns(df)


def _from_local(spec: dict[str, Any]) -> pd.DataFrame:
    path = LOCAL_SRC / spec["file"]
    if not path.exists():
        raise FileNotFoundError(path)
    return _clean_columns(pd.read_csv(path, low_memory=False))


def _profile(df: pd.DataFrame, target: str, task: str) -> dict[str, Any]:
    if target not in df.columns:
        # tolerate whitespace / case differences
        matches = [c for c in df.columns if c.strip().lower() == target.strip().lower()]
        if not matches:
            raise KeyError(f"target {target!r} not in columns: {list(df.columns)[:20]} ...")
        target = matches[0]
    y = df[target]
    out: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_features": int(df.shape[1] - 1),
        "target": target,
        "task_type": task,
        "n_missing_cells": int(df.isna().sum().sum()),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "target_missing": int(y.isna().sum()),
        "target_n_unique": int(y.nunique(dropna=True)),
        "dtypes": {k: int(v) for k, v in df.dtypes.astype(str).value_counts().items()},
    }
    if task == "classification":
        vc = y.value_counts(dropna=True)
        out["class_counts"] = {str(k): int(v) for k, v in vc.head(30).items()}
        out["majority_share"] = float(vc.iloc[0] / vc.sum()) if len(vc) else None
        out["minority_count"] = int(vc.iloc[-1]) if len(vc) else None
    else:
        out["target_summary"] = {
            "mean": float(y.mean()), "std": float(y.std()),
            "min": float(y.min()), "max": float(y.max()),
            "zeros": int((y == 0).sum()),
        }
    return out


def stage(spec: dict[str, Any], force: bool = False) -> dict[str, Any]:
    label = spec["label"]
    outdir = CAND / label
    csv = outdir / "data.csv"
    prof = outdir / "profile.json"
    if csv.exists() and prof.exists() and not force:
        return json.loads(prof.read_text())

    if spec["source"] == "uci":
        df = _from_uci(spec)
    elif spec["source"] == "uci_zip":
        df = _from_uci_zip(spec)
    elif spec["source"] == "local":
        df = _from_local(spec)
    else:
        raise ValueError(spec["source"])

    target = spec["target"]
    matches = [c for c in df.columns if c.strip().lower() == target.strip().lower()]
    if not matches:
        raise KeyError(f"{label}: target {target!r} not found; columns={list(df.columns)[:30]}")
    target = matches[0]
    drop = [c for c in spec.get("drop", []) if c in df.columns]
    df = df.drop(columns=drop + [c for c in df.columns if c != target and c.lower() == target.lower()])
    # Keep the target last for readability.
    cols = [c for c in df.columns if c != target] + [target]
    df = df[cols]
    # Missing labels cannot be imputed: the outer splitter requires a finite
    # target.  Drop those rows here so every staged candidate is directly
    # usable by the shared benchmark loader.
    df = df[df[target].notna()].reset_index(drop=True)
    feature_cols = [c for c in df.columns if c != target]
    df[feature_cols] = _sanitize_features(df[feature_cols])

    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv, index=False)
    profile = _profile(df, target, spec["task"])
    profile.update({
        "label": label,
        "source": spec["source"],
        "source_id": spec.get("id") or spec.get("file") or spec.get("zip"),
        "dropped_columns": drop,
    })
    prof.write_text(json.dumps(profile, ensure_ascii=False, indent=2))
    return profile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    labels = [s.strip() for s in args.only.split(",") if s.strip()]
    specs = [s for s in CANDIDATES if not labels or s["label"] in labels]
    if args.list:
        for s in specs:
            print(f"{s['label']:<30} {s['source']:<8} {s['task']:<15} {s.get('id') or s.get('file') or s.get('zip')}")
        return 0

    failed = []
    for spec in specs:
        try:
            p = stage(spec, force=args.force)
            print(f"OK   {p['label']:<30} {p['n_rows']:>7} x {p['n_features']:>5} "
                  f"target={p['target']!r} uniq={p['target_n_unique']} "
                  f"maj={p.get('majority_share')}")
        except Exception as exc:  # noqa: BLE001
            failed.append((spec["label"], str(exc)))
            print(f"FAIL {spec['label']:<30} {type(exc).__name__}: {exc}", file=sys.stderr)
    if failed:
        print(f"\n{len(failed)} failed: {[f[0] for f in failed]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
