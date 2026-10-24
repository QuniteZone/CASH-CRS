#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble the v2 35-dataset CASH benchmark.

Sources
-------
* ``kept``    : the 14 v1 datasets whose behaviour is still suitable; their
                files and metadata are copied byte-for-byte from
                ``DATA/Benchmark`` so v1/v2 comparisons remain anchored.
* ``candidate``: newly screened datasets staged under ``candidates/<label>``.

Screening rules (applied before this script runs):
* no exact-name/ID overlap with the CASH knowledge base (344 datasets);
* no saturation (accuracy >= 0.98, or within 2 points of the majority
  baseline; R² >= 0.98);
* no unlearnable dataset (accuracy <= majority + 2 points; R² < 0.05).

The builder only materialises the already-approved selection.  It drops
missing labels and exact duplicate rows for *new* datasets, writes
``metadata.json`` + ``dataset_index.csv/json`` + ``dataset_overview.md``.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
V1 = PROJECT / "DATA" / "Benchmark"
OUT = ROOT / "datasets"
CAND = ROOT / "candidates"

# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
# label, source dataset name, task, target, drop columns, auxiliary labels
KEPT = [
    ("scene_312", "scene", "classification", "Urban",
     ["Beach", "Sunset", "FallFoliage", "Field", "Mountain"],
     ["Beach", "Sunset", "FallFoliage", "Field", "Mountain"]),
    ("BachChoralHarmony_4552", "BachChoralHarmony", "classification", "V17", [], []),
    ("cpu_act_761", "cpu_act", "classification", "binaryClass", [], []),
    ("delta_ailerons_803", "delta_ailerons", "classification", "binaryClass", [], []),
    ("default-of-credit-card-clients_42477", "default-of-credit-card-clients",
     "classification", "y", [], []),
    ("pol_201", "pol", "regression", "foo", [], []),
    ("elevators_216", "elevators", "regression", "Goal", [], []),
    ("houses_537", "houses", "regression", "median_house_value", [], []),
    ("socmob_541", "socmob", "regression", "counts_for_sons_current_occupation", [], []),
    ("house_16H_574", "house_16H", "regression", "price", [], []),
    ("delays_zurich_transport_42495", "delays_zurich_transport", "regression", "delay", [], []),
    ("superconduct_43174", "superconduct", "regression", "critical_temp", [], []),
    ("airfoil_self_noise_44957", "airfoil_self_noise", "regression", "sound_pressure", [], []),
    ("concrete_compressive_strength_44959", "concrete_compressive_strength",
     "regression", "strength", [], []),
]

# New datasets: label, candidate dir, source description, target, task,
# drop columns (already applied while staging), domain, description.
NEW = [
    # --- classification (13) ---
    ("dota2", "dota2", "UCI 367 Dota2 Games Results", "win", "classification",
     "游戏", "Dota2 对局结果：根据双方阵容预测天辉是否获胜，115 个类别特征、约 10 万局。"),
    ("2dplanes-cls", "2dplanes-cls", "OpenML 727 2dplanes (binary)", "binaryClass",
     "classification", "合成/线性",
     "40,768 行、10 个连续特征的合成二分类数据，目标由线性平面符号生成。"),
    ("dry-bean", "dry-bean", "UCI 602 Dry Bean", "Class", "classification",
     "农业", "13,611 颗干豆的 16 个形态特征，7 类豆种识别。"),
    ("in-vehicle-coupon", "in-vehicle-coupon", "UCI 603 In-Vehicle Coupon",
     "Y", "classification", "市场营销",
     "12,684 条驾驶场景记录，预测驾驶员是否接受车内优惠券。"),
    ("support2", "support2", "UCI 880 SUPPORT2", "death", "classification",
     "医疗", "9,105 名重症患者的 42 项临床特征，预测院内死亡。"),
    ("qsar-oral", "qsar-oral", "UCI 508 QSAR Oral Toxicity", "class",
     "classification", "化学/毒理",
     "8,992 个化合物的 1,024 位分子指纹，预测口服毒性。"),
    ("students-dropout", "students-dropout", "UCI 697 Students' Dropout",
     "Target", "classification", "教育",
     "4,424 名学生的 36 项入学与学业特征，三分类：退学/在读/毕业。"),
    ("iranian-churn", "iranian-churn", "UCI 563 Iranian Churn", "Churn",
     "classification", "电信", "3,150 名伊朗电信用户的 13 项特征，预测客户流失。"),
    ("obesity", "obesity", "UCI 544 Obesity Levels", "NObeyesdad",
     "classification", "健康", "2,111 人的饮食习惯与身体特征，7 级肥胖程度分类。"),
    ("ova-breast", "ova-breast", "OpenML 1128 OVA Breast", "Tissue",
     "classification", "生物/基因",
     "1,545 个乳腺组织样本、10,935 个基因表达特征，二分类。"),
    ("raisin", "raisin", "UCI 850 Raisin", "Class",
     "classification", "农业/食品",
     "900 颗葡萄干的 7 项形态特征，二分类 Kecimen/Besni 品种。"),
    ("diabetic-retinopathy", "diabetic-retinopathy", "UCI 329 Diabetic Retinopathy",
     "Class", "classification", "医疗",
     "1,151 名糖尿病患者的 21 项临床指标，预测视网膜病变。"),
    ("online-shoppers", "online-shoppers",
     "UCI 468 Online Shoppers Purchasing Intention", "Revenue",
     "classification", "电子商务",
     "12,330 条网站会话的 17 项页面行为特征，预测会话是否产生购买。"),
    # --- regression (8) ---
    ("gas-turbine", "gas-turbine", "UCI 551 Gas Turbine CO/NOx", "NOX",
     "regression", "能源", "36,733 条燃气轮机工况记录，预测 NOx 排放。"),
    ("beijing-pm25", "beijing-pm25", "UCI 381 Beijing PM2.5", "pm2.5",
     "regression", "环境", "43,824 小时的 Beijing 气象与污染记录，预测 PM2.5。"),
    ("seoul-bike", "seoul-bike", "UCI 560 Seoul Bike Sharing Demand",
     "Rented Bike Count", "regression", "交通",
     "8,760 小时的首尔共享单车租赁量与天气记录，预测每小时租车数。"),
    ("tetouan-power", "tetouan-power", "UCI 849 Tetouan City Power",
     "Zone 1 Power Consumption", "regression", "能源",
     "52,416 个半小时粒度的天气与用电记录，预测 1 区电力负荷。"),
    ("apartment-rent", "apartment-rent", "UCI 555 Apartment for Rent",
     "price", "regression", "房产",
     "99,826 条公寓出租信息（已去除标题/正文等文本列），预测月租金。"),
    ("wine-reviews", "wine-reviews", "OpenML 43259 Wine Reviews", "points",
     "regression", "食品",
     "约 15 万条葡萄酒评论（去重后写入），根据产地/品种/价格预测评分。"),
    ("appliances-energy", "appliances-energy", "UCI 374 Appliances Energy",
     "Appliances", "regression", "能源",
     "19,735 条室内环境与电器能耗记录，预测电器用电量。"),
    ("parkinsons-telemonitoring", "parkinsons-telemonitoring",
     "UCI 189 Parkinsons Telemonitoring", "total_UPDRS", "regression",
     "医疗", "5,875 条帕金森患者语音与临床记录，预测 UPDRS 总分。"),
]


def _copy_kept(item: tuple) -> dict[str, Any]:
    label, name, task, target, drop, aux = item
    index = pd.read_csv(V1 / "dataset_index.csv")
    row = index[index["label"] == label]
    if row.empty:
        raise KeyError(f"kept label not in v1 index: {label}")
    folder = row.iloc[0]["folder"]
    src_dir = V1 / folder
    dst_dir = OUT / label
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / "data.csv", dst_dir / "data.csv")

    metadata = json.loads((src_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["benchmark_version"] = 2
    metadata["source"] = "kept_v1"
    metadata["selection_reason"] = "v1 dataset retained after saturation review"
    metadata["auxiliary_label_columns"] = aux
    metadata["drop_columns"] = drop
    metadata["target_column"] = target
    metadata["task_type"] = task
    (dst_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "openml_id": metadata.get("openml_id"),
        "name": metadata.get("openml_name") or name,
        "label": label,
        "task_type": task,
        "domain": metadata.get("domain", ""),
        "n_rows": metadata["n_rows"],
        "n_features": metadata["n_features"],
        "n_auxiliary_labels": len(aux),
        "n_missing_cells": metadata.get("n_missing_cells", 0),
        "n_duplicate_rows": metadata.get("n_duplicate_rows", 0),
        "target_column": target,
        "folder": f"datasets/{label}",
    }


_NUMERIC_TOKEN = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def _sanitize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Make every feature column uniformly numeric or uniformly string.

    Categorical columns sometimes carry numeric-looking tokens (``"1"``,
    ``"1.5"``) that pandas may re-infer as numbers on a later CSV read.  The
    shared OrdinalEncoder rejects a column mixing floats and strings, so we
    prefix such tokens and stringify the whole column once, here, at the
    benchmark boundary.  All-NaN columns carry no information and are dropped.
    """
    df = df.copy()
    for column in df.columns:
        series = df[column]
        if series.dtype == object or str(series.dtype) in {"string", "category"}:
            values = series.astype("string").fillna("missing").astype(str)
            df[column] = values.map(
                lambda v: f"n_{v}" if _NUMERIC_TOKEN.match(v) else v
            )
        else:
            df[column] = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
    empty = [column for column in df.columns if df[column].isna().all()]
    if empty:
        df = df.drop(columns=empty)
    return df


def _write_new(item: tuple) -> dict[str, Any]:
    label, cand, source, target, task, domain, description = item
    src = CAND / cand / "data.csv"
    df = pd.read_csv(src, low_memory=False)
    if target not in df.columns:
        raise KeyError(f"{label}: target {target!r} missing from {src}")
    n_raw = len(df)
    df = df[df[target].notna()].reset_index(drop=True)
    n_missing_target = n_raw - len(df)
    feature_cols = [c for c in df.columns if c != target]
    n_missing_raw = int(df.isna().sum().sum())
    # Sanitise before de-duplicating: stringifying categorical tokens can merge
    # rows that differed only in their raw representation.
    df[feature_cols] = _sanitize_features(df[feature_cols])
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dupes = n_before - len(df)
    # Keep the target last.
    df = df[[c for c in df.columns if c != target] + [target]]

    dst_dir = OUT / label
    dst_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst_dir / "data.csv", index=False)

    feature_columns = [str(c) for c in df.columns if c != target]
    metadata: dict[str, Any] = {
        "metadata_version": 1,
        "benchmark_version": 2,
        "label": label,
        "source": "candidate",
        "source_dataset": source,
        "task_type": task,
        "domain": domain,
        "description": description,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_features": int(len(feature_columns)),
        "n_auxiliary_labels": 0,
        "target_column": target,
        "auxiliary_label_columns": [],
        "drop_columns": [],
        "feature_columns": feature_columns,
        "n_missing_cells": n_missing_raw,
        "n_duplicate_rows": 0,
        "n_duplicate_rows_removed": int(n_dupes),
        "n_rows_dropped_missing_target": int(n_missing_target),
    }
    if task == "classification":
        counts = df[target].value_counts(dropna=False)
        metadata["target_kind"] = "binary" if len(counts) == 2 else "multiclass"
        metadata["target_n_unique"] = int(len(counts))
        metadata["target_summary"] = "; ".join(
            f"{k}={v}" for k, v in counts.head(10).items()
        )
    else:
        series = pd.to_numeric(df[target], errors="coerce")
        metadata["target_kind"] = "continuous"
        metadata["target_n_unique"] = int(series.nunique())
        metadata["target_summary"] = {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    (dst_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "openml_id": "",
        "name": source,
        "label": label,
        "task_type": task,
        "domain": domain,
        "n_rows": metadata["n_rows"],
        "n_features": metadata["n_features"],
        "n_auxiliary_labels": 0,
        "n_missing_cells": metadata["n_missing_cells"],
        "n_duplicate_rows": metadata["n_duplicate_rows"],
        "target_column": target,
        "folder": f"datasets/{label}",
    }


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rows = [_copy_kept(item) for item in KEPT] + [_write_new(item) for item in NEW]

    index = pd.DataFrame(rows)
    index.to_csv(ROOT / "dataset_index.csv", index=False)
    (ROOT / "dataset_index.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cls = index[index.task_type == "classification"]
    reg = index[index.task_type == "regression"]
    lines = [
        "# CASH benchmark v2 — 35 datasets",
        "",
        f"Classification: {len(cls)} · Regression: {len(reg)}",
        "",
        "| # | label | task | rows | features | domain | source |",
        "|---:|---|---|---:|---:|---|---|",
    ]
    for i, row in index.iterrows():
        lines.append(
            f"| {i + 1} | `{row['label']}` | {row['task_type']} | "
            f"{int(row['n_rows']):,} | {int(row['n_features']):,} | "
            f"{row['domain']} | {row['name']} |"
        )
    lines += [
        "",
        "## Size buckets",
        "",
        "| bucket | n |",
        "|---|---:|",
    ]
    for name, mask in [
        ("<1k", index.n_rows < 1000),
        ("1k–5k", (index.n_rows >= 1000) & (index.n_rows < 5000)),
        ("5k–20k", (index.n_rows >= 5000) & (index.n_rows < 20000)),
        (">20k", index.n_rows >= 20000),
    ]:
        lines.append(f"| {name} | {int(mask.sum())} |")
    lines += ["", "## Feature buckets", "", "| bucket | n |", "|---|---:|"]
    for name, mask in [
        ("<20", index.n_features < 20),
        ("20–49", (index.n_features >= 20) & (index.n_features < 50)),
        ("50–99", (index.n_features >= 50) & (index.n_features < 100)),
        ("≥100", index.n_features >= 100),
    ]:
        lines.append(f"| {name} | {int(mask.sum())} |")
    lines += [
        "",
        "## Provenance",
        "",
        "- OpenML was unreachable from this host; new datasets come from UCI",
        "  (`ucimlrepo` / static archives) and the local OpenML CSV snapshot",
        "  corpus, screened against the 344 datasets already in the CASH KB.",
        "- `kept_v1` rows are copied unchanged from `DATA/Benchmark`.",
        "- New rows have missing labels and exact duplicate rows removed before",
        "  writing; this is recorded in each `metadata.json`.",
    ]
    (ROOT / "dataset_overview.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(index)} datasets to {OUT}")
    print(index.groupby("task_type").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
