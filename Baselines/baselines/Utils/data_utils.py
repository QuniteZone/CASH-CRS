"""
data_utils.py — 数据集工具函数

提供数据集系列名提取、任务类型判定、ID 生成等通用功能。
从 experiences/2.CRSHyperparameterOptimization/utils.py 迁移而来。
"""
import os
import re
import logging
import warnings
import pandas as pd

logger = logging.getLogger(__name__)


def get_dataset_series(file_name):
    """
    从文件名提取数据集系列名，用于留一法同系列排除。

    规则：去掉 .csv 后缀 → 去掉末尾 OpenML ID（_数字） → 再去掉末尾含数字的片段。
    例如：
      Airlines_DepDelay_1M_42721.csv → Airlines_DepDelay
      Airlines_DepDelay_10M_42728.csv → Airlines_DepDelay
      GTSRB-HOG01_41986.csv → GTSRB
      quake_209.csv → quake
      kropt_184.csv → kropt
    """
    name = file_name.replace(".csv", "")
    name = re.sub(r"_\d+$", "", name)
    while True:
        match = re.search(r"(?:[-_][A-Za-z]*\d+[A-Za-z]*|\d+)$", name)
        if not match:
            break
        name = name[:match.start()]
    return name


def dataset_id(idx):
    """生成数据集 ID: D_001, D_002, ..."""
    return f"D_{idx:03d}"


def weight_name(alpha, beta, gamma, step=0.1):
    """生成权重 ID: W_00_01_09 → (α=0.0, β=0.1, γ=0.9)"""
    prec = len(str(step).split(".")[1]) if "." in str(step) else 0
    mult = 10 ** prec
    width = prec + 1
    return (f"W_{int(round(alpha*mult)):0{width}d}"
            f"_{int(round(beta*mult)):0{width}d}"
            f"_{int(round(gamma*mult)):0{width}d}")


def get_datasets_task_type(dataset_name, dataset_path):
    """
    综合分析数据集的任务类型（结合 OpenML 元数据和 CSV 实际数据）。

    Parameters
    ----------
    dataset_name : str
        数据集名称，例如 "BachChoralHarmony_4552"。
    dataset_path : str
        CSV 文件所在目录路径。

    Returns
    -------
    dict
        任务类型判定结果。
    """
    from openml import datasets

    datasetID = int(dataset_name.split("_")[-1])
    dataset = datasets.get_dataset(datasetID)

    target_col = dataset.default_target_attribute
    qualities = dataset.qualities or {}
    num_classes = qualities.get("NumberOfClasses")

    target_feature_type = None
    if target_col and dataset.features:
        for feat in dataset.features.values():
            if feat.name == target_col:
                target_feature_type = feat.data_type
                break

    if num_classes is not None and num_classes > 0:
        task_type = "classification"
    elif num_classes is not None and num_classes == 0:
        task_type = "regression"
    else:
        task_type = "unknown"
        if target_col:
            if dataset.features:
                for feat in dataset.features.values():
                    if feat.name == target_col:
                        task_type = "classification" if feat.data_type == "nominal" else "regression"
                        break
        if task_type == "unknown" and dataset.features:
            feat_list = list(dataset.features.values())
            nominal_feats = [f for f in feat_list if f.data_type == "nominal"]
            if len(nominal_feats) == 1:
                task_type = "classification"
            elif len(nominal_feats) == 0:
                task_type = "regression"
        if task_type == "unknown":
            task_type = "regression"

    filepath = os.path.join(dataset_path, dataset_name + ".csv")
    csv_unique = None
    csv_dtype = None
    csv_target_col = None

    if os.path.exists(filepath):
        try:
            df = pd.read_csv(filepath, nrows=50000)
            if df.shape[1] >= 2:
                col_name = target_col if (target_col and target_col in df.columns) else df.columns[-1]
                col_data = df[col_name]
                csv_unique = int(col_data.nunique())
                csv_dtype = col_data.dtype.name
                csv_target_col = col_name
        except Exception:
            pass

    if not csv_unique:
        verdict, reason = task_type, "仅OpenML(CSV不可读)"
    elif not target_col and csv_dtype == "object" and csv_unique > 100:
        verdict, reason = "unknown", "目标列不明(fallback列高基数文本)"
    elif task_type == "classification" and target_feature_type == "nominal":
        verdict, reason = "classification", "OpenML(nominal特征)"
    elif num_classes is not None and num_classes > 0:
        verdict, reason = "classification", "OpenML(NumberOfClasses>0)"
    elif csv_dtype == "object":
        verdict, reason = "classification", "CSV(字符串目标列)"
    elif csv_unique <= 3 and task_type == "regression":
        verdict, reason = "classification", "CSV(唯一值≤3,OpenML误标记)"
    elif csv_unique >= 100:
        verdict, reason = "regression", "CSV(高基数)"
    elif task_type == "regression":
        verdict, reason = "regression", "OpenML"
    else:
        verdict, reason = task_type, "默认推断"

    if not target_col:
        target_col = csv_target_col

    return {
        "file_name": dataset_name,
        "task_type": task_type,
        "verdict": verdict,
        "verdict_reason": reason,
        "target_col": target_col,
        "csv_target_col": csv_target_col,
        "csv_unique": csv_unique,
        "csv_dtype": csv_dtype,
        "num_classes": num_classes,
        "target_feature_type": target_feature_type,
    }
