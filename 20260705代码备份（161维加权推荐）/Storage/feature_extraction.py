"""
feature_extraction.py — 元特征提取工具

提供从 CSV 数据集提取元特征、加载元特征缓存、筛选保留特征等功能。
"""
import os
import json
import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from Utils.config_loader import load_config

logger = logging.getLogger(__name__)

# 元特征缓存（全局单次加载，子进程共享 Copy-on-Write）
_META_CACHE = None
_META_CACHE_PATH = None


def get_kept_features():
    """从配置加载保留元特征列表。

    受 feature_selection.enabled 控制：
    - enabled=True  -> 返回 kept_features 列表
    - enabled=False -> 返回 None（使用全部特征）

    注意：相似度计算采用加权线性差分，仅使用 model_weight_coeff 中
    有权重的特征。此函数仅控制特征提取阶段的输出维度。
    """
    config = load_config()
    fs_config = config.get("feature_selection", {})
    if not fs_config.get("enabled", True):
        logger.info("[*] 特征选择已禁用，将使用全部可用特征")
        return None
    return config.get("kept_features", [])


def load_meta_cache(cache_path):
    """加载元特征缓存 JSON 到全局变量。"""
    global _META_CACHE, _META_CACHE_PATH
    if _META_CACHE is not None and _META_CACHE_PATH == cache_path:
        return
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            _META_CACHE = json.load(f)
        _META_CACHE_PATH = cache_path
        logger.info("[*] 元特征缓存已加载: %d 个数据集", len(_META_CACHE))
    else:
        logger.warning("[!] 元特征缓存文件不存在: %s", cache_path)
        _META_CACHE = {}


def get_meta_cache():
    """获取当前元特征缓存。"""
    return _META_CACHE


def extract_features(csv_path, task_type, target_col=None, meta_cache=None):
    """提取目标数据集的 Explicit 元特征字典，并筛选为保留特征子集。

    受 feature_selection.enabled 控制：
    - enabled=True  -> 只保留 kept_features 列表中的特征
    - enabled=False -> 保留提取器输出的全部特征

    优先使用缓存中的元特征（若已加载），兜底调用 MetaFeatureExtractor。

    Parameters
    ----------
    csv_path : str
        CSV 文件路径。
    task_type : str
        任务类型（"classification" 或 "regression"）。
    target_col : str or None
        目标列名，为 None 时使用最后一列。
    meta_cache : dict or None
        元特征缓存字典，为 None 时使用全局缓存。

    Returns
    -------
    dict or None
        筛选后的元特征字典，失败返回 None。
    """
    kept_features = get_kept_features()
    cache = meta_cache if meta_cache is not None else _META_CACHE

    # ── 优先查缓存 ──
    if cache:
        ds_name = os.path.splitext(os.path.basename(csv_path))[0]
        if ds_name in cache:
            raw = cache[ds_name]
            if raw and isinstance(raw, dict) and "error" not in raw:
                if kept_features is None:
                    # 特征选择已禁用，返回全部可用特征
                    return dict(raw)
                filtered = {}
                for feat in kept_features:
                    if feat in raw:
                        filtered[feat] = raw[feat]
                if len(filtered) == len(kept_features):
                    return filtered
                else:
                    for feat in kept_features:
                        if feat not in filtered:
                            filtered[feat] = 0.0
                    return filtered

    from MetaFeatures.extractor import MetaFeatureExtractor

    df = pd.read_csv(csv_path)
    if target_col is None or target_col not in df.columns:
        target_col = df.columns[-1]
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()

    for col in X.columns:
        if X[col].dtype == "object" or str(X[col].dtype) == "category":
            mode_val = X[col].mode()
            X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        else:
            mean_val = X[col].mean()
            X[col].fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
    if y.isnull().any():
        if y.dtype == "object" or str(y.dtype) == "category":
            mode_val = y.mode()
            y.fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
        else:
            mean_val = y.mean()
            y.fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
    if y.dtype == "object" or str(y.dtype) == "category":
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)

    task_int = 1 if task_type == "classification" else 0
    extractor = MetaFeatureExtractor()
    meta_data, _ = extractor.run(X, y, task_type=task_int)
    meta_feat = meta_data.get("meta_features", {})
    if not meta_feat:
        logger.warning("    警告: 提取到空的 meta_features")
        return None

    if kept_features is None:
        # 特征选择已禁用，返回全部特征
        return dict(meta_feat)

    # 只保留 kept_features 中的特征
    filtered = {}
    for feat in kept_features:
        if feat in meta_feat:
            filtered[feat] = meta_feat[feat]
    if len(filtered) != len(kept_features):
        logger.warning("    警告: %s 缺少 %d 个特征，已用 0.0 填充。",
                       os.path.basename(csv_path), len(kept_features) - len(filtered))
        for feat in kept_features:
            if feat not in filtered:
                filtered[feat] = 0.0

    return filtered
