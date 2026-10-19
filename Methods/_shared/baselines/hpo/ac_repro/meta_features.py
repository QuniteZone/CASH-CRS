"""Auto-CASH seven-feature statistics, computed independently of CRS.

Missing attribute values are excluded from cardinalities. Missing targets are
rejected. Numeric attributes are determined by dtype, with optional explicit
categorical overrides; low cardinality alone does not change attribute type.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .config import META_FEATURE_NAMES

FEATURE_VERSION = "ac-seven-dtype-v1"


def identify_target_column(df: pd.DataFrame) -> str:
    """Legacy convenience; knowledge builds must supply an explicit target."""
    for name in ("class", "Class", "CLASS", "target", "Target"):
        if name in df.columns:
            return name
    return df.columns[-1]


def is_categorical(series: pd.Series) -> bool:
    return is_bool_dtype(series.dtype) or not is_numeric_dtype(series.dtype)


def compute_training_features(
    X: pd.DataFrame, y, categorical_columns=(),
) -> dict[str, float]:
    """Compute statistics using only the supplied raw partition."""
    X = pd.DataFrame(X)
    y = pd.Series(np.asarray(y).reshape(-1))
    if X.empty or len(X) != len(y):
        raise ValueError("Features and target must have matching nonempty rows")
    if not X.columns.is_unique:
        raise ValueError("Attribute names must be unique")
    if y.isna().any():
        raise ValueError("Missing target values are not supported")
    declared = set(categorical_columns)
    if not declared.issubset(X.columns):
        raise ValueError("Declared categorical attributes are absent")
    categorical = [c for c in X if c in declared or is_categorical(X[c])]
    numeric = X.shape[1] - len(categorical)
    cardinalities = [X[c].nunique(dropna=True) for c in categorical]
    return {
        "mf0": float(y.nunique()),
        "mf2": float(y.value_counts(normalize=True).max()),
        "mf4": float(numeric),
        "mf6": float(numeric / X.shape[1]),
        "mf7": float(X.shape[1]),
        "mf9": float(min(cardinalities)) if cardinalities else 0.0,
        "mf13": float(max(cardinalities)) if cardinalities else 0.0,
    }


def compute_meta_features(
    df: pd.DataFrame, target_col: Optional[str] = None,
    categorical_columns=(),
) -> dict[str, float]:
    if df.empty:
        raise ValueError("DataFrame is empty")
    if target_col is None:
        target_col = identify_target_column(df)
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found")
    return compute_training_features(
        df.drop(columns=[target_col]), df[target_col], categorical_columns,
    )


def meta_feature_vector(df: pd.DataFrame, target_col: Optional[str] = None) -> np.ndarray:
    meta = compute_meta_features(df, target_col)
    return np.array([meta[name] for name in META_FEATURE_NAMES], dtype=np.float64)
