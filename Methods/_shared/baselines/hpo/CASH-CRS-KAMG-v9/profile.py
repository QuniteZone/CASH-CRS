"""Training-set profile for the KAMG-CASH prompt.

All numbers are computed from the raw training partition.  Domain / one-line
description / full-dataset size come from an offline metadata table; when the
table has no entry, the profile omits those fields rather than inventing them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_META_PATH = ROOT / "DATA" / "Knowledge" / "kamg_cash" / "dataset_meta.yaml"


def _num(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "nan"
    return f"{number:.{digits}g}"


def _fmt4(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def load_metadata(path: Optional[object] = None) -> dict:
    """Load the offline metadata table; missing file yields ``{}``."""
    location = Path(str(path)) if path else DEFAULT_META_PATH
    if not location.is_file():
        return {}
    try:
        payload = yaml.safe_load(location.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    data = payload.get("datasets") if isinstance(payload, Mapping) else None
    return dict(data or {}) if isinstance(data, Mapping) else {}


def lookup_metadata(meta: Mapping[str, Any], dataset: str,
                    openml_name: Optional[str] = None) -> Optional[dict]:
    """Exact label / OpenML name / normalized name lookup, in that order."""
    keys = [str(dataset or "").strip()]
    if openml_name:
        keys.append(str(openml_name).strip())
    for key in keys:
        if key and key in meta:
            return dict(meta[key] or {})
    lowered = {str(key).lower(): value for key, value in meta.items()}
    for key in keys:
        if key and key.lower() in lowered:
            return dict(lowered[key.lower()] or {})
    return None


def _feature_summary(X) -> str:
    try:
        dtypes = X.dtypes
        numeric = int(sum(1 for dtype in dtypes if getattr(dtype, "kind", "") in "iufc"))
        total = int(len(dtypes))
    except Exception:  # noqa: BLE001 - X may be an array-like in unit tests
        shape = getattr(X, "shape", (0, 0))
        numeric, total = int(shape[1]), int(shape[1])
    if total == 0:
        return "no recorded features"
    if numeric == total:
        return "all numeric"
    if numeric == 0:
        return "all categorical"
    return f"{numeric} numeric and {total - numeric} categorical"


def _missing_rate(X) -> float:
    try:
        cells = int(getattr(X, "size", 0))
        if cells <= 0:
            return 0.0
        return float(X.isna().sum().sum()) / float(cells)
    except Exception:  # noqa: BLE001
        return 0.0


def _zero_fraction(X) -> float:
    try:
        numeric = X.select_dtypes(include="number")
        cells = int(numeric.size)
        if cells <= 0:
            return 0.0
        return float((numeric == 0).sum().sum()) / float(cells)
    except Exception:  # noqa: BLE001
        return 0.0


def _classification_target(y) -> str:
    try:
        import pandas as pd
        counts = pd.Series(y).value_counts(normalize=True, dropna=True)
        if counts.empty:
            return "the target distribution is unavailable"
        return (
            f"the target has {int(len(counts))} classes, with the largest class "
            f"at {_fmt4(counts.iloc[0])} and the smallest class at "
            f"{_fmt4(counts.iloc[-1])}; the class distribution is "
            f"{'imbalanced' if counts.iloc[0] / max(counts.iloc[-1], 1e-12) >= 1.5 or counts.iloc[0] >= 0.6 else 'balanced'}"
        )
    except Exception:  # noqa: BLE001
        return "the target distribution is unavailable"


def _regression_target(y) -> str:
    try:
        import pandas as pd
        series = pd.Series(y).astype(float).dropna()
        if series.empty:
            return "the target distribution is unavailable"
        return (
            f"the target is continuous with mean {_num(series.mean())}, "
            f"standard deviation {_num(series.std(ddof=0))}, and range "
            f"[{_num(series.min())}, {_num(series.max())}]"
        )
    except Exception:  # noqa: BLE001
        return "the target distribution is unavailable"


def build_profile(X, y, task_type: str, dataset: str, *,
                  metadata: Optional[Mapping[str, Any]] = None,
                  openml_name: Optional[str] = None,
                  meta_path: Optional[object] = None) -> str:
    """Return one fixed-template paragraph in English."""
    meta = metadata if metadata is not None else load_metadata(meta_path)
    entry = lookup_metadata(meta, dataset, openml_name) or {}
    n_rows = int(getattr(X, "shape", (0, 0))[0])
    n_features = int(getattr(X, "shape", (0, 0))[1])
    missing = _missing_rate(X)
    zero_fraction = _zero_fraction(X)
    density = "sparse" if zero_fraction >= 0.5 else "not sparse"
    feature_text = _feature_summary(X)
    target_text = (_classification_target(y) if str(task_type) == "classification"
                   else _regression_target(y))

    domain = str(entry.get("domain") or "").strip()
    description = str(entry.get("description") or "").strip()
    source = str(entry.get("source") or "").strip()
    full_rows = entry.get("full_rows")

    if domain or description:
        opener = f"This is a tabular {task_type} task"
        if domain:
            opener += f" in the {domain} domain"
        if description:
            opener += f": {description.rstrip('.')}."
        else:
            opener += "."
    else:
        opener = f"This is a tabular {task_type} task."

    if full_rows:
        scale = (f"The data comes from {source}; the full dataset has "
                 f"{int(full_rows)} rows, and this run uses the training "
                 f"partition of {n_rows} rows")
    elif source:
        scale = (f"The data comes from {source}; the full dataset row count is "
                 f"not recorded, and this run uses the training partition of "
                 f"{n_rows} rows")
    else:
        scale = (f"The full dataset row count is not recorded; this run uses "
                 f"the training partition of {n_rows} rows")
    scale += " (the full data is split 60/20/20 into train, validation, and test)."

    return (
        f"{opener} {scale} There are {n_features} features, {feature_text}, "
        f"with a missing rate of {missing:.2%}; {target_text}. "
        f"The data is {density}."
    )
