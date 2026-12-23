"""Shared helpers for the five candidate prototypes.

The prototypes are intentionally kept outside ``Methods/`` and never modify
V11 or shared defaults.  Search-based prototypes subclass the existing V11
optimizer and are injected only by ``temp-method/run_prototype.py``.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# temp-method/temp_method/common.py -> project root by default.
# Set TEMP_METHOD_PROJECT_ROOT when the repository is moved/copied elsewhere
# (or keep temp-method/ directly inside the repository root).
_ENV_ROOT = os.environ.get("TEMP_METHOD_PROJECT_ROOT", "").strip()
PROJECT_ROOT = (Path(_ENV_ROOT).expanduser().resolve()
                if _ENV_ROOT else Path(__file__).resolve().parents[2])
SHARED_DIR = PROJECT_ROOT / "Methods" / "_shared"


def ensure_shared_path() -> None:
    if str(SHARED_DIR) not in sys.path:
        sys.path.insert(0, str(SHARED_DIR))


def v11_base():
    """Return the existing V11 optimizer class (read-only reuse)."""
    ensure_shared_path()
    mod = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v11")
    return mod.CASHCRSKAMGV11


def config_family(config: Mapping[str, Any]) -> str:
    value = config.get("__choice__") if isinstance(config, Mapping) else None
    return str(value or "unknown")


def config_fingerprint(config: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(config), sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def selection_key(row: Mapping[str, Any], task_type: str) -> Tuple[float, float]:
    cost = row.get("cost")
    if cost is None or not np.isfinite(float(cost)):
        return (float("inf"), float("inf"))
    secondary = row.get("log_loss") if task_type == "classification" else row.get("mae")
    try:
        sec = float(secondary)
        if not np.isfinite(sec):
            sec = float("inf")
    except (TypeError, ValueError):
        sec = float("inf")
    return (float(cost), sec)


def sample_family_config(cs, family: str, max_attempts: int = 800) -> Optional[dict]:
    """Sample a valid ConfigSpace configuration belonging to ``family``.

    Uses rejection sampling because the shared search space encodes family
    choice through ConfigSpace conditions.  Returns ``None`` if the family is
    not present or no valid sample is found.
    """
    try:
        choices = [str(c) for c in cs["__choice__"].choices]
    except Exception:  # noqa: BLE001
        return None
    if str(family) not in choices:
        return None
    for _ in range(int(max_attempts)):
        try:
            cfg = cs.sample_configuration()
        except Exception:  # noqa: BLE001
            return None
        if str(cfg.get("__choice__")) == str(family):
            return dict(cfg)
    return None


def family_counts(rows: Sequence[Mapping[str, Any]]) -> Counter:
    return Counter(str(r.get("family") or "unknown") for r in rows)


def relative_improvement(before: Optional[float], after: Optional[float]) -> float:
    """Positive value = improvement (loss decreased)."""
    try:
        b = float(before)
        a = float(after)
    except (TypeError, ValueError):
        return 0.0
    if not (np.isfinite(b) and np.isfinite(a)) or abs(b) < 1e-15:
        return 0.0
    return (b - a) / abs(b)


def softmax(values: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return arr
    finite = np.isfinite(arr)
    if not finite.any():
        return np.full(arr.shape, 1.0 / arr.size)
    out = np.zeros_like(arr, dtype=float)
    shifted = (arr[finite] - arr[finite].max()) / max(float(temperature), 1e-9)
    ex = np.exp(shifted)
    out[finite] = ex / ex.sum()
    return out


def parse_interval_label(label: Any) -> Optional[Tuple[float, float, bool, bool]]:
    """Parse labels like ``[0.01,0.0631)`` into (lo, hi, lo_closed, hi_closed)."""
    if not isinstance(label, str):
        return None
    text = label.strip()
    if len(text) < 5 or text[0] not in "[(" or text[-1] not in "])":
        return None
    body = text[1:-1]
    parts = body.split(",")
    if len(parts) != 2:
        return None
    try:
        lo = float(parts[0].strip())
        hi = float(parts[1].strip())
    except ValueError:
        return None
    return lo, hi, text[0] == "[", text[-1] == "]"


def value_in_interval(value: Any, label: Any) -> Optional[bool]:
    parsed = parse_interval_label(label)
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    lo, hi, lo_c, hi_c = parsed
    left_ok = val >= lo if lo_c else val > lo
    right_ok = val <= hi if hi_c else val < hi
    return bool(left_ok and right_ok)
