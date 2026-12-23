"""Model-family-adaptive preprocessing (MFAP).

The shared dataset-level preprocessing in :mod:`baselines.core.data` performs
only model-agnostic operations: row splitting, missing-value imputation and
categorical encoding.  IQR outlier clipping is a model-family-dependent
operation and is therefore executed inside the model-adaptation stage
(``trainer.train_model`` / ``trainer.predict_with_config``), after the
candidate model family is known.

Policies (``method_options.preprocess_variant``):

* ``default`` (historical baseline standard): IQR clipping for all models;
* ``no_clip``: no IQR clipping for any model;
* ``mfap``: IQR clipping only for non-tree model families (MFAP);
  ``smart_clip`` is accepted only as a backward-compatible legacy alias.

The clipper is fitted on training data only and never on validation/test data.
Only the numeric feature block is clipped; the layout is supplied by
``data.feature_layout`` and carried by ``RunJob.numeric_feature_count``.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import numpy as np

# Model families whose splits operate on univariate thresholds.  They do not
# need scale protection and retain tail ranking information better without
# IQR clipping.
TREE_MODEL_FAMILIES = frozenset({
    "adaboost", "decision_tree", "extra_trees", "gradient_boosting",
    "random_forest", "xgboost", "lightgbm", "catboost",
    "hist_gradient_boosting",
})

_VARIANT_ALIASES = {
    "": "default",
    "default": "default",
    "no_clip": "no_clip",
    "noclip": "no_clip",
    "mfap": "mfap",
    # Historical config alias: canonicalize to MFAP.
    "smart_clip": "mfap",
}


def normalize_variant(value: Any) -> str:
    """Normalize ``preprocess_variant`` into default/no_clip/smart_clip."""
    if value is None:
        return "default"
    key = str(value).strip().lower()
    if key not in _VARIANT_ALIASES:
        raise ValueError(
            f"未知 preprocess_variant={value!r}；可选: default / no_clip / mfap")
    return _VARIANT_ALIASES[key]


def resolve_clip_policy(choice: Any, variant: Any = "default") -> str:
    """Return the clip policy for a candidate model family.

    Returns one of ``"all"``, ``"non_tree"`` or ``"none"``.
    """
    normalized = normalize_variant(variant)
    name = str(choice or "").strip().lower()
    if normalized == "no_clip":
        return "none"
    if normalized == "mfap":
        return "none" if name in TREE_MODEL_FAMILIES else "non_tree"
    return "all"


def should_clip(choice: Any, variant: Any = "default") -> bool:
    return resolve_clip_policy(choice, variant) != "none"


def _clip_factor(value: Any) -> float:
    try:
        factor = float(value if value is not None else 1.5)
    except (TypeError, ValueError):
        return 1.5
    return factor if np.isfinite(factor) and factor > 0 else 1.5


def apply_mfap_clipping(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    choice: Any,
    variant: Any = "default",
    clip_factor: Any = 1.5,
    numeric_feature_count: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Apply the model-family-dependent IQR clip to numeric feature columns.

    ``numeric_feature_count`` is the number of leading columns (in the output
    of ``data.preprocess_train_test``) that came from numeric input columns.
    If it is unavailable (e.g. legacy direct callers), all columns are clipped
    and the audit records ``scope="all_columns_fallback"``.
    """
    normalized = normalize_variant(variant)
    policy = resolve_clip_policy(choice, normalized)
    total_features = int(X_train.shape[1]) if X_train.ndim == 2 else 0
    factor = _clip_factor(clip_factor)

    if numeric_feature_count is None:
        n_clip = total_features
        scope = "all_columns_fallback"
        stored_count = None
    else:
        n_clip = max(0, min(int(numeric_feature_count), total_features))
        scope = "numeric_columns"
        stored_count = n_clip

    info = {
        "variant": normalized,
        "choice": str(choice),
        "policy": policy,
        "clip_factor": factor,
        "numeric_feature_count": stored_count,
        "scope": scope,
        "clipped": False,
        "clipped_feature_count": 0,
    }
    if policy == "none" or n_clip <= 0:
        return X_train, X_test, info

    # Imported lazily to avoid a data -> mfap -> data import cycle.
    from baselines.core.data import _OutlierClipper

    clipper = _OutlierClipper(factor=factor).fit(X_train[:, :n_clip])
    out_train = np.array(X_train, copy=True)
    out_test = np.array(X_test, copy=True)
    out_train[:, :n_clip] = clipper.transform(out_train[:, :n_clip])
    out_test[:, :n_clip] = clipper.transform(out_test[:, :n_clip])
    info.update({"clipped": True, "clipped_feature_count": n_clip})
    return out_train, out_test, info
