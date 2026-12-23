"""OpenCASH prototype: safe, executable preprocessing-operator search.

Scope for the first feasibility prototype
-----------------------------------------
We do NOT yet generate arbitrary code.  Instead we define a small whitelist of
deterministic, train-only-fitted operators on the already imputed/encoded
numeric matrix:
    identity
    variance_filter   (drop zero-variance columns)
    select_k_best     (univariate feature selection; f_classif/f_regression)
    quantile_transform (rank/normal transform; subsampled for speed)

``OpenCASHPlanner`` selects/proposes a safe operator pipeline from dataset
characteristics (and can optionally be given an LLM plan for future
experiments).  ``OpenCASHV11`` stores the selected pipeline in
``method_options['_opencash_pipeline']``; ``train_model_with_pipeline`` is a
drop-in replacement for ``train_model`` that fits the operator on each trial's
training split only, then calls the existing trainer unchanged.

The prototype never modifies shared trainer/data/runner files; the temporary
hook is installed only by ``temp-method/run_prototype.py``.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .common import v11_base

ALLOWED_OPS = ("identity", "variance_filter", "select_k_best", "quantile_transform")


@dataclass
class PipelineSpec:
    ops: Tuple[str, ...] = ("identity",)
    ratio: float = 0.5
    seed: int = 42
    notes: str = ""

    def validate(self) -> "PipelineSpec":
        cleaned = []
        for op in self.ops:
            op = str(op).strip().lower()
            if op not in ALLOWED_OPS:
                raise ValueError(f"OpenCASH: unknown operator {op!r}; allowed={ALLOWED_OPS}")
            if op != "identity" and op not in cleaned:
                cleaned.append(op)
        self.ops = tuple(cleaned) if cleaned else ("identity",)
        self.ratio = float(min(1.0, max(0.05, self.ratio)))
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ops": list(self.ops),
            "ratio": float(self.ratio),
            "seed": int(self.seed),
            "notes": str(self.notes),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PipelineSpec":
        return cls(
            ops=tuple(str(x) for x in (raw.get("ops") or raw.get("pipeline") or ["identity"])),
            ratio=float(raw.get("ratio", 0.5)),
            seed=int(raw.get("seed", 42)),
            notes=str(raw.get("notes", "")),
        ).validate()


def _clean_finite(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _apply_operator(op: str, X_train: np.ndarray, y_train: np.ndarray,
                    X_val: np.ndarray, y_val: np.ndarray, *,
                    task_type: str, ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    Xtr = _clean_finite(X_train)
    Xva = _clean_finite(X_val)
    info: Dict[str, Any] = {"op": op, "n_features_before": int(Xtr.shape[1])}
    if op == "identity":
        info["n_features_after"] = int(Xtr.shape[1])
        return Xtr, Xva, info
    if op == "variance_filter":
        from sklearn.feature_selection import VarianceThreshold
        try:
            selector = VarianceThreshold(threshold=0.0)
            Xtr2 = selector.fit_transform(Xtr)
            if Xtr2.ndim != 2 or Xtr2.shape[1] == 0:
                raise ValueError("all features dropped")
            Xva2 = selector.transform(Xva)
            info["n_features_after"] = int(Xtr2.shape[1])
            return np.asarray(Xtr2), np.asarray(Xva2), info
        except Exception as exc:  # noqa: BLE001
            info["fallback"] = f"{type(exc).__name__}: {exc}"
            info["n_features_after"] = int(Xtr.shape[1])
            return Xtr, Xva, info
    if op == "select_k_best":
        from sklearn.feature_selection import SelectKBest, f_classif, f_regression
        n_features = int(Xtr.shape[1])
        k = max(1, min(n_features, int(round(n_features * float(ratio)))))
        score_func = f_classif if str(task_type) == "classification" else f_regression
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                selector = SelectKBest(score_func=score_func, k=k)
                Xtr2 = selector.fit_transform(Xtr, y_train)
                Xva2 = selector.transform(Xva)
            if Xtr2.ndim != 2 or Xtr2.shape[1] == 0:
                raise ValueError("no features selected")
            info["selected_k"] = int(Xtr2.shape[1])
            info["n_features_after"] = int(Xtr2.shape[1])
            return np.asarray(Xtr2), np.asarray(Xva2), info
        except Exception as exc:  # noqa: BLE001
            info["fallback"] = f"{type(exc).__name__}: {exc}"
            info["n_features_after"] = n_features
            return Xtr, Xva, info
    if op == "quantile_transform":
        from sklearn.preprocessing import QuantileTransformer
        n = int(Xtr.shape[0])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                transformer = QuantileTransformer(
                    n_quantiles=min(256, max(10, n)),
                    output_distribution="normal",
                    subsample=min(10000, max(10, n)),
                    random_state=int(seed),
                    copy=True,
                )
                Xtr2 = transformer.fit_transform(Xtr)
                Xva2 = transformer.transform(Xva)
            if not np.isfinite(Xtr2).all() or not np.isfinite(Xva2).all():
                Xtr2 = _clean_finite(Xtr2)
                Xva2 = _clean_finite(Xva2)
            info["n_features_after"] = int(Xtr2.shape[1])
            return np.asarray(Xtr2), np.asarray(Xva2), info
        except Exception as exc:  # noqa: BLE001
            info["fallback"] = f"{type(exc).__name__}: {exc}"
            info["n_features_after"] = int(Xtr.shape[1])
            return Xtr, Xva, info
    raise ValueError(f"OpenCASH unknown operator: {op}")


def apply_pipeline(spec: PipelineSpec, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, *, task_type: str = "classification",
                   seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    spec = spec.validate()
    Xtr = np.asarray(X_train)
    Xva = np.asarray(X_val)
    audit: List[Dict[str, Any]] = []
    for op in spec.ops:
        Xtr, Xva, info = _apply_operator(
            op, Xtr, np.asarray(y_train), Xva, np.asarray(y_val),
            task_type=task_type, ratio=spec.ratio, seed=seed,
        )
        audit.append(info)
    return Xtr, Xva, audit


def _estimate_skew(X) -> Optional[float]:
    """Best-effort max absolute skew of numeric raw columns."""
    try:
        import pandas as pd
        if isinstance(X, pd.DataFrame):
            numeric = X.select_dtypes(include=[np.number])
            if numeric.shape[0] == 0 or numeric.shape[1] == 0:
                return None
            arr = numeric.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] == 0:
            return None
        if arr.shape[0] > 5000:
            arr = arr[:5000]
        arr = arr[np.isfinite(arr).all(axis=1)] if arr.ndim == 2 else arr
        if arr.shape[0] < 10:
            return None
        arr = arr[:, np.isfinite(arr).any(axis=0)]
        if arr.shape[1] == 0:
            return None
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0)
        good = sd > 1e-12
        if not good.any():
            return None
        z = (arr[:, good] - mu[good]) / sd[good]
        skew = np.mean(z ** 3, axis=0)
        return float(np.max(np.abs(skew)))
    except Exception:  # noqa: BLE001
        return None


class OpenCASHPlanner:
    """Safe deterministic pipeline proposer for the first prototype."""

    @staticmethod
    def propose(*, task_type: str, n_rows: int, n_features: int,
                skew: Optional[float] = None) -> List[PipelineSpec]:
        proposals = [PipelineSpec(ops=("identity",), notes="fallback: no feature transform")]
        if n_features >= 10:
            proposals.append(PipelineSpec(
                ops=("select_k_best",), ratio=0.5,
                notes="univariate top-50% feature selection",
            ))
        if n_features >= 16:
            proposals.append(PipelineSpec(
                ops=("variance_filter", "select_k_best"), ratio=0.4,
                notes="drop constants then top-40% selection",
            ))
        if skew is not None and skew >= 2.0 and n_rows <= 60000:
            proposals.append(PipelineSpec(
                ops=("quantile_transform",), notes=f"high raw skew ({skew:.2f})",
            ))
        return proposals

    @staticmethod
    def choose(*, task_type: str, n_rows: int, n_features: int,
               skew: Optional[float] = None,
               preferred: Optional[Mapping[str, Any]] = None) -> PipelineSpec:
        if preferred:
            return PipelineSpec.from_dict(preferred)
        proposals = OpenCASHPlanner.propose(
            task_type=task_type, n_rows=n_rows, n_features=n_features, skew=skew,
        )
        # Pick a non-identity proposal when the dataset is wide/highly skewed;
        # otherwise keep identity for the first prototype to avoid overhead.
        non_identity = [p for p in proposals if p.ops != ("identity",)]
        if not non_identity:
            return proposals[0]
        if skew is not None and skew >= 2.0 and n_rows <= 60000:
            for p in non_identity:
                if "quantile_transform" in p.ops:
                    return p
        if n_features >= 20:
            for p in non_identity:
                if "variance_filter" in p.ops:
                    return p
            return non_identity[0]
        return proposals[0]


def train_model_with_pipeline(run_job):
    """Drop-in wrapper around ``baselines.core.trainer.train_model``.

    The selected OpenCASH preprocessing operators are fit on ``X_train`` only
    and applied to ``X_test`` (validation during search, test in final refit).
    If anything is invalid, falls through to the original trainer unchanged.
    """
    from baselines.core.trainer import train_model as _orig_train_model
    opts = getattr(getattr(run_job, "exp_config", None), "method_options", None) or {}
    raw_spec = opts.get("_opencash_pipeline")
    if not raw_spec:
        return _orig_train_model(run_job)
    try:
        spec = PipelineSpec.from_dict(raw_spec)
        Xtr, Xva, audit = apply_pipeline(
            spec,
            np.asarray(run_job.X_train), np.asarray(run_job.y_train),
            np.asarray(run_job.X_test), np.asarray(run_job.y_test),
            task_type=str(run_job.task_type), seed=int(run_job.seed),
        )
        # Record the audit in method_options for later inspection (best effort).
        try:
            opts["_opencash_last_audit"] = audit
        except Exception:  # noqa: BLE001
            pass
        new_job = replace(run_job, X_train=Xtr, X_test=Xva)
        return _orig_train_model(new_job)
    except Exception:  # noqa: BLE001
        return _orig_train_model(run_job)


Base = v11_base()


class OpenCASHV11(Base):
    """V11 subclass that selects a safe preprocessing pipeline for the run."""

    PROTOTYPE_NAME = "opencash"

    def __post_init__(self):
        super().__post_init__()
        raw_X = None
        try:
            from .common import PROJECT_ROOT  # noqa: F401
            raw = getattr(self, "raw_training_data", None)
            if isinstance(raw, tuple) and len(raw) >= 1:
                raw_X = raw[0]
            if raw_X is None:
                tr = getattr(self, "training_data", None)
                if isinstance(tr, tuple) and len(tr) >= 1:
                    raw_X = tr[0]
        except Exception:  # noqa: BLE001
            raw_X = None
        try:
            n_rows = int(getattr(raw_X, "shape", [0])[0]) if raw_X is not None else 0
            n_features = int(getattr(raw_X, "shape", [0, 0])[1]) if raw_X is not None else 0
        except Exception:  # noqa: BLE001
            n_rows, n_features = 0, 0
        preferred = None
        try:
            opts = getattr(self.exp_config, "method_options", None) or {}
            preferred = opts.get("opencash_pipeline") or opts.get("opencash_ops")
            if isinstance(preferred, (list, tuple)):
                preferred = {"ops": list(preferred)}
            elif isinstance(preferred, str):
                try:
                    preferred = json.loads(preferred)
                except json.JSONDecodeError:
                    preferred = {"ops": [preferred]}
        except Exception:  # noqa: BLE001
            preferred = None
        skew = _estimate_skew(raw_X) if raw_X is not None else None
        self._opencash_spec = OpenCASHPlanner.choose(
            task_type=str(getattr(self.exp_config, "task_type", "classification")),
            n_rows=n_rows, n_features=n_features, skew=skew, preferred=preferred,
        )
        try:
            self.exp_config.method_options["_opencash_pipeline"] = self._opencash_spec.to_dict()
            self.exp_config.method_options["_opencash_profile"] = {
                "n_rows": n_rows, "n_features": n_features, "skew_estimate": skew,
            }
        except Exception:  # noqa: BLE001
            pass

    def _update_stage2_diagnostics(self) -> None:
        super()._update_stage2_diagnostics()
        try:
            payload = {
                "pipeline": self._opencash_spec.to_dict(),
                "profile": getattr(self.exp_config, "method_options", {}).get("_opencash_profile"),
                "last_audit": getattr(self.exp_config, "method_options", {}).get("_opencash_last_audit"),
            }
            self.diagnostics["opencash"] = payload
            if isinstance(self.recommendation, dict):
                self.recommendation["opencash"] = payload
        except Exception:  # noqa: BLE001
            pass
