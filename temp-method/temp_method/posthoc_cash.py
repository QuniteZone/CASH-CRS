"""Classification-only post-hoc decision tuning for V11 (prototype).

The V11 search and final model configuration are kept unchanged.  Only for
binary classification runs, after the search has finished and the existing
runner is about to refit the selected configuration on train+validation, this
prototype:

1. runs a 5-fold stratified out-of-fold (OOF) pass of the *same* selected
   configuration on the runner's train+validation matrix,
2. picks the probability threshold maximising OOF accuracy (tie-break closest
   to 0.5), and
3. refits the selected configuration on the full train+validation matrix and
   applies the OOF threshold to the held-out test probabilities.

Regression and non-binary classification runs delegate to the original
``train_model`` unchanged.  The hook is installed only inside
``temp-method/run_prototype.py``; Methods/Config/V11 are untouched.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from .common import v11_base

Base = v11_base()

_PENDING_SPEC: Optional[Dict[str, Any]] = None


def request_final_posthoc(spec: Dict[str, Any]) -> None:
    global _PENDING_SPEC
    _PENDING_SPEC = dict(spec)


def pop_pending_posthoc() -> Optional[Dict[str, Any]]:
    global _PENDING_SPEC
    spec = _PENDING_SPEC
    _PENDING_SPEC = None
    return spec


def _task_type(exp_config: Any) -> str:
    return str(getattr(exp_config, "task_type", "classification") or "classification")


class ClsThresholdCASHV11(Base):
    """V11 + binary-classification OOF threshold tuning; regression unchanged."""

    PROTOTYPE_NAME = "cls_thresh"
    POSTHOC_HOOK = "classification_threshold"

    def selection_policy(self):
        if _task_type(self.exp_config) == "classification":
            request_final_posthoc({"hook": "classification_threshold", "folds": 5})
        return None


def _fit_one(job, config, X_train, y_train, X_eval, y_eval_unused, seed):
    """Fit one configuration using the same preprocessing as trainer.train_model."""
    from baselines.core import trainer as tr
    from baselines.core.data import _OutlierClipper
    from baselines.core.models import build_model_from_config

    exp_config = getattr(job, "exp_config", None)
    dataset = (getattr(exp_config, "dataset", "") or "unknown") if exp_config else "unknown"
    method_options = ((getattr(exp_config, "method_options", None) or {})
                      if exp_config is not None else {})
    preprocess_variant = str(method_options.get("preprocess_variant") or "default").strip().lower()

    choice = str(config.get("__choice__", "random_forest"))
    params = tr._extract_model_params(config, choice)
    raw_X_train, raw_X_eval = X_train, X_eval
    if (preprocess_variant == "smart_clip"
            and choice not in tr._TREE_MODEL_FAMILIES):
        try:
            factor = float(method_options.get("clip_factor", 1.5) or 1.5)
        except (TypeError, ValueError):
            factor = 1.5
        clipper = _OutlierClipper(factor=factor).fit(raw_X_train)
        raw_X_train = clipper.transform(raw_X_train)
        raw_X_eval = clipper.transform(raw_X_eval)

    Xtr, Xev, params, ytr, _ = tr.preprocess_for_model(
        choice, raw_X_train, raw_X_eval, params, y_train, y_eval_unused,
        task_type="classification", dataset=dataset,
    )
    n_classes, min_class_count = tr._class_count_stats(ytr)
    if choice == "qda" and min_class_count is not None and min_class_count < 2:
        raise ValueError("qda infeasible on this fold")
    model = build_model_from_config(
        choice, params, seed, task_type="classification",
        n_features=Xtr.shape[1], n_classes=n_classes,
    )
    model.fit(Xtr, ytr)
    p = tr._safe_predict_proba(model, Xev)
    classes = np.asarray(getattr(model, "classes_", np.arange(n_classes)))
    return p, classes


def _positive_probability(p, classes, y_train) -> np.ndarray:
    """Return 1-D probability of the second sorted class."""
    classes = np.asarray(classes)
    pos_class = classes[1] if len(classes) >= 2 else classes[0]
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        return np.clip(p, 0.0, 1.0)
    # 2-D proba aligned to model.classes_ order
    idx = int(np.where(classes == pos_class)[0][0]) if np.any(classes == pos_class) else 1
    return np.clip(p[:, idx], 0.0, 1.0)


def _binary_labels(y, classes) -> np.ndarray:
    y = np.asarray(y)
    pos_class = np.asarray(classes)[1]
    return (y == pos_class).astype(int)


def _best_threshold(y_true_bin: np.ndarray, prob_pos: np.ndarray):
    best_t, best_acc, best_dist = 0.5, -1.0, 9.0
    for t in np.linspace(0.05, 0.95, 181):
        pred = (prob_pos >= t).astype(int)
        acc = float(np.mean(pred == y_true_bin))
        dist = abs(float(t) - 0.5)
        if acc > best_acc + 1e-12 or (abs(acc - best_acc) <= 1e-12 and dist < best_dist):
            best_t, best_acc, best_dist = float(t), acc, dist
    return best_t, best_acc


def train_with_threshold(job, folds: int = 5):
    """Final fit with OOF threshold tuning for binary classification."""
    from baselines.core import trainer as tr
    from baselines.core.types import RunValue
    import logging

    log = logging.getLogger(__name__)
    if str(getattr(job, "task_type", "")).lower() != "classification":
        return None  # caller falls back to original train_model
    t0 = time.time()
    try:
        y_train = np.asarray(job.y_train)
        y_test = np.asarray(job.y_test)
        uniq = np.unique(y_train)
        if len(uniq) != 2:
            return None
        config = job.config
        seed = int(job.seed)
        # Build folds on the runner's train+validation matrix.
        try:
            from sklearn.model_selection import StratifiedKFold
            skf = StratifiedKFold(n_splits=int(folds), shuffle=True, random_state=seed)
            folds_idx = list(skf.split(np.arange(len(y_train)), y_train))
        except Exception:
            return None
        oof = np.full(len(y_train), np.nan, dtype=float)
        classes_ref = None
        for tr_idx, va_idx in folds_idx:
            p, classes = _fit_one(
                job, config,
                np.asarray(job.X_train)[tr_idx], y_train[tr_idx],
                np.asarray(job.X_train)[va_idx], y_train[va_idx], seed,
            )
            if classes_ref is None:
                classes_ref = classes
            oof[va_idx] = _positive_probability(p, classes, y_train[tr_idx])
        if classes_ref is None or not np.isfinite(oof).all():
            return None
        y_bin = _binary_labels(y_train, classes_ref)
        threshold, oof_acc = _best_threshold(y_bin, oof)

        # Full refit on train+validation, then thresholded test prediction.
        p_test, classes_test = _fit_one(
            job, config, job.X_train, job.y_train, job.X_test, job.y_test, seed,
        )
        prob_pos = _positive_probability(p_test, classes_test, job.y_train)
        y_test_bin = _binary_labels(y_test, classes_test)
        y_pred = (prob_pos >= threshold).astype(int)
        elapsed = round(time.time() - t0, 4)
        proxy_ytest = y_test_bin
        # _compute_classification_metrics expects labels; use 0/1 ints which
        # match model class order (classes_ sorted).
        value = tr._compute_classification_metrics(
            proxy_ytest, y_pred, prob_pos, job.metric, elapsed,
        )
        try:
            log.info(
                "ClsThresholdCASHV11 final: threshold=%.3f oof_acc=%.4f "
                "test_acc=%.4f folds=%d",
                threshold, oof_acc, float(value.accuracy), int(folds),
            )
        except Exception:
            pass
        return value
    except Exception as exc:  # noqa: BLE001
        log.warning("ClsThresholdCASHV11 failed (%s); falling back to V11 train_model", exc)
        return None
