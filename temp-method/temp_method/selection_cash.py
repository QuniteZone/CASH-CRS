"""SelectionCASH prototype: validation-noise-aware final selection + top-k ensemble.

Idea summary
------------
Instead of choosing the single argmin on one validation split, use repeated
validation estimates / lower confidence bounds and a diversity-aware top-k
pool, optionally combining top-k models by greedy validation ensembling.

The module is deliberately framework-light:
  * ``load_history_records`` reads an existing V11 ``*.csv.gz`` validation
    history (no LLM/qwen calls).
  * ``SelectionCASH.select`` accepts either scalar validation scores or a
    caller-provided repeated-evaluation function for bootstrap/LCB ranking.
  * ``greedy_ensemble`` / ``combine_predictions`` implement validation-only
    top-k ensembling once predictions are available.

This file does not touch test data or V11 code.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .common import config_family, selection_key


@dataclass
class TrialRecord:
    trial: int
    family: str
    config: Dict[str, Any]
    validation_score: float
    status: str = "SUCCESS"
    action: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "TrialRecord":
        cfg_raw = raw.get("config")
        if isinstance(cfg_raw, str):
            try:
                config = json.loads(cfg_raw)
            except json.JSONDecodeError:
                config = {"__choice__": str(raw.get("algorithm") or "unknown")}
        elif isinstance(cfg_raw, Mapping):
            config = dict(cfg_raw)
        else:
            config = {"__choice__": str(raw.get("algorithm") or "unknown")}
        family = str(raw.get("family") or config.get("__choice__") or raw.get("algorithm") or "unknown")
        try:
            score = float(raw.get("score", raw.get("validation_score")))
        except (TypeError, ValueError):
            score = float("inf")
        return cls(
            trial=int(raw.get("trial") or 0),
            family=family,
            config=config,
            validation_score=score,
            status=str(raw.get("status") or "SUCCESS"),
            action=str(raw.get("action") or ""),
            metrics=dict(raw),
            fingerprint=str(raw.get("fingerprint") or ""),
        )


def load_history_records(path: str | Path) -> List[TrialRecord]:
    """Load V11 validation history CSV(.gz); no qwen / no test access."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    import csv
    records: List[TrialRecord] = []
    with opener(p, "rt", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for idx, row in enumerate(reader, start=1):
            row = dict(row)
            row.setdefault("trial", idx)
            records.append(TrialRecord.from_mapping(row))
    return records


def _metric_value(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    metric = str(metric or "accuracy").lower()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if metric in {"mse", "rmse"}:
        mse = float(np.mean((y_true.astype(float) - y_pred.astype(float)) ** 2))
        return -(math.sqrt(mse) if metric == "rmse" else mse)  # higher is better
    if metric == "r2":
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # classification: probabilities/logits -> threshold or argmax; labels compare directly
    if y_pred.ndim == 2 and y_pred.shape[1] > 1:
        pred = np.argmax(y_pred, axis=1)
    elif y_pred.dtype.kind in {"f", "c"}:
        pred = (y_pred >= 0.5).astype(int)
    else:
        pred = y_pred
    return float(np.mean(pred == y_true))


@dataclass
class SelectionDecision:
    primary: TrialRecord
    selected: List[TrialRecord]
    confidence: Dict[str, float] = field(default_factory=dict)
    weights: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_trial": self.primary.trial,
            "primary_family": self.primary.family,
            "primary_validation_score": self.primary.validation_score,
            "selected_trials": [r.trial for r in self.selected],
            "selected_families": [r.family for r in self.selected],
            "confidence": dict(self.confidence),
            "weights": {str(k): float(v) for k, v in self.weights.items()},
        }


class SelectionCASH:
    """Robust selection and top-k validation ensemble prototype."""

    def __init__(self, *, top_k: int = 3, n_bootstrap: int = 30,
                 lcb_beta: float = 0.5, seed: int = 42):
        self.top_k = max(1, int(top_k))
        self.n_bootstrap = max(1, int(n_bootstrap))
        self.lcb_beta = float(lcb_beta)
        self.seed = int(seed)

    # ── selection ─────────────────────────────────────────────────────
    def select(
        self,
        records: Sequence[TrialRecord],
        *,
        evaluator: Optional[Callable[[TrialRecord, int], float]] = None,
        diversity: bool = True,
    ) -> SelectionDecision:
        """Select primary + diverse top-k.

        ``evaluator(record, replicate_seed)`` may return a repeated validation
        loss/score for that candidate (e.g. inner bootstrap / fold re-evaluation).
        All returned values must be losses (lower is better).  When omitted,
        the recorded single-split ``validation_score`` is used and the
        confidence reflects only the score margin.
        """
        valid = [r for r in records
                 if r.status.upper() == "SUCCESS" and math.isfinite(r.validation_score)]
        if not valid:
            raise ValueError("SelectionCASH: no finite successful trial records")
        valid.sort(key=lambda r: (r.validation_score, r.trial))

        pool = valid[:min(len(valid), max(8, self.top_k * 4))]
        estimates: Dict[int, float] = {}
        stds: Dict[int, float] = {}
        if evaluator is not None:
            rng = np.random.default_rng(self.seed)
            for record in pool:
                reps: List[float] = []
                for i in range(self.n_bootstrap):
                    rep_seed = int(rng.integers(0, 2**31 - 1))
                    try:
                        val = float(evaluator(record, rep_seed))
                    except Exception:  # noqa: BLE001
                        val = float("nan")
                    if math.isfinite(val):
                        reps.append(val)
                if reps:
                    arr = np.asarray(reps, dtype=float)
                    mean = float(arr.mean())
                    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                    estimates[record.trial] = mean
                    stds[record.trial] = std
                else:
                    estimates[record.trial] = record.validation_score
                    stds[record.trial] = 0.0
        else:
            scores = np.asarray([r.validation_score for r in pool], dtype=float)
            spread = float(np.std(scores)) if len(scores) > 1 else 0.0
            for r in pool:
                estimates[r.trial] = r.validation_score
                # Conservative proxy when only one split is available.
                stds[r.trial] = spread

        # Lower confidence bound on loss -> lower is better, penalize variance.
        def lcb(record: TrialRecord) -> float:
            std = stds.get(record.trial, 0.0)
            return estimates[record.trial] + self.lcb_beta * std / math.sqrt(max(1, self.n_bootstrap if evaluator else 2))

        ranked = sorted(pool, key=lambda r: (lcb(r), r.validation_score, r.trial))
        primary = ranked[0]
        selected: List[TrialRecord] = [primary]
        if self.top_k > 1:
            remaining = ranked[1:]
            if diversity:
                used_families = {primary.family}
                # first pass: one per family, then fill by LCB
                for r in remaining:
                    if len(selected) >= self.top_k:
                        break
                    if r.family not in used_families:
                        selected.append(r)
                        used_families.add(r.family)
            for r in remaining:
                if len(selected) >= self.top_k:
                    break
                if r not in selected:
                    selected.append(r)

        # Confidence fields useful for auditing/plots.
        ordered_lcb = [lcb(r) for r in ranked]
        margin = (ordered_lcb[1] - ordered_lcb[0]) if len(ordered_lcb) > 1 else float("inf")
        confidence = {
            "primary_lcb": float(lcb(primary)),
            "primary_validation_score": float(primary.validation_score),
            "margin_to_second": float(margin),
            "pool_size": float(len(pool)),
            "n_records": float(len(valid)),
        }
        weights = {r.trial: (1.0 / len(selected) if len(selected) else 0.0)
                   for r in selected}
        return SelectionDecision(primary=primary, selected=selected,
                                 confidence=confidence, weights=weights)

    # ── top-k validation ensemble ────────────────────────────────────
    @staticmethod
    def combine_predictions(
        predictions: Mapping[int, np.ndarray],
        weights: Mapping[int, float],
        *,
        task_type: str = "classification",
    ) -> np.ndarray:
        keys = [k for k in predictions if float(weights.get(k, 0.0)) > 0]
        if not keys:
            raise ValueError("SelectionCASH: empty ensemble")
        w = np.asarray([float(weights[k]) for k in keys], dtype=float)
        w = w / w.sum()
        first = np.asarray(predictions[keys[0]])
        if task_type == "classification" and first.ndim == 2:
            out = np.zeros_like(first, dtype=float)
            for key, weight in zip(keys, w):
                out += weight * np.asarray(predictions[key], dtype=float)
            return out
        out = np.zeros_like(first, dtype=float)
        for key, weight in zip(keys, w):
            out += weight * np.asarray(predictions[key], dtype=float)
        return out

    def greedy_ensemble(
        self,
        predictions: Mapping[int, np.ndarray],
        y_true: np.ndarray,
        *,
        metric: str = "accuracy",
        max_models: int = 5,
        max_greedy_steps: int = 20,
    ) -> Dict[str, Any]:
        """Caruana-style forward ensemble selection on validation predictions.

        ``predictions`` maps trial id -> validation predictions (probabilities
        or regression values).  Selection always uses validation labels only.
        Returns selected ids, weights and validation score.
        """
        candidate_ids = list(predictions)
        if not candidate_ids:
            raise ValueError("SelectionCASH: no predictions")
        selected: List[int] = []
        weights: Dict[int, float] = {}
        current: Optional[np.ndarray] = None
        best_score = -float("inf")
        for step in range(min(int(max_greedy_steps), max(int(max_models) * 4, 8))):
            best_id = None
            best_new_score = -float("inf")
            best_new_pred = None
            for cid in candidate_ids:
                pred = np.asarray(predictions[cid], dtype=float)
                if current is None:
                    trial_pred = pred
                else:
                    trial_pred = (current * len(selected) + pred) / (len(selected) + 1)
                score = _metric_value(y_true, trial_pred, metric)
                if score > best_new_score:
                    best_new_score = score
                    best_id = cid
                    best_new_pred = trial_pred
            if best_id is None:
                break
            # stop if no improvement (with a tiny tolerance)
            if step > 0 and best_new_score <= best_score + 1e-12:
                break
            selected.append(best_id)
            current = best_new_pred
            best_score = best_new_score
            for cid in selected:
                weights[cid] = weights.get(cid, 0.0) + 1.0
            if len(set(selected)) >= max_models:
                break
        total = sum(weights.values()) or 1.0
        weights = {k: v / total for k, v in weights.items() if v > 0}
        return {
            "selected_trials": sorted(weights, key=lambda k: -weights[k]),
            "weights": weights,
            "validation_metric": best_score,
            "metric": metric,
        }
