"""Original two-stage CRS retrieval followed by shared-space adaptation.

Default metadata is the original normalized FULL-DATASET cache, not train-only
metadata; this module makes no fair-isolation claim and extracts no features.
Random/default supplementary experiments are comparators, not CRS recommendations,
and are deliberately excluded. Historical ranking is never changed by adaptation.
Pickle indexes must be trusted local files (pickle loading can execute code).
"""
from __future__ import annotations

import json
import math
import os
import re
import pickle
import sqlite3
import warnings
from array import array
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.Utils.algorithm_registry import get_registry
from baselines.Utils.data_utils import get_dataset_series
from baselines.core.types import TrialInfo, TrialValue
from baselines.hpo.base import HPO
from baselines.hpo.ac_repro.transfer import (
    adapt_configuration, adaptation_status, canonical_algorithm,
)

ROOT = Path(__file__).resolve().parents[3]


def _positive_limit(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _task(task_type):
    if task_type not in ("classification", "regression"):
        raise ValueError("CASHCRS requires task_type='classification' or 'regression'")


def _views(feature_views, weights):
    if not isinstance(feature_views, Mapping):
        raise ValueError("feature_views must be an ordered mapping of YAML views")
    views = []
    for name, view in feature_views.items():
        if name == "feature_nums":
            continue
        if not isinstance(view, Mapping) or not isinstance(view.get("feature"), str):
            raise ValueError(f"Invalid feature view: {name}")
        names = [f.strip() for f in view["feature"].split(",")]
        if not names or not all(names):
            raise ValueError(f"Empty feature name in view: {name}")
        views.append(names)
    if isinstance(weights, (str, bytes, Mapping)):
        raise ValueError("weights must be a sequence of finite signed numbers")
    try:
        weights = list(weights)
    except TypeError as exc:
        raise ValueError("weights must be a sequence") from exc
    if not views or len(weights) != len(views):
        raise ValueError("One weight is required per feature view")
    weights = [float(w) for w in weights]
    if not all(math.isfinite(w) for w in weights):
        raise ValueError("weights must be finite; negative weights are supported")
    return views, weights


def _safe_float(value):
    if value is None:
        return 0.0
    if isinstance(value, float) and math.isnan(value):
        return 0.0
    return float(value)


def _distance(left, right, features):
    squared = 0.0
    for name in features:
        delta = _safe_float(left.get(name)) - _safe_float(right.get(name))
        squared += delta * delta
    return math.sqrt(squared)


def compute_sim(target_features, dataset_features, feature_views, weights,
                excluded_names=None, excluded_series=None):
    """Return original (dataset, similarity, {}) tuples, with stable ties.

    Dmax uses the full KB before exclusions. Missing/NaN values are zero-filled
    independently; zero Dmax becomes 1.0. The original decay is always 0.1.
    """
    if not isinstance(target_features, Mapping) or not isinstance(dataset_features, Mapping):
        raise ValueError("Target and dataset features must be mappings")
    views, weights = _views(feature_views, weights)
    all_features = list(dataset_features.values())
    maxima = []
    for features in views:
        maximum = 0.0
        for i in range(len(all_features)):
            for j in range(i + 1, len(all_features)):
                distance = _distance(all_features[i], all_features[j], features)
                if distance > maximum:
                    maximum = distance
        maxima.append(maximum if maximum > 0 else 1.0)
    result = []
    for name, features in dataset_features.items():
        if excluded_names and name in excluded_names:
            continue
        if excluded_series and get_dataset_series(name) in excluded_series:
            continue
        similarity = 0.0
        for view, weight, maximum in zip(views, weights, maxima):
            similarity += weight * math.exp(-_distance(target_features, features, view) / (0.1 * maximum))
        result.append((name, similarity, {}))
    result.sort(key=lambda item: item[1], reverse=True)
    return result


def _compatible_algos(algo_types_list, task_type):
    _task(task_type)
    registry, aliases = get_registry()
    compatible = set()
    for idx, algorithm in enumerate(algo_types_list):
        canonical = aliases.get(algorithm, algorithm)
        if canonical not in registry:
            continue
        classifier, regressor, _ = registry[canonical]
        if (classifier if task_type == "classification" else regressor) is not None:
            compatible.add(idx)
    return compatible


def select_candidates(dataset_sim_list, records_by_ds, algo_types_list, task_type,
                      top_k_sim, top_k_config, n_push):
    """Return the original seven-field tuples, before any adaptation/filtering."""
    top_k_sim = _positive_limit("top_k_sim", top_k_sim)
    top_k_config = _positive_limit("top_k_config", top_k_config)
    n_push = _positive_limit("n_push", n_push)
    compatible = _compatible_algos(algo_types_list, task_type)
    candidates = []
    for ds_name, similarity, _ in dataset_sim_list[:top_k_sim]:
        records = records_by_ds.get(ds_name)
        if not records:
            continue
        qualities = np.asarray(records["config_qualities"], dtype=np.float32)
        ranks = np.asarray(records["ranks"], dtype=np.float32)
        algorithms = np.asarray(records["algos"], dtype=np.int8)
        indices = np.where(np.isin(algorithms, list(compatible)))[0]
        indices = indices[qualities[indices] > 0]
        if not len(indices):
            continue
        eligible = qualities[indices]
        local = (np.arange(len(indices)) if len(indices) <= n_push else
                 np.argpartition(-eligible, n_push - 1)[:n_push])
        for position in local:
            idx = int(indices[position])
            quality = float(qualities[idx])
            candidates.append((quality, records["ids"][idx], ds_name, similarity,
                               int(algorithms[idx]), quality, float(ranks[idx])))
    candidates.sort(key=lambda item: -item[0])
    final = []
    source_count = {}
    for candidate in candidates:
        if len(final) >= top_k_config:
            break
        source = candidate[2]
        count = source_count.get(source, 0)
        if count >= n_push:
            continue
        source_count[source] = count + 1
        final.append(candidate)
    return final


def _resolve_env_vars(value):
    if isinstance(value, str):
        return re.sub(r'\$\{(\w+)\}', lambda match: os.environ.get(match.group(1), match.group(0)), value)
    if isinstance(value, dict):
        return {key: _resolve_env_vars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(item) for item in value]
    return value


def _path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _read_index(connection, db_path, index_path):
    if index_path is not None and index_path.is_file() and (
        not db_path.exists() or index_path.stat().st_mtime > db_path.stat().st_mtime
    ):
        with index_path.open("rb") as stream:
            index = pickle.load(stream)  # Trusted local original-format snapshot only.
        if not isinstance(index, tuple) or len(index) != 4:
            raise ValueError("KB index must contain the original four-element tuple")
        features, records, algorithms, total = index
        if not isinstance(features, Mapping) or not isinstance(records, Mapping) or not isinstance(algorithms, list):
            raise ValueError("Malformed KB index mappings/algorithm list")
        for rows in records.values():
            if not all(key in rows for key in ("ids", "norms", "ranks", "config_qualities", "algos")):
                raise ValueError("KB index lacks original score arrays; disable it to rescan")
            if any(len(rows[key]) != len(rows["ids"]) for key in ("norms", "ranks", "config_qualities", "algos")):
                raise ValueError("KB index contains unequal record-array lengths")
        return index, "trusted_pickle"
    features, records = OrderedDict(), OrderedDict()
    algorithms, algorithm_indices = [], {}
    cursor = connection.execute("SELECT key, value FROM kv_store")
    while True:
        batch = cursor.fetchmany(50000)
        if not batch:
            break
        for key, value in batch:
            try:
                record = json.loads(value)
            except json.JSONDecodeError:
                continue
            metadata = record.get("Dataset_Meta_Info", {})
            name = metadata.get("Name")
            if not name:
                continue
            if name not in features:
                explicit = metadata.get("Meta_Features", {}).get("Explicit", {})
                if not explicit:
                    continue
                features[name] = explicit
            performance = record.get("Performance_Outcomes", {})
            norm = float(performance.get("Normalized_Score", 0.0) or 0.0)
            rank = float(performance.get("Rank_Score", 0.0) or 0.0)
            quality = float(performance.get("Config_Quality", 0.0) or 0.0)
            algorithm = record.get("Algorithm_Configuration", {}).get("Algorithm", "")
            if algorithm not in algorithm_indices:
                if len(algorithms) >= 128:
                    raise ValueError("Original KB signed-byte schema supports at most 128 algorithms")
                algorithm_indices[algorithm] = len(algorithms)
                algorithms.append(algorithm)
            if name not in records:
                records[name] = {"ids": [], "norms": array("f"), "ranks": array("f"),
                                 "config_qualities": array("f"), "algos": array("b")}
            rows = records[name]
            rows["ids"].append(key)
            rows["norms"].append(norm)
            rows["ranks"].append(rank)
            rows["config_qualities"].append(quality)
            rows["algos"].append(algorithm_indices[algorithm])
    return (features, records, algorithms, sum(len(r["ids"]) for r in records.values())), "sqlite_scan"


def _json_safe(value):
    """Audit-only conversion: nonfinite numbers become explicit strings, not null."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    return value


@dataclass
class CASHCRS(HPO):
    """Finite CRS queue; caller owns budget and trial-history persistence.

    None paths use YAML defaults, relative paths resolve against the repository
    root, and index_path=False disables trusted-pickle loading. Initialization is
    lazy on first ask(). raw_training_data is used solely to obtain n_features.
    Injected target_features must use a scale compatible with the KB features.
    """
    config_path: Optional[str] = None
    kb_path: Optional[str] = None
    index_path: object = None
    meta_cache_path: Optional[str] = None
    target_features: Optional[dict] = None
    top_k_sim: Optional[int] = None
    top_k_config: Optional[int] = None
    n_push: Optional[int] = None
    leave_one_out: Optional[bool] = None
    weights: object = None
    raw_training_data: Optional[tuple] = None
    recommendation: dict = field(default_factory=dict, init=False)
    diagnostics: dict = field(default_factory=dict, init=False)
    _queue: list = field(default_factory=list, init=False, repr=False)
    _position: int = field(default=0, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        _task(self.exp_config.task_type)
        for name in ("top_k_sim", "top_k_config", "n_push"):
            value = getattr(self, name)
            if value is not None:
                _positive_limit(name, value)
        if self.leave_one_out is not None and not isinstance(self.leave_one_out, bool):
            raise ValueError("leave_one_out must be boolean")
        if self.target_features is not None and (
            not isinstance(self.target_features, Mapping) or not self.target_features or "error" in self.target_features
        ):
            raise ValueError("target_features must be a nonempty feature mapping without an error entry")
        for name in ("config_path", "kb_path", "meta_cache_path", "index_path"):
            value = getattr(self, name)
            if value is None or (name == "index_path" and value is False):
                continue
            if not isinstance(value, (str, Path)) or not str(value):
                raise ValueError(f"{name} must be a nonempty path")
        if self.raw_training_data is not None:
            if not isinstance(self.raw_training_data, (tuple, list)) or len(self.raw_training_data) != 2:
                raise ValueError("raw_training_data must be (X, y)")
            shape = getattr(self.raw_training_data[0], "shape", ())
            if len(shape) != 2 or shape[1] <= 0:
                raise ValueError("raw_training_data X must have a positive feature dimension")

    def _target_metadata(self, name, paths):
        if self.target_features is not None:
            return dict(self.target_features), {"metadata_source": "caller_injected", "train_only_metadata": "not_verified"}
        cache_path = _path(self.meta_cache_path or paths["meta_norm_cache"])
        source = "normalized_full_dataset_cache"
        if not cache_path.is_file():
            if self.meta_cache_path is not None:
                raise FileNotFoundError(f"Explicit metadata cache does not exist: {cache_path}")
            cache_path = _path(paths["meta_cache"])
            source = "raw_full_dataset_cache"
            warnings.warn("Normalized CRS meta cache unavailable; using original raw full-dataset cache. "
                          "Its scale may differ from KB features; this is not train-only metadata.",
                          RuntimeWarning, stacklevel=2)
        with cache_path.open(encoding="utf-8") as stream:
            cache = json.load(stream)
        if not isinstance(cache, Mapping):
            raise ValueError("Metadata cache must map dataset names to feature mappings")
        features = cache.get(name)
        if not isinstance(features, dict) or not features or "error" in features:
            raise ValueError(f"No usable metadata for {name!r} in {cache_path}; provide target_features or a suitable cache")
        return dict(features), {"metadata_source": source, "metadata_path": str(cache_path), "train_only_metadata": False}

    def _ensure_ready(self):
        if self._initialized:
            return
        with _path(self.config_path or "Config/default.yaml").open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, Mapping):
            raise ValueError("CRS YAML must be a mapping")
        config = _resolve_env_vars(config)
        paths, retrieval, meta = config["paths"], config.get("retrieval", {}), config["meta_features"]
        defaults = {"top_k_sim": 30, "top_k_config": 25, "n_push": 2}
        limits = {name: _positive_limit(name, getattr(self, name) if getattr(self, name) is not None
                                       else retrieval.get(name, default))
                  for name, default in defaults.items()}
        leave_out = retrieval.get("leave_one_out", True) if self.leave_one_out is None else self.leave_one_out
        if not isinstance(leave_out, bool):
            raise ValueError("leave_one_out must be boolean")
        weights = meta["weights"] if self.weights is None else self.weights
        _, weights = _views(meta["feature_views"], weights)
        identity = self.exp_config.dataset or self.exp_config.csv_path
        if not identity:
            raise ValueError("CASHCRS requires dataset or csv_path for target identity/exclusion")
        name = Path(identity).stem
        target, metadata_diagnostics = self._target_metadata(name, paths)
        selection = config.get("feature_selection", {})
        if selection.get("enabled", True):
            kept = config.get("kept_features", [])
            target = {feature: target.get(feature, 0.0) for feature in kept}
        excluded_series = {get_dataset_series(name)} if leave_out else None
        db_path = _path(self.kb_path or paths["sqlite_db"])
        index_value = paths.get("kb_index") if self.index_path is None else self.index_path
        index_path = _path(index_value) if index_value else None
        diagnostics = dict(metadata_diagnostics, fair_isolation_claim=False,
                           weights=weights, excluded_names=[name],
                           excluded_series=sorted(excluded_series or []),
                           supplementary_comparators="intentionally_excluded", adaptations=[],
                           nonfinite_audit_encoding="string", kb_path=str(db_path))
        queue = []
        # as_uri escapes spaces and URI delimiters; mode=ro never creates a DB.
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            (features, records, algorithms, total), index_source = _read_index(connection, db_path, index_path)
            similarities = compute_sim(target, features, meta["feature_views"], weights,
                                       excluded_names={name}, excluded_series=excluded_series)
            candidates = select_candidates(similarities, records, algorithms, self.exp_config.task_type, **limits)
            selected = similarities[:limits["top_k_sim"]]
            compatible = _compatible_algos(algorithms, self.exp_config.task_type)
            total_compatible = sum(int(np.isin(np.asarray(records[ds]["algos"], dtype=np.int8),
                                               list(compatible)).sum()) for ds, _, _ in selected if ds in records)
            recommendation = {
                "file_name": identity, "task_type": self.exp_config.task_type, "status": "completed",
                "n_candidate_datasets": len(similarities), "top_k_sim": limits["top_k_sim"],
                "selected_datasets": [{"name": ds, "s_sim": round(sim, 6)} for ds, sim, _ in selected],
                "total_compat_records": total_compatible, "top_k_configs": limits["top_k_config"],
                "n_push": limits["n_push"], "selected_configs_count": len(candidates),
                "baseline_configs_added": 0, "kb_dataset_excluded": name,
                "recommended_configs": [], "config_details": {},
            }
            n_features = int(self.raw_training_data[0].shape[1]) if self.raw_training_data is not None else None
            for rank, (score, rid, ds, similarity, algo_idx, quality, historical_rank) in enumerate(candidates, 1):
                algorithm = algorithms[algo_idx]
                row = connection.execute("SELECT value FROM kv_store WHERE key = ?", (rid,)).fetchone()
                record = json.loads(row[0]) if row else None
                params = record.get("Algorithm_Configuration", {}).get("Hyperparameters", {}) if record else {}
                recommendation["recommended_configs"].append({
                    "config_id": rid, "dataset_name": ds, "crs_score": round(score, 6),
                    "s_sim": round(similarity, 6), "s_config_quality": round(quality, 6),
                    "s_rank": round(historical_rank, 6), "rank": rank, "source_type": "crs_recommendation",
                })
                recommendation["config_details"].setdefault(rid, {
                    "algorithm_type": algorithm, "hyperparams": params, "dataset_name": ds,
                })
                source = record.get("Source", "") if record else ""
                audit = {"config_id": rid, "original_rank": rank, "source": source,
                         "original_algorithm": algorithm, "original_hyperparams": params, "status": "skipped"}
                diagnostics["adaptations"].append(audit)
                if record is None:
                    audit["reason"] = "Ranked record missing from SQLite; no replacement"
                    continue
                if not isinstance(source, str):
                    audit["reason"] = "Historical Source must be a string for source-aware adaptation"
                    continue
                adapted, notes = adapt_configuration(algorithm, params, source=source,
                                                     n_features=n_features, task_type=self.exp_config.task_type)
                audit["notes"] = notes
                if adapted is None:
                    audit["reason"] = "Unsupported or unrepresentable historical configuration"
                    continue
                canonical = canonical_algorithm(algorithm, source)
                audit.update(canonical_algorithm=canonical, adapted_params=adapted,
                             adaptation_status=adaptation_status(notes))
                values = {"__choice__": canonical}
                values.update({canonical + "__" + key: value for key, value in adapted.items()})
                try:
                    unknown = set(values) - set(self.cs.keys())
                    if unknown:
                        raise ValueError(f"Parameters absent from supplied space: {sorted(unknown)}")
                    complete = {hp.name: hp.default_value for hp in self.cs.values()}
                    complete.update(values)
                    executable = deactivate_inactive_hyperparameters(complete, self.cs)
                    executable.check_valid_configuration()
                except (TypeError, ValueError) as exc:
                    audit["reason"] = f"Not representable in supplied ConfigurationSpace: {exc}"
                    continue
                audit.update(status="queued", queue_index=len(queue), configuration=dict(executable))
                queue.append(executable)
        diagnostics.update(index_source=index_source, total_kb_records=total,
                           ranked_count=len(candidates), queued_count=len(queue),
                           skipped_count=len(candidates) - len(queue))
        self.recommendation = _json_safe(recommendation)
        self.diagnostics = _json_safe(diagnostics)
        self._queue = queue
        self._initialized = True

    def ask(self) -> TrialInfo:
        self._ensure_ready()
        if self._position >= len(self._queue):
            raise StopIteration("CASHCRS recommendation queue exhausted")
        configuration = self._queue[self._position]
        self._position += 1
        return TrialInfo(config=configuration, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """No learning or history writes: evaluation cannot change the CRS queue."""
        pass
