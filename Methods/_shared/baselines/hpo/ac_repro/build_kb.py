"""Build versioned AutoCASH transfer assets from the read-only CASH KB.

Historical Config_Quality is treated as transfer evidence.  It is not claimed to
be a measurement of the target pipeline after model-parameter adaptation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import re
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import tempfile
from typing import Any

import pandas as pd

from .meta_features import FEATURE_VERSION, compute_meta_features
from .config import META_FEATURE_NAMES

REQUIRED_ASSETS = ("meta_features.csv", "all_data.pkl", "meta_learner.pkl", "select_features.pkl")

SOURCE_PREFIXES = {
    "AutoSklearn": "askl_", "ExploringOneMillion": "e1m_", "PMLB": "pmlb_",
    "HPOBench": "hpob_", "TabRepo": "tabr_", "WhyBenchmark": "why_",
}


def record_gate(record):
    """Return a structural/CQ rejection reason; preprocessing is not gated."""
    if not isinstance(record, dict):
        return "invalid_record_object"
    outcomes = record.get("Performance_Outcomes")
    if not isinstance(outcomes, dict):
        return "missing_performance_outcomes"
    quality = outcomes.get("Config_Quality")
    if isinstance(quality, bool) or not isinstance(quality, (int, float)):
        return "missing_or_non_numeric_cq"
    if not math.isfinite(quality) or quality < 0:
        return "negative_or_nonfinite_cq"
    configuration = record.get("Algorithm_Configuration")
    if not isinstance(configuration, dict) or not isinstance(
        configuration.get("Hyperparameters"), dict
    ):
        return "invalid_configuration_object"
    if not isinstance(configuration.get("Algorithm"), str):
        return "missing_algorithm"
    dataset = record.get("Dataset_Meta_Info", {})
    if not isinstance(dataset, dict) or not isinstance(dataset.get("Name"), str):
        return "missing_dataset_name"
    return None


def _readonly_connection(database: Path):
    connection = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def audit(database: Path, limit_per_source: int = 100):
    if limit_per_source < 1:
        raise ValueError("limit_per_source must be positive")
    database = Path(database).resolve()
    before = database.stat()
    counts, reasons, groups = Counter(), Counter(), Counter()
    examples = {}
    connection = _readonly_connection(database)
    try:
        connection.execute("BEGIN")
        for expected_source, prefix in SOURCE_PREFIXES.items():
            upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
            for key, text in connection.execute(
                "SELECT key,value FROM kv_store WHERE key >= ? AND key < ? "
                "ORDER BY key LIMIT ?", (prefix, upper, limit_per_source)
            ):
                counts[expected_source] += 1
                try:
                    record = json.loads(text)
                except (TypeError, ValueError):
                    reason = "invalid_json"
                else:
                    reason = record_gate(record) or "accepted_transfer_evidence"
                    if isinstance(record, dict):
                        outcomes = record.get("Performance_Outcomes")
                        configuration = record.get("Algorithm_Configuration")
                        groups[json.dumps([
                            record.get("Source"),
                            outcomes.get("Original_Metric") if isinstance(outcomes, dict) else None,
                            configuration.get("Algorithm") if isinstance(configuration, dict) else None,
                        ], ensure_ascii=False)] += 1
                reasons[reason] += 1
                examples.setdefault(reason, key)
    finally:
        connection.close()
    after = database.stat()
    return {
        "status": "transfer_audit",
        "scope": "bounded_key_order_samples_not_full_population",
        "database": str(database), "limit_per_source": limit_per_source,
        "sampled_records": sum(counts.values()), "source_counts": dict(counts),
        "rejection_counts": dict(reasons), "example_record_ids": examples,
        "source_metric_algorithm_counts": dict(groups),
        "source_file_stat_unchanged": before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns,
        "readonly": True, "assets_published": False,
    }


def _load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for item in data.get("datasets", []):
        name = item.get("file_name", "")
        result[Path(name).stem] = item
        result.setdefault(name, item)
    return result


def dataset_family(name: str, overrides=None) -> str:
    stem = Path(name).stem
    if overrides and stem in overrides:
        return overrides[stem].casefold()
    name = re.sub(r"_\d+$", "", stem)
    while True:
        stripped = re.sub(r"(?:[-_][A-Za-z]*\d+[A-Za-z]*|\d+)$", "", name)
        if stripped == name:
            return name.casefold()
        name = stripped


def _source_file(item: dict[str, Any], source_dir: Path) -> Path:
    name = item.get("file_name", "")
    return source_dir / Path(name).name


def _stable_sample(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    items.sort(key=lambda x: (-float(x["label"]), x["fingerprint"]))
    return items[:limit]


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _space_fingerprint(task_type: str = "classification") -> str:
    from baselines.core.search_space import build_search_space
    cs = build_search_space(seed=0, task_type=task_type)
    payload = {
        "hyperparameters": sorted((hp.name, str(hp)) for hp in cs.values()),
        "conditions": sorted(str(condition) for condition in cs.get_conditions()),
        "forbiddens": sorted(str(clause) for clause in cs.get_forbiddens()),
    }
    return _fingerprint(payload)


def _adapt(algorithm: str, params: dict[str, Any], source: str, n_features: int | None):
    from .transfer import canonical_algorithm, adapt_configuration
    canonical = canonical_algorithm(algorithm, source)
    adapted, notes = adapt_configuration(
        algorithm, params, source, n_features=n_features, task_type="classification",
    )
    return canonical, adapted, notes


def _write_statistics_summary(path: Path, statistics: dict[str, Any]) -> None:
    lines = ["# AutoCASH 构建统计", "", f"- records_seen: {statistics['records_seen']}",
             f"- gate_passed: {statistics['gate_passed']}",
             f"- feature_datasets: {statistics['feature_datasets']}",
             f"- pairs: {statistics['pairs']}", "", "## 每个 dataset/algorithm pair"]
    for key, value in sorted(statistics["pairs_by_key"].items()):
        lines.append(f"- `{key}`: historical={value.get('historical_records', 0)}, "
                     f"executable={value.get('executable_records', 0)}, unique={value.get('unique_adapted_configs', 0)}, "
                     f"saved={value.get('saved_records', 0)}")
    lines.extend(["", "## RF", f"- shape: {statistics['rf']['shape']}",
                  f"- labels: {statistics['rf']['label_distribution']}",
                  f"- random_state: {statistics['rf']['random_state']}",
                  f"- get_params: {statistics['rf']['get_params']}"])
    if statistics["feature_failures"]:
        lines.extend(["", "## feature 失败"])
        for name, value in sorted(statistics["feature_failures"].items()):
            lines.append(f"- `{name}`: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_built_assets(path: Path) -> dict[str, Any]:
    """Deep-check a staged build before it is made current."""
    path = Path(path).resolve()
    manifest = validate_assets(path)
    for name in (*REQUIRED_ASSETS, "provenance.json", "build_statistics.json", "rf_training_rows.csv"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing built asset: {path / name}")
    meta = pd.read_csv(path / "meta_features.csv", dtype={"dataset": str}, keep_default_na=False)
    if list(meta.columns) != ["dataset", *META_FEATURE_NAMES] or meta["dataset"].duplicated().any():
        raise ValueError("meta feature columns or dataset uniqueness are invalid")
    feature_frame = meta[META_FEATURE_NAMES]
    elementwise = getattr(feature_frame, "map", None) or feature_frame.applymap  # pandas >=2.1 renamed applymap
    if not elementwise(lambda value: isinstance(value, (int, float)) and math.isfinite(value)).all().all():
        raise ValueError("meta features contain non-finite values")
    with (path / "all_data.pkl").open("rb") as stream:
        all_data = pickle.load(stream)
    from baselines.hpo.ac_repro.online.meta_learner import RFMetaLearner
    learner = RFMetaLearner(model_path=path / "meta_learner.pkl")
    if learner.model.n_features_in_ != len(META_FEATURE_NAMES) or not learner._is_fitted:
        raise ValueError("RF model is not fitted on the seven-dimensional feature set")
    labels = list(learner._label_encoder.values())
    if not labels or set(labels) != set(manifest.get("training_algorithms", [])):
        raise ValueError("RF labels do not match manifest")
    from sklearn.ensemble import RandomForestClassifier
    if (not isinstance(learner.model, RandomForestClassifier)
            or learner._label_encoder != dict(enumerate(sorted(labels)))
            or learner._label_decoder != {v: k for k, v in learner._label_encoder.items()}
            or list(learner.model.classes_) != list(range(len(labels)))
            or len(learner.model.estimators_) != learner.model.n_estimators):
        raise ValueError("RF structure or label encoding is invalid")
    learner.model.predict(meta[META_FEATURE_NAMES].to_numpy(dtype=float))
    rows = pd.read_csv(path / "rf_training_rows.csv", dtype={"dataset": str, "record_id": str}, keep_default_na=False)
    expected = ["dataset", *META_FEATURE_NAMES, "algorithm", "CQ", "record_id", "source", "adaptation_status"]
    if list(rows.columns) != expected or len(rows) != len(meta):
        raise ValueError("RF evidence must contain one historical winner per feature dataset")
    if meta.empty or not rows[["dataset", *META_FEATURE_NAMES]].equals(meta):
        raise ValueError("RF evidence features/order do not match meta features")
    with (path / "select_features.pkl").open("rb") as stream:
        priority = pickle.load(stream)
    if set(priority) != set(all_data):
        raise ValueError("priority keys do not match all_data")
    from baselines.core.search_space import build_search_space
    from baselines.hpo.ac import _legal_configuration
    cs = build_search_space(seed=0, task_type="classification")
    for key, configs in all_data.items():
        if ":::" not in key or not isinstance(configs, list) or not configs:
            raise ValueError(f"invalid configuration list for {key}")
        dataset, algorithm = key.split(":::", 1)
        if (dataset in manifest["exclude_datasets"] or
                dataset_family(dataset, manifest["family_overrides"]) in manifest["exclude_families"] or
                manifest["dataset_checks"].get(dataset, {}).get("reason", "missing") is not None):
            raise ValueError(f"ineligible or held-out dataset: {dataset}")
        if len(configs) > manifest["sampling"]["samples_per_pair"]:
            raise ValueError(f"invalid configuration count for {key}")
        fingerprints = [_fingerprint({k: v for k, v in config.items() if k != "label"}) for config in configs]
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError(f"duplicate saved configuration for {key}")
        values = priority[key]
        if not isinstance(values, list) or len(values) != len(set(values)):
            raise ValueError(f"invalid priority values for {key}")
        allowed = {name[len(algorithm) + 2:] for name in cs if name.startswith(algorithm + "__")}
        if any(name not in allowed for name in values):
            raise ValueError(f"priority parameter outside algorithm space for {key}")
        for config in configs:
            if not isinstance(config, dict) or not isinstance(config.get("label"), (int, float)) or not math.isfinite(float(config["label"])) or float(config["label"]) < 0:
                raise ValueError(f"invalid saved configuration label for {key}")
            try:
                supplied = {"__choice__": algorithm, **{algorithm + "__" + k: v for k, v in config.items() if k != "label"}}
                validated = _legal_configuration(cs, supplied)
                if dict(validated) != supplied:
                    raise ValueError("saved configuration is incomplete or contains inactive values")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"illegal saved configuration for {key}") from exc
    provenance = json.loads((path / "provenance.json").read_text(encoding="utf-8"))
    if set(provenance) != set(all_data):
        raise ValueError("provenance does not cover all saved pairs")
    if provenance != manifest["provenance"]:
        raise ValueError("manifest provenance mismatch")
    for key, evidence in provenance.items():
        for item in (evidence, evidence["executable_best"]):
            if (not isinstance(item["label"], (int, float))
                    or not math.isfinite(item["label"]) or item["label"] < 0
                    or not isinstance(item["record_id"], str) or not item["record_id"]
                    or not isinstance(item["source"], str) or not item["source"]):
                raise ValueError(f"invalid historical provenance for {key}")
        if (evidence["label"] < evidence["executable_best"]["label"]
                or evidence["executable_best"]["label"] != max(c["label"] for c in all_data[key])):
            raise ValueError(f"historical/executable best mismatch for {key}")
    for row in rows.to_dict("records"):
        candidates = [(key.split(":::", 1)[1], evidence["label"]) for key, evidence in provenance.items()
                      if key.split(":::", 1)[0] == row["dataset"]]
        if row["algorithm"] != max(candidates, key=lambda x: (x[1], x[0]))[0]:
            raise ValueError("RF label is not the historical winner")
        evidence = provenance.get(f"{row['dataset']}:::{row['algorithm']}")
        if not evidence or evidence["record_id"] != row["record_id"] or evidence["source"] != row["source"] or float(evidence["label"]) != float(row["CQ"]):
            raise ValueError("RF evidence provenance mismatch")
        if row["adaptation_status"] != evidence["adaptation_status"]:
            raise ValueError("RF winner adaptation status mismatch")
    stats = json.loads((path / "build_statistics.json").read_text(encoding="utf-8"))
    if stats != manifest["statistics"]:
        raise ValueError("manifest statistics mismatch")
    pairs = stats["pairs_by_key"]
    for key, value in pairs.items():
        h, e, u, s = (value[field] for field in (
            "historical_records", "executable_records", "unique_adapted_configs", "saved_records"))
        if not h >= e >= u >= s >= 0 or s != len(all_data.get(key, [])):
            raise ValueError("pair funnel counts are inconsistent")
        if value["duplicate_records"] != e - u or value["sampling_discarded"] != u - s:
            raise ValueError("pair sampling conservation failed")
    for field in ("historical_records", "executable_records", "unique_adapted_configs", "saved_records", "duplicate_records", "sampling_discarded"):
        if stats[field] != sum(v[field] for v in pairs.values()):
            raise ValueError("aggregate funnel conservation failed")
    if (stats["records_seen"] != sum(stats["record_rejections"].values()) + stats["executable_records"]
            or stats["records_seen"] != stats["gate_passed"] + stats["gate_rejected"]
            or stats["gate_passed"] != stats["metadata_qualified"] + stats["qualification_rejected"]
            or stats["historical_records"] != stats["executable_records"] + stats["record_rejections"].get("unrepresentable_model_configuration", 0)
            or stats["historical_records"] != stats["metadata_qualified"]
            or stats["records_seen"] != sum(stats["source_records"].values())
            or stats["records_seen"] != sum(stats["task_type_records"].values())
            or stats["pairs"] != len(all_data)
            or stats["feature_datasets"] != len(meta)
            or stats["rf"]["shape"] != [len(meta), len(META_FEATURE_NAMES)]
            or stats["rf"]["label_distribution"] != dict(Counter(rows["algorithm"]))
            or learner.model.get_params() != stats["rf"]["get_params"]
            or sorted(meta["dataset"]) != manifest["training_datasets"]):
        raise ValueError("build statistics conservation failed")
    if manifest["training_families"] != sorted({dataset_family(d, manifest["family_overrides"]) for d in meta["dataset"]}):
        raise ValueError("training families mismatch")
    source_tasks = stats["source_task_type_records"]
    task_totals = Counter()
    for source, tasks in source_tasks.items():
        if sum(tasks.values()) != stats["source_records"].get(source):
            raise ValueError("source/task distribution mismatch")
        task_totals.update(tasks)
    if set(source_tasks) != set(stats["source_records"]) or dict(task_totals) != stats["task_type_records"]:
        raise ValueError("task distribution mismatch")
    if (stats["sampling"]["duplicate_folding"] != stats["duplicate_records"]
            or stats["sampling"]["sampled_records"] != stats["saved_records"]
            or stats["sampling"]["forced_best_configurations"] != len(all_data)
            or stats["rf"]["random_state"] != learner.model.random_state):
        raise ValueError("sampling/RF statistics mismatch")
    candidates = sorted(key for key in all_data if key.split(":::", 1)[0] in set(meta["dataset"]))
    if sorted(stats["rf"]["candidate_pairs"]) != candidates:
        raise ValueError("RF candidate pairs mismatch")
    evidence_rows = pd.DataFrame(stats["rf"]["winner_evidence"], columns=expected)
    pd.testing.assert_frame_equal(rows, evidence_rows, check_dtype=False)
    failures = stats["feature_failures"]
    if set(failures) != {key.split(":::", 1)[0] for key in all_data} - set(meta["dataset"]):
        raise ValueError("feature failure datasets mismatch")
    for dataset, failure in failures.items():
        affected = {key: value for key, value in pairs.items() if key.split(":::", 1)[0] == dataset}
        if (sorted(failure["pairs"]) != sorted(key for key in affected if key in all_data)
                or failure["saved_configurations"] != sum(v["saved_records"] for v in affected.values())):
            raise ValueError("feature failure pair/configuration counts mismatch")
        for field in ("historical_records", "executable_records", "unique_adapted_configs", "saved_records", "duplicate_records", "sampling_discarded"):
            if failure[field] != sum(v[field] for v in affected.values()):
                raise ValueError("feature failure funnel mismatch")
    if set(rows["algorithm"]) != set(labels):
        raise ValueError("RF training labels mismatch")
    return {"status": "deep_validated", "version": manifest.get("version"),
            "feature_shape": [int(meta.shape[0]), int(len(META_FEATURE_NAMES))],
            "training_rows": int(len(rows))}


def build_assets(spec: dict[str, Any]) -> dict[str, Any]:
    from .transfer import ADAPTER_VERSION, canonical_algorithm, adaptation_status

    database = Path(spec["database"]).resolve()
    metadata = _load_metadata(Path(spec["metadata_cache"]).resolve())
    source_dir = Path(spec["source_dir"]).resolve()
    sample_limit = int(spec.get("samples_per_pair", 100))
    if sample_limit < 1:
        raise ValueError("samples_per_pair must be positive")
    overrides = spec.get("family_overrides", {})
    excluded = {Path(n).stem for n in spec.get("exclude_datasets", [])}
    excluded_families = {dataset_family(n, overrides) for n in excluded}
    excluded_families.update(n.casefold() for n in spec.get("exclude_families", []))
    dataset_info = {}
    for item in metadata.values():
        name = Path(item["file_name"]).stem
        if name in dataset_info:
            continue
        reason = None
        if name in excluded or dataset_family(name, overrides) in excluded_families:
            reason = "excluded_dataset_or_family"
        elif item.get("task_type") != "classification":
            reason = "not_confirmed_classification"
        path = _source_file(item, source_dir)
        n_features = None
        if reason is None:
            if not path.is_file():
                reason = "missing_raw_dataset"
            else:
                columns = pd.read_csv(path, nrows=0).columns
                if not item.get("target_col") or item["target_col"] not in columns:
                    reason = "target_column_not_found"
                else:
                    n_features = len(columns) - 1
        dataset_info[name] = {"reason": reason, "n_features": n_features}
    output_root = Path(spec["output_root"]).resolve()
    version = spec.get("version") or hashlib.sha256(
        (str(database.stat().st_mtime_ns) + json.dumps(spec, sort_keys=True)).encode()
    ).hexdigest()[:16]
    final = output_root / version
    if final.exists():
        raise FileExistsError(f"AutoCASH asset version already exists; use a new version: {final}")
    staging = Path(tempfile.mkdtemp(prefix=f".ac-{version}-", dir=output_root.parent))
    counts = Counter(); record_rejects = Counter(); feature_rejects = Counter(); pair_samples = defaultdict(list)
    pair_best = {}
    source_counts = Counter()
    task_counts = Counter()
    source_task_counts = defaultdict(Counter)
    adaptation_counts = Counter(dict.fromkeys(
        ("represented", "default_filled", "projected", "not_executable"), 0,
    ))
    historical_best = {}
    coverage = defaultdict(Counter)
    sample_fingerprints = defaultdict(set)
    pair_stats = defaultdict(lambda: Counter())
    # The unique-configuration store is write-heavy and temporary.  Keep it off
    # the (network) Ceph mount when a local scratch filesystem is available.
    scratch = Path(os.environ.get("AC_SCRATCH_DIR", "/dev/shm"))
    if not scratch.is_dir() or not os.access(scratch, os.W_OK):
        scratch = staging
    unique_fd, unique_name = tempfile.mkstemp(prefix="ac-unique-", suffix=".sqlite", dir=scratch)
    os.close(unique_fd)
    unique_db = Path(unique_name)
    unique_conn = sqlite3.connect(unique_db)
    unique_conn.execute("PRAGMA journal_mode=OFF")
    unique_conn.execute("PRAGMA synchronous=OFF")
    unique_conn.execute("PRAGMA cache_size=-1048576")
    unique_conn.execute("PRAGMA temp_store=MEMORY")
    unique_conn.execute("CREATE TABLE configs (dataset TEXT, algorithm TEXT, fingerprint TEXT, PRIMARY KEY(dataset, algorithm, fingerprint))")
    conn = _readonly_connection(database)
    try:
        conn.execute("BEGIN")
        for key, text in conn.execute("SELECT key,value FROM kv_store ORDER BY key"):
            counts["records_seen"] += 1
            try:
                record = json.loads(text)
            except (TypeError, ValueError):
                record = None
                reason = "invalid_json"
            else:
                reason = record_gate(record)
            # Population distributions precede every gate, including CQ rejection.
            obj = record if isinstance(record, dict) else {}
            source = obj.get("Source")
            source = source if isinstance(source, str) and source else "unknown"
            dataset_meta = obj.get("Dataset_Meta_Info")
            dataset_name = dataset_meta.get("Name") if isinstance(dataset_meta, dict) else None
            item = metadata.get(dataset_name, {}) if isinstance(dataset_name, str) else {}
            task = item.get("task_type") or "unknown"
            source_counts[source] += 1
            task_counts[task] += 1
            source_task_counts[source][task] += 1
            if reason:
                counts["gate_rejected"] += 1
                record_rejects[reason] += 1; continue
            counts["gate_passed"] += 1
            dataset = record["Dataset_Meta_Info"]["Name"]
            algorithm = record["Algorithm_Configuration"]["Algorithm"]
            params = record["Algorithm_Configuration"]["Hyperparameters"]
            cq = float(record["Performance_Outcomes"]["Config_Quality"])
            coverage[source]["gate_passed"] += 1
            coverage[source]["task_type::" + task] += 1
            info = dataset_info.get(dataset)
            reason = info["reason"] if info else "missing_dataset_metadata"
            if reason:
                record_rejects[reason] += 1
                coverage[source][reason] += 1
                continue
            coverage[source]["metadata_qualified"] += 1
            counts["metadata_qualified"] += 1
            canonical = canonical_algorithm(algorithm, source)
            pair_stats[(dataset, canonical)]["historical_records"] += 1
            try:
                canonical, adapted, notes = _adapt(algorithm, params, source, info["n_features"])
            except Exception as exc:
                adapted, notes = None, [f"adapter_error:{type(exc).__name__}"]
            status = "not_executable" if adapted is None else adaptation_status(notes)
            historical_key = (dataset, canonical)
            old_historical = historical_best.get(historical_key)
            if old_historical is None or (cq, key) > (old_historical["label"], old_historical["record_id"]):
                historical_best[historical_key] = {
                    "label": cq, "record_id": key, "source": source,
                    "adaptation_status": status, "adaptation_notes": notes,
                }
            if adapted is None:
                coverage[source]["not_executable"] += 1
                coverage[source + ":::" + canonical]["not_executable"] += 1
                adaptation_counts["rejected_parameter:" + notes[-1].split("=", 1)[0].split(":", 1)[0]] += 1
                adaptation_counts["not_executable"] += 1
                record_rejects["unrepresentable_model_configuration"] += 1
                continue
            adaptation_counts["executable_model_configuration"] += 1
            adaptation_counts[status] += 1
            coverage[source]["executable"] += 1
            coverage[source + ":::" + canonical]["executable"] += 1
            pair = (dataset, canonical)
            pair_stats[pair]["executable_records"] += 1
            item = {**adapted, "label": cq, "_source": source, "_record_id": key,
                    "_adaptation_notes": notes, "fingerprint": _fingerprint(adapted)}
            fingerprint = item["fingerprint"]
            unique_cursor = unique_conn.execute("INSERT OR IGNORE INTO configs VALUES (?, ?, ?)", (dataset, canonical, fingerprint))
            if unique_cursor.rowcount:
                pair_stats[pair]["unique_adapted_configs"] += unique_cursor.rowcount
            heap = pair_samples[pair]
            if fingerprint not in sample_fingerprints[pair]:
                entry = (-int(fingerprint, 16), fingerprint, item)
                if len(heap) < sample_limit:
                    heapq.heappush(heap, entry)
                    sample_fingerprints[pair].add(fingerprint)
                elif entry[:2] > heap[0][:2]:
                    removed = heapq.heapreplace(heap, entry)
                    sample_fingerprints[pair].remove(removed[1])
                    sample_fingerprints[pair].add(fingerprint)
            else:
                for index, entry in enumerate(heap):
                    if entry[1] == fingerprint and cq > entry[2]["label"]:
                        heap[index] = (entry[0], fingerprint, item)
                        break
            old = pair_best.get(pair)
            if old is None or (cq, key) > (old["label"], old["_record_id"]):
                pair_best[pair] = item
        unique_conn.commit()
    finally:
        conn.close(); unique_conn.close(); unique_db.unlink(missing_ok=True)

    feature_rows = []
    task_algorithms = defaultdict(list)
    all_data = {}
    provenance = {}
    for (dataset, algorithm), rows in pair_samples.items():
        best = pair_best[(dataset, algorithm)]
        rows = [entry[2] for entry in sorted(rows, key=lambda entry: entry[1])
                if entry[1] != best["fingerprint"]]
        rows = [best, *rows[:sample_limit - 1]]
        pair_stats[(dataset, algorithm)]["saved_records"] = len(rows)
        clean = []
        for item in rows:
            clean.append({k: v for k, v in item.items() if not k.startswith("_") and k != "fingerprint"})
        all_data[f"{dataset}:::{algorithm}"] = clean
        best = pair_best[(dataset, algorithm)]
        historical = historical_best[(dataset, algorithm)]
        task_algorithms[dataset].append((algorithm, float(historical["label"])))
        provenance[f"{dataset}:::{algorithm}"] = {
            **historical,
            "label_policy": "historical maximum CQ for a pair with executable configurations",
            "executable_best": {
                "label": best["label"], "source": best["_source"],
                "record_id": best["_record_id"],
                "adaptation_status": adaptation_status(best["_adaptation_notes"]),
                "adaptation_notes": best["_adaptation_notes"],
            },
        }

    feature_failures = {}
    for dataset, candidates in task_algorithms.items():
        item = metadata.get(dataset) or metadata.get(f"{dataset}.csv")
        if not item:
            reason = "missing_dataset_metadata"
        else:
            path = _source_file(item, source_dir)
            target = item.get("target_col")
            if not path.exists() or not target:
                reason = "missing_raw_dataset_or_target"
            else:
                try:
                    frame = pd.read_csv(path)
                    if target not in frame.columns:
                        reason = "target_column_not_found"
                    else:
                        feature_rows.append({"dataset": dataset, **compute_meta_features(frame, target)})
                        continue
                except Exception as exc:
                    reason = f"meta_feature_error:{type(exc).__name__}"
        feature_rejects[reason] += 1
        records = sum(pair_stats[(dataset, algorithm)]["historical_records"] for algorithm, _ in candidates)
        pairs = [f"{dataset}:::{algorithm}" for algorithm, _ in candidates]
        saved = sum(pair_stats[(dataset, algorithm)]["saved_records"] for algorithm, _ in candidates)
        feature_failures[dataset] = {"reason": reason, "records": records, "pairs": pairs, "saved_configurations": saved}

    if not feature_rows:
        shutil.rmtree(staging)
        raise RuntimeError("No historical datasets had usable raw data and target metadata")
    meta = pd.DataFrame(feature_rows, columns=["dataset", *META_FEATURE_NAMES])
    meta.to_csv(staging / "meta_features.csv", index=False)
    with open(staging / "all_data.pkl", "wb") as f:
        pickle.dump(all_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    from baselines.hpo.ac_repro.online.meta_learner import RFMetaLearner
    labels = []
    for row in feature_rows:
        candidates = task_algorithms[row["dataset"]]
        labels.append(max(candidates, key=lambda x: (x[1], x[0]))[0])
    learner = RFMetaLearner(random_state=int(spec.get("random_state", 42)))
    learner.fit(meta[META_FEATURE_NAMES].to_numpy(dtype=float), labels)
    learner.save(staging / "meta_learner.pkl")
    from baselines.hpo.ac import PotentialPriority
    priority = PotentialPriority(random_state=int(spec.get("random_state", 42))).compute_all(all_data)
    priority.save(staging / "select_features.pkl")
    rf_training_rows = []
    for row in feature_rows:
        dataset = row["dataset"]
        algorithm, _ = max(task_algorithms[dataset], key=lambda value: (value[1], value[0]))
        evidence = historical_best[(dataset, algorithm)]
        rf_training_rows.append({**row, "algorithm": algorithm, "CQ": evidence["label"],
                                 "record_id": evidence["record_id"], "source": evidence["source"],
                                 "adaptation_status": evidence["adaptation_status"]})
    rf_training_rows = pd.DataFrame(rf_training_rows,
        columns=["dataset", *META_FEATURE_NAMES, "algorithm", "CQ", "record_id", "source", "adaptation_status"])
    rf_training_rows.to_csv(staging / "rf_training_rows.csv", index=False)
    for value in pair_stats.values():
        for field in ("historical_records", "executable_records", "unique_adapted_configs", "saved_records"):
            value.setdefault(field, 0)
        value["duplicate_records"] = value["executable_records"] - value["unique_adapted_configs"]
        value["sampling_discarded"] = value["unique_adapted_configs"] - value["saved_records"]
    totals = {field: sum(v[field] for v in pair_stats.values()) for field in (
        "historical_records", "executable_records", "unique_adapted_configs", "saved_records",
        "duplicate_records", "sampling_discarded")}
    for dataset, failure in feature_failures.items():
        affected = [v for (d, _), v in pair_stats.items() if d == dataset]
        failure.update({field: sum(v[field] for v in affected) for field in totals})
    statistics = {
        **totals, "metadata_qualified": counts["metadata_qualified"],
        "source_records": dict(source_counts), "task_type_records": dict(task_counts),
        "source_task_type_records": {s: dict(v) for s, v in source_task_counts.items()},
        "records_seen": counts["records_seen"], "gate_passed": counts["gate_passed"],
        "gate_rejected": counts["gate_rejected"],
        "qualification_rejected": counts["gate_passed"] - counts["metadata_qualified"],
        "record_rejections": dict(record_rejects), "feature_rejections": dict(feature_rejects),
        "feature_datasets": len(feature_rows), "pairs": len(all_data),
        "pairs_by_key": {f"{d}:::{a}": dict(value) for (d, a), value in pair_stats.items()},
        "feature_failures": feature_failures,
        "rf": {"candidate_pairs": [key for key in all_data if key.split(":::", 1)[0] in set(meta["dataset"])],
               "winner_evidence": rf_training_rows.to_dict("records"),
               "shape": [int(meta.shape[0]), int(len(META_FEATURE_NAMES))],
               "label_distribution": dict(Counter(labels)), "random_state": int(spec.get("random_state", 42)),
               "get_params": learner.model.get_params()},
        "sampling": {"duplicate_folding": sum(max(0, v["executable_records"] - v["unique_adapted_configs"]) for v in pair_stats.values()),
                     "sampled_records": sum(v["saved_records"] for v in pair_stats.values()),
                     "forced_best_configurations": len(pair_samples)},
    }
    (staging / "build_statistics.json").write_text(json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_statistics_summary(staging / "build_statistics.md", statistics)

    manifest = {
        "status": "published_transfer_assets", "version": version,
        "feature_version": FEATURE_VERSION, "task_type": "classification",
        "adapter_version": ADAPTER_VERSION,
        "database": str(database), "metadata_cache": str(Path(spec["metadata_cache"]).resolve()),
        "source_dir": str(source_dir), "sources": sorted(source_counts),
        "counts": {**counts, "pairs": len(all_data), "feature_datasets": len(feature_rows),
                   "source_records": dict(source_counts), "adaptation": dict(adaptation_counts)},
        "rejections": {**dict(record_rejects), **{f"feature:{k}": v for k, v in feature_rejects.items()}}, "training_datasets": sorted(meta["dataset"].tolist()),
        "dataset_checks": dataset_info,
        "coverage_by_source_and_algorithm": {key: dict(value) for key, value in coverage.items()},
        "exclude_datasets": sorted(excluded), "exclude_families": sorted(excluded_families),
        "family_overrides": overrides,
        "training_families": sorted({dataset_family(n, overrides) for n in meta["dataset"]}),
        "sampling": {"strategy": "smallest_sha256_unique_configurations_plus_best_cq",
                     "samples_per_pair": sample_limit},
        "training_algorithms": sorted(set(labels)), "space_fingerprint": _space_fingerprint(),
        "cq_policy": "Config_Quality higher-is-better; zero allowed",
        "historical_quality_is_transfer_evidence": True,
        "provenance": provenance,
        "assets": list(REQUIRED_ASSETS),
    }
    (staging / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["statistics"] = statistics
    manifest["assets"] = list(REQUIRED_ASSETS) + ["provenance.json", "build_statistics.json", "build_statistics.md", "rf_training_rows.csv"]
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        validate_built_assets(staging)
    except Exception:
        # A late validation failure must not throw away a multi-hour build:
        # keep the staged artifacts so the failure can be diagnosed.
        print(f"[build_kb] validation failed; staged build preserved at {staging}", flush=True)
        raise
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / version
    if final.exists():
        shutil.rmtree(staging)
        raise FileExistsError(f"AutoCASH asset version already exists; use a new version: {final}")
    os.replace(staging, final)
    current = output_root / "CURRENT"
    current_tmp = output_root / f".CURRENT.{version}.tmp"
    current_tmp.write_text(version + "\n", encoding="utf-8")
    os.replace(current_tmp, current)
    return manifest


def resolve_assets(path: Path) -> Path:
    path = Path(path).resolve()
    if path.is_file() and path.name == "CURRENT":
        path = path.parent / path.read_text(encoding="utf-8").strip()
    elif (path / "CURRENT").exists():
        path = path / (path / "CURRENT").read_text(encoding="utf-8").strip()
    if not (path / "manifest.json").exists():
        raise FileNotFoundError(f"AutoCASH asset manifest not found: {path}")
    return path


def validate_assets(path: Path) -> dict[str, Any]:
    path = resolve_assets(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    from .transfer import ADAPTER_VERSION
    expected = _space_fingerprint("classification")
    if (manifest.get("feature_version") != FEATURE_VERSION or
            manifest.get("task_type") != "classification" or
            manifest.get("adapter_version") != ADAPTER_VERSION or
            manifest.get("space_fingerprint") != expected):
        raise ValueError("Incompatible AutoCASH asset manifest")
    assets = manifest.get("assets")
    if not isinstance(assets, list) or any(name not in assets for name in REQUIRED_ASSETS):
        raise ValueError("AutoCASH asset manifest does not declare the required fixed assets")
    for name in REQUIRED_ASSETS:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing AutoCASH asset: {path / name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ap = sub.add_parser("audit"); ap.add_argument("--database", required=True, type=Path); ap.add_argument("--limit-per-source", type=int, default=100)
    rp = sub.add_parser("rebuild"); rp.add_argument("--spec", required=True, type=Path)
    vp = sub.add_parser("validate"); vp.add_argument("--assets", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "audit": result = audit(args.database, args.limit_per_source)
    elif args.command == "validate": result = validate_assets(args.assets)
    else: result = build_assets(json.loads(args.spec.read_text(encoding="utf-8")))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
