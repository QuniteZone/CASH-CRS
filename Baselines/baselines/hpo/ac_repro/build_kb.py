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
                        outcomes = record.get("Performance_Outcomes", {})
                        configuration = record.get("Algorithm_Configuration", {})
                        groups[json.dumps([
                            record.get("Source"), outcomes.get("Original_Metric"),
                            configuration.get("Algorithm"),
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
        "conditions": sorted(str(condition) for condition in cs.conditions),
        "forbiddens": sorted(str(clause) for clause in cs.forbidden_clauses),
    }
    return _fingerprint(payload)


def _adapt(algorithm: str, params: dict[str, Any], source: str, n_features: int | None):
    from .transfer import canonical_algorithm, adapt_configuration
    canonical = canonical_algorithm(algorithm, source)
    adapted, notes = adapt_configuration(
        algorithm, params, source, n_features=n_features, task_type="classification",
    )
    return canonical, adapted, notes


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
    counts = Counter(); rejects = Counter(); pair_samples = defaultdict(list)
    pair_best = {}
    source_counts = Counter(); adaptation_counts = Counter()
    historical_best = {}
    coverage = defaultdict(Counter)
    sample_fingerprints = defaultdict(set)
    conn = _readonly_connection(database)
    try:
        for key, text in conn.execute("SELECT key,value FROM kv_store ORDER BY key"):
            counts["records_seen"] += 1
            try:
                record = json.loads(text)
            except (TypeError, ValueError):
                rejects["invalid_json"] += 1; continue
            reason = record_gate(record)
            if reason:
                rejects[reason] += 1; continue
            source = record.get("Source", "unknown")
            dataset = record["Dataset_Meta_Info"]["Name"]
            algorithm = record["Algorithm_Configuration"]["Algorithm"]
            params = record["Algorithm_Configuration"]["Hyperparameters"]
            cq = float(record["Performance_Outcomes"]["Config_Quality"])
            source_counts[source] += 1
            info = dataset_info.get(dataset)
            reason = info["reason"] if info else "missing_dataset_metadata"
            if reason:
                rejects[reason] += 1
                coverage[source][reason] += 1
                continue
            coverage[source]["eligible_records"] += 1
            canonical = canonical_algorithm(algorithm, source)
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
                rejects["unrepresentable_model_configuration"] += 1
                continue
            adaptation_counts["executable_model_configuration"] += 1
            adaptation_counts[status] += 1
            coverage[source]["executable"] += 1
            coverage[source + ":::" + canonical]["executable"] += 1
            pair = (dataset, canonical)
            item = {**adapted, "label": cq, "_source": source, "_record_id": key,
                    "_adaptation_notes": notes, "fingerprint": _fingerprint(adapted)}
            fingerprint = item["fingerprint"]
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
    finally:
        conn.close()

    feature_rows = []
    task_algorithms = defaultdict(list)
    all_data = {}
    provenance = {}
    for (dataset, algorithm), rows in pair_samples.items():
        best = pair_best[(dataset, algorithm)]
        rows = [entry[2] for entry in sorted(rows, key=lambda entry: entry[1])
                if entry[1] != best["fingerprint"]]
        rows = [best, *rows[:sample_limit - 1]]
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

    for dataset, candidates in task_algorithms.items():
        item = metadata.get(dataset) or metadata.get(f"{dataset}.csv")
        if not item:
            rejects["missing_dataset_metadata"] += 1; continue
        path = _source_file(item, source_dir)
        target = item.get("target_col")
        if not path.exists() or not target:
            rejects["missing_raw_dataset_or_target"] += 1; continue
        try:
            frame = pd.read_csv(path)
            if target not in frame.columns:
                rejects["target_column_not_found"] += 1; continue
            features = compute_meta_features(frame, target)
        except Exception as exc:
            rejects[f"meta_feature_error:{type(exc).__name__}"] += 1; continue
        feature_rows.append({"dataset": dataset, **features})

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

    manifest = {
        "status": "published_transfer_assets", "version": version,
        "feature_version": FEATURE_VERSION, "task_type": "classification",
        "adapter_version": ADAPTER_VERSION,
        "database": str(database), "metadata_cache": str(Path(spec["metadata_cache"]).resolve()),
        "source_dir": str(source_dir), "sources": sorted(source_counts),
        "counts": {**counts, "pairs": len(all_data), "feature_datasets": len(feature_rows),
                   "source_records": dict(source_counts), "adaptation": dict(adaptation_counts)},
        "rejections": dict(rejects), "training_datasets": sorted(meta["dataset"].tolist()),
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
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / version
    if final.exists():
        shutil.rmtree(staging)
    else:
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
    if tuple(manifest.get("assets", ())) != REQUIRED_ASSETS:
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
