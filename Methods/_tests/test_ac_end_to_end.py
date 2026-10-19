import hashlib
import json
import pickle
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from baselines.hpo.ac_repro.build_kb import (
    REQUIRED_ASSETS, _space_fingerprint, build_assets, validate_assets, validate_built_assets,
)
from baselines.hpo.ac_repro.transfer import ADAPTER_VERSION


class ACAssetBuildTests(unittest.TestCase):
    @staticmethod
    def record(source, dataset, algorithm, quality, params=None):
        return {
            "Source": source,
            "Dataset_Meta_Info": {"Name": dataset},
            "Algorithm_Configuration": {
                "Algorithm": algorithm,
                "Hyperparameters": params or {"alpha": 1.0},
            },
            "Performance_Outcomes": {
                "Config_Quality": quality,
                "Original_Metric": "accuracy",
            },
        }

    def test_builds_all_sources_read_only_and_publishes_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "source.db"
            source_dir = root / "datasets"
            source_dir.mkdir()
            metadata_cache = root / "metadata.json"
            output_root = root / "assets"
            datasets = []
            rows = [
                ("AutoSklearn", "askl_001", "d0", "BernoulliNB", 0.1),
                ("ExploringOneMillion", "e1m_001", "d1", "GaussianNB", 0.2),
                ("PMLB", "pmlb_001", "d2", "BernoulliNB", 0.3),
                ("HPOBench", "hpob_001", "d3", "rf", 0.4),
                ("TabRepo", "tabr_001", "d4", "GaussianNB", 0.5),
                ("WhyBenchmark", "why_001", "d5", "BernoulliNB", 0.6),
            ]
            records = []
            for source, key, dataset, algorithm, quality in rows:
                file_name = f"{dataset}.csv"
                pd.DataFrame({"x": [0, 1, 0, 1], "target": [0, 1, 0, 1]}).to_csv(
                    source_dir / file_name, index=False
                )
                datasets.append({"file_name": file_name, "target_col": "target", "task_type": "classification"})
                records.append((key, json.dumps(self.record(
                    source, dataset, algorithm, quality,
                    {"alpha": 1.0, "fit_prior": "True"},
                ))))
            records.append(("pmlb_002", json.dumps(self.record(
                "PMLB", "d2", "SAINT", 0.9, {"width": 8}
            ))))
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)"
                )
                connection.executemany("INSERT INTO kv_store VALUES (?, ?)", records)

            metadata_cache.write_text(json.dumps({"datasets": datasets}), encoding="utf-8")
            before = hashlib.sha256(database.read_bytes()).hexdigest()
            manifest = build_assets({
                "database": str(database),
                "metadata_cache": str(metadata_cache),
                "source_dir": str(source_dir),
                "output_root": str(output_root),
                "version": "fixture-v1",
                "samples_per_pair": 10,
                "random_state": 0,
            })

            self.assertEqual(manifest["version"], "fixture-v1")
            self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), before)
            self.assertEqual(set(manifest["sources"]), {
                "AutoSklearn", "ExploringOneMillion", "PMLB", "HPOBench",
                "TabRepo", "WhyBenchmark",
            })
            self.assertEqual(manifest["counts"]["source_records"]["PMLB"], 2)
            self.assertNotIn("SAINT", manifest["training_algorithms"])
            self.assertEqual(manifest["counts"]["adaptation"]["not_executable"], 1)
            self.assertEqual((output_root / "CURRENT").read_text().strip(), "fixture-v1")
            self.assertEqual(validate_assets(output_root)["version"], "fixture-v1")

    def test_executable_pairs_gate_labels_and_preserve_historical_cq(self):
        from baselines.hpo import ac
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "source.db"
            datasets = ["eligible", "unsupported_only", "invalid_only"]
            for dataset in datasets:
                pd.DataFrame({"x": [0, 1, 0, 1], "target": [0, 1, 0, 1]}).to_csv(
                    root / f"{dataset}.csv", index=False)
            metadata = root / "metadata.json"
            metadata.write_text(json.dumps({"datasets": [
                {"file_name": f"{name}.csv", "target_col": "target", "task_type": "classification"}
                for name in datasets]}), encoding="utf-8")
            rows = [
                ("eligible", "BernoulliNB", .2, {"alpha": 1., "fit_prior": "True", "binarize": 0.}),
                ("eligible", "BernoulliNB", .9, {"alpha": -1.}),
                ("eligible", "GaussianNB", .8, {"var_smoothing": 1e-9}),
                ("eligible", "MultinomialNB", .95, {"alpha": -1.}),
                ("eligible", "SAINT", 1., {"width": 8}),
                ("unsupported_only", "SAINT", 1., {"width": 8}),
                ("invalid_only", "BernoulliNB", 1., {"alpha": -1.}),
                ("eligible", "BernoulliNB", .1, {"alpha": 2.}),
                ("eligible", "BernoulliNB", .15, {"alpha": 3., "unmapped_field": 8}),
            ]
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)")
                connection.executemany("INSERT INTO kv_store VALUES (?, ?)", [
                    (f"pmlb_{index:03d}", json.dumps(self.record("PMLB", *row)))
                    for index, row in enumerate(rows)])
            before = database.read_bytes()
            output = root / "assets"
            spec = {"database": str(database), "metadata_cache": str(metadata),
                    "source_dir": str(root), "output_root": str(output), "version": "eligible-v1",
                    "random_state": 0}
            manifest = build_assets(spec)
            self.assertEqual(manifest["training_datasets"], ["eligible"])
            self.assertEqual(manifest["training_algorithms"], ["bernoulli_nb"])
            self.assertEqual(manifest["adapter_version"], ADAPTER_VERSION)
            self.assertTrue(manifest["historical_quality_is_transfer_evidence"])
            self.assertEqual(manifest["counts"]["feature_datasets"], 1)
            self.assertEqual(manifest["counts"]["pairs"], 2)
            counts = manifest["counts"]["adaptation"]
            self.assertEqual({key: counts[key] for key in (
                "represented", "default_filled", "projected", "not_executable")},
                {"represented": 2, "default_filled": 1, "projected": 1, "not_executable": 5})
            provenance = manifest["provenance"]["eligible:::bernoulli_nb"]
            self.assertEqual(provenance["label"], .9)
            self.assertEqual(provenance["record_id"], "pmlb_001")
            self.assertEqual(provenance["adaptation_status"], "not_executable")
            self.assertTrue(provenance["adaptation_notes"])
            self.assertEqual(provenance["executable_best"]["label"], .2)
            self.assertEqual(provenance["executable_best"]["record_id"], "pmlb_000")
            self.assertEqual(provenance["executable_best"]["adaptation_status"], "represented")
            version_dir = output / spec["version"]
            learner = ac.RFMetaLearner(version_dir / "meta_learner.pkl")
            self.assertEqual(set(learner._label_encoder.values()), {"bernoulli_nb"})
            self.assertEqual(pd.read_csv(version_dir / "meta_features.csv")["dataset"].tolist(),
                             ["eligible"])
            with (version_dir / "all_data.pkl").open("rb") as stream:
                data = pickle.load(stream)
            self.assertEqual(set(data), {"eligible:::bernoulli_nb", "eligible:::gaussian_nb"})
            self.assertEqual(max(row["label"] for row in data["eligible:::bernoulli_nb"]), .2)
            self.assertEqual(database.read_bytes(), before)

            # Simulate another publisher creating the version after the early check.
            current = (output / "CURRENT").read_bytes()
            collision = output / "collision"
            def collide(task_type="classification"):
                collision.mkdir(exist_ok=True)
                (collision / "manifest.json").write_bytes(b"other publisher")
                return manifest["space_fingerprint"]
            with patch("baselines.hpo.ac_repro.build_kb._space_fingerprint", side_effect=collide):
                with self.assertRaises(FileExistsError):
                    build_assets({**spec, "version": "collision"})
            self.assertEqual((collision / "manifest.json").read_bytes(), b"other publisher")
            self.assertEqual([p.name for p in collision.iterdir()], ["manifest.json"])
            self.assertEqual((output / "CURRENT").read_bytes(), current)
            self.assertEqual(list(root.glob(".ac-collision-*")), [])
            self.assertEqual(database.read_bytes(), before)

    def test_filters_excluded_families_and_nonclassification_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "source.db"
            output_root = root / "assets"
            task_types = {
                "eligible": "classification",
                "target_1": "classification",
                "target_2": "classification",
                "blocked_1": "classification",
                "regression": "regression",
                "unknown": "unknown",
                "unspecified": None,
            }
            datasets, records = [], []
            for index, (dataset, task_type) in enumerate(task_types.items()):
                pd.DataFrame({"x": [0, 1, 0, 1], "target": [0, 1, 0, 1]}).to_csv(
                    root / f"{dataset}.csv", index=False
                )
                item = {"file_name": f"{dataset}.csv", "target_col": "target"}
                if task_type is not None:
                    item["task_type"] = task_type
                datasets.append(item)
                # High-quality, legal records must not bypass dataset eligibility.
                records.append((f"pmlb_{index:03d}", json.dumps(self.record(
                    "PMLB", dataset, "BernoulliNB", 0.1 if dataset == "eligible" else 0.99,
                ))))
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)")
                connection.executemany("INSERT INTO kv_store VALUES (?, ?)", records)
            metadata_cache = root / "metadata.json"
            metadata_cache.write_text(json.dumps({"datasets": datasets}), encoding="utf-8")

            manifest = build_assets({
                "database": str(database), "metadata_cache": str(metadata_cache),
                "source_dir": str(root), "output_root": str(output_root),
                "version": "filtered", "samples_per_pair": 3, "random_state": 0,
                "exclude_datasets": ["target_1.csv"], "exclude_families": ["blocked"],
            })
            self.assertEqual(manifest["training_datasets"], ["eligible"])
            self.assertEqual(manifest["training_families"], ["eligible"])
            self.assertEqual(manifest["training_algorithms"], ["bernoulli_nb"])
            self.assertEqual(manifest["counts"]["feature_datasets"], 1)
            self.assertEqual(manifest["counts"]["pairs"], 1)
            self.assertEqual(manifest["rejections"], {
                "excluded_dataset_or_family": 3,
                "not_confirmed_classification": 3,
            })
            for dataset in ("target_1", "target_2", "blocked_1"):
                self.assertEqual(manifest["dataset_checks"][dataset]["reason"],
                                 "excluded_dataset_or_family")
            for dataset in ("regression", "unknown", "unspecified"):
                self.assertEqual(manifest["dataset_checks"][dataset]["reason"],
                                 "not_confirmed_classification")
            self.assertEqual(set(manifest["provenance"]), {"eligible:::bernoulli_nb"})
            version_dir = output_root / "filtered"
            with (version_dir / "all_data.pkl").open("rb") as stream:
                all_data = pickle.load(stream)
            self.assertEqual(set(all_data), {"eligible:::bernoulli_nb"})
            self.assertEqual(all_data["eligible:::bernoulli_nb"][0]["label"], 0.1)
            self.assertEqual(pd.read_csv(version_dir / "meta_features.csv")["dataset"].tolist(),
                             ["eligible"])
            self.assertEqual(validate_assets(version_dir), manifest)

    def test_samples_unique_configs_per_pair_with_best_and_deterministic_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "source.db"
            output_root = root / "assets"
            sample_limit = 4
            configurations = [
                {"alpha": float(alpha), "fit_prior": "True", "binarize": 0.0}
                for alpha in range(1, 13)
            ]
            hash_order = sorted(configurations, key=lambda config: hashlib.sha256(
                json.dumps(config, sort_keys=True, default=str).encode()
            ).hexdigest())
            # Force the best CQ outside the bounded smallest-hash sample.
            best = hash_order[-1]
            self.assertGreater(len(configurations), sample_limit)
            self.assertNotIn(best, hash_order[:sample_limit])
            datasets, records = [], []
            for dataset in ("history_a", "history_b"):
                pd.DataFrame({"x": [0, 1, 0, 1], "target": [0, 1, 0, 1]}).to_csv(
                    root / f"{dataset}.csv", index=False
                )
                datasets.append({"file_name": f"{dataset}.csv", "target_col": "target",
                                 "task_type": "classification"})
                for index, config in enumerate(configurations):
                    quality = 0.9 if config == best else 0.2 + index / 100
                    for duplicate, label in enumerate((0.1, quality)):
                        # Distinct raw records collapse to the same adapted configuration.
                        params = {**config, "random_state": duplicate}
                        records.append((f"pmlb_{dataset}_{index:03d}_{duplicate}",
                                        json.dumps(self.record(
                                            "PMLB", dataset, "BernoulliNB", label, params,
                                        ))))
                records.append((f"pmlb_{dataset}_illegal", json.dumps(self.record(
                    "PMLB", dataset, "BernoulliNB", 1.0, {"alpha": -1.0},
                ))))
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)")
                connection.executemany("INSERT INTO kv_store VALUES (?, ?)", records)
            metadata_cache = root / "metadata.json"
            metadata_cache.write_text(json.dumps({"datasets": datasets}), encoding="utf-8")
            outputs = []
            for version in ("sample-v1", "sample-v2"):
                manifest = build_assets({
                    "database": str(database), "metadata_cache": str(metadata_cache),
                    "source_dir": str(root), "output_root": str(output_root),
                    "version": version, "samples_per_pair": sample_limit, "random_state": 0,
                })
                self.assertEqual(manifest["sampling"], {
                    "strategy": "smallest_sha256_unique_configurations_plus_best_cq",
                    "samples_per_pair": sample_limit,
                })
                self.assertEqual(manifest["rejections"], {"unrepresentable_model_configuration": 2})
                self.assertEqual(manifest["provenance"]["history_a:::bernoulli_nb"]["label_policy"],
                                 "historical maximum CQ for a pair with executable configurations")
                self.assertEqual(manifest["provenance"]["history_a:::bernoulli_nb"]["label"], 1.0)
                self.assertEqual(
                    manifest["provenance"]["history_a:::bernoulli_nb"]["executable_best"]["label"],
                    0.9,
                )
                with (output_root / version / "all_data.pkl").open("rb") as stream:
                    all_data = pickle.load(stream)
                self.assertEqual(set(all_data), {
                    "history_a:::bernoulli_nb", "history_b:::bernoulli_nb",
                })
                for pair, rows in all_data.items():
                    with self.subTest(version=version, pair=pair):
                        self.assertEqual(len(rows), sample_limit)
                        configs = [{k: v for k, v in row.items() if k != "label"} for row in rows]
                        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in configs}),
                                         sample_limit)
                        self.assertEqual(configs, [best, *hash_order[:sample_limit - 1]])
                        self.assertEqual(rows[0], {**best, "label": 0.9})
                        for row in rows[1:]:
                            self.assertAlmostEqual(row["label"], 0.2 + (row["alpha"] - 1) / 100)
                outputs.append(all_data)
                self.assertEqual(validate_assets(output_root / version), manifest)
            self.assertEqual(outputs[0], outputs[1])

    def test_manifest_requires_current_space_adapter_and_fixed_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("meta_features.csv", "all_data.pkl", "meta_learner.pkl", "select_features.pkl"):
                (root / name).write_bytes(b"fixture")
            from baselines.hpo.ac_repro.meta_features import FEATURE_VERSION
            manifest = {"feature_version": FEATURE_VERSION, "task_type": "classification",
                        "adapter_version": ADAPTER_VERSION, "space_fingerprint": _space_fingerprint(),
                        "assets": ["meta_features.csv", "all_data.pkl", "meta_learner.pkl", "select_features.pkl"]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(validate_assets(root), manifest)
            manifest["space_fingerprint"] = "narrow-runtime-space"
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError): validate_assets(root)

    def test_online_validation_uses_full_canonical_space_with_narrow_runtime(self):
        from baselines.core.search_space import build_search_space
        from baselines.hpo.ac import AutoCASH
        from baselines.hpo.ac_repro.meta_features import FEATURE_VERSION
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in REQUIRED_ASSETS:
                (root / name).write_bytes(b"fixture")
            manifest = {"feature_version": FEATURE_VERSION, "task_type": "classification",
                        "adapter_version": ADAPTER_VERSION, "space_fingerprint": _space_fingerprint(),
                        "assets": list(REQUIRED_ASSETS)}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            narrow = build_search_space(include=["bernoulli_nb"], seed=0, task_type="classification")
            opt = AutoCASH(history=None, cs=narrow, exp_config=SimpleNamespace(
                max_iterations=2, random_state=0, task_type="classification"))
            self.assertEqual(opt._resolve_assets(root), root)
            with patch("baselines.core.search_space.build_search_space", return_value=narrow):
                manifest["space_fingerprint"] = _space_fingerprint()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                opt._resolve_assets(root)

    def test_online_validation_errors_propagate_before_unpickling(self):
        from baselines.hpo import ac
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in REQUIRED_ASSETS:
                (root / name).write_bytes(b"not a pickle")
            (root / "manifest.json").write_text("{}", encoding="utf-8")
            for error in (ImportError("validation dependency missing"), ValueError("incompatible")):
                with self.subTest(error=type(error).__name__):
                    opt = ac.AutoCASH(history=None, cs=None, exp_config=SimpleNamespace(
                        max_iterations=2, random_state=0, task_type="classification",
                        ac_assets_path=str(root)), raw_training_data=([0], [0]))
                    with patch("baselines.hpo.ac_repro.build_kb.validate_assets", side_effect=error), \
                            patch.object(ac, "compute_meta_features") as features, \
                            patch.object(ac.pickle, "load") as load:
                        with self.assertRaises(type(error)):
                            opt._ensure_ready()
                        features.assert_not_called()
                        load.assert_not_called()
                    self.assertFalse(opt._initialized)

    def test_fingerprint_includes_conditions_forbiddens_and_is_order_independent(self):
        from ConfigSpace import (ConfigurationSpace, CategoricalHyperparameter,
                                 EqualsCondition, ForbiddenEqualsClause)

        def space(condition_value="on", forbidden_value="bad", reverse=False):
            cs = ConfigurationSpace()
            mode = CategoricalHyperparameter("mode", ["off", "on"])
            child = CategoricalHyperparameter("child", ["a", "b"])
            other = CategoricalHyperparameter("other", ["ok", "bad", "worse"])
            hps = [mode, child, other]
            cs.add_hyperparameters(hps[::-1] if reverse else hps)
            cs.add_condition(EqualsCondition(child, mode, condition_value))
            cs.add_forbidden_clause(ForbiddenEqualsClause(other, forbidden_value))
            return cs

        def fingerprint(cs):
            with patch("baselines.core.search_space.build_search_space", return_value=cs) as builder:
                result = _space_fingerprint()
                builder.assert_called_once_with(seed=0, task_type="classification")
                return result

        baseline = fingerprint(space())
        self.assertNotEqual(baseline, fingerprint(space(condition_value="off")))
        self.assertNotEqual(baseline, fingerprint(space(forbidden_value="worse")))
        self.assertEqual(baseline, fingerprint(space(reverse=True)))
        cs = space()
        with patch.object(cs, "values", return_value=list(cs.values())[::-1]):
            self.assertEqual(baseline, fingerprint(cs))

    def test_manifest_rejects_stale_adapter_and_missing_required_asset(self):
        from baselines.hpo.ac_repro.meta_features import FEATURE_VERSION
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in REQUIRED_ASSETS:
                (root / name).write_bytes(b"fixture")
            manifest = {"feature_version": FEATURE_VERSION, "task_type": "classification",
                        "adapter_version": ADAPTER_VERSION, "space_fingerprint": _space_fingerprint(),
                        "assets": list(REQUIRED_ASSETS)}
            manifest_path = root / "manifest.json"
            for key, value in (("adapter_version", "stale"), ("adapter_version", None),
                               ("assets", []), ("assets", None),
                               ("assets", list(REQUIRED_ASSETS[:-1]))):
                with self.subTest(key=key, value=value):
                    invalid = dict(manifest)
                    if value is None:
                        invalid.pop(key)
                    else:
                        invalid[key] = value
                    manifest_path.write_text(json.dumps(invalid), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        validate_assets(root)
            manifest["assets"] = list(reversed(REQUIRED_ASSETS))
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(validate_assets(root), manifest)
            for name in REQUIRED_ASSETS:
                with self.subTest(missing_file=name):
                    (root / name).unlink()
                    with self.assertRaises(FileNotFoundError):
                        validate_assets(root)
                    (root / name).write_bytes(b"fixture")

    def test_fixture_funnel_feature_failure_and_corruption_refuse_publication(self):
        from baselines.hpo.ac_repro import build_kb as kb
        from baselines.hpo.ac_repro.config import META_FEATURE_NAMES
        from baselines.core.search_space import _build_model_subspace
        from baselines.hpo.ac import _legal_configuration

        # Isolate builder contracts from adapter/version compatibility. These
        # configurations are still validated against the real classification space.
        def adapt(algorithm, params, source, n_features):
            canonical = {"BernoulliNB": "bernoulli_nb", "GaussianNB": "gaussian_nb"}[algorithm]
            if params.get("alpha", 1) < 0:
                return canonical, None, ["invalid:alpha"]
            space = _build_model_subspace(canonical, "classification")
            return canonical, dict(_legal_configuration(space, params)), []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = []
            for name, task in (("good", "classification"), ("failed", "classification"),
                               ("held", "classification"), ("reg", "regression")):
                pd.DataFrame({"x": [int(name == "failed"), 1], "target": [0, 1]}).to_csv(
                    root / f"{name}.csv", index=False)
                metadata.append({"file_name": f"{name}.csv", "target_col": "target", "task_type": task})
            (root / "metadata.json").write_text(json.dumps({"datasets": metadata}))
            records = [self.record("PMLB", "good", "BernoulliNB", .2, {"alpha": 1.}),
                       self.record("PMLB", "good", "BernoulliNB", .3, {"alpha": 1.}),
                       self.record("PMLB", "good", "BernoulliNB", .4, {"alpha": 2.}),
                       self.record("PMLB", "good", "BernoulliNB", .9, {"alpha": -1.}),
                       self.record("PMLB", "good", "GaussianNB", .9, {"var_smoothing": 1e-9}),
                       self.record("PMLB", "failed", "BernoulliNB", .5),
                       self.record("PMLB", "held", "BernoulliNB", .8),
                       self.record("PMLB", "reg", "BernoulliNB", -1.)]
            with sqlite3.connect(root / "source.db") as conn:
                conn.execute("CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)")
                conn.executemany("INSERT INTO kv_store VALUES (?, ?)",
                                 [(str(i), json.dumps(r)) for i, r in enumerate(records)] + [("bad", "{")])
            def features(frame, target):
                if frame.x.iloc[0] == 1:
                    raise ValueError("fixture feature failure")
                return dict.fromkeys(META_FEATURE_NAMES, 1.)
            spec = {"database": str(root / "source.db"), "metadata_cache": str(root / "metadata.json"),
                    "source_dir": str(root), "output_root": str(root / "assets"),
                    "version": "good", "samples_per_pair": 1, "exclude_datasets": ["held"]}
            with patch.object(kb, "_adapt", side_effect=adapt), patch.object(kb, "compute_meta_features", side_effect=features):
                manifest = build_assets(spec)
                directory = root / "assets" / "good"
                stats = manifest["statistics"]
                self.assertEqual([stats[k] for k in ("records_seen", "gate_passed", "metadata_qualified",
                    "historical_records", "executable_records", "unique_adapted_configs", "duplicate_records",
                    "sampling_discarded", "saved_records")], [9, 7, 6, 6, 5, 4, 1, 1, 3])
                self.assertEqual(stats["task_type_records"], {"classification": 7, "regression": 1, "unknown": 1})
                self.assertEqual(stats["source_records"], {"PMLB": 8, "unknown": 1})
                self.assertEqual(stats["feature_failures"]["failed"]["saved_configurations"], 1)
                rows = pd.read_csv(directory / "rf_training_rows.csv")
                self.assertEqual(rows.dataset.tolist(), ["good"])
                self.assertEqual(rows.algorithm.tolist(), ["gaussian_nb"])  # lexicographically larger CQ tie
                self.assertEqual(rows.CQ.tolist(), [.9])
                self.assertEqual(validate_built_assets(directory)["training_rows"], 1)
                self.assertIn("\n## RF\n", (directory / "build_statistics.md").read_text())
                original_validate = kb.validate_built_assets

                def corrupt(path):
                    frame = pd.read_csv(path / "rf_training_rows.csv")
                    frame.loc[0, "CQ"] = .01
                    frame.to_csv(path / "rf_training_rows.csv", index=False)
                    return original_validate(path)

                with patch.object(kb, "validate_built_assets", side_effect=corrupt):
                    with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                        build_assets({**spec, "version": "corrupt"})
                self.assertEqual((root / "assets" / "CURRENT").read_text(), "good\n")
                self.assertFalse((root / "assets" / "corrupt").exists())
                # 验证失败时 build_kb 会保留暂存目录用于诊断，
                # 但绝不能把它发布成正式资产（上面的 CURRENT / corrupt 断言）。
                self.assertEqual(len(list(root.glob(".ac-corrupt-*"))), 1)

                # A non-executable historical maximum can win, but its pair
                # must still have executable configurations in all_data.
                records[3]["Performance_Outcomes"]["Config_Quality"] = 1.
                with sqlite3.connect(root / "source.db") as conn:
                    conn.execute("UPDATE kv_store SET value=? WHERE key='3'", (json.dumps(records[3]),))
                build_assets({**spec, "version": "historical-winner"})
                evidence = pd.read_csv(root / "assets" / "historical-winner" / "rf_training_rows.csv",
                                       dtype={"record_id": str})
                self.assertEqual(evidence.algorithm.tolist(), ["bernoulli_nb"])
                self.assertEqual(evidence.CQ.tolist(), [1.])
                self.assertEqual(evidence.record_id.tolist(), ["3"])
                self.assertEqual(evidence.adaptation_status.tolist(), ["not_executable"])

    def test_same_version_rebuild_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); output_root = root / "assets"; output_root.mkdir()
            final = output_root / "same"
            final.mkdir()
            (final / "manifest.json").write_bytes(b"old incompatible manifest")
            (final / "all_data.pkl").write_bytes(b"old assets")
            (output_root / "CURRENT").write_bytes(b"previous-version\n")
            before = {p.name: p.read_bytes() for p in final.iterdir()}
            database = root / "database.db"
            with sqlite3.connect(database) as connection:
                connection.execute("CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)")
            metadata = root / "metadata.json"
            metadata.write_text('{"datasets": []}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                build_assets({"database": str(database), "metadata_cache": str(metadata),
                              "source_dir": str(root), "output_root": str(output_root), "version": "same"})
            self.assertEqual({p.name: p.read_bytes() for p in final.iterdir()}, before)
            self.assertEqual((output_root / "CURRENT").read_bytes(), b"previous-version\n")

    def test_failed_rebuild_does_not_replace_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_root = root / "assets"
            output_root.mkdir()
            (output_root / "CURRENT").write_text("previous-version\n", encoding="utf-8")
            with sqlite3.connect(root / "empty.db") as connection:
                connection.execute("CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)")
            (root / "metadata.json").write_text('{"datasets": []}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "No historical datasets"):
                build_assets({
                    "database": str(root / "empty.db"),
                    "metadata_cache": str(root / "metadata.json"),
                    "source_dir": str(root),
                    "output_root": str(output_root),
                })
            self.assertEqual(
                (output_root / "CURRENT").read_text(encoding="utf-8"),
                "previous-version\n",
            )


if __name__ == "__main__":
    unittest.main()
