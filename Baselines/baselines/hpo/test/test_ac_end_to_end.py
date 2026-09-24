import hashlib
import json
import pickle
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from baselines.hpo.ac_repro.build_kb import (
    _space_fingerprint, build_assets, validate_assets,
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
            self.assertEqual(set(manifest["sources"]), {
                "AutoSklearn", "ExploringOneMillion", "PMLB", "HPOBench",
                "TabRepo", "WhyBenchmark",
            })
            self.assertEqual(manifest["counts"]["source_records"]["PMLB"], 2)
            self.assertIn("SAINT", manifest["training_algorithms"])
            self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), before)
            self.assertEqual((output_root / "CURRENT").read_text().strip(), "fixture-v1")
            self.assertEqual(validate_assets(output_root)["version"], "fixture-v1")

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
