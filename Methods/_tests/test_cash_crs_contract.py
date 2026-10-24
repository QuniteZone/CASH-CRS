"""Small original-code parity fixtures and real shared-space CRS integration."""
import ast
import copy
import importlib
import importlib.util
import logging
import math
import os
import re
import sqlite3
import json
import tempfile
import time
import unittest
from array import array
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml

from baselines.core.historical_config import validate_configuration
from baselines.core.search_space import build_search_space
from baselines.core.types import ExperimentConfig, TrialValue


crs = importlib.import_module("baselines.hpo.CASH-CRS")
ROOT = Path(__file__).resolve().parents[2]
VIEWS = {"feature_nums": 3, "size": {"feature": "x, missing"},
         "shape": {"feature": "y"}}


def original_functions(relative_path, names, namespace):
    """Compile original functions without importing experiment side effects."""
    path = ROOT / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise AssertionError(f"Original oracle functions changed: {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def original_namespace():
    ns = {"math": math, "re": re, "logger": logging.getLogger(__name__),
          "_DMAX_CACHE": None}
    original_functions("Utils/data_utils.py", {"get_dataset_series"}, ns)
    path = ROOT / "Utils/algorithm_registry.py"
    spec = importlib.util.spec_from_file_location("_crs_original_registry", path)
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    ns["get_registry"] = registry.get_registry
    return original_functions("DATA/Storage/retrieval.py",
                              {"_safe_float", "compute_sim", "build_compatible_algos"}, ns)


def original_candidates(ns, similarities, records, algorithms, task, **limits):
    """Execute the original Phase 1/2 statements, including argpartition ties."""
    path = ROOT / "experiences/2.CRSHyperparameterOptimization/2_crs_recommend.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "process_one_test_dataset")
    body = next(node for node in function.body if isinstance(node, ast.Try)).body

    def assigns(node, name):
        return isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets)

    start = next(i for i, node in enumerate(body) if assigns(node, "compatible_algos"))
    end = next(i for i, node in enumerate(body) if isinstance(node, ast.For)
               and isinstance(node.iter, ast.Name) and node.iter.id == "phase2_candidates")
    scope = dict(ns, np=np, time=time, _log=lambda *args: None,
                 dataset_sim_list=similarities, records_by_ds=records,
                 algo_types_list=algorithms, task_type=task, **limits)
    exec(compile(ast.Module(body=body[start:end + 1], type_ignores=[]),
                 str(path), "exec"), scope)
    return scope["final_list"]


def rows(prefix, qualities, algorithms):
    return {"ids": [f"{prefix}-{i}" for i in range(len(qualities))],
            "config_qualities": array("f", qualities),
            "ranks": array("f", range(len(qualities))),
            "algos": array("b", algorithms)}


class OriginalRetrievalParityTests(unittest.TestCase):
    def setUp(self):
        self.original = original_namespace()

    def compare_sim(self, target, datasets, weights, **exclusions):
        self.original["_DMAX_CACHE"] = None
        self.original["load_config"] = lambda: {
            "meta_features": {"feature_views": VIEWS, "weights": weights}}
        expected = self.original["compute_sim"](target, datasets, **exclusions)
        actual = crs.compute_sim(target, datasets, VIEWS, weights, **exclusions)
        self.assertEqual([x[0] for x in actual], [x[0] for x in expected])
        for left, right in zip(actual, expected):
            self.assertAlmostEqual(left[1], right[1], places=14)
            self.assertEqual(left[2], right[2])
        return actual

    def test_signed_weights_missing_values_exclusions_and_stable_ties(self):
        datasets = {
            "target_1": {"x": 100, "y": 100},
            "target_2": {"x": 20, "y": 50},
            "alpha": {"x": None, "y": float("nan")},
            "beta": {},
            "gamma": {"x": 1, "missing": 3, "y": 2},
        }
        target = {"x": 2, "y": None}
        for weights in ([2.0, -3.0], [-1.0, -2.0], [0.0, 0.0], [0.4, 0.6]):
            for exclusions in ({}, {"excluded_names": {"target_1"}},
                               {"excluded_names": {"target_1"},
                                "excluded_series": {"target"}}):
                with self.subTest(weights=weights, exclusions=exclusions):
                    result = self.compare_sim(target, datasets, weights, **exclusions)
                    names = [item[0] for item in result]
                    self.assertLess(names.index("alpha"), names.index("beta"))
                    if all(w < 0 for w in weights):
                        self.assertTrue(all(item[1] < 0 for item in result))

    def test_zero_dmax_uses_one_and_excluded_outlier_still_scales_distance(self):
        result = self.compare_sim({"x": 1}, {"a": {}, "b": {}}, [1, 0])
        self.assertAlmostEqual(result[0][1], math.exp(-10))
        full = {"a": {"x": 1}, "b": {"x": 2}, "outlier": {"x": 100}}
        result = self.compare_sim({}, full, [1, 0], excluded_names={"outlier"})
        without = self.compare_sim({}, {k: v for k, v in full.items() if k != "outlier"}, [1, 0])
        self.assertGreater(result[0][1], without[0][1])

    def test_original_candidate_filters_limits_and_argpartition_ties(self):
        # 使用两套策略都支持的族做逐语句对齐；策略差异（ridge/elastic_net/
        # liblinear_svc）由下面的 core-first 资格测试单独覆盖。
        algorithms = ["gaussian_nb", "xgboost", "decision_tree", "unknown"]
        records = {
            "a": rows("a", [0, -1, 9, 8, 0.8, 0.8, 0.8, 0.4],
                      [0, 0, 1, 3, 2, 2, 2, 2]),
            "b": rows("b", [0.9, 0.8, 0.8], [2, 2, 0]),
            "negative": rows("negative", [-2, 0], [2, 2]),
            "incompatible": rows("incompatible", [20], [3]),
            "outside": rows("outside", [100], [2]),
        }
        similarities = [(name, sim, {}) for name, sim in
                        [("a", 1), ("missing", .95), ("b", .01),
                         ("negative", .005), ("incompatible", .003), ("outside", .001)]]
        for task in ("classification", "regression"):
            for n_push in (1, 2, 3, 10):
                for top_k_config in (1, 3, 25):
                    with self.subTest(task=task, n_push=n_push, top_k_config=top_k_config):
                        limits = dict(top_k_sim=5, top_k_config=top_k_config, n_push=n_push)
                        expected = original_candidates(self.original, similarities, records,
                                                       algorithms, task, **limits)
                        actual = crs.select_candidates(similarities, records, algorithms, task, **limits)
                        self.assertEqual(actual, expected)
                        self.assertTrue(all(item[0] > 0 for item in actual))
                        self.assertFalse(any(item[2] == "outside" for item in actual))
                        for name in records:
                            self.assertLessEqual(sum(item[2] == name for item in actual), n_push)

    def test_core_first_eligibility_extends_to_ridge_elastic_net_and_raw_liblinear(self):
        # 原注册表缺少这三个名字；现在资格由 core 的真实实现决定。
        algorithms = ["ridge", "elastic_net", "liblinear_svc", "SAINT", "unknown"]
        records = {"a": rows("a", [0.9] * 5, [0, 1, 2, 3, 4])}
        similarities = [("a", 1.0, {})]
        expected = {
            "classification": {"ridge", "liblinear_svc"},
            "regression": {"ridge", "elastic_net", "liblinear_svc"},
        }
        for task, wanted in expected.items():
            with self.subTest(task=task):
                actual = crs.select_candidates(similarities, records, algorithms, task,
                                               top_k_sim=1, top_k_config=10, n_push=10)
                self.assertEqual({algorithms[item[4]] for item in actual}, wanted)


class CASHCRSIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cs = build_search_space(seed=0, task_type="classification")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cash crs # ")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.db = self.directory / "tiny # knowledge.sqlite"
        self.config_path = self.directory / "retrieval.yaml"
        # rank 2 cannot adapt; rank 4 must backfill it so top_k_config=3 is filled.
        self.entries = [
            ("first", "alpha", .9, "gaussian_nb", {"var_smoothing": 1e-9}),
            ("skip", "beta", .8, "libsvm_svc", {"C": 0.0}),
            ("third", "gamma", .7, "decision_tree", {"max_depth_factor": 1.5}),
            ("reserve", "delta", .6, "gaussian_nb", {"var_smoothing": 1e-8}),
            ("self", "target_1", 1.0, "gaussian_nb", {}),
            ("sibling", "target_2", .99, "gaussian_nb", {}),
        ]
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
            for i, (key, dataset, quality, algorithm, params) in enumerate(self.entries):
                record = {"Dataset_Meta_Info": {"Name": dataset,
                          "Meta_Features": {"Explicit": {"x": i, "y": i % 2}}},
                          "Performance_Outcomes": {"Config_Quality": quality, "Rank_Score": i},
                          "Algorithm_Configuration": {"Algorithm": algorithm, "Hyperparameters": params},
                          "Source": ""}
                connection.execute("INSERT INTO kv_store VALUES (?, ?)", (key, json.dumps(record)))
        self.config = {"paths": {"sqlite_db": "${CRS_CONTRACT_DB}"},
                       "meta_features": {"feature_views": VIEWS, "weights": [.6, .4]},
                       "feature_selection": {"enabled": False}}
        self.env = patch.dict(os.environ, {"CRS_CONTRACT_DB": str(self.db)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.history = Mock()

    def optimizer(self, **kwargs):
        self.config_path.write_text(yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8")
        return crs.CASHCRS(
            history=self.history, cs=self.cs,
            exp_config=ExperimentConfig(dataset="target_1.csv", task_type="classification", random_state=17),
            config_path=self.config_path, index_path=False,
            target_features={"x": 8, "y": 3},
            raw_training_data=(np.zeros((4, 10)), np.array([0, 1, 0, 1])), **kwargs)

    def test_real_adaptation_backfills_skips_and_tell_cannot_reorder(self):
        optimizer = self.optimizer(top_k_config=3)
        self.assertFalse(optimizer._initialized)
        first = optimizer.ask()
        self.assertEqual(first.seed, 17)
        self.assertEqual(first.config["__choice__"], "gaussian_nb")
        validate_configuration(first.config)
        recommendations = copy.deepcopy(optimizer.recommendation)
        diagnostics = copy.deepcopy(optimizer.diagnostics)
        # 适配失败的第 2 名不进入推荐列表；第 4 名回填，队列仍填满 3 个。
        self.assertEqual([r["config_id"] for r in recommendations["recommended_configs"]],
                         ["first", "third", "reserve"])
        self.assertEqual([r["rank"] for r in recommendations["recommended_configs"]], [1, 3, 4])
        for cost, save in ((-100, True), (float("inf"), False)):
            optimizer.tell(first, TrialValue(cost=cost), save=save)
        third = optimizer.ask()
        validate_configuration(third.config)
        self.assertEqual(third.config["__choice__"], "decision_tree")
        self.assertEqual(third.config["decision_tree__max_depth"], 15)
        optimizer.tell(third, TrialValue(cost=0.0))
        reserve = optimizer.ask()
        validate_configuration(reserve.config)
        self.assertEqual(reserve.config["__choice__"], "gaussian_nb")
        optimizer.tell(reserve, TrialValue(cost=0.0))
        with self.assertRaises(StopIteration):
            optimizer.ask()
        self.assertEqual(optimizer.recommendation, recommendations)
        self.assertEqual(optimizer.diagnostics, diagnostics)
        audit = diagnostics["adaptations"]
        self.assertEqual([(a["original_rank"], a["status"]) for a in audit],
                         [(1, "queued"), (2, "skipped"), (3, "queued"), (4, "queued")])
        self.assertEqual([a["queue_index"] for a in audit if a["status"] == "queued"], [0, 1, 2])
        self.assertEqual((diagnostics["ranked_count"], diagnostics["examined_count"],
                          diagnostics["queued_count"], diagnostics["skipped_count"],
                          diagnostics["unexamined_count"]), (4, 4, 3, 1, 0))
        self.assertEqual(diagnostics["skip_reasons"], {"adaptation_failed": 1})
        self.assertTrue(diagnostics["queue_filled"])
        self.assertEqual(diagnostics["queue_target"], 3)
        self.assertEqual(recommendations["selected_configs_count"], 3)
        self.assertEqual(recommendations["candidate_pool_count"], 4)
        self.assertEqual(diagnostics["index_source"], "sqlite_scan")
        self.assertEqual(diagnostics["total_kb_records"], 6)
        self.assertFalse(diagnostics["fair_isolation_claim"])
        self.assertEqual(recommendations["baseline_configs_added"], 0)
        self.assertEqual(self.history.mock_calls, [])

    def test_original_defaults_and_exact_and_series_exclusions(self):
        optimizer = self.optimizer()
        optimizer.ask()
        rec = optimizer.recommendation
        self.assertEqual((rec["top_k_sim"], rec["top_k_configs"], rec["n_push"]), (30, 25, 2))
        self.assertEqual(optimizer.diagnostics["excluded_names"], ["target_1"])
        self.assertEqual(optimizer.diagnostics["excluded_series"], ["target"])
        self.assertEqual({r["name"] for r in rec["selected_datasets"]}, {"alpha", "beta", "gamma", "delta"})
        optimizer = self.optimizer(leave_one_out=False)
        optimizer.ask()
        names = {r["name"] for r in optimizer.recommendation["selected_datasets"]}
        self.assertIn("target_2", names)
        self.assertNotIn("target_1", names)

    def test_feature_selection_defaults_true_and_uses_top_level_kept_features(self):
        cases = [(None, ["x", "absent"], {"x": 8, "absent": 0}),
                 ({}, ["y"], {"y": 3}),
                 ({"enabled": True, "kept_features": ["y"]}, ["x"], {"x": 8}),
                 ({"enabled": True}, [], {}),
                 (None, None, {}),
                 ({"enabled": False}, [], {"x": 8, "y": 3})]
        for selection, kept, expected in cases:
            with self.subTest(selection=selection, kept=kept):
                self.config.pop("feature_selection", None)
                self.config.pop("kept_features", None)
                if selection is not None:
                    self.config["feature_selection"] = selection
                if kept is not None:
                    self.config["kept_features"] = kept
                optimizer = self.optimizer()
                # Spy only on arguments; the real similarity and adaptation still run.
                with patch.object(crs, "compute_sim", wraps=crs.compute_sim) as similarity:
                    optimizer.ask()
                self.assertEqual(similarity.call_args.args[0], expected)

    def test_constructor_overrides_yaml_limits_and_leave_one_out(self):
        self.config["retrieval"] = {"top_k_sim": 1, "top_k_config": 1, "n_push": 1,
                                    "leave_one_out": False}
        yaml_optimizer = self.optimizer()
        yaml_optimizer._ensure_ready()
        self.assertEqual(yaml_optimizer.recommendation["top_k_sim"], 1)
        self.assertEqual(yaml_optimizer.diagnostics["excluded_series"], [])
        optimizer = self.optimizer(top_k_sim=30, top_k_config=3, n_push=2, leave_one_out=True)
        optimizer.ask()
        self.assertEqual((optimizer.recommendation["top_k_sim"],
                          optimizer.recommendation["top_k_configs"],
                          optimizer.recommendation["n_push"]), (30, 3, 2))
        self.assertEqual(optimizer.diagnostics["excluded_series"], ["target"])

    def test_factory_aliases_and_runner_output(self):
        import pandas as pd
        from baselines.hpo import load_hpo_method
        from baselines.evaluation.runner import run_experiment

        self.optimizer()  # Write the temporary YAML fixture.
        options = dict(config_path=self.config_path, index_path=False,
                       target_features={"x": 8, "y": 3}, top_k_config=1)
        for alias in ("CASH-CRS", "cash_crs", "cashcrs"):
            exp = ExperimentConfig(dataset="target_1", task_type="classification",
                                   hpo_method=alias, random_state=17)
            optimizer = load_hpo_method(alias, history=self.history, cs=self.cs,
                                        exp_config=exp, cash_crs_options=options)
            self.assertIsInstance(optimizer, crs.CASHCRS)
            self.assertEqual(optimizer.ask().config["__choice__"], "gaussian_nb")
            with self.assertRaises(StopIteration):
                optimizer.ask()

        csv = self.config_path.parent / "target_1.csv"
        pd.DataFrame({"x": np.arange(100), "target": np.tile([0, 1], 50)}).to_csv(csv, index=False)
        exp = ExperimentConfig(dataset="target_1", csv_path=str(csv),
                               task_type="classification", hpo_method="CASH-CRS",
                               random_state=17, max_iterations=5, metric="accuracy")
        output = run_experiment(exp, output_dir=str(self.config_path.parent / "results"),
                                cash_crs_options=options)
        history = pd.read_csv(output)
        self.assertEqual(len(history), 1)
        final = pd.read_csv(output.removesuffix(".csv.gz") + ".final.csv.gz")
        self.assertEqual(len(final), 1)
        self.assertEqual(final.iloc[0]["status"], "SUCCESS")
        self.assertEqual(final.iloc[0]["split"], "test")
        audit = json.loads(Path(output.removesuffix(".csv.gz") + ".recommendation.json").read_text())
        self.assertEqual(audit["recommendation"]["recommended_configs"][0]["config_id"], "first")
        self.assertEqual(audit["diagnostics"]["queued_count"], 1)

    def test_recursive_environment_substitution_and_unresolved_placeholder(self):
        with patch.dict(os.environ, {"CRS_CONTRACT_VALUE": "fixture"}, clear=True):
            value = {"path": "prefix/${CRS_CONTRACT_VALUE}",
                     "nested": [{"value": "${CRS_CONTRACT_VALUE}"}, "${CRS_CONTRACT_MISSING}", 3, False]}
            self.assertEqual(crs._resolve_env_vars(value),
                             {"path": "prefix/fixture",
                              "nested": [{"value": "fixture"}, "${CRS_CONTRACT_MISSING}", 3, False]})


def _write_queue_db(path, entries):
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
        for i, (key, dataset, quality, algorithm, params) in enumerate(entries):
            record = {
                "Dataset_Meta_Info": {"Name": dataset,
                                      "Meta_Features": {"Explicit": {"x": i, "y": i % 2}}},
                "Performance_Outcomes": {"Config_Quality": quality, "Rank_Score": i},
                "Algorithm_Configuration": {"Algorithm": algorithm,
                                            "Hyperparameters": params},
                "Source": "",
            }
            connection.execute("INSERT INTO kv_store VALUES (?, ?)",
                               (key, json.dumps(record)))


def _queue_optimizer(tmp_path, entries, *, task_type="classification", **kwargs):
    db_path = tmp_path / "queue.sqlite"
    _write_queue_db(db_path, entries)
    config_path = tmp_path / "retrieval.yaml"
    config_path.write_text(yaml.safe_dump({
        "paths": {"sqlite_db": str(db_path)},
        "meta_features": {"feature_views": VIEWS, "weights": [0.6, 0.4]},
        "feature_selection": {"enabled": False},
    }, sort_keys=False), encoding="utf-8")
    target = (np.array([0, 1, 0, 1]) if task_type == "classification"
              else np.arange(4.0))
    options = dict(
        history=Mock(), cs=build_search_space(seed=0, task_type=task_type),
        exp_config=ExperimentConfig(dataset="target_1.csv", task_type=task_type,
                                    random_state=17),
        config_path=config_path, index_path=False,
        target_features={"x": 8, "y": 3},
        raw_training_data=(np.zeros((4, 10)), target),
    )
    options.update(kwargs)
    return crs.CASHCRS(**options)


def test_regression_prefilters_classification_only_aliases():
    algorithms = ["RandomForestClassifier", "RandomForestRegressor", "SVC", "SVR",
                  "xgboost", "GaussianNB"]
    regression = {algorithms[i] for i in
                  crs._compatible_algos(algorithms, "regression")}
    assert regression == {"RandomForestRegressor", "SVR", "xgboost"}
    classification = {algorithms[i] for i in
                      crs._compatible_algos(algorithms, "classification")}
    assert classification == {"RandomForestClassifier", "SVC", "xgboost", "GaussianNB"}


def test_build_candidate_pool_keeps_records_for_backfill():
    algorithms = ["xgboost"]
    records = {"a": rows("a", [.9, .8, .7, .6, .5], [0, 0, 0, 0, 0])}
    pool = crs.build_candidate_pool(
        [("a", 1.0, {})], records, algorithms, "classification",
        top_k_sim=1, per_source_limit=3)
    assert [item[1] for item in pool] == ["a-0", "a-1", "a-2"]


def test_algorithm_cap_counts_canonical_family_and_backfills(tmp_path):
    entries = [
        ("x1", "alpha", .9, "XGBoost", {}),
        ("x2", "beta", .8, "XGBClassifier", {}),
        ("x3", "gamma", .7, "xgboost", {}),
        ("rf", "delta", .6, "RandomForestClassifier", {}),
        ("dt", "epsilon", .5, "DecisionTreeClassifier", {}),
        ("self", "target_1", 1.0, "XGBoost", {}),
        ("sib", "target_2", .99, "XGBoost", {}),
    ]
    optimizer = _queue_optimizer(
        tmp_path, entries, top_k_sim=10, top_k_config=3,
        n_push=10, algorithm_n_push=1)
    optimizer.ask()
    assert [c["__choice__"] for c in optimizer._queue] == [
        "xgboost", "random_forest", "decision_tree"]
    diagnostics = optimizer.diagnostics
    assert (diagnostics["ranked_count"], diagnostics["examined_count"],
            diagnostics["queued_count"], diagnostics["skipped_count"],
            diagnostics["unexamined_count"]) == (5, 5, 3, 2, 0)
    assert diagnostics["skip_reasons"] == {"algorithm_cap": 2}
    assert diagnostics["algorithm_counts"] == {
        "xgboost": 1, "random_forest": 1, "decision_tree": 1}
    assert diagnostics["queue_filled"] is True


def test_queue_stops_at_target_and_reports_unexamined(tmp_path):
    entries = [
        ("a", "alpha", .9, "XGBoost", {}),
        ("b", "beta", .8, "RandomForestClassifier", {}),
        ("c", "gamma", .7, "DecisionTreeClassifier", {}),
        ("d", "delta", .6, "ExtraTreesClassifier", {}),
        ("e", "epsilon", .5, "GradientBoostingClassifier", {}),
        ("self", "target_1", 1.0, "XGBoost", {}),
        ("sib", "target_2", .99, "XGBoost", {}),
    ]
    optimizer = _queue_optimizer(
        tmp_path, entries, top_k_sim=10, top_k_config=2,
        n_push=10, algorithm_n_push=None)
    optimizer.ask()
    diagnostics = optimizer.diagnostics
    assert diagnostics["ranked_count"] == 2
    assert diagnostics["candidate_pool_count"] == 5
    assert diagnostics["examined_count"] == 2
    assert diagnostics["queued_count"] == 2
    assert diagnostics["skipped_count"] == 0
    assert diagnostics["unexamined_count"] == 3
    assert optimizer.recommendation["selected_configs_count"] == 2
    assert optimizer.recommendation["candidate_pool_count"] == 5


def test_regression_queue_does_not_spend_slots_on_classifier_alias(tmp_path):
    entries = [
        ("c1", "alpha", .9, "XGBClassifier", {}),
        ("r1", "beta", .8, "XGBRegressor", {}),
        ("r2", "gamma", .7, "RandomForestRegressor", {}),
        ("self", "target_1", 1.0, "RandomForestRegressor", {}),
        ("sib", "target_2", .99, "RandomForestRegressor", {}),
    ]
    optimizer = _queue_optimizer(
        tmp_path, entries, task_type="regression", top_k_sim=10,
        top_k_config=2, n_push=10, algorithm_n_push=None)
    optimizer.ask()
    assert [c["__choice__"] for c in optimizer._queue] == ["xgboost", "random_forest"]
    diagnostics = optimizer.diagnostics
    assert diagnostics["ranked_count"] == 2
    assert diagnostics["skip_reasons"] == {}


if __name__ == "__main__":
    unittest.main()
