import unittest
from unittest.mock import patch

import numpy as np
from ConfigSpace import ConfigurationSpace, Constant, CategoricalHyperparameter

from baselines.core.models import get_all_model_names
from baselines.core.search_space import _build_model_subspace
from baselines.hpo.ac_repro.transfer import (
    ADAPTER_VERSION, _space, adapt_configuration, adaptation_status, canonical_algorithm,
)


class ACTransferTests(unittest.TestCase):
    def test_complete_legal_configuration_skips_deactivation(self):
        from baselines.core.search_space import build_search_space
        from baselines.hpo.ac import _legal_configuration
        cs = build_search_space(seed=0, task_type='classification')
        expected = _legal_configuration(cs, {'__choice__': 'random_forest'})
        with patch('baselines.hpo.ac.deactivate_inactive_hyperparameters',
                   side_effect=AssertionError('complete configurations need no deactivation')):
            actual = _legal_configuration(cs, dict(expected))
        self.assertEqual(dict(actual), dict(expected))
        with self.assertRaises(ValueError):
            _legal_configuration(cs, {**dict(expected), 'unknown_parameter': 1})

    def test_aliases_are_genuine_target_names(self):
        self.assertEqual(canonical_algorithm("rf", "HPOBench"), "random_forest")
        self.assertEqual(canonical_algorithm("lr", "HPOBench"), "sgd")
        self.assertEqual(canonical_algorithm("nn", "HPOBench"), "mlp")
        self.assertEqual(canonical_algorithm("xgb", "HPOBench"), "xgboost")
        self.assertEqual(canonical_algorithm("svm", "HPOBench"), "libsvm_svc")
        self.assertEqual(canonical_algorithm("GradientBoostingClassifier"), "gradient_boosting")
        self.assertEqual(canonical_algorithm("SAINT"), "SAINT")
        self.assertEqual(canonical_algorithm("TabPFN"), "TabPFN")

    def test_defaults_and_ignored_fields_are_explicit(self):
        config, notes = adapt_configuration(
            "gaussian_nb", {"seed": 7, "framework": "sklearn", "var_smoothing": 1e-9}
        )
        self.assertEqual(config["var_smoothing"], 1e-9)
        self.assertTrue(any("ignored non-model field seed" in n for n in notes))

    def test_boolean_zero_constant_and_string_values(self):
        config, notes = adapt_configuration(
            "rf", {"bootstrap": "False", "min_samples_leaf": "2", "random_state": 1}, "HPOBench"
        )
        self.assertEqual(config["bootstrap"], "False")
        self.assertEqual(config["min_samples_leaf"], 2)
        self.assertTrue(any("ignored non-model field random_state" in n for n in notes))

    def test_integral_floats_are_normalized_only_for_integer_parameters(self):
        for raw in (13.0, '13.0', np.float64(13.0)):
            with self.subTest(raw=raw):
                config, notes = adapt_configuration(
                    'rf', {'max_depth': raw, 'min_samples_leaf': 3.0,
                           'n_estimators': 18.0, 'max_features': 0.5},
                    'HPOBench', n_features=100, task_type='classification',
                )
                self.assertIsNotNone(config, notes)
                for key, expected in (('max_depth', 13), ('min_samples_leaf', 3),
                                      ('n_estimators', 18)):
                    self.assertEqual(config[key], expected)
                    self.assertIsInstance(config[key], int)
                self.assertAlmostEqual(config['max_features'], 0.1)
        for raw in (13.5, 51.0, float('nan'), float('inf')):
            with self.subTest(invalid=raw):
                config, notes = adapt_configuration(
                    'random_forest', {'max_depth': raw}, task_type='classification',
                )
                self.assertIsNone(config)
                self.assertTrue(any('outside target limits' in n for n in notes), notes)
        config, notes = adapt_configuration(
            'random_forest', {'max_features': 1.0}, task_type='classification',
        )
        self.assertIsNotNone(config, notes)
        self.assertEqual(config['max_features'], 1.0)
        self.assertFalse(any('integer max_features' in n for n in notes))

    def test_tree_counts_and_catboost_depth_are_preserved(self):
        forest, _ = adapt_configuration('RandomForestClassifier', {'n_estimators': 150})
        self.assertEqual(forest['n_estimators'], 150)
        catboost, _ = adapt_configuration('CatBoost', {'depth': 6}, 'TabRepo')
        self.assertEqual(catboost['depth'], 6)

    def test_limits_are_not_clipped(self):
        config, notes = adapt_configuration("libsvm_svc", {"C": 0.0})
        self.assertIsNone(config)
        self.assertTrue(any("outside target limits" in n for n in notes))

    def test_special_adaptations_and_conditional_validity(self):
        config, notes = adapt_configuration(
            "lda", {"shrinkage": 0.25, "tol": 1e-3}
        )
        self.assertEqual(config["shrinkage"], "manual")
        self.assertEqual(config["shrinkage_factor"], 0.25)
        mlp, _ = adapt_configuration(
            "MLPClassifier", {"hidden_layer_sizes": [32, 32], "early_stopping": True}
        )
        self.assertEqual(mlp["hidden_layer_depth"], 2)
        self.assertEqual(mlp["early_stopping"], "valid")
        svm, _ = adapt_configuration("SVC", {"kernel": "rbf", "degree": 4})
        self.assertNotIn("degree", svm)

    def test_native_values_activate_new_modes(self):
        cases = [
            ('DecisionTreeClassifier', {'max_depth': 20}, {'max_depth_mode': 'value', 'max_depth': 20}),
            ('RandomForest', {'max_depth': 13, 'max_leaf_nodes': 43008, 'max_features': 'sqrt'},
             {'max_depth_mode': 'value', 'max_depth': 13, 'max_leaf_nodes_mode': 'value',
              'max_leaf_nodes': 43008, 'max_features_mode': 'sqrt'}),
            ('SVC', {'gamma': 'scale'}, {'gamma_mode': 'scale'}),
            ('SVC', {'gamma': 50.0}, {'gamma_mode': 'value', 'gamma': 50.0}),
            ('MLPClassifier', {'batch_size': 16}, {'batch_size_mode': 'value', 'batch_size': 16}),
            ('RandomForest', {'max_features': None}, {'max_features_mode': 'None'}),
        ]
        for algorithm, params, expected in cases:
            with self.subTest(algorithm=algorithm, params=params):
                config, notes = adapt_configuration(algorithm, params)
                self.assertIsNotNone(config, notes)
                for key, value in expected.items():
                    self.assertEqual(config[key], value)

    def test_legacy_factor_and_hpobench_exponent(self):
        config, notes = adapt_configuration('decision_tree', {'max_depth_factor': 1.5}, n_features=10)
        self.assertIsNotNone(config, notes)
        self.assertEqual(config['max_depth'], 15)
        forest, notes = adapt_configuration('rf', {'max_features': 0.5}, 'HPOBench', n_features=100)
        self.assertIsNotNone(forest, notes)
        self.assertAlmostEqual(forest['max_features'], 0.1)
        self.assertEqual(forest['max_features_mode'], 'fraction')
        config, _ = adapt_configuration('decision_tree', {'max_depth_factor': 1.5})
        self.assertIsNone(config)

    def test_unrepresentable_special_value_does_not_guess(self):
        config, notes = adapt_configuration("MLP", {"hidden_layer_sizes": [16, 32]})
        self.assertIsNone(config)
        self.assertTrue(any("non-uniform" in n for n in notes))

    def test_adapter_version_and_source_scoped_aliases(self):
        self.assertEqual(ADAPTER_VERSION, '3')
        self.assertEqual(canonical_algorithm("LogisticRegression"), "linear_model")
        for source in ("", "TabRepo", "unknown"):
            with self.subTest(source=source):
                self.assertEqual(canonical_algorithm("lr", source), "lr")
                config, _ = adapt_configuration("lr", {}, source)
                self.assertIsNone(config)
        for source in ("HPOBench", "hpo_bench", "HPO-Bench"):
            self.assertEqual(canonical_algorithm("lr", source), "sgd")
            self.assertEqual(canonical_algorithm("LogisticRegression", source), "linear_model")
        for algorithm in ("SAINT", "TabPFN", "FTTransformer", "ResNet", "TabNet"):
            with self.subTest(algorithm=algorithm):
                self.assertEqual(canonical_algorithm(algorithm), algorithm)
                config, _ = adapt_configuration(algorithm, {})
                self.assertIsNone(config)

    def test_task_support_and_shared_subspaces(self):
        for task in (None, "classification", "regression"):
            for algorithm in get_all_model_names(task):
                with self.subTest(task=task, algorithm=algorithm):
                    space = _space(algorithm, task)
                    shared = _build_model_subspace(algorithm, task)
                    self.assertIs(space, _space(algorithm, task))
                    self.assertEqual(space.get_hyperparameters(), shared.get_hyperparameters())
                    self.assertEqual(space.get_conditions(), shared.get_conditions())
                    self.assertEqual(space.get_forbiddens(), shared.get_forbiddens())
        self.assertIsNot(_space("sgd", "classification"), _space("sgd", "regression"))
        for algorithm, task in (("gaussian_nb", "regression"), ("lda", "regression"),
                                ("elastic_net", "classification"), ("sgd", "invalid")):
            with self.subTest(algorithm=algorithm, task=task):
                config, notes = adapt_configuration(algorithm, {}, task_type=task)
                self.assertIsNone(config)
                self.assertTrue(any("no target subspace" in n for n in notes))
        config, notes = adapt_configuration("LogisticRegression", {"C": 2.0}, task_type="classification")
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["C"], 2.0)
        config, notes = adapt_configuration("linear_model", {}, task_type="regression")
        self.assertEqual(config, {"fit_intercept": "True"})
        config, notes = adapt_configuration("sgd", {}, task_type="regression")
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["loss"], "squared_error")
        config, _ = adapt_configuration("random_forest", {"criterion": "gini"}, task_type="regression")
        self.assertIsNone(config)

    def test_explicit_source_estimator_task_is_preserved(self):
        pairs = [
            ('RandomForestClassifier', 'RandomForestRegressor'),
            ('ExtraTreesClassifier', 'ExtraTreesRegressor'),
            ('DecisionTreeClassifier', 'DecisionTreeRegressor'),
            ('AdaBoostClassifier', 'AdaBoostRegressor'),
            ('GradientBoostingClassifier', 'GradientBoostingRegressor'),
            ('HistGradientBoostingClassifier', 'HistGradientBoostingRegressor'),
            ('KNeighborsClassifier', 'KNeighborsRegressor'),
            ('MLPClassifier', 'MLPRegressor'),
            ('XGBClassifier', 'XGBRegressor'),
            ('LGBMClassifier', 'LGBMRegressor'),
            ('CatBoostClassifier', 'CatBoostRegressor'),
            ('SVC', 'SVR'),
            ('SGDClassifier', 'SGDRegressor'),
            ('PassiveAggressiveClassifier', 'PassiveAggressiveRegressor'),
        ]
        for classifier, regressor in pairs:
            for algorithm, task, other in (
                (classifier, 'classification', 'regression'),
                (regressor, 'regression', 'classification'),
            ):
                with self.subTest(algorithm=algorithm):
                    config, notes = adapt_configuration(algorithm, {}, task_type=other)
                    self.assertIsNone(config)
                    self.assertTrue(any('source task mismatch' in n for n in notes), notes)
                    config, notes = adapt_configuration(algorithm, {}, task_type=task)
                    self.assertIsNotNone(config, notes)
                    config, notes = adapt_configuration(algorithm, {})
                    self.assertIsNotNone(config, notes)
        for algorithm in ('LogisticRegression', 'LinearSVC'):
            config, notes = adapt_configuration(algorithm, {}, task_type='regression')
            self.assertIsNone(config)
            self.assertTrue(any('source task mismatch' in n for n in notes), notes)
            config, notes = adapt_configuration(algorithm, {}, task_type='classification')
            self.assertIsNotNone(config, notes)

    def test_generic_source_names_remain_task_neutral(self):
        for algorithm, source in (
            ('random_forest', ''), ('RandomForest', ''), ('rf', 'HPOBench'),
            ('libsvm_svc', ''), ('SVM', ''), ('svm', 'HPOBench'),
            ('linear_model', ''), ('LinearModel', ''), ('lr', 'HPOBench'),
        ):
            for task in (None, 'classification', 'regression'):
                with self.subTest(algorithm=algorithm, source=source, task=task):
                    config, notes = adapt_configuration(algorithm, {}, source, task_type=task)
                    self.assertIsNotNone(config, notes)

    def test_boolean_normalization_uses_target_type(self):
        for raw, expected in ((0, "False"), (1, "True"), ("0", "False"),
                              ("1", "True"), ("false", "False"), (np.bool_(True), "True")):
            with self.subTest(raw=raw):
                config, notes = adapt_configuration("random_forest", {"bootstrap": raw, "min_samples_leaf": 1})
                self.assertIsNotNone(config, notes)
                self.assertEqual(config["bootstrap"], expected)
                self.assertEqual(config["min_samples_leaf"], 1)
                self.assertNotIsInstance(config["min_samples_leaf"], (bool, np.bool_))
        for algorithm, params, expected in (
            ("sgd", {"fit_intercept": 1}, {"fit_intercept": "True"}),
            ("mlp", {"shuffle": True}, {"shuffle": "True"}),
            ("liblinear_svc", {"dual": "true"}, {"dual": "True"}),
            ("lightgbm", {"reg_alpha": 0, "reg_lambda": 1, "extra_trees": 0},
             {"reg_alpha": 0, "reg_lambda": 1, "extra_trees": "False"}),
        ):
            with self.subTest(algorithm=algorithm):
                config, notes = adapt_configuration(algorithm, params, task_type="regression")
                self.assertIsNotNone(config, notes)
                for key, value in expected.items():
                    self.assertEqual(config[key], value)
                    if not isinstance(value, str):
                        self.assertNotIsInstance(config[key], (bool, np.bool_))
        config, notes = adapt_configuration("sgd", {"fit_intercept": False})
        self.assertIsNone(config)
        self.assertTrue(any("outside target limits" in n for n in notes))
        # Exercise native bool HPs as well as the real spaces' string constants.
        space = ConfigurationSpace()
        space.add_hyperparameters([
            CategoricalHyperparameter("fixed", [True]),
            CategoricalHyperparameter("toggle", [True, False]),
            Constant("count", 1),
        ])
        with patch("baselines.hpo.ac_repro.transfer._space", return_value=space):
            config, notes = adapt_configuration("custom", {"fixed": "1", "toggle": "0", "count": "1"})
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["fixed"], True)
        self.assertEqual(config["toggle"], False)
        self.assertNotIsInstance(config["count"], (bool, np.bool_))

    def test_loss_renames_respect_task(self):
        for task in (None, "classification"):
            config, notes = adapt_configuration("sgd", {"loss": "log"}, task_type=task)
            self.assertIsNotNone(config, notes)
            self.assertEqual(config["loss"], "log_loss")
        config, notes = adapt_configuration("gradient_boosting", {"loss": "deviance"}, task_type="classification")
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["loss"], "log_loss")
        for algorithm, loss, task in (("sgd", "log", "regression"),
                                      ("gradient_boosting", "deviance", "regression"),
                                      ("gradient_boosting", "deviance", None)):
            with self.subTest(algorithm=algorithm, task=task):
                config, _ = adapt_configuration(algorithm, {"loss": loss}, task_type=task)
                self.assertIsNone(config)

    def test_extended_kb_boundary_adaptations(self):
        config, notes = adapt_configuration(
            "AdaBoostClassifier", {"algorithm": "SAMME.R"}, task_type="classification")
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["algorithm"], "SAMME")
        self.assertEqual(adaptation_status(notes), "projected")

        config, notes = adapt_configuration(
            "libsvm_svc", {"max_iter": -1}, task_type="classification")
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["max_iter"], 10000)
        self.assertEqual(adaptation_status(notes), "projected")

        # factor * n_features = 2000 > 共享空间 max_depth=50 → 投影为无限制
        config, notes = adapt_configuration(
            "decision_tree", {"max_depth_factor": 2.0}, n_features=1000,
            task_type="classification")
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["max_depth_mode"], "None")
        self.assertNotIn("max_depth", config)
        self.assertEqual(adaptation_status(notes), "projected")

        # 显式 max_depth 优先于 factor（与 models.py 一致）
        config, notes = adapt_configuration(
            "decision_tree", {"max_depth_factor": 2.0, "max_depth": 50},
            n_features=1000, task_type="classification")
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["max_depth_mode"], "value")
        self.assertEqual(config["max_depth"], 50)

    def test_tabrepo_penalty_is_source_scoped(self):
        for penalty in ("L1", "L2"):
            for source in ("TabRepo", "", "HPOBench"):
                with self.subTest(penalty=penalty, source=source):
                    config, notes = adapt_configuration(
                        "LogisticRegression", {"penalty": penalty, "solver": "saga"},
                        source, task_type="classification",
                    )
                    if source == "TabRepo":
                        self.assertIsNotNone(config, notes)
                        self.assertEqual(config["penalty"], penalty.lower())
                    else:
                        self.assertIsNone(config)

    def test_synonyms_and_conflicts_are_order_independent(self):
        cases = [
            ("lightgbm", {"feature_fraction": 0.7, "colsample_bytree": 0.8}),
            ("lightgbm", {"min_data_in_leaf": 10, "min_child_samples": 20}),
            ("xgboost", {"eta": 0.1, "learning_rate": 0.2}),
            ("mlp", {"module__activation": "tanh", "activation": "relu"}),
            ("mlp", {"optimizer__weight_decay": 0.01, "alpha": 0.02}),
            ("mlp", {"hidden_layer_sizes": [32, 32], "hidden_layer_depth": 3}),
            ("lda", {"shrinkage": 0.25, "shrinkage_factor": 0.5}),
            ("random_forest", {"max_features": "sqrt", "max_features_mode": "log2"}),
            ("random_forest", {"bootstrap": False, "random_forest__bootstrap": True}),
        ]
        for algorithm, params in cases:
            for ordered in (params, dict(reversed(list(params.items())))):
                with self.subTest(algorithm=algorithm, params=ordered):
                    config, notes = adapt_configuration(algorithm, ordered, n_features=10)
                    self.assertIsNone(config)
                    self.assertTrue(any("conflicting values" in n for n in notes), notes)
        # 显式 max_depth 优先于 max_depth_factor（与 models.py 的预处理一致），
        # 因此这是一次合法投影而不是冲突。
        params = {"max_depth_factor": 1.5, "max_depth": 20}
        for ordered in (params, dict(reversed(list(params.items())))):
            config, notes = adapt_configuration("decision_tree", ordered, n_features=10)
            self.assertIsNotNone(config, notes)
            self.assertEqual(config["max_depth"], 20)
        params = {"feature_fraction": "0.7", "colsample_bytree": 0.7,
                  "min_data_in_leaf": "12", "min_child_samples": 12}
        config, notes = adapt_configuration("lightgbm", params)
        self.assertIsNotNone(config, notes)
        self.assertAlmostEqual(config["colsample_bytree"], 0.7)
        self.assertEqual(config["min_child_samples"], 12)
        self.assertNotIn("feature_fraction", config)
        self.assertNotIn("min_data_in_leaf", config)
        config, notes = adapt_configuration("random_forest", {"bootstrap": 1, "random_forest__bootstrap": "True"})
        self.assertIsNotNone(config, notes)
        self.assertEqual(config["bootstrap"], "True")

    def test_hpobench_float32_boundary_exception_is_exact(self):
        rounded = float(np.float32(1e-8))
        for source in ("HPOBench", "hpo_bench"):
            for value in (rounded, np.float32(1e-8), str(rounded), 1e-8):
                with self.subTest(source=source, value=value):
                    config, notes = adapt_configuration("mlp", {"alpha": value}, source)
                    self.assertIsNotNone(config, notes)
                    self.assertEqual(config["alpha"], 1e-8)
        for source, value in (("", rounded), ("TabRepo", rounded), ("HPOBench", 0.0),
                              ("HPOBench", 0.9e-8), ("HPOBench", 1.01),
                              ("HPOBench", np.nextafter(rounded, 0.0)),
                              ("HPOBench", np.nextafter(rounded, 1.0))):
            with self.subTest(source=source, value=value):
                config, notes = adapt_configuration("mlp", {"alpha": value}, source)
                self.assertIsNone(config)
                self.assertTrue(any("outside target limits" in n for n in notes), notes)
        config, _ = adapt_configuration("sgd", {"alpha": rounded}, "HPOBench")
        self.assertIsNone(config)
        for algorithm, params in (("lightgbm", {"feature_fraction": 0.29}),
                                  ("gradient_boosting", {"n_iter_no_change": 101}),
                                  ("random_forest", {"max_depth": 51})):
            config, notes = adapt_configuration(algorithm, params)
            self.assertIsNone(config)
            self.assertTrue(any("outside target limits" in n for n in notes), notes)

    def test_gb_stopping_modes_and_inactive_notes(self):
        for value in (None, "None", 7, "7"):
            with self.subTest(value=value):
                config, notes = adapt_configuration(
                    "gradient_boosting", {"n_iter_no_change": value}, task_type="classification",
                )
                self.assertIsNotNone(config, notes)
                enabled = value in (7, "7")
                self.assertEqual(config["n_iter_no_change_mode"], "value" if enabled else "None")
                if enabled:
                    self.assertEqual(config["n_iter_no_change"], 7)
                    self.assertIn("validation_fraction", config)
                else:
                    self.assertNotIn("n_iter_no_change", config)
                    self.assertNotIn("validation_fraction", config)
                    self.assertFalse(any("missing model value validation_fraction;" in n for n in notes))
                    self.assertFalse(any("missing model value n_iter_no_change;" in n for n in notes))
        config, notes = adapt_configuration("gradient_boosting", {
            "n_iter_no_change_mode": "None", "n_iter_no_change": 7, "validation_fraction": 0.2,
        })
        self.assertIsNotNone(config, notes)
        self.assertNotIn("n_iter_no_change", config)
        self.assertTrue(any("conditionally inactive model value n_iter_no_change=" in n for n in notes))
        self.assertTrue(any("conditionally inactive model value validation_fraction=" in n for n in notes))
        self.assertEqual(adaptation_status(notes), "projected")
        config, notes = adapt_configuration("SVC", {"kernel": "rbf", "degree": 4})
        self.assertIsNotNone(config, notes)
        self.assertTrue(any("conditionally inactive model value degree=" in n for n in notes))
        self.assertEqual(adaptation_status(notes), "projected")

    def test_representation_status_and_unverified_semantics(self):
        config, notes = adapt_configuration("gaussian_nb", {"var_smoothing": 1e-9, "seed": 1, "n_jobs": 2})
        self.assertIsNotNone(config, notes)
        self.assertEqual(adaptation_status(notes), "represented")
        config, notes = adapt_configuration("gaussian_nb", {})
        self.assertIsNotNone(config, notes)
        self.assertEqual(adaptation_status(notes), "default_filled")
        for key in ("framework", "pipeline", "preprocessing", "imputation", "rescaling"):
            with self.subTest(key=key):
                config, notes = adapt_configuration("gaussian_nb", {key: "historical"})
                self.assertIsNotNone(config, notes)
                self.assertTrue(any("semantics_unverified:" in n for n in notes))
                self.assertEqual(adaptation_status(notes), "projected")
        for params in ({"module__activation": "relu"}, {"optimizer__weight_decay": 1e-4},
                       {"early_stopping": False}, {"max_epochs": 200}):
            config, notes = adapt_configuration("mlp", params)
            self.assertIsNotNone(config, notes)
            self.assertTrue(any("semantics_unverified:" in n for n in notes))
            self.assertEqual(adaptation_status(notes), "projected")
        for algorithm, params, source, features in (
            ("gaussian_nb", {"unknown": 2}, "", None),
            ("decision_tree", {"max_depth_factor": 1.5}, "", 10),
            ("random_forest", {"max_features": 3}, "", 10),
            ("rf", {"max_features": 0.5}, "HPOBench", 100),
        ):
            with self.subTest(algorithm=algorithm, params=params):
                config, notes = adapt_configuration(algorithm, params, source, features)
                self.assertIsNotNone(config, notes)
                self.assertEqual(adaptation_status(notes), "projected")
        defaults, notes = adapt_configuration("gradient_boosting", {}, task_type="classification")
        self.assertIsNotNone(defaults, notes)
        config, notes = adapt_configuration("gradient_boosting", defaults, task_type="classification")
        self.assertEqual(config, defaults)
        self.assertEqual(adaptation_status(notes), "represented")
        self.assertEqual(adaptation_status([]), "represented")
        self.assertEqual(adaptation_status(["default_filled: x", "semantics_unverified: y"]), "projected")


if __name__ == "__main__":
    unittest.main()
