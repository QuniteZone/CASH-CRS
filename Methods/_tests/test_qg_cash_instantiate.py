"""QG-CASH 实例化：族名解析、数值合法化、条件开关、槽位新颖度。"""
import importlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

from baselines.core.search_space import build_search_space  # noqa: E402

instantiate = importlib.import_module("baselines.hpo.QG-CASH.instantiate")


def make_cs():
    return build_search_space(task_type="classification", seed=0)


class ResolveFamilyTest(unittest.TestCase):
    AVAILABLE = ["lightgbm", "random_forest", "xgboost"]

    def test_exact_match(self):
        self.assertEqual(instantiate.resolve_family("xgboost", self.AVAILABLE),
                         ("xgboost", None))

    def test_alias_is_resolved(self):
        self.assertEqual(instantiate.resolve_family("lgbm", self.AVAILABLE),
                         ("lightgbm", None))
        self.assertEqual(instantiate.resolve_family("XGB", self.AVAILABLE),
                         ("xgboost", None))

    def test_alias_is_ignored_when_target_is_not_available(self):
        family, error = instantiate.resolve_family("svc", self.AVAILABLE)
        self.assertIsNone(family)
        self.assertIn("libsvm_svc", error)

    def test_unknown_family_lists_available_names(self):
        family, error = instantiate.resolve_family("nope", self.AVAILABLE)
        self.assertIsNone(family)
        for name in self.AVAILABLE:
            self.assertIn(name, error)

    def test_no_fuzzy_matching(self):
        self.assertIsNone(instantiate.resolve_family("xgbost", self.AVAILABLE)[0])

    def test_empty_name_is_rejected(self):
        self.assertIsNone(instantiate.resolve_family("  ", self.AVAILABLE)[0])


class CoerceValueTest(unittest.TestCase):
    def setUp(self):
        self.cs = make_cs()

    def test_float_is_clamped_into_range(self):
        hp = self.cs["random_forest__min_impurity_decrease"]
        value, error = instantiate.coerce_value(hp, 10 ** 6)
        self.assertIsNone(error)
        self.assertLessEqual(value, hp.upper)
        value, error = instantiate.coerce_value(hp, -1)
        self.assertIsNone(error)
        self.assertEqual(value, hp.lower)

    def test_integer_is_rounded_and_clamped(self):
        hp = self.cs["random_forest__n_estimators"]
        value, error = instantiate.coerce_value(hp, 123.6)
        self.assertIsNone(error)
        self.assertEqual(value, 124)
        values = {instantiate.coerce_value(hp, raw)[0]
                  for raw in (-50, 10 ** 9)}
        self.assertEqual(values, {int(hp.lower), int(hp.upper)})

    def test_log_parameter_rejects_non_positive(self):
        hp = self.cs["xgboost__learning_rate"]
        self.assertTrue(getattr(hp, "log", False))
        value, error = instantiate.coerce_value(hp, 0)
        self.assertIsNone(value)
        self.assertIn("> 0", error)

    def test_categorical_accepts_exact_or_string_match(self):
        hp = self.cs["random_forest__criterion"]
        value, error = instantiate.coerce_value(hp, str(hp.choices[0]))
        self.assertIsNone(error)
        self.assertEqual(value, hp.choices[0])
        value, error = instantiate.coerce_value(hp, "not_a_criterion")
        self.assertIsNone(value)
        self.assertIn("不在允许集合", error)

    def test_bool_is_not_a_number(self):
        hp = self.cs["random_forest__n_estimators"]
        self.assertIsNone(instantiate.coerce_value(hp, True)[0])

    def test_constant_accepts_only_its_fixed_value(self):
        # 旧实现把任何写入都静默替换成常量值，LLM 写的“False”会被悄悄
        # 变成“True”，实际执行与提议不一致。现在不一致直接作废。
        hp = self.cs["adaboost__algorithm"]
        value, error = instantiate.coerce_value(hp, "SAMME")
        self.assertIsNone(error)
        self.assertEqual(value, "SAMME")
        value, error = instantiate.coerce_value(hp, "SAMME.R")
        self.assertIsNone(value)
        self.assertIn("固定为", error)


class BuildConfigTest(unittest.TestCase):
    def setUp(self):
        self.cs = make_cs()

    def test_unknown_parameter_is_rejected_with_reason(self):
        config, errors = instantiate.build_config(
            self.cs, "random_forest", {"nope": 1})
        self.assertIsNone(config)
        self.assertIn("nope", errors[0])

    def test_mode_switch_written_by_llm_is_rejected(self):
        config, errors = instantiate.build_config(
            self.cs, "random_forest", {"max_depth_mode": "value"})
        self.assertIsNone(config)
        self.assertIn("条件开关", errors[0])

    def test_empty_hyperparameters_are_rejected(self):
        self.assertIsNone(instantiate.build_config(self.cs, "random_forest", {})[0])

    def test_conditional_guard_is_opened_automatically(self):
        config, errors = instantiate.build_config(
            self.cs, "random_forest", {"max_depth": 7})
        self.assertEqual(errors, [])
        self.assertEqual(config["random_forest__max_depth"], 7)
        self.assertEqual(config["random_forest__max_depth_mode"], "value")

    def test_max_features_uses_fraction_guard(self):
        config, errors = instantiate.build_config(
            self.cs, "random_forest", {"max_features": 0.4})
        self.assertEqual(errors, [])
        self.assertEqual(config["random_forest__max_features_mode"], "fraction")
        self.assertAlmostEqual(config["random_forest__max_features"], 0.4)

    def test_out_of_range_values_are_reported_not_silently_dropped(self):
        config, errors = instantiate.build_config(
            self.cs, "xgboost", {"learning_rate": 0})
        self.assertIsNone(config)
        self.assertIn("learning_rate", errors[0])

    def test_base_values_come_from_family_defaults(self):
        config, errors = instantiate.build_config(
            self.cs, "xgboost", {"n_estimators": 500})
        self.assertEqual(errors, [])
        self.assertEqual(config["__choice__"], "xgboost")
        default = instantiate.family_default("xgboost", self.cs)
        for name, value in config.items():
            if name in ("xgboost__n_estimators",):
                continue
            if name.endswith("_mode"):
                continue
            if name in default:
                self.assertEqual(value, default[name], name)


class NoveltyTest(unittest.TestCase):
    def setUp(self):
        self.cs = make_cs()
        self.best = {
            "family": "random_forest",
            "config": instantiate.family_default("random_forest", self.cs),
        }

    def test_switch_slot_must_change_family(self):
        config = instantiate.family_default("random_forest", self.cs)
        errors = instantiate.novelty_errors(
            "random_forest", config, "switch", self.best)
        self.assertTrue(errors)
        other = instantiate.family_default("xgboost", self.cs)
        self.assertEqual(
            instantiate.novelty_errors("xgboost", other, "switch", self.best), [])

    def test_explore_slot_requires_minimum_distance(self):
        config = instantiate.family_default("random_forest", self.cs)
        errors = instantiate.novelty_errors(
            "random_forest", config, "explore", self.best, threshold=3)
        self.assertTrue(errors)
        self.assertIn("3", errors[0])

    def test_explore_distance_counts_multi_parameter_edits(self):
        config = dict(self.best["config"])
        config["random_forest__n_estimators"] = 777
        config["random_forest__max_depth"] = 5
        config["random_forest__max_depth_mode"] = "value"
        config["random_forest__min_samples_leaf"] = 3
        count, moved = instantiate.difference(
            "random_forest", config, self.best)
        self.assertGreaterEqual(count, 3)
        self.assertIn("n_estimators", moved)
        self.assertEqual(instantiate.novelty_errors(
            "random_forest", config, "explore", self.best, threshold=3), [])

    def test_cross_family_difference_counts_all_parameters(self):
        other = instantiate.family_default("xgboost", self.cs)
        count, moved = instantiate.difference("xgboost", other, self.best)
        self.assertEqual(count, len(moved))
        self.assertGreater(count, 3)

    def test_exploit_slot_has_no_extra_constraint(self):
        config = instantiate.family_default("random_forest", self.cs)
        self.assertEqual(
            instantiate.novelty_errors("random_forest", config, "exploit",
                                       self.best), [])

    def test_no_best_means_no_constraint(self):
        self.assertEqual(instantiate.novelty_errors(
            "random_forest", {}, "switch", None), [])


class GuardValueTest(unittest.TestCase):
    def setUp(self):
        self.cs = make_cs()

    def test_fraction_guard(self):
        self.assertEqual(
            instantiate.guard_value(self.cs, "random_forest__max_features"),
            "fraction")

    def test_value_guard(self):
        self.assertEqual(
            instantiate.guard_value(self.cs, "random_forest__max_depth"), "value")

    def test_unguarded_parameter_returns_none(self):
        self.assertIsNone(
            instantiate.guard_value(self.cs, "random_forest__n_estimators"))


if __name__ == "__main__":
    unittest.main()
