"""QG-CASH 槽位调度：周期配比、边界与允许族集合。"""
import importlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

slots = importlib.import_module("baselines.hpo.QG-CASH.slots")


class CycleTest(unittest.TestCase):
    def test_classification_cycle_is_two_two_one(self):
        self.assertEqual(slots.cycle_for("classification"),
                         ("exploit", "switch", "exploit", "switch", "explore"))

    def test_regression_cycle_is_three_one_one(self):
        cycle = slots.cycle_for("regression")
        self.assertEqual(cycle, ("exploit", "switch", "exploit", "explore",
                                 "exploit"))
        self.assertEqual(cycle.count("exploit"), 3)
        self.assertEqual(cycle.count("switch"), 1)
        self.assertEqual(cycle.count("explore"), 1)

    def test_unknown_task_type_falls_back_to_conservative_cycle(self):
        self.assertEqual(slots.cycle_for("multilabel"), slots.CYCLE_CLASSIFICATION)
        self.assertEqual(slots.cycle_for(None), slots.CYCLE_CLASSIFICATION)

    def test_slot_at_is_one_based_and_wraps(self):
        first = slots.slot_at(1, "classification")
        self.assertEqual((first["type"], first["position"], first["cycle_index"]),
                         ("exploit", 1, 1))
        self.assertEqual(slots.slot_at(5, "classification")["type"], "explore")
        sixth = slots.slot_at(6, "classification")
        self.assertEqual((sixth["type"], sixth["position"], sixth["cycle_index"]),
                         ("exploit", 1, 2))
        # 85 个槽 = 17 个完整周期，失败重试也占用槽位。
        self.assertEqual(slots.slot_at(85, "classification")["cycle_index"], 17)
        self.assertEqual(slots.slot_at(0, "classification")["call"], 1)


class AllowedFamiliesTest(unittest.TestCase):
    ROWS = [
        {"family": "xgboost", "n_evals": 9, "n_success": 9},
        {"family": "random_forest", "n_evals": 6, "n_success": 6},
        {"family": "mlp", "n_evals": 1, "n_success": 1},
    ]
    NAMES = ["catboost", "lightgbm", "mlp", "random_forest", "xgboost"]

    def test_exploit_is_best_family_only(self):
        self.assertEqual(
            slots.allowed_families("exploit", self.ROWS, self.NAMES, "xgboost"),
            ["xgboost"])

    def test_exploit_without_best_opens_everything(self):
        self.assertEqual(
            slots.allowed_families("exploit", self.ROWS, self.NAMES, None),
            self.NAMES)

    def test_switch_excludes_best_but_keeps_untested(self):
        allowed = slots.allowed_families("switch", self.ROWS, self.NAMES, "xgboost")
        self.assertNotIn("xgboost", allowed)
        self.assertIn("catboost", allowed)
        self.assertIn("lightgbm", allowed)

    def test_explore_prefers_families_with_at_most_one_trial(self):
        allowed = slots.allowed_families("explore", self.ROWS, self.NAMES, "xgboost")
        self.assertEqual(allowed, ["catboost", "lightgbm", "mlp"])

    def test_explore_relaxes_to_ascending_eval_count_when_all_tried(self):
        rows = [{"family": "xgboost", "n_evals": 9, "n_success": 9},
                {"family": "random_forest", "n_evals": 3, "n_success": 3}]
        allowed = slots.allowed_families("explore", rows,
                                         ["random_forest", "xgboost"], "xgboost")
        self.assertEqual(allowed, ["random_forest", "xgboost"])


if __name__ == "__main__":
    unittest.main()
