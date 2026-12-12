"""KTG-CASH 提示词：名额表达、字段完整性与截断顺序。"""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

import unittest

prompt = importlib.import_module("baselines.hpo.KTG-CASH.prompt")
schema = importlib.import_module("baselines.hpo.KTG-CASH.schema")


def context(n_untested=3):
    return {
        "task": {"dataset": "demo", "task_type": "classification",
                 "metric": "accuracy", "n_features": 12},
        "budget": {"max_iterations": 50, "served": 10, "round": 2,
                   "candidates_needed": 4},
        "history": {"best_cost": 0.2, "best_family": "random_forest",
                    "best_config": {"__choice__": "random_forest"},
                    "family_attempts": {"random_forest": 10},
                    "recent_trials": [], "task_layer": None},
        "pre_specified_family": "xgboost",
        "blocks": [{
            "landscape_id": "d|random_forest", "family": "random_forest",
            "role": "same_family", "composite": False, "prior_only": False,
            "sources": [], "online_updated": False,
            "current_node": {"node": "b0,b0", "combo": {"max_depth": "b0",
                                                        "n_estimators": "b0"},
                             "n_records": 10, "mean_z": 0.1,
                             "percentile": 0.5, "online_n": 0,
                             "online_mode": "prior", "distance_to_requested": 0},
            "neighborhood": [{
                "param": "max_depth", "src": "b0,b0", "dst": "b1,b0",
                "src_label": "[1,3)", "dst_label": "[3,8)", "dz": 0.3,
                "n_src": 10, "n_dst": 10, "sign_agreement": 0.8, "usable": True,
            }],
            "untested_nodes": [{"combo": f"b{i},b9", "distance": 1,
                                "changed": ["max_depth"]}
                               for i in range(n_untested)],
            "dependence": [{"param_i": "max_depth", "param_j": "n_estimators",
                            "consistency": 0.8, "n_strata": 3}],
            "current_combo": "b0,b0",
        }],
    }


class ModeRequirementsTest(unittest.TestCase):
    def test_classification_splits_same_family(self):
        text = prompt.mode_requirements({"same_family": 2, "cross_family": 1,
                                         "explore": 1}, classification=True)
        self.assertIn("same_family_coarse", text)
        self.assertIn("cross_family", text)

    def test_regression_keeps_plain_same_family(self):
        text = prompt.mode_requirements({"same_family": 2, "cross_family": 1,
                                         "explore": 1}, classification=False)
        self.assertIn("2 条 same_family", text)
        self.assertNotIn("coarse", text)

    def test_first_round_has_no_cross(self):
        text = prompt.mode_requirements({"same_family": 3, "cross_family": 0,
                                         "explore": 1}, classification=False)
        self.assertNotIn("cross_family", text)


class UserPromptTest(unittest.TestCase):
    def test_prompt_contains_all_sections(self):
        text = prompt.build_user_prompt(
            context(), 2, {"same_family": 2, "cross_family": 1, "explore": 1})
        payload = json.loads(text.split("（JSON）：\n", 1)[1].split("\n\n输出格式")[0])
        self.assertEqual(payload["task"]["dataset"], "demo")
        self.assertEqual(payload["mode_quota"]["pre_specified_family"], "xgboost")
        block = payload["blocks"][0]
        self.assertIn("current_node", block)
        self.assertEqual(len(block["neighborhood"]), 1)
        self.assertIn("dependence", block)
        self.assertIn('"round": 2', text)
        self.assertIn("next_round_family", text)

    def test_truncation_drops_untested_nodes_first(self):
        payload = context(n_untested=400)
        text = prompt.build_user_prompt(
            payload, 2, {"same_family": 2, "cross_family": 1, "explore": 1})
        self.assertLess(len(text), schema.PROMPT_LIMITS["max_tokens"] * 3 + 400)
        body = text.split("（JSON）：\n", 1)[1].split("\n\n输出格式")[0]
        self.assertNotIn("untested_nodes", json.loads(body)["blocks"][0])
        self.assertIn("neighborhood", json.loads(body)["blocks"][0])

    def test_repair_prompt_carries_errors(self):
        text = prompt.build_repair_prompt("原始提示", "上一版输出", ["缺少 edits"])
        self.assertIn("缺少 edits", text)
        self.assertIn("上一版输出", text)


if __name__ == "__main__":
    unittest.main()
