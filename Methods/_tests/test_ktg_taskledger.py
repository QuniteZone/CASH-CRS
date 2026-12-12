"""KTG-CASH 在线任务层：收缩、符号回退与审计。"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import unittest

taskledger = importlib.import_module("baselines.hpo.KTG-CASH.taskledger")


class NodeScoreTest(unittest.TestCase):
    def test_no_observation_returns_offline_prior(self):
        ledger = taskledger.TaskLedger(shrinkage=3.0)
        score, n, mode = ledger.node_score("B", "n0", 0.7)
        self.assertEqual((score, n, mode), (0.7, 0, "prior"))

    def test_single_observation_uses_sign_only(self):
        # 只有一个本地样本时 σ=0，只能用“相对块内最佳”的符号。
        ledger = taskledger.TaskLedger(shrinkage=3.0)
        ledger.add(0.9, block_id="B", node="n0", family="rf", slot="T0")
        score, n, mode = ledger.node_score("B", "n0", 0.0)
        self.assertEqual((n, mode), (1, "sign_only"))
        self.assertAlmostEqual(score, 0.25)  # (1/4)·(1 − 0)

    def test_shrinkage_formula_with_local_variance(self):
        ledger = taskledger.TaskLedger(shrinkage=3.0)
        for slot, cost in (("T0", 0.1), ("T1", 0.5), ("T2", 0.9)):
            ledger.add(cost, block_id="B", node="n0", family="rf", slot=slot)
        mean, sigma = ledger.stats("B")
        local = ((0.9 - mean) + (0.5 - mean) + (0.1 - mean)) / 3 / sigma
        expected = 0.2 + (3 / (3 + 3.0)) * (local - 0.2)
        score, n, mode = ledger.node_score("B", "n0", 0.2)
        self.assertEqual((n, mode), (3, "z"))
        self.assertAlmostEqual(score, expected, places=9)

    def test_failed_trials_are_ignored(self):
        ledger = taskledger.TaskLedger()
        self.assertFalse(ledger.add(None, block_id="B", node="n0", family="rf"))
        self.assertFalse(ledger.add(float("nan"), block_id="B", node="n0",
                                    family="rf"))
        self.assertFalse(ledger.add(0.3, block_id="B", node="n0", family="rf",
                                    status="FAILED"))
        self.assertEqual(ledger.summary()["n_evaluations"], 0)

    def test_annotate_recomputes_edges_and_percentiles(self):
        ledger = taskledger.TaskLedger()
        for slot, cost in (("T0", 0.1), ("T1", 0.4), ("T2", 0.9)):
            ledger.add(cost, block_id="B", node="n1", family="rf", slot=slot)
        block = {
            "landscape_id": "B", "family": "rf", "task": "classification",
            "nodes": {
                "n0": {"combo": {"p": "b0"}, "n_records": 5, "mean_z": 0.0,
                       "percentile": 0.5, "sparse": False},
                "n1": {"combo": {"p": "b1"}, "n_records": 5, "mean_z": 0.2,
                       "percentile": 0.5, "sparse": False},
            },
            "edges": [{"param": "p", "src": "n0", "dst": "n1", "dz": -0.2,
                       "n_src": 5, "n_dst": 5, "usable": 1}],
            "sources": [], "composite": False, "prior_only": False,
            "main_dataset": "d",
        }
        view = ledger.annotate(block)
        self.assertTrue(view["online_updated"])
        self.assertEqual(view["nodes"]["n1"]["online_n"], 3)
        self.assertNotEqual(view["nodes"]["n1"]["mean_z"], 0.2)
        self.assertAlmostEqual(
            view["edges"][0]["dz"],
            view["nodes"]["n0"]["mean_z"] - view["nodes"]["n1"]["mean_z"],
            places=12)
        self.assertEqual(view["nodes"]["n1"]["percentile"], 0.75)
        # 原始块不被改写
        self.assertEqual(block["nodes"]["n1"]["mean_z"], 0.2)

    def test_summary_reports_blocks(self):
        ledger = taskledger.TaskLedger(shrinkage=2.0)
        ledger.add(0.2, block_id="B", node="n0", family="rf")
        summary = ledger.summary()
        self.assertEqual(summary["n_evaluations"], 1)
        self.assertEqual(summary["n_blocks"], 1)
        self.assertEqual(summary["shrinkage_lambda"], 2.0)
        self.assertIn("B", summary["blocks"])


if __name__ == "__main__":
    unittest.main()
