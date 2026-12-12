"""KT-CASH 任务账本：收缩、局部冲突与状态标签。

账本的职责是把“离线先验 effect_z”与“本任务实测 Δz”按 n0 加权混合，
并在最近两次局部证据方向相反时打折。这里逐条验证公式，而不是端到端跑。
"""
import importlib
import math
import unittest

ledger_module = importlib.import_module("baselines.hpo.KT-CASH.ledger")
Ledger = ledger_module.Ledger


def rule(rule_id="f|p|b0>b1", effect=0.5, status="confirmed"):
    return {"rule_id": rule_id, "effect_z": effect, "status": status}


class ShrinkageTest(unittest.TestCase):
    def test_without_local_evidence_returns_prior(self):
        book = Ledger(n0=3.0)
        self.assertAlmostEqual(book.effect(rule(effect=0.42)), 0.42)

    def test_shrinkage_formula(self):
        book = Ledger(n0=3.0)
        book.qualities = [0.2, 0.4, 0.6, 0.8]
        # 直接塞入观测值，避免依赖 z 的统计口径。
        book.observations["f|p|b0>b1"] = [1.0, 1.0]
        expected = 3.0 / 5.0 * 0.5 + 2.0 / 5.0 * 1.0
        self.assertAlmostEqual(book.effect(rule(effect=0.5)), expected)

    def test_effects_returns_every_rule(self):
        book = Ledger()
        rules = [rule("a", 0.1), rule("b", -0.2), rule("c", 0.3)]
        effects = book.effects(rules)
        self.assertEqual(set(effects), {"a", "b", "c"})


class LocalPairTest(unittest.TestCase):
    def setUp(self):
        self.book = Ledger(n0=3.0, min_local_obs=3, conflict_penalty=0.35,
                           conflict_threshold=0.02)
        for cost in (0.1, 0.2, 0.3, 0.4, 0.5):
            self.book.add_evaluation(cost, candidate_id="T")

    def test_add_pair_requires_task_spread(self):
        flat = Ledger()
        flat.add_evaluation(0.5, "T0")
        flat.add_evaluation(0.5, "T1")
        self.assertIsNone(flat.add_pair("r", 0.5, 0.4))

    def test_add_pair_records_signed_delta(self):
        # 参数是质量 q = 1 - cost：0.8 → 0.6 表示子配置更差。
        delta = self.book.add_pair("r", 0.8, 0.6)
        self.assertIsNotNone(delta)
        self.assertLess(delta, 0)
        self.assertEqual(self.book.local_n("r"), 1)
        self.assertAlmostEqual(self.book.local_mean("r"), delta)

    def test_conflict_penalises_effect(self):
        # 两次相反方向的局部证据：+2σ 与 -2σ；局部均值 0，先验权重 3/5。
        self.book.observations["r"] = [2.0, -2.0]
        self.assertTrue(self.book.locally_conflicted("r"))
        effect = self.book.effect(rule("r", 0.4))
        expected = (3.0 / 5.0 * 0.4 + 2.0 / 5.0 * 0.0) * 0.35
        self.assertAlmostEqual(effect, expected)

    def test_same_direction_is_not_conflict(self):
        self.book.observations["r"] = [1.0, 2.0]
        self.assertFalse(self.book.locally_conflicted("r"))
        self.assertGreater(self.book.effect(rule("r", 0.4)), 0.4)

    def test_noise_band_suppresses_conflict(self):
        self.book.observations["r"] = [0.01, -0.01]
        self.assertFalse(self.book.locally_conflicted("r"))

    def test_status_labels(self):
        book = Ledger(min_local_obs=2)
        book.observations["r"] = [1.0]
        self.assertEqual(book.status(rule("r")), "confirmed+local(1)")
        book.observations["r"] = [1.0, 1.0]
        self.assertEqual(book.status(rule("r")), "confirmed+verified(2)")
        book.observations["r"] = [1.0, -1.0]
        self.assertEqual(book.status(rule("r")), "locally_conflicted")

    def test_invalid_cost_is_ignored(self):
        book = Ledger()
        book.add_evaluation(float("nan"), "T0")
        book.add_evaluation("oops", "T1")
        self.assertEqual(book.summary()["n_evaluations"], 0)

    def test_summary_is_json_safe(self):
        summary = self.book.summary()
        for key in ("n_evaluations", "task_mean_quality", "task_sigma",
                    "n_rules_observed", "n_rules_verified", "locally_conflicted",
                    "observations"):
            self.assertIn(key, summary)
        self.assertFalse(any(math.isnan(value)
                             for value in summary["observations"].get("r", [])))


if __name__ == "__main__":
    unittest.main()
