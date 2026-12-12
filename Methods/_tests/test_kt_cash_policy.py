"""KT-CASH 候选策略：消融、配额、补齐与去重。"""
import importlib
import random
import unittest

policy = importlib.import_module("baselines.hpo.KT-CASH.policy")
rules = importlib.import_module("baselines.hpo.KT-CASH.rules")
ledger_module = importlib.import_module("baselines.hpo.KT-CASH.ledger")

from baselines.core.search_space import build_search_space  # noqa: E402

TABLE = rules.RuleTable.load()


def item(candidate_id, action):
    return {"candidate_id": candidate_id, "action": action}


class AblationTest(unittest.TestCase):
    def test_ablation_names_match_runtime_constant(self):
        # 运行期模块里也有一份 _ABLATIONS（构造参数校验用），必须保持一致。
        runtime = importlib.import_module("baselines.hpo.KT-CASH._runtime")
        self.assertEqual(tuple(policy.ABLATIONS), tuple(runtime._ABLATIONS))

    def test_none_is_identity(self):
        table = policy.apply_ablation(TABLE, "none", random.Random(0))
        self.assertIs(table, TABLE)

    def test_shuffle_rules_permutes_effects(self):
        before = [float(rule["effect_z"] or 0.0) for rule in TABLE.rules]
        shuffled = policy.apply_ablation(TABLE, "shuffle_rules", random.Random(7))
        after = [float(rule["effect_z"] or 0.0) for rule in shuffled.rules]
        self.assertIsNot(shuffled, TABLE)
        self.assertEqual(sorted(before), sorted(after))
        self.assertNotEqual(before, after)
        # 原表不能被就地改写
        self.assertEqual(before, [float(rule["effect_z"] or 0.0) for rule in TABLE.rules])

    def test_shuffle_is_deterministic(self):
        one = policy.apply_ablation(TABLE, "shuffle_rules", random.Random(11))
        two = policy.apply_ablation(TABLE, "shuffle_rules", random.Random(11))
        self.assertEqual([r["effect_z"] for r in one.rules],
                         [r["effect_z"] for r in two.rules])

    def test_unknown_ablation_raises(self):
        with self.assertRaises(ValueError):
            policy.apply_ablation(TABLE, "nope", random.Random(0))


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.pool = [item("C1", "ADJUST"), item("C2", "ADJUST"), item("C3", "VERIFY"),
                     item("C4", "JUMP"), item("C5", "JUMP"), item("C6", "EXPLORE")]

    def test_greedy_respects_quotas(self):
        self.assertEqual(policy.greedy_select(self.pool, 2, 1), ["C1", "C2", "C4"])

    def test_complete_selection_drops_unknown_and_duplicate(self):
        chosen = policy.complete_selection(self.pool, ["C9", "C1", "C1"], 2, 1)
        self.assertEqual(chosen[:1], ["C1"])
        self.assertEqual(len(chosen), 3)
        self.assertIn("C4", chosen)

    def test_complete_selection_trims_oversubscribed_kind(self):
        # 配额 1 规则 + 1 跳转：第二个 JUMP 必须被丢弃，总数回到 2。
        chosen = policy.complete_selection(self.pool, ["C4", "C5", "C1"], 1, 1)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(sum(1 for cid in chosen if cid in {"C4", "C5"}), 1)
        self.assertEqual(sum(1 for cid in chosen if cid in {"C1", "C2", "C3"}), 1)

    def test_complete_selection_fills_from_other_kind(self):
        pool = [item("C1", "ADJUST"), item("C2", "EXPLORE")]
        chosen = policy.complete_selection(pool, [], 1, 1)
        self.assertEqual(len(chosen), 2)

    def test_assign_ids_is_sequential(self):
        assigned = policy.assign_ids(self.pool)
        self.assertEqual([entry["candidate_id"] for entry in assigned],
                         [f"C{i}" for i in range(1, 7)])


class CandidatePoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cs = build_search_space(task_type="classification")
        cls.book = ledger_module.Ledger()
        # 用 k_nearest_neighbors 而不是 random_forest：RF 的默认配置里
        # max_depth 由 max_depth_mode 守卫、处于未激活状态，其余参数在当前
        # 冻结表里多为 no_rule，候选池本来就是空的（运行期由
        # _rule_parent_with_rules 兜底）。
        cls.config = policy.family_default("k_nearest_neighbors", cls.cs)

    def test_rule_candidates_are_single_param_actions(self):
        pool = policy.rule_candidates(TABLE, self.book, self.config,
                                      "classification", None, min_effect=0.0)
        self.assertTrue(pool)
        params = [entry["param"] for entry in pool]
        self.assertEqual(len(params), len(set(params)))
        for entry in pool:
            self.assertIn(entry["action"], {"ADJUST", "VERIFY"})
            self.assertIn(entry["position"], {"advance", "at_target"})

    def test_family_without_evidence_has_empty_pool(self):
        """证据不足的族返回空池，由运行期换父配置或降级为 JUMP/EXPLORE。"""
        config = policy.family_default("random_forest", self.cs)
        pool = policy.rule_candidates(TABLE, self.book, config,
                                      "classification", None, min_effect=0.0)
        self.assertEqual(pool, [])

    def test_rule_candidates_respect_min_effect(self):
        strict = policy.rule_candidates(TABLE, self.book, self.config,
                                        "classification", None, min_effect=100.0)
        self.assertEqual(strict, [])

    def test_jump_candidates_prefer_unused_queue_entries(self):
        queue = [dict(self.config)] * 3
        pool = policy.jump_candidates(TABLE.families(), TABLE, self.cs, queue,
                                      queue_used={0}, evaluated=set(), attempts={},
                                      task_type="classification", limit=4)
        self.assertTrue(pool)
        self.assertNotIn(0, [entry["queue_index"] for entry in pool])
        for entry in pool:
            self.assertEqual(entry["action"], "JUMP")

    def test_perturb_skips_conditional_hyperparameters(self):
        """回归测试：条件 hp 不在采样配置里时不能抛 KeyError。"""
        config = policy.family_default("linear_model", self.cs)
        self.assertIsNotNone(config)
        rng = random.Random(3)
        for _ in range(20):
            candidate = policy.perturb_config(config, self.cs, rng, set())
            if candidate is None:
                continue
            self.assertIn("__choice__", candidate)

    def test_perturb_membership_does_not_recurse(self):
        """回归测试：Configuration.__contains__ 会无限递归，必须走 keys()。

        强制选择条件超参数 ``linear_model__l1_ratio``：采样配置在
        ``penalty != l1`` 时不包含它，正好命中“跳过缺失参数”的分支。
        """
        config = policy.family_default("linear_model", self.cs)
        numeric = [hp for hp in self.cs.values()
                   if hp.name.startswith("linear_model__")
                   and hasattr(hp, "lower") and hasattr(hp, "upper")]
        target = next(hp for hp in numeric if hp.name.endswith("l1_ratio"))

        class _PickL1Ratio(random.Random):
            def choice(self, seq):
                self.assert_in = target in list(seq)
                return target

        rng = _PickL1Ratio(0)
        for _ in range(30):
            # 允许返回 None（扰动值仍不合法），但绝不能抛 RecursionError。
            policy.perturb_config(config, self.cs, rng, set())

    def test_explore_avoids_evaluated_configs(self):
        seen = {policy.fingerprint(self.config)}
        pool = policy.explore_candidates(self.config, self.cs, random.Random(5),
                                         seen, set())
        for entry in pool:
            self.assertNotIn(policy.fingerprint(entry["config"]), seen)

    def test_materialize_jump_returns_valid_config(self):
        entry = {"action": "JUMP", "family": "random_forest",
                 "config": dict(self.config)}
        config = policy.materialize(TABLE, entry, {}, self.cs)
        self.assertIsNotNone(config)
        self.assertEqual(config["__choice__"], "k_nearest_neighbors")


if __name__ == "__main__":
    unittest.main()
