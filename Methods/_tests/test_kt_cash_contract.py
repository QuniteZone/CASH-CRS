"""KT-CASH 运行期契约：预算切分、动作闭环、审计可用。

这些测试不读知识库、不调用 LLM：``StubKTCASH`` 直接注入一条检索队列，
第二阶段仍然使用真实的冻结规则表与真实搜索空间。这样既覆盖 ask/tell
状态机，又不会因为 KB 或网络波动而变脆。
"""
import importlib
import json
import math
import random
import unittest
from unittest import mock

import numpy as np

from baselines.core.search_space import build_search_space
from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue

KT = importlib.import_module("baselines.hpo.KT-CASH")
KTCASH = KT.KTCASH
policy = importlib.import_module("baselines.hpo.KT-CASH.policy")
llm = importlib.import_module("baselines.hpo.KT-CASH.llm")

SECOND_STAGE = {
    "n_initial": 10,
    "n_candidates_per_round": 4,
    "n_rule_per_round": 2,
    "n_jump_per_round": 1,
    "rule_policy": "greedy",
    "require_llm": False,
    "save_prompt": False,
    "ablation": "none",
    # 契约测试放宽到 0，保证规则表里可用的规则都能进候选池。
    "min_rule_effect": 0.0,
}


class StubKTCASH(KTCASH):
    """跳过检索阶段：直接给定 20 条队列配置。"""

    def _ensure_ready(self):
        if self._initialized:
            return
        rng = random.Random(0)
        queue = [policy.family_default("random_forest", self.cs)]
        while len(queue) < 20:
            queue.append(dict(self.cs.sample_configuration()))
        self._queue = queue
        self._resolved_config = {"second_stage": dict(SECOND_STAGE)}
        self.recommendation = {"recommended_configs": []}
        self.diagnostics = {}
        self._initialized = True


def _cost(config):
    """确定性的“真值”：随机森林深度越接近 16 越好，其它族固定偏差。"""
    family = config.get("__choice__")
    if family != "random_forest":
        return 0.8
    depth = config.get("random_forest__max_depth")
    depth = 20.0 if depth is None else max(float(depth), 1.0)
    return abs(math.log2(depth) - 4.0) / 8.0 + 0.05


def make_optimizer(**overrides):
    cs = build_search_space(task_type="classification")
    exp = ExperimentConfig(
        dataset="stub", task_type="classification", hpo_method="KT-CASH",
        metric="accuracy", max_iterations=overrides.pop("max_iterations", 50),
        random_state=42,
    )
    return StubKTCASH(
        history=None, cs=cs, exp_config=exp,
        raw_training_data=(np.zeros((60, 4)), np.zeros(60)),
        **overrides,
    )


class BudgetTest(unittest.TestCase):
    def test_full_budget_is_used_and_configs_are_unique(self):
        optimizer = make_optimizer()
        for _ in range(50):
            info = optimizer.ask()
            self.assertIsInstance(info, TrialInfo)
            optimizer.tell(info, TrialValue(cost=_cost(info.config)))
        with self.assertRaises(StopIteration):
            optimizer.ask()

        self.assertEqual(optimizer._served, 50)
        self.assertEqual(len(optimizer._served_candidates), 50)
        self.assertEqual(len(optimizer._evaluated), 50, "重复评估会浪费预算")

        actions = {}
        for entry in optimizer._served_candidates:
            actions[entry["action"]] = actions.get(entry["action"], 0) + 1
        self.assertEqual(actions.get("INITIAL"), 10)
        self.assertGreater(actions.get("ADJUST", 0) + actions.get("VERIFY", 0), 0)
        self.assertGreater(actions.get("JUMP", 0), 0)
        self.assertGreater(actions.get("EXPLORE", 0), 0)
        # 50 = 10 初始 + 10 轮 × 4
        self.assertEqual(optimizer._round_index, 10)

    def test_stage2_options_follow_budget(self):
        optimizer = make_optimizer(max_iterations=30)
        optimizer._ensure_ready()
        options = optimizer._stage2_settings()
        self.assertEqual(options["budget"], 30)
        self.assertEqual(options["n_initial"], 10)
        self.assertEqual(options["n_rounds"], 5)  # ceil(20 / 4)

    def test_ablation_rewrites_quotas(self):
        optimizer = make_optimizer()
        optimizer._ensure_ready()
        optimizer._resolved_config["second_stage"] = dict(SECOND_STAGE,
                                                          ablation="no_knowledge")
        options = optimizer._stage2_settings()
        self.assertEqual(options["n_rule_per_round"], 0)
        self.assertEqual(options["n_jump_per_round"], 0)
        self.assertEqual(options["n_explore_per_round"], 4)
        self.assertEqual(options["rule_policy"], "greedy")

        optimizer._resolved_config["second_stage"] = dict(SECOND_STAGE,
                                                          ablation="family_only")
        options = optimizer._stage2_settings()
        self.assertEqual(options["n_rule_per_round"], 0)
        self.assertEqual(options["n_jump_per_round"], 1)

    def test_ablation_shuffle_keeps_budget(self):
        optimizer = make_optimizer()
        optimizer._ensure_ready()
        optimizer._resolved_config["second_stage"] = dict(SECOND_STAGE,
                                                          ablation="shuffle_rules")
        for _ in range(18):
            info = optimizer.ask()
            optimizer.tell(info, TrialValue(cost=_cost(info.config)))
        self.assertEqual(optimizer._served, 18)


class AuditTest(unittest.TestCase):
    def test_diagnostics_are_json_safe(self):
        optimizer = make_optimizer(max_iterations=14)
        for _ in range(14):
            info = optimizer.ask()
            optimizer.tell(info, TrialValue(cost=_cost(info.config)))
        payload = {"recommendation": optimizer.recommendation,
                   "diagnostics": optimizer.diagnostics}
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        self.assertIn("online_rule_guided_cash", text)
        stage2 = optimizer.diagnostics["second_stage"]
        self.assertEqual(stage2["status"], "active")
        self.assertEqual(stage2["progress"]["served"], 14)
        self.assertEqual(stage2["rule_summary"]["n_rules"] > 0, True)

    def test_failed_trial_does_not_break_budget(self):
        optimizer = make_optimizer(max_iterations=12)
        for index in range(12):
            info = optimizer.ask()
            if index % 3 == 0:
                optimizer.tell(info, TrialValue(cost=float("inf"), status="FAILED"))
            else:
                optimizer.tell(info, TrialValue(cost=_cost(info.config)))
        self.assertEqual(optimizer._served, 12)
        self.assertEqual(optimizer._ledger.summary()["n_evaluations"], 8)

    def test_local_pairs_are_recorded(self):
        optimizer = make_optimizer()
        for _ in range(50):
            info = optimizer.ask()
            optimizer.tell(info, TrialValue(cost=_cost(info.config)))
        summary = optimizer._ledger.summary()
        self.assertGreater(summary["n_rules_observed"], 0)
        for values in summary["observations"].values():
            self.assertTrue(all(math.isfinite(value) for value in values))


class ValidationTest(unittest.TestCase):
    def test_invalid_constructor_options(self):
        for kwargs in ({"ablation": "bogus"}, {"rule_policy": "x"},
                       {"n0": -1.0}, {"n_initial": 0}, {"require_llm": "yes"}):
            with self.assertRaises(ValueError, msg=kwargs):
                make_optimizer(**kwargs)

    def test_require_llm_without_key_fails_fast(self):
        optimizer = make_optimizer()
        optimizer._ensure_ready()
        optimizer._resolved_config["second_stage"] = dict(
            SECOND_STAGE, rule_policy="llm", require_llm=True)
        with mock.patch.object(
                llm, "diagnostics",
                return_value={"api_key_set": False, "candidates": ["FAKE_KEY"]}):
            with self.assertRaises(RuntimeError):
                optimizer._ensure_stage2()

    def test_llm_error_falls_back_to_greedy(self):
        optimizer = make_optimizer()
        optimizer._ensure_ready()
        optimizer._resolved_config["second_stage"] = dict(
            SECOND_STAGE, rule_policy="llm", require_llm=False)
        with mock.patch.object(
                llm, "diagnostics",
                return_value={"api_key_set": True, "candidates": ["FAKE_KEY"]}):
            with mock.patch.object(
                    llm, "decide",
                    return_value={"selected": [], "raw": "", "error": "timeout"}):
                for _ in range(14):
                    info = optimizer.ask()
                    optimizer.tell(info, TrialValue(cost=_cost(info.config)))
        self.assertEqual(optimizer._served, 14)
        modes = [record["mode"] for record in optimizer._llm_log]
        self.assertIn("llm_fallback", modes)


if __name__ == "__main__":
    unittest.main()
