"""LB-MCTS 契约测试：不训练、不调用 LLM，只验证 ask/tell 与解析路径。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

import numpy as np

from baselines.core.history import TrialHistory
from baselines.core.search_space import build_search_space
from baselines.core.types import (
    ExperimentConfig,
    RunValue,
    StopWatch,
    TrialInfo,
    TrialValue,
)
from baselines.hpo import load_hpo_method


class LBMCTSContractTests(unittest.TestCase):
    def setUp(self):
        self.algos = ["random_forest", "xgboost", "lightgbm"]
        self.cs = build_search_space(
            include=self.algos, seed=0, task_type="classification")
        self.exp = ExperimentConfig(
            dataset="toy", max_iterations=12, task_type="classification",
            metric="accuracy", random_state=0,
            method_options={"use_llm": False})
        self.history = TrialHistory(
            cs=self.cs, seed=0, stop_watch=StopWatch(), exp_config=self.exp)
        self.opt = load_hpo_method(
            "LB-MCTS", history=self.history, cs=self.cs, exp_config=self.exp,
            training_data=(np.zeros((20, 3)), np.array([0, 1] * 10)))
        # 显式关闭 LLM，避免测试环境缺少 key 时走网络
        self.opt.use_llm = False
        self.opt._llm_available = False
        self.opt.use_algo_prior = False

    def _run(self, n):
        seen = set()
        for i in range(n):
            info = self.opt.ask()
            self.assertIsInstance(info, TrialInfo)
            config = info.config
            self.cs.check_configuration(config)
            self.assertIn(str(config["__choice__"]), self.algos)
            seen.add(str(config["__choice__"]))
            cost = float(np.random.RandomState(i).rand())
            self.history.add(config, RunValue(default=cost))
            self.opt.tell(info, TrialValue(cost=cost, status="SUCCESS"))
        return seen

    def test_ask_tell_contract(self):
        seen = self._run(12)
        self.assertGreaterEqual(len(seen), 3)
        stats = self.opt.stats()
        self.assertEqual(stats["total_visits"], 12)
        self.assertEqual(len(self.history.configs), 12)
        self.assertEqual(sum(stats["warmups"].values()), 3)

    def test_refinement_produces_bo_nodes(self):
        self._run(12)
        # 3 个 warmup 后应进入 GP/EI/local search；bo_local 节点挂在 warmup 节点下
        strategies = []

        def walk(node):
            strategies.append(node.strategy)
            for child in node.children:
                walk(child)

        for node in self.opt._algo_nodes.values():
            walk(node)
        self.assertIn("bo_local", strategies)

    def test_prompt_contains_space_and_memory(self):
        self._run(4)
        node = next(
            child for algo in self.algos
            for child in self.opt._algo_nodes[algo].children)
        prompt = self.opt._prompt(
            node.algo, node, "EXPLOITATION")
        self.assertIn("Search space", prompt)
        self.assertIn("Selective Tuning Memory", prompt)
        self.assertIn("EXPLOITATION", prompt)
        self.assertIn("Action:", prompt)

    def test_parse_llm_config_accepts_prefixed_and_nested(self):
        algo = "random_forest"
        columns = self.opt._columns(algo)
        config = self.opt._random_config(algo)
        values = self.opt._suffix(algo, config)
        payload = {
            f"{algo}__{key}": value
            for key, value in values.items()
            if key in columns
        }
        import json
        parsed = self.opt._parse_llm_config(
            algo, "Thought: x\nAction: " + json.dumps(payload))
        self.assertIsNotNone(parsed)
        self.assertEqual(str(parsed["__choice__"]), algo)
        self.cs.check_configuration(parsed)

    def test_parse_llm_config_rejects_unrelated_keys(self):
        parsed = self.opt._parse_llm_config(
            "random_forest", 'Action: {"not_a_parameter": 1}')
        self.assertIsNone(parsed)

    def test_unknown_alternative_mode_rejected(self):
        with self.assertRaises(ValueError):
            load_hpo_method(
                "LB-MCTS", history=self.history, cs=self.cs,
                exp_config=ExperimentConfig(
                    dataset="toy", task_type="classification",
                    metric="accuracy", random_state=0,
                    method_options={"alternative_mode": "bogus"}))

    def test_fidelity_paper_enables_components(self):
        exp = ExperimentConfig(
            dataset="toy", max_iterations=10, task_type="classification",
            metric="accuracy", random_state=0,
            method_options={"fidelity": "paper", "use_llm": False})
        history = TrialHistory(
            cs=self.cs, seed=0, stop_watch=StopWatch(), exp_config=exp)
        opt = load_hpo_method(
            "LB-MCTS", history=history, cs=self.cs, exp_config=exp,
            training_data=(np.zeros((20, 3)), np.array([0, 1] * 10)))
        self.assertEqual(opt.kernel_mode, "mixed")
        self.assertEqual(opt.stm_similarity, "gp_kernel")
        self.assertEqual(opt.leaf_policy, "paper")
        self.assertTrue(opt.use_algo_prior)
        self.assertGreaterEqual(opt.n_warmup_per_algo, 3)
        # paper 过滤只保留论文 Table 1 的算法；本测试的 3 个都在列表内
        self.assertTrue(set(opt._algos).issubset(set(self.algos)))


if __name__ == "__main__":
    unittest.main()
