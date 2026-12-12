"""KTG-CASH v6：FREE（LLM 直接写完整配置）通道的契约。

不读真实知识库、不调用 LLM：检索队列由桩注入，``generate_free`` 用确定性
桩函数替代。检验三件事：

1. 预算切分：50 = 10 初始 + 12 覆盖 + 24 FREE + 4 确定性；
2. 提议构造：类别/整数/浮点值合法化、条件参数开关、未知参数作废；
3. 失败回退：提议不可执行时该名额退回确定性算子，不消耗额外评估。
"""
import importlib
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ktg_fixture  # noqa: E402

from baselines.core.search_space import build_search_space  # noqa: E402
from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue  # noqa: E402

KTG = importlib.import_module("baselines.hpo.KTG-CASH")
KTGCASH = KTG.KTGCASH
generate = importlib.import_module("baselines.hpo.KTG-CASH.generate")
instantiate = importlib.import_module("baselines.hpo.KTG-CASH.instantiate")

SECOND_STAGE = {
    "policy": "queue_ladder",
    "n_initial": 10,
    "n_queue_per_round": 4,
    "n_perturb_per_round": 1,
    "n_candidates_per_round": 5,
    "n_terrain_per_round": 0,
    "coverage_evals": 12,
    "coverage_family_cap": 0,
    "exploit_families": 1,
    "enable_joint": False,
    "scale_first": True,
    "enable_recombine": False,
    "queue_limit": None,
    "n_free": 24,
    "free_families": 2,
    "free_first": True,
    "free_temperature": 0.8,
    "shrinkage_lambda": 3.0,
    "composite_k": 3,
    "on_llm_failure": "abort",
    "repair_attempts": 0,
    "require_llm": False,
    "save_prompt": False,
}


class StubKTGCASH(KTGCASH):
    """跳过元特征检索：直接给定 24 条队列配置（两族交替）。"""

    # 构造后再赋值：dataclass 的 __init__ 不接受未声明的字段。
    stage_override = None

    def _ensure_ready(self):
        if self._initialized:
            return
        families = ("random_forest", "xgboost")
        queue = []
        for index in range(24):
            family = families[index % 2]
            config = dict(instantiate.family_default(family, self.cs))
            config[f"{family}__n_estimators"] = 20 + 7 * index
            queue.append(config)
        self._queue = queue
        self._queue_sources = [f"source_{'ab'[index % 2]}" for index in range(24)]
        self._resolved_config = {
            "second_stage": dict(self.stage_override or SECOND_STAGE)}
        self.recommendation = {
            "recommended_configs": [
                {"queue_index": index, "dataset_name": self._queue_sources[index]}
                for index in range(24)],
            "selected_datasets": [{"name": "source_a", "s_sim": 0.9},
                                  {"name": "source_b", "s_sim": 0.8}],
        }
        self._initialized = True


def cost_of(config):
    family = config.get("__choice__")
    count = float(config.get(f"{family}__n_estimators") or 100)
    return abs(math.log2(max(count, 1.0)) - 7.0) / 10.0


def free_stub(context, call_index, *, temperature=None, seed=None):
    """确定性“LLM”：在上下文允许的第一个族里写一条完整配置。"""
    family = context["families"][0]["family"]
    return {
        "call": call_index, "mode": "free", "error": None, "raw": "",
        "attempts": [], "next_family": None,
        # 取值刻意远离队列里的 20–181，避免撞上已评估配置被判为重复。
        "payload": {"family": family,
                    "hyperparameters": {"n_estimators": 1000 + call_index}},
    }


def bad_free_stub(context, call_index, *, temperature=None, seed=None):
    """模拟 LLM 写了不存在的参数：整条提议应被作废。"""
    family = context["families"][0]["family"]
    return {
        "call": call_index, "mode": "free", "error": None, "raw": "",
        "attempts": [], "next_family": None,
        "payload": {"family": family,
                    "hyperparameters": {"not_a_real_parameter": 1}},
    }


def make_optimizer(tmpdir, max_iterations=50, **stage_overrides):
    cs = build_search_space(task_type="classification", seed=0)
    exp = ExperimentConfig(
        dataset="stub", task_type="classification", hpo_method="KTG-CASH",
        metric="accuracy", max_iterations=max_iterations, random_state=42)
    paths = ktg_fixture.write_fixture(tmpdir)
    stage = dict(SECOND_STAGE)
    stage.update(stage_overrides)
    optimizer = StubKTGCASH(
        history=None, cs=cs, exp_config=exp,
        raw_training_data=(np.zeros((60, 4)), np.zeros(60)),
        landscape_db_path=str(paths["db"]),
        families_path=str(paths["families"]),
        intervals_path=str(paths["intervals"]),
        family_prior_path=str(tmpdir / "missing_prior.json"),
        family_dependence_path=str(paths["dependence"]),
    )
    optimizer.stage_override = stage
    return optimizer


class FreeBudgetTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_free_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _run(self, optimizer, stub, budget=50):
        with mock.patch.object(generate, "generate_free", side_effect=stub):
            for _ in range(budget):
                info = optimizer.ask()
                self.assertIsInstance(info, TrialInfo)
                optimizer.tell(info, TrialValue(cost=cost_of(info.config)))
            with self.assertRaises(StopIteration):
                optimizer.ask()

    def test_budget_split_10_12_24_4(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, free_stub)

        actions = {}
        for entry in optimizer._served_candidates:
            actions[entry["action"]] = actions.get(entry["action"], 0) + 1
        self.assertEqual(actions.get("INITIAL"), 10, actions)
        self.assertEqual(actions.get("QUEUE"), 12, actions)
        self.assertEqual(actions.get("FREE"), 24, actions)
        deterministic = sum(count for action, count in actions.items()
                            if action not in {"INITIAL", "QUEUE", "FREE"})
        self.assertEqual(deterministic, 4, actions)
        self.assertEqual(sum(actions.values()), 50)
        self.assertEqual(len(optimizer._evaluated), 50, "重复评估会浪费预算")

    def test_free_diagnostics_record_every_call(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, free_stub)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["progress"]["free_served"], 24)
        self.assertEqual(audit["progress"]["free_quota"], 24)
        self.assertEqual(audit["free_status"].get("accepted"), 24)
        self.assertEqual(len(audit["free_changed"]), 24)
        # 每条提议都改了 n_estimators，且相对当前最优是同族内的多点改动。
        self.assertTrue(all(value >= 1 for value in audit["free_changed"]))

    def test_unexecutable_proposal_falls_back_without_extra_evaluation(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=20, n_free=8)
        self._run(optimizer, bad_free_stub, budget=20)
        actions = {}
        for entry in optimizer._served_candidates:
            actions[entry["action"]] = actions.get(entry["action"], 0) + 1
        self.assertEqual(actions.get("FREE", 0), 0, actions)
        self.assertEqual(sum(actions.values()), 20)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["free_status"].get("invalid_config"),
                         audit["progress"]["free_served"])


class FreeConfigBuildTest(unittest.TestCase):
    """直接检验 ``_build_free_config`` 的合法化规则。"""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_free_build_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.optimizer = make_optimizer(self.tmpdir)

    def test_numeric_values_are_clamped_into_range(self):
        config = self.optimizer._build_free_config(
            "random_forest", {"n_estimators": 10 ** 6,
                              "min_samples_leaf": -5})
        self.assertIsNotNone(config)
        hp = self.optimizer.cs["random_forest__n_estimators"]
        self.assertLessEqual(config["random_forest__n_estimators"], hp.upper)
        leaf = self.optimizer.cs["random_forest__min_samples_leaf"]
        self.assertEqual(config["random_forest__min_samples_leaf"], leaf.lower)

    def test_unknown_parameter_rejects_the_proposal(self):
        self.assertIsNone(self.optimizer._build_free_config(
            "random_forest", {"nope": 1}))

    def test_conditional_parameter_guard_is_opened(self):
        config = self.optimizer._build_free_config(
            "random_forest", {"max_depth": 7})
        self.assertIsNotNone(config)
        self.assertEqual(config["random_forest__max_depth"], 7)
        self.assertEqual(config["random_forest__max_depth_mode"], "value")

    def test_max_features_uses_fraction_guard(self):
        # max_features 只有 fraction 口径，写 "value" 会让改动被静默丢弃。
        config = self.optimizer._build_free_config(
            "random_forest", {"max_features": 0.4})
        self.assertIsNotNone(config)
        self.assertEqual(config["random_forest__max_features_mode"], "fraction")
        self.assertAlmostEqual(config["random_forest__max_features"], 0.4)

    def test_unprefixed_drops_guard_switches(self):
        config = {"__choice__": "random_forest",
                  "random_forest__max_depth": 7,
                  "random_forest__max_depth_mode": "value",
                  "random_forest__n_estimators": 300,
                  "xgboost__n_estimators": 100}
        view = self.optimizer._unprefixed("random_forest", config)
        self.assertEqual(view, {"max_depth": 7, "n_estimators": 300})

    def test_out_of_range_positive_value_is_rejected_not_clamped(self):
        # 对数参数给 0 无法合法化（裁剪后没有意义），整条提议作废。
        self.assertIsNone(self.optimizer._build_free_config(
            "xgboost", {"learning_rate": 0}))


if __name__ == "__main__":
    unittest.main()
