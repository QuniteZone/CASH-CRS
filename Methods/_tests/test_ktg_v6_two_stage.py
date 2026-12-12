"""KTG-CASH v6（两阶段 50/50）契约：Stage A 全队列 + 晋级门。

不读真实知识库、不调用 LLM：检索队列由桩注入（50 条），``generate_free``
用确定性桩函数替代。检验五条不变量（设计文档 §7.3）：

1. Stage A 恰好 50 槽，且全部来自队列（INITIAL 10 + QUEUE 40），不插 FREE；
2. Stage B 恰好 50 槽 = 40 FREE + 10 确定性算子；
3. ``selection_gate`` 的 floor 就是 Stage A 内的最小验证损失；
4. 分类 ``promotion_margin`` 生效、回归自动按 0（门控返回 None）；
5. ``second_stage.engine`` 选择引擎：v6 → KTGV6，缺省/p7 → KTGCASH。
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
from baselines.hpo import load_hpo_method  # noqa: E402

KTG = importlib.import_module("baselines.hpo.KTG-CASH")
KTGV6 = importlib.import_module("baselines.hpo.KTG-CASH-v6").KTGV6
generate = importlib.import_module("baselines.hpo.KTG-CASH.generate")
instantiate = importlib.import_module("baselines.hpo.KTG-CASH.instantiate")

QUEUE_SIZE = 50

SECOND_STAGE = {
    "policy": "queue_ladder",
    "n_initial": 10,
    "n_queue_per_round": 5,
    "n_perturb_per_round": 0,
    "n_candidates_per_round": 5,
    "n_terrain_per_round": 0,
    "coverage_evals": 0,
    "coverage_family_cap": 0,
    "exploit_families": 1,
    "enable_joint": True,
    "joint_after_scale": True,
    "joint_order": "DEPTH,REG,CAPACITY",
    "scale_first": True,
    "enable_recombine": False,
    "queue_limit": None,
    "n_free": 40,
    "free_families": 5,
    "free_first": True,
    "free_temperature": 0.8,
    "shrinkage_lambda": 3.0,
    "composite_k": 3,
    "on_llm_failure": "abort",
    "repair_attempts": 0,
    "require_llm": False,
    "save_prompt": False,
    "promotion_margin": 0.02,
}


class StubKTGV6(KTGV6):
    """跳过元特征检索：直接给定 50 条队列配置（两族交替）。"""

    stage_override = None
    task_type = "classification"

    def _ensure_ready(self):
        if self._initialized:
            return
        families = ("random_forest", "xgboost")
        queue = []
        for index in range(QUEUE_SIZE):
            family = families[index % 2]
            config = dict(instantiate.family_default(family, self.cs))
            config[f"{family}__n_estimators"] = 20 + 7 * index
            queue.append(config)
        self._queue = queue
        self._queue_sources = [f"source_{'ab'[index % 2]}"
                               for index in range(QUEUE_SIZE)]
        self._resolved_config = {
            "second_stage": dict(self.stage_override or SECOND_STAGE)}
        self.recommendation = {
            "recommended_configs": [
                {"queue_index": index,
                 "dataset_name": self._queue_sources[index]}
                for index in range(QUEUE_SIZE)],
            "selected_datasets": [{"name": "source_a", "s_sim": 0.9},
                                  {"name": "source_b", "s_sim": 0.8}],
        }
        self._initialized = True


def cost_of(config):
    family = config.get("__choice__")
    count = float(config.get(f"{family}__n_estimators") or 100)
    return abs(math.log2(max(count, 1.0)) - 7.0) / 10.0


def free_stub(context, call_index, *, temperature=None, seed=None):
    """确定性“LLM”：写一条远离队列取值的配置，保证不被判重复。"""
    family = context["families"][0]["family"]
    return {
        "call": call_index, "mode": "free", "error": None, "raw": "",
        "attempts": [], "next_family": None,
        # 取值刻意远离队列里的 20–356，避免撞上已评估配置被判为重复；
        # 同时留在 n_estimators 的上界内，否则会被判非法。
        "payload": {"family": family,
                    "hyperparameters": {"n_estimators": 700 + call_index}},
    }


def make_optimizer(tmpdir, max_iterations=100, task_type="classification",
                   **stage_overrides):
    cs = build_search_space(task_type=task_type, seed=0)
    exp = ExperimentConfig(
        dataset="stub", task_type=task_type, hpo_method="KTG-CASH",
        metric="accuracy" if task_type == "classification" else "mse",
        max_iterations=max_iterations, random_state=42)
    paths = ktg_fixture.write_fixture(tmpdir)
    stage = dict(SECOND_STAGE)
    stage.update(stage_overrides)
    optimizer = StubKTGV6(
        history=None, cs=cs, exp_config=exp,
        raw_training_data=(np.zeros((60, 4)), np.zeros(60)),
        landscape_db_path=str(paths["db"]),
        families_path=str(paths["families"]),
        intervals_path=str(paths["intervals"]),
        family_prior_path=str(tmpdir / "missing_prior.json"),
        family_dependence_path=str(paths["dependence"]),
    )
    optimizer.stage_override = stage
    # 让 _resolved_config 立即可读（promotion_margin 依赖它）。
    optimizer._ensure_ready()
    return optimizer


class V6TwoStageTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_v6_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _run(self, optimizer, budget=100, stub=free_stub):
        with mock.patch.object(generate, "generate_free", side_effect=stub):
            for _ in range(budget):
                info = optimizer.ask()
                self.assertIsInstance(info, TrialInfo)
                optimizer.tell(info, TrialValue(cost=cost_of(info.config)))
            with self.assertRaises(StopIteration):
                optimizer.ask()

    # ── 1 & 2：预算形状 ───────────────────────────────────────────
    def test_budget_shape_50_stage_a_then_50_stage_b(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer)

        actions = {}
        for entry in optimizer._served_candidates:
            actions[entry["action"]] = actions.get(entry["action"], 0) + 1
        self.assertEqual(actions.get("INITIAL"), 10, actions)
        self.assertEqual(actions.get("QUEUE"), 40, actions)
        self.assertEqual(actions.get("FREE"), 40, actions)
        deterministic = sum(count for action, count in actions.items()
                            if action not in {"INITIAL", "QUEUE", "FREE"})
        self.assertEqual(deterministic, 10, actions)
        self.assertEqual(sum(actions.values()), 100)
        self.assertEqual(len(optimizer._evaluated), 100, "重复评估会浪费预算")

    def test_first_50_slots_are_queue_only(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer)
        first = [entry["action"] for entry in optimizer._served_candidates[:50]]
        self.assertTrue(set(first) <= {"INITIAL", "QUEUE"},
                        f"Stage A 混入了非队列动作: {sorted(set(first))}")
        rest = [entry["action"] for entry in optimizer._served_candidates[50:]]
        self.assertEqual(rest.count("FREE"), 40, rest)
        self.assertEqual(len(rest), 50)
        # Stage A 必须覆盖**全部** 50 条队列条目（这正是 v6 的语义）。
        queue_fingerprints = {
            optimizer._fingerprint(dict(config)) for config in optimizer._queue
        }
        stage_a_fingerprints = {
            optimizer._fingerprint(dict(entry["config"]))
            for entry in optimizer._served_candidates[:50]
        }
        self.assertEqual(len(queue_fingerprints), QUEUE_SIZE)
        self.assertEqual(stage_a_fingerprints, queue_fingerprints)

    # ── 3：晋级门下界 ─────────────────────────────────────────────
    def test_gate_floor_is_best_stage_a_cost(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer)
        gate = optimizer.selection_gate()
        self.assertIsNotNone(gate)
        self.assertEqual(gate["n_stage_a"], 50)
        stage_a = optimizer._served_candidates[:50]
        expected = min(float(entry["cost"]) for entry in stage_a)
        self.assertAlmostEqual(gate["floor_cost"], expected, places=12)
        self.assertEqual(float(gate["floor_cost"]),
                         min(float(entry["cost"]) for entry in stage_a))
        self.assertIn(gate["floor_slot"],
                      {entry["slot"] for entry in stage_a})
        self.assertGreater(gate["margin"], 0.0)

    def test_gate_diagnostics_written(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer)
        audit = optimizer.diagnostics.get("promotion_gate")
        self.assertIsNotNone(audit)
        self.assertEqual(audit["n_stage_a"], 50)
        self.assertIn("floor_cost", audit)
        self.assertIn("promotion_gate", optimizer.recommendation)

    # ── 4：回归不门控 ────────────────────────────────────────────
    def test_regression_margin_disabled(self):
        optimizer = make_optimizer(self.tmpdir, task_type="regression")
        self.assertEqual(optimizer.promotion_margin, 0.0)
        # 没有 _ensure_stage2 之外的副作用：直接读属性即可。
        self.assertIsNone(optimizer.selection_gate())

    def test_margin_validation(self):
        optimizer = make_optimizer(self.tmpdir)
        stage = optimizer._resolved_config["second_stage"]
        stage["promotion_margin"] = -0.1
        with self.assertRaises(ValueError):
            _ = optimizer.promotion_margin
        stage["promotion_margin"] = "x"
        with self.assertRaises(ValueError):
            _ = optimizer.promotion_margin

    # ── 5：引擎选择 ──────────────────────────────────────────────
    def test_engine_switch(self):
        cs = build_search_space(task_type="classification", seed=0)
        paths = ktg_fixture.write_fixture(self.tmpdir)
        shared = dict(
            landscape_db_path=str(paths["db"]),
            families_path=str(paths["families"]),
            intervals_path=str(paths["intervals"]),
            family_prior_path=str(self.tmpdir / "missing_prior.json"),
            family_dependence_path=str(paths["dependence"]),
        )

        def build(engine):
            config = {"second_stage": dict(SECOND_STAGE)}
            if engine is not None:
                config["second_stage"]["engine"] = engine
            # 地形库路径走构造器字段（method_options 会按 dataclass 字段过滤）。
            options = {"config": config, **shared}
            exp = ExperimentConfig(
                dataset="stub", task_type="classification",
                hpo_method="KTG-CASH", max_iterations=100, random_state=42,
                method_options=options)
            return load_hpo_method(
                "KTG-CASH", history=None, cs=cs, exp_config=exp,
                raw_training_data=(np.zeros((60, 4)), np.zeros(60)))

        self.assertIsInstance(build("v6"), KTGV6)
        self.assertIsInstance(build(None), KTG.KTGCASH)
        self.assertIsInstance(build("p7"), KTG.KTGCASH)
        with self.assertRaises(ValueError):
            build("v9")


if __name__ == "__main__":
    unittest.main()
