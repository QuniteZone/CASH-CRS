"""KTG-CASH 运行期契约：预算切分、四模式闭环、地形上下文与审计。

不读真实知识库、不调用 LLM：``StubKTGCASH`` 注入检索队列，地形来自
``ktg_fixture`` 的临时库，LLM 输出由确定性桩函数替代。
"""
import importlib
import json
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
    "n_initial": 10,
    "n_candidates_per_round": 4,
    "shrinkage_lambda": 3.0,
    "composite_k": 3,
    "on_llm_failure": "abort",
    "repair_attempts": 1,
    "require_llm": False,
    "save_prompt": False,
}


def fake_round(context, round_index, expected_modes, *, classification,
               seed=None, prompt_name=None):
    """确定性“LLM”：只读上下文字段，返回合法结构。"""
    blocks = context["blocks"]
    same = blocks[0]
    same_family = same["family"]
    same_base = same.get("current_combo") or next(iter(same["nodes"]))
    same_combo = same["nodes"][same_base]["combo"]
    params = sorted(same_combo)
    candidates = []

    def edit(param_index, offset):
        param = params[param_index % len(params)]
        current = int(str(same_combo[param])[1:])
        target = f"b{(current + 1 + offset + round_index) % 5}"
        return {"param": param, "from": same_combo[param], "to": target,
                "reference": "E(local)", "reason": "test"}

    same_count = expected_modes["same_family"]
    for index in range(same_count):
        coarse = classification and same_count >= 2 and index == same_count - 1
        mode = "same_family_coarse" if coarse else "same_family"
        edits = [edit(0, index), edit(1, index)] if coarse else [edit(0, index)]
        candidates.append({
            "mode": mode, "family": same_family,
            "landscape_id": same["landscape_id"], "base_node": same_base,
            "edits": edits, "hypothesis": "test", "question": "test",
        })
    if expected_modes["cross_family"]:
        cross = blocks[1]
        cross_base = cross.get("current_combo") or next(iter(cross["nodes"]))
        cross_combo = cross["nodes"][cross_base]["combo"]
        cross_params = sorted(cross_combo)
        param = cross_params[round_index % len(cross_params)]
        current = int(str(cross_combo[param])[1:])
        candidates.append({
            "mode": "cross_family", "family": context["pre_specified_family"],
            "landscape_id": cross["landscape_id"], "base_node": cross_base,
            "edits": [{"param": param, "from": cross_combo[param],
                       "to": f"b{(current + 1 + round_index) % 5}",
                       "reference": "P(family)", "reason": "test"}],
            "hypothesis": "test", "question": "test",
        })
    for index in range(expected_modes["explore"]):
        candidates.append({
            "mode": "explore", "family": same_family,
            "landscape_id": same["landscape_id"], "base_node": same_base,
            "edits": [edit(0, index + 2), edit(1, index + 3)],
            "hypothesis": "test", "question": "test",
        })
    return {"round": round_index, "mode": "stub", "error": None, "attempts": [],
            "raw": "", "payload": None,
            "next_family": {"family": "xgboost" if same_family == "random_forest"
                            else "random_forest", "reason": "test"},
            "candidates": [schema_candidate(entry) for entry in candidates]}


def schema_candidate(entry):
    schema = importlib.import_module("baselines.hpo.KTG-CASH.schema")
    return schema.Candidate(
        mode=entry["mode"], family=entry["family"],
        landscape_id=entry["landscape_id"], base_node=entry["base_node"],
        edits=[schema.Edit(param=item["param"],
                           source_bucket=item.get("from"),
                           target_bucket=item.get("to"),
                           reference=item.get("reference", ""),
                           reason=item.get("reason", ""))
               for item in entry["edits"]],
        hypothesis=entry["hypothesis"], question=entry["question"])


class StubKTGCASH(KTGCASH):
    """跳过元特征检索：直接给定 20 条 random_forest 队列配置。"""

    def _ensure_ready(self):
        if self._initialized:
            return
        base = instantiate.family_default("random_forest", self.cs)
        queue = []
        for index in range(20):
            config = dict(base)
            config["random_forest__max_depth"] = 2 + (index * 7) % 18
            config["random_forest__n_estimators"] = 20 + (index * 13) % 200
            queue.append(config)
        self._queue = queue
        self._resolved_config = {"second_stage": dict(SECOND_STAGE)}
        self.recommendation = {
            "recommended_configs": [
                {"queue_index": index,
                 "dataset_name": "source_a" if index % 2 == 0 else "source_b"}
                for index in range(20)],
            "selected_datasets": [{"name": "source_a", "s_sim": 0.9},
                                  {"name": "source_b", "s_sim": 0.8}],
        }
        self._initialized = True


def cost_of(config):
    if config.get("__choice__") != "random_forest":
        return 0.6
    depth = float(config.get("random_forest__max_depth") or 8)
    return abs(math.log2(max(depth, 1.0)) - 3.0) / 6.0


def make_optimizer(tmpdir, max_iterations=50):
    cs = build_search_space(task_type="classification", seed=0)
    exp = ExperimentConfig(
        dataset="stub", task_type="classification", hpo_method="KTG-CASH",
        metric="accuracy", max_iterations=max_iterations, random_state=42)
    paths = ktg_fixture.write_fixture(tmpdir)
    return StubKTGCASH(
        history=None, cs=cs, exp_config=exp,
        raw_training_data=(np.zeros((60, 4)), np.zeros(60)),
        landscape_db_path=str(paths["db"]),
        families_path=str(paths["families"]),
        intervals_path=str(paths["intervals"]),
        family_prior_path=str(tmpdir / "missing_prior.json"),
        family_dependence_path=str(paths["dependence"]),
    )


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_contract_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _run(self, optimizer, budget):
        with mock.patch.object(generate, "generate_round", side_effect=fake_round):
            for _ in range(budget):
                info = optimizer.ask()
                self.assertIsInstance(info, TrialInfo)
                optimizer.tell(info, TrialValue(cost=cost_of(info.config)))
            with self.assertRaises(StopIteration):
                optimizer.ask()

    def test_full_budget_rounds_and_unique_configs(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, 50)

        self.assertEqual(optimizer._served, 50)
        self.assertEqual(len(optimizer._served_candidates), 50)
        self.assertEqual(len(optimizer._evaluated), 50, "重复评估会浪费预算")
        self.assertEqual(optimizer._round_index, 10)

        actions = {}
        for entry in optimizer._served_candidates:
            actions[entry["action"]] = actions.get(entry["action"], 0) + 1
        self.assertEqual(actions.get("INITIAL"), 10)
        for mode in ("SAME_FAMILY", "SAME_FAMILY_COARSE", "CROSS_FAMILY",
                     "EXPLORE"):
            self.assertGreater(actions.get(mode, 0), 0, mode)
        self.assertEqual(sum(actions.values()), 50)

    def test_initial_selection_fills_requested_count(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, 50)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["initial_selection"]["n_selected"], 10)
        self.assertEqual(len(audit["rounds"]), 10)
        self.assertEqual(audit["llm_calls"], 10)
        self.assertEqual(len(audit["trials"]), 50)

    def test_task_layer_and_activations_are_audited(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, 50)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertGreater(audit["task_layer"]["n_evaluations"], 0)
        self.assertTrue(audit["activations"])
        self.assertIn("db", audit["landscape"])
        # 任务层只在内存里：地形块对象本身没有被写回。
        first = audit["activations"][0]
        self.assertTrue(first["landscape_id"])
        self.assertIsNotNone(optimizer.recommendation.get(
            "second_stage_config_optimization"))
        json.dumps(audit, ensure_ascii=False, allow_nan=False)

    def test_smaller_budget_recomputes_rounds(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=30)
        self._run(optimizer, 30)
        self.assertEqual(optimizer._round_index, 5)  # 10 + 5×4 = 30
        self.assertEqual(len(optimizer._served_candidates), 30)

    def test_selected_configs_are_unique_and_legal(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, 50)
        configs = [entry["config"] for entry in optimizer._served_candidates]
        fingerprints = {json.dumps(config, sort_keys=True, default=str)
                        for config in configs}
        self.assertEqual(len(fingerprints), 50)
        for config in configs:
            self.assertIn("__choice__", config)


if __name__ == "__main__":
    unittest.main()
