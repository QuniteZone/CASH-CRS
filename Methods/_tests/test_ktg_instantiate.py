"""KTG-CASH 实例化：区间→具体值、条件参数、校验、去重与地形兜底。"""
import importlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ktg_fixture  # noqa: E402

from baselines.core.search_space import build_search_space  # noqa: E402

instantiate = importlib.import_module("baselines.hpo.KTG-CASH.instantiate")
schema = importlib.import_module("baselines.hpo.KTG-CASH.schema")


def candidate(mode="same_family", family="random_forest", base="b1,b0", edits=()):
    return schema.Candidate(
        mode=mode, family=family, landscape_id="source_a|random_forest",
        base_node=base,
        edits=[schema.Edit(*edit) for edit in edits], hypothesis="h")


class InstantiateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_inst_"))
        cls.landscape, _ = ktg_fixture.make_landscape(tmpdir=cls.tmpdir)
        cls.cs = build_search_space(task_type="classification", seed=0)
        cls.block = cls.landscape.activate(
            "random_forest", [("source_a", 0, 0.9)], main_dataset="source_a")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_same_family_move_produces_legal_config(self):
        config, detail = instantiate.instantiate(
            candidate(edits=[("max_depth", "b1", "b2", "E(...)", "reason")]),
            self.block, self.landscape, self.cs, current_combo="b1,b0")
        self.assertIsNotNone(config, detail)
        self.assertEqual(config["__choice__"], "random_forest")
        self.assertEqual(detail["base_node"], "b1,b0")
        combo = self.landscape.combo_from_config(self.block, config)
        self.assertEqual(combo, "b2,b0")

    def test_edit_to_same_bucket_is_rejected(self):
        config, detail = instantiate.instantiate(
            candidate(edits=[("max_depth", "b1", "b1", "E(...)", "")]),
            self.block, self.landscape, self.cs, current_combo="b1,b0")
        self.assertIsNone(config)
        self.assertIn("同一个节点", detail["error"])

    def test_non_bucket_target_is_rejected_without_crashing(self):
        # 实测出现过 LLM 把参数名写进 to（"distance"）：必须降级为
        # "该编辑不可用"，不能抛 ValueError 终止整个数据集。
        config, detail = instantiate.instantiate(
            candidate(edits=[("max_depth", "b1", "distance", "", "")]),
            self.block, self.landscape, self.cs)
        self.assertIsNone(config)
        self.assertIn("max_depth:invalid_bucket", detail["notes"])
        self.assertIn("没有可应用的 edits", detail["error"])

    def test_explore_requires_two_changed_params(self):
        config, detail = instantiate.instantiate(
            candidate(mode="explore",
                      edits=[("max_depth", "b1", "b2", "", "")]),
            self.block, self.landscape, self.cs)
        self.assertIsNone(config)
        self.assertIn("explore", detail["error"])

    def test_unknown_param_leaves_no_edits(self):
        config, detail = instantiate.instantiate(
            candidate(edits=[("not_a_param", "b0", "b1", "", "")]),
            self.block, self.landscape, self.cs)
        self.assertIsNone(config)
        self.assertIn("没有可应用的 edits", detail["error"])
        self.assertIn("not_a_param:unknown_param", detail["notes"])

    def test_duplicate_fingerprint_is_rejected(self):
        first, _ = instantiate.instantiate(
            candidate(edits=[("max_depth", "b1", "b2", "", "")]),
            self.block, self.landscape, self.cs)
        duplicate, detail = instantiate.instantiate(
            candidate(edits=[("max_depth", "b1", "b2", "", "")]),
            self.block, self.landscape, self.cs,
            evaluated={instantiate.fingerprint(first)})
        self.assertIsNone(duplicate)
        self.assertIn("重复", detail["error"])

    def test_cross_family_uses_its_own_block(self):
        xgb = self.landscape.activate("xgboost", [("source_a", 0, 0.9)])
        config, detail = instantiate.instantiate(
            candidate(mode="cross_family", family="xgboost",
                      edits=[("max_depth", "b0", "b1", "", "")]),
            xgb, self.landscape, self.cs)
        self.assertIsNotNone(config, detail)
        self.assertEqual(config["__choice__"], "xgboost")

    def test_family_mismatch_with_task_is_rejected(self):
        regression = ktg_fixture.make_landscape(task_type="classification")[0]
        block = regression.activate("xgboost", [("source_a", 0, 0.9)])
        config, detail = instantiate.instantiate(
            candidate(mode="cross_family", family="ghost",
                      edits=[("max_depth", "b0", "b1", "", "")]),
            block, regression, self.cs)
        self.assertIsNone(config)
        self.assertIn("不支持当前任务", detail["error"])

    def test_deterministic_fallback_takes_best_outgoing_edge(self):
        config, detail = instantiate.deterministic_fallback(
            self.block, self.landscape, self.cs, "b1,b0")
        self.assertIsNotNone(config, detail)
        self.assertEqual(detail["source"], "edge")
        self.assertEqual(detail["base_node"], "b0,b0")  # Δz = 0.9 最大

    def test_deterministic_fallback_skips_evaluated(self):
        first, _ = instantiate.deterministic_fallback(
            self.block, self.landscape, self.cs, "b1,b0")
        second, detail = instantiate.deterministic_fallback(
            self.block, self.landscape, self.cs, "b1,b0",
            {instantiate.fingerprint(first)})
        self.assertIsNotNone(second, detail)
        self.assertNotEqual(instantiate.fingerprint(second),
                            instantiate.fingerprint(first))


if __name__ == "__main__":
    unittest.main()
