"""KTG-CASH 地形层：块加载、激活、复合块、节点定位与邻域。"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ktg_fixture  # noqa: E402


class LandscapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_landscape_"))
        cls.landscape, _ = ktg_fixture.make_landscape(tmpdir=cls.tmpdir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_families_filtered_by_task(self):
        self.assertEqual(sorted(self.landscape.families_for_task()),
                         ["random_forest", "xgboost"])
        self.assertEqual(self.landscape.active_params("random_forest"),
                         ["max_depth", "n_estimators"])
        self.assertFalse(self.landscape.task_ok("unknown_family"))

    def test_activate_single_block(self):
        block = self.landscape.activate(
            "random_forest", [("source_a", 0, 0.9)], main_dataset="source_a")
        self.assertEqual(block["landscape_id"], "source_a|random_forest")
        self.assertFalse(block["composite"])
        self.assertEqual(len(block["nodes"]), 18)
        self.assertEqual(block["main_dataset"], "source_a")

    def test_activate_composite_when_main_block_sparse(self):
        block = self.landscape.activate(
            "random_forest",
            [("source_b", 0, 0.9), ("source_a", 1, 0.8)],
            main_dataset="source_b")
        self.assertTrue(block["composite"])
        self.assertTrue(block["landscape_id"].startswith("composite|"))
        self.assertEqual(block["main_dataset"], "source_b")
        # 两个来源的节点键取并集，权重按记录数归一。
        self.assertEqual(len(block["nodes"]), 18)  # source_b 的 2 个键已在并集内
        weights = sum(source["weight"] for source in block["sources"])
        self.assertAlmostEqual(weights, 1.0, places=3)

    def test_composite_node_is_record_weighted(self):
        block = self.landscape.activate(
            "random_forest",
            [("source_b", 0, 0.9), ("source_a", 1, 0.8)],
            main_dataset="source_b")
        # b0,b0: source_b 20 条 @ -0.2；source_a 10 条 @ -0.4
        expected = (20 * -0.2 + 10 * -0.4) / 30
        self.assertAlmostEqual(block["nodes"]["b0,b0"]["mean_z"], expected, places=6)

    def test_activate_falls_back_to_family_block(self):
        # 队列来源都没有该族块时，退到族内记录最多的单块（不做复合）。
        block = self.landscape.activate("random_forest", [("missing", 0, 0.5)])
        self.assertEqual(block["main_dataset"], "source_b")  # 记录最多
        self.assertFalse(block["composite"])
        self.assertEqual(block["landscape_id"], "source_b|random_forest")

    def test_prior_only_when_family_absent(self):
        landscape = self.landscape
        landscape.families["ghost"] = {"task_types": ["classification"],
                                       "active_params": []}
        try:
            block = landscape.activate("ghost", [])
        finally:
            landscape.families.pop("ghost", None)
        self.assertTrue(block["prior_only"])
        self.assertEqual(block["family"], "ghost")

    def test_combo_from_config_and_nearest_node(self):
        block = self.landscape.activate("random_forest",
                                        [("source_a", 0, 0.9)])
        # 用节点 b1,b0 的区间代表值反推配置，必须落回同一个节点。
        reps = {}
        for param, bucket in block["nodes"]["b1,b0"]["combo"].items():
            spec = self.landscape.spec("random_forest", param)
            reps[param] = spec["numeric"]["representative"][int(bucket[1:])]
        config = {f"random_forest__{name}": value
                  for name, value in reps.items()}
        combo = self.landscape.combo_from_config(block, config)
        self.assertEqual(combo, "b1,b0")
        key, distance = self.landscape.nearest_node(block, combo)
        self.assertEqual((key, distance), ("b1,b0", 0))
        missing, distance = self.landscape.nearest_node(block, "b4,b4")
        self.assertIn(missing, block["nodes"])
        self.assertGreater(distance, 0)

    def test_neighborhood_lists_usable_edges_first(self):
        block = self.landscape.activate("random_forest",
                                        [("source_a", 0, 0.9)])
        edges = self.landscape.neighborhood(block, "b1,b0")
        self.assertTrue(edges)
        self.assertTrue(all(edge["src"] == "b1,b0" for edge in edges))
        self.assertTrue(edges[0]["usable"])
        self.assertTrue(all(edge["src_label"] for edge in edges))

    def test_untested_nodes_are_not_in_block(self):
        block = self.landscape.activate("random_forest",
                                        [("source_a", 0, 0.9)])
        untested = self.landscape.untested_nodes(block, "b2,b0")
        self.assertTrue(untested)
        for entry in untested:
            self.assertNotIn(entry["combo"], block["nodes"])
            self.assertGreaterEqual(entry["distance"], 1)

    def test_dependence_rows_are_task_filtered(self):
        rows = self.landscape.dependence_for(
            "random_forest", ["max_depth", "n_estimators"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["param_j"], "n_estimators")
        regression = ktg_fixture.make_landscape(task_type="regression")[0]
        self.assertEqual(regression.dependence_for(
            "random_forest", ["max_depth", "n_estimators"]), [])
        regression.close()


if __name__ == "__main__":
    unittest.main()
