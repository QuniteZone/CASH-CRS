"""KTG-CASH v5：全族覆盖（方案 1）与最终选择去偏（方案 2）。

方案 1 的核心断言：覆盖计划必须包含**任务全部可用族**，包括检索队列里
从未出现过的族——这正是 P7' 在 beijing-pm25 / delays_zurich / parkinsons
上从未试到 hist_gradient_boosting 的结构性原因。

方案 2 只输出族约束（``selection_hint``），族内仍由 runner 用
``(loss, log_loss/mae)`` 挑点；这里用合成试验直接验证容差带与支持度规则。
"""
import importlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_ktg_ladder as ladder  # noqa: E402

KTG = importlib.import_module("baselines.hpo.KTG-CASH")
KTGCASH = KTG.KTGCASH
generate = importlib.import_module("baselines.hpo.KTG-CASH.generate")

V5 = {
    "coverage_evals": 22,
    "coverage_family_cap": 0,
    "coverage_all_families": True,
    "exploit_families": 1,
}


class FullFamilyCoverageTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_v5_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _optimizer(self, budget):
        optimizer = ladder.make_optimizer(self.tmpdir, max_iterations=budget,
                                          settings=dict(V5))
        # _resolved_config 由 _ensure_ready 写入；直接调 _ensure_stage2 会读到
        # 空配置并落回 require_llm=true 的默认值。
        optimizer._ensure_ready()
        return optimizer

    def test_plan_covers_every_task_family(self):
        """覆盖计划必须为每个 ConfigSpace 族排一个入口。"""
        optimizer = self._optimizer(40)
        optimizer._ensure_stage2()

        families = optimizer._configspace_families()
        planned = [optimizer._plan_family(item)
                   for item in optimizer._coverage_plan]
        self.assertEqual(set(planned), families,
                         "覆盖计划没有覆盖全部任务族")
        self.assertEqual(len(planned), len(optimizer._coverage_plan))

        synthesized = {item["family"] for item in optimizer._coverage_plan
                       if item.get("kind") == "family"}
        self.assertTrue(synthesized, "队列外的族应被合成，而不是被忽略")
        self.assertNotIn("random_forest", synthesized,
                         "队列里已有的族不应被合成")

    def test_every_family_evaluated_at_least_once(self):
        """跑满覆盖预算后，每个族都至少被评估一次。"""
        optimizer = self._optimizer(40)
        with mock.patch.object(generate, "generate_round",
                               side_effect=AssertionError("不应调用 LLM")):
            for _ in range(40):
                info = optimizer.ask()
                optimizer.tell(info, ladder.TrialValue(
                    cost=ladder.cost_of(info.config)))
            with self.assertRaises(StopIteration):
                optimizer.ask()

        evaluated = {entry["family"] for entry in optimizer._served_candidates}
        self.assertEqual(evaluated, optimizer._configspace_families(),
                         "有任务族从未被评估")
        synthesized = [entry for entry in optimizer._served_candidates
                       if entry.get("action") == "QUEUE"
                       and entry.get("note", "").startswith("全族覆盖")]
        self.assertTrue(synthesized, "应至少有一条合成族入口被执行")
        for entry in synthesized:
            self.assertTrue(entry["config"], "合成配置不得为空")
            self.assertEqual(entry["config"].get("__choice__"),
                             entry["family"])

    def test_legacy_plan_unchanged(self):
        """coverage_all_families=false 时计划与原 v4 完全一致。"""
        optimizer = ladder.make_optimizer(
            self.tmpdir, max_iterations=40,
            settings={"coverage_evals": 12, "coverage_family_cap": 2,
                      "coverage_all_families": False})
        optimizer._ensure_ready()
        optimizer._ensure_stage2()
        self.assertTrue(optimizer._coverage_plan)
        self.assertTrue(all(item.get("kind") == "queue"
                            for item in optimizer._coverage_plan))
        self.assertEqual(optimizer._coverage_order,
                         [item["index"] for item in optimizer._coverage_plan])


class SelectionHintTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_v5_sel_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.optimizer = ladder.make_optimizer(self.tmpdir, max_iterations=10)

    def _hint(self, trials, rule="support", band=0.02):
        self.optimizer._stage2_options = {
            "selection_rule": rule, "selection_band": band}
        self.optimizer._served_candidates = [
            {"cost": cost, "family": family} for cost, family in trials]
        with mock.patch.object(self.optimizer, "_ensure_stage2",
                               return_value=None):
            return self.optimizer.selection_hint()

    def test_argmin_rule_returns_none(self):
        self.assertIsNone(self._hint([(1.0, "a"), (2.0, "b")], rule="argmin"))

    def test_ties_pick_the_best_supported_family(self):
        hint = self._hint([(1.0, "a"), (1.0, "a"), (1.0, "a"), (1.0, "b")])
        self.assertIsNotNone(hint)
        self.assertEqual(hint["family"], "a")
        self.assertEqual(hint["support"]["a"], 3)
        self.assertEqual(hint["tol"], 1.0, "全并列时容差带应退化为最优值")

    def test_band_excludes_worse_families_by_default(self):
        hint = self._hint([(1.0, "a"), (1.0, "a"),
                           (1.04, "b"), (1.04, "b"), (1.04, "b")])
        self.assertEqual(hint["family"], "a", "默认 2% 容差带应排除 4% 劣势的族")
        self.assertNotIn("b", hint["support"])

    def test_wide_band_lets_support_dominate(self):
        hint = self._hint([(1.0, "a"), (1.0, "a"),
                           (1.04, "b"), (1.04, "b"), (1.04, "b")], band=1.0)
        self.assertEqual(hint["family"], "b",
                         "宽容差带下应由支持度最高的族胜出")

    def test_invalid_costs_are_ignored(self):
        hint = self._hint([(float("nan"), "a"), (float("inf"), "a"),
                           (2.0, "b"), (2.0, "b")])
        self.assertEqual(hint["family"], "b")
        self.assertEqual(hint["n_trials"], 2)

    def test_empty_trials_return_none(self):
        self.assertIsNone(self._hint([]))


class SelectionRuleValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_v5_val_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_unknown_rule_is_rejected(self):
        optimizer = ladder.make_optimizer(
            self.tmpdir, max_iterations=10,
            settings={"selection_rule": "bogus"})
        optimizer._ensure_ready()
        with self.assertRaises(ValueError):
            optimizer._ensure_stage2()

    def test_all_families_requires_coverage_budget(self):
        optimizer = ladder.make_optimizer(
            self.tmpdir, max_iterations=10,
            settings={"coverage_all_families": True})
        optimizer._ensure_ready()
        with self.assertRaises(ValueError):
            optimizer._ensure_stage2()


if __name__ == "__main__":
    unittest.main()
