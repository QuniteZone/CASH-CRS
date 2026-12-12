"""QG-CASH v2：开关的契约测试。

重点不是“新功能看起来对”，而是两件事：

1. **默认值等价**：所有 v2 开关保持缺省时，预算形状、槽位序列、队列补位
   数量与 V5-C 完全一致——否则旧实验不能再作为对照。
2. **每个开关可独立开关**：周期覆盖、队列补位、补位耐心、族覆盖规则、
   选择口径各自有确定性断言，消融实验才有意义。
"""
import dataclasses
import importlib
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
import test_qg_cash_contract as contract  # noqa: E402

from baselines.core.search_space import build_search_space  # noqa: E402
from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue  # noqa: E402

V2 = importlib.import_module("baselines.hpo.QG-CASH-v2")
QGCASHV2 = V2.QGCASHV2
qg_generate = importlib.import_module("baselines.hpo.QG-CASH.generate")
qg_slots = importlib.import_module("baselines.hpo.QG-CASH.slots")

BASE = dict(contract.SECOND_STAGE)
# V5-C 的等价配置：所有 v2 开关都取缺省值。
LEGACY = dict(BASE, queue_slots=0, selection_mode="loss_first",
              switch_rule="any", exploit_anchor="best", family_cap=0.0)


class StubV2(QGCASHV2):
    """与 test_qg_cash_contract.StubQGCASH 相同的桩（两族 × 40 条队列）。"""

    stage_override = None
    queue_size = 40

    def _ensure_ready(self):
        if self._initialized:
            return
        families = ("random_forest", "xgboost")
        instantiate = importlib.import_module("baselines.hpo.QG-CASH.instantiate")
        queue = []
        for index in range(self.queue_size):
            family = families[index % 2]
            config = dict(instantiate.family_default(family, self.cs))
            config[f"{family}__n_estimators"] = 20 + 3 * index
            queue.append(config)
        self._queue = queue
        self._queue_sources = [f"source_{'ab'[index % 2]}"
                               for index in range(self.queue_size)]
        self._resolved_config = {
            "second_stage": dict(self.stage_override or LEGACY)}
        self.recommendation = {
            "recommended_configs": [
                {"queue_index": index, "dataset_name": self._queue_sources[index]}
                for index in range(self.queue_size)],
            "selected_datasets": [{"name": "source_a", "s_sim": 0.9},
                                  {"name": "source_b", "s_sim": 0.8}],
        }
        self._qg_family_cache = list(families)
        self._initialized = True


def make_v2(tmpdir, max_iterations=100, task_type="classification", **overrides):
    cs = build_search_space(task_type=task_type, seed=0)
    exp = ExperimentConfig(
        dataset="stub", task_type=task_type, hpo_method="QG-CASH-V2",
        metric="accuracy", max_iterations=max_iterations, random_state=42)
    paths = ktg_fixture.write_fixture(tmpdir)
    stage = dict(LEGACY)
    stage.update(overrides)
    # 同名参数同时给构造器（走 __post_init__ 校验）与 YAML（走
    # _stage2_settings）：两条入口都要能被单测覆盖。
    names = {field.name for field in dataclasses.fields(QGCASHV2)}
    names |= {"recent_window", "queue_reference", "family_top",
              "explore_novelty"}
    direct = {key: value for key, value in overrides.items() if key in names}
    optimizer = StubV2(
        history=None, cs=cs, exp_config=exp,
        raw_training_data=(np.zeros((60, 4)), np.zeros(60)),
        landscape_db_path=str(paths["db"]),
        families_path=str(paths["families"]),
        intervals_path=str(paths["intervals"]),
        family_prior_path=str(tmpdir / "missing_prior.json"),
        family_dependence_path=str(paths["dependence"]),
        **direct,
    )
    optimizer.stage_override = stage
    return optimizer


def flat_best_stub(context, call_index, *, temperature=None, seed=None,
                   validate=None):
    """每次都写 n_estimators=128（cost 恒为 0），其余参数保证 85 次内不重复。

    只固定成本驱动项；另外三项随 call 变化（explore 槽要求与最优至少差
    3 个参数），组合周期长于生成预算，避免重复配置触发队列兜底而污染
    “补位槽计数”这件事的断言。
    """
    family = context["allowed_families"][0]
    params = {"n_estimators": 128,
              "max_depth": 10 + call_index % 40}
    if family == "random_forest":
        params["min_samples_leaf"] = 1 + call_index % 180
        params["min_samples_split"] = 2 + call_index % 120
    else:
        params["subsample"] = 0.9 - (call_index % 9) * 0.05
        params["colsample_bytree"] = 0.5 + (call_index % 5) * 0.1
    payload = {"family": family, "hyperparameters": params}
    config, _, errors = contract._accept(validate, payload)
    return {"call": call_index, "mode": "free", "error": None, "raw": "",
            "attempts": [], "payload": payload, "config": config,
            "errors": errors}


def run_all(optimizer, stub, budget=100):
    with mock.patch.object(qg_generate, "generate_free", side_effect=stub):
        for _ in range(budget):
            info = optimizer.ask()
            assert isinstance(info, TrialInfo)
            optimizer.tell(info, TrialValue(
                cost=contract.cost_of(info.config)))
        with_raises = False
        try:
            optimizer.ask()
        except StopIteration:
            with_raises = True
        assert with_raises, "预算耗尽后必须 StopIteration"


def counts(optimizer):
    result = {}
    for entry in optimizer._served_candidates:
        result[entry["action"]] = result.get(entry["action"], 0) + 1
    return result


class LegacyEquivalenceTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_v2_legacy_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_defaults_reproduce_v5c_budget_and_slots(self):
        optimizer = make_v2(self.tmpdir)
        run_all(optimizer, contract.good_stub)
        got = counts(optimizer)
        self.assertEqual(got.get("INITIAL"), 15, got)
        self.assertEqual(got.get("FREE"), 85, got)
        self.assertEqual(got.get("QUEUE", 0), 0, got)
        types = [entry["slot"] for entry in optimizer._free_log]
        self.assertEqual(types,
                         (list(qg_slots.CYCLE_CLASSIFICATION) * 17)[:85])
        self.assertIsNone(optimizer.selection_policy())

    def test_regression_defaults_use_v5c_three_one_one(self):
        optimizer = make_v2(self.tmpdir, task_type="regression")
        run_all(optimizer, contract.good_stub)
        types = [entry["slot"] for entry in optimizer._free_log]
        self.assertEqual(types, (list(qg_slots.CYCLE_REGRESSION) * 17)[:85])


class CycleOverrideTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_v2_cycle_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_classification_cycle_can_be_switched_to_three_one_one(self):
        optimizer = make_v2(self.tmpdir, cycle_classification="3:1:1")
        run_all(optimizer, contract.good_stub)
        types = [entry["slot"] for entry in optimizer._free_log]
        self.assertEqual(types, (list(qg_slots.CYCLE_REGRESSION) * 17)[:85])
        self.assertEqual(types.count("exploit"), 51)
        self.assertEqual(types.count("switch"), 17)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["slot_policy"]["cycle"],
                         list(qg_slots.CYCLE_REGRESSION))
        self.assertEqual(audit["slot_policy"]["source"], "v2 override")

    def test_explicit_symbol_list_is_accepted(self):
        optimizer = make_v2(
            self.tmpdir,
            cycle_classification=["exploit", "exploit", "switch", "explore"])
        run_all(optimizer, contract.good_stub)
        types = [entry["slot"] for entry in optimizer._free_log]
        self.assertEqual(types[:8],
                         ["exploit", "exploit", "switch", "explore"] * 2)

    def test_unknown_ratio_and_symbol_are_rejected(self):
        with self.assertRaises(ValueError):
            V2.parse_cycle("4:1:1", "classification")
        with self.assertRaises(ValueError):
            V2.parse_cycle(["exploit", "nope"], "classification")
        with self.assertRaises(ValueError):
            make_v2(self.tmpdir, cycle_classification="4:1:1")


class QueueSlotTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_v2_queue_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_queue_slots_carve_from_generation_budget(self):
        optimizer = make_v2(self.tmpdir, queue_slots=10)
        run_all(optimizer, contract.good_stub)
        got = counts(optimizer)
        self.assertEqual(got.get("INITIAL"), 15, got)
        self.assertEqual(got.get("QUEUE"), 10, got)
        self.assertEqual(got.get("FREE"), 75, got)
        self.assertEqual(sum(got.values()), 100, got)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["queue_slots"]["used"], 10)
        self.assertEqual(audit["queue_slots"]["planned"], 10)
        self.assertFalse(audit["queue_slots"]["closed"])
        # 补位取的是“尚未评估”的队列条目，不是重复评估。
        self.assertEqual(len(optimizer._evaluated), 100)
        # 总生成槽仍是 85（10 补位 + 75 LLM）。
        self.assertEqual(optimizer._free_served
                         + optimizer._qg_queue_slots_used, 85)

    def test_zero_queue_slots_keep_v5c_shape(self):
        optimizer = make_v2(self.tmpdir, queue_slots=0)
        run_all(optimizer, contract.good_stub)
        got = counts(optimizer)
        self.assertEqual(got.get("QUEUE", 0), 0, got)
        self.assertEqual(got.get("FREE"), 85, got)

    def test_patience_closes_queue_and_returns_slots_to_llm(self):
        optimizer = make_v2(self.tmpdir, queue_slots=20,
                            queue_slot_patience=3, explore_novelty=0)
        run_all(optimizer, flat_best_stub)
        got = counts(optimizer)
        # 第一条 FREE 就把 cost 打到 0，此后队列补位不可能刷新最优。
        self.assertEqual(got.get("QUEUE"), 3, got)
        self.assertEqual(got.get("FREE"), 82, got)
        self.assertEqual(sum(got.values()), 100, got)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertTrue(audit["queue_slots"]["closed"])
        self.assertLess(audit["queue_slots"]["used"], 20)

    def test_queue_slot_plan_is_spread_and_within_budget(self):
        even = V2.QGCASHV2._build_queue_plan(10, 85, "even")
        late = V2.QGCASHV2._build_queue_plan(10, 85, "late")
        self.assertEqual(len(even), 10)
        self.assertEqual(len(late), 10)
        self.assertTrue(all(1 <= p <= 85 for p in even + late))
        self.assertLess(max(even), max(late), "late 应更靠后")
        self.assertTrue(all(p > 42 for p in late))


class FamilyRuleTest(unittest.TestCase):
    def test_least_evaluated_keeps_only_the_starved_families(self):
        allowed = ["catboost", "lightgbm", "extra_trees", "adaboost"]
        counts = {"catboost": 1, "lightgbm": 29, "extra_trees": 1,
                  "adaboost": 17}
        self.assertEqual(V2.least_evaluated(allowed, counts),
                         ["catboost", "extra_trees"])

    def test_family_cap_removes_saturated_families(self):
        allowed = ["lightgbm", "extra_trees"]
        # cap×served = 30：lightgbm 31 次触顶，extra_trees 仍有名额。
        counts = {"lightgbm": 31, "extra_trees": 2}
        kept = V2.apply_family_cap(allowed, counts,
                                   ["lightgbm", "extra_trees", "xgboost"],
                                   0.3, served=100)
        self.assertEqual(kept, ["extra_trees"])

    def test_family_cap_falls_back_to_least_evaluated_when_all_saturated(self):
        allowed = ["lightgbm", "xgboost"]
        counts = {"lightgbm": 40, "xgboost": 40, "extra_trees": 2}
        kept = V2.apply_family_cap(allowed, counts,
                                   ["lightgbm", "xgboost", "extra_trees"],
                                   0.3, served=100)
        self.assertEqual(kept, ["extra_trees"])

    def test_family_cap_disabled_is_a_no_op(self):
        allowed = ["lightgbm", "xgboost"]
        counts = {"lightgbm": 40, "xgboost": 10}
        self.assertEqual(
            V2.apply_family_cap(allowed, counts, allowed, 0.0, 100), allowed)


class AnchorTest(unittest.TestCase):
    def test_queue_anchor_picks_the_best_queue_derived_config(self):
        tmpdir = Path(tempfile.mkdtemp(prefix="qg_v2_anchor_"))
        self.addCleanup(shutil.rmtree, tmpdir, True)
        optimizer = make_v2(tmpdir)
        optimizer._served_candidates = [
            {"action": "INITIAL", "family": "random_forest", "slot": "T0",
             "cost": 0.30, "config": {"__choice__": "random_forest"}},
            {"action": "FREE", "family": "xgboost", "slot": "T1",
             "cost": 0.10, "config": {"__choice__": "xgboost"}},
            {"action": "QUEUE", "family": "xgboost", "slot": "T2",
             "cost": 0.20, "config": {"__choice__": "xgboost"}},
        ]
        best = optimizer._qg_queue_best()
        self.assertEqual(best["cost"], 0.20)
        self.assertEqual(best["slot"], "T2")


class SelectionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_v2_select_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_legacy_mode_does_not_claim_a_policy(self):
        optimizer = make_v2(self.tmpdir, selection_mode="loss_first")
        run_all(optimizer, contract.good_stub)
        self.assertIsNone(optimizer.selection_policy())

    def test_one_se_and_logloss_modes_are_reported(self):
        for mode in ("one_se", "logloss_first"):
            # 每个模式一个独立 fixture 目录：知识库文件不能重复建表。
            tmpdir = Path(tempfile.mkdtemp(prefix=f"qg_v2_{mode}_"))
            self.addCleanup(shutil.rmtree, tmpdir, True)
            optimizer = make_v2(tmpdir, selection_mode=mode)
            run_all(optimizer, contract.good_stub)
            self.assertEqual(optimizer.selection_policy()["rule"], mode)

    def test_unknown_selection_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            make_v2(self.tmpdir, selection_mode="magic")

    def test_yaml_typo_is_rejected_at_stage2_instead_of_silently_ignored(self):
        # YAML 才是真实实验的入口：写错必须当场报错，不能悄悄退回 V5-C。
        optimizer = make_v2(self.tmpdir)
        optimizer.stage_override = dict(LEGACY, switch_rule="least_evaluted")
        optimizer._ensure_ready()
        with self.assertRaises(ValueError):
            optimizer._ensure_stage2()


class TwoPhaseBudgetTest(unittest.TestCase):
    """T 两段式：整条 CASH-CRS 队列先评估完，再进入 LLM。"""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_v2_two_phase_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _optimizer(self, queue_size: int, **overrides):
        optimizer = make_v2(self.tmpdir, n_initial=50, n_free=50,
                            warm_mode="full_queue", **overrides)
        # 桩的队列长度在第一次 ask 前才被读取，这里按测试需要设定。
        optimizer.queue_size = queue_size
        return optimizer

    def test_full_queue_is_evaluated_before_any_llm_call(self):
        optimizer = self._optimizer(50)
        run_all(optimizer, contract.good_stub)
        got = counts(optimizer)
        self.assertEqual(got.get("INITIAL"), 50, got)
        self.assertEqual(got.get("FREE"), 50, got)
        self.assertEqual(got.get("QUEUE", 0), 0, got)
        # 前 50 次必须是队列，之后才是生成：严格两段，不交错。
        actions = [entry["action"] for entry in optimizer._served_candidates]
        self.assertEqual(actions[:50], ["INITIAL"] * 50)
        self.assertEqual(actions[50:], ["FREE"] * 50)
        # 50 个生成槽 = 10 个完整的 V5-C 分类周期。
        types = [entry["slot"] for entry in optimizer._free_log]
        self.assertEqual(types, list(qg_slots.CYCLE_CLASSIFICATION) * 10)

    def test_short_queue_gives_remaining_budget_to_llm(self):
        optimizer = self._optimizer(30)
        run_all(optimizer, contract.good_stub)
        got = counts(optimizer)
        self.assertEqual(got.get("INITIAL"), 30, got)
        self.assertEqual(got.get("FREE"), 70, got)
        self.assertEqual(sum(got.values()), 100, got)

    def test_full_queue_ignores_diversity_caps(self):
        optimizer = make_v2(self.tmpdir, warm_mode="full_queue")
        optimizer.queue_size = 50
        optimizer._ensure_ready()
        # 构造“同一族、同一来源、50 条互不相同”的极端队列；
        # diverse 模式会被 caps 拖到 15 条，full_queue 必须一条不漏。
        template = optimizer._queue[0]
        family = template.get("__choice__")
        queue = []
        for index in range(50):
            config = dict(template)
            config[f"{family}__n_estimators"] = 20 + index
            queue.append(config)
        optimizer._queue = queue
        optimizer._queue_sources = ["source_a"] * 50
        self.assertEqual(optimizer._select_full_queue(50), list(range(50)))
        self.assertEqual(optimizer._qg_relax_level, -1)

    def test_two_phase_audit_and_incumbent_trail(self):
        optimizer = self._optimizer(50)
        run_all(optimizer, contract.good_stub)
        audit = optimizer.diagnostics[
            "second_stage_config_optimization"]["two_phase"]
        self.assertEqual(audit["warm_mode"], "full_queue")
        self.assertEqual(audit["queue_configs_selected"], 50)
        self.assertEqual(audit["switch_after_evaluations"], 50)
        self.assertEqual(audit["llm_slots"], 50)
        self.assertEqual(audit["selection_basis"], "accuracy")
        trail = audit["incumbent_trail"]
        self.assertGreaterEqual(len(trail), 1)
        # incumbent 的验证损失单调不增，且第一条必然来自队列阶段。
        costs = [row["cost"] for row in trail]
        self.assertEqual(costs, sorted(costs, reverse=True))
        self.assertEqual(trail[0]["phase"], "queue")
        self.assertIsNotNone(audit["final_incumbent"])
        self.assertEqual(audit["final_incumbent"]["cost"], costs[-1])

    def test_regression_uses_r2_basis(self):
        optimizer = self._optimizer(50, task_type="regression")
        run_all(optimizer, contract.good_stub)
        audit = optimizer.diagnostics[
            "second_stage_config_optimization"]["two_phase"]
        self.assertEqual(audit["selection_basis"], "r2")

    def test_unknown_warm_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            make_v2(self.tmpdir, warm_mode="magic")


class RegistrationTest(unittest.TestCase):
    def test_alias_slug_and_class_resolution(self):
        from baselines.core.config import (canonical_method_name,
                                           method_config_slug)
        self.assertEqual(canonical_method_name("qg-cash-v2"), "QG-CASH-V2")
        self.assertEqual(method_config_slug("QG-CASH-V2"), "qg_cash_v2")
        module = importlib.import_module("baselines.hpo.QG-CASH-v2")
        self.assertTrue(issubclass(module.QGCASHV2,
                                   importlib.import_module(
                                       "baselines.hpo.QG-CASH").QGCASH))


if __name__ == "__main__":
    unittest.main()
