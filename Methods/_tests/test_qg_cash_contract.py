"""QG-CASH 的运行契约：15/85 预算、槽位序列、队列补位、收缩排行榜。

不读真实知识库、不调用 LLM：检索队列由桩注入，``generate_free`` 用确定性
桩函数替代。检验五件事：

1. 预算形状：15 条 WARM + 85 个生成槽，且没有确定性算子/随机兜底；
2. 槽位序列：85 个槽 = 17 个完整周期，配比按任务类型；
3. 失败处理：不可执行提议 → 下一条未评估队列配置补位（不是随机配置）；
4. 排行榜：收缩先验是“全部已评估损失的中位数”，不是全局最优；
5. 记账：每条槽位调用与是否刷新最优都写进审计。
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

QG = importlib.import_module("baselines.hpo.QG-CASH")
QGCASH = QG.QGCASH
qg_generate = importlib.import_module("baselines.hpo.QG-CASH.generate")
qg_instantiate = importlib.import_module("baselines.hpo.QG-CASH.instantiate")
qg_slots = importlib.import_module("baselines.hpo.QG-CASH.slots")

SECOND_STAGE = {
    "policy": "queue_ladder",
    "n_initial": 15,
    "n_free": 85,
    "n_candidates_per_round": 1,
    "queue_limit": None,
    "shrinkage_lambda": 3.0,
    "composite_k": 3,
    "on_llm_failure": "abort",
    "repair_attempts": 0,
    "require_llm": False,
    "save_prompt": False,
}

# 桩“LLM”写出的参数值：两族都用到的三个参数，取值随 call 变化以保证不重复。
_PARAMS = {
    "random_forest": lambda call: {
        "n_estimators": 1000 + call,
        "max_depth": 50 - call % 5,
        "min_samples_leaf": 200 - call % 7,
    },
    "xgboost": lambda call: {
        "n_estimators": 1000 + call,
        "max_depth": 50 - call % 5,
        "subsample": 0.9 - (call % 5) * 0.1,
    },
}


class StubQGCASH(QGCASH):
    """跳过元特征检索：直接给定 40 条队列配置（两族交替）。"""

    stage_override = None
    queue_size = 40

    def _ensure_ready(self):
        if self._initialized:
            return
        families = ("random_forest", "xgboost")
        queue = []
        for index in range(self.queue_size):
            family = families[index % 2]
            config = dict(qg_instantiate.family_default(family, self.cs))
            config[f"{family}__n_estimators"] = 20 + 3 * index
            queue.append(config)
        self._queue = queue
        self._queue_sources = [f"source_{'ab'[index % 2]}"
                               for index in range(self.queue_size)]
        self._resolved_config = {
            "second_stage": dict(self.stage_override or SECOND_STAGE)}
        self.recommendation = {
            "recommended_configs": [
                {"queue_index": index, "dataset_name": self._queue_sources[index]}
                for index in range(self.queue_size)],
            "selected_datasets": [{"name": "source_a", "s_sim": 0.9},
                                  {"name": "source_b", "s_sim": 0.8}],
        }
        # 只放开两个族，让槽位的允许族集合可被确定性地断言。
        self._qg_family_cache = list(families)
        self._initialized = True


def cost_of(config):
    family = config.get("__choice__")
    count = float(config.get(f"{family}__n_estimators") or 100)
    return abs(math.log2(max(count, 1.0)) - 7.0) / 10.0


def _accept(validate, payload):
    if validate is None:
        return payload, None, []
    config, errors = validate(payload)
    return config, config, list(errors)


def good_stub(context, call_index, *, temperature=None, seed=None, validate=None):
    """确定性“LLM”：在允许族里随便选一个，按族写完整配置。"""
    family = context["allowed_families"][0]
    payload = {"family": family,
               "hyperparameters": _PARAMS[family](call_index)}
    config, _, errors = _accept(validate, payload)
    return {"call": call_index, "mode": "free", "error": None, "raw": "",
            "attempts": [], "payload": payload, "config": config,
            "errors": errors}


def bad_stub(context, call_index, *, temperature=None, seed=None, validate=None):
    payload = {"family": context["allowed_families"][0],
               "hyperparameters": {"not_a_real_parameter": 1}}
    config, _, errors = _accept(validate, payload)
    return {"call": call_index, "mode": "free", "error": "; ".join(errors),
            "raw": "", "attempts": [], "payload": payload, "config": config,
            "errors": errors}


def crashing_stub(context, call_index, **kwargs):
    raise RuntimeError("network down")


def make_optimizer(tmpdir, max_iterations=100, task_type="classification",
                   **stage_overrides):
    cs = build_search_space(task_type=task_type, seed=0)
    exp = ExperimentConfig(
        dataset="stub", task_type=task_type, hpo_method="QG-CASH",
        metric="accuracy", max_iterations=max_iterations, random_state=42)
    paths = ktg_fixture.write_fixture(tmpdir)
    stage = dict(SECOND_STAGE)
    stage.update(stage_overrides)
    optimizer = StubQGCASH(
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


def action_counts(optimizer):
    counts = {}
    for entry in optimizer._served_candidates:
        counts[entry["action"]] = counts.get(entry["action"], 0) + 1
    return counts


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_contract_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _run(self, optimizer, stub, budget=100):
        with mock.patch.object(qg_generate, "generate_free", side_effect=stub):
            for _ in range(budget):
                info = optimizer.ask()
                self.assertIsInstance(info, TrialInfo)
                optimizer.tell(info, TrialValue(cost=cost_of(info.config)))
            with self.assertRaises(StopIteration):
                optimizer.ask()

    def test_budget_split_is_15_85_without_random_fill(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, good_stub)
        counts = action_counts(optimizer)
        self.assertEqual(counts.get("INITIAL"), 15, counts)
        self.assertEqual(counts.get("FREE"), 85, counts)
        self.assertEqual(sum(counts.values()), 100, counts)
        self.assertEqual(len(optimizer._evaluated), 100, "重复评估会浪费预算")
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["budget_split"], {"warm": 15, "generate": 85})
        self.assertEqual(audit["generation"]["n_slots"], 85)
        self.assertEqual(audit["generation"]["n_cycles"], 17)
        self.assertEqual(audit["generation"]["fallback"], "queue")
        self.assertEqual(audit["engine"], "qgen")

    def test_slot_sequence_matches_the_classification_cycle(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, good_stub)
        types = [entry["slot"] for entry in optimizer._free_log]
        self.assertEqual(len(types), 85)
        cycle = list(qg_slots.CYCLE_CLASSIFICATION)
        self.assertEqual(types, (cycle * 17)[:85])
        self.assertEqual(types.count("exploit"), 34)
        self.assertEqual(types.count("switch"), 34)
        self.assertEqual(types.count("explore"), 17)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["slot_policy"]["cycle"], cycle)
        self.assertEqual(audit["slot_stats"]["exploit"]["calls"], 34)
        self.assertEqual(audit["slot_stats"]["explore"]["calls"], 17)
        self.assertEqual(audit["slot_stats"]["exploit"]["accepted"], 34)
        self.assertEqual(audit["progress"]["free_served"], 85)
        self.assertEqual(audit["free_status"].get("accepted"), 85)

    def test_free_entries_record_their_slot_and_family_decisions(self):
        optimizer = make_optimizer(self.tmpdir)
        self._run(optimizer, good_stub)
        free_entries = [entry for entry in optimizer._served_candidates
                        if entry["action"] == "FREE"]
        self.assertEqual(len(free_entries), 85)
        for entry in free_entries:
            detail = entry["detail"]
            self.assertIn(detail["slot_type"], {"exploit", "switch", "explore"})
            self.assertGreaterEqual(detail["n_changed"], 1)
            self.assertEqual(detail["llm_mode"], "free")

    def test_small_budget_clamps_the_default_85_generation_slots(self):
        # 预算 25 + 默认 n_free=85：父类会先校验 n_free>budget 并报错，
        # QG 必须在调用父类之前裁剪（回归：预算 50 配默认 85 会直接崩）。
        optimizer = make_optimizer(self.tmpdir, max_iterations=25, n_free=85)
        self._run(optimizer, good_stub, budget=25)
        counts = action_counts(optimizer)
        self.assertEqual(counts.get("INITIAL"), 15, counts)
        self.assertEqual(counts.get("FREE"), 10, counts)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["budget_split"], {"warm": 15, "generate": 10})

    def test_short_queue_grows_the_generation_quota(self):
        # 队列只有 10 条时，剩余 90 次预算仍应交给 LLM 生成，
        # 而不是靠父类的随机补位凑满预算。
        optimizer = make_optimizer(self.tmpdir)
        optimizer.queue_size = 10
        self._run(optimizer, good_stub, budget=100)
        counts = action_counts(optimizer)
        self.assertEqual(counts.get("INITIAL"), 10, counts)
        self.assertEqual(counts.get("FREE"), 90, counts)
        self.assertEqual(counts.get("EXPLORE", 0), 0, "不允许随机配置顶替")
        self.assertEqual(sum(counts.values()), 100, counts)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["budget_split"], {"warm": 10, "generate": 90})

    def test_exhausted_queue_stops_early_without_random_fill(self):
        # 内容失败会消耗备用队列；40 条队列 = 15 WARM + 25 补位。
        # 之后父类会尝试随机补位，QG 必须拒绝并如实记录 60 的预算缺口。
        optimizer = make_optimizer(self.tmpdir)
        served = 0
        with mock.patch.object(qg_generate, "generate_free",
                               side_effect=bad_stub):
            with self.assertRaises(StopIteration):
                while True:
                    info = optimizer.ask()
                    optimizer.tell(info, TrialValue(cost=cost_of(info.config)))
                    served += 1
                    self.assertLessEqual(served, 100, "预算超支")
        counts = action_counts(optimizer)
        self.assertEqual(counts.get("INITIAL"), 15, counts)
        self.assertEqual(counts.get("QUEUE"), 25, counts)
        self.assertEqual(counts.get("EXPLORE", 0), 0, "不允许随机配置顶替")
        self.assertEqual(served, 40)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertTrue(audit["progress"]["stopped_early"])
        self.assertEqual(audit["progress"]["budget_shortfall"], 60)
        self.assertEqual(audit["free_status"].get("invalid_config"), 26)

    def test_unexecutable_proposal_falls_back_to_the_next_queue_config(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=25,
                                   n_initial=15, n_free=10)
        self._run(optimizer, bad_stub, budget=25)
        counts = action_counts(optimizer)
        self.assertEqual(counts.get("FREE", 0), 0, counts)
        self.assertEqual(counts.get("QUEUE"), 10, counts)
        self.assertEqual(counts.get("EXPLORE", 0), 0, "不允许随机配置顶替")
        self.assertEqual(sum(counts.values()), 25, counts)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["free_status"].get("invalid_config"),
                         audit["progress"]["free_served"])

    def test_transport_failure_aborts_under_abort_policy(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=25,
                                   n_initial=15, n_free=10)
        with mock.patch.object(qg_generate, "generate_free",
                               side_effect=crashing_stub):
            for _ in range(15):
                info = optimizer.ask()
                optimizer.tell(info, TrialValue(cost=cost_of(info.config)))
            with self.assertRaises(RuntimeError):
                optimizer.ask()

    def test_transport_failure_falls_back_to_queue_in_degrade_mode(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=25,
                                   n_initial=15, n_free=10,
                                   on_llm_failure="degrade")
        self._run(optimizer, crashing_stub, budget=25)
        counts = action_counts(optimizer)
        self.assertEqual(counts.get("FREE", 0), 0, counts)
        self.assertEqual(counts.get("QUEUE"), 10, counts)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["free_status"].get("exception"), 10)

    def test_regression_uses_the_three_one_one_cycle(self):
        optimizer = make_optimizer(self.tmpdir, task_type="regression")
        self._run(optimizer, good_stub)
        types = [entry["slot"] for entry in optimizer._free_log]
        self.assertEqual(types, (list(qg_slots.CYCLE_REGRESSION) * 17)[:85])
        self.assertEqual(types.count("exploit"), 51)
        self.assertEqual(types.count("switch"), 17)
        self.assertEqual(types.count("explore"), 17)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_select_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _queue(self, families, sources=None):
        optimizer = make_optimizer(self.tmpdir)
        optimizer._ensure_ready()
        queue = []
        for index, family in enumerate(families):
            config = dict(qg_instantiate.family_default(family, optimizer.cs))
            config[f"{family}__n_estimators"] = 30 + index
            queue.append(config)
        optimizer._queue = queue
        optimizer._queue_sources = (sources if sources is not None
                                    else [f"src_{index}" for index in range(
                                        len(families))])
        return optimizer

    def test_initial_selection_caps_family_and_source(self):
        optimizer = self._queue(["random_forest"] * 6 + ["xgboost"] * 4)
        chosen = optimizer._select_initial(4)
        self.assertEqual(len(chosen), 4)
        families = [optimizer._family(optimizer._queue[i]) for i in chosen]
        self.assertEqual(families.count("random_forest"), 2)
        self.assertEqual(families.count("xgboost"), 2)
        self.assertEqual(optimizer._qg_relax_level, 0)
        self.assertEqual(chosen, sorted(chosen))

    def test_single_source_cap_forces_relaxation(self):
        optimizer = self._queue(["random_forest", "xgboost"] * 5,
                                sources=["same"] * 10)
        chosen = optimizer._select_initial(10)
        self.assertEqual(len(chosen), 10)
        # 每轮最多 2 条同来源：前两轮各只能取 2 条，第三轮才补齐。
        self.assertEqual(optimizer._qg_relax_level, 2)

    def test_initial_selection_relaxes_to_fill_the_quota(self):
        optimizer = self._queue(["random_forest"] * 10)
        chosen = optimizer._select_initial(10)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(optimizer._qg_relax_level, 2)

    def test_shrinkage_prior_is_the_median_not_the_best(self):
        optimizer = make_optimizer(self.tmpdir)
        optimizer._ensure_ready()
        optimizer._ensure_stage2()
        optimizer._served_candidates = [
            {"family": "family_a", "config": {}, "cost": 0.1},
            {"family": "family_b", "config": {}, "cost": 0.9},
            {"family": "family_b", "config": {}, "cost": 1.1},
        ]
        stats = optimizer._qg_family_stats()
        self.assertAlmostEqual(stats["prior"], 0.9)
        row_a = stats["by_family"]["family_a"]
        row_b = stats["by_family"]["family_b"]
        self.assertEqual(row_a["n_success"], 1)
        self.assertEqual(row_b["n_success"], 2)
        # 1 条记录向中位数收缩：0.25×0.1 + 0.75×0.9 = 0.7。
        self.assertAlmostEqual(row_a["shrunk"], 0.7)
        self.assertAlmostEqual(row_b["shrunk"], 0.9)

    def test_failures_count_as_evals_but_not_as_successes(self):
        optimizer = make_optimizer(self.tmpdir)
        optimizer._ensure_ready()
        optimizer._ensure_stage2()
        optimizer._served_candidates = [
            {"family": "family_a", "config": {}, "cost": None},
            {"family": "family_a", "config": {}, "cost": None},
            {"family": "family_a", "config": {}, "cost": 0.4},
        ]
        row = optimizer._qg_family_stats()["by_family"]["family_a"]
        self.assertEqual(row["n_evals"], 3)
        self.assertEqual(row["n_success"], 1)

    def test_all_failed_family_stays_on_the_leaderboard_without_scores(self):
        # 旧实现只遍历有成功损失的族，整族失败会从排行榜里消失，
        # 提示词把它写成“尚未评估”，explore 槽还会把它当成全新族。
        optimizer = make_optimizer(self.tmpdir)
        optimizer._ensure_ready()
        optimizer._ensure_stage2()
        optimizer._served_candidates = [
            {"family": "family_a", "config": {}, "cost": 0.4},
            {"family": "family_b", "config": {}, "cost": None},
            {"family": "family_b", "config": {}, "cost": None},
        ]
        stats = optimizer._qg_family_stats()
        row = stats["by_family"]["family_b"]
        self.assertEqual(row["n_evals"], 2)
        self.assertEqual(row["n_success"], 0)
        self.assertIsNone(row["best_loss"])
        self.assertIsNone(row["shrunk"])
        self.assertEqual(stats["rows"][-1]["family"], "family_b")

    def test_duplicate_queue_configs_are_evaluated_once(self):
        optimizer = self._queue(["random_forest", "random_forest",
                                 "xgboost", "xgboost"])
        # 把第 2 条改成和第 1 条完全相同，模拟关闭全局去重的 profile。
        optimizer._queue[1] = dict(optimizer._queue[0])
        chosen = optimizer._select_initial(3)
        self.assertEqual(len(chosen), 3)
        fingerprints = {optimizer._fingerprint(optimizer._queue[index])
                        for index in chosen}
        self.assertEqual(len(fingerprints), 3)


class TellBookkeepingTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qg_tell_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.optimizer = make_optimizer(self.tmpdir)
        self.optimizer._ensure_ready()
        self.optimizer._ensure_stage2()

    def test_new_best_is_attributed_to_the_free_call(self):
        config = dict(qg_instantiate.family_default("random_forest",
                                                    self.optimizer.cs))
        candidate = self.optimizer._make_candidate(
            "FREE", "random_forest", config, note="",
            detail={"call": 7, "slot_type": "exploit"})
        self.optimizer._free_log.append({"call": 7, "status": "accepted",
                                         "improved_best": False})
        self.optimizer._inflight = candidate
        info = TrialInfo(config=config, seed=0)
        self.optimizer.tell(info, TrialValue(cost=0.01))
        self.assertTrue(self.optimizer._free_log[-1]["improved_best"])

    def test_non_improving_trial_is_recorded_as_such(self):
        config = dict(qg_instantiate.family_default("random_forest",
                                                    self.optimizer.cs))
        self.optimizer._best = {"slot": "T0", "cost": 0.001,
                                "config": dict(config),
                                "family": "random_forest"}
        candidate = self.optimizer._make_candidate(
            "FREE", "random_forest", config, note="",
            detail={"call": 8, "slot_type": "exploit"})
        self.optimizer._free_log.append({"call": 8, "status": "accepted",
                                         "improved_best": False})
        self.optimizer._inflight = candidate
        info = TrialInfo(config=config, seed=0)
        self.optimizer.tell(info, TrialValue(cost=0.5))
        self.assertFalse(self.optimizer._free_log[-1]["improved_best"])


if __name__ == "__main__":
    unittest.main()
