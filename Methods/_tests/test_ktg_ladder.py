"""KTG-CASH v2 队列阶梯策略：队列全覆盖、单参数算子与预算切分。

与 ``test_ktg_contract.py`` 共用确定性队列与地形 fixture，不读真实知识库、
不调用 LLM。重点验证：

* ``policy=queue_ladder`` 下检索队列的**每一条**配置都会被评估；
* 局部候选只改一个参数，且是合法可执行配置；
* 不用 LLM 也能跑满预算并停止。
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

LADDER = {
    "n_initial": 10,
    "policy": "queue_ladder",
    "n_queue_per_round": 4,
    "n_perturb_per_round": 1,
    "n_terrain_per_round": 0,
    "perturb_scale": 0.7,
    "shrinkage_lambda": 3.0,
    "composite_k": 3,
    "on_llm_failure": "abort",
    "repair_attempts": 1,
    "require_llm": False,
    "save_prompt": False,
}
QUEUE_SIZE = 20


class StubLadderKTG(KTGCASH):
    SETTINGS = dict(LADDER)

    def _ensure_ready(self):
        if self._initialized:
            return
        base = instantiate.family_default("random_forest", self.cs)
        queue = []
        for index in range(QUEUE_SIZE):
            config = dict(base)
            # max_depth 是条件参数：显式打开，否则会被视为未激活。
            config["random_forest__max_depth_mode"] = "value"
            config["random_forest__max_depth"] = 2 + (index * 7) % 18
            config["random_forest__n_estimators"] = 20 + (index * 13) % 200
            queue.append(config)
        self._queue = queue
        self._resolved_config = {"second_stage": dict(self.SETTINGS)}
        self.recommendation = {
            "recommended_configs": [
                {"queue_index": index, "dataset_name": f"source_{index % 3}"}
                for index in range(QUEUE_SIZE)],
            "selected_datasets": [{"name": "source_0", "s_sim": 0.9}],
        }
        self._initialized = True


def cost_of(config):
    if config.get("__choice__") != "random_forest":
        return 0.6
    depth = float(config.get("random_forest__max_depth") or 8)
    estimators = float(config.get("random_forest__n_estimators") or 100)
    return (abs(math.log2(max(depth, 1.0)) - 3.0) / 6.0
            + abs(math.log2(max(estimators, 1.0)) - 6.0) / 12.0)


def make_optimizer(tmpdir, max_iterations=30, settings=None):
    cs = build_search_space(task_type="classification", seed=0)
    exp = ExperimentConfig(
        dataset="stub", task_type="classification", hpo_method="KTG-CASH",
        metric="accuracy", max_iterations=max_iterations, random_state=42)
    paths = ktg_fixture.write_fixture(tmpdir)
    optimizer_cls = StubLadderKTG
    if settings is not None:
        optimizer_cls = type("OverrideStub", (StubLadderKTG,),
                             {"SETTINGS": {**LADDER, **settings}})
    return optimizer_cls(
        history=None, cs=cs, exp_config=exp,
        raw_training_data=(np.zeros((60, 4)), np.zeros(60)),
        landscape_db_path=str(paths["db"]),
        families_path=str(paths["families"]),
        intervals_path=str(paths["intervals"]),
        family_prior_path=str(tmpdir / "missing_prior.json"),
        family_dependence_path=str(paths["dependence"]),
    )


class LadderTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_ladder_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def _run(self, optimizer, budget):
        # ladder 策略的 terrain 名额为 0，不应调用 LLM。
        with mock.patch.object(generate, "generate_round",
                               side_effect=AssertionError("ladder 不应调用 LLM")):
            for _ in range(budget):
                info = optimizer.ask()
                self.assertIsInstance(info, TrialInfo)
                optimizer.tell(info, TrialValue(cost=cost_of(info.config)))
            with self.assertRaises(StopIteration):
                optimizer.ask()

    def test_full_queue_coverage_and_budget(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=30)
        self._run(optimizer, 30)

        self.assertEqual(optimizer._served, 30)
        self.assertEqual(len(optimizer._evaluated), 30, "配置必须互不相同")
        self.assertEqual(optimizer._round_index, 4)

        queue_fingerprints = {optimizer._fingerprint(config)
                              for config in optimizer._queue}
        evaluated = set(optimizer._evaluated)
        self.assertEqual(queue_fingerprints - evaluated, set(),
                         "队列里的每一条配置都必须被评估")

        actions = {}
        for entry in optimizer._served_candidates:
            actions[entry["action"]] = actions.get(entry["action"], 0) + 1
        self.assertEqual(actions.get("INITIAL"), 10)
        self.assertEqual(actions.get("QUEUE"), QUEUE_SIZE - 10)
        self.assertGreaterEqual(actions.get("PERTURB", 0)
                                + actions.get("RECOMBINE", 0), 5)
        self.assertEqual(sum(actions.values()), 30)

    def test_local_candidates_change_one_parameter(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=30)
        self._run(optimizer, 30)

        by_slot = {entry["slot"]: entry for entry in optimizer._served_candidates}
        local = [entry for entry in optimizer._served_candidates
                 if entry["action"] in {"PERTURB", "RECOMBINE", "EDGE", "SCALE"}]
        self.assertTrue(local, "至少应产生一个局部候选")
        for entry in local:
            parent_slot = entry.get("parent_slot")
            self.assertIn(parent_slot, by_slot)
            parent = by_slot[parent_slot]["config"]
            changed = [name for name in set(parent) | set(entry["config"])
                       if parent.get(name) != entry["config"].get(name)]
            if entry["action"] == "EDGE":
                # 地形边移动可能连带打开条件参数的 _mode 守卫。
                self.assertIn(entry["detail"]["param"], changed)
                self.assertTrue(all(name == entry["detail"]["param"]
                                    or name.endswith("_mode") for name in changed),
                                f"{entry['slot']} 只应改边参数及其守卫")
                self.assertLess(entry["detail"]["dz"], 0,
                                "只沿期望下降的边移动")
            else:
                self.assertEqual(changed, [entry["detail"]["param"]],
                                 f"{entry['slot']} 应当只改一个参数")
            self.assertEqual(entry["config"].get("__choice__"),
                             parent.get("__choice__"), "局部搜索不换算法族")

    def test_scale_operator_increases_tree_count(self):
        """树数量放大算子：只放大 n_estimators，至少到 300，不换族。"""
        optimizer = make_optimizer(self.tmpdir, max_iterations=30)
        self._run(optimizer, 30)

        scales = [entry for entry in optimizer._served_candidates
                  if entry["action"] == "SCALE"]
        self.assertTrue(scales, "树数量放大算子应至少产生一个候选")
        for entry in scales:
            detail = entry["detail"]
            self.assertEqual(detail["param"], "random_forest__n_estimators")
            self.assertGreater(detail["to"], detail["from"])
            self.assertGreaterEqual(detail["to"], 300)
            self.assertEqual(entry["config"]["__choice__"], "random_forest")

    def test_scale_operator_covers_boosting_and_iterative_families(self):
        """训练量放大不限于 bagging：boosting 迭代数与最大迭代次数同样放大。"""
        optimizer = make_optimizer(self.tmpdir, max_iterations=10)
        expected = {
            "catboost": "catboost__iterations",
            "xgboost": "xgboost__n_estimators",
            "lightgbm": "lightgbm__n_estimators",
            "mlp": "mlp__max_iter",
            "linear_model": "linear_model__max_iter",
        }
        for family, param in expected.items():
            base = instantiate.family_default(family, optimizer.cs)
            if base is None:
                continue
            optimizer._scale_tried.clear()
            optimizer._best = {"slot": f"T_{family}", "cost": 1.0,
                               "config": base, "family": family}
            entry = optimizer._scale_candidate(set())
            self.assertIsNotNone(entry, f"{family} 应产生训练量放大候选")
            self.assertEqual(entry["detail"]["param"], param)
            self.assertGreater(entry["detail"]["to"], entry["detail"]["from"])
            self.assertEqual(entry["config"]["__choice__"], family)
            self.assertEqual(entry["ladder_action"], "SCALE")
            self.assertEqual(entry["lineage_family"], family)

    def test_recombine_disabled_by_default(self):
        """单点重组默认关闭：局部名额只由 SCALE/PERTURB 填充。"""
        optimizer = make_optimizer(self.tmpdir, max_iterations=30)
        self._run(optimizer, 30)
        actions = {entry["action"] for entry in optimizer._served_candidates}
        self.assertNotIn("RECOMBINE", actions)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertFalse(audit["enable_recombine"])

    def test_edge_operator_uses_landscape_edge(self):
        """地形边算子：来源节点必须是当前最优落点，方向必须期望下降。"""
        optimizer = make_optimizer(self.tmpdir, max_iterations=30,
                                   settings={"edge_first": True,
                                             "scale_first": False})
        self._run(optimizer, 30)

        edges = [entry for entry in optimizer._served_candidates
                 if entry["action"] == "EDGE"]
        self.assertTrue(edges, "地形边算子应至少产生一个候选")
        for entry in edges:
            detail = entry["detail"]
            self.assertLess(detail["dz"], 0)
            self.assertIsNotNone(detail["base_node"])
            self.assertIsNotNone(detail["target_node"])
            self.assertNotEqual(detail["base_node"], detail["target_node"])
            self.assertEqual(entry["lineage_block"], detail["landscape_id"])

    def test_audit_reports_policy(self):
        optimizer = make_optimizer(self.tmpdir, max_iterations=30)
        self._run(optimizer, 30)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["policy"], "queue_ladder")
        self.assertEqual(audit["round_plan"],
                         {"queue": 4, "perturb": 1, "terrain": 0})
        self.assertEqual(audit["progress"]["queue_size"], QUEUE_SIZE)


# ══════════════════════════════════════════════════════════════════════
#  v4：覆盖收敛（族配额）+ 联合算子深挖
# ══════════════════════════════════════════════════════════════════════

V4 = {
    **LADDER,
    "n_initial": 6,
    "n_candidates_per_round": 5,
    "coverage_evals": 9,
    "coverage_family_cap": 3,
    "exploit_families": 2,
    "enable_joint": True,
}
V4_FAMILIES = ["random_forest"] * 8 + ["xgboost"] * 8 + ["extra_trees"] * 8


class StubV4KTG(KTGCASH):
    SETTINGS = dict(V4)

    def _ensure_ready(self):
        if self._initialized:
            return
        queue = []
        for index, family in enumerate(V4_FAMILIES):
            config = dict(instantiate.family_default(family, self.cs))
            if family == "random_forest":
                config["random_forest__max_depth_mode"] = "value"
                config["random_forest__max_depth"] = 3 + index % 6
                config["random_forest__n_estimators"] = 40 + index
            if family == "xgboost":
                config["xgboost__max_depth"] = 4 + index % 5
                config["xgboost__n_estimators"] = 120 + index
                config["xgboost__learning_rate"] = 0.08
            if family == "extra_trees":
                config["extra_trees__max_depth_mode"] = "value"
                config["extra_trees__max_depth"] = 6 + index % 5
                config["extra_trees__n_estimators"] = 80 + index
            queue.append(config)
        self._queue = queue
        self._resolved_config = {"second_stage": dict(self.SETTINGS)}
        self.recommendation = {
            "recommended_configs": [
                {"queue_index": index, "dataset_name": f"source_{index % 3}"}
                for index in range(len(V4_FAMILIES))],
            "selected_datasets": [{"name": "source_0", "s_sim": 0.9}],
        }
        self._initialized = True


def v4_cost(config):
    """族排序固定为 extra_trees < xgboost << random_forest。"""
    choice = config.get("__choice__")
    if choice == "extra_trees":
        depth = float(config.get("extra_trees__max_depth") or 6)
        trees = float(config.get("extra_trees__n_estimators") or 100)
        return (0.10 + abs(math.log2(max(trees, 1.0)) - 8.0) / 40.0
                + abs(depth - 9.0) / 200.0)
    if choice == "xgboost":
        trees = float(config.get("xgboost__n_estimators") or 100)
        return 0.20 + abs(math.log2(max(trees, 1.0)) - 10.0) / 40.0
    return 0.60


def make_v4_optimizer(tmpdir, max_iterations=30, settings=None):
    cs = build_search_space(task_type="classification", seed=0)
    exp = ExperimentConfig(
        dataset="stub", task_type="classification", hpo_method="KTG-CASH",
        metric="accuracy", max_iterations=max_iterations, random_state=42)
    paths = ktg_fixture.write_fixture(tmpdir)
    cls = StubV4KTG
    if settings is not None:
        cls = type("OverrideV4", (StubV4KTG,), {"SETTINGS": {**V4, **settings}})
    return cls(
        history=None, cs=cs, exp_config=exp,
        raw_training_data=(np.zeros((60, 4)), np.zeros(60)),
        landscape_db_path=str(paths["db"]),
        families_path=str(paths["families"]),
        intervals_path=str(paths["intervals"]),
        family_prior_path=str(tmpdir / "missing_prior.json"),
        family_dependence_path=str(paths["dependence"]),
    )


def run_optimizer(optimizer, budget, cost_fn):
    with mock.patch.object(generate, "generate_round",
                           side_effect=AssertionError("ladder 不应调用 LLM")):
        for _ in range(budget):
            info = optimizer.ask()
            optimizer.tell(info, TrialValue(cost=cost_fn(info.config)))
        try:
            optimizer.ask()
        except StopIteration:
            return
        raise AssertionError("预算用尽后 ask 应抛 StopIteration")


class V4PolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ktg_v4_"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_coverage_respects_family_cap(self):
        """覆盖阶段按族轮转：每族最多 3 条，且不必跑完整个队列。"""
        optimizer = make_v4_optimizer(self.tmpdir, max_iterations=30)
        run_optimizer(optimizer, 30, v4_cost)

        self.assertEqual(optimizer._served, 30)
        self.assertEqual(len(optimizer._evaluated), 30)
        counts = {}
        for entry in optimizer._served_candidates:
            if entry["action"] == "QUEUE":
                counts[entry["family"]] = counts.get(entry["family"], 0) + 1
        self.assertEqual(set(counts), set(V4_FAMILIES),
                         "覆盖阶段必须先拿到每个族至少一条")
        self.assertLessEqual(max(counts.values()), 3,
                            "覆盖阶段每族不得超过 3 条")
        actions = {}
        for entry in optimizer._served_candidates:
            actions[entry["action"]] = actions.get(entry["action"], 0) + 1
        # 队列共 24 条，初始 6 条之外只剩 18 条；v4 只取到覆盖预算为止。
        self.assertGreaterEqual(actions.get("QUEUE", 0), 1)
        self.assertLessEqual(actions.get("QUEUE", 0), 9,
                             "v4 不要求跑完整个队列")
        scheduled = {optimizer._family(optimizer._queue[index])
                     for index in optimizer._coverage_order}
        self.assertEqual(scheduled, set(V4_FAMILIES),
                         "覆盖计划本身就必须覆盖所有族")
        exploit = sum(actions.get(action, 0)
                      for action in ("CAPACITY", "DEPTH", "REG", "SCALE", "PERTURB"))
        self.assertEqual(exploit, 30 - 6 - actions.get("QUEUE", 0),
                         "覆盖之外的名额应全部进入深挖")

    def test_exploit_stays_in_top_families(self):
        """深挖只在前 2 个族（extra_trees / xgboost）里进行。"""
        optimizer = make_v4_optimizer(self.tmpdir, max_iterations=30)
        run_optimizer(optimizer, 30, v4_cost)

        exploit = [entry for entry in optimizer._served_candidates
                   if entry["action"] in KTG.KTGCASH._EXPLOIT_ACTIONS]
        self.assertTrue(exploit)
        families = {entry["family"] for entry in exploit}
        self.assertLessEqual(families, {"extra_trees", "xgboost"},
                             f"深挖不应进入 random_forest，实际 {families}")
        self.assertEqual(families, {"extra_trees", "xgboost"},
                         "两个入围族都应获得深挖名额")

    def test_capacity_operator_moves_pair_jointly(self):
        """CAPACITY：树数与学习率成对移动，乘积基本不变。"""
        optimizer = make_v4_optimizer(self.tmpdir, max_iterations=30)
        run_optimizer(optimizer, 30, v4_cost)

        capacity = [entry for entry in optimizer._served_candidates
                    if entry["action"] == "CAPACITY"]
        self.assertTrue(capacity, "应至少产生一个联合容量候选")
        boost = [entry for entry in capacity if entry["family"] == "xgboost"]
        self.assertTrue(boost, "xgboost 族应有联合容量候选")
        for entry in boost:
            detail = entry["detail"]
            self.assertIn("xgboost__n_estimators", detail["changed"])
            self.assertIn("xgboost__learning_rate", detail["changed"])
            old_trees = float(detail["from"]["xgboost__n_estimators"])
            new_trees = float(detail["to"]["xgboost__n_estimators"])
            old_lr = float(detail["from"]["xgboost__learning_rate"])
            new_lr = float(detail["to"]["xgboost__learning_rate"])
            self.assertGreater(new_trees, old_trees)
            self.assertLess(new_lr, old_lr)
            if new_trees < 2000:  # 树数没被上界截断时乘积守恒
                product = (new_trees / old_trees) * (new_lr / old_lr)
                self.assertAlmostEqual(product, 1.0, delta=0.02,
                                       msg="树数×学习率应基本保持不变")
            else:
                self.assertEqual(new_trees, 2000, "树数最多到上界 2000")
            self.assertEqual(entry["config"]["__choice__"], "xgboost")
            self.assertEqual(entry["action"], "CAPACITY")
            self.assertEqual(detail["operator"], "capacity")

    def test_joint_disabled_falls_back_to_single_parameter(self):
        """关掉联合算子时只用 SCALE/PERTURB，不产生 CAPACITY/DEPTH/REG。"""
        optimizer = make_v4_optimizer(
            self.tmpdir, max_iterations=30,
            settings={"enable_joint": False})
        run_optimizer(optimizer, 30, v4_cost)
        actions = {entry["action"] for entry in optimizer._served_candidates}
        self.assertFalse(actions & {"CAPACITY", "DEPTH", "REG"})
        self.assertTrue(actions & {"SCALE", "PERTURB"})

    def test_joint_after_scale_prefers_scale_first(self):
        """joint_after_scale：先做训练量放大，放大名额用尽后才试联合算子。"""
        optimizer = make_v4_optimizer(
            self.tmpdir, max_iterations=30,
            settings={"joint_after_scale": True})
        run_optimizer(optimizer, 30, v4_cost)
        exploit = [entry for entry in optimizer._served_candidates
                   if entry["action"] in {"SCALE", "CAPACITY", "DEPTH", "REG",
                                          "PERTURB", "EDGE"}]
        self.assertTrue(exploit, "应有深挖候选")
        self.assertEqual(exploit[0]["action"], "SCALE",
                         "第一档深挖必须先试 SCALE")
        self.assertTrue(
            any(entry["action"] in {"CAPACITY", "DEPTH", "REG"}
                for entry in exploit),
            "SCALE 用尽后应继续试联合算子")

    def test_joint_order_controls_first_joint_operator(self):
        """joint_order：联合算子按配置顺序尝试，审计字段同步记录。"""
        optimizer = make_v4_optimizer(
            self.tmpdir, max_iterations=30,
            settings={"joint_order": "DEPTH,REG,CAPACITY"})
        run_optimizer(optimizer, 30, v4_cost)
        joints = [entry["action"] for entry in optimizer._served_candidates
                  if entry["action"] in {"CAPACITY", "DEPTH", "REG"}]
        self.assertTrue(joints, "应至少产生一个联合算子候选")
        self.assertEqual(joints[0], "DEPTH", "第一档联合动作必须是 DEPTH")
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["joint_order"], ["DEPTH", "REG", "CAPACITY"])

    def test_joint_order_rejects_unknown_operator(self):
        with self.assertRaises(ValueError):
            make_v4_optimizer(
                self.tmpdir, max_iterations=30,
                settings={"joint_order": "DEPTH,CAPACITY"}).ask()

    def test_v4_audit_reports_budget_split(self):
        optimizer = make_v4_optimizer(self.tmpdir, max_iterations=30)
        run_optimizer(optimizer, 30, v4_cost)
        audit = optimizer.diagnostics["second_stage_config_optimization"]
        self.assertEqual(audit["coverage_evals"], 9)
        self.assertEqual(audit["coverage_family_cap"], 3)
        self.assertEqual(audit["exploit_families"], 2)
        self.assertTrue(audit["enable_joint"])
        self.assertEqual(audit["budget_split"],
                         {"initial": 6, "coverage": 9, "exploit": 15})

    def test_joint_requires_exploit_families(self):
        with self.assertRaises(ValueError):
            make_v4_optimizer(self.tmpdir, max_iterations=30,
                              settings={"exploit_families": 0}).ask()


if __name__ == "__main__":
    unittest.main()
