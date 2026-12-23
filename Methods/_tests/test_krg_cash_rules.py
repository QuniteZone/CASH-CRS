"""KRG-CASH 规则表契约：离线分桶 ↔ 运行期分桶必须逐桶一致。

离线构建（``DATA/Knowledge/kt_cash/build/kt_common.py``）与运行期
（``Methods/KRG-CASH/krg_cash/kt_rules.py``）各自实现了一份分桶逻辑。
这里用 ``intervals.yaml`` 的桶代表值做交叉校验：任意数值桶的代表值必须
落回同一个桶，类别桶必须给出同一个 ``c:<label>``。
"""
import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "DATA" / "Knowledge" / "kt_cash" / "build"))
sys.path.insert(0, str(ROOT / "Methods" / "KRG-CASH"))

import kt_common  # noqa: E402  （离线构建脚本，仅测试用）

rules = importlib.import_module("krg_cash.kt_rules")
_policy = importlib.import_module("krg_cash.ktg_instantiate")

from baselines.core.search_space import build_search_space  # noqa: E402

TABLE = rules.RuleTable.load()
TASK_TYPES = ("classification", "regression")


def _guard_values(spec):
    guard = spec.get("guard") or {}
    return [str(value) for value in guard.get("values") or []]


def _config_with(family, param, spec, key, task_type):
    """构造“只设置该参数（+ 守卫）”的最小配置字典。"""
    config = {"__choice__": family}
    guard = spec.get("guard") or {}
    if guard:
        config[f"{family}__{guard['param']}"] = _guard_values(spec)[0]
    if key.startswith("c:"):
        config[f"{family}__{param}"] = key[2:]
    else:
        config[f"{family}__{param}"] = spec["numeric"]["representative"][int(key[1:])]
    return config


class RuleTableContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.intervals = TABLE.intervals.get("families") or {}

    def test_all_23_families_have_params(self):
        self.assertEqual(len(self.intervals), 23)
        for family, entry in self.intervals.items():
            self.assertTrue(entry.get("params"), family)

    def test_numeric_representatives_round_trip(self):
        """离线代表值 → 运行期 numeric_bucket 必须回到原桶。"""
        checked = 0
        for family, entry in self.intervals.items():
            for param, spec in (entry.get("params") or {}).items():
                numeric = spec.get("numeric")
                if not numeric:
                    continue
                for index, representative in enumerate(numeric["representative"]):
                    value = float(representative)
                    self.assertEqual(
                        rules.numeric_bucket(spec, value), index,
                        f"{family}|{param} bucket {index} representative {value!r}")
                    self.assertEqual(
                        kt_common.numeric_bucket(spec, value), index,
                        f"offline bucket mismatch: {family}|{param}")
                    config = _config_with(family, param, spec, f"b{index}",
                                          "classification")
                    self.assertEqual(
                        TABLE.current_bucket(family, param, config, "classification"),
                        f"b{index}", f"{family}|{param} current_bucket")
                    checked += 1
        self.assertGreater(checked, 400)

    def test_category_buckets_round_trip(self):
        checked = 0
        for family, entry in self.intervals.items():
            for param, spec in (entry.get("params") or {}).items():
                if spec.get("kind") not in {"categorical", "mixed"}:
                    continue
                if spec.get("kind") == "mixed":
                    # mixed 参数的类别桶由守卫参数表达（例如 max_depth=None），
                    # 未激活时 current_bucket 返回 c:<guard-value>。
                    continue
                for task in TASK_TYPES:
                    for category in TABLE._categories(spec, task):
                        config = _config_with(family, param, spec, f"c:{category}", task)
                        if spec.get("guard"):
                            # 真实类别守卫（kernel）用同一个 hp 上的取值。
                            config[f"{family}__{param}"] = category
                        self.assertEqual(
                            TABLE.current_bucket(family, param, config, task),
                            f"c:{category}", f"{family}|{param} {task} {category}")
                        checked += 1
        self.assertGreater(checked, 50)

    def test_mixed_guard_inactive_returns_const_bucket(self):
        spec = TABLE.spec("random_forest", "max_depth")
        self.assertIsNotNone(spec)
        if not spec.get("guard"):
            self.skipTest("max_depth 没有守卫参数")
        guard = spec["guard"]
        config = {"__choice__": "random_forest",
                  f"random_forest__{guard['param']}": "None"}
        self.assertEqual(
            TABLE.current_bucket("random_forest", "max_depth", config, "classification"),
            "c:None")

    def test_numeric_bucket_clamps_out_of_range(self):
        spec = TABLE.spec("random_forest", "max_depth")
        edges = spec["numeric"]["edges"]
        self.assertEqual(rules.numeric_bucket(spec, edges[0] - 100), 0)
        self.assertEqual(rules.numeric_bucket(spec, edges[-1] + 100), len(edges) - 2)

    def test_condition_bucket_uses_log10_cuts(self):
        spec = TABLE.conditions.get("nr_inst") or {}
        if not spec.get("cuts"):
            self.skipTest("规则表没有 nr_inst 条件层")
        low, high = spec["cuts"][0], spec["cuts"][1]
        self.assertEqual(TABLE.condition_bucket("nr_inst", 10 ** (low - 1)),
                         spec["labels"][0])
        self.assertEqual(TABLE.condition_bucket("nr_inst", 10 ** (high + 1)),
                         spec["labels"][-1])
        self.assertIsNone(TABLE.condition_bucket("nr_inst", None))
        self.assertIsNone(TABLE.condition_bucket("missing_dimension", 100.0))

    def test_rules_respect_task_scope(self):
        for rule in TABLE.rules:
            scope = rule.get("task_scope") or []
            for task in TASK_TYPES:
                self.assertEqual(
                    TABLE._task_allows(rule, task), not scope or task in scope)


class ApplyRuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cs = build_search_space(task_type="classification")

    def test_apply_rule_moves_to_target_bucket(self):
        config = _policy.family_default("random_forest", self.cs)
        self.assertIsNotNone(config)
        applied = 0
        for rule in TABLE.rules_for("random_forest", "classification"):
            current = TABLE.current_bucket("random_forest", rule["param"], config,
                                           "classification")
            if current != rule["from_bucket"] or rule.get("condition"):
                continue
            child = TABLE.apply_rule("random_forest", rule["param"],
                                     rule["to_bucket"], config, self.cs)
            if child is None:
                continue
            self.assertEqual(
                TABLE.current_bucket("random_forest", rule["param"], child,
                                     "classification"),
                rule["to_bucket"], rule["rule_id"])
            applied += 1
        self.assertGreater(applied, 0)

    def test_apply_rule_returns_none_for_unknown_param(self):
        config = _policy.family_default("random_forest", self.cs)
        self.assertIsNone(TABLE.apply_rule("random_forest", "not_a_param", "b0",
                                           config, self.cs))


class CandidatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cs = build_search_space(task_type="classification")
        cls.config = _policy.family_default("random_forest", cls.cs)

    def test_effects_map_has_entry_per_rule(self):
        effects = {rule["rule_id"]: abs(float(rule["effect_z"])) * 2 + 0.5
                   for rule in TABLE.rules}
        items = TABLE.candidates_for("random_forest", self.config, "classification",
                                     effects, min_effect=0.0, limit=None)
        for item in items:
            self.assertGreaterEqual(item["effect"], 0.0)
            self.assertIn(item["position"], {"advance", "at_target"})

    def test_conditional_rule_shadows_unconditional_base(self):
        conditional = [rule for rule in TABLE.rules if rule.get("condition")]
        if not conditional:
            self.skipTest("规则表没有条件规则")
        rule = conditional[0]
        condition = rule["condition"]
        effects = {item["rule_id"]: abs(float(item["effect_z"])) + 0.5
                   for item in TABLE.rules}
        # 用条件规则命中的数据集去查：应只看到条件规则，而不是它的无条件基规则。
        config = _config_with(rule["family"], rule["param"],
                              TABLE.spec(rule["family"], rule["param"]),
                              rule["from_bucket"], "classification")
        items = TABLE.candidates_for(rule["family"], config, "classification",
                                     effects, min_effect=0.0, condition=condition,
                                     limit=None)
        ids = {item["rule_id"] for item in items}
        base_id = rule["rule_id"].split("@", 1)[0]
        if base_id in {r["rule_id"] for r in TABLE.rules}:
            self.assertNotIn(base_id, ids)

    def test_rule_id_parsing(self):
        """rule_id 形如 ``family|param|from>to[@dim:label]``，离线/运行期同源。"""
        for rule in TABLE.rules[:50]:
            family, param, source, target = kt_common.parse_rule_id(rule["rule_id"])
            self.assertEqual(family, rule["family"])
            self.assertEqual(param, rule["param"])
            self.assertEqual(source, rule["from_bucket"])
            self.assertEqual(target.split("@", 1)[0], rule["to_bucket"])


if __name__ == "__main__":
    unittest.main()
