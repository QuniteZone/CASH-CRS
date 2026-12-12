"""KAMG-CASH V8: state-conditioned knowledge layer contract tests.

The tests are deliberately offline: a synthetic landscape and the real rule
table are enough to check the five V8 changes without calling an LLM or
touching the benchmark.
"""
import importlib
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

RULES = importlib.import_module("baselines.hpo.KAMG-CASH-v8.rules")
EVIDENCE = importlib.import_module("baselines.hpo.KAMG-CASH-v8.rule_evidence")
TERRAIN = importlib.import_module("baselines.hpo.KAMG-CASH-v8.terrain")


def _spec():
    return {
        "kind": "numeric",
        "numeric": {"scale": "linear",
                    "edges": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    "labels": ["[0,1)", "[1,2)", "[2,3)", "[3,4)", "[4,5]"],
                    "representative": [0.5, 1.5, 2.5, 3.5, 4.5]},
        "default": 0.5,
    }


class FakeLandscape:
    """Minimal landscape with one family and explicit blocks."""

    task_type = "classification"

    def __init__(self, blocks, params=("a", "b")):
        self.params = list(params)
        self.blocks = blocks  # dataset -> {"n_records", "nodes", "edges"}

    def task_ok(self, family):
        return family == "f"

    def active_params(self, family):
        return list(self.params)

    def spec(self, family, param):
        return _spec()

    def bucket_key(self, spec, value):
        edges = spec["numeric"]["edges"]
        number = float(value)
        if number < edges[0]:
            return "b0"
        if number > edges[-1]:
            return f"b{len(edges) - 2}"
        for index in range(len(edges) - 1):
            if edges[index] <= number < edges[index + 1]:
                return f"b{index}"
        return f"b{len(edges) - 2}"

    def bucket_label(self, family, param, key):
        return _spec()["numeric"]["labels"][int(str(key)[1:])]

    def has_block(self, dataset, family):
        return dataset in self.blocks

    def block(self, dataset, family):
        item = self.blocks.get(dataset)
        if not item:
            return None
        return {"dataset": dataset, "family": family,
                "n_records": item["n_records"]}

    def nodes(self, dataset, family):
        return self.blocks[dataset]["nodes"]

    def edges(self, dataset, family):
        return self.blocks[dataset]["edges"]

    def dependence_for(self, family, params, limit=12):
        return []

    def combo_from_config(self, activated, config):
        family = activated["family"]
        combos = {}
        for param in self.active_params(family):
            value = config.get(f"{family}__{param}")
            if value is None:
                return None
            combos[param] = self.bucket_key(self.spec(family, param), value)
        return ",".join(combos[name] for name in sorted(combos))

    def nearest_node(self, activated, key):
        nodes = activated["nodes"]
        if not nodes:
            return None, 99
        if key in nodes:
            return key, 0
        target = dict(zip(sorted(self.active_params(activated["family"])),
                          str(key).split(","))) if key else {}
        def distance(candidate):
            combo = nodes[candidate]["combo"]
            return sum(1 for name in combo if str(combo[name]) != str(target.get(name)))
        best = min(nodes, key=lambda candidate: (distance(candidate), candidate))
        return best, distance(best)


def _rule(rule_id, param, source, target, effect, support=10):
    return {
        "rule_id": rule_id, "family": "f", "param": param,
        "from_bucket": source, "to_bucket": target,
        "from_label": f"[{source}]", "to_label": f"[{target}]",
        "effect_z": effect, "support_datasets": support,
        "sign_consistency": 0.9, "task_scope": [],
    }


def _config(a, b):
    return {"f__a": a, "f__b": b}


class RuleFilterTest(unittest.TestCase):
    def test_task_filter_counts(self):
        cls = RULES.load_rules(task_type="classification")
        reg = RULES.load_rules(task_type="regression")
        all_rules = RULES.load_rules()
        self.assertEqual(cls["n_rules"], 50)
        self.assertEqual(reg["n_rules"], 48)
        self.assertEqual(all_rules["n_rules"], 51)

    def test_interval_filter_keeps_local_and_drops_distant(self):
        book = {"rules": [
            _rule("f|a|b0>b1", "a", "b0", "b1", 0.5),
            _rule("f|a|b3>b4", "a", "b3", "b4", -0.5),
        ], "n_datasets": 10}
        text, audit = RULES.render_rules(
            book, {"family_filter": True, "interval_filter": True,
                   "max_rules": 10, "active_families": ["f"],
                   "current_buckets": {"f": {"a": "b0", "b": "b0"}}})
        self.assertIn("dz=+0.500", text)
        self.assertNotIn("dz=-0.500", text)
        self.assertEqual(audit["n_rendered"], 1)
        self.assertGreaterEqual(audit["omitted_reasons"].get("distant_interval", 0), 1)

    def test_reverse_and_spans_are_labelled(self):
        book = {"rules": [
            _rule("f|a|b0>b1", "a", "b0", "b1", 0.5),
            _rule("f|a|b0>b3", "a", "b0", "b3", 0.7),
        ], "n_datasets": 10}
        text, _ = RULES.render_rules(
            book, {"family_filter": True, "interval_filter": True,
                   "max_rules": 10, "active_families": ["f"],
                   "current_buckets": {"f": {"a": "b1"}}})
        self.assertIn("[reverse]", text)
        self.assertIn("dz=-0.500", text)
        self.assertIn("[spans current interval]", text)


class RuleEvidenceTest(unittest.TestCase):
    def setUp(self):
        nodes = {"b0,b0": {"combo": {"a": "b0", "b": "b0"}, "n_records": 10,
                           "mean_z": 0.0},
                 "b1,b0": {"combo": {"a": "b1", "b": "b0"}, "n_records": 10,
                           "mean_z": 0.1}}
        self.landscape = FakeLandscape({"s": {"n_records": 20, "nodes": nodes,
                                              "edges": []}})
        self.rule = _rule("f|a|b0>b1", "a", "b0", "b1", 0.5)

    def _rows(self, costs):
        rows = []
        for index, (a, cost) in enumerate(costs, start=1):
            rows.append({"trial": index, "status": "SUCCESS", "cost": cost,
                         "family": "f", "config": _config(a, 0.5)})
        return rows

    def test_direct_tests_can_mark_a_conflict(self):
        rows = self._rows([(0.5, 0.5), (1.5, 0.6), (0.5, 0.55), (1.5, 0.65)])
        result = EVIDENCE.assess_rules([self.rule], rows, self.landscape,
                                       min_direct=2)
        item = result["f|a|b0>b1"]
        self.assertEqual(item["direct_attempts"], 2)
        self.assertEqual(item["direct_better"], 0)
        self.assertEqual(item["status"], "conflict")
        self.assertIn("f|a|b0>b1",
                      EVIDENCE.filter_ids(result, "filter", min_direct=2))
        self.assertEqual(EVIDENCE.filter_ids(result, "annotate"), set())

    def test_direct_improvement_marks_support(self):
        rows = self._rows([(0.5, 0.5), (1.5, 0.4)])
        result = EVIDENCE.assess_rules([self.rule], rows, self.landscape,
                                       min_direct=2)
        self.assertEqual(result["f|a|b0>b1"]["status"], "supported")


class TerrainWeightTest(unittest.TestCase):
    def _landscape(self):
        return FakeLandscape({
            "dense": {"n_records": 27104,
                      "nodes": {"b0,b0": {"combo": {"a": "b0", "b": "b0"},
                                          "n_records": 27104, "mean_z": -1.0}},
                      "edges": []},
            "similar": {"n_records": 202,
                        "nodes": {"b0,b0": {"combo": {"a": "b0", "b": "b0"},
                                            "n_records": 202, "mean_z": 1.0}},
                        "edges": []},
        })

    def test_similarity_and_cap_prevent_dense_block_domination(self):
        landscape = self._landscape()
        sim = {"dense": (2, 0.1), "similar": (0, 0.9)}
        nodes, _edges, members = TERRAIN._aggregate(
            landscape, "f", ["dense", "similar"], source_sim=sim,
            weight_mode="similarity", record_cap=200)
        node = nodes["b0,b0"]
        self.assertAlmostEqual(node["mean_z"], 0.8, places=6)
        self.assertLess(node["effective_datasets"], 1.3)
        self.assertEqual(node["n_datasets"], 2)
        self.assertEqual(len(members), 2)

    def test_record_mode_reproduces_v7_domination(self):
        landscape = self._landscape()
        sim = {"dense": (2, 0.1), "similar": (0, 0.9)}
        nodes, _edges, _members = TERRAIN._aggregate(
            landscape, "f", ["dense", "similar"], source_sim=sim,
            weight_mode="records", record_cap=0)
        node = nodes["b0,b0"]
        self.assertLess(node["mean_z"], -0.98)


class TerrainDirectionTest(unittest.TestCase):
    def _nodes(self):
        return {
            "b0,b0": {"combo": {"a": "b0", "b": "b0"}, "n_records": 10,
                      "mean_z": 0.0},
            "b1,b0": {"combo": {"a": "b1", "b": "b0"}, "n_records": 10,
                      "mean_z": 0.1},
            "b2,b0": {"combo": {"a": "b2", "b": "b0"}, "n_records": 10,
                      "mean_z": 0.2},
        }

    def _edges(self, dst):
        return [{"param": "a", "src": dst, "dst": "b0,b0", "dz": -0.5,
                 "usable": 1, "n_datasets": 1, "effective_datasets": 1.0}]

    def test_two_bucket_neighbour_is_rejected(self):
        nodes = self._nodes()
        lines, audit = TERRAIN._directions(
            FakeLandscape({"s": {"n_records": 10, "nodes": nodes,
                                 "edges": []}}),
            "f", nodes, self._edges("b2,b0"), "b0,b0",
            nodes["b0,b0"]["combo"], _config(0.5, 0.5), 8)
        self.assertEqual(lines, [])
        self.assertEqual(audit["fallback_rejected"], 1)

    def test_one_bucket_neighbour_is_used(self):
        nodes = self._nodes()
        lines, audit = TERRAIN._directions(
            FakeLandscape({"s": {"n_records": 10, "nodes": nodes,
                                 "edges": []}}),
            "f", nodes, self._edges("b1,b0"), "b0,b0",
            nodes["b0,b0"]["combo"], _config(0.5, 0.5), 8)
        self.assertEqual(len(lines), 1)
        self.assertIn("one bucket", lines[0])
        self.assertEqual(audit["fallback_rejected"], 1)


class AnchorTest(unittest.TestCase):
    def test_best_coverable_is_chosen(self):
        nodes = {"b1,b0": {"combo": {"a": "b1", "b": "b0"},
                           "n_records": 10, "mean_z": 0.1}}
        landscape = FakeLandscape({"s": {"n_records": 10, "nodes": nodes,
                                         "edges": []}})
        successes = [
            {"cost": 0.1, "config": _config(0.5, 0.5)},   # b0,b0 not covered
            {"cost": 0.2, "config": _config(1.5, 0.5)},   # b1,b0 covered
        ]
        anchor, key, source = TERRAIN._choose_anchor(
            landscape, "f", successes, nodes, [], "classification",
            "best_coverable")
        self.assertEqual(key, "b1,b0")
        self.assertEqual(source, "best_coverable")
        self.assertAlmostEqual(anchor["cost"], 0.2)

    def test_no_coverable_anchor_returns_none(self):
        nodes = {"b1,b0": {"combo": {"a": "b1", "b": "b0"},
                           "n_records": 10, "mean_z": 0.1}}
        landscape = FakeLandscape({"s": {"n_records": 10, "nodes": nodes,
                                         "edges": []}})
        successes = [{"cost": 0.1, "config": _config(2.5, 0.5)}]  # b2,b0
        anchor, key, source = TERRAIN._choose_anchor(
            landscape, "f", successes, nodes, [], "classification",
            "best_coverable")
        self.assertIsNone(anchor)
        self.assertIsNone(key)
        self.assertEqual(source, "none")


class RegistrationTest(unittest.TestCase):
    def test_aliases_and_slug(self):
        from baselines.core.config import (canonical_method_name,
                                           method_config_slug)
        self.assertEqual(canonical_method_name("kamg-cash-v8"), "KAMG-CASH-V8")
        self.assertEqual(method_config_slug("KAMG-CASH-V8"), "kamg_cash_v8")
        module = importlib.import_module("baselines.hpo.KAMG-CASH-v8")
        self.assertTrue(hasattr(module, "KAMGCASHV8"))


if __name__ == "__main__":
    unittest.main()
