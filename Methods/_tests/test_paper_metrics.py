"""Offline tests for dedup and paper aggregation rules."""
import importlib
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_shared"))

DATA = importlib.import_module("baselines.core.data")


class DedupTests(unittest.TestCase):
    def test_deduplicate_frame_records_audit(self):
        frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
        audit = {}
        out = DATA._deduplicate_frame(frame, "unit-test", audit)
        self.assertEqual(len(out), 2)
        self.assertEqual(audit["n_rows_before_dedup"], 3)
        self.assertEqual(audit["n_rows_after_dedup"], 2)
        self.assertEqual(audit["n_duplicates_removed"], 1)


class AggregationRuleTests(unittest.TestCase):
    def setUp(self):
        import importlib.util
        path = (ROOT.parent / "experiences" / "4.Baseline_Comparison_Results"
                / "paper_aggregate.py")
        spec = importlib.util.spec_from_file_location("paper_aggregate_test", path)
        self.agg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.agg)

    def test_worst_rank_assigns_missing_last(self):
        row = self.agg._rank_row({"a": 0.9, "b": 0.8, "c": None}, 3, "worst_rank")
        self.assertEqual(row, {"a": 1.0, "b": 2.0, "c": 3.0})

    def test_drop_ignores_missing(self):
        row = self.agg._rank_row({"a": 0.9, "b": 0.8, "c": None}, 3, "drop")
        self.assertEqual(row, {"a": 1.0, "b": 2.0})

    def test_holm_is_monotone(self):
        adjusted = self.agg._holm([0.01, 0.04, 0.03])
        self.assertEqual(len(adjusted), 3)
        self.assertLessEqual(adjusted[0], 0.03)
        self.assertGreaterEqual(adjusted[1], adjusted[0])
        self.assertGreaterEqual(adjusted[2], adjusted[0])


if __name__ == "__main__":
    unittest.main()
