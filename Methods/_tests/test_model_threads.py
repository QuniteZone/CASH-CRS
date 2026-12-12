"""Uniform per-trial thread budget contract (no fitting, no network).

The budget lives in ``build_model_from_config`` so every method
(RS / BO / AC / AMG / LLM-CASH / CASH-CRS) receives exactly the same
thread count for the same model. These tests pin that contract down.
"""
import importlib
import os
import unittest
from unittest import mock

from baselines.core.models import build_model_from_config, get_model_threads

ENV = "CASH_MODEL_THREADS"


class ThreadBudgetTests(unittest.TestCase):

    def _build(self, choice, params=None, task_type="classification"):
        return build_model_from_config(
            choice, dict(params or {}), 42,
            task_type=task_type, n_features=10,
        )

    # ── 预算解析 ──

    def test_default_is_eight(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV, None)
            self.assertEqual(get_model_threads(), 8)

    def test_env_override(self):
        with mock.patch.dict(os.environ, {ENV: "3"}):
            self.assertEqual(get_model_threads(), 3)

    def test_invalid_env_falls_back(self):
        with mock.patch.dict(os.environ, {ENV: "not-a-number"}):
            self.assertEqual(get_model_threads(), 8)

    def test_zero_is_clamped_to_one(self):
        with mock.patch.dict(os.environ, {ENV: "0"}):
            self.assertEqual(get_model_threads(), 1)

    # ── sklearn 树/NN 模型走 n_jobs ──

    def test_random_forest_uses_budget(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("random_forest", {"n_estimators": 10})
        self.assertEqual(est.n_jobs, 5)

    def test_extra_trees_uses_budget(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("extra_trees", {"n_estimators": 10},
                              task_type="regression")
        self.assertEqual(est.n_jobs, 5)

    def test_knn_uses_budget(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("k_nearest_neighbors", {"n_neighbors": 3})
        self.assertEqual(est.n_jobs, 5)

    def test_explicit_n_jobs_is_preserved(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("random_forest",
                              {"n_estimators": 10, "n_jobs": 2})
        self.assertEqual(est.n_jobs, 2)

    def test_model_without_n_jobs_still_builds(self):
        # DecisionTree 没有 n_jobs；写入会直接报 TypeError。
        est = self._build("decision_tree", {"max_depth": 3})
        self.assertIsNotNone(est)

    # ── GBDT 库走各自的线程参数 ──

    def test_xgboost_uses_budget(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("xgboost", {"n_estimators": 10})
        self.assertEqual(est.n_jobs, 5)

    def test_lightgbm_uses_budget(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("lightgbm", {"n_estimators": 10})
        self.assertEqual(est.num_threads, 5)

    def test_catboost_uses_budget(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("catboost", {"iterations": 10})
        self.assertEqual(est.get_params()["thread_count"], 5)

    def test_explicit_gbdt_threads_is_preserved(self):
        with mock.patch.dict(os.environ, {ENV: "5"}):
            est = self._build("xgboost",
                              {"n_estimators": 10, "n_jobs": 2})
        self.assertEqual(est.n_jobs, 2)

    # ── XGBoost 3.2.0 CUDA 构建版必须强制走 CPU ──

    def test_xgboost_forced_to_cpu(self):
        est = self._build("xgboost", {"n_estimators": 10})
        self.assertEqual(est.get_params()["device"], "cpu")

    def test_xgboost_historical_cuda_params_are_overridden(self):
        est = self._build("xgboost", {
            "n_estimators": 10,
            "device": "cuda",
            "tree_method": "gpu_hist",
            "gpu_id": 0,
        })
        params = est.get_params()
        self.assertEqual(params["device"], "cpu")
        self.assertEqual(params["tree_method"], "hist")
        self.assertNotIn("gpu_id", params)


class CashCrsRetrievalBudgetTests(unittest.TestCase):
    """CASH-CRS 的检索阶段也使用同一预算（不经过 build_model_from_config）。"""

    def test_meta_feature_extraction_uses_shared_budget(self):
        import sys
        from pathlib import Path

        import pandas as pd

        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)

        import MetaFeatures.extractor as extractor_module

        crs = importlib.import_module("baselines.hpo.CASH-CRS")

        captured = {}

        class _FakeExtractor:
            def __init__(self, enable_implicit=False, n_jobs=None):
                captured["n_jobs"] = n_jobs

            def run(self, X, y, task_type=None):
                return {"meta_features": {"nr_inst": 3.0}}, None

        X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 1.0, 2.0]})
        y = pd.Series([0, 1, 0])

        with mock.patch.dict(os.environ, {ENV: "5"}), \
                mock.patch.object(extractor_module, "MetaFeatureExtractor",
                                  _FakeExtractor):
            features = crs._extract_meta_features(X, y, "classification")

        self.assertEqual(captured["n_jobs"], 5)
        self.assertEqual(features, {"nr_inst": 3.0})

    def test_extractor_defaults_to_serial(self):
        import sys
        from pathlib import Path

        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)

        from MetaFeatures.extractor import MetaFeatureExtractor

        self.assertIsNone(MetaFeatureExtractor().n_jobs)


if __name__ == "__main__":
    unittest.main()
