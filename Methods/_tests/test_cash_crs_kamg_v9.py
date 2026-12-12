"""CASH-CRS-KAMG-v9 contract tests.

Offline tests for the merged method: registry aliases, config inheritance, and
the two-stage audit labels. Numerical behavior is inherited from KAMG-CASH-V8
and is covered by the V8 contract tests.
"""
import importlib
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_shared"))

V9 = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v9")
V9_RUNTIME = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v9._runtime")
QG = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v9.qg_instantiate")
CONFIG = importlib.import_module("baselines.core.config")


def _tiny_space():
    from ConfigSpace import (CategoricalHyperparameter, ConfigurationSpace,
                             UniformIntegerHyperparameter)
    cs = ConfigurationSpace(seed=0)
    cs.add_hyperparameter(CategoricalHyperparameter("__choice__", ["xgboost"]))
    cs.add_hyperparameter(
        UniformIntegerHyperparameter("xgboost__n_estimators", 10, 500,
                                     default_value=100))
    return cs


class CashCrsKamgV9ContractTests(unittest.TestCase):
    def test_is_self_contained(self):
        self.assertTrue(issubclass(V9.CASHCRSKAMGV9, V9._V8_BASE))
        self.assertTrue(
            V9.CASHCRSKAMGV9.__module__.startswith(
                "baselines.hpo.CASH-CRS-KAMG-v9"))
        self.assertIn("/CASH-CRS-KAMG-v9/", V9.prompt.__file__)

    def test_does_not_import_v8(self):
        root = ROOT / "_shared" / "baselines" / "hpo"
        paths = [root / "CASH-CRS-KAMG-v9.py"]
        paths += sorted((root / "CASH-CRS-KAMG-v9").glob("*.py"))
        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith(("import ", "from ")):
                    self.assertNotIn("KAMG-CASH-v8", stripped,
                                     f"{path}: {stripped}")

    def test_aliases_and_slug(self):
        for alias in ("CASH-CRS-KAMG-v9", "cash-crs-kamg-v9",
                      "cash_crs_kamg_v9", "cashcrskamgv9"):
            self.assertEqual(CONFIG.canonical_method_name(alias),
                             "CASH-CRS-KAMG-V9")
        self.assertEqual(CONFIG.method_config_slug("CASH-CRS-KAMG-V9"),
                         "cash_crs_kamg_v9")

    def test_config_is_self_contained(self):
        path = ROOT.parent / "Config" / "methods" / "cash_crs_kamg_v9.yaml"
        self.assertTrue(path.is_file(), path)
        import yaml
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertNotIn("kamg_cash_v8.yaml", payload.get("extends") or [])
        self.assertEqual(payload.get("extends"),
                         ["common.yaml", "../llm.yaml"])
        self.assertEqual(payload["second_stage"]["n_warm"], 50)
        self.assertIn("config_file_name", payload)

    def test_imports_with_other_methods_blocked(self):
        code = r"""
import importlib, importlib.abc, sys
sys.path.insert(0, {shared!r})
BLOCKED = (
    "baselines.hpo.KT-CASH", "baselines.hpo.KTG-CASH",
    "baselines.hpo.QG-CASH", "baselines.hpo.CASH-CRS",
    "baselines.hpo.KAMG-CASH-v8",
)
class BlockOthers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == b or fullname.startswith(b + ".") for b in BLOCKED):
            raise ImportError("other method blocked: " + fullname)
        return None
sys.meta_path.insert(0, BlockOthers())
m = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v9")
assert not [x for x in sys.modules if any(x == b or x.startswith(b + ".") for b in BLOCKED)]
print(m.CASHCRSKAMGV9.__name__)
""".format(shared=str(ROOT / "_shared"))
        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("CASHCRSKAMGV9", proc.stdout)

    def test_run_entrypoint_exists(self):
        path = ROOT / "CASH-CRS-KAMG-v9" / "run.py"
        self.assertTrue(path.is_file(), path)
        self.assertIn('run_method_cli("CASH-CRS-KAMG-V9")',
                      path.read_text(encoding="utf-8"))

    def test_stage2_audit_labels(self):
        obj = object.__new__(V9.CASHCRSKAMGV9)
        obj._stage2_audit = {"stage": "kamg_cash_v8"}
        with mock.patch.object(V9._V8_BASE, "_ensure_stage2",
                               lambda self: None):
            V9.CASHCRSKAMGV9._ensure_stage2(obj)
        self.assertEqual(obj._stage2_audit["stage"],
                         "cash_crs_kamg_v9")
        self.assertEqual(obj._stage2_audit["stage1"], "cash_crs")
        self.assertEqual(obj._stage2_audit["stage2"], "kamg_cash_v8")

    def test_pipeline_diagnostics(self):
        obj = object.__new__(V9.CASHCRSKAMGV9)
        obj.diagnostics = {}
        obj.recommendation = {}
        with mock.patch.object(V9._V8_BASE,
                               "_update_stage2_diagnostics",
                               lambda self: None):
            V9.CASHCRSKAMGV9._update_stage2_diagnostics(obj)
        pipeline = obj.recommendation["pipeline"]
        self.assertEqual(pipeline["method"], "CASH-CRS-KAMG-v9")
        self.assertEqual(pipeline["stage1"], "cash_crs")
        self.assertEqual(pipeline["stage2"], "kamg_cash_v8")
        self.assertIs(obj.diagnostics["pipeline"], pipeline)

    # ConfigSpace 0.6.1 的 ``name in cs`` 会抛
    # HyperparameterNotFoundError；V9 的未知参数/条件开关必须走“跳过”，
    # 不能让 LLM 的一次幻觉参数直接杀死整个数据集。
    def test_build_config_skips_unknown_parameter(self):
        config, errors = QG.build_config(
            _tiny_space(), "xgboost", {"not_a_param": 1})
        self.assertIsNone(config)
        self.assertTrue(errors)
        self.assertIn("不是族", errors[0])

    def test_build_config_handles_missing_guard(self):
        config, errors = QG.build_config(
            _tiny_space(), "xgboost", {"n_estimators": 100})
        self.assertEqual(errors, [])
        self.assertIsNotNone(config)
        self.assertEqual(config["xgboost__n_estimators"], 100)

    def test_strict_validation_skips_unknown_parameter(self):
        errors = V9_RUNTIME._strict_hyperparameter_errors(
            _tiny_space(), "xgboost", {"not_a_param": 1})
        self.assertTrue(errors)
        self.assertIn("not a parameter", errors[0])


if __name__ == "__main__":
    unittest.main()
