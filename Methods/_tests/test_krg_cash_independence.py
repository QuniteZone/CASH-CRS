"""KRG-CASH 共享 HPO 模块边界与独立性测试。

KRG-CASH 实现位于 ``Methods/_shared/baselines/hpo/krg_cash``，通过共享
``baselines.hpo`` 工厂加载，与其他方法使用同一套配置、runner、输出与评估
代码。该方法包不得导入或继承旧版 V8/V9/V10/V11 等已删除方法。
"""
import ast
import importlib
import re
import unittest
from pathlib import Path


class KRGCashSharedHPOTests(unittest.TestCase):
    def test_krg_cash_lives_in_shared_hpo_and_uses_shared_entry(self):
        methods = Path(__file__).resolve().parents[1]
        entry = methods / "KRG-CASH" / "run.py"
        self.assertTrue(entry.is_file())
        entry_source = entry.read_text(encoding="utf-8")
        self.assertIn('run_method_cli("KRG-CASH")', entry_source)
        self.assertNotIn('"KRG-CASH" / "krg_cash"', entry_source)

        hpo = methods / "_shared" / "baselines" / "hpo"
        self.assertTrue((hpo / "KRG-CASH.py").is_file())
        self.assertTrue((hpo / "krg_cash" / "__init__.py").is_file())
        self.assertTrue((hpo / "krg_cash" / "optimizer.py").is_file())
        self.assertTrue((hpo / "krg_cash" / "retrieval_runtime.py").is_file())
        self.assertFalse((methods / "KRG-CASH" / "krg_cash").exists())

    def test_no_legacy_method_imports_or_names(self):
        methods = Path(__file__).resolve().parents[1]
        hpo = methods / "_shared" / "baselines" / "hpo"
        files = [hpo / "KRG-CASH.py"] + sorted(
            (hpo / "krg_cash").glob("*.py"))
        allowed_hpo_prefixes = (
            "baselines.hpo.KRG-CASH",
            "baselines.hpo.krg_cash",
            "baselines.hpo.base",
        )
        hpo_ref = re.compile(r"baselines\.hpo\.[A-Za-z0-9_.\-]+")
        legacy_naming = re.compile(
            r"V11|V10|V9|V8|V7|KAMG-CASH|KT-CASH|KTG-CASH|CASH-CRS|smart_clip"
        )
        for file in files:
            source = file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(file))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if not name.startswith("baselines.hpo."):
                        continue
                    self.assertTrue(
                        name.startswith(allowed_hpo_prefixes),
                        f"{file} imports another HPO method package: {name}",
                    )
            for match in hpo_ref.finditer(source):
                ref = match.group(0)
                self.assertTrue(
                    ref.startswith(allowed_hpo_prefixes),
                    f"{file} references another HPO package: {ref}",
                )
            self.assertIsNone(
                legacy_naming.search(source),
                f"{file} still contains legacy version/method naming",
            )

    def test_optimizer_class_loads_through_shared_adapter(self):
        adapter = importlib.import_module("baselines.hpo.KRG-CASH")
        self.assertEqual(adapter.KRGCASH.__bases__[0].__name__,
                         "KRGRetrievalRuntime")
        self.assertEqual(
            adapter.KRGCASH.__bases__[0].__module__,
            "baselines.hpo.krg_cash.retrieval_runtime",
        )


if __name__ == "__main__":
    unittest.main()
