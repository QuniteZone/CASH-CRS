"""Independence checks for the KRG-CASH V11 runtime.

KRG-CASH must be self-contained: it must not import or inherit the V8/V9/V10
registries (KAMG-CASH-v8, CASH-CRS-KAMG-v9/v10, KT-CASH, KTG-CASH, QG-CASH,
etc.).  This test guards the package boundary.
"""
import ast
import importlib
import re
import unittest
from pathlib import Path


class KRGCashIndependenceTests(unittest.TestCase):
    def test_runtime_is_self_contained_class(self):
        pkg = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v11")
        cls = pkg.CASHCRSKAMGV11
        self.assertEqual(cls.__bases__[0].__name__, "KTCASH")
        self.assertFalse(hasattr(pkg, "_V8_BASE"))
        # The direct base must be the vendored KTCASH class inside this package,
        # not an external HPO method implementation.
        self.assertTrue(cls.__bases__[0].__module__.startswith("baselines.hpo.CASH-CRS-KAMG-v11"))

    def test_no_imports_from_other_method_packages(self):
        root = Path(__file__).resolve().parents[1] / "_shared" / "baselines" / "hpo"
        target_files = [root / "CASH-CRS-KAMG-v11.py"] + sorted(
            (root / "CASH-CRS-KAMG-v11").glob("*.py"))
        forbidden = re.compile(r"baselines\.hpo\.[A-Za-z0-9_.\-]+")
        for file in target_files:
            source = file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(file))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if name.startswith("baselines.hpo.") and (
                            name.startswith("baselines.hpo.CASH-CRS-KAMG-v11")
                            or name.startswith("baselines.hpo.base")):
                        continue
                    self.assertIsNone(
                        re.match(r"baselines\.hpo\.", name),
                        f"{file.name} imports another method package: {name}")
            # Also guard dynamic import_module("baselines.hpo...") strings.
            for match in forbidden.finditer(source):
                ref = match.group(0)
                if (ref.startswith("baselines.hpo.CASH-CRS-KAMG-v11")
                        or ref == "baselines.hpo.base"
                        or ref.startswith("baselines.hpo.base.")):
                    continue
                self.fail(f"{file.name} references another HPO package: {ref}")

    def test_standalone_method_folder_is_self_contained(self):
        methods = Path(__file__).resolve().parents[1]
        standalone = methods / "KRG-CASH"
        self.assertTrue((standalone / "run.py").is_file())
        self.assertTrue((standalone / "krg_cash" / "optimizer.py").is_file())
        files = [standalone / "run.py"] + sorted(
            (standalone / "krg_cash").glob("*.py"))
        forbidden = re.compile(r"baselines\.hpo\.[A-Za-z0-9_.\-]+")
        forbidden_source = re.compile(
            r"V11|V10|V9|V8|V7|KAMG-CASH|KT-CASH|KTG-CASH|CASH-CRS|smart_clip"
        )
        for file in files:
            source = file.read_text(encoding="utf-8")
            for match in forbidden.finditer(source):
                ref = match.group(0)
                if (ref.startswith("baselines.hpo.KRG-CASH")
                        or ref == "baselines.hpo.base"
                        or ref.startswith("baselines.hpo.base.")):
                    continue
                self.fail(f"{file} imports another HPO package: {ref}")
            self.assertIsNone(
                forbidden_source.search(source),
                f"{file} still contains legacy version/method naming",
            )
        import sys
        if str(standalone) not in sys.path:
            sys.path.insert(0, str(standalone))
        mod = importlib.import_module("krg_cash.optimizer")
        self.assertEqual(mod.KRGCASH.__bases__[0].__name__, "KRGRetrievalRuntime")


if __name__ == "__main__":
    unittest.main()
