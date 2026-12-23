"""Independence checks for the standalone KRG-CASH method package.

KRG-CASH lives in ``Methods/KRG-CASH`` and must not import or inherit legacy
method packages (KAMG-CASH / V8 / V9 / V10 / V11).  Its only shared dependencies
are the common framework modules under ``Methods/_shared/baselines/core`` and
``baselines.hpo.base``.
"""
import ast
import importlib
import re
import sys
import unittest
from pathlib import Path


class KRGCashStandaloneTests(unittest.TestCase):
    def test_standalone_method_folder_is_self_contained(self):
        methods = Path(__file__).resolve().parents[1]
        standalone = methods / "KRG-CASH"
        self.assertTrue((standalone / "run.py").is_file())
        self.assertTrue((standalone / "krg_cash" / "optimizer.py").is_file())
        files = [standalone / "run.py"] + sorted(
            (standalone / "krg_cash").glob("*.py"))

        method_pkg = re.compile(r"baselines\.hpo\.[A-Za-z0-9_.\-]+")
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
                        name == "baselines.hpo.base"
                        or name.startswith("baselines.hpo.base."),
                        f"{file} imports another HPO method package: {name}",
                    )
            for match in method_pkg.finditer(source):
                ref = match.group(0)
                self.assertTrue(
                    ref == "baselines.hpo.base"
                    or ref.startswith("baselines.hpo.base."),
                    f"{file} references another HPO package: {ref}",
                )
            self.assertIsNone(
                legacy_naming.search(source),
                f"{file} still contains legacy version/method naming",
            )

        if str(standalone) not in sys.path:
            sys.path.insert(0, str(standalone))
        mod = importlib.import_module("krg_cash.optimizer")
        self.assertEqual(mod.KRGCASH.__bases__[0].__name__, "KRGRetrievalRuntime")
        self.assertEqual(
            mod.KRGCASH.__bases__[0].__module__,
            "krg_cash.retrieval_runtime",
        )


if __name__ == "__main__":
    unittest.main()
