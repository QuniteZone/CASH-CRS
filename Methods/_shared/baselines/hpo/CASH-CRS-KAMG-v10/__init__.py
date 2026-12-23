"""CASH-CRS-KAMG-v9 runtime package (self-contained).

The optimizer body is vendored in the sibling ``CASH-CRS-KAMG-v9.py``.  This
package loads that file and re-exports ``CASHCRSKAMGV10``.  It intentionally
does not import any other method package (KT-CASH, KTG-CASH, QG-CASH,
CASH-CRS, KAMG-CASH-v8): deleting those methods must not break V9.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PACKAGE = "baselines.hpo.CASH-CRS-KAMG-v10"
_RUNTIME_NAME = f"{_PACKAGE}._runtime"
_RUNTIME_FILE = Path(__file__).resolve().parent.parent / "CASH-CRS-KAMG-v10.py"

if _RUNTIME_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_FILE)
    if _spec is None or _spec.loader is None:  # pragma: no cover
        raise ImportError(f"无法加载 CASH-CRS-KAMG-v10 运行模块: {_RUNTIME_FILE}")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = _module
    _spec.loader.exec_module(_module)

CASHCRSKAMGV10 = sys.modules[_RUNTIME_NAME].CASHCRSKAMGV10
_V8_BASE = sys.modules[_RUNTIME_NAME]._V8_BASE

__all__ = ["CASHCRSKAMGV10", "_V8_BASE", "space", "profile", "rules",
           "rule_evidence", "terrain", "prompt", "generate"]
