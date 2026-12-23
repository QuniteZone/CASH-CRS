"""KRG-CASH V11 runtime package (self-contained).

The optimizer body is implemented in the sibling ``CASH-CRS-KAMG-v11.py`` and
re-exported here as ``CASHCRSKAMGV11``.  The runtime keeps its own vendored
modules (retrieval, rules, terrain, prompt, generation, transport) and does not
import any other registered method package.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PACKAGE = "baselines.hpo.CASH-CRS-KAMG-v11"
_RUNTIME_NAME = f"{_PACKAGE}._runtime"
_RUNTIME_FILE = Path(__file__).resolve().parent.parent / "CASH-CRS-KAMG-v11.py"

if _RUNTIME_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_FILE)
    if _spec is None or _spec.loader is None:  # pragma: no cover
        raise ImportError(f"无法加载 KRG-CASH V11 运行模块: {_RUNTIME_FILE}")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = _module
    _spec.loader.exec_module(_module)

CASHCRSKAMGV11 = sys.modules[_RUNTIME_NAME].CASHCRSKAMGV11

__all__ = ["CASHCRSKAMGV11", "space", "profile", "rules",
           "rule_evidence", "terrain", "prompt", "generate"]
