"""KAMG-CASH runtime package: prompt assembly and terrain aggregation.

The optimizer body lives in the sibling ``KAMG-CASH.py``.  Python prefers a
directory over a same-named module, so this package explicitly loads the
runtime file and re-exports ``KAMGCASH``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PACKAGE = "baselines.hpo.KAMG-CASH"
_RUNTIME_NAME = f"{_PACKAGE}._runtime"
_RUNTIME_FILE = Path(__file__).resolve().parent.parent / "KAMG-CASH.py"

if _RUNTIME_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_FILE)
    if _spec is None or _spec.loader is None:  # pragma: no cover
        raise ImportError(f"无法加载 KAMG-CASH 运行模块: {_RUNTIME_FILE}")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = _module
    _spec.loader.exec_module(_module)

KAMGCASH = sys.modules[_RUNTIME_NAME].KAMGCASH

__all__ = ["KAMGCASH", "space", "profile", "rules", "terrain", "prompt", "generate"]
