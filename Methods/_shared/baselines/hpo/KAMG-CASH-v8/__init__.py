"""KAMG-CASH V8 runtime package: state-conditioned knowledge injection.

The optimizer body lives in the sibling ``KAMG-CASH-v8.py``.  Python prefers a
directory over a same-named module, so this package explicitly loads the
runtime file and re-exports ``KAMGCASHV8``.

V8 keeps V7's budget shape (50 queue warm-up + 10 x 5 LLM) and replaces the
knowledge layer: task-filtered and interval-local rules, per-rule evidence,
best-coverable terrain anchors, competitive family slots, and similarity x
dataset-count terrain weights.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PACKAGE = "baselines.hpo.KAMG-CASH-v8"
_RUNTIME_NAME = f"{_PACKAGE}._runtime"
_RUNTIME_FILE = Path(__file__).resolve().parent.parent / "KAMG-CASH-v8.py"

if _RUNTIME_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_FILE)
    if _spec is None or _spec.loader is None:  # pragma: no cover
        raise ImportError(f"无法加载 KAMG-CASH V8 运行模块: {_RUNTIME_FILE}")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = _module
    _spec.loader.exec_module(_module)

KAMGCASHV8 = sys.modules[_RUNTIME_NAME].KAMGCASHV8

__all__ = ["KAMGCASHV8", "space", "profile", "rules", "rule_evidence",
           "terrain", "prompt", "generate"]
