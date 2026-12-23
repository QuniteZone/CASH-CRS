"""KRG-CASH — shared HPO method adapter.

Implementation lives in ``baselines.hpo.krg_cash`` and is loaded by the shared
HPO factory. Evaluation, data splitting, selection and final refit are
performed by the shared runner.
"""
from __future__ import annotations

from baselines.hpo.krg_cash import KRGCASH, KRGRetrievalRuntime

__all__ = ["KRGCASH", "KRGRetrievalRuntime"]
