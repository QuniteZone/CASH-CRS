"""KRG-CASH standalone optimizer package (self-contained).

The package contains the retrieval runtime, knowledge-layer modules and the
`KRGCASH` optimizer class.  It depends only on the shared ``baselines.core``
framework and its own modules; it does not import or inherit other HPO method
packages.
"""
from __future__ import annotations

from .optimizer import KRGCASH

__all__ = ["KRGCASH"]
