"""KRG-CASH command-line entry point (standalone method folder).

The optimizer package lives in ``Methods/KRG-CASH/krg_cash`` and depends only on
the shared ``Methods/_shared/baselines`` framework; it does not import or
inherit other registered HPO method packages.
"""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
for _p in (_SHARED_DIR, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("KRG-CASH")
