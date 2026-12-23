"""KRG-CASH V11 command-line entry point.

Self-contained two-stage optimizer:
  Stage 1: historical-configuration retrieval queue;
  Stage 2: knowledge-guided LLM neighbourhood search (KT rules + KTG terrain).

The runtime lives in ``Methods/_shared/baselines/hpo/CASH-CRS-KAMG-v11`` and
does not import or inherit other HPO methods.
"""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("CASH-CRS-KAMG-V11")
