"""CASH-CRS-KAMG-v10 command-line entry point.

Stage 1: CASH-CRS queue retrieval (50 queue configurations by default).
Stage 2: KAMG-CASH V8 state-conditioned rules/terrain + LLM generation.

The numerical behavior is inherited from KAMG-CASH-V8; V9 only exposes the
two-stage pipeline as a single method and adds pipeline audit labels.
"""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("CASH-CRS-KAMG-V10")
