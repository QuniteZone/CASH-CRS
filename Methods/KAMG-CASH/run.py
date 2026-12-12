"""KAMG-CASH command-line entry point."""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli

if __name__ == "__main__":
    run_method_cli("KAMG-CASH")
