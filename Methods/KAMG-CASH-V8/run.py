"""KAMG-CASH V8 command-line entry point.

V8 keeps V7's budget (50 queue + 10 x 5 LLM) and changes the knowledge layer:
task/interval-filtered rules with per-rule evidence, competitive terrain family
slots, best-coverable anchors, and similarity-weighted aggregation.

Use ``--set second_stage.compat_v7=true`` to reproduce V7's knowledge layer.
"""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("KAMG-CASH-V8")
