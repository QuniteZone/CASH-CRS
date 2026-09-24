"""
AutoCTR — 在线阶段入口 (re-export from aCTR.online)。

用法 (框架集成):
  from baselines.hpo import load_hpo_method
  optimizer = load_hpo_method("aCTR", history=history, cs=cs, exp_config=exp_config)
"""

from __future__ import annotations

import sys
import os

# ── 确保 baselines 包可导入 ──
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))  # hpo/
_BASE_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))  # Baselines/
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from baselines.hpo.aCTR.online import AutoCTR

__all__ = ["AutoCTR"]
