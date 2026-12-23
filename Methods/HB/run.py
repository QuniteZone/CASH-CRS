"""
运行 Hyperband（HB）基线。

所有设置来自 Config/experiments/main_7methods_30ds_b100_qwen4.yaml（继承 common.yaml），包括 SMAC 预算、
随机设计配置数与输出目录。常用覆盖方式::

    cd Methods
    python HB/run.py                                  # 使用 hb.yaml
    python HB/run.py --dataset wine
    python HB/run.py --set method_options.min_budget=5
    python HB/run.py --print-config                   # 只打印有效配置
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("HB")
