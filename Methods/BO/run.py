"""
运行贝叶斯优化（BO）基线。

所有设置来自 Config/experiments/main_7methods_30ds_b100_qwen4.yaml（继承 common.yaml），包括 n_warmup、
kappa、候选采样数、GP 核参数等。常用覆盖方式::

    cd Methods
    python BO/run.py                                  # 使用 bo.yaml
    python BO/run.py --dataset diabetes
    python BO/run.py --set method_options.kappa=1.96  # 临时改采集参数
    python BO/run.py --print-config                   # 只打印有效配置
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("BO")
