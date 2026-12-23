"""
运行 AutoCASH（AC）基线（仅分类）。

所有设置来自 Config/experiments/main_7methods_30ds_b100_qwen4.yaml（继承 common.yaml），包括资产目录、
GA 参数、历史优先级阈值与随机森林规模。常用覆盖方式::

    cd Methods
    python AC/run.py                                  # 使用 ac.yaml
    python AC/run.py --dataset wine
    python AC/run.py --set method_options.ga.population_size=20
    python AC/run.py --print-config                   # 只打印有效配置

注意：当前资产 assets_cash_kb 未排除 iris；ac.yaml 中
allow_target_overlap=true 仅用于冒烟测试，正式留出评估请改为 false。
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("AC")
