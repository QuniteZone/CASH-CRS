"""
运行随机搜索（RS）基线。

所有设置来自 Config/experiments/main_7methods_30ds_b100_qwen4.yaml（继承 common.yaml）；数据集名称在
Config/datasets.yaml 中定义。常用覆盖方式::

    cd Methods
    python RS/run.py                                  # 使用 rs.yaml
    python RS/run.py --dataset diabetes               # 换数据集
    python RS/run.py --max-iterations 100 --seed 7    # 临时改预算/种子
    python RS/run.py --set experiment.test_size=0.3   # 任意配置项
    python RS/run.py --print-config                   # 只打印有效配置
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("RS")
