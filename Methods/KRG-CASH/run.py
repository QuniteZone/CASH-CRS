"""运行 KRG-CASH（知识引导检索与生成方法）。

方法实现位于共享 ``Methods/_shared/baselines/hpo/krg_cash`` 包，由共享 HPO
工厂加载；数据划分、输出、验证选择、最终 refit 与 test 评估全部由共享
``baselines.evaluation.runner`` 执行，与六基线采用同一套评估代码。

常用命令::

    cd Methods
    python KRG-CASH/run.py
    python KRG-CASH/run.py --dataset support2 --max-iterations 100
    python KRG-CASH/run.py --profile krg_cash --print-config
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("KRG-CASH")
