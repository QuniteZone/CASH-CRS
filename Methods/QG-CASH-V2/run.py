"""
运行 QG-CASH v2（V5-C + 选择去偏 / 队列补位 / 族覆盖 / 精修锚点）。

实验设置来自 Config/methods/qg_cash_v2.yaml；检索参数来自
Config/cash_crs/profiles/<profile>.yaml。默认配置下 v2 与 V5-C 行为一致
（所有改进开关都有关闭值），实验中通过 ``--set second_stage.<key>=...``
逐个打开，做消融。

与 QG-CASH 的关系：v2 是子类，复用同一套检索、提示词、实例化与 LLM 调用
层；被替换的只有槽位周期、队列补位、族允许集合与最终选择口径。

运行前加载密钥（文件已被 .gitignore 忽略）::

    set -a; source Config/.env.local; set +a

常用命令::

    cd Methods
    python QG-CASH-V2/run.py --dataset iris --max-iterations 25
    python QG-CASH-V2/run.py --set second_stage.queue_slots=20
    python QG-CASH-V2/run.py --print-config
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("QG-CASH-V2")
