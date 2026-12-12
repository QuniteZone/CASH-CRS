"""
运行 QG-CASH（QGen-CASH：队列热启动 + LLM 自由生成）。

实验设置来自 Config/methods/qg_cash.yaml；检索参数来自
Config/cash_crs/profiles/<profile>.yaml。

与 KTG-CASH 的区别：没有知识地形层。前 n_initial 槽评估检索队列（默认
15 条，同族≤2、来源≤2），其余预算全部交给 LLM 写完整配置（默认 85 槽，
每 5 槽一个周期：分类 2 精修 : 2 换族 : 1 探索，回归 3:1:1）。提议失败
带原因修复一次，仍失败则用下一条未评估队列配置补位，不用随机配置顶替。

运行前加载密钥（文件已被 .gitignore 忽略）::

    set -a; source Config/.env.local; set +a

常用命令::

    cd Methods
    python QG-CASH/run.py                               # 使用 qg_cash.yaml 默认设置
    python QG-CASH/run.py --dataset wine --max-iterations 20
    python QG-CASH/run.py --set second_stage.n_initial=10
    python QG-CASH/run.py --print-config                # 打印组合后的有效配置
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("QG-CASH")
