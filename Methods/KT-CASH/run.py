"""
运行 KT-CASH（方案 B：规则表 + 任务账本 + LLM 选择的 CASH 方法）。

实验设置来自 Config/methods/kt_cash.yaml；检索参数来自
Config/cash_crs/profiles/<profile>.yaml（profile 通过 extends 继承
Config/default.yaml 的知识库、元特征与归一化设置）。

与 CASH-CRS 的区别：推荐队列只提供初始 n_initial 条配置，其余预算由
冻结规则表（DATA/Knowledge/kt_cash/v1/rule_table.holdout.json）与任务账本
驱动，LLM 在候选表上做选择；预算始终跑满 max_iterations。

运行前加载密钥（文件已被 .gitignore 忽略）::

    set -a; source Config/.env.local; set +a

常用命令::

    cd Methods
    python KT-CASH/run.py                              # 使用 kt_cash.yaml 默认设置
    python KT-CASH/run.py --dataset wine --max-iterations 20
    python KT-CASH/run.py --list-profiles              # 查看可用检索配置档
    python KT-CASH/run.py --set second_stage.ablation=no_llm
    python KT-CASH/run.py --set second_stage.rule_policy=greedy
    python KT-CASH/run.py --print-config               # 打印组合后的有效配置
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("KT-CASH")
