"""
运行 KTG-CASH（方案 A：知识地形引导的生成式 CASH）。

实验设置来自 Config/methods/ktg_cash.yaml；检索参数来自
Config/cash_crs/profiles/<profile>.yaml（profile 通过 extends 继承
Config/default.yaml 的知识库、元特征与归一化设置）。

与 KT-CASH 的区别：推荐队列同样只提供初始 n_initial 条配置，但其余预算
由**知识地形块**（DATA/Knowledge/ktg_cash/v1/blocks.holdout.db，含节点、
邻域边、参数依赖与族级先验）驱动；LLM 生成完整候选配置，确定性代码
负责实例化与校验。预算始终跑满 max_iterations。

运行前加载密钥（文件已被 .gitignore 忽略）::

    set -a; source Config/.env.local; set +a

常用命令::

    cd Methods
    python KTG-CASH/run.py                              # 使用 ktg_cash.yaml 默认设置
    python KTG-CASH/run.py --dataset wine --max-iterations 20
    python KTG-CASH/run.py --list-profiles              # 查看可用检索配置档
    python KTG-CASH/run.py --set second_stage.on_llm_failure=degrade
    python KTG-CASH/run.py --print-config               # 打印组合后的有效配置
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("KTG-CASH")
