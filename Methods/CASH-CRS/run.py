"""
运行 CASH-CRS 检索推荐方法。

实验设置来自 Config/methods/cash_crs.yaml；检索参数来自
Config/cash_crs/profiles/<profile>.yaml（profile 通过 extends 继承
Config/default.yaml 的知识库、元特征与归一化设置）。

推荐配置由共享 evaluation 在验证集上评估，选优后只评估一次测试集；
推荐队列耗尽时提前停止，不用随机配置补足预算。

常用命令::

    cd Methods
    python CASH-CRS/run.py                            # 使用 cash_crs.yaml 的默认 profile
    python CASH-CRS/run.py --profile wide_recall      # 换检索配置档
    python CASH-CRS/run.py --list-profiles            # 查看可用配置档
    python CASH-CRS/run.py --set retrieval.top_k_sim=20 --set retrieval.n_push=3
    python CASH-CRS/run.py --dataset wine --max-iterations 15
    python CASH-CRS/run.py --print-config             # 打印组合后的有效配置
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("CASH-CRS")
