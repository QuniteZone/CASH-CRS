"""
运行 LB-MCTS 基线（NeurIPS 2026, arXiv:2601.12355）。

所有设置来自 Config/experiments/main_7methods_30ds_b100_qwen4.yaml（共享 method_defaults 与顶层 llm 段）。
LLM 只从环境变量取密钥；没有密钥时自动退化为 BO/随机提案，仍可跑通。

常用命令::

    cd Methods
    export DEEPSEEK_API_KEY=...          # 可选；没有则纯 BO 模式
    python LB-MCTS/run.py --dataset wine --max-iterations 100
    python LB-MCTS/run.py --dataset iris --max-iterations 20 \
        --set method_options.use_llm=false
    python LB-MCTS/run.py --print-config
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("LB-MCTS")
