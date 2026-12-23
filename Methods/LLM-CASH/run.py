"""
运行 LLM-CASH 基线。

论文: "LLMs as In-Context Meta-Learners for Model and Hyperparameter
Selection" (arXiv:2510.26510)。

默认运行知识库驱动的 meta-informed 模式：只读 DATA/Storage/cash_kb.db，
从 DATA/SourceDatasets 对入选任务现场提取元信息。历史 CQ 仅作参考，当前
任务仍按验证 loss 选优；API 失败或没有可用推荐时明确报错，不退化为随机搜索。

所有设置来自 Config/experiments/main_7methods_30ds_b100_qwen4.yaml（模式、每轮配置数、模型、温度、
历史池上限、提示词目录等）。调用前设置 API key::

    export LLM_CASH_API_KEY=sk-...   # 或 DEEPSEEK_API_KEY / OPENAI_API_KEY

常用命令::

    cd Methods
    python LLM-CASH/run.py                             # 使用 llm_cash.yaml
    python LLM-CASH/run.py --dataset wine --max-iterations 20
    python LLM-CASH/run.py --set method_options.mode=zero_shot
    python LLM-CASH/run.py --print-config              # 打印配置（不含密钥）

运行时会把 system/user 提示词存一份到 Config 指定的 prompts_dir，便于逐字
复核提示词（论文附录可用）。
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("LLMCASH")
