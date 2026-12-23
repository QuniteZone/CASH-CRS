"""
运行 AutoMHS-GPT（AMG）基线。

模型、服务地址、温度、超时与重试均来自 Config/experiments/main_7methods_30ds_b100_qwen4.yaml。
AMG 会实时调用 LLM，需先设置 API key（源码与 YAML 中都不保存密钥）::

    export AMG_API_KEY=sk-...        # 或 DEEPSEEK_API_KEY / OPENAI_API_KEY

常用命令::

    cd Methods
    python AMG/run.py                                  # 使用 amg.yaml
    python AMG/run.py --dataset iris --max-iterations 5
    python AMG/run.py --set method_options.one_shot=true
    python AMG/run.py --print-config                   # 打印配置（不含密钥）
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "_shared")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.config import run_method_cli


if __name__ == "__main__":
    run_method_cli("AMG")
