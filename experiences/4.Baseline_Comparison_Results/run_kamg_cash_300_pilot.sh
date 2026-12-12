#!/usr/bin/env bash
# 300 轮 pilot 启动脚本：4 个 LLM 方法 × 3 数据集 × seed 42。
#
# 使用自建中转站（OpenAI 兼容，Config/llm.yaml 已指向该地址）。
# ANTHROPIC_AUTH_TOKEN 只从 ~/.claude/settings.json 读取并导出，不打印。
# 运行记录：
#   - stdout/stderr: results/kamg_cash_300_pilot_3ds/run3_nohup.log
#   - manifest:      results/kamg_cash_300_pilot_3ds/manifest.jsonl
#   - token 用量:    results/kamg_cash_300_pilot_3ds/llm_usage_run3.jsonl
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

# DEEPSEEK_API_KEY 兜底；文件已 gitignore，值不打印。
if [[ -f Config/.env.local ]]; then
  set -a
  # shellcheck disable=SC1091
  source Config/.env.local
  set +a
fi

# 优先使用中转站的 ANTHROPIC_AUTH_TOKEN。
if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
  export ANTHROPIC_AUTH_TOKEN="$(
    /home/qinguozhong/miniconda3/bin/python3 -c \
      'import json, os; print(json.load(open(os.path.expanduser("~/.claude/settings.json")))["env"]["ANTHROPIC_AUTH_TOKEN"])'
  )"
fi

export CUDA_VISIBLE_DEVICES=
export PYTHONNOUSERSITE=1
export CASH_LLM_USAGE_LOG="${PROJECT_ROOT}/experiences/4.Baseline_Comparison_Results/results/kamg_cash_300_pilot_3ds/llm_usage_run3.jsonl"

exec /home/qinguozhong/miniconda3/bin/python3 -u \
  experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/kamg_cash_300_pilot_3ds.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --include-llm --confirm-llm-cost \
  --workers 1 \
  --llm-workers "${LLM_WORKERS:-4}"
