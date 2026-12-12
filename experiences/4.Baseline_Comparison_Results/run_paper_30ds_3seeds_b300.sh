#!/usr/bin/env bash
# 论文标准七方法对比启动器（草案）：30 数据集 × 3 seeds × 300 次。
#
# 统一环境：
#   /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python
# 关键：必须导出 PYTHONNOUSERSITE=1，否则 ~/.local 的 sklearn/ConfigSpace
# 会覆盖 venv，导致同一命令在不同 shell 下结果不同。
#
# 记录：
#   results/paper_30ds_3seeds_b300_v3/manifest.jsonl
#   results/paper_30ds_3seeds_b300_v3/llm_usage.jsonl
#   results/paper_30ds_3seeds_b300_v3/run_nohup.log
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
# XGBoost 3.2.0 是 CUDA 构建版：空字符串会 cudaErrorNoDevice。
# 必须保持该变量未设置；模型层会强制 device="cpu"。
unset CUDA_VISIBLE_DEVICES
# 与计划中的 runtime.model_threads=1 一致；30 进程也不会线程超订。
export CASH_MODEL_THREADS=1

# 先做环境门禁；不通过就不启动全量。
"${PYTHON_BIN}" experiences/4.Baseline_Comparison_Results/check_paper_environment.py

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
    "${PYTHON_BIN}" -c \
      'import json, os; print(json.load(open(os.path.expanduser("~/.claude/settings.json")))["env"]["ANTHROPIC_AUTH_TOKEN"])'
  )"
fi

mkdir -p experiences/4.Baseline_Comparison_Results/results/paper_30ds_3seeds_b300_v3
export CASH_LLM_USAGE_LOG="${PROJECT_ROOT}/experiences/4.Baseline_Comparison_Results/results/paper_30ds_3seeds_b300_v3/llm_usage.jsonl"

exec "${PYTHON_BIN}" -u \
  experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/paper_30ds_3seeds_b300.yaml \
  --catalog Config/datasets_benchmark_v3.yaml \
  --include-llm --confirm-llm-cost \
  --workers "${WORKERS:-30}" \
  --llm-workers "${LLM_WORKERS:-30}"
