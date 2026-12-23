#!/usr/bin/env bash
# One-click launcher: KRG-CASH + six baselines, 30 datasets x 3 seeds x 100 evals.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON_BIN:-python3}"
PLAN="$ROOT/experiences/4.Baseline_Comparison_Results/configs/krg_cash/main_7methods_30ds_b100_qwen4.yaml"
CATALOG="$ROOT/Config/datasets_benchmark_v3.yaml"
if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}${ANTHROPIC_API_KEY:-}" ]]; then
  echo "WARN: ANTHROPIC_AUTH_TOKEN / ANTHROPIC_API_KEY is not set; LLM methods will fail preflight." >&2
fi
cd "$ROOT"
PYTHONNOUSERSITE=1 "$PY" experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan "$PLAN" --catalog "$CATALOG" --preset all \
  --include-llm --confirm-llm-cost \
  --workers "${WORKERS:-30}" --llm-workers "${LLM_WORKERS:-30}" "$@"
