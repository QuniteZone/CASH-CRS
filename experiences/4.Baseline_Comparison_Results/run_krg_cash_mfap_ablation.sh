#!/usr/bin/env bash
# One-click launcher: MFAP three-arm ablation (default / no_clip / mfap).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON_BIN:-python3}"
CATALOG="$ROOT/Config/datasets_benchmark_v3.yaml"
if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}${ANTHROPIC_API_KEY:-}" ]]; then
  echo "WARN: ANTHROPIC_AUTH_TOKEN / ANTHROPIC_API_KEY is not set; LLM methods will fail preflight." >&2
fi
cd "$ROOT"
for ARM in default no_clip mfap; do
  PLAN="$ROOT/experiences/4.Baseline_Comparison_Results/configs/krg_cash/ablation_${ARM}_30ds_b100_qwen4.yaml"
  echo "=== Running KRG-CASH MFAP ablation arm: ${ARM} ==="
  PYTHONNOUSERSITE=1 "$PY" experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --plan "$PLAN" --catalog "$CATALOG" --preset all \
    --include-llm --confirm-llm-cost \
    --workers "${WORKERS:-30}" --llm-workers "${LLM_WORKERS:-30}" "$@"
done
