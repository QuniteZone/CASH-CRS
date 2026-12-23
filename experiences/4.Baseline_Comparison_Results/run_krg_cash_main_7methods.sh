#!/usr/bin/env bash
# One-click launcher: KRG-CASH + six baselines, 30 datasets x 3 seeds x 100 evals.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" && -f "$ROOT/Config/environment.paper.json" ]]; then
  PY="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["python_executable"])' "$ROOT/Config/environment.paper.json" 2>/dev/null || true)"
fi
PY="${PYTHON_BIN:-${PY:-python3}}"
if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python interpreter not found: $PY" >&2
  exit 2
fi
if ! PYTHONNOUSERSITE=1 "$PY" "$ROOT/experiences/4.Baseline_Comparison_Results/check_paper_environment.py"; then
  echo "WARN: current Python environment differs from Config/environment.paper.json" >&2
fi
if [[ -z "${CASH_LLM_EXTRA_BODY_JSON:-}" ]]; then
  export CASH_LLM_EXTRA_BODY_JSON='{"chat_template_kwargs": {"enable_thinking": false}}'
fi
PLAN="$ROOT/Config/experiments/main_7methods_30ds_b100_qwen4.yaml"
CATALOG="$ROOT/Config/datasets.yaml"
if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}${ANTHROPIC_API_KEY:-}${DEEPSEEK_API_KEY:-}" ]]; then
  echo "WARN: no LLM API key environment variable is set; LLM methods will fail preflight." >&2
fi
cd "$ROOT"
PYTHONNOUSERSITE=1 "$PY" experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan "$PLAN" --catalog "$CATALOG" --preset all \
  --include-llm --confirm-llm-cost \
  --workers "${WORKERS:-30}" --llm-workers "${LLM_WORKERS:-30}" "$@"
