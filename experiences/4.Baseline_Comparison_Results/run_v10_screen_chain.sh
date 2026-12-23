#!/usr/bin/env bash
# Run V10 screening arms C -> A -> B sequentially (9 datasets x seed 42, budget 100).
set -u
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"
PY=/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python
EXP=experiences/4.Baseline_Comparison_Results
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CASH_MODEL_THREADS=1
unset CUDA_VISIBLE_DEVICES
export CASH_LLM_EXTRA_BODY_JSON='{"chat_template_kwargs": {"enable_thinking": false}}'
# API key must be supplied by parent environment as ANTHROPIC_AUTH_TOKEN.
if [ -z "${ANTHROPIC_AUTH_TOKEN:-}" ]; then
  echo "ANTHROPIC_AUTH_TOKEN is not set" >&2
  exit 2
fi
for EXPNAME in v10_screen_C v10_screen_A v10_screen_B; do
  RES="$EXP/results/$EXPNAME"
  mkdir -p "$RES"
  export CASH_LLM_USAGE_LOG="$PWD/$RES/llm_usage.jsonl"
  echo "[$(date '+%F %T')] START $EXPNAME"
  "$PY" -u "$EXP/run_method_comparison.py" \
    --plan "$EXP/configs/$EXPNAME.yaml" \
    --catalog Config/datasets_benchmark_v3.yaml \
    --methods CASH-CRS-KAMG-V10 \
    --include-llm --confirm-llm-cost --workers 9 --llm-workers 9 \
    > "$RES/run_nohup.log" 2>&1 < /dev/null
  rc=$?
  echo "[$(date '+%F %T')] END $EXPNAME rc=$rc"
done
echo "[$(date '+%F %T')] ALL_DONE"
