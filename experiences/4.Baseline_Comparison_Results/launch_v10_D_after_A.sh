#!/usr/bin/env bash
# Wait for arm A runner to exit, then launch arm D (4 datasets, 4 workers).
set -u
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"
PY=/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python
EXP=experiences/4.Baseline_Comparison_Results
A_PID="${1:-1575075}"
while kill -0 "$A_PID" 2>/dev/null; do sleep 5; done
echo "[$(date '+%F %T')] arm A pid $A_PID exited; launching v10_screen_D"
RES="$EXP/results/v10_screen_D"
mkdir -p "$RES"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CASH_MODEL_THREADS=1
unset CUDA_VISIBLE_DEVICES
export CASH_LLM_EXTRA_BODY_JSON='{"chat_template_kwargs": {"enable_thinking": false}}'
export CASH_LLM_USAGE_LOG="$PWD/$RES/llm_usage.jsonl"
"$PY" -u "$EXP/run_method_comparison.py" \
  --plan "$EXP/configs/v10_screen_D.yaml" \
  --catalog Config/datasets_benchmark_v3.yaml \
  --methods CASH-CRS-KAMG-V10 \
  --include-llm --confirm-llm-cost --workers 4 --llm-workers 4 \
  > "$RES/run_nohup.log" 2>&1 < /dev/null
echo "[$(date '+%F %T')] END v10_screen_D rc=$?"
echo "[$(date '+%F %T')] D_WRAPPER_DONE"
