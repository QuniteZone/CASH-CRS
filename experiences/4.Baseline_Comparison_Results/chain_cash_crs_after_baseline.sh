#!/usr/bin/env bash
# =====================================================================
# 串联：等待五基线实验（PID 638961）结束后，自动启动 CASH-CRS 3-seed 评估
# =====================================================================
# 只在启动器进程消失后动手，避免与 LLM-CASH 阶段争抢 CPU/API。
# 启动前会核对 LLM-CASH 阶段确实结束（launcher.out 出现收尾标记），
# 然后以 nohup setsid 独立会话启动，SSH 断开不影响。
# =====================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BASELINE_PID="${BASELINE_PID:-638961}"
BASELINE_LOGS="$SCRIPT_DIR/results/baseline_5methods_35ds_3seeds_b100/logs"
CHAIN_LOG="$SCRIPT_DIR/results/baseline_5methods_35ds_3seeds_b100/logs/chain_cash_crs.out"

mkdir -p "$(dirname "$CHAIN_LOG")"

log() { echo "[$(date -Is)] $*" | tee -a "$CHAIN_LOG"; }

log "开始等待五基线启动器 PID=$BASELINE_PID 退出..."
while kill -0 "$BASELINE_PID" 2>/dev/null; do
    sleep 30
done

log "PID=$BASELINE_PID 已退出，等待 30s 让日志与 done.json 落盘..."
sleep 30

done_count=$(find "$SCRIPT_DIR/runs/baseline_5methods_35ds_3seeds_b100" -name done.json 2>/dev/null | wc -l)
log "已落盘 done.json: $done_count / 474"

if ! grep -q "全部 5 个阶段结束\|阶段 LLM-CASH 用时" "$BASELINE_LOGS/launcher.out" 2>/dev/null; then
    log "警告：launcher.out 中未见 LLM-CASH 阶段收尾标记，请人工确认后再启动。已退出。"
    exit 2
fi
log "LLM-CASH 阶段已收尾，启动 CASH-CRS 3-seed 评估。"

mkdir -p "$SCRIPT_DIR/results/cash_crs_35ds_3seeds_b50/logs"
cd "$PROJECT_ROOT"
nohup setsid "$SCRIPT_DIR/run_cash_crs_3seeds.sh" --run \
    >> "$SCRIPT_DIR/results/cash_crs_35ds_3seeds_b50/logs/launcher.out" 2>&1 &
new_pid=$!
log "CASH-CRS 启动器 PID=$new_pid"
