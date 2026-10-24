#!/usr/bin/env bash
# =====================================================================
# 等 AMG 补跑全部结束后自动聚合 v2 六方法结果
# =====================================================================
# BO × road-safety 与 AMG × road-safety 按用户决定记为 timeout，
# 不再补跑；聚合脚本会保留成功记录并统计可用数据集。
#
# 用法：setsid nohup ./aggregate_when_done.sh > aggregate_v2.log 2>&1 < /dev/null &
# =====================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
EXPERIMENT="cash_comparison_35ds_v2_b100c50"

export PYTHONNOUSERSITE=1
cd "$PROJECT_ROOT"

sleep 15  # 让启动本脚本的 shell 先退出，避免 pgrep 误判

# ── 等待补跑 Python 进程退出（road-safety 会在 00:25 被超时终止）──
while pgrep -f "run_method_comparison.py.*--methods AMG" > /dev/null 2>&1; do
    echo "$(date '+%F %T') 等待 AMG 补跑结束 ..."
    sleep 300
done

# ── 等待补跑包装脚本本身退出（含最后的 402 扫描）──
while pgrep -f "rerun_amg_contaminated.sh" > /dev/null 2>&1; do
    sleep 30
done

echo "=============================================================="
echo "AMG 补跑已结束，开始聚合 | $(date '+%F %T')"
echo "=============================================================="

"$PYTHON" -u "$SCRIPT_DIR/aggregate_results.py" \
    --kind method \
    --experiment "$EXPERIMENT" \
    --catalog "$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"
rc=$?

echo "=============================================================="
echo "聚合结束 rc=$rc | $(date '+%F %T')"
echo "输出目录：$SCRIPT_DIR/results/$EXPERIMENT"
ls -la "$SCRIPT_DIR/results/$EXPERIMENT" 2>/dev/null
echo "=============================================================="
exit "$rc"
