#!/usr/bin/env bash
# =====================================================================
# v2b 替换数据集补跑：raisin（替换 fri-c3-1000-25）
#                   online-shoppers（替换 road-safety）
# =====================================================================
# 只跑这两个新数据集 × 六方法，其余 33 个数据集沿用 v2a 的结果。
# 结束后自动按当前目录聚合（--filter-by-catalog 排除旧数据集记录）。
#
# 用法：setsid nohup ./run_v2b_replacements.sh > run_v2b_replacements.log 2>&1 < /dev/null &
# =====================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
PLAN="$SCRIPT_DIR/configs/cash_comparison_35ds_v2_b100c50.yaml"
CATALOG="$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"
EXPERIMENT="cash_comparison_35ds_v2_b100c50"
DATASETS="raisin,online-shoppers"
METHODS="RS,BO,AC,CASH-CRS,AMG,LLM-CASH"

if [[ -f "$PROJECT_ROOT/Config/.env.local" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/Config/.env.local"
    set +a
fi
export PYTHONNOUSERSITE=1
export CASH_MODEL_THREADS=1
cd "$PROJECT_ROOT"

echo "=============================================================="
echo "v2b 替换数据集补跑 | $(date '+%F %T')"
echo "数据集：$DATASETS"
echo "方法：$METHODS"
echo "=============================================================="

# ── 余额预检 ──
balance_json=$(curl -s -m 20 https://api.deepseek.com/user/balance \
    -H "Authorization: Bearer ${DEEPSEEK_API_KEY:-}" || true)
echo "$balance_json"
if ! echo "$balance_json" | grep -q '"is_available": *true'; then
    echo "错误：DeepSeek 余额不可用，未启动 LLM 方法。" >&2
    exit 2
fi

echo "=============================================================="
echo "开始运行 | $(date '+%F %T')"
echo "=============================================================="
"$PYTHON" -u "$SCRIPT_DIR/run_method_comparison.py" \
    --plan "$PLAN" \
    --catalog "$CATALOG" \
    --datasets "$DATASETS" \
    --methods "$METHODS" \
    --workers 2 \
    --llm-workers 2 \
    --force \
    --include-llm \
    --confirm-llm-cost
rc=$?

echo "=============================================================="
echo "运行结束 rc=$rc | $(date '+%F %T')"
n402=$(grep -rla "402" "$SCRIPT_DIR/runs/$EXPERIMENT" --include=stdout.log 2>/dev/null | wc -l)
echo "含 402 的日志文件数：$n402"
echo "=============================================================="

echo "开始聚合（只聚合当前 35 数据集目录）| $(date '+%F %T')"
"$PYTHON" -u "$SCRIPT_DIR/aggregate_results.py" \
    --kind method \
    --experiment "$EXPERIMENT" \
    --catalog "$CATALOG" \
    --filter-by-catalog
arc=$?

echo "=============================================================="
echo "全部结束 rc=$( [[ $rc -eq 0 && $arc -eq 0 ]] && echo 0 || echo 1 ) | $(date '+%F %T')"
echo "输出目录：$SCRIPT_DIR/results/$EXPERIMENT"
echo "=============================================================="
[[ $rc -eq 0 && $arc -eq 0 ]]
