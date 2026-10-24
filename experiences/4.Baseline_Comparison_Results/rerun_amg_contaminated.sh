#!/usr/bin/env bash
# =====================================================================
# AMG 污染格补跑
# =====================================================================
# 背景：2026-10-23 08:03–09:03 DeepSeek 账户返回 402 Insufficient Balance，
# AMG 的 819 次 LLM 调用失败后回退为随机配置。以下 19 个数据集受影响，
# 需要用同一计划、同一种子重跑；其余 16 个数据集在故障前完成，结果干净，
# 保持不动。
#
# 本脚本会等待当前 AMG 阶段（35 个 done.json 且无 AMG 进程）结束后，
# 再启动补跑，避免与正在运行的同方法进程争抢 attempt 目录。
# 补跑与启动器随后的 LLM-CASH 阶段可以并行（不同方法目录，互不冲突）。
#
# 用法：setsid nohup ./rerun_amg_contaminated.sh > rerun_amg.log 2>&1 < /dev/null &
# =====================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PLAN="$SCRIPT_DIR/configs/cash_comparison_35ds_v2_b100c50.yaml"
CATALOG="$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"
PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
EXPERIMENT="cash_comparison_35ds_v2_b100c50"
RUNS="$SCRIPT_DIR/runs/$EXPERIMENT"

CONTAMINATED=(
    # pol_201 已于 2026-10-23 15:4x 用 attempt_2 重跑成功（无 402），不再重跑。
    # 已完成但含 402 回退（8）
    beijing-pm25
    house_16H_574
    BachChoralHarmony_4552
    dry-bean
    delays_zurich_transport_42495
    scene_312
    socmob_541
    # 故障期间仍在运行（11）
    apartment-rent
    appliances-energy
    dota2
    gas-turbine
    ova-breast
    qsar-oral
    road-safety
    seoul-bike
    superconduct_43174
    tetouan-power
    wine-reviews
)
DATASETS=$(IFS=,; echo "${CONTAMINATED[*]}")

if [[ -f "$PROJECT_ROOT/Config/.env.local" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/Config/.env.local"
    set +a
fi
export PYTHONNOUSERSITE=1
export CASH_MODEL_THREADS=1

echo "=============================================================="
echo "AMG 补跑准备 | $(date '+%F %T')"
echo "待补跑数据集数：${#CONTAMINATED[@]}"
echo "数据集：$DATASETS"
echo "=============================================================="

# ── 等待当前 AMG 阶段结束 ──
# 以 AMG 父进程退出为准：个别数据集可能超时被终止而不写 done.json，
# 用 done=35 作条件会永远等不到。
while :; do
    done_count=$(find "$RUNS/AMG" -name done.json 2>/dev/null | wc -l)
    amg_procs=$(pgrep -fc "run_method_comparison.py.*--methods AMG" 2>/dev/null || true)
    amg_procs=${amg_procs:-0}
    if [[ "$amg_procs" -eq 0 ]]; then
        echo "$(date '+%F %T') 当前 AMG 阶段已结束（done=$done_count/35, procs=0）"
        break
    fi
    echo "$(date '+%F %T') 等待 AMG 阶段结束：done=$done_count/35, procs=$amg_procs"
    sleep 120
done

# ── 余额预检：余额不可用或为 0 时不启动，避免再次产生随机回退 ──
echo "$(date '+%F %T') 检查 DeepSeek 余额 ..."
balance_json=$(curl -s -m 20 https://api.deepseek.com/user/balance \
    -H "Authorization: Bearer ${DEEPSEEK_API_KEY:-}" || true)
echo "$balance_json"
if ! echo "$balance_json" | grep -q '"is_available": *true'; then
    echo "错误：DeepSeek 余额不可用，补跑已取消。请充值后重新运行本脚本。" >&2
    exit 2
fi

cd "$PROJECT_ROOT"

echo "=============================================================="
echo "开始 AMG 补跑 | $(date '+%F %T')"
echo "=============================================================="
set -x
"$PYTHON" -u "$SCRIPT_DIR/run_method_comparison.py" \
    --plan "$PLAN" \
    --catalog "$CATALOG" \
    --methods AMG \
    --datasets "$DATASETS" \
    --workers "${#CONTAMINATED[@]}" \
    --llm-workers "${#CONTAMINATED[@]}" \
    --force \
    --include-llm \
    --confirm-llm-cost
rc=$?
set +x

echo "=============================================================="
echo "AMG 补跑结束 rc=$rc | $(date '+%F %T')"
n402=$(grep -rla "402" "$RUNS/AMG" --include=stdout.log 2>/dev/null | wc -l)
echo "补跑后仍含 402 日志的数据集文件数：$n402"
echo "=============================================================="
exit "$rc"
