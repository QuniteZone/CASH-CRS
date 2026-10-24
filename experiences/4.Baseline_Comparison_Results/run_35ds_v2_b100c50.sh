#!/usr/bin/env bash
# =====================================================================
# 35 数据集（v2）× 6 方法完整对比启动器
# =====================================================================
# 计划文件：configs/cash_comparison_35ds_v2_b100c50.yaml
# 数据目录：Config/datasets_benchmark_v2.yaml（DATA/Benchmark_v2）
#   RS / BO / AC / AMG / LLM-CASH : 100 次评估
#   CASH-CRS                      : 50 次评估（default：50/50/2）
#
# 执行顺序（每个方法一个阶段，阶段之间严格串行）：
#   RS → AC → BO → CASH-CRS → AMG → LLM-CASH
#   阶段内部 --workers 35 / --llm-workers 35。
#
# 线程预算：MODEL_THREADS=1，35 并发 × 1 线程 = 35 ≤ 64 物理核。
#
# 用法：
#   ./run_35ds_v2_b100c50.sh                 # 预检 + DRY-RUN（不训练、不调 LLM）
#   ./run_35ds_v2_b100c50.sh --run           # 正式运行
#   ./run_35ds_v2_b100c50.sh --run --force   # 忽略已有成功结果，全部新建 attempt
#   nohup ./run_35ds_v2_b100c50.sh --run > run_35ds_v2.log 2>&1 &
#
# 中断与续跑：每个 run 完成后写 done.json；重跑同一命令会跳过已成功组合。
# =====================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PLAN="$SCRIPT_DIR/configs/cash_comparison_35ds_v2_b100c50.yaml"
CATALOG="$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"

PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
WORKERS="${WORKERS:-35}"
LLM_WORKERS="${LLM_WORKERS:-35}"
MODEL_THREADS="${MODEL_THREADS:-1}"

# 可用 PHASES_OVERRIDE 只跑剩余阶段（断点续跑时避免重扫已完成的方法），
# 例如：PHASES_OVERRIDE="BO CASH-CRS AMG LLM-CASH" ./run_35ds_v2_b100c50.sh --run
if [[ -n "${PHASES_OVERRIDE:-}" ]]; then
    read -r -a PHASES <<< "$PHASES_OVERRIDE"
else
    PHASES=(RS AC BO CASH-CRS AMG LLM-CASH)
fi
PHASE_FAILED=()

RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --run) RUN=1 ;;
        *)     EXTRA_ARGS+=("$arg") ;;
    esac
done

if [[ ! -x "$PYTHON" ]]; then
    echo "错误：找不到 Python 解释器 $PYTHON（可用 PYTHON=... 覆盖）" >&2
    exit 1
fi
if [[ ! -f "$PLAN" ]]; then
    echo "错误：计划文件不存在 $PLAN" >&2
    exit 1
fi
if [[ ! -f "$CATALOG" ]]; then
    echo "错误：数据目录不存在 $CATALOG" >&2
    exit 1
fi

# 密钥只从环境变量读取；本地密钥文件已被 .gitignore 忽略，权限应为 600。
if [[ -f "$PROJECT_ROOT/Config/.env.local" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/Config/.env.local"
    set +a
fi
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    echo "错误：未设置 DEEPSEEK_API_KEY；AMG / LLM-CASH 预检会直接失败。" >&2
    exit 1
fi

# ~/.local 中的用户级包会遮蔽 venv（其中 scipy 已损坏），必须隔离。
export PYTHONNOUSERSITE=1
export CASH_MODEL_THREADS="$MODEL_THREADS"

echo "模式：$([[ "$RUN" -eq 0 ]] && echo '预检 + DRY-RUN（不训练、不调 LLM）' || echo '正式运行')"
echo "顺序：${PHASES[*]}"
echo "并发：workers=$WORKERS / llm-workers=$LLM_WORKERS / model_threads=$MODEL_THREADS"
echo "计划：$PLAN"
echo "数据目录：$CATALOG"
echo

cd "$PROJECT_ROOT"

index=0
for phase in "${PHASES[@]}"; do
    index=$((index + 1))
    cmd=(
        "$PYTHON" -u "$SCRIPT_DIR/run_method_comparison.py"
        --plan "$PLAN"
        --catalog "$CATALOG"
        --methods "$phase"
        --workers "$WORKERS"
        --llm-workers "$LLM_WORKERS"
    )
    case "$phase" in
        AMG|LLM-CASH) cmd+=(--include-llm --confirm-llm-cost) ;;
    esac
    # 知识库重叠审计只需做一次（要加载 138 MB 的 kb_index.pkl）；
    # 断点续跑从 BO 开始时不再重复审计。
    if [[ "$phase" == "RS" ]]; then
        cmd+=(--check-kb)
    fi
    if [[ "$RUN" -eq 0 ]]; then
        cmd+=(--dry-run)
    fi

    echo "════════════════════════════════════════════════════════════"
    echo "阶段 ${index}/${#PHASES[@]}：${phase}"
    echo "════════════════════════════════════════════════════════════"
    phase_start=$SECONDS
    set -x
    # 单个方法-数据集失败不应中止整轮实验：记住该阶段，继续后续阶段。
    if ! "${cmd[@]}" "${EXTRA_ARGS[@]}"; then
        PHASE_FAILED+=("$phase")
        echo "警告：阶段 ${phase} 存在失败/超时的运行，记录后继续后续阶段。" >&2
    fi
    set +x
    echo "阶段 ${phase} 用时 $((SECONDS - phase_start)) 秒"
    echo
done

if (( ${#PHASE_FAILED[@]} > 0 )); then
    echo "全部 ${#PHASES[@]} 个阶段结束，但以下阶段存在失败/超时的运行：" >&2
    printf '  - %s\n' "${PHASE_FAILED[@]}" >&2
    exit 1
fi
echo "全部 ${#PHASES[@]} 个阶段结束。"
