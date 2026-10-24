#!/usr/bin/env bash
# =====================================================================
# 35 数据集 × 6 方法完整对比启动器
# =====================================================================
# 计划文件：configs/cash_comparison_35ds_b100c50.yaml
#   RS / BO / AC / AMG / LLM-CASH : 100 次评估
#   CASH-CRS                      : 50 次评估（默认检索档 default：50/50/2）
#   其余设置全部沿用 Config/ 中的默认值。
#
# 执行顺序（每个方法一个阶段，阶段之间严格串行）：
#   RS → AC → BO → CASH-CRS → AMG → LLM-CASH
#   阶段内部 --workers 35 / --llm-workers 35 —— 该方法的 35 个数据集
#   同时启动。每个阶段单独调用一次 run_method_comparison.py --methods <名称>，
#   因此不会出现两个方法的数据集混在同一批 worker 里。
#
# 线程预算：
#   默认 MODEL_THREADS=1，即 35 个并发进程 × 1 线程 = 35 ≤ 64 物理核。
#   六个方法共用同一预算（含 CASH-CRS 的检索阶段）。若降低并发数，
#   可以同步调大：WORKERS=16 MODEL_THREADS=4（16 × 4 = 64）。
#
# 用法：
#   ./run_35ds_b100c50.sh                 # 只做预检 + 打印将执行的命令（不跑）
#   ./run_35ds_b100c50.sh --run           # 真正开始运行
#   ./run_35ds_b100c50.sh --run --force   # 忽略已有成功结果，全部新建 attempt
#   ./run_35ds_b100c50.sh --run --seeds 42,43,44
#   nohup ./run_35ds_b100c50.sh --run > run_35ds.log 2>&1 &
#
# 中断与续跑：
#   每个 run 完成后写 done.json。中途 Ctrl-C 或机器重启后重跑同一命令，
#   已成功的组合会自动跳过；被中断的组合会记为新 attempt。
#   各阶段共用同一个 results/<experiment>/manifest.jsonl（追加写），
#   汇总时用 aggregate_results.py 即可。
#   注意：plan.json / preflight.json / specs.json / status.json 是每次调用
#   覆盖写的，跑完后只保留最后一个阶段（LLM-CASH）的版本；逐次运行的权威
#   记录是 runs/<experiment>/**/done.json 与追加写的 manifest.jsonl。
#
# LLM 调用：
#   AMG / LLM-CASH 会产生付费 API 调用（约 35×100 + 35×10 次请求下限）。
#   35 路并发可能触发 DeepSeek 限流；如需保守，用 LLM_WORKERS=8。
# =====================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PLAN="$SCRIPT_DIR/configs/cash_comparison_35ds_b100c50.yaml"

PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
WORKERS="${WORKERS:-35}"
LLM_WORKERS="${LLM_WORKERS:-35}"
MODEL_THREADS="${MODEL_THREADS:-1}"

# 阶段顺序：严格按此串行，阶段内部全部数据集并发。
PHASES=(RS AC BO CASH-CRS AMG LLM-CASH)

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

# ~/.local 中的 243 个用户级包会遮蔽 venv（其中 scipy 已损坏），必须隔离。
export PYTHONNOUSERSITE=1
# 环境变量优先于 plan 中的 runtime.model_threads，便于按并发数调整。
export CASH_MODEL_THREADS="$MODEL_THREADS"

echo "模式：$([[ "$RUN" -eq 0 ]] && echo '预检 + DRY-RUN（不训练、不调 LLM）' || echo '正式运行')"
echo "顺序：${PHASES[*]}"
echo "并发：workers=$WORKERS / llm-workers=$LLM_WORKERS / model_threads=$MODEL_THREADS"
echo "计划：$PLAN"
echo

cd "$PROJECT_ROOT"

index=0
for phase in "${PHASES[@]}"; do
    index=$((index + 1))
    cmd=(
        "$PYTHON" -u "$SCRIPT_DIR/run_method_comparison.py"
        --plan "$PLAN"
        --methods "$phase"
        --workers "$WORKERS"
        --llm-workers "$LLM_WORKERS"
    )
    case "$phase" in
        AMG|LLM-CASH) cmd+=(--include-llm --confirm-llm-cost) ;;
    esac
    # 知识库重叠审计只需做一次（要加载 138 MB 的 kb_index.pkl）。
    if [[ "$index" -eq 1 ]]; then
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
    "${cmd[@]}" "${EXTRA_ARGS[@]}"
    set +x
    echo "阶段 ${phase} 用时 $((SECONDS - phase_start)) 秒"
    echo
done

echo "全部 ${#PHASES[@]} 个阶段结束。"
