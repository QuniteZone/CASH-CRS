#!/usr/bin/env bash
# =====================================================================
# LB-MCTS：30 数据集 × 3 seed × 100 次评估 高并发启动器
# =====================================================================
# 计划：configs/lb_mcts_30ds_3seeds_b100.yaml
# 数据：Config/datasets_benchmark_v2.yaml 的 30 个数据集（14 分类 / 16 回归）
# 预算：100 次；warmup=1/算法；搜索空间 22 分类 / 18 回归
#
# 并发方式与历史脚本一致：
#   --workers 30 --llm-workers 30，阶段内 30 个 run 同时启动；
#   MODEL_THREADS=1，30 并发 × 1 线程 = 30 ≤ 64 物理核。
#   若 DeepSeek 限流，可降低：LLM_WORKERS=15 ./run_lb_mcts_30ds_3seeds_b100.sh --run
#
# 用法：
#   ./run_lb_mcts_30ds_3seeds_b100.sh              # 预检 + DRY-RUN
#   ./run_lb_mcts_30ds_3seeds_b100.sh --run        # 正式运行
#   nohup ./run_lb_mcts_30ds_3seeds_b100.sh --run > log 2>&1 &
#
# 中断与续跑：每个 run 完成写 done.json；重跑同一命令会跳过成功组合，
# 被中断的组合会新建 attempt。
# =====================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PLAN="$SCRIPT_DIR/configs/lb_mcts_30ds_3seeds_b100.yaml"
CATALOG="$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"

PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
WORKERS="${WORKERS:-30}"
LLM_WORKERS="${LLM_WORKERS:-30}"
MODEL_THREADS="${MODEL_THREADS:-1}"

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

if [[ -f "$PROJECT_ROOT/Config/.env.local" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/Config/.env.local"
    set +a
fi
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    echo "错误：未设置 DEEPSEEK_API_KEY；LB-MCTS 预检会直接失败。" >&2
    exit 1
fi

# 历史脚本约定：隔离 ~/.local（旧 scipy 损坏），使用项目 env。
export PYTHONNOUSERSITE=1
export CASH_MODEL_THREADS="$MODEL_THREADS"

echo "模式：$([[ "$RUN" -eq 0 ]] && echo '预检 + DRY-RUN（不训练、不调 LLM）' || echo '正式运行')"
echo "并发：workers=$WORKERS / llm-workers=$LLM_WORKERS / model_threads=$MODEL_THREADS"
echo "计划：$PLAN"
echo "数据目录：$CATALOG"
echo

cd "$PROJECT_ROOT"

cmd=(
    "$PYTHON" -u "$SCRIPT_DIR/run_method_comparison.py"
    --plan "$PLAN"
    --catalog "$CATALOG"
    --methods LB-MCTS
    --workers "$WORKERS"
    --llm-workers "$LLM_WORKERS"
    --include-llm --confirm-llm-cost
)
if [[ "$RUN" -eq 0 ]]; then
    cmd+=(--dry-run)
fi

set -x
"${cmd[@]}" "${EXTRA_ARGS[@]}"
set +x

echo "LB-MCTS 阶段结束。"
