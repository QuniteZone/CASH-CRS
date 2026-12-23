#!/usr/bin/env bash
# =====================================================================
# KAMG-CASH V8 × 30 数据集 × 3 随机种子 完整对比启动器
# =====================================================================
# 计划文件：configs/kamg_cash_v8_30ds_3seeds_b100.yaml
# 数据目录：Config/datasets_benchmark_v2.yaml（DATA/Benchmark_v2）
# 方法：KAMG-CASH-V8（50 条 CASH-CRS 队列 + 10 轮 × 5 条 LLM），100 次评估
# 种子：42 / 43 / 44
#
# 与 run_qg_cash_v2_3seeds.sh 的关系：
#   - 独立脚本，不改动、不依赖 QG 或 5 基线启动器；可与之并存。
#   - 使用新 experiment 名，不会覆盖已有结果。
#   - 使用与 QG-CASH-V2 完全相同的 LLM API：DEEPSEEK_API_KEY、
#     model=deepseek-flash。密钥只从 Config/.env.local 或环境变量读取，
#     不写入任何日志/文件。
#
# 执行方式：
#   - 105 个 (dataset, seed) 任务一起进入 worker 池；
#     --workers 35 / --llm-workers 35。
#   - 中断后重跑同一命令会跳过已成功的 (dataset, seed)，自动续跑。
#
# 线程预算：MODEL_THREADS=1，35 并发 × 1 线程 = 35 ≤ 64 物理核。
# GPU 统一隐藏：xgboost 3.2.0 是 CUDA 构建，不隐藏时每次 fit 会探测 GPU，
# 单次 fit 从 0.07s 退化到数秒；对比实验本来就应统一在 CPU 后端。
#
# 用法：
#   ./run_kamg_cash_v8_3seeds.sh                 # 预检 + DRY-RUN
#   ./run_kamg_cash_v8_3seeds.sh --run           # 正式运行
#   ./run_kamg_cash_v8_3seeds.sh --run --force   # 忽略已有成功结果，全部新建 attempt
#   nohup setsid ./run_kamg_cash_v8_3seeds.sh --run > logs/kamg_v8_3seeds.out 2>&1 &
# =====================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PLAN="$SCRIPT_DIR/configs/kamg_cash_v8_30ds_3seeds_b100.yaml"
CATALOG="$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"

# KAMG-CASH 与 QG-CASH-V2 共用 miniconda3 环境；可用 PYTHON=... 覆盖。
PYTHON="${PYTHON:-/home/qinguozhong/miniconda3/bin/python3}"
WORKERS="${WORKERS:-35}"
LLM_WORKERS="${LLM_WORKERS:-35}"
MODEL_THREADS="${MODEL_THREADS:-1}"
SEEDS="${SEEDS:-42,43,44}"
EXPERIMENT="${EXPERIMENT:-kamg_cash_v8_30ds_3seeds_b100}"
RESULTS_DIR="$SCRIPT_DIR/results/$EXPERIMENT"
LOG_DIR="$RESULTS_DIR/logs"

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
if [[ ! -f "$PROJECT_ROOT/Config/methods/kamg_cash_v8.yaml" ]]; then
    echo "错误：方法配置不存在 Config/methods/kamg_cash_v8.yaml" >&2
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
    echo "错误：未设置 DEEPSEEK_API_KEY；KAMG-CASH-V8 需要付费 API 调用。" >&2
    exit 1
fi

# ~/.local 中的用户级包会遮蔽 venv（其中 scipy 已损坏），必须隔离。
export PYTHONNOUSERSITE=1
export CASH_MODEL_THREADS="$MODEL_THREADS"
export PYTHONUNBUFFERED=1
# 统一隐藏 GPU：避免 xgboost CUDA 探测造成的数百倍减速。
export CUDA_VISIBLE_DEVICES=""

if [[ "$RUN" -eq 1 ]]; then
    mkdir -p "$RESULTS_DIR" "$LOG_DIR"
    "$PYTHON" - "$RESULTS_DIR/environment.json" <<'PY'
import json, os, platform, subprocess, sys, time
from pathlib import Path
out = Path(sys.argv[1])
def run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as exc:
        return f"<error: {exc}>"
info = {
    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "hostname": platform.node(),
    "platform": platform.platform(),
    "python": sys.version,
    "python_executable": sys.executable,
    "cpu_count_logical": os.cpu_count(),
    "nproc": run("nproc"),
    "load_average": run("cat /proc/loadavg"),
    "memory": run("free -g"),
    "disk": run("df -h ."),
    "packages": {},
}
for pkg in ["numpy","pandas","scipy","scikit-learn","xgboost","lightgbm","catboost","smac","torch"]:
    info["packages"][pkg] = run(f"{sys.executable} -c 'import {pkg}; print(getattr({pkg}, \"__version__\", \"unknown\"))'")
out.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"环境快照: {out}")
PY
fi

echo "模式：$([[ "$RUN" -eq 0 ]] && echo '预检 + DRY-RUN（不训练、不调 LLM）' || echo '正式运行')"
echo "方法：KAMG-CASH-V8"
echo "种子：$SEEDS"
echo "并发：workers=$WORKERS / llm-workers=$LLM_WORKERS / model_threads=$MODEL_THREADS"
echo "解释器：$PYTHON"
echo "计划：$PLAN"
echo "数据目录：$CATALOG"
echo "结果目录：$RESULTS_DIR"
echo

cd "$PROJECT_ROOT"

cmd=(
    "$PYTHON" -u "$SCRIPT_DIR/run_method_comparison.py"
    --plan "$PLAN"
    --catalog "$CATALOG"
    --methods KAMG-CASH-V8
    --seeds "$SEEDS"
    --experiment "$EXPERIMENT"
    --workers "$WORKERS"
    --llm-workers "$LLM_WORKERS"
    --include-llm
    --confirm-llm-cost
)
if [[ "$RUN" -eq 0 ]]; then
    cmd+=(--dry-run)
fi

echo "════════════════════════════════════════════════════════════"
echo "KAMG-CASH-V8：$(date '+%F %T')"
echo "════════════════════════════════════════════════════════════"
phase_start=$SECONDS
if [[ "$RUN" -eq 1 ]]; then
    if ! "${cmd[@]}" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/KAMG-CASH-V8.log"; then
        echo "错误：KAMG-CASH-V8 存在失败/超时的运行；修复后重跑本命令即可续跑。" >&2
        exit 1
    fi
else
    "${cmd[@]}" "${EXTRA_ARGS[@]}"
fi
echo "KAMG-CASH-V8 用时 $((SECONDS - phase_start)) 秒"
echo
echo "完成：$RESULTS_DIR"
echo "聚合："
echo "  $PYTHON -u $SCRIPT_DIR/aggregate_results.py --kind method \\"
echo "    --experiment $EXPERIMENT --catalog $CATALOG"
echo "  $PYTHON -u $SCRIPT_DIR/report_3seed.py --experiment $EXPERIMENT"
