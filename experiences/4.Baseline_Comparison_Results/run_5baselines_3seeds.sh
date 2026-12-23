#!/usr/bin/env bash
# =====================================================================
# 35 数据集 × 5 基线 × 3 随机种子 完整对比启动器
# =====================================================================
# 计划文件：configs/baseline_5methods_35ds_3seeds_b100.yaml
# 数据目录：Config/datasets_benchmark_v2.yaml（DATA/Benchmark_v2）
#   RS / BO / AC / AMG / LLM-CASH : 100 次评估
#   种子：42 / 43 / 44
#
# 执行顺序（每个方法一个阶段，阶段之间严格串行）：
#   RS → BO → AC → AMG → LLM-CASH
#   阶段内部 --workers 35 / --llm-workers 35。
#
# 线程预算：MODEL_THREADS=1，35 并发 × 1 线程 = 35 ≤ 64 物理核。
#
# 用法：
#   ./run_5baselines_3seeds.sh                 # 预检 + DRY-RUN
#   ./run_5baselines_3seeds.sh --run           # 正式运行
#   ./run_5baselines_3seeds.sh --run --force   # 忽略已有成功结果，全部新建 attempt
#   nohup setsid ./run_5baselines_3seeds.sh --run > logs/... 2>&1 &
#
# 中断与续跑：每个 run 完成后写 done.json；重跑同一命令会跳过已成功组合。
# 可用 PHASES_OVERRIDE 只跑剩余阶段，例如：
#   PHASES_OVERRIDE="AMG LLM-CASH" ./run_5baselines_3seeds.sh --run
# =====================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PLAN="$SCRIPT_DIR/configs/baseline_5methods_35ds_3seeds_b100.yaml"
CATALOG="$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"

PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
WORKERS="${WORKERS:-35}"
LLM_WORKERS="${LLM_WORKERS:-35}"
MODEL_THREADS="${MODEL_THREADS:-1}"
SEEDS="${SEEDS:-42,43,44}"
EXPERIMENT="${EXPERIMENT:-baseline_5methods_35ds_3seeds_b100}"
RESULTS_DIR="$SCRIPT_DIR/results/$EXPERIMENT"
LOG_DIR="$RESULTS_DIR/logs"

if [[ -n "${PHASES_OVERRIDE:-}" ]]; then
    read -r -a PHASES <<< "$PHASES_OVERRIDE"
else
    PHASES=(RS BO AC AMG LLM-CASH)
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
export PYTHONUNBUFFERED=1

if [[ "$RUN" -eq 1 ]]; then
    mkdir -p "$RESULTS_DIR" "$LOG_DIR"
    # 记录运行环境与代码状态，保证后续可复现、可解释耗时差异。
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
    "git_commit": run("git rev-parse HEAD"),
    "git_status_porcelain": run("git status --porcelain"),
    "packages": {},
}
for pkg in ["numpy","pandas","scipy","scikit-learn","xgboost","lightgbm","catboost","smac","torch"]:
    info["packages"][pkg] = run(f"{sys.executable} -c 'import {pkg}; print(getattr({pkg}, \"__version__\", \"unknown\"))'")
out.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"环境快照: {out}")
PY
    git -C "$PROJECT_ROOT" diff > "$RESULTS_DIR/code_state.patch" || true
    git -C "$PROJECT_ROOT" status --porcelain > "$RESULTS_DIR/code_state.status" || true
fi

echo "模式：$([[ "$RUN" -eq 0 ]] && echo '预检 + DRY-RUN（不训练、不调 LLM）' || echo '正式运行')"
echo "顺序：${PHASES[*]}"
echo "种子：$SEEDS"
echo "并发：workers=$WORKERS / llm-workers=$LLM_WORKERS / model_threads=$MODEL_THREADS"
echo "计划：$PLAN"
echo "数据目录：$CATALOG"
echo "结果目录：$RESULTS_DIR"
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
        --seeds "$SEEDS"
        --experiment "$EXPERIMENT"
        --workers "$WORKERS"
        --llm-workers "$LLM_WORKERS"
    )
    case "$phase" in
        AMG|LLM-CASH) cmd+=(--include-llm --confirm-llm-cost) ;;
    esac
    # 知识库重叠审计只需做一次（要加载 138 MB 的 kb_index.pkl）。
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
    if [[ "$RUN" -eq 1 ]]; then
        if ! "${cmd[@]}" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/${phase}.log"; then
            PHASE_FAILED+=("$phase")
            echo "警告：阶段 ${phase} 存在失败/超时的运行，记录后继续后续阶段。" >&2
        fi
    else
        "${cmd[@]}" "${EXTRA_ARGS[@]}"
    fi
    echo "阶段 ${phase} 用时 $((SECONDS - phase_start)) 秒"
    echo
done

if (( ${#PHASE_FAILED[@]} > 0 )); then
    echo "全部 ${#PHASES[@]} 个阶段结束，但以下阶段存在失败/超时的运行：" >&2
    printf '  - %s\n' "${PHASE_FAILED[@]}" >&2
    exit 1
fi
echo "全部 ${#PHASES[@]} 个阶段结束。"
