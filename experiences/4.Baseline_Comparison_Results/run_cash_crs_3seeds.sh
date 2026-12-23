#!/usr/bin/env bash
# =====================================================================
# 35 数据集 × CASH-CRS × 3 随机种子 评估启动器
# =====================================================================
# 计划文件：configs/cash_crs_35ds_3seeds_b50.yaml
# 数据目录：Config/datasets_benchmark_v2.yaml（DATA/Benchmark_v2）
#   CASH-CRS：默认配置档 default，预算 50 trial
#   种子：42 / 43 / 44
#
# 与 run_5baselines_3seeds.sh 保持完全相同的公平性设置：
#   统一 runner、统一数据划分、model_threads=1、隐藏 GPU、--workers 35。
#
# 用法：
#   ./run_cash_crs_3seeds.sh                 # 预检 + DRY-RUN
#   ./run_cash_crs_3seeds.sh --run           # 正式运行
#   nohup setsid ./run_cash_crs_3seeds.sh --run > logs/... 2>&1 &
# =====================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PLAN="$SCRIPT_DIR/configs/cash_crs_35ds_3seeds_b50.yaml"
CATALOG="$PROJECT_ROOT/Config/datasets_benchmark_v2.yaml"

PYTHON="${PYTHON:-/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python}"
WORKERS="${WORKERS:-35}"
MODEL_THREADS="${MODEL_THREADS:-1}"
SEEDS="${SEEDS:-42,43,44}"
EXPERIMENT="${EXPERIMENT:-cash_crs_35ds_3seeds_b50}"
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

# ~/.local 中的用户级包会遮蔽 venv（其中 scipy 已损坏），必须隔离。
export PYTHONNOUSERSITE=1
export CASH_MODEL_THREADS="$MODEL_THREADS"
export PYTHONUNBUFFERED=1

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

echo "模式：$([[ "$RUN" -eq 0 ]] && echo '预检 + DRY-RUN（不训练）' || echo '正式运行')"
echo "方法：CASH-CRS（profile=default，预算 50）"
echo "种子：$SEEDS"
echo "并发：workers=$WORKERS / model_threads=$MODEL_THREADS"
echo "计划：$PLAN"
echo "数据目录：$CATALOG"
echo "结果目录：$RESULTS_DIR"
echo

cd "$PROJECT_ROOT"

cmd=(
    "$PYTHON" -u "$SCRIPT_DIR/run_method_comparison.py"
    --plan "$PLAN"
    --catalog "$CATALOG"
    --methods CASH-CRS
    --seeds "$SEEDS"
    --experiment "$EXPERIMENT"
    --workers "$WORKERS"
    --check-kb
)
if [[ "$RUN" -eq 0 ]]; then
    cmd+=(--dry-run)
fi

echo "════════════════════════════════════════════════════════════"
echo "阶段 1/1：CASH-CRS"
echo "════════════════════════════════════════════════════════════"
phase_start=$SECONDS
if [[ "$RUN" -eq 1 ]]; then
    if ! "${cmd[@]}" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/CASH-CRS.log"; then
        echo "警告：CASH-CRS 阶段存在失败/超时的运行。" >&2
        echo "阶段 CASH-CRS 用时 $((SECONDS - phase_start)) 秒"
        exit 1
    fi
else
    "${cmd[@]}" "${EXTRA_ARGS[@]}"
fi
echo "阶段 CASH-CRS 用时 $((SECONDS - phase_start)) 秒"
echo "全部阶段结束。"
