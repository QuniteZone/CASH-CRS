#!/usr/bin/env bash
# QG-CASH 全量运行的进度快照（只读，不修改任何运行状态）。
#
# 用法：
#   bash experiences/7.QG_CASH_Results/progress.sh [results 子目录]
#
# 输出：完成数 / 总数、每个数据集最后一次迭代记录、LLM 提示词计数、
# 以及失败或中止的运行。
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="${1:-qg_full_35ds_b100}"
RUNS="$ROOT/experiences/7.QG_CASH_Results/runs/$EXP"
RESULTS="$ROOT/experiences/7.QG_CASH_Results/results/$EXP"

total=$(python3 - "$RESULTS/specs.json" <<'PY' 2>/dev/null
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["specs"]))
except Exception:
    print("?")
PY
)

done_n=0
declare -a lines=()
for run in "$RUNS"/*/*/seed_*/attempt_*; do
    [ -d "$run" ] || continue
    dataset=$(basename "$(dirname "$(dirname "$run")")")
    log=$(ls "$run"/logs/*.log 2>/dev/null | head -1)
    # 产物在 result/（单数）下；此前写成 results/ 导致完成数永远是 0。
    final=$(ls "$run"/result/*.final.csv.gz 2>/dev/null | head -1)
    if [ -n "$final" ]; then
        done_n=$((done_n + 1))
        state="DONE"
    elif [ -n "$log" ]; then
        state="RUN"
    else
        state="INIT"
    fi
    last=""
    if [ -n "$log" ]; then
        last=$(grep -o "Iter [0-9]*/[0-9]* | best loss=[0-9.eE+-]*" "$log" | tail -1)
        [ -z "$last" ] && last=$(tail -1 "$log" | cut -c1-80)
    fi
    prompts=$(ls "$run"/prompts/qg_cash_free_*.txt 2>/dev/null | grep -vc repair)
    lines+=("$(printf '%-34s %-4s %-28s llm=%-3s' "$dataset" "$state" "$last" "${prompts:-0}")")
done

echo "== QG-CASH $EXP : $done_n/$total 完成 =="
printf '%s\n' "${lines[@]}" | sort
echo
echo "-- 失败/中止 --"
grep -l -i "Traceback\|RuntimeError" "$RUNS"/*/*/seed_*/attempt_*/stderr.log 2>/dev/null \
    | sed "s#$RUNS/##" || true
echo "（以上为空表示没有失败）"
