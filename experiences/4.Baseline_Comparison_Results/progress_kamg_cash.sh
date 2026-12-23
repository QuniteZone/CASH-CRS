#!/usr/bin/env bash
# KAMG-CASH 35ds × 3seeds 的进度快照（只读，不修改任何运行状态）。
#
# 用法：
#   bash experiences/4.Baseline_Comparison_Results/progress_kamg_cash.sh [experiment]
#
# 输出：完成数 / 总数、每个 seed 的完成数、正在运行的尝试及其最后一条
#       Iter 记录、LLM 提示词计数、失败/超时列表。
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
EXP="${1:-kamg_cash_35ds_3seeds_b100}"
RUNS="$ROOT/experiences/4.Baseline_Comparison_Results/runs/$EXP/KAMG-CASH"
RESULTS="$ROOT/experiences/4.Baseline_Comparison_Results/results/$EXP"
PY="${PYTHON:-/home/qinguozhong/miniconda3/bin/python3}"

total=$("$PY" - "$RESULTS/specs.json" <<'PY' 2>/dev/null
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["specs"]))
except Exception:
    print("105")
PY
)

done_n=0
running=0
failed=0
declare -a done_by_seed=()
declare -a running_lines=()
declare -a failed_lines=()

for seed_dir in "$RUNS"/*/seed_*; do
    [ -d "$seed_dir" ] || continue
    seed=$(basename "$seed_dir")
    ds=$(basename "$(dirname "$seed_dir")")
    # 该 seed 的最新 attempt
    attempt=$(ls -d "$seed_dir"/attempt_* 2>/dev/null | sort -V | tail -1)
    if [ -z "$attempt" ]; then
        running_lines+=("$(printf '%-34s %-8s %s' "$ds" "$seed" "INIT")")
        running=$((running + 1))
        continue
    fi
    final=$(ls "$attempt"/result/*.final.csv.gz 2>/dev/null | head -1)
    status=""
    if [ -f "$attempt/done.json" ]; then
        status=$("$PY" - "$attempt/done.json" <<'PY' 2>/dev/null
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("status", ""))
except Exception:
    print("")
PY
)
    fi
    if [ -n "$final" ] && [ "$status" = "success" ]; then
        done_n=$((done_n + 1))
        done_by_seed+=("$seed")
    elif [ "$status" = "failed" ] || [ "$status" = "timeout" ] || [ "$status" = "no_final" ]; then
        failed=$((failed + 1))
        failed_lines+=("$(printf '%-34s %-8s %s' "$ds" "$seed" "$status")")
    else
        running=$((running + 1))
        log=$(ls "$attempt"/logs/*.log 2>/dev/null | head -1)
        last=""
        if [ -n "$log" ]; then
            last=$(grep -o "Iter [0-9]*/[0-9]* | best loss=[0-9.eE+-]*" "$log" | tail -1)
            [ -z "$last" ] && last=$(tail -1 "$log" | cut -c1-70)
        fi
        prompts=$(ls "$attempt"/prompts/kamg_cash_round_*.txt 2>/dev/null \
            | grep -Ev '\.response\.txt$|_repair' | wc -l)
        running_lines+=("$(printf '%-30s %-8s %-30s llm=%s' "$ds" "$seed" "$last" "${prompts:-0}")")
    fi
done

echo "== KAMG-CASH $EXP : $done_n/$total 完成 | 运行中 $running | 失败 $failed =="
printf '   完成分布: seed42=%s seed43=%s seed44=%s\n' \
    "$(printf '%s\n' "${done_by_seed[@]:-}" | grep -c '^seed_42$')" \
    "$(printf '%s\n' "${done_by_seed[@]:-}" | grep -c '^seed_43$')" \
    "$(printf '%s\n' "${done_by_seed[@]:-}" | grep -c '^seed_44$')"
echo
if [ "${#running_lines[@]}" -gt 0 ]; then
    echo "-- 正在运行（最多列 40 条）--"
    printf '%s\n' "${running_lines[@]}" | head -40
    echo
fi
if [ "${#failed_lines[@]}" -gt 0 ]; then
    echo "-- 失败/超时 --"
    printf '%s\n' "${failed_lines[@]}"
    echo
fi
echo "-- manifest 状态 --"
"$PY" - "$RESULTS/manifest.jsonl" <<'PY' 2>/dev/null || true
import collections, json, sys
counts = collections.Counter()
try:
    for line in open(sys.argv[1], encoding="utf-8"):
        line = line.strip()
        if line:
            counts[json.loads(line).get("status", "?")] += 1
except Exception:
    pass
print("   " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) if counts else "   （尚未产生 manifest）")
PY
