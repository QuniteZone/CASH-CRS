#!/usr/bin/env bash
# 单行进度快照，供 Monitor 每 10 分钟推送一次。
# 用法：progress_snapshot.sh [runs_dir] [total_datasets]
set -u
RUNS="${1:-experiences/7.QG_CASH_Results/runs/qg_v2_two_phase_35ds}"
TOTAL="${2:-35}"

now=$(date '+%H:%M')
done_count=$(find "$RUNS" -path '*/result/*.final.csv.gz' 2>/dev/null | wc -l)
failed=$(grep -rl -E 'Traceback|RuntimeError|CUDA error|Killed' \
    "$RUNS" --include=stdout.log 2>/dev/null | wc -l)

sum=0
started=0
laggard=""
laggard_it=101
while IFS= read -r f; do
    [ -z "$f" ] && continue
    started=$((started + 1))
    ds=$(basename "$(dirname "$(dirname "$(dirname "$f")")")")
    line=$(grep -E 'Iter [0-9]+/100' "$f" 2>/dev/null | tail -1)
    if [ -n "$line" ]; then
        it=$(printf '%s' "$line" | sed -E 's/.*Iter ([0-9]+)\/100.*/\1/')
    else
        it=0
    fi
    sum=$((sum + it))
    # 最慢只统计仍在运行的数据集；已完成的早停数据集 Iter 行停在 60/70，
    # 会把“最慢”错误地指向它们。
    if ! compgen -G "$(dirname "$f")/result/*.final.csv.gz" >/dev/null; then
        if [ "$it" -lt "$laggard_it" ]; then
            laggard_it=$it
            laggard="$ds 第${it}/100"
        fi
    fi
done < <(find "$RUNS" -name stdout.log 2>/dev/null)

echo "[$now] 完成 ${done_count}/${TOTAL} | 已启动 ${started} | 失败标记 ${failed} | 累计迭代 ${sum}/$((TOTAL * 100)) | 最慢 ${laggard:-无}"
