#!/usr/bin/env python3
"""
Phase 3 全面失败分析脚本
逐数据集对比 Phase 2 推荐列表 vs Phase 3 评估结果，输出所有失败详情。
"""
import json
import os
import sys
from collections import defaultdict

# 路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC_DIR = os.path.join(BASE_DIR, "data", "phase2_recommendations")
EVAL_DIR = os.path.join(BASE_DIR, "data", "phase3_evaluations")
OUT_DIR = os.path.join(BASE_DIR, "test_py")

# ============================================================
# 1. 扫描所有推荐文件 vs 评估文件
# ============================================================
rec_files = sorted(os.listdir(REC_DIR))
eval_files = sorted(os.listdir(EVAL_DIR))

rec_names = {f.replace("_recommendation.json", "") for f in rec_files}
eval_names = {f.replace("_evaluation.json", "") for f in eval_files}

missing_eval = sorted(rec_names - eval_names)
print(f"\n{'='*60}")
print(f"推荐文件: {len(rec_files)}  评估文件: {len(eval_files)}")
print(f"缺少评估: {len(missing_eval)} → {missing_eval}")
print(f"{'='*60}\n")

# ============================================================
# 2. 逐数据集分析失败
# ============================================================
all_failures = []  # [(dataset, config_id, error, detail)]
all_missing = []   # [(dataset, config_id)] — 推荐里有但评估文件里没出现
all_timeouts = []  # [(dataset, config_id, wall_time)]
datasets_with_failures = 0
ooms_gpu = []      # GPU OOM 但被降级的

for fname in sorted(eval_files):
    with open(os.path.join(EVAL_DIR, fname)) as f:
        ev = json.load(f)

    dataset = fname.replace("_evaluation.json", "")
    e = ev.get("evaluation", {})
    results = e.get("results", {})
    failed_count = e.get("failed", 0)

    # 失败的配置
    dataset_fails = []
    for cid, r in results.items():
        if r.get("status") != "completed":
            err = r.get("error", "") or str(r.get("errors", [""])[0])
            detail = {
                "config_id": cid,
                "algorithm": r.get("algorithm", "?"),
                "error": err[:300],
                "wall_time_s": r.get("training_time_s"),
                "gpu_oom_fallback": r.get("gpu_oom_fallback", False),
            }
            all_failures.append((dataset, cid, err[:200], r.get("algorithm", "?")))
            dataset_fails.append(detail)
            if "timeout after" in err:
                all_timeouts.append((dataset, cid, r.get("training_time_s", 0)))

    # 对比推荐列表，找缺失的配置
    rec_name = fname.replace("_evaluation.json", "_recommendation.json")
    rec_path = os.path.join(REC_DIR, rec_name)
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            rec = json.load(f)
        cand = rec.get("recommendation", {}).get("candidate_configs", {})
        for cid in cand:
            if cid not in results:
                all_missing.append((dataset, cid))
                dataset_fails.append({
                    "config_id": cid,
                    "algorithm": cand[cid].get("algorithm_type", "?"),
                    "error": "MISSING: in recommendation but absent from evaluation results",
                })

    if dataset_fails:
        datasets_with_failures += 1

print(f"有失败/缺失的数据集数: {datasets_with_failures}")
print(f"失败配置总数: {len(all_failures)}")
print(f"缺失配置总数: {len(all_missing)}")
print(f"超时配置总数: {len(all_timeouts)}")

# ============================================================
# 3. 更详细的失败分析（读取 log 获取额外信息）
# ============================================================
# 从评估文件的结果中提取完整的失败原因
print(f"\n{'='*60}")
print("详细失败清单")
print(f"{'='*60}")

# 按错误类型归类
error_types = defaultdict(list)
for dataset, cid, err, algo in all_failures:
    if "timeout" in err.lower():
        category = "TIMEOUT"
    elif "out of memory" in err.lower() or "cuda" in err.lower():
        category = "GPU_OOM"
    elif "cannot instantiate" in err.lower():
        category = "INSTANTIATE_FAIL"
    elif "least populated class" in err.lower():
        category = "DATA_TOO_FEW_CLASSES"
    else:
        category = "OTHER"
    error_types[category].append((dataset, cid, err, algo))

for category, items in sorted(error_types.items()):
    print(f"\n  [{category}] {len(items)} 个")
    for dataset, cid, err, algo in sorted(items):
        print(f"    {dataset:45s} {algo:25s} {cid:35s} {err[:120]}")

# 缺失清单
print(f"\n  [MISSING] 推荐中有但评估结果中缺失 — {len(all_missing)} 个")
for dataset, cid in sorted(all_missing):
    print(f"    {dataset:45s} {cid}")

# 输出去重汇总
print(f"\n{'='*60}")
print("按数据集汇总")
print(f"{'='*60}")

# 重新扫描，按数据集输出
for fname in sorted(eval_files):
    with open(os.path.join(EVAL_DIR, fname)) as f:
        ev = json.load(f)

    dataset = fname.replace("_evaluation.json", "")
    e = ev.get("evaluation", {})
    results = e.get("results", {})
    total = e.get("total_configs_tested", 0)
    successful = e.get("successful", 0)
    failed = e.get("failed", 0)

    # 找缺失
    rec_name = fname.replace("_evaluation.json", "_recommendation.json")
    rec_path = os.path.join(REC_DIR, rec_name)
    missing_in_ds = []
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            rec = json.load(f)
        cand = rec.get("recommendation", {}).get("candidate_configs", {})
        for cid in cand:
            if cid not in results:
                missing_in_ds.append(cid)

    n_missing = len(missing_in_ds)

    if failed > 0 or n_missing > 0:
        print(f"\n[数据集] {dataset}")
        print(f"  total={total}, OK={successful}, FAIL={failed}, MISSING={n_missing}")
        for cid, r in results.items():
            if r.get("status") != "completed":
                err = r.get("error", "") or str(r.get("errors", [""])[0])
                print(f"    FAIL {cid:35s} {err[:150]}")
        for cid in missing_in_ds:
            print(f"    MISSING {cid}")

print(f"\n{'='*60}")
print("分析完毕")
print(f"{'='*60}")
