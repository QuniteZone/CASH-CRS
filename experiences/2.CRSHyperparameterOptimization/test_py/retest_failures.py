#!/usr/bin/env python3
"""
Phase 3 失败配置专项重测 — 更新自 run_phase3.log 全面分析结果。

失败来源（84 数据集，6.7h 运行）：
  GPU OOM（3 个数据集）：
    - analcatdata_dmft_469:  RANDOM_02 (XGBoost GPU OOM)
    - GesturePhaseSegmentationProcessed_4538: tabr_971bbece9c420b74, BASELINE_XGBoost
    - car_40975:  tabr_971bbece9c420b74
  Timeout（2 个数据集，3600s）：
    - GTSRB-HOG03_41989:  3 个配置超时
    - isolet_300:  6 个配置超时
  NaiveBayes 数值警告（1 个数据集）：
    - helena_41169:  MultinomialNB 产生 NaN 预测，评估分数可能不可靠

使用方法：
    cd experiences/2.CRSHyperparameterOptimization/
    python test_py/retest_failures.py                    # 运行全部
    python test_py/retest_failures.py --list             # 列出用例不执行
    python test_py/retest_failures.py --subset 2         # 仅 GPU OOM

日志输出到 test_py/logs_retest/ 目录。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

# ===================================================================
# 测试用例定义
# ===================================================================
# (dataset, config_id, 严重度, 错误类型)
#
# 严重度 1：GPU OOM（已添加 CPU 降级，预期可完成）
# 严重度 2：Timeout（需更长超时）
# 严重度 3：数值警告（结果可能不可靠，需验证）
# 严重度 4：max_features 不兼容（代码已修复，预期通过）

TEST_CASES = [
    # ========== 严重度 1：GPU OOM ==========
    ("analcatdata_dmft_469", "RANDOM_02", 1, "gpu_oom"),
    ("GesturePhaseSegmentationProcessed_4538", "tabr_971bbece9c420b74", 1, "gpu_oom"),
    ("GesturePhaseSegmentationProcessed_4538", "BASELINE_XGBoost", 1, "gpu_oom"),
    ("car_40975", "tabr_971bbece9c420b74", 1, "gpu_oom"),

    # ========== 严重度 2：Timeout ==========
    ("GTSRB-HOG03_41989", "askl_52cb62d8afe8a6a3", 2, "timeout_3600s"),
    # ("GTSRB-HOG03_41989", "askl_b7950d5b44b871e1", 2, "timeout_3600s"),
    # ("GTSRB-HOG03_41989", "e1m_6e1bd08dcd882498", 2, "timeout_3600s"),
    # ("isolet_300", "askl_52cb62d8afe8a6a3", 2, "timeout_3600s"),
    # ("isolet_300", "askl_b7950d5b44b871e1", 2, "timeout_3600s"),
    # ("isolet_300", "askl_31a285ef47c41b90", 2, "timeout_3600s"),
    # ("isolet_300", "e1m_2104df5293960b85", 2, "timeout_3600s"),
    # ("isolet_300", "askl_3b2f30df3e4b33ee", 2, "timeout_3600s"),
    # ("isolet_300", "e1m_f241f99bdb5f2306", 2, "timeout_3600s"),

    # ========== 严重度 3：数值警告 ==========
    # heart-h_51: BernoulliNB 使用 alpha=0.0（零平滑），log(0) = -inf
    # 来自 pmlb 推荐器生成的配置
    ("heart-h_51", "pmlb_0d9bfa4de0ecec65", 3, "bernoulli_alpha0"),
    ("heart-h_51", "pmlb_2db95f5b91e13d10", 3, "bernoulli_alpha0"),

    # ========== 严重度 4：max_features 不兼容（已修复，预期通过）==========
    # Phase 3 运行时失败的 9 个配置：
    # PMLB 推荐器生成了 max_features='sqrt'/'log2'/None，这些值对 GBDT/RF 合法，
    # 但别名系统路由 GradientBoostingClassifier → HistGradientBoostingClassifier，
    # 而 HistGB 只接受 float ∈ (0.0, 1.0]。代码已修复（instantiate_model 中换算）。
    ("ada_41156", "pmlb_41e72f4a7100a66f", 4, "max_features_sqrt"),
    ("compas-two-years_42192", "pmlb_672e3b0c12502f35", 4, "max_features_None"),
    ("compas-two-years_42192", "pmlb_932ef91c397033ed", 4, "max_features_None"),
    ("compas-two-years_42192", "pmlb_e61c13d2ba177a02", 4, "max_features_None"),
    ("compas-two-years_42192", "pmlb_70433e7a4953ed37", 4, "max_features_None"),
    ("fri_c3_1000_10_740", "pmlb_ce52f9fab08affb6", 4, "max_features_None"),
    ("lupus_472", "pmlb_67a434d8d9cf7ba9", 4, "max_features_log2"),
    ("electricity_151", "RANDOM_02", 4, "max_features_sqrt"),
    ("semeion_1501", "pmlb_017744d8435bf7ea", 4, "max_features_sqrt"),
]

# ===================================================================
# 执行逻辑
# ===================================================================

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs_retest")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RUN_SCRIPT = os.path.join(PROJECT_DIR, "3_run_configs.py")

# Timeout 类型用例的默认超时（分钟）
TIMEOUT_CASE_TIMEOUT = 120


def load_isolet_remaining():
    """读取 isolet_300 所有候选配置，返回仍未完成的用例列表。"""
    isolet_rec = os.path.join(
        PROJECT_DIR, "data", "phase2_recommendations",
        "isolet_300_recommendation.json"
    )
    if not os.path.exists(isolet_rec):
        print("  [WARN] isolet_300 推荐文件不存在，跳过")
        return []

    with open(isolet_rec) as f:
        rec = json.load(f)
    cand = rec.get("recommendation", {}).get("candidate_configs", {})

    isolet_eval = os.path.join(
        PROJECT_DIR, "data", "phase3_evaluations",
        "isolet_300_evaluation.json"
    )
    existing = set()
    if os.path.exists(isolet_eval):
        with open(isolet_eval) as f:
            ev = json.load(f)
        existing = set(ev.get("evaluation", {}).get("results", {}).keys())

    cases = []
    for cid in cand:
        if cid not in existing:
            cases.append(("isolet_300", cid, 2, "isolet_remaining"))
    return cases


def run_test(dataset, config_id, timeout_minutes=60, dry_run=False):
    """执行单个测试用例，返回 (success, elapsed_s, result_json)。"""
    cmd = [sys.executable, RUN_SCRIPT, dataset, config_id]
    if dry_run:
        print(f"  [DRY-RUN] {' '.join(cmd)}")
        return None, 0, None

    timeout_sec = timeout_minutes * 60
    safe_name = f"{dataset}__{config_id}".replace("/", "_").replace(".", "_")
    log_file = os.path.join(LOG_DIR, f"{safe_name}.log")

    t_start = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        t_elapsed = time.time() - t_start
        stdout = proc.stdout
        stderr = proc.stderr

        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"# {dataset} / {config_id}\n")
            f.write(f"# exit_code={proc.returncode}\n")
            f.write(f"# elapsed={t_elapsed:.1f}s\n\n")
            f.write("--- STDOUT ---\n")
            f.write(stdout)
            if stderr:
                f.write("\n--- STDERR ---\n")
                f.write(stderr)

        result = None
        try:
            result = json.loads(stdout.strip())
        except json.JSONDecodeError:
            for line in reversed(stdout.strip().split("\n")):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        result = json.loads(line)
                    except json.JSONDecodeError:
                        pass
                    break

        is_completed = (result and result.get("status") == "completed") if result else False
        return is_completed, t_elapsed, result

    except subprocess.TimeoutExpired:
        t_elapsed = time.time() - t_start
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"# {dataset} / {config_id}\n")
            f.write(f"# exit_code=TIMEOUT\n")
            f.write(f"# elapsed={t_elapsed:.1f}s (>{timeout_sec}s)\n")
            f.write("\n--- TIMEOUT ---\n")
            f.write(f"Test timed out after {timeout_minutes} minutes.\n")
        return False, t_elapsed, {"status": "timeout"}

    except Exception as e:
        t_elapsed = time.time() - t_start
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"# {dataset} / {config_id}\n")
            f.write(f"# exit_code=ERROR\n")
            f.write(f"# elapsed={t_elapsed:.1f}s\n\n")
            f.write(f"--- ERROR ---\n")
            f.write(str(e) + "\n")
        return False, t_elapsed, {"status": "error", "error": str(e)}


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3 失败配置专项重测（更新分析版）"
    )
    parser.add_argument("--subset", type=int, choices=[1, 2, 3],
                        help="只运行指定严重度的用例（1=GPU OOM / 2=Timeout / 3=数值警告）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只运行前 N 个用例")
    parser.add_argument("--timeout", type=int, default=75,
                        help="每个用例的超时分钟数（默认 75）")
    parser.add_argument("--list", action="store_true",
                        help="列出所有用例不执行")
    parser.add_argument("--dataset", type=str, default=None,
                        help="只运行指定数据集的用例")
    parser.add_argument("--config", type=str, default=None,
                        help="只运行指定 config_id 的用例")
    parser.add_argument("--isolet-all", action="store_true",
                        help="包含 isolet_300 所有仍未完成的配置")
    args = parser.parse_args()

    cases = list(TEST_CASES)

    if args.isolet_all:
        remaining = load_isolet_remaining()
        print(f"isolet_300 仍未完成配置: {len(remaining)} 个")
        cases.extend(remaining)

    # 筛选
    if args.subset:
        cases = [c for c in cases if c[2] == args.subset]
        print(f"筛选: 仅严重度 {args.subset} ({len(cases)} 个)")
    if args.dataset:
        cases = [c for c in cases if c[0] == args.dataset]
        print(f"筛选: 仅数据集 {args.dataset} ({len(cases)} 个)")
    if args.config:
        cases = [c for c in cases if c[1] == args.config]
        print(f"筛选: 仅 config {args.config} ({len(cases)} 个)")
    if args.limit:
        cases = cases[:args.limit]
        print(f"限制: 前 {args.limit} 个")

    if not cases:
        print("没有匹配的用例。")
        return

    if args.list:
        print(f"\n{'=' * 90}")
        print(f"共 {len(cases)} 个测试用例")
        print(f"{'=' * 90}")
        for dataset, config_id, severity, note in cases:
            print(f"  [S{severity}] {dataset:50s} {config_id:40s} ({note})")
        return

    total_est_min = len(cases) * (args.timeout / 2)
    print(f"\n{'=' * 70}")
    print(f"  Phase 3 失败配置专项重测（更新分析版）")
    print(f"  用例数: {len(cases)}")
    print(f"  每用例超时: {args.timeout} 分钟")
    print(f"  Timeout 类型用例超时: {TIMEOUT_CASE_TIMEOUT} 分钟")
    print(f"  预估最坏耗时: ~{total_est_min:.0f} 分钟 (~{total_est_min/60:.1f} 小时)")
    print(f"  日志目录: {LOG_DIR}")
    print(f"{'=' * 70}")
    print()

    os.makedirs(LOG_DIR, exist_ok=True)

    results = []
    t_global_start = time.time()
    passed = 0
    failed = 0
    timeout_cnt = 0

    for i, (dataset, config_id, severity, note) in enumerate(cases, 1):
        timeout_min = TIMEOUT_CASE_TIMEOUT if severity == 2 else args.timeout
        print(f"\n[{i}/{len(cases)}] S{severity}  {dataset}  {config_id}  ({note})")
        print(f"    {'─' * 60}")

        ok, elapsed, result = run_test(dataset, config_id, timeout_minutes=timeout_min)
        results.append((dataset, config_id, ok, elapsed, result))

        status_str = "PASS" if ok else "FAIL"
        if result and result.get("status") == "timeout":
            status_str = "TIMEOUT"
            timeout_cnt += 1
        elif ok:
            passed += 1
        else:
            failed += 1

        score = ""
        if result:
            score = result.get("avg_score", result.get("score", ""))
        train_time = ""
        if result:
            train_time = f"  train={result.get('avg_fit_time_s', result.get('training_time_s', ''))}s"

        elapsed_str = f"{elapsed:.0f}s" if elapsed > 0 else "N/A"
        print(f"    {status_str}  ({elapsed_str}){train_time}  score={score}")

    t_global = time.time() - t_global_start
    total = len(cases)
    skipped = total - passed - failed - timeout_cnt

    summary_file = os.path.join(LOG_DIR, "_retest_summary.json")
    summary = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "timeout": timeout_cnt,
        "skipped": skipped,
        "total_time_s": round(t_global, 1),
        "results": [
            {
                "dataset": d,
                "config_id": c,
                "status": "completed" if ok else (result.get("status") if result else "unknown"),
                "elapsed_s": round(e, 1) if e else None,
                "score": result.get("avg_score", result.get("score", None)) if result else None,
                "error": result.get("errors", result.get("error", None)) if result and not ok else None,
            }
            for d, c, ok, e, result in results
        ],
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 70}")
    print(f"  重测完成")
    print(f"  总耗时: {t_global:.0f}s ({timedelta(seconds=int(t_global))})")
    print(f"  PASS: {passed}  |  FAIL: {failed}  |  TIMEOUT: {timeout_cnt}  |  总计: {total}")
    print(f"  汇总文件: {summary_file}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()

"""
使用方法：

    cd experiences/2.CRSHyperparameterOptimization/

    # 跑全部（需先调整 config/default.yaml 的 timeout_minutes=120）
    python test_py/retest_failures.py

    # 只跑 GPU OOM 用例（严重度 1）
    python test_py/retest_failures.py --subset 1

    # 只跑 Timeout 用例（严重度 2）
    python test_py/retest_failures.py --subset 2

    # 查看用例
    python test_py/retest_failures.py --list

    # 后台全跑
    nohup python test_py/retest_failures.py > test_py/logs_retest/retest_full.log 2>&1 &
"""
