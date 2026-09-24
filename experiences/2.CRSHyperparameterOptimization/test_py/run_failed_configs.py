#!/usr/bin/env python3
"""
Phase 3 失败配置重测脚本 — 对报告中有问题的 数据集+配置 重新执行验证。

使用方法：
    cd experiences/2.CRSHyperparameterOptimization/
    python test_py/run_failed_configs.py                    # 运行全部测试
    python test_py/run_failed_configs.py --subset 1         # 只跑严重度 1
    python test_py/run_failed_configs.py --limit 5          # 只跑前 5 个
    python test_py/run_failed_configs.py --list             # 列出所有用例但不执行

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
# 测试用例定义：来自 phase3_failure_report.md
# ===================================================================
# (dataset, config_id, 严重度, 备注)

TEST_CASES = [
    # ========== 严重度 1：≥10 个配置失败 ==========
    # breast_45669（510万行, 77特征）
    ("breast_45669", "askl_52cb62d8afe8a6a3", 1, "timeout"),
    ("breast_45669", "askl_b7950d5b44b871e1", 1, "timeout"),
    ("breast_45669", "e1m_28bbc386413c4c73", 1, "timeout"),
    ("breast_45669", "hpob_52428ca66c6a790f", 1, "timeout"),
    ("breast_45669", "tabr_10a50a0b754d2e5a", 1, "timeout"),
    ("breast_45669", "e1m_8ff89767c7940947", 1, "timeout"),
    ("breast_45669", "tabr_4ef0eab6931030e4", 1, "timeout"),
    ("breast_45669", "tabr_99456cde09576807", 1, "timeout"),
    ("breast_45669", "BASELINE_RandomForest", 1, "timeout"),
    ("breast_45669", "BASELINE_SVM", 1, "timeout"),
    ("breast_45669", "BASELINE_LogisticRegression", 1, "timeout"),
    ("breast_45669", "BASELINE_MLP", 1, "timeout"),
    ("breast_45669", "RANDOM_01", 1, "timeout"),

    # GTSRB-HOG03_41989（5.1万行, 2917特征）
    ("GTSRB-HOG03_41989", "askl_52cb62d8afe8a6a3", 1, "timeout"),
    ("GTSRB-HOG03_41989", "askl_b7950d5b44b871e1", 1, "timeout"),
    ("GTSRB-HOG03_41989", "tabr_971bbece9c420b74", 1, "timeout"),
    ("GTSRB-HOG03_41989", "e1m_28bbc386413c4c73", 1, "timeout"),
    ("GTSRB-HOG03_41989", "tabr_8d25a5bc05804ada", 1, "timeout"),
    ("GTSRB-HOG03_41989", "hpob_c856ce4bfa2f9123", 1, "timeout"),
    ("GTSRB-HOG03_41989", "e1m_6e1bd08dcd882498", 1, "timeout"),
    ("GTSRB-HOG03_41989", "e1m_a939a98439caeb10", 1, "timeout"),
    ("GTSRB-HOG03_41989", "BASELINE_XGBoost", 1, "timeout"),
    ("GTSRB-HOG03_41989", "BASELINE_SVM", 1, "timeout"),
    ("GTSRB-HOG03_41989", "BASELINE_MLP", 1, "timeout"),
    ("GTSRB-HOG03_41989", "RANDOM_02", 1, "timeout"),

    # Yolanda_42705（40万行, 100特征）
    ("Yolanda_42705", "askl_52cb62d8afe8a6a3", 1, "timeout"),
    ("Yolanda_42705", "askl_b7950d5b44b871e1", 1, "timeout"),
    ("Yolanda_42705", "e1m_28bbc386413c4c73", 1, "timeout"),
    ("Yolanda_42705", "e1m_3233d4b81e2c6bc0", 1, "timeout"),
    ("Yolanda_42705", "why_bc91e80724d1247b", 1, "timeout"),
    ("Yolanda_42705", "why_ca410c6e02ea09c8", 1, "timeout"),
    ("Yolanda_42705", "why_da7f80496dfbc02b", 1, "timeout"),
    ("Yolanda_42705", "BASELINE_RandomForest", 1, "timeout"),
    ("Yolanda_42705", "BASELINE_SVM", 1, "timeout"),
    ("Yolanda_42705", "BASELINE_MLP", 1, "timeout"),
    ("Yolanda_42705", "RANDOM_01", 1, "timeout"),

    # Kuzushiji-MNIST_41982（7万行, 784特征）
    ("Kuzushiji-MNIST_41982", "askl_52cb62d8afe8a6a3", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "askl_b7950d5b44b871e1", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "tabr_971bbece9c420b74", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "e1m_28bbc386413c4c73", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "tabr_1611e864968be49f", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "tabr_89763616e922cf05", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "tabr_8b3956ae0ed72557", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "BASELINE_XGBoost", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "BASELINE_SVM", 1, "timeout"),
    ("Kuzushiji-MNIST_41982", "BASELINE_MLP", 1, "timeout"),

    # ========== 严重度 2：5-9 个配置失败 ==========
    # Buzzinsocialmedia_Twitter_4549
    ("Buzzinsocialmedia_Twitter_4549", "askl_b7950d5b44b871e1", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "why_20d8121a533fb9cd", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "why_071e2697cbcfb220", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "why_1072f4ac70fde87b", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "why_2b3b05d10e8d926f", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "BASELINE_RandomForest", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "BASELINE_SVM", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "BASELINE_MLP", 2, "timeout"),
    ("Buzzinsocialmedia_Twitter_4549", "RANDOM_01", 2, "timeout"),

    # guillermo_41159（2万行, 4297特征）
    ("guillermo_41159", "askl_52cb62d8afe8a6a3", 2, "timeout"),
    ("guillermo_41159", "askl_b7950d5b44b871e1", 2, "timeout"),
    ("guillermo_41159", "tabr_671f43640bc201a7", 2, "timeout"),
    ("guillermo_41159", "hpob_a09d7633472c6c69", 2, "timeout"),
    ("guillermo_41159", "tabr_3bcb5d5dd9561add", 2, "timeout"),
    ("guillermo_41159", "BASELINE_SVM", 2, "timeout"),
    ("guillermo_41159", "BASELINE_MLP", 2, "timeout"),
    ("guillermo_41159", "RANDOM_01", 2, "timeout"),

    # UMIST_Faces_Cropped_41084（576行, 10305特征）
    ("UMIST_Faces_Cropped_41084", "askl_52cb62d8afe8a6a3", 2, "timeout"),
    ("UMIST_Faces_Cropped_41084", "askl_b7950d5b44b871e1", 2, "timeout"),
    ("UMIST_Faces_Cropped_41084", "tabr_971bbece9c420b74", 2, "timeout"),
    ("UMIST_Faces_Cropped_41084", "tabr_1b699410694b67b8", 2, "timeout"),
    ("UMIST_Faces_Cropped_41084", "tabr_b97fefb183fbb764", 2, "timeout"),
    ("UMIST_Faces_Cropped_41084", "BASELINE_XGBoost", 2, "timeout"),
    ("UMIST_Faces_Cropped_41084", "RANDOM_02", 2, "timeout"),

    # USPS_41082
    ("USPS_41082", "askl_52cb62d8afe8a6a3", 2, "timeout"),
    ("USPS_41082", "askl_b7950d5b44b871e1", 2, "timeout"),
    ("USPS_41082", "tabr_971bbece9c420b74", 2, "timeout"),
    ("USPS_41082", "e1m_f241f99bdb5f2306", 2, "timeout"),
    ("USPS_41082", "askl_3b2f30df3e4b33ee", 2, "timeout"),
    ("USPS_41082", "BASELINE_MLP", 2, "timeout"),

    # APSFailure_41138
    ("APSFailure_41138", "askl_999d93eb3fc95a1e", 2, "timeout"),
    ("APSFailure_41138", "e1m_83ce82ffd0494cae", 2, "timeout"),
    ("APSFailure_41138", "askl_879710e5c34e96cc", 2, "timeout"),
    ("APSFailure_41138", "BASELINE_SVM", 2, "timeout"),
    ("APSFailure_41138", "BASELINE_MLP", 2, "timeout"),
    ("APSFailure_41138", "RANDOM_01", 2, "timeout"),

    # helena_41169
    ("helena_41169", "askl_52cb62d8afe8a6a3", 2, "timeout"),
    ("helena_41169", "askl_b7950d5b44b871e1", 2, "timeout"),
    ("helena_41169", "why_0fbd4f1e33443c19", 2, "timeout"),
    ("helena_41169", "tabr_211abc11443a412f", 2, "timeout"),
    ("helena_41169", "BASELINE_SVM", 2, "timeout"),
    ("helena_41169", "BASELINE_MLP", 2, "timeout"),

    # isolet_300
    ("isolet_300", "askl_52cb62d8afe8a6a3", 2, "timeout"),
    ("isolet_300", "askl_b7950d5b44b871e1", 2, "timeout"),
    ("isolet_300", "askl_31a285ef47c41b90", 2, "timeout"),
    ("isolet_300", "e1m_2104df5293960b85", 2, "timeout"),
    ("isolet_300", "askl_3b2f30df3e4b33ee", 2, "timeout"),
    ("isolet_300", "e1m_f241f99bdb5f2306", 2, "timeout"),

    # ========== 严重度 3：1-4 个配置失败 ==========
    # ldpa_1483
    ("ldpa_1483", "askl_52cb62d8afe8a6a3", 3, "timeout"),
    ("ldpa_1483", "askl_b7950d5b44b871e1", 3, "timeout"),
    ("ldpa_1483", "e1m_c24e58c5c20b73bc", 3, "timeout"),
    ("ldpa_1483", "BASELINE_SVM", 3, "timeout"),

    # OVA_Lung_1130
    ("OVA_Lung_1130", "askl_b7950d5b44b871e1", 3, "timeout"),
    ("OVA_Lung_1130", "BASELINE_SVM", 3, "timeout"),
    ("OVA_Lung_1130", "BASELINE_MLP", 3, "timeout"),

    # arsenic-female-lung_513 — 非超时（Phase 2 问题）
    ("arsenic-female-lung_513", "askl_fb6283b685c324d8", 3, "phase2"),
    ("arsenic-female-lung_513", "askl_26b8f6277c3cb167", 3, "phase2"),
    ("arsenic-female-lung_513", "e1m_f13f8e989e8af3f1", 3, "phase2"),

    # amazon-commerce-reviews_1457
    ("amazon-commerce-reviews_1457", "askl_52cb62d8afe8a6a3", 3, "timeout"),
    ("amazon-commerce-reviews_1457", "askl_b7950d5b44b871e1", 3, "timeout"),
    ("amazon-commerce-reviews_1457", "askl_2f04addc30d26a81", 3, "timeout"),

    # meta_stream_intervals.arff_279
    ("meta_stream_intervals.arff_279", "askl_52cb62d8afe8a6a3", 3, "timeout"),
    ("meta_stream_intervals.arff_279", "askl_b7950d5b44b871e1", 3, "timeout"),
    ("meta_stream_intervals.arff_279", "BASELINE_SVM", 3, "timeout"),

    # pokerhand_155
    ("pokerhand_155", "askl_b7950d5b44b871e1", 3, "timeout"),
    ("pokerhand_155", "e1m_7d800bffc41d89ea", 3, "timeout"),
    ("pokerhand_155", "BASELINE_SVM", 3, "timeout"),

    # mfeat-zernike_22
    ("mfeat-zernike_22", "pmlb_4122363a062dbe6d", 3, "timeout"),
    ("mfeat-zernike_22", "pmlb_606865e6b2ac0a74", 3, "timeout"),

    # ozone-level-8hr_1487
    ("ozone-level-8hr_1487", "pmlb_b11b091f368a7a40", 3, "timeout"),
    ("ozone-level-8hr_1487", "pmlb_3e8372a1dea67d0b", 3, "timeout"),

    # adult_179
    ("adult_179", "BASELINE_SVM", 3, "timeout"),

    # churn_40701 — 已修复（max_features 钳位）
    ("churn_40701", "RANDOM_01", 3, "fixed"),

    # colleges_usnews_538 — 已修复（StandardScaler）
    ("colleges_usnews_538", "e1m_533e59a6a72934eb", 3, "fixed"),

    # fri_c3_500_50_645 — Phase 2 问题
    ("fri_c3_500_50_645", "e1m_c12d4fa5d79fce45", 3, "phase2"),

    # pc1_1068
    ("pc1_1068", "e1m_c883a94d7ea6bf33", 3, "timeout"),

    # sulfur_23515
    ("sulfur_23515", "askl_7160f05320722336", 3, "timeout"),

    # superconduct_43174
    ("superconduct_43174", "askl_52cb62d8afe8a6a3", 3, "timeout"),
]

# ===================================================================
# 执行逻辑
# ===================================================================

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs_retest")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))  # 2.CRSHyperparameterOptimization/
RUN_SCRIPT = os.path.join(PROJECT_DIR, "3_run_configs.py")


def run_test(dataset, config_id, timeout_minutes=60, dry_run=False):
    """执行单个测试用例，返回 (success, elapsed_s, result_json)。"""
    cmd = [sys.executable, RUN_SCRIPT, dataset, config_id]
    if dry_run:
        print(f"  [DRY-RUN] {' '.join(cmd)}")
        return None, 0, None

    timeout_sec = timeout_minutes * 60
    log_file = os.path.join(LOG_DIR, f"{dataset}__{config_id}.log")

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

        # 保存日志
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"# {dataset} / {config_id}\n")
            f.write(f"# exit_code={proc.returncode}\n")
            f.write(f"# elapsed={t_elapsed:.1f}s\n\n")
            f.write("--- STDOUT ---\n")
            f.write(stdout)
            if stderr:
                f.write("\n--- STDERR ---\n")
                f.write(stderr)

        # 解析 JSON 结果（stdout 整体为多行 JSON 对象）
        result = None
        try:
            result = json.loads(stdout.strip())  # 尝试整体解析
        except json.JSONDecodeError:
            # 兜底：逐行搜索 JSON 起始行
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
        description="Phase 3 失败配置重测：重新运行报告中的失败配置"
    )
    parser.add_argument("--subset", type=int, choices=[1, 2, 3],
                        help="只运行指定严重度的用例（1/2/3）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只运行前 N 个用例")
    parser.add_argument("--timeout", type=int, default=75,
                        help="每个用例的超时分钟数（默认 75）")
    parser.add_argument("--list", action="store_true",
                        help="列出所有用例不执行")
    parser.add_argument("--dataset", type=str, default=None,
                        help="只运行指定数据集的用例")
    parser.add_argument("--config", type=str, default=None,
                        help="只运行指定 config_id 的用例（需与 --dataset 配合）")
    args = parser.parse_args()

    # 筛选用例
    cases = TEST_CASES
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

    # --list 模式
    if args.list:
        print(f"\n{'=' * 90}")
        print(f"共 {len(cases)} 个测试用例")
        print(f"{'=' * 90}")
        for dataset, config_id, severity, note in cases:
            print(f"  [S{severity}] {dataset:45s} {config_id}")
        return

    # 确认
    total_est_min = len(cases) * (args.timeout / 2)  # 粗略估计一半时间
    print(f"\n{'=' * 70}")
    print(f"  Phase 3 失败配置重测")
    print(f"  用例数: {len(cases)}")
    print(f"  每用例超时: {args.timeout} 分钟")
    print(f"  预估最坏耗时: ~{total_est_min:.0f} 分钟 (~{total_est_min/60:.1f} 小时)")
    print(f"  日志目录: {LOG_DIR}")
    print(f"{'=' * 70}")
    print()

    os.makedirs(LOG_DIR, exist_ok=True)

    # 执行
    results = []
    t_global_start = time.time()
    passed = 0
    failed = 0
    timeout_cnt = 0

    for i, (dataset, config_id, severity, note) in enumerate(cases, 1):
        print(f"\n[{i}/{len(cases)}] S{severity}  {dataset}  {config_id}  ({note})")
        print(f"    {'─' * 60}")

        ok, elapsed, result = run_test(dataset, config_id, timeout_minutes=args.timeout)
        results.append((dataset, config_id, ok, elapsed, result))

        status_str = "✅ COMPLETED" if ok else "❌ FAILED"
        if result and result.get("status") == "timeout":
            status_str = "⏰ TIMEOUT"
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

    # 汇总
    t_global = time.time() - t_global_start
    total = len(cases)
    skipped = total - passed - failed - timeout_cnt

    summary_file = os.path.join(LOG_DIR, "_summary.json")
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
    print(f"  回归测试完成")
    print(f"  总耗时: {t_global:.0f}s ({timedelta(seconds=int(t_global))})")
    print(f"  ✅ 通过: {passed}  |  ❌ 失败: {failed}  |  ⏰ 超时: {timeout_cnt}  |  总计: {total}")
    print(f"  汇总文件: {summary_file}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()

"""
cd experiences/2.CRSHyperparameterOptimization/

# 先跑严重度 1（最严重的 46 个，约 1-2 小时）
python test_py/run_failed_configs.py --subset 1

# 跑完 1 后再跑 2
python test_py/run_failed_configs.py --subset 2

# 最后跑 3
python test_py/run_failed_configs.py --subset 3

# 或者想全跑直接：
nohup python test_py/run_failed_configs.py > test_py/logs_retest/full_run.log 2>&1 &

# 查看日志
tail -f test_py/logs_retest/full_run.log
"""