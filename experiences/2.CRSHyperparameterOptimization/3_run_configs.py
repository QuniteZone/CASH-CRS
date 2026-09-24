"""
3_run_configs.py — Phase 3 合并版：并行调度 + 单配置评估 + 失败重跑

========================== 环境变量说明 ==========================

本机为双路 Xeon Gold 6530 NUMA 架构，sklearn 自带的 libgomp（OpenMP 库）
在此 CPU 上存在性能问题，HistGradientBoosting 训练速度慢 5-10 倍。

必须使用 LD_PRELOAD 替换为系统 libgomp：
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1

同时须限制线程数，避免 128 线程争抢 CPU（fork 子进程会继承 C 库初始化时的
线程配置，os.environ 设置无效，必须在 shell 层设定）：

推荐启动方式（所有环境变量在 shell 命令行设定）：

  # 前台运行
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 BLAS_NUM_THREADS=1 \
  python 3_run_configs.py

  # 后台运行（推荐）
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python 3_run_configs.py > run_phase3.log 2>&1 &

或写入 ~/.bashrc 简化命令：
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export BLAS_NUM_THREADS=1
  然后只需: python 3_run_configs.py

========================== 使用方法示例 ==========================

# --- 完整运行（默认即为 run，使用 config/default.yaml 配置） ---
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 python 3_run_configs.py
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 python 3_run_configs.py --max-datasets 10
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 python 3_run_configs.py --workers 16 --max-datasets 10
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 nohup python 3_run_configs.py > logs/run_phase3.log 2>&1 &

# --- 后台运行 + 查看进度 ---
tail -f run_phase3.log

# --- 查询进程+杀死（pkill -f 按完整命令行匹配） ---
ps aux | grep 3_run_configs.py | grep -v grep
pkill -f 3_run_configs.py

# --- 重新运行失败配置（超时翻倍为 120 分钟） ---
python 3_run_configs.py rerun --timeout 7200

# --- 快捷测试模式：从推荐文件加载配置并运行 ---
python 3_run_configs.py test breast_45669 BASELINE_SVM
python 3_run_configs.py test breast_45669 askl_52cb62d8afe8a6a3
python 3_run_configs.py breast_45669 BASELINE_SVM   # 自动检测 test 模式

# --- 单配置独立评估（需完整参数） ---
python 3_run_configs.py single \
  --csv ../../DATA/SourceDatasets/churn_40701.csv \
  --algorithm xgboost \
  --hyperparams '{"learning_rate": 0.1, "max_depth": 6, "n_estimators": 100}' \
  --task_type classification \
  --config_id my_test_001

# --- 使用自定义配置文件的运行 ---
python 3_run_configs.py run --config config/my_custom.yaml
python 3_run_configs.py test churn_40701 RANDOM_01 --config config/my_custom.yaml
"""

import warnings
warnings.filterwarnings("ignore", message=".*ChainedAssignmentError.*")
warnings.filterwarnings("ignore", message=".*inplace method.*")
warnings.filterwarnings("ignore", category=UserWarning, module="joblib.externals.loky")
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

import os
import sys
import json
import time
import copy
import math
import logging
import argparse
import multiprocessing
import concurrent.futures

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Utils.config_loader import load_config
from Utils.json_utils import save_json

# 迁移：算法注册表与参数映射已迁移到 Utils.algorithm_registry
from Utils.algorithm_registry import (
    get_registry, set_device, set_n_jobs, assign_gpu,
    instantiate_model,
)

# 迁移：评估函数已迁移到 Utils.algorithm_evaluator
from Utils.algorithm_evaluator import (
    preprocess_data, evaluate_model,
    evaluate_single_config,
    _is_gpu_oom_error,
    _get_timeout_sec, _get_max_rows, _get_max_cols,
    EVAL_SEEDS, EVAL_TEST_SIZE,
)

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

logger = logging.getLogger(__name__)

# ===================================================================
# 算法注册表 — 已迁移到 Utils.algorithm_registry
# ===================================================================
# (移除 _init_registry、get_registry、set_device、set_n_jobs、
#  _N_GPUS、_detect_gpu_count、assign_gpu；
#  PIPELINE_PARAMS、PARAM_SYNONYM_MAP、ALGO_PARAM_MAP、
#  ALGO_PARAM_DROP、PARAM_VALUE_MAP、PARAM_VALUE_MAP_CONTEXTUAL、
#  _apply_param_mapping、instantiate_model)


# 管道参数过滤 — 已迁移到 Utils.algorithm_registry.PIPELINE_PARAMS


# 参数映射 — 已迁移到 Utils.algorithm_registry
# 超时控制 — 已迁移到 Utils.algorithm_evaluator


# ===================================================================
# 日志初始化
# ===================================================================
def _setup_logging(config):
    """配置根日志记录器：写入带时间戳的日志文件 + console。"""
    log_dir = config.get("paths", {}).get("log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"phase3_{timestamp}.log")

    root = logging.getLogger()
    if root.handlers:
        return

    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)

    logger.info("日志文件: %s", log_path)


# 单配置评估 — 已迁移到 Utils.algorithm_evaluator.evaluate_single_config
# 以及 Utils.algorithm_evaluator._is_gpu_oom_error


# ===================================================================
# 数据集处理（子进程，串行评估该数据集的全部配置）
# ===================================================================
def _process_dataset_work(packed_args):
    """实际数据集评估逻辑（在专用子进程中执行，无 signal.alarm）。

    由 process_dataset_task 通过 multiprocessing.Process 启动，
    父进程通过 kill() 强制超时，因此本函数无需关心超时机制。
    C 扩展卡死时，父进程 SIGKILL 本进程即可。
    """
    assign_gpu()
    rec_path, source_dir, phase3_dir, config = packed_args

    with open(rec_path, "r", encoding="utf-8") as f:
        rec_data = json.load(f)

    file_name = rec_data["file_name"]
    task_type = rec_data["task_type"]
    is_classification = task_type == "classification"
    recommendation = rec_data["recommendation"]
    base_name = file_name.rsplit(".", 1)[0]
    out_file = os.path.join(phase3_dir, f"{base_name}_evaluation.json")

    if os.path.exists(out_file):
        return

    candidate_configs = recommendation.get("config_details", {})
    if not candidate_configs:
        return

    csv_path = os.path.join(source_dir, file_name)
    if not os.path.exists(csv_path):
        return

    seeds = config.get("evaluation", {}).get("seeds", [42, 7, 15])
    test_size = config.get("evaluation", {}).get("test_size", 0.2)
    timeout_sec = _get_timeout_sec(config)
    intra_workers = min(len(candidate_configs), 4)  # 数据集内并行度

    # 预处理一次，所有配置共享
    try:
        df = pd.read_csv(csv_path)
        X, y = preprocess_data(df, is_classification)
    except Exception as e:
        logger.error("  preprocess_data 失败: %s", e)
        return

    # 将基线/随机配置排在前面，确保它们在数据集超时前优先完成
    baseline_tasks = []
    crs_tasks = []
    for config_id, config_info in candidate_configs.items():
        algo_name = config_info.get("algorithm_type", "")
        hyperparams = config_info.get("hyperparams", {})
        if not algo_name:
            continue
        task = (X, y, algo_name, hyperparams, is_classification,
                config_id, seeds, test_size)
        if config_id.startswith("BASELINE_") or config_id.startswith("RANDOM_"):
            baseline_tasks.append(task)
        else:
            crs_tasks.append(task)
    tasks = baseline_tasks + crs_tasks  # 基线优先

    if not tasks:
        return

    logger.info("[RUN] %s: %d configs (并行 %d)", file_name, len(tasks), intra_workers)

    # ── ThreadPool 并行评估（共享 X/y，无 fork） ──
    # 注意：不再使用 signal.alarm，数据集级超时由父进程通过 kill() 强制终止
    results = {}
    ds_start = time.time()
    per_cfg_train = []
    tpool = None

    from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError

    try:
        tpool = ThreadPoolExecutor(max_workers=intra_workers)
        fut_map = {tpool.submit(evaluate_single_config, t): t[5] for t in tasks}
        for fut in as_completed(fut_map):
            cid = fut_map[fut]
            try:
                _, result = fut.result(timeout=timeout_sec)
            except TimeoutError:
                result = {"status": "failed", "config_id": cid,
                          "error": f"timeout after {timeout_sec}s"}
                logger.warning("TIMEOUT %s (%ds)", cid, timeout_sec)
            except Exception as e:
                result = {"status": "failed", "config_id": cid,
                          "error": str(e)[:200]}

            results[cid] = result
            train_s = result.get("training_time_s", None)
            if train_s is not None:
                per_cfg_train.append(train_s)

            mark = "+" if result.get("status") == "completed" else "x"
            score = result.get("avg_score", result.get("error", "?"))
            errors = result.get("errors", None)
            if errors:
                logger.info("  %s %s: %s  [%s]", mark, cid, score, errors[0])
            else:
                logger.info("  %s %s: %s", mark, cid, score)
    finally:
        if tpool:
            tpool.shutdown(wait=False)

    total_elapsed = time.time() - ds_start
    avg_time = total_elapsed / len(tasks) if tasks else 0

    all_scores = [r["avg_score"] for r in results.values()
                  if r.get("status") == "completed" and "avg_score" in r]
    norm = {"method": "min_max"}
    if all_scores:
        norm["min_score_value"] = round(float(min(all_scores)), 6)
        norm["max_score_value"] = round(float(max(all_scores)), 6)
    else:
        norm["min_score_value"] = 0.0
        norm["max_score_value"] = 1.0

    succ = sum(1 for r in results.values() if r.get("status") == "completed")
    fail = len(results) - succ
    failed_ids = [cid for cid, r in results.items() if r.get("status") != "completed"]

    output = {
        "dataset_id": base_name,
        "file_name": file_name,
        "task_type": task_type,
        "evaluation": {
            "total_configs_tested": len(results),
            "successful": succ,
            "failed": fail,
            "results": results,
            "normalization": norm,
        },
    }

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    save_json(output, out_file)

    avg_train_s = sum(per_cfg_train) / len(per_cfg_train) if per_cfg_train else 0
    logger.info("[DONE] %s: %d configs (%d OK, %d failed)  "
                "avg %.1fs/cfg  (train %.1fs/cfg)",
                file_name, len(results), succ, fail, avg_time, avg_train_s)
    if failed_ids:
        logger.info("  failed IDs: %s", ", ".join(failed_ids))
        for cid in failed_ids:
            err_msg = results[cid].get("error", "?")
            err_detail = results[cid].get("errors", None)
            if err_detail:
                logger.info("    %s: %s  [e.g. %s]", cid, err_msg, err_detail[0])
            else:
                logger.info("    %s: %s", cid, err_msg)


def process_dataset_task(packed_args):
    """处理单个数据集（带子进程级别超时保护）。

    将实际工作委托给 _process_dataset_work 在独立子进程中执行，
    父进程通过 join(timeout=) + kill() 确保即使 C 扩展卡死也能超时终止。
    signal.alarm 依赖 Python 信号机制，当主线程卡在 C 扩展中时无法生效；
    改用 SIGKILL 直接杀子进程，任何情况都能兜住。
    """
    rec_path, source_dir, phase3_dir, config = packed_args

    # 获取数据集文件名
    with open(rec_path, "r", encoding="utf-8") as f:
        rec_data = json.load(f)
    file_name = rec_data["file_name"]
    base_name = file_name.rsplit(".", 1)[0]
    out_file = os.path.join(phase3_dir, f"{base_name}_evaluation.json")

    # 已完成则跳过
    if os.path.exists(out_file):
        return file_name, "skipped", None

    # 计算超时时间
    timeout_sec = _get_timeout_sec(config)
    dataset_timeout_sec = timeout_sec * 5

    # 在独立子进程中执行实际工作（继承当前进程内存，logger 配置等）
    worker = multiprocessing.Process(
        target=_process_dataset_work,
        args=(packed_args,),
    )
    worker.start()
    worker.join(timeout=dataset_timeout_sec)

    if worker.is_alive():
        # 超时：强制杀死子进程（SIGKILL，不可被信号处理器捕获）
        logger.warning("[DATASET TIMEOUT] %s exceeded %d min, killing worker...",
                       file_name, dataset_timeout_sec // 60)
        for handler in logging.getLogger().handlers:
            handler.flush()
        worker.kill()
        worker.join()

        # 检查是否有部分结果保存到磁盘
        if os.path.exists(out_file):
            try:
                with open(out_file, "r", encoding="utf-8") as f:
                    eval_data = json.load(f)
                results = eval_data.get("evaluation", {}).get("results", {})
                total_configs = len(rec_data.get("recommendation", {}).get("config_details", {}))
                logger.warning("[PARTIAL] %s: %d/%d configs done before kill",
                               file_name, len(results), total_configs)
                return file_name, "ok", None
            except (json.JSONDecodeError, Exception) as e:
                # kill 可能导致文件写入中途损坏，当作无结果处理
                logger.error("[TIMEOUT] %s: partial result file corrupted: %s", file_name, e)
        else:
            logger.error("[TIMEOUT] %s: no results saved before kill", file_name)
            # 保存空结果标记为已处理，避免反复重试
            output = {
                "dataset_id": base_name,
                "file_name": file_name,
                "task_type": rec_data.get("task_type", "unknown"),
                "evaluation": {
                    "total_configs_tested": 0,
                    "successful": 0,
                    "failed": 0,
                    "results": {},
                    "normalization": {"method": "min_max", "min_score_value": 0.0, "max_score_value": 1.0},
                    "error": f"dataset timeout after {dataset_timeout_sec}s - worker killed",
                },
            }
            os.makedirs(os.path.dirname(out_file), exist_ok=True)
            save_json(output, out_file)
            return file_name, "err", f"dataset timeout after {dataset_timeout_sec}s"

    # 正常结束
    if os.path.exists(out_file):
        return file_name, "ok", None
    else:
        return file_name, "err", "worker exited without saving results"


# ===================================================================
# 失败配置重跑
# ===================================================================
def _rerun_dataset_task(packed):
    """重跑单个数据集的失败配置（顶层函数确保可 pickle）。"""
    assign_gpu()
    rec_path, source_dir, phase3_dir, tasks, eval_file, file_name, timeout, seeds, test_size = packed

    logger.info("[RERUN] %s: %d failed configs", file_name, len(tasks))

    # 读取并预处理数据一次，所有失败配置共享
    csv_path = tasks[0][0]
    is_classification = tasks[0][3]
    try:
        df = pd.read_csv(csv_path)
        X, y = preprocess_data(df, is_classification)
    except Exception as e:
        logger.error("  preprocess_data 失败: %s", e)
        return file_name, "no_change", None

    new_results = {}
    failed_ids = []
    for task in tasks:
        cfg_start = time.time()
        new_task = (X, y) + task[1:]  # 替换 csv_path 为预处理数据
        cid, result = evaluate_single_config(new_task)
        cfg_wall = time.time() - cfg_start
        new_results[cid] = result
        mark = "+" if result.get("status") == "completed" else "x"
        score = result.get("avg_score", result.get("error", "?"))
        train_s = result.get("training_time_s", None)
        if result.get("status") != "completed":
            failed_ids.append(cid)
        if train_s is not None:
            logger.info("  %s %s: %.6f  (train %.1fs, wall %.1fs)", mark, cid, score, train_s, cfg_wall)
        else:
            logger.info("  %s %s: %s  (wall %.1fs)", mark, cid, score, cfg_wall)

    with open(eval_file, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    old_results = eval_data["evaluation"]["results"]
    updated = False
    for cid, new_r in new_results.items():
        old_r = old_results.get(cid, {})
        if old_r.get("status") != "completed" and new_r.get("status") == "completed":
            old_results[cid] = new_r
            updated = True

    if not updated:
        logger.info("[SKIP] %s: no improvements", file_name)
        return file_name, "no_change", None

    completed_list = [r for r in old_results.values() if r.get("status") == "completed"]
    failed_count = sum(1 for r in old_results.values() if r.get("status") != "completed")

    all_scores = [r["avg_score"] for r in completed_list if "avg_score" in r]

    norm = {"method": "min_max"}
    if all_scores:
        norm["min_score_value"] = round(float(min(all_scores)), 6)
        norm["max_score_value"] = round(float(max(all_scores)), 6)
    else:
        norm["min_score_value"] = 0.0
        norm["max_score_value"] = 1.0

    eval_data["evaluation"]["total_configs_tested"] = len(old_results)
    eval_data["evaluation"]["successful"] = len(completed_list)
    eval_data["evaluation"]["failed"] = failed_count
    eval_data["evaluation"]["normalization"] = norm

    save_json(eval_data, eval_file)

    newly_ok = sum(1 for r in new_results.values() if r.get("status") == "completed")
    logger.info("[DONE] %s: %d newly OK (total %d OK, %d failed)",
                file_name, newly_ok, len(completed_list), failed_count)
    if failed_ids:
        logger.info("  still failed: %s", ", ".join(failed_ids))
    return file_name, "ok", newly_ok


def rerun_failed(config, max_datasets=None, timeout=None):
    """从已有 evaluation JSON 中筛选失败配置并重跑。"""
    if timeout is None:
        timeout = _get_timeout_sec(config) * 2

    source_dir = config["datasets"]["source_dir"]
    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    n_workers = config.get("evaluation", {}).get("parallel_workers", 16)
    seeds = config.get("evaluation", {}).get("seeds", [42, 7, 15])
    test_size = config.get("evaluation", {}).get("test_size", 0.2)
    os.makedirs(phase3_dir, exist_ok=True)

    _setup_logging(config)

    rec_files = sorted([
        f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")
    ])
    if max_datasets:
        rec_files = rec_files[:max_datasets]

    rerun_tasks = []
    for rec_file in rec_files:
        base_name = rec_file.replace("_recommendation.json", "")
        eval_file = os.path.join(phase3_dir, f"{base_name}_evaluation.json")
        rec_path = os.path.join(phase2_dir, rec_file)

        if not os.path.exists(eval_file):
            logger.info("[SKIP] no evaluation for %s", base_name)
            continue

        with open(eval_file, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        with open(rec_path, "r", encoding="utf-8") as f:
            rec_data = json.load(f)

        results = eval_data.get("evaluation", {}).get("results", {})
        candidate_configs = rec_data.get("recommendation", {}).get("config_details", {})

        failed_ids = [cid for cid, r in results.items()
                      if r.get("status") != "completed" and cid in candidate_configs]
        if not failed_ids:
            continue

        file_name = rec_data["file_name"]
        csv_path = os.path.join(source_dir, file_name)
        if not os.path.exists(csv_path):
            logger.info("[SKIP] CSV not found: %s", csv_path)
            continue

        task_type = rec_data["task_type"]
        is_classification = task_type == "classification"

        tasks = []
        for cid in failed_ids:
            info = candidate_configs[cid]
            algo = info.get("algorithm_type", "")
            hp = info.get("hyperparams", {})
            if algo:
                tasks.append((csv_path, algo, hp, is_classification, cid, seeds, test_size))

        if tasks:
            rerun_tasks.append((rec_path, source_dir, phase3_dir, tasks,
                                eval_file, file_name, timeout, seeds, test_size))

    total_failed = sum(len(t[3]) for t in rerun_tasks)
    logger.info("需要重跑的数据集: %d, 配置: %d", len(rerun_tasks), total_failed)

    if not rerun_tasks:
        logger.info("没有需要重跑的配置。")
        return

    start_time_tot = time.time()
    success = nc = failed = 0
    last_report = 0.0

    executor = concurrent.futures.ProcessPoolExecutor(max_workers=n_workers)
    try:
        fut_map = {executor.submit(_rerun_dataset_task, t): t[0] for t in rerun_tasks}
        pending = set(fut_map.keys())
        done_count = 0
        try:
            while pending:
                done_set, pending = concurrent.futures.wait(
                    pending, timeout=1.0,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done_set:
                    done_count += 1
                    try:
                        fname, status, extra = future.result()
                        if status == "ok":
                            success += 1
                        elif status == "no_change":
                            nc += 1
                    except Exception as e:
                        failed += 1
                        logger.error("[ERR] rerun dataset crashed: %s", e)

                if done_set:
                    elapsed = time.time() - start_time_tot
                    if elapsed - last_report >= 10.0 or (not pending and done_count == len(rerun_tasks)):
                        avg_per_ds = elapsed / done_count
                        remain = avg_per_ds * len(pending) if pending else 0
                        logger.info(
                            "进度: %d/%d (改善 %d, 无变化 %d, err %d) | "
                            "耗时 %.1f min | 预估剩余 %.0f min",
                            done_count, len(rerun_tasks), success, nc, failed,
                            elapsed / 60, remain / 60,
                        )
                        last_report = elapsed
        except KeyboardInterrupt:
            logger.warning("收到 Ctrl+C，正在取消未完成的重跑任务...")
            for f in pending:
                f.cancel()
            executor.shutdown(wait=False)
            raise
    except KeyboardInterrupt:
        logger.warning("已中断重跑")
    finally:
        executor.shutdown(wait=True)

    elapsed = time.time() - start_time_tot
    logger.info("=" * 60)
    logger.info("  重跑完成: 改善 %d, 无变化 %d, 失败 %d", success, nc, failed)
    logger.info("  耗时: %.1f 分钟", elapsed / 60)
    logger.info("=" * 60)


# ===================================================================
# Phase 3 主流程
# ===================================================================
def _run_phase3(config, max_datasets=None):
    """Phase 3 主流程 — 数据集间并行 + 数据集内配置级并行（ThreadPool）。

    每个 ProcessPool worker 处理一个数据集，内部用 ThreadPool 并行评估所有配置。
    - 预处理一次，所有配置共享 ✅
    - 线程级并行，无冗余 fork ✅
    - 超时通过 future.result(timeout=) 保障 ✅

    注意
    ----
    所有 evaluation JSON 保存到磁盘后，使用 os._exit(0) 强制退出。
    避免 ProcessPoolExecutor.shutdown(wait=True) 因 joblib/loky 的
    僵尸 worker 进程而永久阻塞。
    """
    source_dir = config["datasets"]["source_dir"]
    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]
    n_workers = config.get("evaluation", {}).get("parallel_workers", 16)
    os.makedirs(phase3_dir, exist_ok=True)

    _setup_logging(config)

    rec_files = sorted(
        f for f in os.listdir(phase2_dir) if f.endswith("_recommendation.json")
    )
    logger.info("发现 %d 个推荐文件", len(rec_files))
    if max_datasets:
        rec_files = rec_files[:max_datasets]
        logger.info("限制处理前 %d 个数据集", max_datasets)

    # ── 构建数据集粒度任务 ──
    dataset_tasks = []  # (csv_size, rec_path, source_dir, phase3_dir, config)
    for rec_file in rec_files:
        base_name = rec_file.replace("_recommendation.json", "")
        out_file = os.path.join(phase3_dir, f"{base_name}_evaluation.json")
        if os.path.exists(out_file):
            continue

        rec_path = os.path.join(phase2_dir, rec_file)
        with open(rec_path, "r", encoding="utf-8") as f:
            file_name = json.load(f).get("file_name", "")

        csv_path = os.path.join(source_dir, file_name)
        csv_size = os.path.getsize(csv_path) if os.path.exists(csv_path) else 0
        dataset_tasks.append((csv_size, rec_path, source_dir, phase3_dir, config))

    # 大数据集优先
    dataset_tasks.sort(key=lambda x: x[0], reverse=True)
    dataset_tasks = [t[1:] for t in dataset_tasks]

    logger.info("待处理数据集: %d 个", len(dataset_tasks))
    if not dataset_tasks:
        logger.info("全部已完成。")
        return

    start_time = time.time()
    success = failed = 0

    # ── 不使用 with 语句：显式管理 executor 生命周期 ──
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=n_workers)
    fut_map = {executor.submit(process_dataset_task, t): t[0] for t in dataset_tasks}

    try:
        for fut in concurrent.futures.as_completed(fut_map):
            try:
                fname, status, _ = fut.result()
                if status == "ok":
                    success += 1
                elif status == "err":
                    failed += 1
            except Exception as e:
                failed += 1
                logger.error("[ERR] dataset crashed: %s", e)

            done = sum(1 for f in fut_map if f.done())
            total = len(fut_map)
            elapsed = time.time() - start_time
            if done % 5 == 0 or done == total:
                logger.info("进度: %d/%d (OK %d, err %d) | 耗时 %.1f min",
                            done, total, success, failed, elapsed / 60)
    except KeyboardInterrupt:
        logger.warning("收到 Ctrl+C，正在取消未完成的任务...")
        for f in fut_map:
            f.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        # 不要用 shutdown(wait=True) —— joblib/loky 的僵尸进程会导致永久阻塞。
        # 所有 evaluation JSON 已保存到磁盘，直接强制退出。
        try:
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("  Phase 3 完成")
    logger.info("  成功: %d, 失败: %d", success, failed)
    logger.info("  耗时: %.1f 分钟 (%.0f 秒)", elapsed / 60, elapsed)
    logger.info("=" * 60)

    # 强制退出：跳过 atexit / 垃圾回收 / joblib 清理，直接终止进程。
    # 所有 evaluation JSON 已落盘，log 也已 flush。
    # 先清理残存子进程，再 os._exit(0) 终结自己。
    try:
        # 回收僵尸进程
        import subprocess as _sp
        _sp.run(["pkill", "-P", str(os.getpid())],
                capture_output=True, timeout=10)
        # 再等一瞬间让子进程真正退出
        import time as _time
        _time.sleep(3)
    except Exception:
        pass
    os._exit(0)


# ===================================================================
# 独立单配置评估
# ===================================================================
def _run_single(args):
    """独立评估单个 (dataset, algorithm, hyperparams) 组合。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        hyperparams = json.loads(args.hyperparams)
    except json.JSONDecodeError:
        logger.error("invalid hyperparams JSON")
        print(json.dumps({"status": "failed", "error": "invalid hyperparams JSON"}))
        sys.exit(1)

    is_classification = args.task_type == "classification"

    try:
        df = pd.read_csv(args.csv)
        logger.info("loaded CSV: %s (shape=%s)", args.csv, df.shape)
    except Exception as e:
        logger.error("cannot read CSV: %s", e)
        print(json.dumps({"status": "failed", "error": f"cannot read CSV: {e}"}))
        sys.exit(1)

    X, y = preprocess_data(df, is_classification)

    model = instantiate_model(args.algorithm, hyperparams, is_classification, n_features=X.shape[1])
    if model is None:
        logger.error("cannot instantiate model: algorithm=%s", args.algorithm)
        print(json.dumps({"config_id": args.config_id, "algorithm": args.algorithm,
                          "status": "failed",
                          "error": f"cannot instantiate model for algorithm={args.algorithm}"}))
        sys.exit(1)

    result = evaluate_model(model, X, y, is_classification)
    result["config_id"] = args.config_id
    result["algorithm"] = args.algorithm
    result["task_type"] = args.task_type
    print(json.dumps(result))


# ===================================================================
# 测试模式：运行单个数据集的单个配置
# ===================================================================
def _run_test(config, dataset, config_id):
    """运行单个数据集的单个配置（从 Phase 2 推荐文件读取信息）。"""
    source_dir = config["datasets"]["source_dir"]
    phase2_dir = config["paths"]["phase2_dir"]
    phase3_dir = config["paths"]["phase3_dir"]

    rec_file = os.path.join(phase2_dir, f"{dataset}_recommendation.json")
    if not os.path.exists(rec_file):
        logger.error("推荐文件不存在: %s", rec_file)
        return False

    with open(rec_file, "r", encoding="utf-8") as f:
        rec_data = json.load(f)

    file_name = rec_data["file_name"]
    csv_path = os.path.join(source_dir, file_name)
    if not os.path.exists(csv_path):
        logger.error("CSV 不存在: %s", csv_path)
        return False

    task_type = rec_data["task_type"]
    is_classification = task_type == "classification"
    candidate_configs = rec_data.get("recommendation", {}).get("config_details", {})

    if config_id not in candidate_configs:
        logger.error("配置 %s 不在 %s 的候选列表中（共 %d 个候选）",
                     config_id, dataset, len(candidate_configs))
        return False

    config_info = candidate_configs[config_id]
    algo_name = config_info.get("algorithm_type", "")
    hyperparams = config_info.get("hyperparams", {})
    if not algo_name:
        logger.error("配置 %s 缺少 algorithm_type", config_id)
        return False

    seeds = config.get("evaluation", {}).get("seeds", [42, 7, 15])
    test_size = config.get("evaluation", {}).get("test_size", 0.2)

    task = (csv_path, algo_name, hyperparams, is_classification, config_id, seeds, test_size)

    logger.info("=" * 60)
    logger.info("  测试模式: %s / %s", dataset, config_id)
    logger.info("  算法: %s", algo_name)
    logger.info("  超参数: %s", hyperparams)
    logger.info("  任务类型: %s", task_type)
    logger.info("  数据文件: %s", file_name)
    logger.info("=" * 60)

    timeout = _get_timeout_sec(config)

    # 测试模式（单进程）：用 signal.alarm 实现超时保护
    import signal
    _timed_out = [False]

    def _alarm_handler(signum, frame):
        _timed_out[0] = True
        raise TimeoutError(f"评估超时 ({timeout}s)")

    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout)
    try:
        cid, result = evaluate_single_config(task)
    except TimeoutError:
        cid = config_id
        result = {"status": "failed", "config_id": config_id, "error": f"timeout after {timeout}s"}
        logger.warning("TIMEOUT %s (%ds)", config_id, timeout)
    except Exception as e:
        cid = config_id
        result = {"status": "failed", "config_id": config_id, "error": str(e)[:300]}
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

    mark = "+" if result.get("status") == "completed" else "x"
    score = result.get("avg_score", result.get("error", "?"))
    train_s = result.get("training_time_s", None)
    errors = result.get("errors", None)

    if train_s is not None:
        if errors:
            logger.info("  %s %s: %.6f  (train %.1fs)  [%s]", mark, cid, score, train_s, errors[0])
        else:
            logger.info("  %s %s: %.6f  (train %.1fs)", mark, cid, score, train_s)
    else:
        if errors:
            logger.info("  %s %s: %s  [%s]", mark, cid, score, errors[0])
        else:
            logger.info("  %s %s: %s", mark, cid, score)

    logger.info("  结果 JSON:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result.get("status") == "completed"


# ===================================================================
# CLI
# ===================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: run (default), rerun failed configs, test single config, or single config evaluation")

    # 检测是否为快捷测试模式：python 3_run_configs.py <dataset> <config_id>
    # 通过判断 sys.argv[1] 不是已知子命令来触发
    _KNOWN_COMMANDS = {"run", "rerun", "single", "test", "--help", "-h"}
    if len(sys.argv) >= 3 and sys.argv[1] not in _KNOWN_COMMANDS and not sys.argv[1].startswith("--"):
        sys.argv = [sys.argv[0], "test"] + sys.argv[1:]

    parser.add_argument("--config", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-datasets", type=int, default=None)

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    run_p = subparsers.add_parser("run", help="Phase 3 并行评估")
    run_p.add_argument("--config", default=None)
    run_p.add_argument("--workers", type=int, default=None)
    run_p.add_argument("--max-datasets", type=int, default=None)

    rerun_p = subparsers.add_parser("rerun", help="重跑失败配置")
    rerun_p.add_argument("--config", default=None)
    rerun_p.add_argument("--workers", type=int, default=None)
    rerun_p.add_argument("--max-datasets", type=int, default=None)
    rerun_p.add_argument("--timeout", type=int, default=None)

    single_p = subparsers.add_parser("single", help="单配置评估（需完整参数）")
    single_p.add_argument("--csv", required=True)
    single_p.add_argument("--algorithm", required=True)
    single_p.add_argument("--hyperparams", default="{}")
    single_p.add_argument("--task_type", default="classification", choices=["classification", "regression"])
    single_p.add_argument("--config_id", default="")

    test_p = subparsers.add_parser("test", help="快捷测试：从推荐文件读取并运行单个配置")
    test_p.add_argument("dataset", help="数据集名称（如 churn_40701，不带 _recommendation.json）")
    test_p.add_argument("config_id", help="配置ID（如 RANDOM_01）")
    test_p.add_argument("--config", default=None)

    args = parser.parse_args()

    if args.command == "single":
        return _run_single(args)

    config = load_config(args.config)
    if args.workers:
        config["evaluation"]["parallel_workers"] = args.workers

    # 从配置读取设备类型并全局生效（影响 XGBoost/CatBoost）
    set_device(config.get("evaluation", {}).get("device", "cpu"))

    # 从配置读取算法内部并行线程数（影响 RF/XGBoost/LightGBM 等）
    set_n_jobs(config.get("evaluation", {}).get("n_jobs", 2))

    # 检查 LD_PRELOAD：未设置时警告（sklearn 自带的 libgomp 在双路 NUMA 上慢 10 倍）
    if "LD_PRELOAD" not in os.environ or "libgomp" not in os.environ.get("LD_PRELOAD", ""):
        logger.warning(
            "LD_PRELOAD 未设置或未含 libgomp！HistGB 将使用 sklearn 自带的 libgomp，"
            "在双路 NUMA 机器上可能慢 5-10 倍。\n"
            "  推荐启动方式: LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 python 3_run_configs.py"
        )

    if args.command == "test":
        _setup_logging(config)
        _run_test(config, args.dataset, args.config_id)
        return

    if args.command == "rerun":
        return rerun_failed(config, max_datasets=args.max_datasets, timeout=args.timeout)

    # run (包括无命令时的默认行为)  完整评估
    _run_phase3(config, max_datasets=args.max_datasets)


if __name__ == "__main__":
    main()



