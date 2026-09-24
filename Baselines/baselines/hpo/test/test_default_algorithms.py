#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集 × 算法 默认配置测试脚本
================================

需求
----
基于 ``baselines.core``（搜索空间 / 模型注册 / 数据加载 / 训练流程）中定义的
算法搜索空间——分类任务可用 22 个算法、回归任务可用 18 个算法（合计 23 个）——
遍历 ``temp_data`` 目录下的所有数据集：

  1. 判别每个数据集的任务类型（分类 / 回归）
  2. 遍历该任务可用的所有算法，使用**默认配置**进行评估
  3. 记录每个 (数据集, 算法) 的运行时间、运行结果、运行报错提示

约定
----
- 全程**串行**执行，不并行
- 单次（数据集加载 / 单模型训练）超时 ``--timeout`` 秒（默认 900s）即停止
- 全程 try-except 捕获异常并记录日志
- 运行日志写入 ``test/logs/``，结构化结果写入 ``test/results/``

用法示例
--------
  # 全量：遍历所有数据集 × 所有可用算法（默认配置）
  python test_default_algorithms.py

  # 快速冒烟测试：1 个分类数据集 + 1 个回归数据集，各跑 1 个算法（默认配置）
  python test_default_algorithms.py --quick

  # 只处理前 N 个数据集（调试用）
  python test_default_algorithms.py --max-datasets 10

  # 指定数据集 / 算法（按文件名匹配）
  python test_default_algorithms.py --datasets iris_61.csv,2dplanes_215.csv --models random_forest,ridge

  # 大数据集行采样（可选，防止超大 CSV 直接读爆内存）
  python test_default_algorithms.py --max-rows 50000

后台运行（nohup）
-----------------
  # 全量后台运行（推荐，先激活 conda 环境 TS_CASH）
  cd /home/qinguozhong/acmis_qgz/PythonProjects/45.TS_CASH/Baselines

  nohup env \
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    BLAS_NUM_THREADS=1 \
    /home/qinguozhong/acmis_qgz/python_env/TS_CASH/bin/python \
    baselines/hpo/test/test_default_algorithms.py --timeout 900 \
    > baselines/hpo/test/run_test.log 2>&1 &

  # 快速冒烟测试后台运行
  nohup env \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLAS_NUM_THREADS=1 \
    /home/qinguozhong/acmis_qgz/python_env/TS_CASH/bin/python \
    baselines/hpo/test/test_default_algorithms.py --quick --timeout 900 \
    > baselines/hpo/test/run_test.log 2>&1 &

查看日志
--------
  tail -f baselines/hpo/test/run_test.log          # 实时滚动查看
  tail -200 baselines/hpo/test/run_test.log        # 查看最后 200 行
  grep -E "TIMEOUT|FAILED" baselines/hpo/test/run_test.log  # 只看异常

查看进程
--------
  ps aux | grep test_default_algorithms | grep -v grep
  # 或配合日志目录查看运行时间
  ls -lt baselines/hpo/test/logs/

杀死进程
--------
  pkill -f test_default_algorithms                # 终止所有相关进程
  # 若上面无效，先查到 PID 再杀
  ps aux | grep test_default_algorithms | grep -v grep
  kill -9 <PID>
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import traceback
from typing import Optional

import numpy as np

# ──────────────────────────────────────────────
#  路径与导入（确保能 import baselines 包）
# ──────────────────────────────────────────────
_TEST_DIR = os.path.dirname(os.path.abspath(__file__))          # .../baselines/hpo/test/
_HPO_DIR = os.path.dirname(_TEST_DIR)                             # .../baselines/hpo/
_BASE_DIR = os.path.abspath(os.path.join(_HPO_DIR, "..", ".."))  # .../Baselines/
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

# 限制单线程，避免个别算法（xgboost/lightgbm 等）多线程慢 / OpenMP 死锁
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "MKL_NUM_THREADS", "BLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    ConfigurationSpace,
)

from baselines.core.data import load_csv_dataset, resolve_task_type
from baselines.core.models import get_model_names_for_task
from baselines.core.search_space import _SUBSPACE_BUILDERS, build_search_space
from baselines.core.trainer import train_model
from baselines.core.types import ExperimentConfig, RunJob, RunValue
from baselines.core.utils import add_log_file, get_logger

log = get_logger("test_default_algorithms")

# 默认数据目录
DEFAULT_DATA_DIR = os.path.join(_HPO_DIR, "ac_repro", "temp_data")
# 快速测试模式使用的算法（框架默认模型，分类/回归均可用）
QUICK_MODEL = "random_forest"


# ──────────────────────────────────────────────
#  超时控制（SIGALRM，Linux 主线程可用）
# ──────────────────────────────────────────────
class RunTimeout(Exception):
    """单次运行超时异常。"""


_timed_out_flag = False
"""由 SIGALRM 处理器置位。与处理器中抛出的 RunTimeout 配合：

- 若超时发生在 C 代码（如 model.fit）中，信号在返回 Python 边界时才被
  交付，此时 ``train_model`` 内部 try-except 会捕获 RunTimeout 并返回
  带 error_msg 的 RunValue —— 通过该标志位判定为 TIMEOUT。
- 若超时发生在 Python 代码（如数据加载、配置构造）中，RunTimeout 直接
  向上传播，由外层 try-except 捕获。
"""

_current_timeout = 0
"""当前生效的超时秒数，供信号处理器生成提示信息（由 ``_with_timeout`` 设置）。"""


def _timeout_handler(signum, frame):
    global _timed_out_flag
    _timed_out_flag = True
    raise RunTimeout(f"run exceeded {_current_timeout}s")


def _with_timeout(fn, timeout: int, *args, **kwargs):
    """在 ``timeout`` 秒内执行 ``fn``，返回 (结果, 是否超时标志)。"""
    global _timed_out_flag, _current_timeout
    _timed_out_flag = False
    _current_timeout = timeout
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)
    try:
        result = fn(*args, **kwargs)
        return result, _timed_out_flag
    finally:
        signal.alarm(0)


# ──────────────────────────────────────────────
#  默认配置构建（与 build_meta_database.py 一致的模式）
# ──────────────────────────────────────────────
def make_default_config_and_space(model_name: str, seed: int = 42
                                  ) -> tuple[Configuration, ConfigurationSpace]:
    """为单个模型构建「仅含该模型」的 ConfigurationSpace + 默认 Configuration。

    使用 ``search_space._SUBSPACE_BUILDERS``（与 ``build_search_space`` 同源的
    子空间定义）组装单模型空间，再取 ``get_default_configuration()``，
    得到该模型的默认超参数配置。
    """
    builder = _SUBSPACE_BUILDERS.get(model_name)
    if builder is None:
        raise ValueError(f"No subspace builder for model '{model_name}'")
    subspace = builder()

    cs = ConfigurationSpace(seed=seed)
    choice = CategoricalHyperparameter(
        "__choice__", choices=[model_name], default_value=model_name,
    )
    cs.add(choice)
    cs.add_configuration_space(
        model_name, subspace, delimiter="__",
        parent_hyperparameter={"parent": choice, "value": model_name},
    )
    config = cs.get_default_configuration()
    return config, cs


def get_task_models(task_type: str, seed: int = 42) -> list[str]:
    """返回指定任务类型可用的算法列表（通过 build_search_space 的 __choice__）。"""
    cs = build_search_space(seed=seed, task_type=task_type)
    return list(cs["__choice__"].choices)


# ──────────────────────────────────────────────
#  单模型评估
# ──────────────────────────────────────────────
def evaluate_default_config(
    model_name: str,
    csv_path: str,
    task_type: str,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    metric: str, seed: int, timeout: int,
) -> tuple[str, float, RunValue]:
    """用默认配置评估单个模型，返回 (状态, 耗时, RunValue)。

    状态取值: SUCCESS / FAILED / TIMEOUT
    """
    global _timed_out_flag

    default_config, cs = make_default_config_and_space(model_name, seed)
    exp_config = ExperimentConfig(
        dataset=os.path.basename(csv_path),
        random_state=seed,
        metric=metric,
        task_type=task_type,
        csv_path=csv_path,
        csv_target_col=None,
    )
    run_job = RunJob(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        metric=metric,
        config=default_config,
        cs=cs,
        seed=seed,
        exp_config=exp_config,
        task_type=task_type,
    )

    start = time.time()
    try:
        run_value, timed_out = _with_timeout(train_model, timeout, run_job)
    except RunTimeout:
        # 超时发生在 train_model 之外（配置构造等），被这里捕获
        run_value = RunValue(default=1.0, error_msg=f"timeout>{timeout}s")
        timed_out = True
    elapsed = round(time.time() - start, 3)

    if timed_out:
        status = "TIMEOUT"
    elif run_value.error_msg:
        status = "FAILED"
    else:
        status = "SUCCESS"
    return status, elapsed, run_value


def _flatten_run_value(rv: RunValue) -> dict:
    return {
        "loss": rv.default,
        "accuracy": rv.accuracy,
        "f1": rv.f1,
        "precision": rv.precision,
        "recall": rv.recall,
        "roc_auc": rv.roc_auc,
        "log_loss": rv.log_loss,
        "mse": rv.mse,
        "rmse": rv.rmse,
        "mae": rv.mae,
        "r2": rv.r2,
    }


# ──────────────────────────────────────────────
#  数据集采样（可选，避免超大 CSV 直接读爆内存）
# ──────────────────────────────────────────────
def maybe_sample_csv(csv_path: str, max_rows: Optional[int]) -> str:
    if not max_rows:
        return csv_path
    try:
        import pandas as pd
        df = pd.read_csv(csv_path, nrows=max_rows)
        cache = os.path.join(_TEST_DIR, ".sampled")
        os.makedirs(cache, exist_ok=True)
        tmp = os.path.join(cache, os.path.basename(csv_path))
        df.to_csv(tmp, index=False)
        log.info("Sampled %s -> %d rows (tmp=%s)",
                 os.path.basename(csv_path), len(df), tmp)
        return tmp
    except Exception as e:
        log.warning("Row-sampling failed for %s (%s), falling back to full file",
                    csv_path, e)
        return csv_path


# ──────────────────────────────────────────────
#  主流程
# ──────────────────────────────────────────────
def identify_target_column(csv_path: str) -> str:
    """识别数据集的目标列名（与 ac_repro.meta_features 约定一致）。

    优先使用名为 ``class`` / ``Class`` / ``CLASS`` / ``target`` / ``Target``
    的列，否则使用最后一列。
    """
    import pandas as pd
    cols = list(pd.read_csv(csv_path, nrows=0).columns)
    for name in ("class", "Class", "CLASS", "target", "Target"):
        if name in cols:
            return name
    return cols[-1]


def load_dataset(csv_path: str, seed: int, timeout: int,
                 max_rows: Optional[int]):
    """带超时地加载数据集。返回 (Xtr, ytr, Xte, yte, task) 或抛异常。"""
    target_col = identify_target_column(csv_path)
    csv_path = maybe_sample_csv(csv_path, max_rows)

    def _load():
        return load_csv_dataset(
            csv_path=csv_path,
            seed=seed,
            target_col=target_col,
            drop_cols=None,
            task_type=None,       # 自动判别任务类型
        )

    result, timed_out = _with_timeout(_load, timeout)
    if timed_out:
        raise RunTimeout(f"dataset load exceeded {timeout}s: {csv_path}")
    return result


def run(args) -> int:
    os.makedirs(args.output_dir, exist_ok=True)
    log_dir = os.path.join(args.output_dir, "logs")
    log_path = add_log_file(log_dir, prefix="test_default_algorithms")
    log.info("Log file: %s", log_path)
    log.info("Data dir: %s", args.data_dir)

    # ── 收集所有 CSV 数据集 ──
    all_csvs = sorted(
        os.path.join(args.data_dir, f)
        for f in os.listdir(args.data_dir)
        if f.endswith(".csv") and os.path.isfile(os.path.join(args.data_dir, f))
    )
    log.info("Found %d CSV datasets", len(all_csvs))

    if args.quick:
        # 快速模式：各取 1 个分类 / 回归数据集，各跑 QUICK_MODEL 1 个算法
        cls_csv, reg_csv = None, None
        for fp in all_csvs:
            try:
                task = resolve_task_type(fp, task_type=None,
                                         target_col=identify_target_column(fp))
            except Exception as e:
                log.warning("task detection failed for %s: %s", fp, e)
                continue
            if task == "classification" and cls_csv is None:
                cls_csv = fp
            elif task == "regression" and reg_csv is None:
                reg_csv = fp
            if cls_csv and reg_csv:
                break
        selected = [fp for fp in (cls_csv, reg_csv) if fp]
        model_filter = {QUICK_MODEL}
        log.info("QUICK mode: datasets=%s, model=%s",
                 [os.path.basename(fp) for fp in selected], QUICK_MODEL)
        if not selected:
            log.error("No datasets found for quick test (need 1 cls + 1 reg)")
            return 1
    else:
        selected = all_csvs
        if args.datasets:
            wanted = set(args.datasets)
            selected = [fp for fp in selected if os.path.basename(fp) in wanted]
            log.info("Filtered to %d datasets by --datasets", len(selected))
        if args.max_datasets:
            selected = selected[: args.max_datasets]
            log.info("Limited to first %d datasets", len(selected))
        model_filter = set(args.models) if args.models else None

    # ── 初始化结果 ──
    results: list[dict] = []
    summary = {"SUCCESS": 0, "FAILED": 0, "TIMEOUT": 0, "SKIP": 0}

    # ── 逐数据集串行处理 ──
    for d_idx, csv_path in enumerate(selected, 1):
        ds_name = os.path.splitext(os.path.basename(csv_path))[0]
        log.info("=" * 70)
        log.info("[%d/%d] DATASET: %s", d_idx, len(selected), ds_name)

        # 1) 加载数据（带超时）
        try:
            X_train, y_train, X_test, y_test, task_type = load_dataset(
                csv_path, args.seed, args.timeout, args.max_rows,
            )
        except RunTimeout as e:
            log.error("  dataset load TIMEOUT: %s", e)
            results.append({
                "dataset": ds_name, "task_type": "?", "algorithm": "N/A",
                "status": "TIMEOUT", "elapsed_seconds": args.timeout,
                "error_msg": str(e),
            })
            summary["TIMEOUT"] += 1
            continue
        except Exception as e:
            log.error("  dataset load FAILED: %s", e, exc_info=True)
            results.append({
                "dataset": ds_name, "task_type": "?", "algorithm": "N/A",
                "status": "FAILED", "elapsed_seconds": 0.0,
                "error_msg": f"{type(e).__name__}: {e}",
            })
            summary["FAILED"] += 1
            continue

        log.info("  task_type=%s | X_train=%s | X_test=%s",
                 task_type, X_train.shape, X_test.shape)
        metric = "roc_auc" if task_type == "classification" else "mse"

        # 2) 获取该任务可用的算法
        available = get_task_models(task_type, seed=args.seed)
        models = available if model_filter is None else [
            m for m in available if m in model_filter
        ]
        if not models:
            log.warning("  no models to run for task=%s", task_type)
            continue
        log.info("  running %d algorithms (default config): %s",
                 len(models), models)

        # 3) 逐算法评估（串行）
        for a_idx, model_name in enumerate(models, 1):
            log.info("  --- [%d/%d] algorithm: %s ---", a_idx, len(models), model_name)
            try:
                status, elapsed, rv = evaluate_default_config(
                    model_name, csv_path, task_type,
                    X_train, y_train, X_test, y_test,
                    metric, args.seed, args.timeout,
                )
            except Exception as e:
                # evaluate_default_config 内部已兜底，这里仅做最后防线
                log.error("    %s UNEXPECTED ERROR: %s", model_name, e, exc_info=True)
                status, elapsed = "FAILED", 0.0
                rv = RunValue(default=1.0, error_msg=f"{type(e).__name__}: {e}")

            summary[status] = summary.get(status, 0) + 1
            log.info("    %s | status=%s | loss=%.6f | elapsed=%.3fs",
                     model_name, status, rv.default, elapsed)
            if rv.error_msg:
                log.warning("    error: %s", rv.error_msg[:300])

            row = {
                "dataset": ds_name,
                "task_type": task_type,
                "algorithm": model_name,
                "status": status,
                "elapsed_seconds": elapsed,
                "error_msg": (rv.error_msg[:2000] if rv.error_msg else ""),
            }
            row.update(_flatten_run_value(rv))
            results.append(row)

        # 每处理完一个数据集，落盘一次（避免中途中断丢失结果）
        _save_results(results, args.output_dir)

    # ── 汇总 ──
    log.info("=" * 70)
    log.info("DONE. summary=%s | total_rows=%d", summary, len(results))
    csv_out = _save_results(results, args.output_dir)
    log.info("Results saved to %s", csv_out)
    return 0


def _save_results(results: list[dict], output_dir: str) -> str:
    import csv as _csv
    os.makedirs(os.path.join(output_dir, "results"), exist_ok=True)
    path = os.path.join(output_dir, "results", "default_config_results.csv")
    fields = [
        "dataset", "task_type", "algorithm", "status", "elapsed_seconds",
        "loss", "accuracy", "f1", "precision", "recall", "roc_auc",
        "log_loss", "mse", "rmse", "mae", "r2", "error_msg",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    return path


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="遍历 temp_data 所有数据集 × 对应任务所有算法（默认配置）评估",
    )
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="数据集目录（默认 temp_data）")
    p.add_argument("--timeout", type=int, default=900,
                   help="单次运行超时秒数（默认 900）")
    p.add_argument("--seed", type=int, default=42,
                   help="随机种子（默认 42）")
    p.add_argument("--max-datasets", type=int, default=None,
                   help="只处理前 N 个数据集")
    p.add_argument("--datasets", type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
                   default=None, help="指定数据集文件名（逗号分隔）")
    p.add_argument("--models", type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
                   default=None, help="指定算法名（逗号分隔）")
    p.add_argument("--max-rows", type=int, default=None,
                   help="可选：数据集行采样上限（超大 CSV 用）")
    p.add_argument("--quick", action="store_true",
                   help="快速测试：1 个分类数据集 + 1 个回归数据集，各跑 1 个算法")
    p.add_argument("--output-dir", default=_TEST_DIR,
                   help="输出目录（默认 test/）")
    return p.parse_args(argv)


if __name__ == "__main__":
    args_ = parse_args()
    try:
        sys.exit(run(args_))
    except KeyboardInterrupt:
        log.warning("Interrupted by user")
        sys.exit(130)
