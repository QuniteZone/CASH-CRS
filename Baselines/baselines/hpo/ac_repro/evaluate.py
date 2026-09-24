#!/usr/bin/env python3
"""
100 数据集评估循环 — 使用框架 runner 流程对每个数据集运行完整 Auto-CASH pipeline。

评估协议:
  对每个数据集 D_i:
    1. 框架 load_csv_dataset 加载并预处理数据
    2. 框架 build_search_space 构建完整搜索空间
    3. AutoCASH 内部: 加载元学习知识 → 算法选择 → 空间剪枝 → GA-HPO
    4. 框架 ask/tell 循环 + train_model 训练评估
    5. 记录最终最佳配置的性能

用法:
  conda run -p /home/qinguozhong/acmis_qgz/python_env/TS_CASH python3 evaluate.py
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd

# ── 确保路径 ──
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))      # ac_repro/
_HPO_DIR = os.path.dirname(_SCRIPT_DIR)                        # baselines/hpo/
_BASE_DIR = os.path.abspath(os.path.join(_HPO_DIR, "..", "..")) # Baselines/
for p in [_SCRIPT_DIR, _HPO_DIR, _BASE_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ac_repro.config import META_DIR, TEMP_DATA

from baselines.core.data import load_csv_dataset, resolve_task_type
from baselines.core.history import TrialHistory
from baselines.core.search_space import build_search_space
from baselines.core.trainer import train_model
from baselines.core.types import (
    ExperimentConfig,
    RunJob,
    StopWatch,
    Steps,
    TrialValue,
)
from baselines.hpo import load_hpo_method

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def evaluate_autocash_on_dataset(
    ds_name: str,
    fp: str,
    max_iterations: int = 100,
    test_size: float = 0.3,
    seed: int = 42,
) -> dict:
    """在单个数据集上使用框架 runner 流程运行 Auto-CASH。

    Returns
    -------
    dict: {
        "dataset": str,
        "predicted_algorithm": str,
        "best_fscore": float,        (accuracy × auc)
        "best_accuracy": float,
        "best_auc": float,
        "n_configs_evaluated": int,
        "total_time_seconds": float,
    }
    """
    start_time = time.time()

    # ── 实验配置 ──
    exp_config = ExperimentConfig(
        dataset=ds_name,
        csv_path=fp,
        random_state=seed,
        task_type="classification",
        hpo_method="AC",
        max_iterations=max_iterations,
    )
    watch = StopWatch()
    watch.start(Steps.DATA_PROCESSING)

    # ── 1. 框架数据加载（自动预处理 + 拆分）──
    X_train, y_train, X_test, y_test, task_type = load_csv_dataset(
        csv_path=fp,
        task_type="classification",
        seed=seed,
        test_size=test_size,
        target_col=None,  # auto-detect 最后一列为目标列
    )
    watch.stop(Steps.DATA_PROCESSING)

    # ── 2. 框架搜索空间 ──
    cs = build_search_space(task_type="classification", seed=seed)

    # ── 3. 框架历史记录 ──
    history = TrialHistory(cs=cs, seed=seed, stop_watch=watch, exp_config=exp_config)

    # ── 4. 框架 HPO 工厂初始化 AutoCASH ──
    #     AutoCASH 内部在首次 ask() 时懒加载预训练组件:
    #       ① RFMetaLearner → 算法预测
    #       ② PotentialPriority → 搜索空间剪枝
    #       ③ FastForwardInit → 种群初始配置
    optimizer = load_hpo_method("AC", history=history, cs=cs, exp_config=exp_config)

    # ── 5. Ask/Tell 循环（与 runner.py 完全一致）──
    watch.start(Steps.OPTIMIZATION)
    for iteration in range(exp_config.max_iterations):
        info = optimizer.ask()
        run_value = train_model(RunJob(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            metric="roc_auc",
            config=info.config,
            cs=cs,
            seed=seed,
            exp_config=exp_config,
            task_type=task_type,
        ))
        history.add(info.config, run_value)
        optimizer.tell(info, TrialValue(
            cost=run_value.default,
            time=run_value.elapsed_seconds,
        ))

        if (iteration + 1) % 10 == 0:
            log.info(
                "    Iter %3d/%-3d | best loss=%.4f | time=%.1fs",
                iteration + 1,
                exp_config.max_iterations,
                min(t.default for t in history.targets),
                watch.elapsed(),
            )

    watch.stop(Steps.OPTIMIZATION)

    # ── 6. 提取最佳结果 ──
    best_idx = int(np.argmin([t.default for t in history.targets]))
    best_run = history.targets[best_idx]
    best_fscore = best_run.accuracy * best_run.roc_auc

    return {
        "dataset": ds_name,
        "predicted_algorithm": optimizer.predicted_algorithm,
        "best_fscore": best_fscore,
        "best_accuracy": best_run.accuracy,
        "best_auc": best_run.roc_auc,
        "n_configs_evaluated": len(history.targets),
        "total_time_seconds": time.time() - start_time,
    }


def evaluate_all_datasets(
    data_dir: str = TEMP_DATA,
    max_datasets: Optional[int] = None,
    test_size: float = 0.3,
    n_generations: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """在所有分类数据集上使用框架 runner 流程运行 Auto-CASH 评估。

    GA 种群大小固定为 10（与 ac.py:__post_init__() 保持一致），
    因此总评估次数 = 10 × n_generations。
    """
    pop_size = 10  # 与 ac.py:__post_init__() 保持一致
    max_iterations = pop_size * n_generations
    max_features = 2000

    # ── 扫描并过滤分类数据集 ──
    dataset_files = sorted([
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".csv")
    ])
    log.info("Found %d CSV files in %s", len(dataset_files), data_dir)

    classification_files = []
    for fp in dataset_files:
        try:
            task = resolve_task_type(fp, task_type=None)
            if task != "classification":
                continue
            # 特征数限制
            df = pd.read_csv(fp)
            if df.shape[1] - 1 > max_features:
                log.info(
                    "  Skipping (features >%d): %s",
                    max_features, os.path.basename(fp),
                )
                continue
            classification_files.append(fp)
        except Exception as e:
            log.warning("  Error checking %s: %s", os.path.basename(fp), e)

    log.info(
        "Classification datasets (≤%d features): %d",
        max_features, len(classification_files),
    )

    if max_datasets:
        classification_files = classification_files[:max_datasets]

    # ── 运行评估 ──
    results = []
    for idx, fp in enumerate(classification_files):
        ds_name = os.path.splitext(os.path.basename(fp))[0]
        log.info(
            "[%d/%d] Evaluating %s ...",
            idx + 1, len(classification_files), ds_name,
        )

        try:
            result = evaluate_autocash_on_dataset(
                ds_name=ds_name,
                fp=fp,
                max_iterations=max_iterations,
                test_size=test_size,
                seed=seed,
            )
            results.append(result)
            log.info(
                "  → Algorithm: %s, Best Fscore: %.4f (acc=%.4f, auc=%.4f), Time: %.1fs",
                result.get("predicted_algorithm", "N/A"),
                result.get("best_fscore", 0),
                result.get("best_accuracy", 0),
                result.get("best_auc", 0),
                result.get("total_time_seconds", 0),
            )
        except Exception as e:
            log.error("  Error on %s: %s", ds_name, e)
            import traceback
            log.error("  Traceback:\n%s", traceback.format_exc())
            results.append({"dataset": ds_name, "error": str(e)})

    # ── 汇总 ──
    df_results = pd.DataFrame(results)
    output_path = os.path.join(META_DIR, "autocash_evaluation_results.csv")
    df_results.to_csv(output_path, index=False)
    log.info("Results saved to %s", output_path)

    if "best_fscore" in df_results.columns:
        valid = df_results.dropna(subset=["best_fscore"])
    else:
        valid = pd.DataFrame()
    if len(valid) > 0:
        log.info("=== Summary ===")
        log.info("Datasets evaluated: %d", len(valid))
        log.info("Average Fscore: %.4f", valid["best_fscore"].mean())
        log.info("Average Accuracy: %.4f", valid["best_accuracy"].mean())
        log.info("Average AUC: %.4f", valid["best_auc"].mean())

    return df_results


def main():
    parser = argparse.ArgumentParser(description="Auto-CASH Evaluation on 100 datasets")
    parser.add_argument("--data-dir", default=TEMP_DATA)
    parser.add_argument("--max-datasets", type=int, default=None)
    parser.add_argument("--generations", type=int, default=10,
                        help="GA 进化代数 (种群大小固定为 10, 总迭代 = 10 × generations)")
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_all_datasets(
        data_dir=args.data_dir,
        max_datasets=args.max_datasets,
        test_size=args.test_size,
        n_generations=args.generations,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
