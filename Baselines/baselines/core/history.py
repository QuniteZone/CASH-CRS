"""
Trial 历史记录 - 记录所有已评估的配置及其结果。
"""

from __future__ import annotations

import csv
import gzip
import os
import time
from typing import Optional

import numpy as np
import pandas as pd
from ConfigSpace import Configuration, ConfigurationSpace

from baselines.core.types import (
    ExperimentConfig,
    RunValue,
    StopWatch,
    Steps,
)
from baselines.core.utils import get_logger

log = get_logger()


class TrialHistory:
    """记录实验中的所有 trial。"""

    def __init__(
        self,
        cs: ConfigurationSpace,
        seed: int,
        stop_watch: StopWatch,
        exp_config: ExperimentConfig,
    ):
        self.cs = cs
        self.seed = seed
        self.stop_watch = stop_watch
        self.exp_config = exp_config

        self.configs: list[Configuration] = []
        self.targets: list[RunValue] = []

    # ── 属性 ──

    @property
    def count(self) -> int:
        """已完成的 trial 数量。"""
        return len(self.configs)

    def is_empty(self) -> bool:
        return len(self.configs) == 0

    # ── 记录 ──

    def add(self, config: Configuration, run_value: RunValue) -> None:
        """记录一个已完成的 trial。"""
        self.configs.append(config)
        self.targets.append(run_value)

    # ── BO 代理模型的数据访问 ──

    def get_array_history(self) -> np.ndarray:
        """返回二维数组：[n_trials, n_params + 1]。

        每行为 [config_vector ..., loss]。
        最后一列是默认损失（最小化目标）。
        """
        if self.is_empty():
            return np.empty((0, len(self.cs.get_hyperparameters()) + 1))

        X = np.array([list(c.get_array()) for c in self.configs])
        y = np.array([t.default for t in self.targets])
        return np.column_stack([X, y])

    def get_array_of_configurations(
        self, configs: list[Configuration]
    ) -> np.ndarray:
        """将 Configuration 列表转换为二维 numpy 数组。"""
        return np.array([list(c.get_array()) for c in configs])

    def get_target_array(self) -> pd.DataFrame:
        """返回所有目标的 DataFrame。"""
        records = []
        for t in self.targets:
            records.append({
                "default": t.default,
                "status": t.status,
                "error_msg": t.error_msg,
                "validation": True,
                "split": "validation",
                "f1": t.f1,
                "precision": t.precision,
                "recall": t.recall,
                "roc_auc": t.roc_auc,
                "log_loss": t.log_loss,
                "accuracy": t.accuracy,
                "mse": t.mse,
                "rmse": t.rmse,
                "mae": t.mae,
                "r2": t.r2,
                "elapsed_seconds": t.elapsed_seconds,
            })
        return pd.DataFrame(records)

    # ── 持久化 ──

    def save(self, exp_config: ExperimentConfig, output_dir: Optional[str] = None):
        """将 trial 历史保存为 CSV 文件（gzip 压缩）。"""
        import hashlib
        import json

        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "outputs")

        config_name = exp_config.config_file_name or "default"
        cfg_id = exp_config.get_id()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        file_name = f"{config_name}_{cfg_id}_{timestamp}.csv.gz"
        out_path = os.path.join(output_dir, file_name)
        os.makedirs(output_dir, exist_ok=True)

        rows = []
        for cfg, rv in zip(self.configs, self.targets):
            config_dict = dict(cfg)
            config_str = json.dumps(config_dict, sort_keys=True, default=str)
            choice = config_dict.get("__choice__", "unknown")
            rows.append({
                "dataset": exp_config.dataset,
                "fold_index": exp_config.fold_index,
                "metric": exp_config.metric,
                "hpo_method": exp_config.hpo_method,
                "algorithm": choice,
                "config": config_str,
                "score": rv.default,
                "status": rv.status,
                "error_msg": rv.error_msg,
                "validation": True,
                "split": "validation",
                "f1": rv.f1,
                "precision": rv.precision,
                "recall": rv.recall,
                "roc_auc": rv.roc_auc,
                "log_loss": rv.log_loss,
                "accuracy": rv.accuracy,
                "mse": rv.mse,
                "rmse": rv.rmse,
                "mae": rv.mae,
                "r2": rv.r2,
                "elapsed_seconds": rv.elapsed_seconds,
                "seed": exp_config.random_state,
            })

        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False, compression="gzip")
        log.info("Results saved: %s  (%d trials)", out_path, len(rows))
        return out_path
