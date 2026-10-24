"""
工具函数 - 日志、numpy 可重复性等。
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
from typing import Optional

import numpy as np


# ── 日志 ──

_log: Optional[logging.Logger] = None


def get_logger(name: str = "baselines") -> logging.Logger:
    """返回（或创建）全局日志记录器。"""
    global _log
    if _log is None:
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)

        _log = logging.getLogger(name)
        _log.addHandler(handler)
        _log.setLevel(logging.INFO)
        _log.propagate = False
    return _log


def set_log_level(level: int):
    get_logger().setLevel(level)


def add_log_file(log_dir: str, prefix: str = "baselines") -> str:
    """向全局日志记录器添加文件处理器。

    如果 *log_dir* 不存在则创建，并写入带时间戳的
    日志文件 ``{prefix}_{timestamp}.log``。返回完整路径。
    """
    import time
    os.makedirs(log_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{prefix}_{timestamp}.log")

    logger = get_logger()
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(fh)
    return log_path


# ── NumPy 可重复性 ──

def enable_numpy_reproduce(seed: int = 42):
    """设置 numpy 随机种子以确保可重复性。"""
    np.random.seed(seed)


def derive_dataset_seed(base_seed: int, dataset: str) -> int:
    """Derive a stable per-dataset seed for proposal streams.

    A single fixed ConfigurationSpace seed makes Random Search propose exactly
    the same configuration sequence on every dataset, which turns the 20
    datasets into 20 measurements of one shared random draw.  Deriving the
    proposal seed from ``(base_seed, dataset)`` removes that common-random-
    sequence confound while keeping every run reproducible: the same dataset
    under the same experiment seed always receives the same proposal stream.
    """
    payload = f"{int(base_seed)}::{dataset or ''}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)
