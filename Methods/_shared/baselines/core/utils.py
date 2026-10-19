"""
工具函数 - 日志、numpy 可重复性等。
"""

from __future__ import annotations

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
