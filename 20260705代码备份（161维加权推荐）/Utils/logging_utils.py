"""
logging_utils.py — 日志工具

提供统一的日志配置功能，将控制台输出同时保存到日志文件。
"""
import os
import sys
import logging
from datetime import datetime


def setup_tee_logging(log_dir, log_name="experiment"):
    """
    将控制台输出同时保存到时间戳命名的日志文件。

    通过替换 sys.stdout 为 Tee 流，将 print() 输出同时写入
    控制台和日志文件，无需修改现有代码。

    Parameters
    ----------
    log_dir : str
        日志文件保存目录（会自动创建）。
    log_name : str
        日志文件名前缀。

    Returns
    -------
    str
        日志文件完整路径。
    """
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = os.path.join(log_dir, f"{log_name}_{timestamp}.log")

    log_file = open(log_file_path, "w", encoding="utf-8")
    original_stdout = sys.stdout

    class Tee:
        """将 write/flush 同时转发到原始 stdout 和日志文件（实时写入）。"""
        def write(self, data):
            original_stdout.write(data)
            log_file.write(data)
            log_file.flush()

        def flush(self):
            original_stdout.flush()
            log_file.flush()

    sys.stdout = Tee()
    return log_file_path


def setup_file_logging(log_dir, log_name="experiment", logger_name=None):
    """
    配置 logging 模块：写入带时间戳的日志文件 + console。

    Parameters
    ----------
    log_dir : str
        日志文件保存目录。
    log_name : str
        日志文件名前缀。
    logger_name : str or None
        要配置的日志器名，None 表示根日志器。

    Returns
    -------
    logging.Logger
    """
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{log_name}_{timestamp}.log")

    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    logger.info("日志文件: %s", log_path)
    return logger
