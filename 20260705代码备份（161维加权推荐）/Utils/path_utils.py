"""
path_utils.py — 统一路径管理工具

提供项目根目录解析、sys.path 管理、数据目录定位等能力。
替代各脚本开头重复的 5-8 行 sys.path 样板代码。
"""
import os
import sys


def get_project_root():
    """返回项目根目录（2.CASH问题研究工作）"""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def ensure_project_imports():
    """确保项目根目录在 sys.path 中，以便 import 项目模块"""
    root = get_project_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def get_data_dir():
    """返回 DATA 目录路径"""
    return os.path.join(get_project_root(), "DATA")


def get_source_datasets_dir():
    """返回源数据集目录路径"""
    return os.path.join(get_data_dir(), "SourceDatasets")


def get_storage_dir():
    """返回 Storage 目录路径"""
    return os.path.join(get_data_dir(), "Storage")


def get_meta_features_dir():
    """返回 MetaFeatures 目录路径"""
    return os.path.join(get_project_root(), "MetaFeatures")
