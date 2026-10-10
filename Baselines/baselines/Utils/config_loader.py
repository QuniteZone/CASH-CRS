"""
config_loader.py — YAML 配置加载器

统一的配置加载入口，支持：
- 默认加载 Config/default.yaml
- 路径自动解析（相对路径转绝对路径）
- 环境变量占位符替换（${VAR_NAME}）
- 内存单例缓存，避免重复解析
"""
import os
import re
import yaml
from typing import Any, Dict, Optional

from Utils.path_utils import get_project_root


_CONFIG_CACHE: Dict[str, Any] = {}
_CONFIG_PATH_CACHE: Optional[str] = None


def _resolve_env_vars(value):
    """递归替换字典/列表中的 ${VAR_NAME} 占位符为环境变量值。

    如果环境变量未设置，保留原字符串。
    """
    if isinstance(value, str):
        def _replace(match):
            env_var = match.group(1)
            return os.environ.get(env_var, match.group(0))
        return re.sub(r'\$\{(\w+)\}', _replace, value)
    elif isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


def _post_process_paths(config):
    """将所有相对路径转为绝对路径（相对于项目根目录）。

    实验输出路径拼装规则:
      Experimental_HPO_Results_OutPut / OutPut_Filename / (各子路径)
    """
    project_root = get_project_root()
    paths = config.get("paths", {})

    # 1. 计算实验输出基路径
    exp_base_key = paths.get("Experimental_HPO_Results_OutPut", "")
    exp_subdir = paths.get("OutPut_Filename", "")
    exp_base = None
    if exp_base_key and exp_subdir:
        exp_base = os.path.join(project_root, exp_base_key, exp_subdir)

    # 2. 需要拼接到 exp_base 之下的路径键
    exp_keys = {"test_sets", "weight_groups", "pipeline_status",
                "phase2_dir", "phase3_dir", "phase4_dir", "log_dir", "EX_Cache"}

    for key, value in list(paths.items()):
        if not isinstance(value, str) or value.startswith("/"):
            continue
        if key in exp_keys and exp_base:
            paths[key] = os.path.join(exp_base, value)
        elif not value.startswith("${"):
            paths[key] = os.path.join(project_root, value)

    # 3. 解析 datasets.source_dir
    if "datasets" in config and isinstance(config["datasets"].get("source_dir"), str):
        src = config["datasets"]["source_dir"]
        if not src.startswith("/") and not src.startswith("${"):
            config["datasets"]["source_dir"] = os.path.join(project_root, src)

    return config


def load_config(yaml_path: Optional[str] = None) -> Dict[str, Any]:
    """
    加载 YAML 配置文件，将相对路径转为绝对路径。

    使用全局单例缓存，同一路径只解析一次。

    Parameters
    ----------
    yaml_path : str or None
        YAML 文件路径。为 None 时默认加载 Config/default.yaml。

    Returns
    -------
    dict
        解析后的配置字典。
    """
    global _CONFIG_CACHE, _CONFIG_PATH_CACHE

    if yaml_path is None:
        yaml_path = os.path.join(get_project_root(), "Config", "default.yaml")

    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"配置文件不存在: {yaml_path}")

    # 缓存命中
    if yaml_path == _CONFIG_PATH_CACHE and _CONFIG_CACHE:
        return _CONFIG_CACHE

    with open(yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    # 环境变量替换
    config = _resolve_env_vars(config)

    # 路径解析（相对 → 绝对）
    config = _post_process_paths(config)

    _CONFIG_PATH_CACHE = yaml_path
    _CONFIG_CACHE = config
    return config


def get_config_value(key_path: str, default=None, config: Optional[Dict] = None):
    """
    通过点分隔的 key 路径获取配置值。

    Parameters
    ----------
    key_path : str
        点分隔的 key 路径，例如 "evaluation.timeout_minutes"
    default : any
        键不存在时的默认值
    config : dict or None
        配置字典，为 None 时自动加载默认配置

    Returns
    -------
    any
        配置值
    """
    if config is None:
        config = load_config()
    keys = key_path.split(".")
    current = config
    for k in keys:
        if isinstance(current, dict) and k in current:
            current = current[k]
        else:
            return default
    return current


def clear_config_cache():
    """清除配置缓存（用于测试或重新加载）。"""
    global _CONFIG_CACHE, _CONFIG_PATH_CACHE
    _CONFIG_CACHE = {}
    _CONFIG_PATH_CACHE = None
