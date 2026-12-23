"""
settings.py — 项目全局配置

此模块重构后不再硬编码具体数值，而是从 Config/default.yaml 加载全部配置。
保留向后兼容的模块级常量引用，但实际值从 YAML 动态获取。
"""
import os

from Utils.config_loader import load_config
from Utils.path_utils import get_project_root

# 项目根目录（保持不变，供无法使用 YAML 的场景下快速定位）
BASE_DIR = get_project_root()

# 加载 YAML 配置（触发目录创建等副作用）
_config = load_config()

# ===================================================================
# 以下常量为向后兼容保留，实际值从 YAML 配置读取
# 新代码建议直接使用 load_config() / get_config_value()
# ===================================================================

# 数据目录
DATA_DIR = os.path.join(BASE_DIR, _config.get("paths", {}).get("data_dir", "DATA"))
META_FEATURES_DIR = os.path.join(BASE_DIR, _config.get("paths", {}).get("meta_features_dir", "MetaFeatures"))

# 存储目录
STORAGE_DIR = os.path.join(DATA_DIR, "Storage")
SQLITE_DB_PATH = os.path.join(BASE_DIR, _config.get("paths", {}).get("sqlite_db", "DATA/Storage/cash_kb.db"))
FAISS_INDEX_PATH = os.path.join(BASE_DIR, _config.get("paths", {}).get("faiss_index", "DATA/Storage/faiss_index/cash_kb.index"))
PARQUET_PATH = os.path.join(BASE_DIR, _config.get("paths", {}).get("parquet_store", "DATA/Storage/parquet_store"))

# 确保目录存在
os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
os.makedirs(PARQUET_PATH, exist_ok=True)

# LLM 配置
LLM_API_KEY = os.environ.get("CASH_LLM_API_KEY", _config.get("llm", {}).get("api_key", ""))
LLM_API_BASE = _config.get("llm", {}).get("api_base", "https://api.openai-proxy.org/v1")
LLM_MODEL = _config.get("llm", {}).get("model", "gpt-5-mini-2025-08-07")
LLM_MAX_TOKENS = _config.get("llm", {}).get("max_tokens", 16000)
LLM_TEMPERATURE = _config.get("llm", {}).get("temperature", 0.5)
