"""
1_paths.py — Kaggle CASH 管线的统一路径管理

目录结构：
  KaggleTask/
    output/
      meta/              竞赛列表、最终结果、crawler状态
      logs/              各步骤日志
      notebooks/{comp}/  Notebook源码
      data/{comp}/       竞赛CSV数据集
      eval/              评估结果
      raw/               API原始数据
"""

import os

# 当前脚本所在目录 = KaggleTask/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录（向上到 2.CASH问题研究工作/）
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../../../"))
# KaggleTask 输出根目录
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

# ---- 子目录 ----
META_DIR    = os.path.join(OUTPUT_DIR, "meta")      # 元数据
LOGS_DIR    = os.path.join(OUTPUT_DIR, "logs")      # 日志
RAW_DIR     = os.path.join(OUTPUT_DIR, "raw")       # API原始数据
NOTEBOOKS_DIR = os.path.join(OUTPUT_DIR, "notebooks")  # Notebook源码
DATA_DIR    = os.path.join(OUTPUT_DIR, "data")      # 竞赛CSV数据集
EVAL_DIR    = os.path.join(OUTPUT_DIR, "eval")      # 评估结果
FINAL_RESULT_DIR = os.path.join(OUTPUT_DIR, "final_result")  # 最终输出

# ---- DATA 目录（CASH知识库） ----
CASH_DATA_DIR    = os.path.join(PROJECT_ROOT, "DATA/raw_sources/data")
CASH_SOURCE_DATASETS = os.path.join(PROJECT_ROOT, "DATA/SourceDatasets")

# ---- Kaggle API ----
API_BASE = "https://www.kaggle.com/api/v1"

# ---- 确保所有目录存在 ----
def ensure_dirs():
    for d in [OUTPUT_DIR, META_DIR, LOGS_DIR, RAW_DIR,
              NOTEBOOKS_DIR, DATA_DIR, EVAL_DIR, FINAL_RESULT_DIR]:
        os.makedirs(d, exist_ok=True)

# ---- 子路径函数 ----

def meta_path(filename):
    """meta/ 下的文件路径"""
    return os.path.join(META_DIR, filename)

def log_path(filename):
    """logs/ 下的文件路径"""
    return os.path.join(LOGS_DIR, filename)

def notebooks_comp_dir(competition):
    """notebooks/{competition}/ 目录"""
    return os.path.join(NOTEBOOKS_DIR, competition)

def data_comp_dir(competition):
    """data/{competition}/ 目录"""
    return os.path.join(DATA_DIR, competition)

def eval_path(filename):
    """eval/ 下的文件路径"""
    return os.path.join(EVAL_DIR, filename)

def raw_path(filename):
    """raw/ 下的文件路径"""
    return os.path.join(RAW_DIR, filename)

def final_result_datasets_dir():
    """final_result/datasets/ 目录"""
    return os.path.join(FINAL_RESULT_DIR, "datasets")

# ---- 重要文件路径 ----

def crawler_state_path():
    return meta_path("crawler_state.json")

def competitions_list_path():
    return meta_path("competitions_list.json")

def final_result_path():
    return meta_path("final_result.json")

def config_list_path():
    return meta_path("config_list.json")

def eval_results_path():
    return eval_path("eval_results.json")

def quality_report_path():
    return eval_path("quality_report.json")

def kaggle_processed_path():
    return os.path.join(FINAL_RESULT_DIR, "1Kaggle_Processed.json")

def kaggle_filtered_path():
    return os.path.join(FINAL_RESULT_DIR, "1Kaggle_Filtered.json")

def leaderboard_path(competition):
    return os.path.join(notebooks_comp_dir(competition), "leaderboard.json")

def notebooks_list_path(competition):
    return os.path.join(notebooks_comp_dir(competition), "notebooks_list.json")

def extraction_path(competition, suffix=""):
    """extraction.json 或 extraction_all.json"""
    name = f"extraction{suffix}.json"
    return os.path.join(notebooks_comp_dir(competition), name)

def notebook_source_path(competition, ref):
    """notebooks/{comp}/{safe_name}.py"""
    safe_name = ref.replace("/", "_") + ".py"
    return os.path.join(notebooks_comp_dir(competition), "notebooks_source", safe_name)

def data_files_path(competition):
    """data/{competition}/data_files.json"""
    return os.path.join(data_comp_dir(competition), "data_files.json")
