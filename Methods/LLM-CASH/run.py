"""
在 CSV 数据集上运行 LLM-CASH 基线。

论文: "LLMs as In-Context Meta-Learners for Model and Hyperparameter Selection"
(arXiv:2510.26510)。

默认运行知识库驱动的 meta-informed CQ 适配版：只读 DATA/Storage/cash_kb.db，
从 DATA/SourceDatasets 对入选任务现场提取元信息。历史 CQ 仅作为参考，当前任务
仍按验证 loss 选优。API 失败或没有可用推荐时明确报错，不退化为随机搜索。

准备（凭据一律走环境变量，源码中不放任何 key）::

    export LLM_CASH_API_KEY=sk-...
    export LLM_CASH_BASE_URL=https://api.openai-proxy.org/v1
    export LLM_CASH_MODEL=deepseek-reasoner      # 论文主实验用的模型

然后执行: cd Methods && python LLM-CASH/run.py

运行时会把 system/user 提示词存一份到 ``Methods/_results/prompts/``，便于逐字
复核提示词（论文附录可用）。
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BASELINES_DIR = os.path.dirname(_SCRIPT_DIR)
_SHARED_DIR = os.path.join(_BASELINES_DIR, "_shared")
_DATA_DIR = os.path.join(_BASELINES_DIR, "_data")
_RESULTS_DIR = os.path.join(_BASELINES_DIR, "_results")
os.environ.setdefault("LLM_CASH_PROMPT_DIR", os.path.join(_RESULTS_DIR, "prompts"))
sys.path.insert(0, _SHARED_DIR)

from baselines.core.types import ExperimentConfig
from baselines.evaluation import run_experiment
from baselines.core.utils import get_logger, add_log_file

log = get_logger()
add_log_file(os.path.join(_RESULTS_DIR, "logs", "llm_cash"), prefix="llm_cash")

# ──────────────────────── 配置区域 ────────────────────────
# 可选数据集: iris, wine, diabetes, california_housing
DATASET = "iris"

CSV_FILES = {
    "iris":               (os.path.join(_DATA_DIR, "iris.csv"),               None, ["species"], "accuracy"),
    "wine":               (os.path.join(_DATA_DIR, "wine.csv"),               "target", ["class"],   "accuracy"),
    "diabetes":           (os.path.join(_DATA_DIR, "diabetes.csv"),           "target", None,        "mse"),
    "california_housing": (os.path.join(_DATA_DIR, "california_housing.csv"), "target", None,        "mse"),
}

HPO_METHOD = "LLMCASH"
MAX_ITERATIONS = 25
RANDOM_SEED = 42
FOLD_INDEX = 0
# ─────────────────────────────────────────────────────────

# ── LLM-CASH 配置（与 run_amg.py 同一套路：改模块级常量）──
# LLM 会被实时调用，需先设置 LLM_CASH_API_KEY 或 DEEPSEEK_API_KEY。
# 凭据仅从环境变量读取，需与下方服务地址匹配，不要写入源码。
# _llm_cash_module.LLM_BASE_URL = "https://api.openai-proxy.org/v1"
from baselines.hpo import llm_cash as _llm_cash_module

_llm_cash_module.LLM_API_KEY = (
    os.environ.get("LLM_CASH_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""
)
_llm_cash_module.LLM_BASE_URL = "https://api.deepseek.com"
_llm_cash_module.LLM_MODEL_NAME = "deepseek-flash"
_llm_cash_module.LLM_TEMPERATURE = 1.0   # 论文用 1.0 以鼓励 10 个配置之间多样化
# 推理模型的思维链也计入 max_tokens。8192 时 deepseek-flash/reasoner 会在
# 输出 10 条配置前耗尽预算：轻则 values 全空，重则 JSON 被截断。
_llm_cash_module.LLM_MAX_TOKENS = 32768

# 运行模式：ZERO_SHOT / META_INFORMED（当前）/ CONTEXT_RANDOM
_llm_cash_module.DEFAULT_MODE = _llm_cash_module.MODE_META_INFORMED

# 每次 LLM 查询要求给出的配置数（论文原文：恰好 10 个）
_llm_cash_module.N_CONFIGS_PER_QUERY = 10

# 路径可用环境变量覆盖；数据库及原始数据均只读。
_PROJECT_DIR = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
HISTORY_KB_PATH = os.environ.get("LLM_CASH_KB_PATH", os.path.join(_PROJECT_DIR, "DATA", "Storage", "cash_kb.db"))
HISTORY_DATASET_DIR = os.environ.get("LLM_CASH_DATASET_DIR", os.path.join(_PROJECT_DIR, "DATA", "SourceDatasets"))


def main():
    csv_path, target_col, drop_cols, metric = CSV_FILES[DATASET]

    cfg = ExperimentConfig(
        dataset=DATASET,
        fold_index=FOLD_INDEX,
        max_iterations=MAX_ITERATIONS,
        metric=metric,
        random_state=RANDOM_SEED,
        hpo_method=HPO_METHOD,
        csv_path=csv_path,
        csv_target_col=target_col,
        csv_drop_cols=drop_cols,
        config_file_name=f"llm_cash_{DATASET}",
    )

    log.info("=" * 60)
    log.info("LLM-CASH Baseline: %s | %d iterations | %s",
             DATASET, MAX_ITERATIONS, metric)
    log.info("=" * 60)
    log.info("mode=%s | n_configs_per_query=%d | model=%s | base=%s | key=%s",
             _llm_cash_module.DEFAULT_MODE,
             _llm_cash_module.N_CONFIGS_PER_QUERY,
             _llm_cash_module.LLM_MODEL_NAME,
             _llm_cash_module.LLM_BASE_URL or "(SDK default)",
             "已设置" if (_llm_cash_module.LLM_API_KEY
                          or os.environ.get("LLM_CASH_API_KEY")
                          or os.environ.get("OPENAI_API_KEY")) else "**缺失**")
    log.info("=" * 60)

    out = run_experiment(cfg, output_dir=os.path.join(_RESULTS_DIR, "outputs"),
                         llm_cash_options={
        "history_kb_path": HISTORY_KB_PATH,
        "history_dataset_dir": HISTORY_DATASET_DIR,
        "retrieval_k": 3,
        "history_max_configs_per_task": 10,  # 每任务按 CQ 降序去重选取，不足时不补造
        "require_llm_candidates": True,
    })
    log.info("Results: %s", out)


if __name__ == "__main__":
    main()
