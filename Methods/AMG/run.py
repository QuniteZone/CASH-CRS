"""
在 CSV 数据集上运行 AutoMHS-GPT（AMG）基线。

AMG 会实时调用 LLM 推荐算法和超参数，需先配置 API key。

修改下方 CONFIG 区域来切换数据集或调整参数。
然后执行: cd Methods && python AMG/run.py
"""

import sys
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BASELINES_DIR = os.path.dirname(_SCRIPT_DIR)
_SHARED_DIR = os.path.join(_BASELINES_DIR, "_shared")
_DATA_DIR = os.path.join(_BASELINES_DIR, "_data")
_RESULTS_DIR = os.path.join(_BASELINES_DIR, "_results")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.types import ExperimentConfig
from baselines.evaluation import run_experiment
from baselines.core.utils import get_logger, add_log_file

log = get_logger()
add_log_file(os.path.join(_RESULTS_DIR, "logs", "amg"), prefix="amg")

# ──────────────────────── 配置区域 ────────────────────────
# 可选数据集: iris, wine, diabetes, california_housing
DATASET = "wine"

CSV_FILES = {
    # "iris":               (os.path.join(_DATA_DIR, "iris.csv"),               None, ["species"], "accuracy"),
    "wine":               (os.path.join(_DATA_DIR, "wine.csv"),               "target", ["class"],   "accuracy"),
    "diabetes":           (os.path.join(_DATA_DIR, "diabetes.csv"),           "target", None,        "mse"),
    "california_housing": (os.path.join(_DATA_DIR, "california_housing.csv"), "target", None,        "mse"),
}

HPO_METHOD = "AMG"
MAX_ITERATIONS = 25
RANDOM_SEED = 42
FOLD_INDEX = 0
# ─────────────────────────────────────────────────────────

# ── LLM 配置（凭据读取 AMG_API_KEY 或 DEEPSEEK_API_KEY）──
from baselines.hpo import amg as _amg_module
_amg_module.LLM_API_KEY = (
    os.environ.get("AMG_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""
)
_amg_module.LLM_BASE_URL = "https://api.deepseek.com"
_amg_module.LLM_MODEL_NAME = "deepseek-flash"
_amg_module.LLM_TEMPERATURE = 0.8  # 越高越随机（0.0-1.0）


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
        config_file_name=f"amg_{DATASET}",
    )

    log.info("=" * 60)
    log.info("AMG Baseline: %s | %d iterations | %s", DATASET, MAX_ITERATIONS, metric)
    log.info("=" * 60)
    log.info("LLM: %s | Base: %s", _amg_module.LLM_MODEL_NAME, _amg_module.LLM_BASE_URL)
    log.info("=" * 60)

    out = run_experiment(cfg, output_dir=os.path.join(_RESULTS_DIR, "outputs"))
    log.info("Results: %s", out)


if __name__ == "__main__":
    main()
