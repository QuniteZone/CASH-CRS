"""
在同一个数据集上运行全部 5 种基线方法（RS、BO、HB、AC、AMG）进行对比。

修改下方 CONFIG 区域来切换数据集或调整参数。
然后执行: cd Methods && python _shared/tools/run_all_baselines.py
"""

import sys
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_DIR = os.path.dirname(_SCRIPT_DIR)
_BASELINES_DIR = os.path.dirname(_SHARED_DIR)
_DATA_DIR = os.path.join(_BASELINES_DIR, "_data")
_RESULTS_DIR = os.path.join(_BASELINES_DIR, "_results")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.types import ExperimentConfig
from baselines.evaluation import run_experiment
from baselines.core.utils import get_logger, add_log_file

log = get_logger()
add_log_file(os.path.join(_RESULTS_DIR, "logs", "all"), prefix="all")

# ──────────────────────── 配置区域 ────────────────────────
# 可选数据集: iris, wine, diabetes, california_housing
DATASET = "iris"

CSV_FILES = {
    "iris":               (os.path.join(_DATA_DIR, "iris.csv"),               "target", ["species"], "accuracy"),
    "wine":               (os.path.join(_DATA_DIR, "wine.csv"),               "target", ["class"],   "accuracy"),
    "diabetes":           (os.path.join(_DATA_DIR, "diabetes.csv"),           "target", None,        "mse"),
    "california_housing": (os.path.join(_DATA_DIR, "california_housing.csv"), "target", None,        "mse"),
}

MAX_ITERATIONS = 100  # 最大迭代次数
RANDOM_SEED = 42     # 随机种子
FOLD_INDEX = 0       # 折索引

# ── AMG (LLM) 配置（凭据读取 AMG_API_KEY 或 OPENAI_API_KEY）──
LLM_API_KEY = os.environ.get("AMG_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
LLM_BASE_URL = "https://api.openai-proxy.org/v1"
LLM_MODEL_NAME = "gpt-4o-mini"
LLM_TEMPERATURE = 0.8
# ─────────────────────────────────────────────────────────


def main():
    csv_path, target_col, drop_cols, metric = CSV_FILES[DATASET]

    methods = ["RS", "BO", "AC", "AMG"]
    results = {}

    for method in methods:
        # AMG 需要注入 LLM 配置
        if method == "AMG":
            import baselines.hpo.amg as _amg
            _amg.LLM_API_KEY = LLM_API_KEY
            _amg.LLM_BASE_URL = LLM_BASE_URL
            _amg.LLM_MODEL_NAME = LLM_MODEL_NAME
            _amg.LLM_TEMPERATURE = LLM_TEMPERATURE

        cfg = ExperimentConfig(
            dataset=DATASET,
            fold_index=FOLD_INDEX,
            max_iterations=MAX_ITERATIONS,
            metric=metric,
            random_state=RANDOM_SEED,
            hpo_method=method,
            csv_path=csv_path,
            csv_target_col=target_col,
            csv_drop_cols=drop_cols,
            config_file_name=f"{method.lower()}_{DATASET}", # 自定义配置文件名
        )

        log.info("\n" + "=" * 60)
        log.info("Running %s | %s | %d iters", method, DATASET, MAX_ITERATIONS)
        log.info("=" * 60)

        out = run_experiment(cfg, output_dir=os.path.join(_RESULTS_DIR, "outputs"))
        results[method] = out
        log.info("%s done -> %s", method, out)

    log.info("\n" + "=" * 60)
    log.info("All baselines completed!")
    for method, path in results.items():
        log.info("  %s -> %s", method, path)


if __name__ == "__main__":
    main()
