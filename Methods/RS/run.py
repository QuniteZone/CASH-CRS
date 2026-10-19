"""
在 CSV 数据集上运行随机搜索（RS）基线。

修改下方 CONFIG 区域来切换数据集或调整参数。
然后执行: cd Methods && python RS/run.py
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
add_log_file(os.path.join(_RESULTS_DIR, "logs", "rs"), prefix="rs")

# ──────────────────────── 配置区域 ────────────────────────
# 可选数据集: iris, wine, diabetes, california_housing
DATASET = "wine"

CSV_FILES = {
    # "iris":               (os.path.join(_DATA_DIR, "iris.csv"),               "target", None,        "accuracy", "classification"),
    "wine":               (os.path.join(_DATA_DIR, "wine.csv"),               "target", ["class"],   "accuracy", "classification"),
    "diabetes":           (os.path.join(_DATA_DIR, "diabetes.csv"),           "target", None,        "mse",     "regression"),
    "california_housing": (os.path.join(_DATA_DIR, "california_housing.csv"), "target", None,        "mse",     "regression"),
}

HPO_METHOD = "RS"  # 随机搜索
MAX_ITERATIONS = 50  # 最大迭代次数
RANDOM_SEED = 42  # 随机种子
FOLD_INDEX = 0  # 折索引
# ─────────────────────────────────────────────────────────


def main():
    csv_path, target_col, drop_cols, metric, task_type = CSV_FILES[DATASET]

    cfg = ExperimentConfig(
        dataset=DATASET,
        fold_index=FOLD_INDEX,
        max_iterations=MAX_ITERATIONS,
        task_type=task_type,
        metric=metric,
        random_state=RANDOM_SEED,
        hpo_method=HPO_METHOD,
        csv_path=csv_path,
        csv_target_col=target_col,
        csv_drop_cols=drop_cols,
        config_file_name=f"rs_{DATASET}",
    )

    log.info("=" * 60)
    log.info("RS Baseline: %s | %d iterations | %s", DATASET, MAX_ITERATIONS, metric)
    log.info("=" * 60)

    out = run_experiment(cfg, output_dir=os.path.join(_RESULTS_DIR, "outputs"))
    log.info("Results: %s", out)


if __name__ == "__main__":
    main()
