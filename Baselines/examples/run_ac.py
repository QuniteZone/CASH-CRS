"""
在 CSV 数据集上运行 AutoCASH（AC）基线。

修改下方 CONFIG 区域来切换数据集或调整参数。
然后执行: cd Baselines && python examples/run_ac.py
"""

import sys
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_SCRIPT_DIR))

from baselines.core.types import ExperimentConfig
from baselines.evaluation import run_experiment
from baselines.core.utils import get_logger, add_log_file

log = get_logger()
add_log_file(os.path.join(_SCRIPT_DIR, "log"), prefix="ac")

# ──────────────────────── 配置区域 ────────────────────────
# 可选数据集: iris, wine, diabetes, california_housing
DATASET = "iris"

CSV_FILES = {
    "iris":               (os.path.join(_SCRIPT_DIR, "iris.csv"),               "target", ["species"], "accuracy"),
    "wine":               (os.path.join(_SCRIPT_DIR, "wine.csv"),               "target", ["class"],   "accuracy"),
    "diabetes":           (os.path.join(_SCRIPT_DIR, "diabetes.csv"),           "target", None,        "mse"),
    "california_housing": (os.path.join(_SCRIPT_DIR, "california_housing.csv"), "target", None,        "mse"),
}

HPO_METHOD = "AC"
MAX_ITERATIONS = 10
RANDOM_SEED = 42
FOLD_INDEX = 0
AC_ASSETS_PATH = None  # Optional: version root or direct version directory.
# ─────────────────────────────────────────────────────────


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
        config_file_name=f"ac_{DATASET}",
        ac_assets_path=AC_ASSETS_PATH,
    )

    log.info("=" * 60)
    log.info("AC Baseline: %s | %d iterations | %s", DATASET, MAX_ITERATIONS, metric)
    log.info("=" * 60)

    out = run_experiment(cfg)
    log.info("Results: %s", out)


if __name__ == "__main__":
    main()
