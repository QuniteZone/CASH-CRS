"""
在 CSV 数据集上运行 AutoCASH（AC）基线。

修改下方 CONFIG 区域来切换数据集或调整参数。
然后执行: cd Methods && python AC/run.py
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
add_log_file(os.path.join(_RESULTS_DIR, "logs", "ac"), prefix="ac")

# ──────────────────────── 配置区域 ────────────────────────
# AC 仅支持分类。当前资产（assets_cash_kb）未排除任何数据集，
# iris 已在训练集中，因此这里的 iris 结果只是冒烟测试，不能当作留出评估分数。
DATASET = "iris"

CSV_FILES = {
    "iris":               (os.path.join(_DATA_DIR, "iris.csv"),               "target", ["species"], "accuracy"),
    "wine":               (os.path.join(_DATA_DIR, "wine.csv"),               "target", ["class"],   "accuracy"),
}

HPO_METHOD = "AC"
MAX_ITERATIONS = 10
RANDOM_SEED = 42
FOLD_INDEX = 0
AC_ASSETS_PATH = os.path.join(_SCRIPT_DIR, "assets_cash_kb")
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
        allow_target_overlap=True,  # iris 已进入当前资产训练集，仅作冒烟测试
    )

    log.info("=" * 60)
    log.info("AC Baseline: %s | %d iterations | %s", DATASET, MAX_ITERATIONS, metric)
    log.info("=" * 60)

    out = run_experiment(cfg, output_dir=os.path.join(_RESULTS_DIR, "outputs"))
    log.info("Results: %s", out)


if __name__ == "__main__":
    main()
