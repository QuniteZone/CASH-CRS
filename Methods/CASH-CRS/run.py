"""
在 CSV 数据集上运行 CASH-CRS 检索推荐方法。

修改下方配置区域，然后执行：
    cd Methods && python CASH-CRS/run.py

默认读取项目 Config/default.yaml 中的知识库、元特征缓存和检索设置。
默认 meta_feature_source="auto"：优先读取归一化元特征缓存，缓存缺失时
通过 MetaFeatures.extractor 实时抽取，并用 Normalization_Stats_iqr.json
映射到知识库尺度。缓存条目是全数据集元特征，不代表严格的训练集隔离；
实时抽取则优先使用训练集划分。
推荐配置由共享 core/evaluation 进行验证集评估，选优后只评估一次测试集。
推荐队列耗尽时提前停止，不用随机配置补足预算。
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BASELINES_DIR = os.path.dirname(_SCRIPT_DIR)
_PROJECT_DIR = os.path.dirname(_BASELINES_DIR)
_SHARED_DIR = os.path.join(_BASELINES_DIR, "_shared")
_DATA_DIR = os.path.join(_BASELINES_DIR, "_data")
_RESULTS_DIR = os.path.join(_BASELINES_DIR, "_results")
sys.path.insert(0, _SHARED_DIR)

from baselines.core.types import ExperimentConfig
from baselines.evaluation import run_experiment
from baselines.core.utils import get_logger, add_log_file

log = get_logger()

# ──────────────────────── 配置区域 ────────────────────────
# 默认使用元特征缓存中确实存在的 iris_61（DATA/SourceDatasets/iris_61.csv）。
# wine / diabetes / california_housing 在 Meta_Features_Norm_Cache 中没有同名
# 条目，auto 模式下会回退到实时抽取；如需强制走缓存可设 meta_feature_source="cache"。
DATASET = "iris_61"

# 其他本地示例需提供对应的元特征缓存或 target_features 后再运行。
CSV_FILES = {
    "iris_61": (os.path.join(_PROJECT_DIR, "DATA", "SourceDatasets", "iris_61.csv"), "class", None, "accuracy", "classification"),
    "iris": (os.path.join(_DATA_DIR, "iris.csv"), "target", ["species"], "accuracy", "classification"),
    "wine": (os.path.join(_DATA_DIR, "wine.csv"), "target", ["class"], "accuracy", "classification"),
    "diabetes": (os.path.join(_DATA_DIR, "diabetes.csv"), "target", None, "mse", "regression"),
    "california_housing": (os.path.join(_DATA_DIR, "california_housing.csv"), "target", None, "mse", "regression"),
}

HPO_METHOD = "CASH-CRS"
MAX_ITERATIONS = 25
RANDOM_SEED = 42
FOLD_INDEX = 0
OUTPUT_DIR = os.path.join(_RESULTS_DIR, "outputs")

# None 表示使用 YAML 配置；相对路径以项目根目录为基准。
# index_path=False 可禁用索引缓存；pickle 索引只能使用可信的本地文件。
CASH_CRS_OPTIONS = {
    "config_path": "Config/default.yaml",
    "kb_path": None,
    "index_path": None,
    "meta_cache_path": None,
    # auto: 先查归一化缓存，缺失时实时抽取；cache: 只读缓存；extract: 强制实时抽取。
    "meta_feature_source": "auto",
    "normalization_stats_path": None,
    "top_k_sim": None,
    "top_k_config": None,
    "n_push": None,
    "leave_one_out": None,
    "weights": None,
    # 可传入与知识库尺度一致的元特征字典，绕过缓存读取。
    "target_features": None,
}
# ─────────────────────────────────────────────────────────


def main():
    add_log_file(os.path.join(_RESULTS_DIR, "logs", "cash_crs"), prefix="cash_crs")
    csv_path, target_col, drop_cols, metric, task_type = CSV_FILES[DATASET]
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
        task_type=task_type,
        config_file_name=f"cash_crs_{DATASET}",
    )

    log.info("=" * 60)
    log.info("CASH-CRS: %s | budget=%d | %s", DATASET, MAX_ITERATIONS, metric)
    log.info("=" * 60)
    out = run_experiment(cfg, output_dir=OUTPUT_DIR, cash_crs_options=CASH_CRS_OPTIONS)
    log.info("Validation history: %s", out)
    log.info("Recommendation audit: %s", out.removesuffix(".csv.gz") + ".recommendation.json")
    # 只有存在成功的验证配置时，runner 才会生成最终测试结果。
    log.info("Final test result (if successful): %s", out.removesuffix(".csv.gz") + ".final.csv.gz")


if __name__ == "__main__":
    main()
