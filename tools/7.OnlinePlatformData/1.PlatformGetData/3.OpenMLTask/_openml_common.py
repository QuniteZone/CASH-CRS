"""
_openml_common.py — OpenML 数据获取管线共享工具模块

【功能概述】
本模块是 OpenML → CASH 数据获取管线的共享工具层，为 a_discover_openml.py ~
e_view_statistics.py 提供公共依赖。所有日志配置、路径定义、OpenML API 辅助函数、
指标映射等均在此处定义一次，各脚本通过 import 使用。

【核心功能】
1. 日志配置 — 统一使用带时间戳的 print（替换 builtins.print），同时提供 log 别名
2. 路径配置 — PROJECT_ROOT、OUTPUT_DIR、DATASETS_DIR 等路径集中定义，自动创建
3. OpenML API 辅助 — 带指数退避重试的 API 调用包装
4. 指标配置 — 分类/回归指标列表、任务类型映射

【使用方式】
各脚本通过 from _openml_common import * 导入即可使用。

【后台运行】
nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python a_discover_openml.py > logs_a.log 2>&1 &

# --- 查看进度 ---
tail -f logs_a.log
"""

import json
import os
import sys
import time
import random
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import openml
import pandas as pd
import numpy as np

# ===================================================================
# 日志配置 — 替换 builtins.print 为带时间戳版本
# ===================================================================
import builtins as _builtins
_original_print = _builtins.print

# 日志文件路径（由 setup_log_file 设置）
_LOG_FILE = None

def _timestamped_print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _original_print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}]', *args, **kwargs)
    if _LOG_FILE is not None:
        try:
            with open(_LOG_FILE, 'a', encoding='utf-8') as _f:
                _msg = ' '.join(str(a) for a in args)
                _f.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {_msg}\n')
        except Exception:
            pass

_builtins.print = _timestamped_print
log = _timestamped_print


def setup_log_file(script_name: str):
    """设置日志文件输出，所有 print/log 输出将同时写入文件

    Args:
        script_name: 脚本名称（不含 .py），用于日志文件名
    """
    global _LOG_FILE
    _LOG_FILE = os.path.join(LOG_DIR, f"{script_name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    _original_print(f"[日志文件] {_LOG_FILE}")
    return _LOG_FILE

# ===================================================================
# 路径配置 — 分离最终输出与中间产物
# ===================================================================
# 当前文件所在目录: .../3.OpenMLTask
_THIS_DIR = os.path.abspath(os.path.dirname(__file__))

# 项目根目录（向上到 PythonProjects/2.CASH问题研究工作）
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "../../../../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 输出根目录
OUTPUT_DIR = os.path.join(_THIS_DIR, "cash_openml_data")

# === ✅ 最终输出（保留） ===
SOURCEDATASETS_DIR = os.path.join(OUTPUT_DIR, "SourceDatasets")  # 数据集 CSV

# === 🔄 中间产物（可随时删除） ===
TEMP_DIR = os.path.join(OUTPUT_DIR, "temp")
RUNS_CACHE_DIR   = os.path.join(TEMP_DIR, "runs_cache")
DATASETS_DIR     = os.path.join(TEMP_DIR, "datasets")
SETUPS_CACHE_DIR = os.path.join(TEMP_DIR, "setups_cache")
PIPELINE_OUTPUT_DIR = os.path.join(TEMP_DIR, "pipeline_output")

# === 📋 日志 ===
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

for d in [OUTPUT_DIR, SOURCEDATASETS_DIR, TEMP_DIR,
          RUNS_CACHE_DIR, DATASETS_DIR, SETUPS_CACHE_DIR,
          PIPELINE_OUTPUT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ===================================================================
# OpenML 配置
# ===================================================================
# 修复 server URL（默认是 /api/v1/xml，用 /api/v1 更通用）
openml.config.server = "https://www.openml.org/api/v1"

# 给 openml 的 HTTP 请求添加 60s 超时，防止 API 调用永久挂起
import requests as _requests
_original_get = _requests.Session.get
def _timed_session_get(self, url, **kwargs):
    kwargs.setdefault('timeout', 60)
    return _original_get(self, url, **kwargs)
_requests.Session.get = _timed_session_get

_original_post = _requests.Session.post
def _timed_session_post(self, url, **kwargs):
    kwargs.setdefault('timeout', 60)
    return _original_post(self, url, **kwargs)
_requests.Session.post = _timed_session_post

openml.config.connection_n_retries = 3  # 减少重试次数

# ===================================================================
# 指标配置
# ===================================================================
# 分类任务常用指标（按优先级排列）
CLASSIFICATION_METRICS = [
    "predictive_accuracy",
    "area_under_roc_curve",
    "f_measure",
    "log_loss",
    "matthews_correlation_coefficient",
    "balanced_accuracy",
    "precision",
    "recall",
    "kappa",
]

# 回归任务常用指标
REGRESSION_METRICS = [
    "r2",
    "mean_absolute_error",
    "root_mean_squared_error",
    "mean_squared_error",
    "spearman_rho",
]

# 指标 → 任务类型映射
METRIC_TASK_TYPE = {}
for m in CLASSIFICATION_METRICS:
    METRIC_TASK_TYPE[m] = "classification"
for m in REGRESSION_METRICS:
    METRIC_TASK_TYPE[m] = "regression"
# 部分指标在两个任务类型中都可能用到
for m in ["f_measure", "precision", "recall", "area_under_roc_curve"]:
    METRIC_TASK_TYPE[m] = "classification"  # primarily classification

# 指标极性: True = 越小越好, False = 越大越好
METRIC_LOWER_BETTER = {
    "log_loss": True,
    "mean_absolute_error": True,
    "root_mean_squared_error": True,
    "mean_squared_error": True,
    "predictive_accuracy": False,
    "area_under_roc_curve": False,
    "f_measure": False,
    "matthews_correlation_coefficient": False,
    "balanced_accuracy": False,
    "precision": False,
    "recall": False,
    "kappa": False,
    "r2": False,
    "spearman_rho": False,
}

# ===================================================================
# 目标算法配置
# ===================================================================
# 目标算法关键词 — 用于在 flow 搜索中匹配传统 ML 算法
# 覆盖 sklearn / xgboost / lightgbm / catboost / weka 主流传统 ML 算法
TARGET_ALGORITHM_KEYWORDS = [
    # ========== Tree-based Ensemble ==========
    "RandomForest", "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTrees", "ExtraTreesClassifier", "ExtraTreesRegressor",
    "GradientBoosting", "GradientBoostingClassifier", "GradientBoostingRegressor",
    "HistGradientBoosting", "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
    "AdaBoost", "AdaBoostClassifier", "AdaBoostRegressor",
    "Bagging", "BaggingClassifier", "BaggingRegressor",
    "Stacking", "StackingClassifier", "StackingRegressor",
    "Voting", "VotingClassifier", "VotingRegressor",
    # ========== XGBoost ==========
    "XGBoost", "XGBClassifier", "XGBRegressor",
    # ========== LightGBM ==========
    "LightGBM", "LGBM", "LGBMClassifier", "LGBMRegressor",
    # ========== CatBoost ==========
    "CatBoost", "CatBoostClassifier", "CatBoostRegressor",
    # ========== SVM / SVR ==========
    "SVC", "SVM", "SVR", "LinearSVC", "LinearSVR",
    "NuSVC", "NuSVR", "OneClassSVM",
    # ========== Linear Models ==========
    "LogisticRegression", "LogisticRegressionCV",
    "LinearRegression", "Ridge", "RidgeClassifier", "RidgeCV",
    "Lasso", "LassoCV", "LassoLars",
    "ElasticNet", "ElasticNetCV",
    "BayesianRidge", "ARDRegression",
    "HuberRegressor", "RANSACRegressor", "TheilSenRegressor",
    "PoissonRegressor", "GammaRegressor", "TweedieRegressor",
    "SGDClassifier", "SGDRegressor",
    "PassiveAggressive", "PassiveAggressiveClassifier", "PassiveAggressiveRegressor",
    "Perceptron",
    # ========== KNN ==========
    "KNeighbors", "KNeighborsClassifier", "KNeighborsRegressor",
    "RadiusNeighbors", "NearestCentroid",
    # ========== Naive Bayes ==========
    "BernoulliNB", "GaussianNB", "MultinomialNB",
    "ComplementNB", "CategoricalNB",
    # ========== Decision Tree ==========
    "DecisionTree", "DecisionTreeClassifier", "DecisionTreeRegressor",
    # ========== MLP Neural Network ==========
    "MLPClassifier", "MLPRegressor",
    # ========== Discriminant Analysis ==========
    "QuadraticDiscriminantAnalysis",
    "LinearDiscriminantAnalysis",
    # ========== Other Common Classifiers/Regressors ==========
    "LabelPropagation", "LabelSpreading",
    "CalibratedClassifierCV",
    "OrthogonalMatchingPursuit",
    "GaussianProcessClassifier", "GaussianProcessRegressor",
    # ========== Weka variants (common in OpenML) ==========
    "AdaBoostM1", "ADTree", "BFTree", "DecisionStump",
    "J48", "JRip", "LMT", "LWL", "LogitBoost",
    "MultilayerPerceptron", "OneR", "PART", "REPTree",
    "RandomCommittee", "RotationForest",
    "CostSensitiveClassifier", "FilteredClassifier",
    "AttributeSelectedClassifier", "MultiBoostAB",
    "IterativeClassifierOptimizer", "MultiSearch",
    "RandomizableFilteredClassifier",
    "CVParameterSelection",
    # ========== R-based (common in OpenML) ==========
    "randomForest", "randomForestSRC",
    "xgboost", "ksvm",
]

# ===================================================================
# 指标优先级配置（数字越小越优先）
# 用于 (dataset, algorithm) 只保留单一最高优先级指标
# ===================================================================
# 用户指标名 → (OpenML指标名, 优先级)
METRIC_PRIORITY = {
    # 分类指标
    "f_measure":                1,
    "balanced_accuracy":        2,
    "predictive_accuracy":      3,
    "precision":                4,
    "recall":                   5,
    "area_under_roc_curve":     6,
    "log_loss":                20,
    # 回归指标
    "root_mean_squared_error": 31,
    "mean_squared_error":      32,
    "mean_absolute_error":     33,
    "r2":                      40,
}


def select_best_metric_per_pair(records: list) -> list:
    """从CASH记录中，每个 (dataset, algorithm) 只保留优先级最高的指标

    例如同一 (dataset, algorithm) 同时有 predictive_accuracy 和 f_measure 的记录，
    只保留 f_measure（优先级1）的记录，丢弃其他指标。

    Args:
        records: CASH 格式记录列表

    Returns:
        过滤后的记录列表
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for r in records:
        key = (r['dataset_id'], r['algorithm'])
        groups[key].append(r)

    selected = []
    dropped = 0
    for key, group in groups.items():
        best_priority = 999
        best_metric_name = None
        for r in group:
            metric = r.get('metric', '')
            priority = METRIC_PRIORITY.get(metric, 999)
            if priority < best_priority:
                best_priority = priority
                best_metric_name = metric

        # 保留最优指标的所有记录（可能有多组超参配置）
        for r in group:
            if r.get('metric') == best_metric_name:
                selected.append(r)
            else:
                dropped += 1

    if dropped > 0:
        log(f"  [指标过滤] 丢弃 {dropped} 条低优先级指标记录, 保留 {len(selected)} 条")
    return selected


# ===================================================================
# API 辅助函数
# ===================================================================
def retry_api_call(func: Callable, max_retries: int = 3, base_delay: float = 2.0,
                   **kwargs) -> Any:
    """带指数退避 + 随机抖动的 API 调用包装

    Args:
        func: 要调用的 API 函数
        max_retries: 最大重试次数
        base_delay: 初始延迟（秒），每次重试翻倍
        **kwargs: 传递给 func 的参数

    Returns:
        API 返回值，全部重试失败后返回 None
    """
    for attempt in range(max_retries):
        try:
            return func(**kwargs)
        except openml.exceptions.OpenMLServerError as e:
            if "504" in str(e) or "502" in str(e) or "503" in str(e):
                # 网关超时 — 增加延迟
                delay = base_delay * (3 ** attempt) + random.uniform(0, 1)
            elif "429" in str(e):
                # 限流 — 大幅增加延迟
                delay = base_delay * (5 ** attempt) + random.uniform(0, 2)
            else:
                delay = base_delay * (2 ** attempt)

            if attempt < max_retries - 1:
                log(f"  [API重试 {attempt+1}/{max_retries}] {e.__class__.__name__}: {str(e)[:80]} — 等待 {delay:.1f}s 后重试")
                time.sleep(delay)
            else:
                log(f"  [API失败] 已重试 {max_retries} 次仍失败: {e}")
                return None
        except Exception as e:
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                log(f"  [异常重试 {attempt+1}/{max_retries}] {e.__class__.__name__}: {str(e)[:80]} — 等待 {delay:.1f}s 后重试")
                time.sleep(delay)
            else:
                log(f"  [异常失败] 已重试 {max_retries} 次仍失败: {e}")
                return None
    return None


def paginated_fetch(fetch_func: Callable, page_size: int = 1000, max_pages: int = None,
                    delay: float = 0.2, **fixed_kwargs) -> pd.DataFrame:
    """通用的分页获取函数

    Args:
        fetch_func: API 调用函数，接收 size 和 offset 参数
        page_size: 每页大小
        max_pages: 最大页数（None = 不限）
        delay: 每页之间的延迟（秒）
        **fixed_kwargs: 传递给 fetch_func 的固定参数

    Returns:
        合并后的 DataFrame
    """
    all_data = []
    offset = 0
    page = 0

    while max_pages is None or page < max_pages:
        result = retry_api_call(
            fetch_func,
            size=page_size,
            offset=offset,
            **fixed_kwargs
        )

        if result is None:
            log(f"    [分页失败] offset={offset}, 跳过该页")
            offset += page_size
            page += 1
            continue

        if isinstance(result, pd.DataFrame):
            if result.empty:
                break
            all_data.append(result)
            n = len(result)
        elif isinstance(result, dict):
            if not result:
                break
            all_data.append(pd.DataFrame.from_dict(result, orient='index'))
            n = len(result)
        else:
            break

        offset += n
        page += 1

        if n < page_size:
            break

        time.sleep(delay)

    if not all_data:
        return pd.DataFrame()

    return pd.concat(all_data, ignore_index=True)


def save_json_atomic(data: Any, filepath: str, **kwargs):
    """原子写入 JSON 文件（先写临时文件再重命名）"""
    tmp_path = filepath + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, **kwargs)
    os.replace(tmp_path, filepath)


def load_json_if_exists(filepath: str) -> Optional[Any]:
    """如果文件存在则加载 JSON"""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def parallel_map(worker_func: Callable, items: List, max_workers: int = 4,
                 desc: str = "") -> List[Tuple[Any, Any]]:
    """并行执行并返回 (item, result) 列表

    Args:
        worker_func: 接受单个 item 并返回结果的函数
        items: 待处理列表
        max_workers: 并行数
        desc: 描述（用于日志）

    Returns:
        [(item, result)] 列表，失败时 result 为 None
    """
    results = []
    total = len(items)
    completed = 0

    log(f"  [并行] {desc}: {total} 项, {max_workers} workers")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(worker_func, item): item for item in items}

        for future in as_completed(future_map):
            item = future_map[future]
            completed += 1
            try:
                result = future.result()
                results.append((item, result))
            except Exception as e:
                log(f"    [并行失败] {str(item)[:60]}: {e}")
                results.append((item, None))

            if completed % max(1, total // 10) == 0 or completed == total:
                log(f"    [进度] {desc}: {completed}/{total} ({100*completed//total}%)")

    log(f"  [并行完成] {desc}: {completed}/{total}")
    return results


def get_metric_direction(metric: str) -> str:
    """获取指标优化方向: 'maximize' 或 'minimize'"""
    if METRIC_LOWER_BETTER.get(metric, False):
        return "minimize"
    return "maximize"


def normalize_performance(value: float, metric: str) -> float:
    """将指标值归一化为"越大越好"方向

    对于越小越好的指标（如 log_loss, MAE, RMSE），取负值
    对于越大越好的指标（如 accuracy, AUC, F1, R2），保持原值
    """
    if METRIC_LOWER_BETTER.get(metric, False):
        return -value
    return value
