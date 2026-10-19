"""
通用工具函数。

数据集加载、模型训练、性能评估等公共功能。
"""

from __future__ import annotations

import glob
import logging
import os
import re
import time
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import MODEL_POOL, TEMP_DATA
from meta_features import identify_target_column

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
#  数据集加载
# ──────────────────────────────────────────────

def load_dataset_csv(filepath: str) -> pd.DataFrame:
    """加载 CSV 数据集。"""
    return pd.read_csv(filepath)


def get_dataset_name_from_path(filepath: str) -> str:
    """从文件路径中提取数据集名称 (去掉 _数字 后缀和 .csv)。"""
    basename = os.path.basename(filepath)
    name = re.sub(r"_\d+\.csv$", "", basename)
    name = re.sub(r"\.csv$", "", name)
    return name


def list_all_datasets(data_dir: str = TEMP_DATA) -> list[str]:
    """列出所有数据集 CSV 文件的路径。"""
    return sorted(glob.glob(os.path.join(data_dir, "*.csv")))


def get_dataset_name_to_path_map(data_dir: str = TEMP_DATA) -> dict[str, str]:
    """返回 {数据集名称: 文件路径} 映射。"""
    result = {}
    for fp in list_all_datasets(data_dir):
        name = get_dataset_name_from_path(fp)
        result[name] = fp
    return result


# ──────────────────────────────────────────────
#  标签编码
# ──────────────────────────────────────────────

def encode_target(y: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
    """将标签编码为 0..n_classes-1 的整数。"""
    le = LabelEncoder()
    return le.fit_transform(y.values), le


# ──────────────────────────────────────────────
#  模型训练与评估
# ──────────────────────────────────────────────

def train_and_evaluate(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """训练模型并返回评估指标。

    Returns
    -------
    dict with keys: accuracy, roc_auc, fscore
    """
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    # AUC: 对二分类使用 roc_auc, 多分类使用 ovr
    n_classes = len(np.unique(y_train))
    if n_classes == 2:
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
        except Exception:
            auc = 0.5
    else:
        try:
            y_prob = model.predict_proba(X_test)
            auc = roc_auc_score(y_test, y_prob, multi_class="ovr")
        except Exception:
            auc = 0.5

    # Fscore = accuracy × AUC (论文定义)
    fscore = acc * auc

    return {
        "accuracy": acc,
        "roc_auc": auc,
        "fscore": fscore,
        "elapsed_seconds": elapsed,
    }


def train_and_evaluate_with_config(
    model_class,
    params: dict,
    X_train,
    y_train,
    X_test,
    y_test,
    random_state: int = 42,
) -> dict[str, float]:
    """使用给定超参数训练模型并评估。"""
    try:
        model = model_class(**params, random_state=random_state)
        return train_and_evaluate(model, X_train, y_train, X_test, y_test)
    except Exception as e:
        log.warning(f"Model evaluation failed: {e}")
        return {
            "accuracy": 0.0,
            "roc_auc": 0.0,
            "fscore": 0.0,
            "elapsed_seconds": 0.0,
            "error": str(e),
        }


# ──────────────────────────────────────────────
#  数据集有效性检查
# ──────────────────────────────────────────────

def is_classification_dataset(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    max_classes: int = 100,
) -> bool:
    """检查数据集是否为分类任务 (不是回归)。"""
    if target_col is None:
        target_col = identify_target_column(df)
    if target_col not in df.columns:
        return False

    y = df[target_col]
    n_unique = y.nunique()

    # 分类: 唯一值较少 (通常 < 20, 放宽到 100)
    if n_unique <= 1:
        return False  # 只有一个类别，没用
    if n_unique > max_classes:
        return False  # 太多类别，可能是回归

    # 如果标签是 float 且有很多唯一值，可能是回归
    if y.dtype in (float, np.float64, np.float32) and n_unique > 20:
        return False

    return True


# ──────────────────────────────────────────────
#  获取模型类
# ──────────────────────────────────────────────

def get_model_class(model_name: str):
    """根据模型名称返回 scikit-learn 类。

    注意: 此处使用简单的 default 参数初始化。
    子空间中的超参数定义在 baselines.core.search_space 中。
    """
    import sklearn.ensemble
    import sklearn.naive_bayes
    import sklearn.tree
    import sklearn.neighbors
    import sklearn.discriminant_analysis
    import sklearn.svm
    import sklearn.neural_network
    import sklearn.linear_model

    _MODEL_MAP = {
        "adaboost": (sklearn.ensemble.AdaBoostClassifier, {"n_estimators": 50}),
        "bernoulli_nb": (sklearn.naive_bayes.BernoulliNB, {}),
        "decision_tree": (sklearn.tree.DecisionTreeClassifier, {}),
        "extra_trees": (sklearn.ensemble.ExtraTreesClassifier, {}),
        "gaussian_nb": (sklearn.naive_bayes.GaussianNB, {}),
        "k_nearest_neighbors": (sklearn.neighbors.KNeighborsClassifier, {}),
        "lda": (sklearn.discriminant_analysis.LinearDiscriminantAnalysis, {}),
        "liblinear_svc": (sklearn.svm.LinearSVC, {"max_iter": 5000, "dual": "auto"}),
        "libsvm_svc": (sklearn.svm.SVC, {"probability": True, "max_iter": 5000}),
        "mlp": (sklearn.neural_network.MLPClassifier, {"max_iter": 500}),
        "multinomial_nb": (sklearn.naive_bayes.MultinomialNB, {}),
        "qda": (sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis, {}),
        "random_forest": (sklearn.ensemble.RandomForestClassifier, {}),
        "sgd": (sklearn.linear_model.SGDClassifier, {"max_iter": 5000}),
    }

    if model_name not in _MODEL_MAP:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(_MODEL_MAP.keys())}")

    cls, defaults = _MODEL_MAP[model_name]
    return cls, defaults
