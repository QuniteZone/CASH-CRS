"""
公用工具 — 数据加载、预处理、评估
"""

import math
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)

SOURCE_DIR = "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/SourceDatasets"
SEEDS = [42, 7, 15]
TEST_SIZE = 0.2
MAX_ROWS = 10000
MAX_COLS = 300


def load_and_preprocess(dataset_name):
    """加载 CSV + 预处理，返回 (X, y, is_classification)。"""
    csv_path = f"{SOURCE_DIR}/{dataset_name}"
    df = pd.read_csv(csv_path)
    is_classification = df.iloc[:, -1].dtype in ("object", "category", "bool") \
        or df.iloc[:, -1].nunique() < 20

    # 最后一列是 target
    y_raw = df.iloc[:, -1]
    X_df = df.iloc[:, :-1]

    # fill NaN
    for col in X_df.columns:
        if X_df[col].isna().any():
            if pd.api.types.is_numeric_dtype(X_df[col]):
                X_df[col] = X_df[col].fillna(X_df[col].median())
            else:
                X_df[col] = X_df[col].fillna(X_df[col].mode().iloc[0] if not X_df[col].mode().empty else "missing")

    if y_raw.isna().any():
        y_raw = y_raw.fillna(y_raw.mode().iloc[0] if not y_raw.mode().empty else "missing")

    # LabelEncode 非数值列
    le = LabelEncoder()
    for col in X_df.columns:
        if not pd.api.types.is_numeric_dtype(X_df[col]):
            X_df[col] = X_df[col].astype(str)
            X_df[col] = le.fit_transform(X_df[col])

    if not pd.api.types.is_numeric_dtype(y_raw):
        y = le.fit_transform(y_raw.astype(str))
    else:
        y = y_raw.values

    # 行降采样
    if len(X_df) > MAX_ROWS:
        n_classes = len(np.unique(y))
        if is_classification and n_classes >= 2:
            from collections import Counter
            counts = Counter(y)
            if min(counts.values()) >= 2:
                df_temp = X_df.copy()
                df_temp["__target__"] = y
                df_temp, _ = train_test_split(
                    df_temp, train_size=MAX_ROWS,
                    random_state=42, stratify=y,
                )
                X_df = df_temp.drop(columns=["__target__"])
                y = df_temp["__target__"].values
            else:
                idx = np.random.RandomState(42).choice(len(X_df), MAX_ROWS, replace=False)
                X_df = X_df.iloc[idx]
                y = y[idx]
        else:
            idx = np.random.RandomState(42).choice(len(X_df), MAX_ROWS, replace=False)
            X_df = X_df.iloc[idx]
            y = y[idx]

    # PCA 降维
    n_cols = X_df.shape[1]
    if n_cols > MAX_COLS:
        pca = PCA(n_components=MAX_COLS, random_state=42)
        X_pca = pca.fit_transform(X_df)
        var_ratio = pca.explained_variance_ratio_.sum()
        print(f"  PCA: {n_cols} → {MAX_COLS} (保留方差 {var_ratio:.1%})")
        X = X_pca
    else:
        X = X_df.values

    # 确保 float32
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    print(f"  数据: {X.shape[0]} 行 × {X.shape[1]} 列, 分类={is_classification}")
    return X, y, is_classification


def evaluate(model, X, y, is_classification, seeds=None, test_size=0.2):
    """多次 train_test_split 评估，返回 (avg_score, scores_list, errors_list, total_fit_time)。"""
    if seeds is None:
        seeds = SEEDS

    scores = []
    errors = []
    total_time = 0.0

    for seed in seeds:
        try:
            t0 = time.time()
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size,
                random_state=seed,
                stratify=y if is_classification else None,
            )

            import copy
            m = copy.deepcopy(model)
            m.fit(X_train, y_train)
            y_pred = m.predict(X_test)
            total_time += time.time() - t0

            y_pred_arr = np.asarray(y_pred)
            if np.isnan(y_pred_arr).any() or np.isinf(y_pred_arr).any():
                errors.append(f"seed_{seed}: NaN/inf in predictions")
                scores.append(0.0)
                continue

            score = accuracy_score(y_test, y_pred) if is_classification else r2_score(y_test, y_pred)
            score = 0.0 if (math.isnan(score) or math.isinf(score)) else score
            scores.append(round(score, 6))
        except Exception as e:
            scores.append(None)
            errors.append(f"seed_{seed}: {str(e)[:200]}")

    valid = [s for s in scores if s is not None]
    if not valid:
        return 0.0, scores, errors, total_time

    avg = round(sum(valid) / len(valid), 6)
    return avg, scores, errors, total_time
