#!/usr/bin/env python3
"""
Offline Phase 1: 构建元数据库 — 采样随机 HP 配置并评估。

读取 temp_data/ 中的数据集，对每个 (dataset, model) 对采样 K 个
随机 HP 配置进行评估，构建 meta_full.json 供 MetaPredictor 预训练。

用法 (conda):
  conda run -p /home/qinguozhong/acmis_qgz/python_env/TS_CASH \
    python3 phase1/build_meta_database.py --max-datasets 20 --samples-per-pair 50

输出:
  - meta_full.json:      [[dataset_id, solution_id, auc, logloss], ...]
  - dataset_id_map.json: {dataset_name → dataset_id}
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import signal
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss as sk_log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ── 路径 ──
_A_CTR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))   # aCTR/
_AC_PARENT = os.path.abspath(os.path.join(_A_CTR, ".."))                   # hpo/
_BASE_DIR = os.path.abspath(os.path.join(_AC_PARENT, "..", ".."))          # Baselines/
for p in [_BASE_DIR, _AC_PARENT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import warnings
warnings.filterwarnings("ignore")

from baselines.core.data import detect_task_type
from baselines.core.models import build_model_from_config, get_model_names_for_task
from baselines.core.trainer import preprocess_for_model
from baselines.core.search_space import _SUBSPACE_BUILDERS

from aCTR.config import TEMP_DATA, META_DATA_PATH, SAMPLES_PER_PAIR
from aCTR.discrete_search_space import (
    DISCRETE_SPACE,
    DISCRETE_SPACE,
    config_to_solution_id,
)

log = logging.getLogger("build_meta_database")
log.setLevel(logging.INFO)
if not log.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(ch)

# ── 配置 ──
N_WORKERS = 16
_MODEL_TIMEOUT = 1800  # 30 分钟
_MAX_FEATURES = 2000
_N_TARGET = 10000  # 大数据集行采样

# 用于分类的模型 (与 DISCRETE_SPACE 对齐)
CLASSIFICATION_MODELS = sorted([
    m for m in DISCRETE_SPACE.keys()
    if m in get_model_names_for_task("classification")
])
log.info("Classification models available: %d", len(CLASSIFICATION_MODELS))


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Model evaluation timed out")


def _safe_predict_proba(model, X: np.ndarray) -> Optional[np.ndarray]:
    """安全获取概率预测。"""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(X)
            if scores.ndim == 1:
                proba = 1.0 / (1.0 + np.exp(-scores))
                return np.column_stack((1.0 - proba, proba))
            else:
                exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
                return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        except Exception:
            pass
    return None


def _evaluate_config(
    model_name: str,
    hp_dict: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    n_features: int,
    seed: int,
) -> dict[str, float]:
    """评估单个 HP 配置并返回指标。"""
    params = dict(hp_dict)
    X_tr, X_te, params, y_tr, y_te = preprocess_for_model(
        model_name, X_train, X_test, params, y_train, y_test,
        task_type="classification",
    )

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(_MODEL_TIMEOUT)
    try:
        model = build_model_from_config(
            model_name, params, seed,
            task_type="classification",
            n_features=n_features,
            n_classes=n_classes,
        )

        if n_classes > 10:
            le_inner = LabelEncoder()
            _y_train = le_inner.fit_transform(y_tr)
        else:
            _y_train = y_tr
            le_inner = None

        start = time.time()
        model.fit(X_tr, _y_train)
        elapsed = time.time() - start

        y_pred = model.predict(X_te)
        y_proba = _safe_predict_proba(model, X_te)

        # 多分类还原
        if n_classes > 10 and le_inner is not None:
            y_pred = le_inner.inverse_transform(y_pred)

        acc = accuracy_score(y_te, y_pred)

        auc_val = 0.0
        logloss_val = 0.0
        if y_proba is not None:
            try:
                if n_classes == 2:
                    auc_val = roc_auc_score(
                        y_te, y_proba[:, 1] if y_proba.ndim == 2 else y_proba,
                    )
                else:
                    auc_val = roc_auc_score(
                        y_te, y_proba, multi_class="ovr", average="macro",
                    )
                logloss_val = sk_log_loss(y_te, y_proba)
            except Exception:
                pass

        if n_classes > 10:
            auc_val = acc

        return {
            "accuracy": acc,
            "roc_auc": auc_val,
            "log_loss": logloss_val,
            "elapsed_seconds": elapsed,
        }

    except _TimeoutError:
        raise
    except Exception as e:
        log.warning("  %s eval failed: %s", model_name, e)
        return {"accuracy": 0.0, "roc_auc": 0.0, "log_loss": 0.0, "elapsed_seconds": 0.0}
    finally:
        signal.alarm(0)


def _evaluate_model_on_dataset(
    model_name: str,
    ds_id: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    n_features: int,
    n_train: int,
    random_state: int,
    samples_per_pair: int,
    ds_name: str,
) -> list[list]:
    """对 (dataset, model) 对采样 K 个配置并评估。

    Returns: list of [dataset_id, solution_id, auc, logloss]
    """
    results: list[list] = []

    # 大数据集行采样
    _X_train, _y_train = X_train, y_train
    if n_train > _N_TARGET:
        try:
            _X_train, _, _y_train, _ = train_test_split(
                X_train, y_train, train_size=_N_TARGET,
                random_state=random_state,
                stratify=y_train if n_classes <= 10 else None,
            )
        except ValueError:
            _X_train, _, _y_train, _ = train_test_split(
                X_train, y_train, train_size=_N_TARGET,
                random_state=random_state, stratify=None,
            )

    # 检查模型是否有离散搜索空间
    if model_name not in DISCRETE_SPACE:
        log.warning("  %s: no discrete space defined, skipping", model_name)
        return results

    hp_space = DISCRETE_SPACE[model_name]
    hp_names = list(hp_space.keys())

    rng = random.Random(random_state)

    for k in range(samples_per_pair):
        # 随机采样配置
        hp_dict = {name: rng.choice(hp_space[name]) for name in hp_names}
        solution_id = config_to_solution_id(model_name, hp_dict)
        if solution_id is None:
            log.warning(
                "  %s: config %s not in solution index (should not happen), skipping",
                model_name, hp_dict,
            )
            continue

        result = _evaluate_config(
            model_name, hp_dict,
            _X_train, _y_train, X_test, y_test,
            n_classes, n_features, random_state + k,
        )

        auc_val = result["roc_auc"]
        ll_val = min(result["log_loss"], 1.0) if result["log_loss"] > 0 else 1.0

        results.append([ds_id, solution_id, auc_val, ll_val])

        if (k + 1) % 10 == 0:
            log.info(
                "  %s[%s]: sampled %d/%d, auc=%.4f, logloss=%.4f",
                model_name, ds_name, k + 1, samples_per_pair, auc_val, ll_val,
            )

    return results


def build_meta_database(
    data_dir: str = TEMP_DATA,
    output_path: str = META_DATA_PATH,
    samples_per_pair: int = SAMPLES_PER_PAIR,
    max_datasets: Optional[int] = None,
    force: bool = False,
    test_size: float = 0.3,
    random_state: int = 42,
) -> None:
    """构建元数据库。

    流程:
      1. 遍历 data_dir 中的 CSV
      2. 过滤分类数据集
      3. 对每个分类数据集:
         a. 编码 + 拆分
         b. 对每个模型采样 K 个配置并行评估
         c. 记录 [dataset_id, solution_id, auc, logloss]
      4. 保存 meta_full.json

    输出:
      - meta_full.json: [[dataset_id, solution_id, auc, logloss], ...]
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if not force and os.path.exists(output_path):
        with open(output_path, "r") as f:
            existing = json.load(f)
        log.info(
            "%s already exists with %d entries, skipping. Use --force to rebuild.",
            output_path, len(existing),
        )
        return

    # ── 1. 扫描数据集 ──
    all_files = sorted([
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".csv")
    ])
    log.info("Found %d CSV files in %s", len(all_files), data_dir)

    if max_datasets:
        all_files = all_files[:max_datasets]

    # ── 2. 过滤分类数据集 ──
    class_datasets: list[tuple[str, pd.DataFrame, str]] = []
    for fp in all_files:
        try:
            df = pd.read_csv(fp)
            # 识别标签列
            target_col = None
            for name in ("class", "Class", "CLASS", "target", "Target"):
                if name in df.columns:
                    target_col = name
                    break
            if target_col is None:
                target_col = df.columns[-1]

            y = df[target_col]
            task = detect_task_type(y.values)
            if task != "classification":
                log.info("Skipping non-classification: %s", os.path.basename(fp))
                continue

            # 特征数限制
            feature_cols = [c for c in df.columns if c != target_col]
            if len(feature_cols) > _MAX_FEATURES:
                sampled = np.random.choice(feature_cols, _MAX_FEATURES, replace=False)
                df = df[[target_col] + list(sampled)]

            ds_name = os.path.splitext(os.path.basename(fp))[0]
            class_datasets.append((ds_name, df, target_col))

        except Exception as e:
            log.warning("Error loading %s: %s", os.path.basename(fp), e)

    log.info(
        "Classification datasets: %d/%d", len(class_datasets), len(all_files),
    )

    # ── 3. 构建 dataset_id 映射 ──
    dataset_id_map: dict[str, int] = {
        ds_name: idx for idx, (ds_name, _, _) in enumerate(class_datasets)
    }
    dataset_id_map_path = os.path.join(
        os.path.dirname(output_path), "dataset_id_map.json",
    )
    with open(dataset_id_map_path, "w") as f:
        json.dump(dataset_id_map, f, indent=2)
    log.info("Dataset ID map saved: %d datasets", len(dataset_id_map))

    # ── 4. 遍历数据集并行评估 ──
    all_meta: list[list] = []

    for idx, (ds_name, df, target_col) in enumerate(class_datasets):
        ds_id = dataset_id_map[ds_name]
        log.info(
            "[%d/%d] %s (id=%d, %d rows, %d cols)",
            idx + 1, len(class_datasets), ds_name, ds_id,
            len(df), len(df.columns),
        )

        # 准备数据
        y = df[target_col]
        X = df.drop(columns=[target_col])
        X_encoded = pd.get_dummies(X, drop_first=True).fillna(0.0)

        try:
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
        except Exception as e:
            log.warning("  Label encoding failed: %s", e)
            continue

        n_classes = len(le.classes_)
        n_features = X_encoded.shape[1]

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_encoded.values.astype(np.float64),
                y_encoded,
                test_size=test_size,
                random_state=random_state,
                stratify=y_encoded if n_classes <= 10 else None,
            )
        except Exception:
            X_train, X_test, y_train, y_test = train_test_split(
                X_encoded.values.astype(np.float64),
                y_encoded,
                test_size=test_size,
                random_state=random_state,
                stratify=None,
            )

        n_train = len(X_train)

        # 并行评估所有模型
        results = Parallel(n_jobs=N_WORKERS, backend="loky")(
            delayed(_evaluate_model_on_dataset)(
                model_name, ds_id,
                X_train, y_train, X_test, y_test,
                n_classes, n_features, n_train,
                random_state, samples_per_pair, ds_name,
            )
            for model_name in CLASSIFICATION_MODELS
        )

        # 汇总结果
        for model_results in results:
            all_meta.extend(model_results)

        # 中间保存
        log.info("  Total records so far: %d", len(all_meta))
        with open(output_path, "w") as f:
            json.dump(all_meta, f)
        log.info("  Intermediate save to %s", output_path)

    # ── 5. 最终保存 ──
    with open(output_path, "w") as f:
        json.dump(all_meta, f)
    log.info("Done! Total records: %d, saved to %s", len(all_meta), output_path)

    # 统计
    unique_ds = len(set(r[0] for r in all_meta))
    unique_sol = len(set(r[1] for r in all_meta))
    log.info(
        "Meta data: %d (dataset, solution) pairs across %d datasets, %d unique solutions",
        len(all_meta), unique_ds, unique_sol,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build AutoCTR meta-database (offline phase 1)",
    )
    parser.add_argument("--data-dir", default=TEMP_DATA)
    parser.add_argument("--output", default=META_DATA_PATH)
    parser.add_argument("--samples-per-pair", type=int, default=SAMPLES_PER_PAIR)
    parser.add_argument("--max-datasets", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_meta_database(
        data_dir=args.data_dir,
        output_path=args.output,
        samples_per_pair=args.samples_per_pair,
        max_datasets=args.max_datasets,
        force=args.force,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
