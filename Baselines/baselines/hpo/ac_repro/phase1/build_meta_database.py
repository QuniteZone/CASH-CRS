#!/usr/bin/env python3
"""
Step 1: 构建元数据库 (Meta-Database) — baselines.core 重构版。

对应论文 Phase 1 (Offline):
  1. 遍历所有数据集
  2. 用 detect_task_type 过滤分类数据集
  3. 对每个数据集，运行 22 个分类算法 (默认参数)
  4. 记录每个算法的 Fscore 并确定最优算法
  5. 输出元数据文件

用法 (前台调试):
  cd /home/qinguozhong/acmis_qgz/PythonProjects/45.TS_CASH/Baselines/baselines/hpo/ac_repro
  python -m phase1.build_meta_database --seed 42 --max-datasets 10

用法 (后台全量并行):
cd /home/qinguozhong/acmis_qgz/PythonProjects/45.TS_CASH/Baselines/baselines/hpo/ac_repro

nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python -m phase1.build_meta_database --seed 42 > run_phase1.log 2>&1 &


nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
python -m phase1.build_meta_database --seed 42 --force > run_phase1.log 2>&1 &


查看日志
tail -f run_phase1.log

查询进程
ps aux | grep build_meta_database | grep -v grep

终止进程
pkill -f build_meta_database

"""

from __future__ import annotations

import argparse
import os
import pickle
import signal
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score
from joblib import Parallel, delayed

# ── 确保能找到 baselines 和 ac_repro 包 ──
_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_AC_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # hpo/
for p in [_BASE_DIR, _AC_PARENT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ConfigSpace import ConfigurationSpace, CategoricalHyperparameter
import warnings
warnings.filterwarnings('ignore')

# ── baselines.core API ──
from baselines.core.data import detect_task_type
from baselines.core.models import get_model_names_for_task, build_model_from_config
from baselines.core.search_space import _SUBSPACE_BUILDERS
from baselines.core.trainer import preprocess_for_model
from baselines.core.utils import get_logger

# ── 本地模块 ──
from ac_repro.config import META_DIR, TEMP_DATA, META_FEATURE_NAMES
from ac_repro.meta_features import compute_meta_features, identify_target_column

log = get_logger("build_meta_database")

# ── 并行处理配置 ──
N_WORKERS = 16          # 内层模型评估并行 Worker 数（24 曾触发 OOM，降为 16 保证内存稳定）

# 单个模型训练超时 (秒)
_MODEL_TIMEOUT = 1800   # 30 分钟
_MAX_FEATURES = 2000


class _TimeoutError(Exception):
    pass


_timed_out_flag: bool = False
"""全局 SIGALRM 超时标志。由信号处理器置位，在 model.fit() 返回后检查。

避免信号在 C 代码执行期间 pending、在 model.fit() 返回后才被交付的竞态条件：
此时模型实际上已完成训练，不应被当作超时丢弃。
"""


def _timeout_handler(signum, frame):
    """SIGALRM 处理器：仅设置标志位，不立即抛出异常。"""
    global _timed_out_flag
    _timed_out_flag = True


def _safe_predict_proba(model, X: np.ndarray) -> Optional[np.ndarray]:
    """安全获取概率预测，失败时降级到 decision_function。"""
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            return proba[:, 1] if proba.shape[1] == 2 else proba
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


def _make_default_config_and_space(
    model_name: str, seed: int = 42,
) -> tuple[Any, ConfigurationSpace]:
    """为单个模型创建 ConfigurationSpace + 默认 Configuration。

    使用 search_space._SUBSPACE_BUILDERS 获取模型子空间，
    通过 add_configuration_space(delimiter="__") 组装，
    然后返回 cs.get_default_configuration()。
    """
    builder = _SUBSPACE_BUILDERS.get(model_name)
    if builder is None:
        raise ValueError(f"No subspace builder for '{model_name}'")
    subspace = builder()

    cs = ConfigurationSpace(seed=seed)
    choice = CategoricalHyperparameter(
        "__choice__", choices=[model_name], default_value=model_name,
    )
    cs.add(choice)
    cs.add_configuration_space(
        model_name, subspace, delimiter="__",
        parent_hyperparameter={"parent": choice, "value": model_name},
    )
    config = cs.get_default_configuration()
    return config, cs


def _evaluate_default_config(
    model_name: str,
    default_config: Any,
    cs: ConfigurationSpace,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    n_features: int,
    seed: int,
    timeout: int = _MODEL_TIMEOUT,
) -> dict[str, float]:
    """用默认配置训练模型并返回评估指标。"""
    # ── 解包配置参数 ──
    choice = default_config.get("__choice__", model_name)
    params = {}
    prefix = f"{choice}__"
    for key in default_config:
        if key == "__choice__":
            continue
        if key.startswith(prefix):
            param_name = key[len(prefix):]
            params[param_name] = default_config[key]

    # ── 模型特定的数据预处理 (NB平移/标准化/KNN修正) ──
    X_train, X_test, params, y_train, y_test = preprocess_for_model(
        model_name, X_train, X_test, params, y_train, y_test,
        task_type="classification",
    )

    # ── 多分类标签重编码（必须放在 try 外，供后续预测还原使用）──
    le_inner = None
    if n_classes > 10:
        le_inner = LabelEncoder()
        _y_train = le_inner.fit_transform(y_train)
        _n_classes = len(le_inner.classes_)
    else:
        _y_train = y_train
        _n_classes = n_classes

    # ── 带超时的训练 ──
    global _timed_out_flag
    _timed_out_flag = False
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)

    model = build_model_from_config(
        model_name, params, seed,
        task_type="classification",
        n_features=n_features,
        n_classes=_n_classes,
    )

    try:
        start = time.time()
        model.fit(X_train, _y_train)
        elapsed = time.time() - start
    finally:
        signal.alarm(0)  # 无论是否超时，取消定时器

    # ── 超时判定：模型已完整训练完成，但检查是否超过时限 ──
    # 如果 model.fit() 执行时 SIGALRM pending 在 C 代码中，
    # 信号在 fit() 返回后才被交付，_timed_out_flag 会被置位。
    # 此时模型实际已训练完成，只需检查耗时是否远超 timeout。
    if _timed_out_flag:
        if elapsed > timeout + 300:  # 超过 timeout 5 分钟以上 → 视为真超时
            raise _TimeoutError(
                f"Model took {elapsed:.0f}s (timeout={timeout}s)"
            )
        # 在宽限期内完成 → 仍然可用，不超时
        log.info(
            "  %s: completed in %.0fs (timeout=%ds, within grace period)",
            model_name, elapsed, timeout,
        )

    # ── 预测 ──
    try:
        y_pred = model.predict(X_test)
        y_proba = _safe_predict_proba(model, X_test)
    except Exception as e:
        log.warning("  %s prediction failed: %s", model_name, e)
        return {"accuracy": 0.0, "roc_auc": 0.0, "fscore": 0.0, "elapsed_seconds": elapsed}

    # ── 指标 ──
    # 多分类: 将预测还原到原始标签空间后，与原始 y_test 比较
    if n_classes > 10 and le_inner is not None:
        y_pred = le_inner.inverse_transform(y_pred)

    acc = accuracy_score(y_test, y_pred)

    auc = 0.0
    if y_proba is not None:
        try:
            if n_classes == 2:
                auc = roc_auc_score(
                    y_test, y_proba[:, 1] if y_proba.ndim == 2 else y_proba,
                )
            else:
                auc = roc_auc_score(
                    y_test, y_proba, multi_class='ovr', average='macro',
                )
        except Exception:
            pass

    # ── Fscore ──
    # 多分类 (n_classes > 10): AUC 不可靠，降级为 accuracy 作为 Fscore
    # 二分类但测试集只有一个类: AUC 无定义，也用 accuracy 作为 Fscore
    _n_test_classes = len(np.unique(y_test))
    if n_classes > 10 or (n_classes == 2 and _n_test_classes < 2):
        fscore = acc
    else:
        fscore = acc * auc

    return {
        "accuracy": acc,
        "roc_auc": auc,
        "fscore": fscore,
        "elapsed_seconds": elapsed,
    }


def _evaluate_single_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    n_features: int,
    n_train: int,
    random_state: int,
    ds_name: str,
) -> dict[str, Any]:
    """在单个数据集上评估单个模型。供 joblib Parallel 调用。"""
    log = get_logger("build_meta_database")

    # ── 大数据集行采样：所有模型 n_train > 10000 时统一采样 ──
    _X_train, _y_train = X_train, y_train
    _N_TARGET = 10000
    if n_train > _N_TARGET:
        log.info('  %s: sampling rows (%d → %d)', model_name, n_train, _N_TARGET)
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

    # ── 检查训练集是否包含至少 2 个类（防止极度不平衡数据导致单类训练）──
    _unique_train = len(np.unique(_y_train))
    if _unique_train < 2:
        log.warning("  %s: training data has only %d class, skipping",
                     model_name, _unique_train)
        return {"model": model_name, "fscore": 0.0, "accuracy": 0.0, "roc_auc": 0.0,
                "elapsed_seconds": 0.0}
    # ── 构建默认 Configuration ──
    try:
        default_config, cs = _make_default_config_and_space(model_name, random_state)
    except (ValueError, Exception) as e:
        log.warning("  %s: space creation failed: %s", model_name, e)
        return {"model": model_name, "error": str(e), "fscore": -1.0}

    # ── 带超时评估 ──
    try:
        result = _evaluate_default_config(
            model_name, default_config, cs,
            _X_train, _y_train, X_test, y_test,
            n_classes=n_classes, n_features=n_features,
            seed=random_state, timeout=_MODEL_TIMEOUT,
        )
        fscore = result["fscore"]
    except _TimeoutError:
        log.warning("  %s timed out (>%ds)", model_name, _MODEL_TIMEOUT)
        result = {"accuracy": 0.0, "roc_auc": 0.0, "fscore": 0.0}
        fscore = 0.0
    except Exception as e:
        log.warning("  %s evaluation failed: %s", model_name, e)
        result = {"accuracy": 0.0, "roc_auc": 0.0, "fscore": 0.0}
        fscore = 0.0

    # ── 构建配置字典 (all_data) ──
    config_dict: dict[str, Any] = {"__choice__": model_name}
    prefix = f"{model_name}__"
    for key in default_config:
        if key == "__choice__":
            continue
        if key.startswith(prefix):
            config_dict[key] = default_config[key]
    config_dict["label"] = fscore

    return {
        "model": model_name,
        "fscore": fscore,
        "accuracy": result["accuracy"],
        "roc_auc": result["roc_auc"],
        "elapsed_seconds": result.get("elapsed_seconds", 0.0),
        "config_dict": config_dict,
    }


def build_meta_database(
    data_dir: str = TEMP_DATA,
    output_dir: str = META_DIR,
    test_size: float = 0.3,
    random_state: int = 42,
    max_datasets: Optional[int] = None,
    skip_existing: bool = True,
) -> None:
    """构建元数据库。

    流程:
      1. 遍历 data_dir 中的所有 CSV
      2. 用 detect_task_type 过滤出分类数据集
      3. 对每个分类数据集:
         a. 提取 7 个元特征
         b. pd.get_dummies → LabelEncoder → train/test split
         c. 遍历 22 个分类算法，用默认配置评估
         d. 记录 Fscore, 找出最优算法
      4. 输出 meta_features.csv + all_data.pkl

    Parameters
    ----------
    data_dir : str
        数据集 CSV 目录。
    output_dir : str
        输出目录。
    test_size : float
        测试集比例。
    random_state : int
        随机种子。
    max_datasets : int, optional
        最大处理数据集数 (调试用)。
    skip_existing : bool
        若 meta_features.csv 已存在则跳过。
    """
    os.makedirs(output_dir, exist_ok=True)

    meta_csv_path = os.path.join(output_dir, "meta_features.csv")
    all_data_pkl_path = os.path.join(output_dir, "all_data.pkl")

    if skip_existing and os.path.exists(meta_csv_path):
        log.info("meta_features.csv already exists, skipping. Remove it or use --force to rebuild.")
        return

    # ── 1. 获取所有分类算法 (22 个) ──
    class_models = sorted(get_model_names_for_task("classification"))
    log.info("Classification models: %d — %s", len(class_models), class_models)

    # ── 2. 扫描数据集 ──
    all_files = sorted([
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".csv")
    ])
    log.info("Found %d CSV files in %s", len(all_files), data_dir)

    if max_datasets:
        all_files = all_files[:max_datasets]

    # ── 3. 过滤分类数据集 ──
    class_datasets: list[tuple[str, pd.DataFrame]] = []
    for fp in all_files:
        try:
            df = pd.read_csv(fp)
            target_col = identify_target_column(df)
            y = df[target_col]

            # 任务类型检测
            task = detect_task_type(y.values)
            if task != "classification":
                log.info("Skipping non-classification: %s", os.path.basename(fp))
                continue

            # 特征数限制：超限则随机采样特征（使用确定性种子，避免全局 numpy 随机状态干扰）
            feature_cols = [c for c in df.columns if c != target_col]
            n_features_cols = len(feature_cols)
            if n_features_cols > _MAX_FEATURES:
                log.info(
                    "Sampling features: %s (%d cols → %d)",
                    os.path.basename(fp), n_features_cols, _MAX_FEATURES,
                )
                _rng = np.random.RandomState(random_state)
                sampled = _rng.choice(feature_cols, _MAX_FEATURES, replace=False)
                df = df[[target_col] + list(sampled)]

            class_datasets.append((fp, df))

        except Exception as e:
            log.warning("Error loading %s: %s", os.path.basename(fp), e)

    log.info(
        "Classification datasets: %d/%d (features >%d were sampled down)",
        len(class_datasets), len(all_files), _MAX_FEATURES,
    )

    # ── 4. 遍历数据集 ──
    meta_rows: list[dict[str, Any]] = []       # → meta_features.csv
    all_data: dict[str, list[dict]] = {}        # → all_data.pkl

    for idx, (fp, df) in enumerate(class_datasets):
        ds_name = os.path.splitext(os.path.basename(fp))[0]
        target_col = identify_target_column(df)

        log.info(
            "[%d/%d] %s (%d rows, %d cols)",
            idx + 1, len(class_datasets), ds_name, len(df), len(df.columns),
        )

        # ── 4a. 提取元特征 ──
        try:
            meta = compute_meta_features(df, target_col)
        except Exception as e:
            log.warning("  Meta-feature extraction failed: %s", e)
            continue

        # ── 4b. 准备数据 ──
        y = df[target_col]
        X = df.drop(columns=[target_col])

        # 编码特征
        X_encoded = pd.get_dummies(X, drop_first=True)
        X_encoded = X_encoded.fillna(0.0)

        # 编码标签
        try:
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
        except Exception as e:
            log.warning("  Label encoding failed: %s", e)
            continue

        n_classes = len(le.classes_)
        n_features = X_encoded.shape[1]

        # 拆分（始终尝试分层，失败才回退到随机拆分）
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_encoded.values.astype(np.float64),
                y_encoded,
                test_size=test_size,
                random_state=random_state,
                stratify=y_encoded,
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
        best_fscore = -1.0
        best_model_name = class_models[0]

        # ── 4c. 并行评估所有算法 ──
        log.info("  Evaluating %d models (n_workers=%d) ...", len(class_models), N_WORKERS)
        results = Parallel(n_jobs=N_WORKERS, backend="loky")(
            delayed(_evaluate_single_model)(
                model_name, X_train, y_train, X_test, y_test,
                n_classes, n_features, n_train, random_state, ds_name,
            )
            for model_name in class_models
        )

        # ── 汇总并行结果 ──
        for r in results:
            model_name = r["model"]
            fscore = r["fscore"]

            log.info(
                "  %s: Fscore=%.4f (acc=%.4f, auc=%.4f)",
                model_name, fscore, r["accuracy"], r["roc_auc"],
            )

            if fscore > best_fscore:
                best_fscore = fscore
                best_model_name = model_name

            data_key = f"{ds_name}:::{model_name}"
            all_data.setdefault(data_key, []).append(r["config_dict"])

        # ── 4d. 记录最优结果 ──
        row: dict[str, Any] = {
            "dataset": ds_name,
            "model": best_model_name,
            "model_fscore": best_fscore,
        }
        for mf_name in META_FEATURE_NAMES:
            row[mf_name] = meta[mf_name]

        meta_rows.append(row)
        log.info("  → Best: %s (Fscore=%.4f)", best_model_name, best_fscore)

    # ── 5. 保存 ──
    if meta_rows:
        df_out = pd.DataFrame(meta_rows)
        df_out.to_csv(meta_csv_path, index=False)
        log.info("Saved meta-features to %s (%d entries)", meta_csv_path, len(meta_rows))

    if all_data:
        with open(all_data_pkl_path, "wb") as f:
            pickle.dump(all_data, f)
        log.info("Saved all_data to %s (%d keys)", all_data_pkl_path, len(all_data))

    log.info("Done! %d datasets processed.", len(meta_rows))


def main():
    parser = argparse.ArgumentParser(description="Build Auto-CASH meta-database")
    parser.add_argument("--data-dir", default=TEMP_DATA)
    parser.add_argument("--output-dir", default=META_DIR)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-datasets", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Rebuild even if exists")
    args = parser.parse_args()

    build_meta_database(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.seed,
        max_datasets=args.max_datasets,
        skip_existing=not args.force,
    )


if __name__ == "__main__":
    main()
