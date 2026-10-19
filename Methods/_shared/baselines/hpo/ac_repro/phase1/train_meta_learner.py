#!/usr/bin/env python3
"""
Step 2: 训练 RF 元学习器。

从 meta_features.csv 加载数据，训练 RF 元学习器 (元特征 → 最优算法)，
进行 Leave-One-Out 评估，保存训练好的模型。

用法:
  conda run -p /home/qinguozhong/acmis_qgz/python_env/TS_CASH python3 phase1/train_meta_learner.py
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── 确保能找到 ac_repro 包 ──
_AC_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # hpo/
if _AC_PARENT not in sys.path:
    sys.path.insert(0, _AC_PARENT)

from ac_repro.config import META_DIR, MODELS_DIR, META_FEATURE_NAMES
from ac_repro.online.meta_learner import RFMetaLearner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def train_meta_learner(
    meta_csv: str,
    output_dir: str = META_DIR,
    models_dir: str = MODELS_DIR,
    n_estimators: int = 100,
) -> None:
    """训练 RF 元学习器。

    Parameters
    ----------
    meta_csv : str
        元特征 CSV 路径 (由 build_meta_database.py 生成)。
    output_dir : str
        输出目录 (用于 LOO 评估结果)。
    models_dir : str
        模型保存目录。
    n_estimators : int
        RF 树的数量。
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(meta_csv):
        log.error("meta_features.csv not found at %s", meta_csv)
        log.error("Run build_meta_database.py first.")
        return

    df = pd.read_csv(meta_csv)
    log.info("Loaded meta-data: %d entries, columns: %s", len(df), list(df.columns))

    # 检查必要列
    required_cols = ["dataset", "model"] + META_FEATURE_NAMES
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        log.error("Missing columns in CSV: %s", missing)
        log.error("Available columns: %s", list(df.columns))
        return

    # 提取元特征矩阵和标签
    X = df[META_FEATURE_NAMES].values.astype(np.float64)
    y = df["model"].tolist()
    dataset_names = df["dataset"].tolist()

    log.info("Meta-feature matrix: %s", X.shape)
    log.info("Unique algorithms: %s", sorted(set(y)))

    # 训练全量模型
    log.info("Training full RF meta-learner...")
    learner = RFMetaLearner(n_estimators=n_estimators)
    learner.fit(X, y)

    # 保存模型
    model_path = Path(models_dir) / "meta_learner.pkl"
    learner.save(model_path)
    log.info("Model saved to %s", model_path)

    # Leave-One-Out 评估
    log.info("Running Leave-One-Out evaluation...")
    loo_results = learner.evaluate_leave_one_out(X, y, dataset_names)

    # 输出 LOO 结果
    correct_count = sum(1 for r in loo_results.values() if r["correct"])
    total = len(loo_results)
    log.info("Leave-One-Out: %d/%d correct (%.2f%%)", correct_count, total, correct_count / total * 100 if total > 0 else 0)

    # 保存 LOO 结果
    loo_df = pd.DataFrame([
        {
            "dataset": ds,
            "true_algorithm": r["true"],
            "predicted_algorithm": r["predicted"],
            "correct": r["correct"],
        }
        for ds, r in loo_results.items()
    ])
    loo_path = os.path.join(output_dir, "loo_results.csv")
    loo_df.to_csv(loo_path, index=False)
    log.info("LOO results saved to %s", loo_path)

    # 打印混淆
    incorrect = loo_df[~loo_df["correct"]]
    if len(incorrect) > 0:
        log.info("Mis-predicted datasets (%d):", len(incorrect))
        for _, row in incorrect.iterrows():
            log.info("  %s: true=%s, predicted=%s", row["dataset"], row["true_algorithm"], row["predicted_algorithm"])


def main():
    parser = argparse.ArgumentParser(description="Train RF meta-learner")
    parser.add_argument("--meta-csv", default=os.path.join(META_DIR, "meta_features.csv"))
    parser.add_argument("--output-dir", default=META_DIR)
    parser.add_argument("--models-dir", default=MODELS_DIR)
    parser.add_argument("--n-estimators", type=int, default=100)
    args = parser.parse_args()

    train_meta_learner(
        meta_csv=args.meta_csv,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
