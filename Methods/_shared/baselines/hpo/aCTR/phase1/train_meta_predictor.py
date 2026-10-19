#!/usr/bin/env python3
"""
Offline Phase 2: 预训练 MetaPredictor。

读取 meta_full.json 中的数据，训练 DEmb + SEmb + MLP 元预测器，
保存模型权重供在线阶段使用。

用法 (conda):
  conda run -p /home/qinguozhong/acmis_qgz/python_env/TS_CASH \
    python3 phase1/train_meta_predictor.py --epochs 50
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

# ── 路径 ──
_A_CTR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_AC_PARENT = os.path.abspath(os.path.join(_A_CTR, ".."))
_BASE_DIR = os.path.abspath(os.path.join(_AC_PARENT, "..", ".."))
for p in [_BASE_DIR, _AC_PARENT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from aCTR.config import (
    META_DATA_PATH,
    META_PREDICTOR_PATH,
    EMBEDDING_SIZE,
    MAX_PRETRAIN_EPOCHS,
    TRAIN_HISTORY_PATH,
)
from aCTR.discrete_search_space import N_SOLUTIONS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("train_meta_predictor")


def train_meta_predictor(
    meta_path: str = META_DATA_PATH,
    output_path: str = META_PREDICTOR_PATH,
    epochs: int = MAX_PRETRAIN_EPOCHS,
    batch_size: int = 32,
    device: str = "cpu",
    force: bool = False,
) -> None:
    """预训练 MetaPredictor。

    Parameters
    ----------
    meta_path : str
        meta_full.json 路径。
    output_path : str
        模型保存路径。
    epochs : int
        训练 epoch 数。
    batch_size : int
        批次大小。
    device : str
        设备 ('cpu' 或 'cuda:N')。
    force : bool
        即使模型已存在也重新训练。
    """
    if not force and os.path.exists(output_path):
        log.info(
            "%s already exists, skipping. Use --force to retrain.",
            output_path,
        )
        return

    if not os.path.exists(meta_path):
        log.error("meta_full.json not found at %s", meta_path)
        log.error("Run build_meta_database.py first.")
        return

    # ── 加载元数据 ──
    with open(meta_path, "r") as f:
        meta_info = json.load(f)

    log.info("Loaded meta data: %d entries", len(meta_info))

    # 确定数据集数量
    unique_datasets = set(r[0] for r in meta_info)
    n_datasets = max(unique_datasets) + 1
    log.info(
        "Datasets: %d (ids %s), Solutions: %d",
        n_datasets, sorted(unique_datasets), N_SOLUTIONS,
    )

    # ── 构造模型 ──
    from aCTR.meta_predictor import MetaPredictor

    model = MetaPredictor(
        n_datasets=n_datasets,
        n_solutions=N_SOLUTIONS,
        em_size=EMBEDDING_SIZE,
        device=device,
    )

    log.info(
        "MetaPredictor: DEmb(%d,%d), SEmb(%d,%d), total params=%d",
        n_datasets, EMBEDDING_SIZE,
        N_SOLUTIONS, EMBEDDING_SIZE,
        sum(p.numel() for p in model.parameters()),
    )

    # ── 加载数据 & 训练 ──
    model.load_meta_data(meta_path, batch_size=batch_size)

    history = {"epoch": [], "train_loss": [], "test_loss": []}

    model.fit(epochs=epochs, batch_size=batch_size)

    # ── 最终评估 ──
    test_loss = model.evaluate(model.test_loader)
    log.info("Final test loss: %.6f", test_loss)

    # ── 保存 ──
    model.save(output_path)

    # ── 保存训练历史 ──
    os.makedirs(os.path.dirname(TRAIN_HISTORY_PATH) or ".", exist_ok=True)
    with open(TRAIN_HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
    log.info("Training history saved to %s", TRAIN_HISTORY_PATH)


def main():
    parser = argparse.ArgumentParser(
        description="Pre-train MetaPredictor (offline phase 2)",
    )
    parser.add_argument("--meta-path", default=META_DATA_PATH)
    parser.add_argument("--output", default=META_PREDICTOR_PATH)
    parser.add_argument("--epochs", type=int, default=MAX_PRETRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    train_meta_predictor(
        meta_path=args.meta_path,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        force=args.force,
    )


if __name__ == "__main__":
    main()
