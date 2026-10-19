#!/usr/bin/env python3
"""
Step 3: 计算 Potential Priority。

读取 all_data.pkl 中的历史配置 → 性能数据，
对每个 (dataset, algorithm) 对训练 RF 回归 → 特征重要性筛选。
输出 select_features.pkl 供 AutoCASH 在线阶段使用。

用法:
  conda run -p /home/qinguozhong/acmis_qgz/python_env/TS_CASH python3 phase1/compute_priority.py
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path

# ── 确保能找到 ac_repro 包 ──
_AC_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # hpo/
if _AC_PARENT not in sys.path:
    sys.path.insert(0, _AC_PARENT)

from ac_repro.config import META_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def compute_priority(
    all_data_pkl: str,
    output_dir: str = META_DIR,
    theta_ratio: float = 0.3,
) -> None:
    """计算 Potential Priority。

    Parameters
    ----------
    all_data_pkl : str
        all_data.pkl 路径 (由 build_meta_database.py 生成)。
    output_dir : str
        输出目录。
    theta_ratio : float
        论文阈值系数: θ = theta_ratio × max(importance)。
    """
    from ..online.potential_priority import PotentialPriority

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(all_data_pkl):
        log.error("all_data.pkl not found at %s", all_data_pkl)
        log.error("Run build_meta_database.py first.")
        return

    # 加载数据
    log.info("Loading %s ...", all_data_pkl)
    with open(all_data_pkl, "rb") as f:
        all_data = pickle.load(f)
    log.info("Loaded %d (dataset, model) pairs", len(all_data))

    # 计算
    log.info("Computing Potential Priority (θ=%.2f)...", theta_ratio)
    pp = PotentialPriority(theta_ratio=theta_ratio)
    pp.compute_all(all_data)

    # 保存
    output_path = Path(output_dir) / "select_features.pkl"
    pp.save(output_path)

    # 统计
    data = pp.get_all_data()
    total_pairs = len(data)
    pairs_with_hps = sum(1 for v in data.values() if len(v) > 0)
    log.info("Total pairs: %d, pairs with important HPs: %d", total_pairs, pairs_with_hps)

    # 打印每个 model 的平均重要 HP 数
    from collections import defaultdict
    model_counts = defaultdict(list)
    for key, hps in data.items():
        if ":::" in key:
            model_name = key.split(":::", 1)[1]
            model_counts[model_name].append(len(hps))

    log.info("Average important HPs per model:")
    for model, counts in sorted(model_counts.items()):
        avg = sum(counts) / len(counts) if counts else 0
        log.info("  %s: %.1f HPs on avg (across %d datasets)", model, avg, len(counts))


def main():
    parser = argparse.ArgumentParser(description="Compute Potential Priority")
    parser.add_argument("--all-data", default=os.path.join(META_DIR, "all_data.pkl"))
    parser.add_argument("--output-dir", default=META_DIR)
    parser.add_argument("--theta-ratio", type=float, default=0.3)
    args = parser.parse_args()

    compute_priority(
        all_data_pkl=args.all_data,
        output_dir=args.output_dir,
        theta_ratio=args.theta_ratio,
    )


if __name__ == "__main__":
    main()
