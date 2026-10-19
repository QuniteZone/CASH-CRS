"""
AutoCTR 复现项目配置。

定义路径、MetaPredictor 参数、搜索参数等。
"""

from __future__ import annotations

import os

# ── 路径 ──
ROOT = os.path.dirname(os.path.abspath(__file__))           # aCTR/
HPO_DIR = os.path.dirname(ROOT)                              # hpo/
BASELINES_DIR = os.path.abspath(os.path.join(ROOT, "..", "..", "..", ".."))
PHASE1_DIR = os.path.join(ROOT, "phase1")                    # aCTR/phase1/
TEMP_DATA = os.path.join(BASELINES_DIR, "_data", "temp_data", "aCTR")

# ── 元数据 / 模型路径 ──
META_DATA_PATH = os.path.join(ROOT, "meta_full.json")
SOLUTION_MAP_PATH = os.path.join(ROOT, "solution_id_map.pkl")
META_PREDICTOR_PATH = os.path.join(ROOT, "meta_predictor.pt")
TRAIN_HISTORY_PATH = os.path.join(ROOT, "meta_predictor_history.json")

# ── MetaPredictor 参数 ──
EMBEDDING_SIZE = 32
HIDDEN_SIZE = 32
MAX_PRETRAIN_EPOCHS = 50

# ── 离线采样配置 ──
SAMPLES_PER_PAIR = 50        # 每 (dataset, model) 采样 K 个随机配置

# ── 在线搜索参数 ──
FINETUNE_EPOCHS = 5           # 每次 DEmb 微调的 epoch 数
FINETUNE_INTERVAL = 10        # 每 N 次评估后微调 DEmb
SOLUTION_RANDOM_EPSILON = 0.3 # epsilon-greedy 探索率
SAMPLE_NUM = 100              # 候选采样数
TOPK = 50                     # MetaPredictor 预测后保留 top-k
NEWINFO_BATCH = 32            # NewInfo 采样上限
TOTAL_MODEL_NUMS = 32         # get_best_solution 采样的候选数
NEWINFO_MODEL_NUMS = 5        # top-NewInfo 中取的前几名
