"""
Auto-CASH 复现项目配置。

定义模型池、路径、评估指标等全局配置。
参考: "Auto-CASH: A Meta-Learning Embedding Approach for Autonomous
      Classification Algorithm Selection" (KBS'22)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

# ──────────────────────────────────────────────
#  路径配置
# ──────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
HPO_DIR = os.path.dirname(ROOT)                     # _shared/baselines/hpo/
BASELINES_DIR = os.path.abspath(os.path.join(ROOT, "..", "..", "..", ".."))
TEMP_DATA = os.path.join(BASELINES_DIR, "_data", "temp_data", "ac_repro")
META_DIR = HPO_DIR                                 # 元数据 → _shared/baselines/hpo/
MODELS_DIR = HPO_DIR                               # 模型 → _shared/baselines/hpo/
LOGS_DIR = os.path.join(BASELINES_DIR, "_results", "logs", "ac_repro")

# ──────────────────────────────────────────────
#  元特征配置
#  DQN 从 23 个候选元特征中选出的 7 个
#  (论文 Table 6/7 + alg_select.py 验证)
# ──────────────────────────────────────────────
META_FEATURE_NAMES = [
    "mf0",   # Target class count
    "mf2",   # Maximum target class proportion
    "mf4",   # Numeric attribute count
    "mf6",   # Numeric attribute proportion
    "mf7",   # Total attribute count
    "mf9",   # Minimum categorical attribute cardinality
    "mf13",  # Maximum categorical attribute cardinality
]

# ──────────────────────────────────────────────
#  评估指标
#  论文使用 Fscore = accuracy × AUC
# ──────────────────────────────────────────────
FSCORE_ACC_WEIGHT = 1.0   # accuracy 权重 (论文直接用乘积)
FSCORE_AUC_WEIGHT = 1.0   # AUC 权重

# ──────────────────────────────────────────────
#  GA-HPO 超参数
#  (论文 Section 3.5)
# ──────────────────────────────────────────────
@dataclass
class GAConfig:
    """GA-HPO 参数配置。"""
    population_size: int = 20       # 种群大小
    n_generations: int = 20         # 进化代数
    tournament_size: int = 3        # 锦标赛选择大小
    crossover_prob: float = 0.8     # 交叉概率
    mutation_prob: float = 0.2      # 变异概率
    elite_ratio: float = 0.1        # 精英保留比例
    init_from_history_ratio: float = 0.6  # Fast-forward 初始化比例

    # Potential Priority 阈值 (论文: θ = 0.3 × max(importance))
    priority_theta_ratio: float = 0.3


# ──────────────────────────────────────────────
#  DQN 元特征选择结果 (预计算)
#  论文训练 DQN 从 23 个中选出 7 个。此处直接使用论文选出的 7 个。
#  若需要复现 DQN 训练，参考 paper Section 3.3。
# ──────────────────────────────────────────────
# fmt: off
# 23 个元特征的完整列表 (仅用于文档)。当前实现采用其中与 AC 七维表示对应的
# 目标统计、数值属性统计和分类属性基数，不使用 CRS 元特征或相似度。
ALL_META_FEATURES = [
    "log_n_instances",           # mf0  实例数(对数)
    "class_entropy",             # mf1  目标变量信息熵
    "max_target_ratio",          # mf2  目标最大类别占比
    "min_target_ratio",          # mf3  目标最小类别占比
    "n_features_per_instance",   # mf4  特征数/实例数
    "n_instances_per_feature",   # mf5  实例数/特征数
    "min_attribute_ratio",       # mf6  属性最小类别占比
    "log_n_features",            # mf7  特征数(对数)
    "n_features",                # mf8  特征数
    "n_classes",                 # mf9  类别数
    "mean_attribute_entropy",    # mf10 属性平均信息熵
    "max_attribute_ratio",       # mf11 属性最大类别占比
    "mean_attribute_ratio",      # mf12 属性平均类别占比
    "log_n_cat_features",        # mf13 分类特征数(对数)
    "min_attribute_entropy",     # mf14 属性最小信息熵
    "std_attribute_ratio",       # mf15 属性类别占比标准差
    "std_attribute_entropy",     # mf16 属性信息熵标准差
    "min_numerical_mean",        # mf17 数值属性均值(最小)
    "max_numerical_mean",        # mf18 数值属性均值(最大)
    "min_numerical_var",         # mf19 数值属性方差(最小)
    "max_numerical_var",         # mf20 数值属性方差(最大)
    "mean_numerical_var",        # mf21 数值属性方差(均值)
    "std_numerical_var",         # mf22 数值属性方差(标准差)
]
# fmt: on
