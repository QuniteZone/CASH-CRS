# Auto-sklearn 元特征详细说明文档

本文档详细列举了 Auto-sklearn 系统中定义的元特征，共计 **43** 个（37 个核心特征 + 6 个 Landmarking 特征）。

## 目录
1. [概述](#概述)
2. [一、核心确定性元特征 (37个)](#一核心确定性元特征-37个)
    - [1. 简单元特征 (Simple Meta-features)](#1-简单元特征-simple-meta-features)
    - [2. 统计元特征 (Statistical Meta-features)](#2-统计元特征-statistical-meta-features)
    - [3. 信息论元特征 (Information-theoretic Meta-features)](#3-信息论元特征-information-theoretic-meta-features)
3. [二、Landmarking 元特征 (6个)](#二landmarking-元特征-6个)

---

## 概述

Auto-sklearn 使用两类元特征来描述数据集，以便进行元学习（Meta-learning）和热启动（Warm-starting）：

*   **核心确定性元特征 (Deterministic Meta-features)**：共 **37** 个。这些特征计算成本相对较低，主要基于数据集的统计属性、信息论属性和基本几何属性。在 `feature_values.arff` 文件中存储的通常就是这 37 个特征。
*   **Landmarking 元特征 (Landmarking Meta-features)**：共 **6** 个。这些特征通过在数据集上运行快速、简单的机器学习算法并评估其性能（如准确率）来获得。由于计算成本较高（需要交叉验证），在某些预计算的元数据集中可能未启用。

---

## 一、核心确定性元特征 (37个)

这部分特征主要描述数据集的物理属性和统计分布。

### 1. 简单元特征 (Simple Meta-features)
*共 19 个，描述数据规模、维度、缺失值和特征类型比例。*

| 序号 | 特征名称 | 描述 | 物理含义 |
| :--- | :--- | :--- | :--- |
| 1 | **NumberOfInstances** | 样本总数 | 数据集的行数，直接影响训练时间。 |
| 2 | **LogNumberOfInstances** | 样本总数的对数 | `ln(N)`，用于平滑样本数级差。 |
| 3 | **NumberOfFeatures** | 特征总数 | 数据集的列数，衡量数据维度。 |
| 4 | **LogNumberOfFeatures** | 特征总数的对数 | `ln(M)`，用于平滑特征数级差。 |
| 5 | **NumberOfClasses** | 类别数量 | 目标变量（Label）有多少个不同的取值（区分二分类/多分类）。 |
| 6 | **NumberOfNumericFeatures** | 数值型特征数 | 连续变量的列数。 |
| 7 | **NumberOfCategoricalFeatures** | 类别型特征数 | 离散/标称变量的列数。 |
| 8 | **RatioNumericalToNominal** | 数值/类别特征比率 | 衡量数据集更偏向数值型还是类别型。 |
| 9 | **RatioNominalToNumerical** | 类别/数值特征比率 | 上述比率的倒数。 |
| 10 | **DatasetRatio** | 特征数 / 样本数 | 衡量数据形状。值 > 1 表示高维数据（胖数据），容易过拟合。 |
| 11 | **LogDatasetRatio** | DatasetRatio 的对数 | 对数化处理。 |
| 12 | **InverseDatasetRatio** | 样本数 / 特征数 | 衡量数据形状。值很大表示长数据（瘦数据）。 |
| 13 | **LogInverseDatasetRatio** | InverseDatasetRatio 的对数 | 对数化处理。 |
| 14 | **NumberOfMissingValues** | 缺失值总数 | 整个数据表中缺失单元格的总数。 |
| 15 | **PercentageOfMissingValues** | 缺失值占比 | 缺失值总数 / (行数 × 列数)。 |
| 16 | **NumberOfInstancesWithMissingValues** | 含缺失值的样本数 | 至少有一个值缺失的行数。 |
| 17 | **PercentageOfInstancesWithMissingValues**| 含缺失值样本占比 | 含缺失值行数 / 总行数。 |
| 18 | **NumberOfFeaturesWithMissingValues** | 含缺失值的特征数 | 至少有一个值缺失的列数。 |
| 19 | **PercentageOfFeaturesWithMissingValues** | 含缺失值特征占比 | 含缺失值列数 / 总列数。 |

### 2. 统计元特征 (Statistical Meta-features)
*共 8 个，描述数值型特征的分布形状（通过 Kurtosis 和 Skewness 衡量）。*

| 序号 | 特征名称 | 描述 | 物理含义 |
| :--- | :--- | :--- | :--- |
| 20 | **KurtosisMin** | 最小峰度 | 所有数值特征中，分布最平坦（或最不陡峭）的那个特征的峰度值。 |
| 21 | **KurtosisMax** | 最大峰度 | 所有数值特征中，分布最陡峭（尖峰）的那个特征的峰度值。 |
| 22 | **KurtosisMean** | 平均峰度 | 所有数值特征峰度的平均水平。 |
| 23 | **KurtosisSTD** | 峰度标准差 | 数值特征之间分布形态的差异程度。 |
| 24 | **SkewnessMin** | 最小偏度 | 所有数值特征中，左偏程度最重的偏度值。 |
| 25 | **SkewnessMax** | 最大偏度 | 所有数值特征中，右偏程度最重的偏度值。 |
| 26 | **SkewnessMean** | 平均偏度 | 所有数值特征偏度的平均水平（衡量整体数据偏斜情况）。 |
| 27 | **SkewnessSTD** | 偏度标准差 | 数值特征之间偏斜程度的差异。 |

### 3. 信息论元特征 (Information-theoretic Meta-features)
*共 10 个，描述类别标签分布和分类特征的复杂度。*

| 序号 | 特征名称 | 描述 | 物理含义 |
| :--- | :--- | :--- | :--- |
| 28 | **ClassEntropy** | 类别熵 | 衡量目标变量（Label）的信息量。熵越高，类别分布越均匀；熵越低，类别越不平衡。 |
| 29 | **ClassProbabilityMin** | 最小类概率 | 占比最少的类别的比例（如 0.01 表示极度不平衡）。 |
| 30 | **ClassProbabilityMax** | 最大类概率 | 占比最多的类别的比例（多数类基准准确率）。 |
| 31 | **ClassProbabilityMean** | 平均类概率 | 所有类别概率的均值。 |
| 32 | **ClassProbabilitySTD** | 类概率标准差 | 衡量类别分布的不平衡程度。 |
| 33 | **SymbolsMin** | 最小分类取值数 | 所有类别特征中，包含唯一值最少的那个特征的取值数（如二值特征）。 |
| 34 | **SymbolsMax** | 最大分类取值数 | 所有类别特征中，包含唯一值最多的那个特征的取值数（如 ID 类特征）。 |
| 35 | **SymbolsMean** | 平均分类取值数 | 平均每个类别特征有多少个不同的取值。 |
| 36 | **SymbolsSTD** | 分类取值数标准差 | 类别特征之间复杂度的差异。 |
| 37 | **SymbolsSum** | 分类取值总和 | 如果对所有类别特征做 One-Hot 编码，总共会产生的特征列数。 |

---

## 二、Landmarking 元特征 (6个)

这些特征通过在数据集上运行简单的机器学习算法（通常使用 5 折交叉验证）来获取其准确率性能。它们能捕捉数据集中更深层次的结构信息，例如是否线性可分。

*注意：这些特征在某些预计算文件中可能未包含。*

| 序号 | 特征名称 | 使用算法 | 物理含义/作用 |
| :--- | :--- | :--- | :--- |
| 1 | **LandmarkLDA** | 线性判别分析 (LDA) | 衡量数据的线性可分性。如果得分高，说明线性模型可能表现较好。 |
| 2 | **LandmarkNaiveBayes** | 朴素贝叶斯 (Naive Bayes) | 衡量特征之间的独立性假设是否成立。 |
| 3 | **LandmarkDecisionTree** | 决策树 (CART) | 衡量数据是否适合树模型，以及是否存在非线性交互。 |
| 4 | **LandmarkDecisionNodeLearner** | 单层决策树 (Decision Stump) | 基于信息增益的最佳单次分裂性能，衡量是否存在单一强特征。 |
| 5 | **LandmarkRandomNodeLearner** | 随机单层决策树 | 随机选择分裂属性的性能，作为基准对照。 |
| 6 | **Landmark1NN** | 1-最近邻 (1-Nearest Neighbor) | 衡量数据的局部结构和噪声水平。1NN 误差通常是贝叶斯误差率的上界。 |

---
*文档生成时间：2025-12-28*
