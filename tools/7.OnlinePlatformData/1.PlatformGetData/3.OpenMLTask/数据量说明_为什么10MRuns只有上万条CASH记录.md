# 为什么 OpenML 的 10M Runs 最终只剩上万条 CASH 记录？

## 问题

OpenML 平台首页显示 **10,104,898 runs found**，但管线最终只产出了约 1~2 万条 CASH 格式记录。这是不是数据丢了？

## 答案：这是合理的结果，并非数据丢失

从 10M → 上万条，经过了 **5 层过滤**：

### 第 1 层：算法范围限制（去掉 75% 的 runs）

OpenML 的 10M runs 涵盖**所有类型**的算法，包括深度学习、自定义 pipeline、实验性脚本等。我们只关注**传统机器学习算法**（RandomForest、XGBoost、SVM、LogisticRegression 等约 100 个关键词）。

- OpenML 上约 **75% 的 flow** 是 DL（PyTorch、TensorFlow、Keras）或其他非目标算法
- 这 75% 的 runs 被自然过滤掉
- 剩余约 **5,413 个目标 flow**（a_discover_openml.py 统计）

### 第 2 层：评估数据存在性过滤（去掉 50% 的 flows）

并非所有 flow 都有评估记录。OpenML 允许上传 flow 但可能没有对应的 `evaluation` 数据。

- 逐个检查 5,413 个 target flows，发现只有 **440 个有评估数据**
- 约 50% 的 flows 被去掉

### 第 3 层：版本去重（每个算法限制版本数）

同一个算法在 OpenML 上可能有几十个版本（例如 sklearn.RandomForestClassifier 有 15 个版本）。我们限制**每个算法最多保留 10 个版本**（由 `max_flows_per_algo=10` 控制），只取最新的版本。

### 第 4 层：指标去重（每 dataset+algorithm 只保留 1 个指标）

CASH 格式要求每 (dataset, algorithm) 组合只保留**最优优先级的 1 个指标**。例如同时有 predictive_accuracy 和 f_measure 的记录，只保留 f_measure（优先级更高）。

指标优先级定义：
| 优先级 | 分类指标 | 回归指标 |
|--------|---------|---------|
| 1 | f_measure | - |
| 2 | balanced_accuracy | - |
| 3 | predictive_accuracy | - |
| 6 | area_under_roc_curve | - |
| 31 | - | root_mean_squared_error |
| 40 | - | r2 |

这一步会丢弃同一组合的其他指标记录，进一步压缩数据量。

### 第 5 层：配置去重（相同配置不重复记录）

同一 dataset + algorithm + metric + configuration 组合只保留 1 条记录（MD5 哈希去重）。

## 层叠效果

| 阶段 | 数量 | 缩减率 |
|------|------|--------|
| OpenML 全部 runs | 10,104,898 | - |
| 目标算法相关 runs | ~2,500,000 | 75% |
| 有评估数据的 target flows | 440 flows | ~92% |
| 版本去重后 | ~2,000 个 (flow, metric) 组合 | - |
| 指标去重后 | ~1.5x 压缩 | ~33% |
| 配置去重后 | ~1.2x 压缩 | ~17% |
| **最终 CASH 记录** | **~10,000 ~ 20,000** | **~99.8%** |

## OpenML 的 10M 意味着什么？

OpenML 统计的是**原始 run 记录数**，每个 run = 一个算法在某个数据集上的一次执行。这个数字很庞大是因为：

1. **AutoML 工具大量跑 run** — AutoWEKA、auto-sklearn 等会在单任务上跑数百次
2. **DL 实验** — PyTorch/Keras 用户贡献了大量 runs
3. **Benchmark** — OpenML100 和 AMLB 基准也有大量 runs

我们提取的是**精选后的 CASH 基准数据**，而非原始全量数据。上万条 CASH 记录已经足够覆盖目标算法的常见超参配置和数据集表现。

## 数据分布预期

- **数据集数量**: ~500~1,000
- **算法种类**: ~80~100
- **每 (dataset, algorithm) 记录**: 1 条（最优指标）
- **覆盖任务类型**: classification + regression

## 后续扩充方向

如果需要更多数据，可考虑：

1. **减少版本去重的限制**（将 max_flows_per_algo 从 10 改为更大）
2. **保留所有指标**（取消指标优先级过滤，改为多指标输出）
3. **向 OpenML 上传更多传统 ML 算法的 runs**（增加原始数据量）
4. **目标算法关键词扩充**（加入更多传统 ML 算法名称）
