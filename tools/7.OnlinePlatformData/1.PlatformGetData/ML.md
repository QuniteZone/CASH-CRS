# OpenML 平台数据对 CASH 知识库的价值评估

## 1. 背景

在放弃 Kaggle 数据源后，我们将重点转向 OpenML。OpenML 是一个开放的机器学习研究平台，专注于系统化的实验数据共享。与 Kaggle 不同，OpenML 的设计初衷就是支持元学习（Meta-Learning）和 AutoML 研究，与 CASH 知识库的需求天然匹配。

---

## 2. 为什么 OpenML 比 Kaggle 更适合 CASH

### 2.1 设计理念的根本差异

| 维度 | Kaggle ❌ | OpenML ✅ |
|------|----------|-----------|
| 定位 | 竞赛平台（预测精度竞赛） | **实验数据共享平台**（研究） |
| 数据类型 | 竞赛专用数据 | **结构化的 Run 记录** |
| 配置来源 | Notebook 中零散的手工调参 | **系统化的算法搜索** |
| 可获取性 | API 有限制，需爬取+LLM 提取 | **提供完善的 REST API + Python SDK** |
| 数据质量 | 依赖 LLM 提取的完整性 | **直接读取参数设置，无中间损耗** |

### 2.2 数据量与可扩展性

OpenML 拥有百万级的 Run 记录，每条 Run 包含完整的：

```
(数据集, 算法, 超参数字典, 评估分数, 评估流程)
```

| 数据源 | 预估配置量级 | 获取难度 | 质量 |
|--------|:----------:|:--------:|:----:|
| Kaggle（已放弃） | 0（有效产出为零） | 高 | 不可控 |
| **OpenML** | **50k-200k** | **低** | **结构化可用** |

### 2.3 关键数据来源

#### A. AutoML Benchmark（AMLB）

AMLB 是一个系统化的 AutoML 框架评测基准，覆盖：

| 版本 | 分类任务 | 回归任务 | AutoML 框架 |
|:----:|:--------:|:--------:|:-----------:|
| 2019 | 39 | 0 | 4（auto-sklearn, Auto-WEKA, TPOT, H2O） |
| 2024 | **71** | **33** | **9**（新增 AutoGluon, FLAML, LightAutoML, MLJAR, GAMA） |

9 个 AutoML 框架在 104 个数据集上的 10 折交叉验证结果，构成了一个高质量的配置-性能映射库。这些框架在运行时搜索了广泛的算法空间，包括 XGBoost、LightGBM、CatBoost、RandomForest、sklearn 全系列等传统 ML 算法。

#### B. OpenML 社区 Run

OpenML 社区的研究者上传了大量的独立实验记录，覆盖数千个数据集和各种算法。

---

## 3. 数据获取方案

### 3.1 技术可行性

OpenML 提供了成熟的 Python SDK（`openml` 包），可以直接通过 API 获取结构化数据，**无需爬虫、无需 LLM 提取、无需评估管线**。

核心 API：

```python
import openml

# 获取 AMLB 基准的所有 Run
runs = openml.runs.list_runs(tag="amlb", size=10000)

# 获取单条 Run 的详细信息
run = openml.runs.get_run(run_id)
# run.parameter_settings  → 可直接使用的超参数字典
# run.evaluations         → 评估分数
# run.dataset_id          → 数据集标识
```

### 3.2 预期产出

每条 AMLB Run 可以直接映射到 CASH 知识库条目：

```
CASH Record:
  dataset_id    ← run.dataset_id（OpenML 数据集 ID）
  algorithm     ← run.parameter_settings 中的算法名
  configuration ← run.parameter_settings（超参数字典）
  score         ← run.evaluations 中的评估分数
```

**预估产出量**：
- AMLB 2019：39 数据集 × 4 框架 × 10 折 = ~1,560 条最优配置
- AMLB 2024：104 数据集 × 9 框架 × 10 折 = ~9,360 条最优配置
- 展开中间搜索过程：**数万到数十万条**

---

## 4. 与 CASH 知识库的匹配度

OpenML 的数据结构几乎与 CASH 知识库的 Schema 完全一致：

| CASH 知识库字段 | OpenML Run 对应字段 | 匹配度 |
|:--------------:|:-------------------:|:------:|
| `dataset_id` | `run.dataset_id` | ✅ 直接对应 |
| `algorithm` | `run.parameter_settings` 中的算法参数 | ✅ 直接解析 |
| `configuration` | `run.parameter_settings` | ✅ 结构化字典 |
| `performance_score` | `run.evaluations` | ✅ 结构化数值 |
| `task_type` | 从数据集元信息推断 | ✅ |
| `metric` | `run.evaluations` 中指定 | ✅ |

**零数据清洗成本**，无需像 Kaggle 一样处理 ZIP 编码、目标检测、预处理等问题。

---

## 5. 结论与建议

### 5.1 总体评价

| 评估项 | 评级 |
|:------:|:----:|
| 数据量 | ⭐⭐⭐⭐⭐（50k-200k） |
| 数据质量 | ⭐⭐⭐⭐⭐（结构化） |
| 获取难度 | ⭐⭐⭐⭐⭐（API 直读） |
| CASH 匹配度 | ⭐⭐⭐⭐⭐（天然匹配） |
| 维护成本 | ⭐⭐⭐⭐⭐（极低） |

### 5.2 行动建议

**OpenML 是目前所有候选数据源中优先级最高的**，建议立即推进：

1. **短期（1-2 周）**：实现 OpenML API 数据拉取管线，目标 50k+ 条配置
2. **中期**：补充 AutoML Benchmark 数据（AMLB 2024），扩展到 10 万级
3. **长期**：结合合成数据（Grid/Random Search）达到百万级

Kaggle 管线的教训（零有效产出、高维护成本）说明了一个根本原则：**CASH 知识库的数据源必须与 CASH 问题本身在数据结构上有天然对齐**，OpenML 正是这样的数据源。

---

*文档日期：2026-07-17*
*基于对 OpenML API、AMLB 基准和 CASH Schema 的分析*
