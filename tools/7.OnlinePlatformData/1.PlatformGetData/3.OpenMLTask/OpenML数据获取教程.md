# OpenML 数据获取教程 — 面向 CASH 研究

## 目录

1. [OpenML 与 CASH 数据需求](#1-openml-与-cash-数据需求)
2. [环境配置](#2-环境配置)
3. [OpenML 数据模型](#3-openml-数据模型)
4. [核心 API 使用](#4-核心-api-使用)
5. [数据获取策略](#5-数据获取策略)
6. [批量获取大规模数据](#6-批量获取大规模数据)
7. [常见问题与注意事项](#7-常见问题与注意事项)
8. [附录：代码模板](#8-附录代码模板)

---

## 1. OpenML 与 CASH 数据需求

### 1.1 CASH 核心四元组

CASH (Combined Algorithm Selection and Hyperparameter Optimization) 研究的核心数据需求是：

```
(dataset, algorithm, hyperparameters, performance)
```

每个元素对应：
- **dataset**: 表格数据集，分类或回归问题
- **algorithm**: 具体 ML 算法（如 SVM、RandomForest、XGBoost）
- **hyperparameters**: 算法超参数配置（如 `C=1.0, gamma=0.1`）
- **performance**: 评估指标值（如 accuracy、RMSE）

### 1.2 为什么选择 OpenML

| 维度 | OpenML | 其他来源 |
|------|--------|---------|
| 数据量 | 百万级 runs | AMLB 仅万级 |
| 算法粒度 | 具体算法 + 超参数 | AMLB 是框架级配置 |
| 覆盖范围 | 10000+ 数据集 | HPO-Bench 仅几十个 |
| 数据结构化 | 原生结构化，无需提取 | 论文数据需手动整理 |
| API 可访问性 | Python API，直接可读 | 部分需申请权限 |

### 1.3 数据规模预估

截至 2026 年 7 月 OpenML 数据情况：

| 类别 | 数量 |
|------|------|
| 总数据集 | ~6,400 个 |
| 监督分类任务 | ~5,576 个 |
| 监督回归任务 | ~3,086 个 |
| 总 Flows（算法/流程） | ~123,719 个 |
| sklearn 系列 flows | ~10,824 个 |
| XGBoost flows | ~68 个 |
| LightGBM flows | ~6 个 |

> **注意**: 上述数据是从 OpenML API 在线查询的结果。实际可用的有效 run 数量取决于过滤条件。通过合理过滤（分类/回归任务 + 传统 ML 算法 + 有效的评估结果），预计可提取 **50k-200k 条 CASH 可用记录**。

---

## 2. 环境配置

### 2.1 安装 openml Python 包

```bash
# 使用 pip 安装
pip install openml

# 使用 conda
conda install -c conda-forge openml
```

### 2.2 验证安装

```python
import openml
print(openml.__version__)
# 应输出类似 0.15.1

# 测试 API 连通性
tasks = openml.tasks.list_tasks(output_format='dataframe', size=5)
print(tasks[['tid', 'name', 'task_type']].head())
```

### 2.3 可选：配置本地缓存

OpenML 默认在 `~/.openml/` 下缓存数据。可通过环境变量配置：

```bash
export OPENML_CACHE_DIR=/path/to/cache
```

---

## 3. OpenML 数据模型

理解 OpenML 数据模型是高效获取数据的关键。

```
┌─────────────┐     ┌───────────┐     ┌──────────┐
│  Dataset     │────>│  Task     │────>│  Run     │
│ (数据集)     │     │ (任务)    │     │ (运行)   │
└─────────────┘     └───────────┘     └──────────┘
                      │                 │
                      │                 ├──> Evaluation (评估结果)
                      │                 │    - predictive_accuracy
                      │                 │    - area_under_roc_curve
                      │                 │    - root_mean_squared_error
                      │                 │    - r2, etc.
                      │                 │
                      │                 └──> Setup (配置)
                      │                      └──> Hyperparameters
                      │
                      └──> Flow (算法/流程)
                           - sklearn.svm.SVC
                           - xgboost
                           - custom pipeline
```

### 3.1 核心对象

| 对象 | 说明 | CASH 对应 |
|------|------|----------|
| **Dataset** | 数据集，包含特征矩阵和目标变量 | `dataset` |
| **Task** | 任务定义（数据集 + 目标列 + 评估过程 + 交叉验证折数） | `problem` |
| **Flow** | 算法/流程定义（如 sklearn.svm.SVC） | `algorithm` |
| **Run** | 一次运行记录（某 Flow 在某 Task 上的执行） | — |
| **Setup** | 运行的完整超参数设置 | `hyperparameters` |
| **Evaluation** | 评估指标值（accuracy, AUC, RMSE 等） | `performance` |

### 3.2 关键关系

- 一个 **Dataset** 可以对应多个 **Task**（不同的 train/test split 方式）
- 一个 **Task** + 一个 **Flow** = 一个 **Run**
- 一个 **Run** 对应一个 **Setup**（该运行的超参数）
- 一个 **Run** 有多个 **Evaluation**（不同指标的评估值）
- **Setup** 包含该 Flow 所有超参数的键值对

---

## 4. 核心 API 使用

### 4.1 获取 Tasks（任务列表）

```python
import openml

# 获取所有任务（返回 DataFrame）
tasks = openml.tasks.list_tasks(output_format='dataframe')

# 过滤监督分类任务
cls_tasks = tasks[tasks['task_type'] == 'Supervised Classification']
print(f"分类任务数: {len(cls_tasks)}")

# 过滤监督回归任务
reg_tasks = tasks[tasks['task_type'] == 'Supervised Regression']
print(f"回归任务数: {len(reg_tasks)}")
```

**重要列说明**:

| 列名 | 说明 |
|------|------|
| `tid` | Task ID（唯一标识） |
| `did` | Dataset ID |
| `name` | 数据集名称 |
| `task_type` | 任务类型 |
| `NumberOfInstances` | 样本数 |
| `NumberOfFeatures` | 特征数 |
| `NumberOfClasses` | 分类数（仅分类任务） |
| `estimation_procedure` | 评估过程 ID |

### 4.2 获取 Flows（算法列表）

```python
import openml

# 获取所有 flows
flows = openml.flows.list_flows(output_format='dataframe')

# 按算法类型过滤（常用传统 ML）
ml_keywords = {
    'RandomForest': 'sklearn.ensemble.forest',
    'SVC': 'sklearn.svm',
    'LogisticRegression': 'sklearn.linear_model',
    'DecisionTree': 'sklearn.tree',
    'KNeighbors': 'sklearn.neighbors',
    'GradientBoosting': 'sklearn.ensemble.gradient_boosting',
    'XGBoost': 'xgboost',
    'LightGBM': 'lightgbm',
}

for name, keyword in ml_keywords.items():
    matched = flows[flows['full_name'].str.contains(keyword, case=False, na=False)]
    print(f"{name}: {len(matched)} flows")
```

### 4.3 获取 Evaluations（评估结果）

这是获取 CASH 性能数据的主要 API：

```python
# 获取指定 flow 的所有评估结果
evals = openml.evaluations.list_evaluations(
    function='predictive_accuracy',  # 评估指标
    flows=[flow_id],                  # 按 flow 过滤
    size=10000,                       # 一次最多取 10000 条
    offset=0,                         # 分页偏移
    output_format='dataframe',
    sort_order='desc'
)

# 常用评估指标
# 分类: 'predictive_accuracy', 'area_under_roc_curve', 'f_measure', 'log_loss'
# 回归: 'root_mean_squared_error', 'r2', 'mean_absolute_error'
```

### 4.4 获取 Evaluations + Setups（含超参数）

使用 `list_evaluations_setups` 可以在一次调用中同时获取评估结果和超参数。注意：该模式只支持**单个 flow** 查询。

```python
# 获取含超参数的评估结果（仅支持单个 flow_id）
evals_with_params = openml.evaluations.list_evaluations_setups(
    function='predictive_accuracy',
    flows=[flow_id],
    size=10000,
    output_format='dataframe',
    parameters_in_separate_columns=True  # 超参展开为独立列
)
```

`parameters_in_separate_columns=True` 会将该 flow 的所有超参数展开为 DataFrame 的独立列，便于直接分析。

### 4.5 获取 Run 详细信息

```python
# 获取单个 run 的详细信息
run = openml.runs.get_run(run_id)
print(f"Task ID: {run.task_id}")
print(f"Flow ID: {run.flow_id}")
print(f"Setup ID: {run.setup_id}")

# 获取超参数
setup = openml.setups.get_setup(run.setup_id)
for param in setup.parameters:
    print(f"{param.name} = {param.value}")
```

### 4.6 获取数据集信息

```python
# 获取数据集详情
dataset = openml.datasets.get_dataset(dataset_id)
print(f"名称: {dataset.name}")
print(f"特征数: {dataset.features}")
print(f"行数: {len(dataset.get_data()[0])}")
print(f"是否表格数据: {'表格' if dataset.is_classification else '其他'}")
```

---

## 5. 数据获取策略

### 5.1 策略一：按重点 Flow 获取（推荐）

选择最常用的传统 ML 算法 flow，逐一获取其评估结果（含超参数）。这是**最高效**的方式。

```python
TRADITIONAL_ML_FLOWS = {
    # flow_id: (算法名, 适用任务)
    2629: ("RandomForest", "分类"),   # sklearn.ensemble.forest.RandomForestClassifier(8)
    3413: ("SVC", "分类"),             # sklearn.svm.classes.SVC(1)
    2856: ("LogisticRegression", "分类"),  # sklearn.linear_model.logistic.LogisticRegression(1)
    3404: ("DecisionTree", "分类"),    # sklearn.tree.tree.DecisionTreeClassifier(1)
    3442: ("KNeighbors", "分类"),      # sklearn.neighbors.classification.KNeighborsClassifier(2)
    3431: ("GradientBoosting", "分类"), # sklearn.ensemble.gradient_boosting.GradientBoostingClassifier(1)
    6056: ("LightGBM", "分类"),        # lightgbm.sklearn.LGBMClassifier(1)
    1849: ("XGBoost", "分类"),         # classif.xgboost(2)
}

for flow_id, (name, task_type) in TRADITIONAL_ML_FLOWS.items():
    try:
        evals = openml.evaluations.list_evaluations_setups(
            function='predictive_accuracy',
            flows=[flow_id],
            size=10000,
            output_format='dataframe',
            parameters_in_separate_columns=True
        )
        print(f"{name} (flow {flow_id}): {len(evals)} 条记录")
    except Exception as e:
        print(f"{name}: {e}")
```

### 5.2 策略二：按 Study 获取（针对特定 Benchmark）

OpenML Study 是预定义的任务集合。AMLB 使用的 Study：

```python
# AMLB 分类套件: Study 271（71 个分类任务）
# AMLB 回归套件: Study 269（33 个回归任务）

suite = openml.study.get_suite(271)  # 分类套件
task_ids = suite.tasks  # 获取任务 ID 列表

# 获取这些任务上的评估结果
for tid in task_ids[:5]:  # 先试前 5 个
    evals = openml.evaluations.list_evaluations(
        function='predictive_accuracy',
        tasks=[tid],
        size=100,
        output_format='dataframe'
    )
    print(f"Task {tid}: {len(evals)} 次运行")
```

### 5.3 策略三：按 Dataset 维度获取（补全数据）

按数据集维度获取所有算法在该数据集上的运行结果：

```python
# 筛选大、中、小三种规模的数据集
# 小: < 1000 行, 中: 1000-10000 行, 大: > 10000 行
task_info = tasks[tasks['task_type'].isin(['Supervised Classification', 'Supervised Regression'])]

# 获取每个 task 的部分 runs
selected_tasks = task_info.head(20)['tid'].tolist()

for tid in selected_tasks:
    evals = openml.evaluations.list_evaluations(
        function='predictive_accuracy',
        tasks=[tid],
        size=200,
        output_format='dataframe'
    )
    # 提取 CASH 四元组
    for _, row in evals.iterrows():
        cash_record = {
            'task_id': row['task_id'],
            'data_name': row.get('data_name', ''),
            'algorithm': row.get('flow_name', ''),
            'flow_id': row.get('flow_id'),
            'setup_id': row.get('setup_id'),
            'performance': row.get('value'),
        }
```

### 5.4 策略四：全面扫描（最高覆盖）

组合使用上述策略，大规模并行获取：

```
Phase 1: 获取所有分类/回归任务列表
Phase 2: 对每个任务，获取该任务上所有传统 ML 算法的评估结果
Phase 3: 通过 Setup API 补全超参数
Phase 4: 转换为 CASH 标准格式
```

---

## 6. 批量获取大规模数据

### 6.1 分页策略

`list_evaluations` 默认一次返回最多 10000 条。对于流量大的 flow，需要分页：

```python
def fetch_all_evaluations(function, flow_id, batch_size=10000, max_records=100000):
    """批量获取评估结果，支持分页"""
    all_data = []
    offset = 0

    while offset < max_records:
        batch = openml.evaluations.list_evaluations(
            function=function,
            flows=[flow_id],
            size=batch_size,
            offset=offset,
            output_format='dataframe',
            sort_order='asc'
        )
        if batch.empty:
            break
        all_data.append(batch)
        offset += len(batch)
        print(f"  已获取 {offset} 条...")

    return pd.concat(all_data, ignore_index=True)
```

### 6.2 批量获取超参数

对于大量 run，批量获取 setup 避免逐个请求：

```python
def batch_get_setups(setup_ids, batch_size=100):
    """批量获取 setup 的超参数"""
    all_params = []
    for i in range(0, len(setup_ids), batch_size):
        batch = setup_ids[i:i+batch_size]
        for sid in batch:
            try:
                setup = openml.setups.get_setup(sid)
                params = {p.name: p.value for p in setup.parameters}
                all_params.append({'setup_id': sid, 'parameters': params})
            except Exception:
                all_params.append({'setup_id': sid, 'parameters': {}})
    return pd.DataFrame(all_params)
```

### 6.3 超时与重试机制

由于 OpenML API 响应较慢（部分查询可能 >60s），建议添加重试：

```python
import time
from functools import wraps

def retry_on_timeout(max_retries=3, delay=5):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt < max_retries - 1:
                        print(f"  第 {attempt+1} 次失败: {e}，{delay}s 后重试...")
                        time.sleep(delay)
                    else:
                        print(f"  已失败 {max_retries} 次，跳过")
                        return None
        return wrapper
    return decorator

@retry_on_timeout(max_retries=3, delay=10)
def safe_get_evaluations(function, flow_id, size=10000):
    return openml.evaluations.list_evaluations(
        function=function,
        flows=[flow_id],
        size=size,
        output_format='dataframe'
    )
```

### 6.4 缓存策略

避免重复请求，使用本地缓存：

```python
import json
from pathlib import Path

CACHE_DIR = Path("./openml_cache")
CACHE_DIR.mkdir(exist_ok=True)

def cached_get_evaluations(function, flow_id, force_refresh=False):
    cache_file = CACHE_DIR / f"evals_{function}_flow{flow_id}.json"

    if cache_file.exists() and not force_refresh:
        return pd.read_json(cache_file)

    evals = openml.evaluations.list_evaluations(
        function=function,
        flows=[flow_id],
        size=10000,
        output_format='dataframe'
    )
    evals.to_json(cache_file, orient='records')
    return evals
```

### 6.5 并行获取策略

使用多线程加速大规模数据采集：

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def fetch_flow_data(flow_id, flow_name):
    """采集单个 flow 的所有评估数据"""
    evals = openml.evaluations.list_evaluations(
        function='predictive_accuracy',
        flows=[flow_id],
        size=10000,
        output_format='dataframe'
    )
    if not evals.empty:
        evals['algorithm'] = flow_name
        evals['flow_id'] = flow_id
    return evals

# 并行获取多个 flow 的数据
FLOW_IDS = {2629: "RandomForest", 3413: "SVC", 2856: "LogisticRegression", 1849: "XGBoost"}

all_results = []
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = {executor.submit(fetch_flow_data, fid, fname): fname
               for fid, fname in FLOW_IDS.items()}

    for future in as_completed(futures):
        result = future.result()
        if result is not None and not result.empty:
            all_results.append(result)
            print(f"{futures[future]}: {len(result)} 条记录")

final_df = pd.concat(all_results, ignore_index=True)
```

---

## 7. 常见问题与注意事项

### 7.1 API 响应慢

- OpenML 服务器在荷兰，国内访问可能较慢
- 建议使用**本地缓存**，避免重复请求
- 合理设置 `size` 参数（默认 10000 条够用就不要再大）
- 部分查询可能超时（>60s），建议添加重试机制

### 7.2 Flow ID 版本问题

同一算法可能有多个 Flow ID（不同版本）。例如：

```
flow_id  full_name
2629     sklearn.ensemble.forest.RandomForestClassifier(8)  ← uploader=869
2638     sklearn.ensemble.forest.RandomForestClassifier(9)  ← uploader=2
```

建议：
- 优先使用 uploader=869（AMLB 团队）的数据，质量可靠
- 使用社区数据时注意评估标准是否一致
- 不同版本的 flow 超参数可能不同

### 7.3 评估指标统一

不同 run 可能使用不同的评估指标。转换为 CASH 格式时需统一：

- **分类**: 统一为 `predictive_accuracy`（0-1 之间，越大越好）
  - 或 `neg_log_loss`（负对数损失，越大越好，与优化方向一致）
- **回归**: 统一为 `neg_root_mean_square_error`（越大越好）
  - 或 `r2`（决定系数，越大越好）

### 7.4 数据过滤建议

为得到高质量的 CASH 数据，建议按以下标准过滤：

```python
def filter_for_cash(df):
    """过滤高质量 CASH 可用数据"""
    # 1. 排除非表格数据（如图像、文本等）
    # 通过 NumberOfFeatures 判断，避免高维稀疏数据
    df = df[(df['NumberOfFeatures'] >= 3) & (df['NumberOfFeatures'] <= 10000)]

    # 2. 排除过小数据集（< 100 行）和过大数据集（> 1M 行）
    df = df[(df['NumberOfInstances'] >= 100) & (df['NumberOfInstances'] <= 1000000)]

    # 3. 排除深度学习类算法
    dl_keywords = ['tensorflow', 'keras', 'pytorch', 'neural_network',
                   'multilayer_perceptron', 'deeplearning']
    for kw in dl_keywords:
        df = df[~df['flow_name'].str.contains(kw, case=False, na=False)]

    # 4. 只保留分类和回归任务
    df = df[df['task_type'].isin(['Supervised Classification', 'Supervised Regression'])]

    return df
```

### 7.5 已知限制

| 限制 | 说明 | 应对 |
|------|------|------|
| API 速率限制 | 无官方限流，但频繁请求可能导致延迟 | 添加 0.5-1s 间隔 |
| 超参数覆盖 | 部分旧 run 未记录完整超参数 | 跳过 setup_id 为空的记录 |
| 评估指标差异 | 不同 flow/uploader 使用不同评估过程 | 统一转换为标准指标 |
| 数据质量 | 社区提交的数据可能有误 | 建议交叉验证极端值 |

---

## 8. 附录：代码模板

### 8.1 完整数据获取流程

```python
#!/usr/bin/env python3
"""
OpenML → CASH 数据获取完整流程
"""
import openml
import pandas as pd
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# ===================== 配置 =====================
OUTPUT_DIR = Path("./cash_openml_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# 目标算法 Flows（传统 ML，重点关注）
TARGET_FLOWS = {
    # 分类算法
    2629: ("RandomForest", "cls", 869),      # sklearn RF from AMLB
    3413: ("SVC", "cls", 869),                # sklearn SVC from AMLB
    2856: ("LogisticRegression", "cls", 1140), # sklearn LR
    3404: ("DecisionTree", "cls", 2),         # sklearn DT
    3442: ("KNeighbors", "cls", 1046),        # sklearn KNN
    3431: ("GradientBoosting", "cls", 1035),  # sklearn GBDT
    1849: ("XGBoost", "cls", None),           # XGBoost
    6056: ("LightGBM", "cls", None),          # LightGBM
}

# 评估指标
METRICS = {
    'cls': 'predictive_accuracy',
    'reg': 'r2',
}


# ===================== 获取数据 =====================

def fetch_flow_evaluations(flow_id, flow_name, task_type, metric, batch_size=10000):
    """获取单个 flow 的评估数据"""
    evals = openml.evaluations.list_evaluations(
        function=metric,
        flows=[flow_id],
        size=batch_size,
        output_format='dataframe',
    )
    if evals.empty:
        return pd.DataFrame()

    evals['algorithm'] = flow_name
    evals['flow_id'] = flow_id
    evals['task_type'] = task_type
    return evals


def main():
    all_data = []

    # Step 1: 并行获取各算法评估结果
    print("=" * 60)
    print("Step 1: 获取算法评估结果")
    print("=" * 60)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {}
        for flow_id, (name, task_type, uploader) in TARGET_FLOWS.items():
            metric = METRICS[task_type]
            futures[executor.submit(fetch_flow_evaluations,
                                     flow_id, name, task_type, metric)] = name

        for future in as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
                if not result.empty:
                    all_data.append(result)
                    print(f"  ✅ {name}: {len(result)} 条记录")
                else:
                    print(f"  ⚠️ {name}: 无数据")
            except Exception as e:
                print(f"  ❌ {name}: 失败 - {e}")

    if not all_data:
        print("未获取到任何数据，退出")
        return

    df = pd.concat(all_data, ignore_index=True)
    print(f"\n共获取 {len(df)} 条原始记录")

    # Step 2: 获取超参数（通过 setup_id 批量获取）
    print("\n" + "=" * 60)
    print("Step 2: 获取超参数信息")
    print("=" * 60)

    setup_ids = df['setup_id'].unique()
    print(f"共 {len(setup_ids)} 个唯一 setup 需要获取")

    param_records = []
    for i, sid in enumerate(setup_ids):
        if i % 50 == 0:
            print(f"  进度: {i}/{len(setup_ids)}")
        try:
            setup = openml.setups.get_setup(sid)
            params = {p.name: p.value for p in setup.parameters}
            param_records.append({'setup_id': sid, 'parameters': json.dumps(params)})
        except Exception:
            param_records.append({'setup_id': sid, 'parameters': '{}'})
        time.sleep(0.1)  # 避免请求过快

    param_df = pd.DataFrame(param_records)

    # Step 3: 合并数据，转换为 CASH 格式
    print("\n" + "=" * 60)
    print("Step 3: 转换为 CASH 格式")
    print("=" * 60)

    df = df.merge(param_df, on='setup_id', how='left')

    cash_records = []
    for _, row in df.iterrows():
        cash_records.append({
            'problem_id': f"openml_task_{row['task_id']}",
            'dataset': row.get('data_name', ''),
            'task_id': row['task_id'],
            'algorithm': row['algorithm'],
            'flow_id': row['flow_id'],
            'hyperparameters': row.get('parameters', '{}'),
            'performance': row.get('value'),
            'metric': row.get('function', METRICS[row['task_type']]),
            'setup_id': row.get('setup_id'),
            'data_id': row.get('data_id'),
        })

    cash_df = pd.DataFrame(cash_records)
    output_file = OUTPUT_DIR / 'cash_openml_data.csv'
    cash_df.to_csv(output_file, index=False)
    print(f"已保存 {len(cash_df)} 条 CASH 格式数据到 {output_file}")

    # Step 4: 输出统计
    print("\n" + "=" * 60)
    print("数据统计摘要")
    print("=" * 60)
    print(f"唯一算法: {cash_df['algorithm'].nunique()}")
    print(f"唯一任务: {cash_df['task_id'].nunique()}")
    print(f"唯一数据集: {cash_df['dataset'].nunique()}")
    print(f"总记录数: {len(cash_df)}")
    print(f"性能范围: {cash_df['performance'].min():.4f} - {cash_df['performance'].max():.4f}")
    print(f"含超参数比例: {cash_df['hyperparameters'].apply(lambda x: x != '{}').mean():.1%}")


if __name__ == '__main__':
    main()
```

### 8.2 CASH 格式转换函数

```python
def to_cash_format(evals_df, hyperparams_df=None):
    """
    将 OpenML evaluations 转换为 CASH 标准格式

    CASH 输出 Schema:
    - problem_id: str       ← 问题唯一标识
    - dataset: str          ← 数据集名称
    - task_id: int          ← OpenML Task ID
    - algorithm: str        ← 算法名称（如 RandomForest、SVC）
    - flow_id: int          ← OpenML Flow ID
    - hyperparameters: str  ← JSON 字符串，超参数键值对
    - performance: float    ← 评估指标值
    - metric: str           ← 评估指标名称
    - setup_id: int         ← OpenML Setup ID
    - source: str           ← 固定为 'openml'
    """
    records = []
    for _, row in evals_df.iterrows():
        params = '{}'
        if hyperparams_df is not None and 'setup_id' in row:
            matched = hyperparams_df[hyperparams_df['setup_id'] == row['setup_id']]
            if not matched.empty:
                params = matched.iloc[0]['parameters']

        records.append({
            'problem_id': f"openml_task_{row['task_id']}",
            'dataset': row.get('data_name', ''),
            'task_id': row['task_id'],
            'algorithm': row.get('algorithm') or row.get('flow_name', ''),
            'flow_id': row.get('flow_id'),
            'hyperparameters': params,
            'performance': row.get('value'),
            'metric': row.get('function', 'predictive_accuracy'),
            'setup_id': row.get('setup_id'),
            'source': 'openml',
        })

    return pd.DataFrame(records)
```

---

## 附录：OpenML API 参考速查

### 数据获取 API

| 函数 | 作用 | 关键参数 |
|------|------|---------|
| `openml.tasks.list_tasks()` | 获取任务列表 | `task_type`, `tag`, `size`, `offset` |
| `openml.flows.list_flows()` | 获取算法/流程列表 | `tag`, `uploader`, `size`, `offset` |
| `openml.evaluations.list_evaluations()` | 获取评估结果 | `function`, `flows`, `tasks`, `size`, `offset` |
| `openml.evaluations.list_evaluations_setups()` | 获取含超参的评估结果 | `function`, `flows`, `parameters_in_separate_columns` |
| `openml.runs.list_runs()` | 获取运行列表 | `task`, `flow`, `uploader`, `tag`, `size`, `offset` |
| `openml.runs.get_run(run_id)` | 获取单次运行详情 | `run_id` |
| `openml.setups.get_setup(setup_id)` | 获取超参数配置 | `setup_id` |
| `openml.datasets.get_dataset(did)` | 获取数据集详情 | `did` |

### 过滤参数

| 参数 | 示例 | 效果 |
|------|------|------|
| `function='predictive_accuracy'` | 按评估指标过滤 | 只返回该指标的评估 |
| `flows=[2629, 3413]` | 按算法过滤 | 只返回这些算法的 runs |
| `tasks=[2073, 3945]` | 按任务过滤 | 只返回这些任务的 runs |
| `uploaders=[869]` | 按上传者过滤 | 只返回特定团队的结果 |
| `tag='OpenML100'` | 按标签过滤 | 只返回打了标签的结果 |
| `study=271` | 按 Study 过滤 | 只返回该 Study 包含的任务 |
| `size=10000, offset=0` | 分页控制 | 控制返回数量和偏移 |

---

*文档版本: v1.0 | 更新日期: 2026-07-17*
*环境: openml Python package >= 0.15.0*
