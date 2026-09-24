# AMLB（AutoML Benchmark）数据获取说明教程

## 目录

1. [概述](#1-概述)
2. [数据来源及可达性总览](#2-数据来源及可达性总览)
3. [方式A：OpenML API 程序化获取（推荐·已验证可用）](#3-方式aopenml-api-程序化获取推荐已验证可用)
4. [方式B：MinIO Bucket 直接下载（受限·需校内网络/VPN）](#4-方式bminio-bucket-直接下载受限需校内网络vpn)
5. [方式C：本地运行 AMLB 自行产出数据](#5-方式c本地运行-amlb-自行产出数据)
6. [数据格式详细说明](#6-数据格式详细说明)
7. [CASH 知识库数据提取指南](#7-cash-知识库数据提取指南)
8. [附录：参考资源](#8-附录参考资源)

---

## 1. 概述

### 1.1 AMLB 是什么

**AMLB（AutoML Benchmark）** 是一个开源、标准化、持续更新的 AutoML 系统评测基准，由 Pieter Gijsbers、Erin LeDell（H2O.ai 首席科学家）、Joaquin Vanschoren（OpenML 创始人）等人发起。

- **2019 版论文**：An Open Source AutoML Benchmark（39 个分类任务，4 个框架）
- **2024 版论文**：AMLB: an AutoML Benchmark（JMLR 2024, **71 个分类 + 33 个回归任务，9 个框架**）

### 1.2 对 CASH 知识库的价值

AMLB 运行时，每个框架在每个数据集上选中的**算法 + 超参数 + 最终得分**，恰好就是 CASH 知识库需要的数据。关键优势：

- **多样性**：没有任何框架在所有数据集上一致胜出，提供了丰富的（数据集，算法配置，性能）三元组
- **标准化**：所有结果使用相同的数据集划分（10 折交叉验证），可直接比较
- **覆盖广泛**：涵盖分类和回归，9 种不同搜索策略的 AutoML 框架

---

## 2. 数据来源及可达性总览

> ⚠️ **实测状态（2026-07-17）**

| 方式 | 来源 | 状态 | 说明 |
|------|------|------|------|
| **A** | OpenML API — AMLB 团队上传的结果 | ✅ **部分可用** | **117 条记录，6 框架，19 个任务**（2019 版 benchmark 数据） |
| **B** | OpenML API — 社区提交的评估 | ✅ **可用** | 大量单算法评估结果（WEKA、sklearn 等），非 AMLB 专属 |
| **C** | OpenML API — 任务定义和数据集 | ✅ **可用** | 104 个任务（71 分类 + 33 回归），完整数据和元数据 |
| **D** | MinIO `openml1.win.tue.nl` | ❌ **不可达** | 托管于 TU/e 校内，受 FortiWeb WAF 保护 |
| **E** | GitHub 仓库 | ❌ **不可达** | `github.com/openml/automlbenchmark` 当前网络不可达 |
| **F** | Zenodo | ❌ **无数据** | 未找到 AMLB 相关数据记录 |

### 2.1 关键发现

#### 发现1：部分 AMLB 结果在 OpenML 上可获取

AMLB 团队（uploader ID=869）在 OpenML 上上传了 **2019 版 benchmark 的部分结果**，通过以下 flow ID 可获取：

| Flow ID | 框架 | 评估记录数 |
|---------|------|-----------|
| 15509 | `automlbenchmark_autosklearn` | 26 |
| 16114 | `automlbenchmark_tpot` | 18 |
| 16115 | `automlbenchmark_h2oautoml` | 18 |
| 16116 | `automlbenchmark_autoweka` | 17 |
| 16118 | `automlbenchmark_randomforest` | 19 |
| 16119 | `automlbenchmark_tunedrandomforest` | 19 |
| **合计** | **6 个框架** | **117 条记录** |

这 **117 条评估记录** 已下载至本目录 `amlb_openml_evals.csv`。注意这是 **2019 版**（39 个任务中的 19 个），**不是 2024 版**（104 个任务）的完整数据。

#### 发现2：2024 版完整数据仍在 MinIO

AMLB 2024 论文中 **9 大 AutoML 框架 × 104 个数据集 × 10 折 CV** 的完整运行结果，**仅存储于 TU/e 校内 MinIO 存储桶**（openml1.win.tue.nl）。该服务器位于 **FortiWeb WAF** 之后，校外 HTTPS/HTTP 请求被防火墙拦截。

#### 发现3：社区数据丰富但非 AMLB 专属

OpenML API 可以正常获取大量社区提交的评估结果（来自 WEKA、sklearn 等单算法），但**不是** AMLB 团队运行 AutoML 框架得到的直接结果。

---

## 3. 方式A：OpenML API 程序化获取（推荐·已验证可用）

### 3.1 安装

```bash
# 使用项目 conda 环境
conda activate /home/qinguozhong/acmis_qgz/python_env/CASH31006_2
pip install openml
```

### 3.2 获取 AMLB Benchmark 套件

AMLB 在 OpenML 上注册了多个 Study（套件）：

| ID | 别名 | 内容 |
|----|------|------|
| 218 | `AutoML-Benchmark` | 原始 39 个分类任务（2019 版） |
| **271** | **`amlb-classification-all`** | **全量 71 个分类任务（2024 版）** |
| **269** | **`amlb-regression`** | **33 个回归任务（2024 版）** |
| 270 | `amlb-classification-more` | 扩展分类任务 |
| 293 | `AutoML-Benchmark-Train` | 元学习训练集 |

```python
import openml

# 获取 2024 版套件
cls_suite = openml.study.get_suite(271)   # 分类套件
reg_suite = openml.study.get_suite(269)   # 回归套件

print(f"分类任务数: {len(cls_suite.tasks)}")
print(f"回归任务数: {len(reg_suite.tasks)}")
print(f"分类任务 IDs: {cls_suite.tasks}")
print(f"回归任务 IDs: {reg_suite.tasks}")
```

### 3.3 获取任务元数据

```python
import openml
import pandas as pd

# 获取所有任务信息
tasks_info = openml.tasks.list_tasks(output_format='dataframe')

# 筛选 AMLB 分类任务
cls_suite = openml.study.get_suite(271)
cls_tasks = tasks_info[tasks_info['tid'].isin(cls_suite.tasks)]

# 关键列
print(cls_tasks[['tid', 'name', 'task_type', 'NumberOfInstances',
                 'NumberOfFeatures', 'NumberOfClasses']].head(10))
```

### 3.4 获取 AMLB 团队上传的评估结果（核心数据）

> ✅ **已验证可用**：AMLB 团队在 OpenML 上上传了部分 2019 版 benchmark 结果，覆盖 6 个框架 × 19 个任务（117 条记录）。

```python
import openml
import pandas as pd

# AMLB 团队上传的 flow ID（uploader=869）
amlb_flow_ids = {
    15509: "autosklearn",
    16114: "tpot",
    16115: "h2oautoml",
    16116: "autoweka",
    16118: "randomforest",
    16119: "tunedrandomforest",
}

# 获取所有评估结果
all_evals = []
for flow_id, fw_name in amlb_flow_ids.items():
    evals = openml.evaluations.list_evaluations(
        function="predictive_accuracy",
        flows=[flow_id],
        output_format="dataframe",
        size=100
    )
    if len(evals) > 0:
        evals["framework"] = fw_name
        all_evals.append(evals)
        print(f"{fw_name}: {len(evals)} evaluations")

if all_evals:
    df = pd.concat(all_evals, ignore_index=True)
    df.to_csv("amlb_openml_evals.csv", index=False)
    print(f"\nTotal: {len(df)} AMLB evaluations saved")

# 如需获取超参数信息
for flow_id in amlb_flow_ids:
    evals = openml.evaluations.list_evaluations_setups(
        function="predictive_accuracy",
        flows=[flow_id],
        output_format="dataframe",
        size=100,
        parameters_in_separate_columns=True
    )
    print(f"Flow {flow_id}: {len(evals)} evaluations with hyperparams")
```

### 3.5 获取社区提交的评估结果

OpenML 平台上还有大量社区提交的单算法评估结果（WEKA、sklearn 等），可作为补充数据源：

```python
import openml
import pandas as pd

# 获取分类套件
suite = openml.study.get_suite(271)

# 对前 10 个任务采样获取评估数据
sample_tasks = suite.tasks[:10]
all_evals = []

for tid in sample_tasks:
    try:
        evals = openml.evaluations.list_evaluations(
            function="predictive_accuracy",
            tasks=[tid],
            output_format="dataframe",
            size=200
        )
        if len(evals) > 0:
            evals["task_id"] = tid
            all_evals.append(evals)
        print(f"Task {tid}: {len(evals)} records")
    except Exception as e:
        print(f"Task {tid} failed: {e}")

if all_evals:
    df = pd.concat(all_evals, ignore_index=True)
    df.to_csv("amlb_community_evals.csv", index=False)
    print(f"Total: {len(df)} records, {df['flow_name'].nunique()} algorithms")
```

### 3.6 获取具体数据集

```python
# 获取某个任务的数据集
task = openml.tasks.get_task(2073)  # yeast 数据集
dataset = task.get_dataset()
X, y, categorical_indicator, attribute_names = dataset.get_data(
    target=dataset.default_target_attribute
)

print(f"Dataset: {dataset.name}")
print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
```

### 3.7 完整数据采集脚本

以下脚本已保存至同目录下（`cash_converter_example.py`），可直接运行：

```bash
conda run -p /home/qinguozhong/acmis_qgz/python_env/CASH31006_2 \
  python3 cash_converter_example.py
```

---

## 4. 方式B：MinIO Bucket 直接下载（受限·需校内网络/VPN）

### 4.1 数据地址

**主存储桶 URL**：`https://openml1.win.tue.nl/automlbenchmark2023/`

该 MinIO 桶存放了 **AMLB 论文中 9 大 AutoML 框架的全部原始运行结果**，包括：
- `results.csv` — 主结果文件（104 个数据集 × 9 框架 × 10 折 CV = ~9000+ 行），包含 `(task, framework, fold, result, params, duration)` 等列
- `predictions/` — 各 fold 的预测输出
- `scores/` — 各框架+任务的细分得分

### 4.2 无法直接访问的原因

```
$ curl -vsk https://openml1.win.tue.nl/automlbenchmark2023/
...
* Server certificate: CN=FortiWEB; O=Fortinet Inc.
* SSL certificate verify result: self-signed certificate
...
OpenSSL SSL_read: error:0A000126:SSL routines::unexpected eof while reading
```

该服务器位于 TU/e（埃因霍温理工大学）校内，前置 **FortiWeb Web 应用防火墙（WAF）**：
- HTTPS 握手成功，但 GET 请求被 WAF 拦截
- HTTP 连接被直接断开
- MinIO S3 API 同样被封锁

### 4.3 获取 AMLB 完整数据的可行途径

| 途径 | 说明 | 难度 |
|------|------|------|
| **VPN 接入 TU/e 网络** | 如果拥有 TU/e 账号，可通过 VPN 进入校内网后访问 | 低 |
| **联系论文作者** | Pieter Gijsbers (`p.gijsbers[at]tue.nl`)，请求数据共享 | 中 |
| **通过 OpenML 平台访问** | 部分 AMLB 结果可能已同步到 OpenML（待确认） | 中 |
| **自行复现 Benchmark** | 在本地环境运行 AMLB 框架 | 高 |

### 4.4 如果网络可达，下载命令

```bash
# 下载全部结果
wget --recursive --no-parent --reject "index.html*" \
  https://openml1.win.tue.nl/automlbenchmark2023/

# 或仅下载核心 results.csv
wget https://openml1.win.tue.nl/automlbenchmark2023/results.csv
```

---

## 5. 方式C：本地运行 AMLB 自行产出数据

### 5.1 安装

```bash
# 克隆仓库（需要 GitHub 可达）
git clone https://github.com/openml/automlbenchmark.git
cd automlbenchmark
pip install -r requirements.txt
```

### 5.2 运行 benchmark

```bash
# 运行 RandomForest 基准（测试模式）
python runbenchmark.py RandomForest test

# 运行 auto-sklearn（1小时4核约束）
python runbenchmark.py autosklearn 1h4c
```

### 5.3 输出目录结构

```
output_dir/
├── results.csv                  # ★ 主结果文件
├── scores/
│   ├── results.csv
│   └── {Framework}_{Task}.csv
├── predictions/
│   └── {framework}_{task}_{fold}.csv
└── metadata.json
```

---

## 6. 数据格式详细说明

### 6.1 results.csv 列定义（目标格式）

这是 MinIO 桶中 `results.csv` 的格式——也就是我们最终想获取的目标数据格式：

| 列名 | 类型 | 说明 | CASH 映射 |
|------|------|------|-----------|
| `id` | string | 数据集标识（OpenML 任务链接） | 问题标识 |
| `task` | string | 任务名称 | — |
| `framework` | string | AutoML 框架名称 | **算法选择器** |
| `fold` | int | CV 折号 (0-9) | 评估稳定性 |
| `result` | float | **优化指标得分（越高越好）** | **性能标签** |
| `metric` | string | 指标名称 | 性能度量 |
| `params` | JSON | **框架参数的 JSON 表示** | **超参数配置** |
| `duration` | float | 训练时长（秒） | 计算成本 |
| `models` | int | 训练的模型数 | 搜索效率 |
| `seed` | int | 随机种子 | 可复现性 |

### 6.2 当前 OpenML API 可获取的格式

```python
# OpenML evaluations.list_evaluations() 返回：
# run_id, task_id, setup_id, flow_id, flow_name,
# data_id, data_name, function, value, uploader_name
```

关键区别：
- **AMLB results.csv**：有 `framework`（AutoML 框架名）和 `params`（超参数 JSON）
- **OpenML evaluations**：有 `flow_name`（算法名）和 `setup_id`（可查超参数）

### 6.3 九大 AutoML 框架一览

| 框架 | 搜索策略 | 背后算法空间 |
|------|---------|------------|
| auto-sklearn | Bayesian优化(SMAC) + 元学习 | sklearn全系列 + XGBoost |
| AutoGluon | 多层级叠 ensemble | RF, XGBoost, CatBoost, NN |
| H2O AutoML | Random/Grid + Stacked Ensemble | XGBoost, GBM, RF, GLM, DL |
| TPOT | 遗传编程 | sklearn pipeline + XGBoost |
| FLAML | 低成本搜索(CFO) | LightGBM, XGBoost, RF |
| MLJAR | 多种搜索策略混合 | XGBoost, LightGBM, CatBoost, NN |
| GAMA | 异步贝叶斯优化 | sklearn全系列 |
| LightAutoML | 分层搜索 | LR, RF, XGBoost, CatBoost, NN |
| Auto-WEKA | 贝叶斯优化 | WEKA中所有ML算法 |

---

## 7. CASH 知识库数据提取指南

### 7.1 当前可用的数据提取策略

```
策略1（推荐）：OpenML AMLB 团队上传结果（立即可用·117条）
       ↓
       openml.evaluations.list_evaluations(flows=[15509, 16114, ...])
       ↓
       提取 (task, framework, value) → CASH 的 (问题, 框架, 性能)
       ↓
       优点：真实的 AMLB Benchmark 结果
       局限：仅 2019 版数据（6 框架×19 任务），缺少 2024 版框架

策略2：OpenML API 获取社区评估结果（立即可用·大量数据）
       ↓
       提取 (task, flow_name, value) → CASH 的 (问题, 算法, 性能)
       ↓
       优点：数据量大（280+ 种算法组合）
       局限：非 AutoML 框架结果，缺少超参数信息

策略3：联系作者获取 MinIO 数据（推荐·完整数据）
       ↓
       获取 AMLB results.csv（含 9 框架×104 任务×10 折 CV）
       ↓
       提取 (task, framework, params, result) → 完整 CASH 四元组

策略4：自行在本地运行部分 AMLB Benchmark
       ↓
       针对特定数据集子集运行
       ↓
       自定义关注的框架和算法空间
```

### 7.2 Python：OpenML → CASH 格式转换

```python
import openml
import pandas as pd

def openml_to_cash(task_ids, metric="predictive_accuracy", max_per_task=200):
    """
    将 OpenML 评估数据转换为 CASH 知识库格式
    
    CASH 四元组: (dataset, algorithm, hyperparameters, performance)
    """
    records = []
    
    for tid in task_ids:
        try:
            evals = openml.evaluations.list_evaluations(
                function=metric,
                tasks=[tid],
                output_format="dataframe",
                size=max_per_task
            )
            for _, row in evals.iterrows():
                records.append({
                    "task_id": tid,
                    "data_id": row.get("data_id"),
                    "data_name": row.get("data_name"),
                    "algorithm": row.get("flow_name"),    # 算法
                    "performance": row.get("value"),      # 性能
                    "metric": metric,
                    "uploader": row.get("uploader_name"),
                })
        except Exception as e:
            print(f"Task {tid}: {e}")
    
    return pd.DataFrame(records)


# 使用示例
suite = openml.study.get_suite(271)
df = openml_to_cash(suite.tasks[:10])
print(f"转换完成：{len(df)} 条 CASH 记录")
print(f"涉及算法：{df['algorithm'].nunique()} 种")
```

### 7.3 如果获取到 AMLB results.csv（策略2）

```python
import pandas as pd
import json

def amlb_to_cash(results_csv_path):
    """将 AMLB results.csv 转换为 CASH 知识库格式"""
    df = pd.read_csv(results_csv_path)
    
    records = []
    for _, row in df.iterrows():
        params = {}
        if pd.notna(row.get("params")):
            try:
                params = json.loads(row["params"])
            except (json.JSONDecodeError, TypeError):
                params = {"raw": str(row["params"])}
        
        records.append({
            "dataset_id": row.get("id"),
            "task_name": row.get("task"),
            "algorithm": row.get("framework"),  # AutoML 框架
            "fold": row.get("fold"),
            "performance": row.get("result"),
            "metric": row.get("metric"),
            "hyperparameters": params,          # 超参数 JSON
            "cost_seconds": row.get("duration"),
            "framework_version": row.get("version"),
        })
    
    return pd.DataFrame(records)
```

### 7.4 跨框架分析（当获取到完整数据后）

```python
def analyze_framework_diversity(cash_df):
    """分析不同框架在不同数据集上的性能多样性"""
    diversity = cash_df.groupby("dataset_id").agg({
        "performance": ["mean", "std", "min", "max"],
        "algorithm": "nunique"
    }).round(4)
    
    print("各数据集上的框架多样性:")
    print(diversity)
    
    # 找出现有框架都无法很好解决的数据集
    hard_tasks = diversity[
        diversity[("performance", "max")] < 0.8
    ].index
    print(f"\n所有框架表现都较差（max<0.8）的数据集: {len(hard_tasks)} 个")
    return diversity
```

---

## 8. 附录：参考资源

### 8.1 论文

| 论文 | 年份 | 链接 |
|------|------|------|
| An Open Source AutoML Benchmark | 2019 | https://arxiv.org/abs/2008.00025 |
| AMLB: an AutoML Benchmark (JMLR) | 2024 | https://www.jmlr.org/papers/v25/22-0493.html |

### 8.2 代码与数据

| 资源 | 链接 | 状态 |
|------|------|------|
| GitHub 主仓库 | https://github.com/openml/automlbenchmark | ❌ 当前不可达 |
| MinIO 结果桶 | https://openml1.win.tue.nl/automlbenchmark2023/ | ❌ WAF 拦截 |
| OpenML 套件 271 | https://www.openml.org/s/271 | ✅ 可用 |
| OpenML 套件 269 | https://www.openml.org/s/269 | ✅ 可用 |
| H2O Wave Dashboard | https://github.com/h2oai/wave-amlb | ❌ 当前不可达 |

### 8.3 OpenML 套件 ID 与 Flow ID 速查

```python
# 完整的 AMLB 相关 OpenML 套件
suites = {
    "AutoML-Benchmark (原始)": 218,       # 39 分类任务
    "amlb-classification-all": 271,       # 71 分类任务（完整）
    "amlb-regression": 269,               # 33 回归任务
    "amlb-classification-more": 270,      # 扩展分类
    "AutoML-Benchmark-Train": 293,        # 元学习训练
    "Meta-AutoML-Benchmark": 453,         # 2025 新增
}

# AMLB 团队上传到 OpenML 的 Flow ID（uploader=869）
# 这些 flow 包含实际的 AMLB benchmark 评估结果
amlb_flows = {
    15509: "automlbenchmark_autosklearn",
    16114: "automlbenchmark_tpot",
    16115: "automlbenchmark_h2oautoml",
    16116: "automlbenchmark_autoweka",
    16118: "automlbenchmark_randomforest",
    16119: "automlbenchmark_tunedrandomforest",
}
```

### 8.4 本目录文件清单

```
2.AMLB_Benchmark/
├── AMLB数据获取说明教程.md       # 本文档
├── amlb_task_list.csv           # 104 个 AMLB 任务的元数据（已生成）
├── amlb_sample_evaluations.csv  # OpenML 社区评估结果样例（已生成）
├── amlb_openml_evals.csv        # ★ AMLB 团队上传的评估结果（117条，已生成）
├── cash_converter_example.py    # → CASH 格式转换脚本（已生成）
└── data_summary.md              # 数据采集报告（已生成）
```

---

## 快速开始（TL;DR）

当前环境下**已验证可用**的数据获取方案：

```bash
# 方案A（推荐）：获取 AMLB 团队上传的部分结果（117条，6框架）
conda activate /home/qinguozhong/acmis_qgz/python_env/CASH31006_2
python3 -c "
import openml, pandas as pd
flow_ids = {15509: 'autosklearn', 16114: 'tpot', 16115: 'h2oautoml',
            16116: 'autoweka', 16118: 'randomforest', 16119: 'tunedrandomforest'}
all_evals = []
for fid, fn in flow_ids.items():
    evals = openml.evaluations.list_evaluations('predictive_accuracy', flows=[fid], size=100)
    if len(evals) > 0:
        evals['framework'] = fn; all_evals.append(evals)
df = pd.concat(all_evals)
df.to_csv('amlb_openml_evals.csv', index=False)
print(f'Saved {len(df)} AMLB evaluations')
"

# 方案B：获取 AMLB 任务定义（104个任务 + 元数据）
python3 -c "
import openml
for sid, name in [(271, '分类'), (269, '回归')]:
    s = openml.study.get_suite(sid)
    print(f'{name}: {len(s.tasks)} tasks')
"
```

### 获取完整 2024 AMLB 数据

如需 9 大 AutoML 框架在 104 个任务上的完整结果，需联系论文作者
（Pieter Gijsbers, `p.gijsbers[at]tue.nl`）或通过 TU/e VPN 接入校内网络后
从 `openml1.win.tue.nl/automlbenchmark2023/` 下载 `results.csv`。
