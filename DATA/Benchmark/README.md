# Benchmark

CASH-CRS 的严格冷启动测试基准：35 个数据集全部通过 OpenML `data_id` 下载，且不进入知识库。目录只保留每个数据集的 `data.csv` 与 `metadata.json`，其余信息由 `build_benchmark.py` 一次生成。

## 目录结构

```text
Benchmark/
├── build_benchmark.py          # 下载 + 画像 + 索引 + 校验，一次完成
├── dataset_index.csv           # 35 行汇总表，适合直接打开/筛选
├── dataset_index.json          # 完整元信息（含每个特征）
├── dataset_overview.md         # 人类可读的逐数据集报告
├── README.md
├── .openml_cache/              # OpenML 原始缓存，已被 .gitignore 忽略，可删
└── datasets/
    └── <5位OpenML ID>_<名称>/
        ├── data.csv            # 特征 + 目标列
        └── metadata.json       # 该数据集的完整元信息
```

## 一键运行

```bash
cd DATA/Benchmark
python3 build_benchmark.py
```

脚本会：

1. 对缺失的 `data.csv` 调用 `fetch_openml(data_id=..., as_frame=True)` 下载；
2. 从 OpenML REST API 获取官方质量指标、版本、许可证等（缓存在 `.openml_cache/api/`）；
3. 使用内置的清理后中文描述，并计算行数、列数、特征类型、离散/连续数、缺失、重复、目标分布、逐特征统计；
4. 写出每个数据集的 `metadata.json`，以及 `dataset_index.csv`、`dataset_index.json`、`dataset_overview.md`；
5. 校验 35 = 21 分类 + 14 回归，并检查行数 ≤ 100,000、特征数 ≤ 1,500。

常用选项：

```bash
python3 build_benchmark.py --skip-download      # 只用已有 data.csv 重新生成元信息
python3 build_benchmark.py --force-download     # 重新下载全部数据
python3 build_benchmark.py --only 59,312        # 只处理指定 OpenML ID；汇总输出写到 *_subset.*，不改动全量索引
python3 build_benchmark.py --no-api             # 不访问 OpenML API（无官方质量/版本/许可证）
```

如果环境里第三方包不在默认 `site-packages`，可用隔离模式运行：

```bash
python3 -I build_benchmark.py --skip-download
```

`description` 是清理后的中文描述：已删除 OpenML 原文中的作者/机构、引用格式、许可证、URL、邮箱、逐属性说明、文件格式与下载说明等无关内容，只保留数据集是什么、任务类型、目标和主要特点。原始长描述不再写入 `metadata.json`；引用、许可证等结构化来源信息仍保留在 `openml` 字段中。

## 数据集组合

| 任务 | 数量 |
|---|---:|
| 分类 classification | 21 |
| 回归 regression | 14 |
| **合计** | **35** |

- 最大行数：52,358（`seattlecrime6_42496`）
- 最大建模特征数：294（`scene_312`）
- 35 个 `data.csv` 合计约 75 MB；连同 `.openml_cache/` 约 101 MB。

## 元信息字段

### 数据集级（`metadata.json` 顶层）

| 字段 | 含义 |
|---|---|
| `openml_id` | OpenML `data_id` |
| `openml_name` | OpenML 上的数据集名称 |
| `label` | 项目内唯一标签，格式 `<name>_<id>` |
| `task_type` | `classification` / `regression` |
| `domain` | 领域 |
| `description` | 清理后的中文描述（已删除作者、引用、URL、逐属性列表等非描述内容） |
| `description_source` | `llm_cleaned` / `openml` / `curated_note` |
| `notes` | 人工备注（目标选择、已知问题等） |
| `n_rows` | 行数 |
| `n_columns` | `data.csv` 总列数 = 建模特征 + 目标 + 辅助标签 |
| `n_features` | 建模特征数（已剔除目标和辅助标签） |
| `n_auxiliary_labels` | 不作为特征的辅助标签数 |
| `target_column` | 目标列名 |
| `feature_columns` | 实际参与建模的特征列名列表 |
| `auxiliary_label_columns` | 被剔除的辅助标签列名列表 |
| `feature_type_counts` | 数值/类别、整数/浮点、离散/连续、二值、常量计数 |
| `discrete_continuous_definition` | 离散/连续的判定规则 |
| `n_missing_cells` | 整表缺失单元格数 |
| `missing_cell_pct` | 缺失单元格占整表百分比 |
| `n_duplicate_rows` | 完全重复的整行数 |
| `target` | 目标列画像（见下） |
| `features` | 每个特征一行画像（见下） |
| `openml` | 引用、许可证、版本、标签、官方质量指标等结构化来源信息（不再保存 OpenML 原始长描述） |
| `constraints` | 10 万行 / 1,500 特征约束及是否通过 |
| `files` | `data.csv` 相对路径、字节数、SHA-256 |

### 目标列 `target`

- 通用：`name`、`dtype`、`n_unique`、`missing`、`missing_pct`、`kind`。
- 分类：`kind` 为 `binary` / `multiclass`；另有 `class_counts`、`majority_class`、`majority_pct`、`minority_class`、`minority_pct`、`imbalance_ratio`、`entropy`。
- 回归：`kind` 为 `continuous` / `discrete_numeric`；另有 `min`、`max`、`mean`、`std`、`median`、`zero_count`、`zero_pct`。

### 单特征 `features[]`

`name`、`dtype`、`n_unique`、`missing`、`missing_pct`、`kind`（`integer` / `float` / `categorical`）、`is_discrete`、`is_continuous`、`is_binary`、`is_constant`；数值特征另有 `min`、`max`、`mean`、`std`、`median`；类别特征另有 `sample_values`。

### 离散/连续判定

- 类别型（object/string/category/bool）特征：计为离散。
- 整数型数值特征：唯一值 ≤ 20 计为离散，> 20 计为连续。
- 其余数值特征：计为连续。

这是面向 CASH 元特征提取的**统计口径**，不是领域语义口径。需要严格语义分类时，以 `features[].dtype` 和 `n_unique` 为准自行重算。

## 使用注意

1. `data.csv` 同时包含特征和目标列，没有单独的 `X.csv` / `y.csv`。训练时用 `target_column` 取目标，用 `feature_columns` 取特征；场景数据还要剔除 `auxiliary_label_columns`。
2. `scene_312`：OpenML 原始表 300 列（294 个图像属性 + 6 个标签）。本项目固定目标为 `Urban`，另外 5 个标签不作为特征，因此建模特征是 294 个。OpenML 官方质量里的 `NumberOfFeatures=300` 是原始列口径。
3. `energy_efficiency_44960`：原始数据有两个目标 `heating_load` 和 `cooling_load`。本项目固定 `heating_load` 为目标，`cooling_load` 不作为特征（若存在则剔除）。
4. `forest_fires_44962`：目标 `area` 零膨胀（247/517 为 0），且原始特征含 `month`、`day` 两个类别列。
5. `sensory_826`、`arsenic-male-lung_951`、`analcatdata_supreme_728`、`delta_ailerons_803`、`cpu_act_761` 使用的是 OpenML 的 `binaryClass` 版本：原始目标为连续值，按阈值二值化后作为分类任务。它们适合测试分类流程，但不是“原生分类”数据集，写论文时应说明。
6. `BachChoralHarmony_4552`：102 类、长尾明显，建议单独报告，不要只报平均值。
7. `hypothyroid_57` 有 6,064 个缺失单元格；`delays_zurich_transport_42495` 有 657 个；`seattlecrime6_42496` 有 650 个缺失和 10,623 行完全重复。预处理时需明确缺失/去重策略。
8. `pol_201` 的目标 `foo` 只有 11 个取值，但 OpenML 官方任务是回归，因此仍按回归处理；其目标类型记为 `discrete_numeric`。
9. `meta_stream_intervals.arff_279` 的 OpenML 页面没有描述，`metadata.json` 中的描述由项目备注整理而成。
10. 严格冷启动性质来自“数据集的 OpenML key / 名称 / 同源别名不在知识库中”的检查；正式实验前建议用当前知识库再跑一次自动匹配确认。
