# AMG — AutoMHS-GPT

参考：de Souza et al., *AutoMHS-GPT: Automated Model and Hyperparameter
Selection with Generative Pre-Trained Model*, CloudNet 2024。

AMG 是“让 LLM 直接充当 CASH 采样器”的基线：每一轮把任务类型、数据集名、
训练集元特征和**当前实验的真实搜索空间**放进一条提示词，要求 LLM 返回
`{"model": ..., "hyperparameters": {...}}`；适配层把 JSON 解析成 ConfigSpace
配置后交给 runner 训练。LLM 推荐非法时，从真实空间随机采样回退。

- 入口：`run.py`
- 实现：`../_shared/baselines/hpo/amg.py`
- 配置：`../../Config/methods/amg.yaml`（继承 `common.yaml` 与 `../llm.yaml`）
- 测试：`../_tests/test_amg_contract.py`

```bash
cd Methods && python AMG/run.py
```

---

## 1. 代码地图

| 角色 | 位置 | 说明 |
|---|---|---|
| CLI 入口 | [run.py:29](run.py#L29) | 只做 `run_method_cli("AMG")` |
| 方法实现 | [amg.py](../_shared/baselines/hpo/amg.py) | `AutoMHSGPT`，实现 `ask/tell` |
| 方法配置 | [amg.yaml](../../Config/methods/amg.yaml) | `temperature`、`one_shot`、`use_feedback`、预算 |
| LLM 公共配置 | [llm.yaml](../../Config/llm.yaml) | `model`、`api_base`、`timeout`、`max_retries`、密钥环境变量 |
| 实验公共配置 | [common.yaml](../../Config/methods/common.yaml) | 数据划分、输出目录、线程预算 |
| 统一配置层 | [config.py](../_shared/baselines/core/config.py) | YAML 合并、`ExperimentConfig`、LLM 模块全局注入 |
| Runner | [runner.py](../_shared/baselines/evaluation/runner.py) | 数据划分、100 次 ask/tell、最终选择与 refit |
| 搜索空间 | [search_space.py](../_shared/baselines/core/search_space.py) | 22 个分类 / 18 个回归模型的 ConfigSpace |

---

## 2. 一次运行的完整链路

```text
run.py
└─ run_method_cli("AMG")
   ├─ load_method_config("AMG")
   │    amg.yaml  extends  common.yaml + ../llm.yaml   （深度合并，方法文件优先）
   ├─ configure_llm_module("AMG", config)
   │    把 api_base / model / temperature / timeout / max_retries / API key
   │    写入 amg 模块级全局变量（密钥只从环境变量读取）
   └─ run_experiment(exp_config)
        ├─ 外层切分 dev/test = 80/20（分类分层）
        ├─ dev 内层再切 train/validation = 75/25  →  最终 60/20/20
        ├─ 预处理只在 train 上 fit：
        │    数值列：均值填充 + IQR(1.5) 截断
        │    类别列：众数填充 + OrdinalEncoder
        │    分类标签：LabelEncoder 编成 0..K-1
        ├─ build_search_space(task_type)  → 22 或 18 个模型
        ├─ AutoMHSGPT(training_data=(X_train, y_train))
        └─ for iteration in range(max_iterations):
              info  = optimizer.ask()        # 内部至多 1 次 LLM 调用
              value = train(info.config)     # train 训练，validation 评估
              optimizer.tell(info, value)    # 默认只记日志；use_feedback 时才积累
        └─ runner 选 validation 损失最低的配置
           → 在 train+val 上 refit
           → 在 test 上评估一次，写 *.final.csv.gz
```

### 2.1 AMG 能看到什么、看不到什么

**能看到**

- `exp_config.task_type`：`classification` / `regression`；
- `exp_config.dataset`：数据集名称字符串；
- 训练分区的聚合元特征（见 §3.4）；
- 当前实验的**实际** ConfigSpace：模型列表、每个超参数的描述、条件、禁止组合；
- 默认关闭的可选反馈：最近 10 条成功 trial 的配置与验证损失；
- 已经推荐过的模型名（用于强制换族）。

**看不到**

- 原始 CSV、特征列名、特征语义、验证集/测试集样本；
- 默认情况下（`use_feedback: false`）看不到任何验证损失；
- 其他方法的历史或知识库。`AutoMHSGPT` 继承了 `history` 字段，但实现中
  完全没有使用它；反馈只来自 `tell()` 写入的 `_feedback`。

### 2.2 预算与最终选择

- `max_iterations` 默认 **100**，每次 `ask()` 至多一次 LLM 调用；因此默认
  预算下最多 **100 次 LLM 请求 / 100 次模型评估**。`one_shot: true` 时只有
  第一次真正调用 LLM，其余轮次复用缓存配置。
- AMG 自己**不做最终选择**：runner 在全部成功且损失有限的 trial 中取
  `(default, secondary)` 最小者。分类的 `secondary` 是 `log_loss`，回归是
  `MAE`；`default` 是“越小越好”的损失（如 `1 - accuracy`、`MSE`）。
- AMG 没有 `selection_hint` / `selection_gate` / `selection_policy` 钩子，
  因此不参与 QG-CASH 的晋级门或 1-SE 规则。

---

## 3. 提示词：逐字拆解

> 说明：以下英文块是代码**实际发送给 LLM** 的内容；中文块仅为阅读对照，
> 运行时不会发送中文。翻译保留 `{...}` 占位符、JSON 字段名和参数名不变。

### 3.1 System prompt（固定）

```text
You are an AutoML assistant. Recommend diverse models and hyperparameters for tabular data. Explore different algorithm families across different queries.
```

中文对照：

```text
你是一名 AutoML 助手。请为表格数据推荐多样化的模型和超参数。请在不同的查询中探索不同的算法家族。
```

原文见 [amg.py:103-105](../_shared/baselines/hpo/amg.py#L103-L105)。注意：
**没有** few-shot 示例、没有 JSON mode / `response_format`、没有设置
`max_tokens`、没有 LLM seed。

### 3.2 User prompt 模板

静态部分在 `AutoMHSGPT.__post_init__` 中只构造一次，之后每轮按需追加反馈块
和“换模型”块。

```text
I have a {task_type} problem using dataset '{dataset}'. Recommend a model and its hyperparameters. Explore different models.

Actual experiment search space:
{search_space_description}

STAY INSIDE THE SPACE: only listed models, parameters and values. Use unprefixed parameter names in hyperparameters. Only provide active parameters; obey all conditions and forbidden combinations. Omitted active parameters use their declared defaults.

Training partition description:
{meta_features}

Respond ONLY with JSON: {"model": "model_name", "hyperparameters": {"param": value}}
```

中文对照（占位符保持原样）：

```text
我有一个 {task_type} 问题，使用数据集 '{dataset}'。请推荐一个模型及其超参数。请探索不同的模型。

实际实验搜索空间：
{search_space_description}

保持在搜索空间内：只使用列出的模型、参数和取值。在 hyperparameters 中使用不带前缀的参数名。只提供当前激活的参数；遵守所有条件和禁止组合。省略的激活参数使用其声明的默认值。

训练分区描述：
{meta_features}

只返回 JSON：{"model": "model_name", "hyperparameters": {"param": value}}
```

原文见 [amg.py:255-266](../_shared/baselines/hpo/amg.py#L255-L266)。几个关键
约束：

1. **只用空间中存在的模型、参数和取值**；
2. `hyperparameters` 里用**无前缀**参数名（如 `n_estimators`，不是
   `random_forest__n_estimators`）；
3. 只给**当前激活**的参数，省略的激活参数用声明默认值；
4. 必须遵守条件（conditions）与禁止组合（forbidden）；
5. 最终必须是一个 JSON 对象，顶层键为 `model` 和 `hyperparameters`。

### 3.3 搜索空间如何渲染

`_build_search_space_description`（[amg.py:82-90](../_shared/baselines/hpo/amg.py#L82-L90)）
直接 `str()` 真实 ConfigSpace 的四个部分：

```text
Models: ["adaboost", "decision_tree", ..., "passive_aggressive"]
__choice__, Type: Categorical, Choices: {...}, Default: random_forest
adaboost__learning_rate, Type: UniformFloat, Range: [0.01, 100.0], Default: 0.1, on log-scale
...
conditions (use parameters only when active):
random_forest__max_depth | random_forest__max_depth_mode == 'value'
...
forbidden combinations:
(Forbidden: linear_model__penalty == 'l1' && Forbidden: linear_model__solver == 'lbfgs')
...
```

这些渲染标签也是提示词的一部分，中文含义如下：

| 英文标签 | 中文含义 |
|---|---|
| `Models:` | 模型列表 |
| `__choice__` | 模型选择变量（Categorical） |
| `Type / Choices / Default / Range / on log-scale` | 类型 / 可选值 / 默认值 / 范围 / 对数尺度 |
| `conditions (use parameters only when active):` | 条件（参数仅在激活时使用） |
| `forbidden combinations:` | 禁止组合 |

注意：这些描述由 ConfigSpace 的 `str()` 生成，实际发送时保持英文，不做逐行
翻译。

当前默认空间的规模（实测）：

| 任务 | 模型数 | 超参数条目 | 条件 | 禁止组合 | iris prompt 规模 |
|---|---:|---:|---:|---:|---:|
| classification | 22 | 169 | 168 | 11 | 26,217 字符 / 369 行 |
| regression | 18 | 160 | 159 | 0 | 同量级 |

分类模型：

```text
adaboost, decision_tree, extra_trees, gradient_boosting,
k_nearest_neighbors, liblinear_svc, libsvm_svc, mlp, random_forest, ridge,
sgd, bernoulli_nb, gaussian_nb, lda, multinomial_nb, qda, xgboost,
lightgbm, catboost, hist_gradient_boosting, linear_model, passive_aggressive
```

回归模型：

```text
adaboost, decision_tree, extra_trees, gradient_boosting,
k_nearest_neighbors, liblinear_svc, libsvm_svc, mlp, random_forest, ridge,
sgd, elastic_net, xgboost, lightgbm, catboost, hist_gradient_boosting,
linear_model, passive_aggressive
```

注意渲染层的两个事实：

- 空间描述里的参数名带模型前缀（`adaboost__learning_rate`），但用户提示
  要求输出无前缀名；两者由适配层在 `_make_gpt_config` 里重新加前缀。
- `cs.values()` 也会输出 `__choice__` 这一行，和第一行的 `Models:` 重复，
  属于可以压缩的 token 冗余。

### 3.4 元特征：提示词里的“数据集画像”

`_compute_meta_features`（[amg.py:40-61](../_shared/baselines/hpo/amg.py#L40-L61)）
只统计训练分区。键名沿用论文里的 `mf*` 编号，但当前只实现了一个子集：

| 键 | 提示词中的标签（英文原文） | 中文含义 | 计算方式 |
|---|---|---|---|
| `mf0` | Class number in target attribute | 目标属性中的类别数 | 分类目标 `nunique()` |
| `mf2` | Maximum proportion of single class in target attribute | 目标属性中单一类别的最大占比 | 最大类别占比 |
| `mf4` | Number of numeric attributes | 数值型属性数量 | 数值列数 |
| `mf6` | Proportion of numeric attributes | 数值型属性占比 | 数值列数 / 总列数 |
| `mf7` | Total number of attributes | 属性总数 | 总列数 |
| `mf9` | Class number in category attribute with the least classes | 类别数最少的类别型属性中的类别数 | 类别列最小 `nunique()` |
| `mf13` | Class number in category attribute with the most classes | 类别数最多的类别型属性中的类别数 | 类别列最大 `nunique()` |
| `mf_target_mean/std/min/max` | Target value mean/std/min/max | 目标值均值 / 标准差 / 最小值 / 最大值 | 回归目标统计量 |

没有训练数据时，只输出 `dataset name` 和 `Task type`，并附加
`Training data statistics unavailable.`（中文：训练数据统计不可用）。

**重要实现细节**：runner 传给 AMG 的 `training_data` 是**预处理之后**的
`(X_train, y_train)`（见 [runner.py:228-231](../_shared/baselines/evaluation/runner.py#L228-L231)），
而预处理已经把类别列做了 OrdinalEncoder。因此 `pd.DataFrame(X)` 里所有列
都是数值型：

- `mf4 == mf7`，`mf6 == 1.0`；
- `mf9 == 0.0`，`mf13 == 0.0`（永远找不到 object/category 列）。

所以当前 pipeline 实际提供给 LLM 的元特征，主要是“特征数、类别数/最大类别
占比或回归目标统计量”，**并不包含原始类别列的基数信息**。若希望恢复这类
信息，需要改用 `raw_training_data`（`AutoMHSGPT` 目前只接收
`training_data`）。

iris 的真实输出（训练集 90 行 × 4 列）：

```text
dataset name: iris
Task type: classification
Class number in target attribute: 3.0
Maximum proportion of single class in target attribute: 0.3333333333333333
Number of numeric attributes: 4.0
Proportion of numeric attributes: 1.0
Total number of attributes: 4.0
Class number in category attribute with the least classes: 0.0
Class number in category attribute with the most classes: 0.0
```

对应的中文含义依次为：

```text
数据集名称：iris
任务类型：分类
目标属性中的类别数：3
目标属性中单一类别的最大占比：0.3333333333333333
数值型属性数量：4
数值型属性占比：1
属性总数：4
类别数最少的类别型属性中的类别数：0
类别数最多的类别型属性中的类别数：0
```

### 3.5 反馈块（仅 `use_feedback: true`）

当 `use_feedback` 为真且已有成功 trial 时，提示词末尾追加
（[amg.py:304-316](../_shared/baselines/hpo/amg.py#L304-L316)）：

```text
Validation feedback (lower loss is better; refine, do not repeat):
- trial 1: model=random_forest, loss=0.040000, hyperparameters={"random_forest__max_depth": 10, "random_forest__n_estimators": 500}
- trial 2: model=xgboost, loss=0.033333, hyperparameters={"xgboost__learning_rate": 0.03, "xgboost__n_estimators": 1200}
...
Best validation loss so far: 0.033333.
```

中文对照：

```text
验证反馈（损失越低越好；请改进，不要重复）：
- trial 1: model=random_forest, loss=0.040000, hyperparameters={"random_forest__max_depth": 10, "random_forest__n_estimators": 500}
- trial 2: model=xgboost, loss=0.033333, hyperparameters={"xgboost__learning_rate": 0.03, "xgboost__n_estimators": 1200}
...
目前最佳验证损失：0.033333。
```

- `tell()` 只记录 `status == "SUCCESS"` 且 `cost` 有限的 trial；
- 最多保留**最近 10 条**（超过后丢弃最旧的）；
- 配置以**带前缀**的完整字典展示，模型名单独列出；
- 该块位于“换模型”块之前。

### 3.6 强制换族块（始终生效，不依赖 `use_feedback`）

只要已经推荐过的**不同模型数**少于空间中的模型总数，提示词末尾会追加
（[amg.py:331-332](../_shared/baselines/hpo/amg.py#L331-L332)）：

```text
Previously recommended models: ['adaboost', 'random_forest', ...]. Choose a DIFFERENT model.
```

中文对照：

```text
之前已推荐的模型：['adaboost', 'random_forest', ...]。请选择一个不同的模型。
```

这一块在 `use_feedback: false` 时也会出现。实测效果是前若干轮优先覆盖不同
模型家族，直到 22/18 个家族都至少被推荐过一次，之后不再强制换族。需要注意：

- `_tried_models` 在**构建配置之前**追加，所以一个模型即使参数非法、最终
  随机回退，也会被记为“已推荐”；
- 解析失败（`parse_fail`）或模型名无法识别（`alias_miss`）不会追加；
- 该指令只约束“模型名不同”，不约束超参数多样性。

### 3.7 完整中文对照版

把 §3.2–§3.6 按实际拼接顺序合并后，得到下面这一版中文提示词。它只用于
阅读和理解；代码运行时仍然发送英文原文。

```text
我有一个 {task_type} 问题，使用数据集 '{dataset}'。请推荐一个模型及其超参数。请探索不同的模型。

实际实验搜索空间：
{search_space_description}

保持在搜索空间内：只使用列出的模型、参数和取值。在 hyperparameters 中使用不带前缀的参数名。只提供当前激活的参数；遵守所有条件和禁止组合。省略的激活参数使用其声明的默认值。

训练分区描述：
{meta_features}

[可选：use_feedback=true 且已有成功 trial 时追加]
验证反馈（损失越低越好；请改进，不要重复）：
- trial 1: model=random_forest, loss=0.040000, hyperparameters={...}
...
目前最佳验证损失：0.033333。

[可选：已推荐模型数少于空间模型总数时追加]
之前已推荐的模型：['adaboost', 'random_forest', ...]。请选择一个不同的模型。

只返回 JSON：{"model": "model_name", "hyperparameters": {"param": value}}
```

各片段与代码的对应关系：

| 中文片段 | 代码来源 |
|---|---|
| 首段任务描述 | `_build_prompt` |
| `{search_space_description}` | `_build_search_space_description(cs)` |
| `{meta_features}` | `_meta_to_prompt(meta)` |
| 验证反馈块 | `_feedback_block()`，仅 `use_feedback=true` |
| 换模型块 | `ask()` 中的 `_tried_models` 分支 |
| 最后的 JSON 指令 | `_build_prompt` 末尾 |

---

## 4. 响应解析与配置构建

### 4.1 JSON 提取：三层候选

`_parse_llm_response`（[amg.py:120-144](../_shared/baselines/hpo/amg.py#L120-L144)）
依次尝试：

1. 把整段回复直接 `json.loads`；
2. 用正则取出第一个 ```` ```json ... ``` ```` 代码块再解析；
3. 从回复中第一个 `{` 开始，用 `json.JSONDecoder().raw_decode` 解析对象
   （能正确处理字符串里的花括号和 JSON 后面的多余文字）。

返回第一个满足以下条件的字典：

- `model` 是**非空字符串**；
- `hyperparameters` 是 dict（缺省视为 `{}`）。

其他顶层键会被忽略。若三层都失败，抛 `ValueError`，该轮记为 `parse_fail`
并随机回退——**不会**用“再问一次 LLM”来修复格式错误。

### 4.2 模型名解析：只做等价别名，不做模糊匹配

`_normalize_model_key` 先做 `lower()`，再删掉所有非字母数字字符。例如
`RandomForestClassifier` → `randomforestclassifier`。

`_build_alias_map` 为每个已知模型生成三个键：原名、`+classifier`、`+regressor`；
再补充一组静态别名（[amg.py:148-162](../_shared/baselines/hpo/amg.py#L148-L162)）：

| LLM 可能返回 | 解析为 |
|---|---|
| `KNeighborsClassifier` / `knn` / `nearest_neighbor` | `k_nearest_neighbors` |
| `SVC` / `svr` | `libsvm_svc` |
| `LinearSVC` / `LinearSVR` | `liblinear_svc` |
| `LGBMClassifier` / `lgbm` | `lightgbm` |
| `HistGradientBoostingClassifier` | `hist_gradient_boosting` |
| `GradientBoostingClassifier` / `gradient_boost` | `gradient_boosting` |
| `AdaBoostClassifier` / `ada_boost` | `adaboost` |
| `LogisticRegression` / `LinearRegression` / `OLS` | `linear_model` |
| `LDA` / `QDA` | `lda` / `qda` |

规则是**精确匹配归一化后的字符串**：没有编辑距离、没有前缀匹配、没有
“找不到就用默认模型”。未知模型（例如 `bayesian_ridge`）直接
`alias_miss` → 随机回退。

### 4.3 超参数校验：绝不钳位、取整或替换默认值

`_convert_value`（[amg.py:185-221](../_shared/baselines/hpo/amg.py#L185-L221)）
的优先级是：

1. **原值合法就保留**；
2. 否则只尝试**无歧义的表示转换**；
3. 仍不合法就报错。

具体规则：

| 类型 | 接受 | 拒绝 |
|---|---|---|
| 数值 | 有限 `int/float`，或可解析的十进制字符串（如 `"7.0"`、`"2.3e-1"`） | `bool`、`NaN`、`Infinity`、`1e9999`、非数字字符串 |
| 整数 | 数值必须等于其整数形式（`"7.0"` → `7`） | `1.5`、`"3.00000000000000001"`、越界值 |
| 分类 | 原值合法，或与某个 choice 的**字符串形式完全相等且唯一**（`"True"` → `True`，`"2"` → `2`） | 拼写不同、多个 choice 字符串相同导致歧义 |
| 常数 | 只能是声明的值 | 任何修改 |
| `None` | 仅当该超参数显式允许 `None` | 其他情况的 `None` |
| dict / list | 不接受 | 一律报错 |

### 4.4 默认值、激活条件与禁止组合

`_make_gpt_config`（[amg.py:268-295](../_shared/baselines/hpo/amg.py#L268-L295)）
的构建顺序：

1. 校验模型名在 `_known_models` 中；
2. 只保留该模型的 `model__` 前缀参数；LLM 给了其他模型的参数 →
   `Unknown parameters`；
3. 先填入**所有超参数的声明默认值**，再用 LLM 提供的值覆盖；
4. 设置 `__choice__ = model`；
5. `deactivate_inactive_hyperparameters(values, cs)`：按条件表达式重新计算
   哪些参数处于激活状态；
6. 如果 LLM **显式提供了当前未激活的参数** → 报错（不会静默丢弃）；
7. `cs.check_configuration(config)`：检查取值合法性与禁止组合；
8. 记录“原值 → 转换后值”的变更，用于区分 `raw_success` 与
   `converted_success`。

因此 LLM 可以只写 `{"n_estimators": 500}`，其余参数自动取默认值；但一旦
写了 `max_depth` 却没有把对应的 `max_depth_mode` 设为 `"value"`，该参数
处于未激活状态，会直接失败。

### 4.5 状态分类

| 状态 | 含义 |
|---|---|
| `raw_success` | LLM 给出的模型名和所有参数值原样通过校验 |
| `converted_success` | 通过校验，但发生了无歧义转换（别名、`"7.0"` → `7`、`"True"` → `True` 等） |
| `random_fallback` | 任一环节失败，改用 `cs.sample_configuration()` |
| `one_shot_reuse` | `one_shot` 模式下复用第一次缓存的配置，没有 LLM 调用或采样 |

---

## 5. 回退、缓存与统计

### 5.1 失败原因

| `reason` | 触发点 | 典型例子 |
|---|---|---|
| `llm_call_fail` | OpenAI SDK 抛异常，或重试耗尽 | 网络、鉴权、超时 |
| `parse_fail` | 三层 JSON 提取都失败，或 schema 不符 | 返回纯文本、数组、`hyperparameters: null` |
| `alias_miss` | 模型名归一化后不在别名表 | `bayesian_ridge` |
| `build_fail` | 参数未知、越界、类型错误、未激活、常数被改、禁止组合 | 给 `gradient_boosting` 传 `loss: exponential` |

### 5.2 随机回退

失败时执行 `self.cs.sample_configuration()`，从**当前真实搜索空间**采一个
合法完整配置；同时写 `WARNING` 日志并在内存审计记录中保存原因。随机回退
不是“随便给个默认模型”，而是和 RS 一样的合法采样。

### 5.3 `one_shot` 缓存

- 第一次 `ask()` 正常走 LLM、解析、构建（或回退），然后把结果缓存；
- 后续 `ask()` 直接返回**同一个 Configuration 对象**，不调用 LLM、不重新
  采样；
- 如果第一次就失败，缓存的是随机回退配置，后续所有轮次复用；
- 审计中后续轮次记为 `one_shot_reuse`，并引用第一次的状态；
- 由于 runner 仍会跑满 `max_iterations`，若不调小预算，同一配置会被重复
  训练 100 次。这个模式主要用于“单次咨询”消融，不用于正式搜索。

### 5.4 统计与审计

`stats()` 输出：

```text
n_ask, llm_call_fail, parse_fail, alias_miss,
build_ok, build_fail, raw_success, converted_success,
random_fallback, one_shot_reuse,
random_fallback_rate, parse_fail_rate, alias_miss_rate, build_fail_rate
```

- 四个 `*_rate` 的分母是 `n_ask - one_shot_reuse`（至少为 1），避免缓存轮
  稀释失败率；
- `llm_call_fail` 没有单独的 rate，但它会同时增加 `random_fallback`；
- `tell()` 每轮都会把累计统计写入 INFO 日志，100 轮会产生 100 行；
- `_audit` 是**内存列表**，保存每轮的原始回复前 200 字符、解析出的模型、
  最终状态、失败原因和转换说明。当前 runner **不会**把 AMG 的审计写盘，
  也没有保存完整提示词或 API 响应；排障主要依赖 `stdout.log` 中的
  `AMG[iter=...]` 行。

---

## 6. 与论文/原始实现的差异

适配层的设计取舍写在 [amg.py:1-6](../_shared/baselines/hpo/amg.py#L1-L6)：

1. **注入实验真实搜索空间**：原论文使用自己的模型/超参数集合；这里直接渲染
   当前 `ConfigurationSpace`，保证推荐可落地。
2. **默认不注入验证反馈**（`use_feedback: false`），保持“每轮独立推荐”的
   论文口径；正式对比实验可通过 `--set method_options.use_feedback=true`
   打开最近 10 条损失反馈。
3. **只使用调用方提供的训练数据**提取元特征，不读取 CSV、不自行推断任务
   类型。
4. **只做无歧义的表示转换**；非法推荐从实际空间随机回退并记录原因，而不是
   钳位、取整或替换成默认模型。

实现上还有两点比原文更严格：

- 模型名必须是实际空间中的模型（经等价别名解析），不做模糊匹配；
- 显式提供了未激活参数会直接失败，而不是静默丢弃。

---

## 7. 配置与运行

### 7.1 配置优先级

```text
common.yaml  →  llm.yaml  →  amg.yaml  →  --set 覆盖
```

当前有效值（`--print-config` 实测）：

| 配置 | 值 | 来源 |
|---|---|---|
| `dataset` | `wine`（默认，可 `--dataset` 覆盖） | `amg.yaml` |
| `max_iterations` | `100` | `amg.yaml` |
| `method_options.model` | `deepseek-flash` | `llm.yaml` |
| `method_options.api_base` | `http://162.14.108.122:2503/v1` | `llm.yaml`（自建中转站） |
| `method_options.timeout` | `300` | `llm.yaml` |
| `method_options.max_retries` | `3` | `llm.yaml` |
| `method_options.temperature` | `0.8` | `amg.yaml` |
| `method_options.one_shot` | `false` | `amg.yaml` |
| `method_options.use_feedback` | `false` | `amg.yaml` |
| `config_file_name` | `amg_{dataset}` | `amg.yaml` |

`Config/llm.yaml` 中的 `model`、`api_base`、`timeout`、`max_retries` 由
`configure_llm_module` 写入 `amg` 的模块级变量；`temperature` 同时作为
`AutoMHSGPT` 的构造参数传入，实际采样使用构造参数。

`amg.py` 顶部还有一组兜底值（`LLM_BASE_URL = ""`（空表示不硬编码地址，
使用 `OPENAI_BASE_URL` 或 SDK 默认端点）、`LLM_MODEL_NAME = deepseek-flash`、
`LLM_TEMPERATURE = 0.7`、`LLM_TIMEOUT = 120`）。通过 `run.py` 运行时
`LLM_BASE_URL` 等都会被上述配置覆盖，只有直接导入模块、不经过
`run_method_cli` 时才作为默认值生效。`_call_llm` 的 OpenAI 客户端显式设置
`Accept-Encoding: identity` 与 `max_retries=0`（仅保留 AMG 外层重试）。

### 7.2 常用命令

```bash
cd Methods

# 默认配置（wine）
python AMG/run.py

# 指定数据集与预算
python AMG/run.py --dataset iris --max-iterations 5

# 单次咨询消融
python AMG/run.py --set method_options.one_shot=true

# 打开验证反馈（正式对比实验的口径）
python AMG/run.py --set method_options.use_feedback=true

# 查看合并后的有效配置（不显示密钥）
python AMG/run.py --print-config

# 基准数据集目录
python AMG/run.py --dataset iris \
  --dataset-catalog ../Config/datasets_benchmark_v2.yaml
```

### 7.3 环境变量与密钥

密钥只从环境变量读取，不写入 YAML、配置快照或日志。

```bash
export DEEPSEEK_API_KEY=sk-...
```

需要区分的两点：

- `Config/llm.yaml` 的 `llm.api_key_env` 当前配置的是
  `[DEEPSEEK_API_KEY]`。CLI 的 `configure_llm_module` 会按这份列表取第一个
  非空变量，并**覆盖**模块导入时读到的值。因此通过 `run.py` 运行时，实际
  生效的是 `DEEPSEEK_API_KEY`。
- `amg.py` 模块级默认还接受 `AMG_API_KEY` 或 `OPENAI_API_KEY`，但这只在
  直接导入 `AutoMHSGPT`、不经过 `run_method_cli` 时有效；如果配置里删掉
  `llm.api_key_env`，`config.py` 的兜底顺序才是
  `AMG_API_KEY → DEEPSEEK_API_KEY → OPENAI_API_KEY`。

`--print-config` 里的 `llm.api_key_set` 只表示“是否检测到密钥”，不会显示
变量名或值。

### 7.4 输出文件

默认输出到 `Methods/_results/outputs/`，日志到 `Methods/_results/logs/amg/`：

```text
<output_dir>/amg_<dataset>.effective-config.yaml        # 本次实际配置快照
<output_dir>/amg_<dataset>_<hash>_<timestamp>.csv.gz    # 100 条 validation trial
<output_dir>/amg_<dataset>_<hash>_<timestamp>.final.csv.gz  # test 最终结果
<logs_dir>/amg/amg_<timestamp>.log                      # AMG[iter=...] 与统计
```

`*.final.csv.gz` 包含 `algorithm`、完整 `config`、`validation_score`、
测试指标、`n_evals`、`n_unique_configs`、`selection_rule` 等字段。AMG
不会生成 `*.recommendation.json`（那是检索类方法才有的审计文件）。

---

## 8. 实测行为与已知限制

以下结论来自 35 数据集 × 3 seeds 的基准运行和日志分析；详细统计见
[分析_AMG为什么强_与QG改进空间.md](../../experiences/7.QG_CASH_Results/分析_AMG为什么强_与QG改进空间.md)。

1. **正式基准使用的是 `use_feedback=true`**。`command.json` 中带有
   `--set method_options.use_feedback=true`；README 的默认配置仍是 `false`。
   对比实验时应明确声明使用哪种口径，否则 AMG 的行为会不同。
2. **随机回退比例不低**。分析文档统计：分类平均约 19/100、回归约 24/100
   的 trial 因 LLM 调用/解析/构建失败而回退为随机配置。AMG 的表现并不是
   “每次 LLM 都推荐正确”，而是“足够多的有效推荐 + 家族覆盖 + 验证最优直接
   晋级”共同作用。
3. **LLM 常犯的一类格式错误是参数名带前缀**。例如日志中
   `Unknown parameters: ['hist_gradient_boosting__early_stopping', ...]`：
   LLM 把空间描述里的前缀原样写进了 `hyperparameters`，适配层按“无前缀”
   解析，于是 `build_fail` → 随机回退。提示词已明确要求无前缀，但无法完全
   避免。
4. **元特征的类别信息在预处理后丢失**。`mf9`、`mf13` 永远为 0，
   `mf6` 永远为 1.0，见 §3.4。LLM 实际只能依据特征数、类别分布或回归目标
   统计做判断。
5. **结果不可逐位复现**。LLM 调用使用 `temperature=0.8`，没有设置 seed，
   也没有固定 `max_tokens`；同一数据集重复运行会得到不同推荐。可复现的是
   数据划分、搜索空间和校验逻辑，不是 LLM 输出。
6. **提示词成本固定且偏大**。每轮都把完整空间（约 2.6 万字符）重新发送，
   100 轮意味着重复的 prompt token 成本；空间越大成本越高。空间描述里
   `Models:` 与 `__choice__` 行重复、conditions 里也包含父条件，存在压缩
   空间。
7. **默认没有验证反馈**。`use_feedback: false` 时，LLM 看不到损失，可能
   反复推荐同一家族/同一组超参数；“换模型”指令只能保证家族覆盖，不能保证
   超参数探索。打开反馈后，提示词才包含最近 10 条损失和当前最优。
8. **`one_shot` 会重复评估同一配置**。缓存的是同一个 `Configuration`
   对象，runner 仍跑满预算；除非把 `max_iterations` 设为 1，否则会产生大量
   重复 trial。
9. **没有提示词/响应落盘**。AMG 不使用 `prompts_dir`，也不保存完整 API
   响应；审计只在内存中，进程结束后不可查。排障只能看 `AMG[iter=...]`
   日志行和累计统计。
10. **`_make_config_from_llm` 是未使用的旧路径**。当前 `ask()` 直接调用
    `_make_gpt_config` 并自行处理异常；阅读代码时不要误以为它会生效。
11. **LLM 只看聚合元特征，不看原始特征名/语义**。因此它无法利用“这是文本
    列”“这是时间列”等领域信息；这是与 LLM-CASH 等基于历史知识库方法的主
    要差异之一。
12. **成本高**。默认 100 轮 = 100 次 LLM 调用，且每轮都带完整空间 prompt。
    在 35 数据集基准上，AMG 的墙钟约为 QG-CASH 的 2.6–3.0 倍（分类 2.56×、
    回归 3.03×）；这是它“家族锦标赛 + 验证最优直接晋级”之外的代价面。

---

## 9. 复现与测试

契约测试不访问网络、不读取数据集文件，覆盖了提示词渲染、元特征、别名、
数值转换、非法值回退、`one_shot` 全路径和真实搜索空间默认值：

```bash
cd Methods
python -m pytest _tests/test_amg_contract.py -q
```

测试用 mock 替换 `_call_llm`，因此可以在没有 API key 的情况下验证解析与
配置构建逻辑。真实运行需要 `DEEPSEEK_API_KEY`，并会产生实际的 API 费用。

---

## 10. 参考文献

- de Souza et al. *AutoMHS-GPT: Automated Model and Hyperparameter Selection
  with Generative Pre-Trained Model*. CloudNet 2024.
- 本项目的 AMG 实测分析：
  [分析_AMG为什么强_与QG改进空间.md](../../experiences/7.QG_CASH_Results/分析_AMG为什么强_与QG改进空间.md)
- 对照诊断：
  [问题诊断_为什么打不过AMG方法.md](../../experiences/6.KTG_CASH_Results/问题诊断_为什么打不过AMG方法.md)
