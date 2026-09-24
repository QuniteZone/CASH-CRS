# AC 与 LLM-CASH 接入现有知识库的缺口与适配方案

> 分析日期：2026-09-21  
> 分析对象：`DATA/Storage`、`Baselines/baselines/hpo/ac.py`、`Baselines/baselines/hpo/llm_cash.py`、`Baselines/examples/run_ac.py`、`Baselines/examples/run_llm_cash.py`  
> 约束：**不修改 `DATA/Storage` 中的知识库及其原始记录**。本文只提出基线侧读取器、适配器和外置派生资产方案。

## 1. 结论先行

当前问题不是知识库没有数据，而是知识库的数据组织方式与两个 baseline 的输入契约不同：

- `DATA/Storage/cash_kb.db` 是 SQLite `kv_store`，每条 value 是嵌套 JSON；`kb_index.pkl` 是面向 CRS 检索的紧凑索引。
- AC 原生不读取 SQLite 或 `kb_index.pkl`，而是读取四个同目录离线产物：`meta_features.csv`、`all_data.pkl`、`meta_learner.pkl`、`select_features.pkl`。
- LLM-CASH 原生不读取 SQLite、pickle 或嵌套知识库 JSON，而是读取目录下的任务级 `.json` 文件，且每个文件必须符合 `TaskRecord`/`ConfigRecord` 契约。
- 因此，直接把 `DATA/Storage` 设为 `HISTORY_POOL_DIR` **不能完成 LLM-CASH 的知识库接入**；仅修改入口路径也不能让 AC 获得元学习器、优先级模型和 fast-forward 所需资产。

建议采用“**只读知识库 + baseline 侧外置适配层 + 外置派生资产**”的结构：

```text
DATA/Storage/cash_kb.db / kb_index.pkl
             │ 只读
             ▼
   KB Adapter（不写回 DATA/Storage）
       ├── AC 适配资产：meta_features.csv / all_data.pkl / meta_learner.pkl / select_features.pkl
       └── LLM-CASH 适配资产：任务级 HistoryPool JSON 或内存 TaskRecord
```

适配层不能把 CRS 的相似度或排序结果直接冒充 AC/LLM-CASH 的原生算法；它只负责字段转换、任务过滤、算法/参数映射和评分语义转换。

## 2. 已核实的知识库事实

### 2.1 存储规模与记录结构

截至本次只读检查：

- `cash_kb.db` 大小约 **23.6 GB**；
- 表为 `kv_store`；
- 记录数为 **3,610,673**；
- JSON 中包含：`Knowledge_ID`、`Dataset_Meta_Info`、`Algorithm_Configuration`、`Performance_Outcomes`、`Source`；
- `Dataset_Meta_Info.Name` 的 distinct 数为 **353**；
- `Algorithm_Configuration.Algorithm` 的 distinct 数为 **49**。

`kb_index.pkl` 的实现结构是按数据集组织的紧凑数组，主要保存：

```text
dataset_features
records_by_ds[dataset] = ids / norms / ranks / config_qualities / algos
algo_types_list
total_records
```

该索引适合快速筛选候选记录，但不包含完整超参数、原始 metric、完整任务类型和全部 provenance。要生成 baseline 配置，最终仍须根据 record id 回到 SQLite 读取完整记录。

### 2.2 分数的真实含义

知识库中的三个字段不能直接当作 baseline 的 loss：

- `Normalized_Score`：由 `NormalizedPerformanceScore` 写入。不同 metric 的处理不同；部分负向指标会经过极性对齐、异常值处理和组内 min-max，其他指标可能保留极性对齐后的原值。
- `Rank_Score`：在 `(dataset_id, metric)` 组内按 `NormalizedPerformanceScore` 降序得到的离散倒序分数；不是 LLM-CASH 的 percentile rank。
- `Config_Quality`：`NormalizedPerformanceScore - difficulty_score`。当前建库代码拒绝 `None` 和 `<0`，**允许等于 0**，因此旧项目记忆中的“只保留 >0”不应作为当前代码事实。筛选后的知识库不是全部试验历史的无偏样本，不能用于恢复被删除的失败/低分配置分布。

**SQLite 完整记录自身已保存 `Original_Metric`、`Original_Score`，不必默认去外部 processed JSON 才能找回原始分数。** 本次三个样本均实际含有这两个字段。优先读取它们；processed JSON 中对应名称为 `metric`、`performance_score`。但“原始”只是字段命名，仍须核查来源的指标极性、计算方式和有效性，不能保证与 baseline 指标完全等价。

示例：前两条样本 metric 为 `average_precision`，第三条为 `log`；不可把前者当 `roc_auc` 或 `accuracy`，也不可未经来源核查把 `log=0` 当作标准 log-loss 的完美预测。

当前 [metrics.py:52-82](baselines/core/metrics.py#L52-L82) 实际采用 higher-is-better 指标 `loss=1-score`（**包括 R²**），误差类指标使用原值；其 docstring 中 R² 取负的说法与实现不一致。负向命名的历史指标须先核查符号再转换。

**结论：**优先复用源库原始指标字段；只有这些字段缺失或语义无法确认时，才讨论相对质量代理。`Rank_Score`、`Config_Quality` 不能直接当 loss。

## 3. AC 当前接入缺口

### 3.1 AC 的输入契约

`ac.py` 的在线流程是：

1. 读取目标 CSV 并计算 7 个固定元特征：
   `mf0`、`mf2`、`mf4`、`mf6`、`mf7`、`mf9`、`mf13`；
2. 使用 `meta_learner.pkl` 预测一个算法；
3. 使用 `select_features.pkl`/Potential Priority 决定该算法保留哪些超参数；
4. 使用 `meta_features.csv` 和 `all_data.pkl` 找相似历史数据集并取得 fast-forward 配置；
5. 在预测算法的子空间上运行 GA。

目前 `Baselines/baselines/hpo/` 中实际存在：

- `meta_features.csv`：存在，393 bytes，已有分析记录显示仅含两个数据集；
- `all_data.pkl`：存在，13,324 bytes；本次实际读取确认 **44 个 key，各只有 1 条配置**。样本参数带 `adaboost__` 前缀和 `__choice__`，并含越大越好的 `label`；
- `meta_learner.pkl`：不存在；
- `select_features.pkl`：不存在。

因此缺失并非“把 SQLite 路径填进去”这么简单，而是 AC 所需的四类离线资产没有从现有知识库建立出来。

### 3.2 AC 与现有知识库的字段差异

| AC 需要 | 知识库可提供 | 缺口/风险 |
|---|---|---|
| 与 AC 完全一致的 7 维元特征 | 本次 3 条样本的 `Meta_Features.Explicit` 均为 **168 个字段**，不能根据旧文档假定全库为 211 维 | 名称、定义、尺度不等价；不能直接截取 7 列冒充 AC 特征 |
| `dataset -> best_algorithms` 标签 | 每条记录有算法和性能字段 | 必须定义 metric 组、同任务类型、最佳配置及 tie 规则 |
| `dataset:::algorithm -> 多条配置` | 完整记录通常含算法、超参数和性能 | 当前 compact index 没有超参数；需回读 SQLite；知识库过滤过低质量记录，样本量可能偏斜 |
| Potential Priority 所需同一算法的多配置表现 | 可从记录中聚合 | 需要至少足够配置数；单配置不能估计超参数重要性 |
| Fast-forward 的未加前缀参数字典 | `Algorithm_Configuration.Hyperparameters` | 需统一算法别名、参数名、类型、条件参数和 `__choice__` 处理 |
| AC 训练期标签 | `Normalized_Score`/`Rank_Score`/`Config_Quality` | score direction 与 AC/runner 的 lower-is-better loss 不一致，必须显式转换 |

### 3.3 AC 代码层还存在的适配障碍

即使外置资产生成完毕，也不能忽略这些当前代码事实：

1. **元特征目标列不完全遵循 `ExperimentConfig`。** 在线训练数据可使用 `csv_target_col` 和 `csv_drop_cols`，但 AC 元特征计算会按 `class`/`Class`/`CLASS`/`target`/`Target`，否则取最后一列；`csv_drop_cols` 不参与该阶段。
2. **离线/在线元特征必须同定义、同预处理。** 现有 AC 离线脚本与在线侧在采样、编码、标准化和最大特征数处理上存在差异；不应直接用知识库 211 维归一化特征训练 RF 后再让 AC 的 7 维在线特征调用。
3. **目标数据集不能参与自己的离线标签或优先级计算。** `_build_pruned_space` 按目标 dataset 名查询 priority；目标集若存在历史记录会产生泄漏，名称不匹配则静默失效。
4. **Potential Priority 对单配置没有意义。** 当前实现少于 5 条配置时返回全部超参数；如果每个 dataset-algorithm 只有一条配置，剪枝不会产生证据驱动的结果。
5. **算法选择在一个 run 内冻结。** `__choice__` 被固定为预测出的单个算法；AC 与 RS/BO 的全空间搜索语义不同，这不是适配器应抹平的差异。
6. **参数名与重要度前缀需要统一。** RF one-hot 后的特征名、`model__hp` 名称和 ConfigSpace 中的无前缀超参数名目前有不一致风险，可能导致重要参数被静默全部过滤。

## 4. LLM-CASH 当前接入缺口

### 4.1 LLM-CASH 的原生历史输入

`HistoryPool.from_dir()` 只扫描指定目录下的直接子文件 `*.json`。每个文件应表示一个任务：

```json
{
  "schema_version": 1,
  "task_id": "dataset_name",
  "task_type": "classification",
  "metric_name": "accuracy",
  "metadata": {
    "dataset": {}
  },
  "configs": [
    {
      "model": "random_forest",
      "hyperparameters": {"n_estimators": 300},
      "loss": 0.1,
      "score_percentile": 92.5
    }
  ]
}
```

SQLite 文件、pickle、FAISS 索引和嵌套的 `Dataset_Meta_Info` JSON 均不符合该接口。代码当前也没有把 `HistoryPool` 或 adapter 传给正常的 `LLMCASH.__post_init__` 路径；它会自行调用 `HistoryPool.from_dir(pool_dir)`。

因此以下做法都不成立：

- `HISTORY_POOL_DIR = DATA/Storage`；
- 把 `cash_kb.db` 改名为 `.json`；
- 只把 `kb_index.pkl` 放进 history 目录；
- 只切换 `DEFAULT_MODE` 为 `MODE_META_INFORMED`。

### 4.2 LLM-CASH 需要的转换

| LLM-CASH 字段 | 知识库来源/处理 |
|---|---|
| `task_id` | `Dataset_Meta_Info.Name`，但必须规范化 stem、OpenML id 和现有 baseline 名称 |
| `task_type` | 优先从原始任务记录/`dataset_raw_scores.json` 获取；否则从 CSV 重算并记录启发式来源 |
| `metadata` | 对每个历史任务从其自己的 CSV/已验证原始缓存生成；目标任务则使用目标 CSV，不能混用两者。不能把归一化元特征字典直接当作 LLM-CASH 可解释 metadata |
| `model` | `Algorithm_Configuration.Algorithm` 经 registry alias 映射到统一空间名称；不支持的 49 类算法应拒绝并记录原因 |
| `hyperparameters` | 从完整记录读取；去除算法前缀和 `__choice__`；按当前 `search_space.py` 做类型/条件/forbidden 校验，但不能悄悄修复后继续沿用旧 score |
| `loss` | 从原始 metric 按当前 baseline 的 lower-is-better 规则计算；不能直接使用 `Rank_Score` 或 `Config_Quality` |
| `score_percentile` | 可选；在**同一历史数据集、同一 metric、可比评估协议**的参考配置集合内计算，不能跨数据集合并 loss 排百分位；不能把 `Rank_Score` 改名后填入 |
| provenance | 必须在外置文件或审计表中记录原 record id、metric、转换状态和拒绝原因 |

### 4.3 LLM-CASH 的泄漏与规模问题

- Meta-informed 模式目前按 exact dataset 名排除当前任务；需要在适配层统一 dataset alias 和同系列任务排除，否则 `iris`、`iris_61`、`xxx.csv` 可能被当成不同任务。
- Context-Random 的采样函数当前没有目标任务排除参数，不能直接对包含目标任务的池进行采样。
- `RETRIEVAL_ALL` 会把同任务类型的全部任务送入上下文，不能把“读取了 353 个数据集”误称为“完整接入”；上下文规模可能超过模型窗口并改变方法行为。应使用明确的 `K`、相似度或随机策略，并在报告中披露。
- LLM-CASH 的 `loss` 假设越小越好；知识库同时存在 accuracy、F1、RMSE、log loss 等不同 metric，必须按 metric 分池，不能跨 metric 排序。
- 若同一数据集有多个来源、多个 metric 或同系列任务，必须先定义去重/分组规则，再生成 HistoryPool。

## 5. 推荐的只读适配架构

### 5.1 目录边界

建议新增 baseline 侧目录。**下面表示一个 task type、一个 metric、一个外层留出实例的资产包**，不是所有实验共用的一套训练产物。实际放在 `Baselines/data/knowledge_adapters/<task_type>/<metric>/<holdout_id>/` 下，manifest 固定目标/系列排除名单、允许历史任务集合及其摘要。可共享只读原始转换缓存，但每折 RF/priority 的训练输入必须按该 manifest 过滤；LLM 入口也必须绑定相同分组的 tasks 子目录。例如：

```text
Baselines/data/knowledge_adapters/<task_type>/<metric>/<holdout_id>/
├── manifest.json                 # 源快照、规则版本、任务/指标、排除名单、允许集合摘要
├── ac/
│   ├── meta_features.csv
│   ├── all_data.pkl
│   ├── meta_learner.pkl
│   ├── select_features.pkl
│   └── provenance.jsonl
└── llm_cash/
    ├── tasks/*.json              # TaskRecord 文件
    ├── rejected_records.jsonl
    └── provenance.jsonl
```

`DATA/Storage` 只读打开，推荐使用 SQLite URI `mode=ro` 的独立 reader；不要调用会 `CREATE TABLE`、切换 WAL 或 `commit` 的 `KnowledgeBaseStorage` 构造器。不要用 `build_kb_index()` 指向原始 `kb_index.pkl` 重建覆盖。

### 5.2 共享转换阶段

适配器应分为四个明确步骤：

1. **读取与快照**：读取 DB/index 的 mtime、记录源路径和转换规则版本；不写源目录。
2. **规范化任务**：统一 dataset stem、OpenML/系列身份、task type、metric，并建立排除清单。
3. **规范化配置**：算法别名映射到 `core/models.py` 注册名；参数按照 `core/search_space.py` 的当前定义校验；不对历史配置执行“修复后保留旧分数”。遇到非法/缺失配置则拒绝并记录。
4. **评分转换**：优先使用原始 score；根据 metric 计算 baseline loss；不能转换的记录进入 rejected 清单，不强行填 0 或 1。

**共同准入门槛（适用于第 6、7 节全部产物）**：先按 §10.1 将记录分为“语义可映射／仅可迁移候选／无法解释”。只有第一类可携带历史分数进入 AC 训练资产或严格 LLM-CASH 历史池；配置合法性检查不能替代源算法、流水线和指标语义核查。第二类仅作独立、无继承分数的候选清单，第三类拒绝并记录。历史评估协议不明的记录不得混入声称协议可比的排名或训练标签组。

运行入口还应核对 manifest 的 task type、metric、目标/系列排除名单与当前实验一致；不匹配即停止，不能自动换用全局资产。上述检查属于建议新增能力。

共享适配器只做数据语义转换，不调用 CRS 的 `compute_sim`、CRS 权重或 `Config_Quality` 作为竞争方法的默认评分。

## 6. AC 的可执行改造建议

### 6.1 最小可用方案

1. 从 SQLite 完整记录生成 AC 所需的外置 `all_data.pkl`：
   - key 使用统一的 `dataset_stem:::algorithm`；
   - 兼容 AC 的每条字典仅放参数和 `label`，约定 `label=-loss`、越大越好；原始 score、metric、task type、source id 放在关联的 provenance 文件，不混入参数字典被当作 RF 输入或超参数；
   - 同一 `(dataset, algorithm, metric)` 保留多条合格配置，而不是只保留一条。
2. 对每个数据集，从原始 CSV 用 AC 的**同一套 7 维函数**生成 `meta_features.csv`，而不是从 211 维 cache 截列。
3. 以历史任务为训练集、按 dataset/family 做 leave-one-out，训练并保存 `meta_learner.pkl`。
4. 只有当某 `(dataset, algorithm)` 有足够多、同口径的配置时才计算 `select_features.pkl`；否则明确回退全超参空间，并记录回退率。
5. 将外置产物路径通过 baseline 配置注入，而不是把文件复制回 `DATA/Storage`。
6. 对当前目标任务执行 dry-run：检查元特征列、预测算法、priority 命中、fast-forward 配置可构造性和最终空间大小，未通过则不启动实验。

### 6.2 重要的公平性约束

- 目标任务及其同系列任务必须在 AC 离线训练、priority 和 fast-forward 候选中排除。
- 训练标签要固定为一个 metric 和一个 loss 方向；若把知识库的 normalized/rank/quality 当代理标签，必须将 AC 标记为“知识库代理适配版”，不能声称是原始 AutoCASH 训练协议。
- 记录 AC 的 algorithm-selection hit rate、priority fallback rate、fast-forward hit rate 和随机初始化比例；否则最终结果无法判断是 AC 机制还是 fallback GA。
- AC 的单算法冻结语义应保留并在论文/结果表中明确：统一的是训练评估协议和底层空间定义，不是每个方法的导航范围。

### 6.3 不建议的做法

- 不建议直接把 211 维归一化特征映射为 AC 的 7 维输入。
- 不建议用每个算法只有一条默认配置的 `all_data.pkl` 宣称完成 Potential Priority。
- 不建议在缺少 `meta_learner.pkl` 时把 `random_forest` fallback 结果当作 AC 正常结果。
- 不建议为补齐 AC 产物而修改或重写知识库；应由只读转换脚本生成外置资产。

## 7. LLM-CASH 的可执行改造建议

### 7.1 最小可用方案

1. 新增只读 SQLite → `TaskRecord` 转换器，输出到 §5.1 对应 task type/metric/holdout 资产包内的 `llm_cash/tasks/`。
2. 每个 task 文件只包含通过以下检查的记录：
   - task type 可确定；
   - metric 有明确 lower-is-better loss 转换；
   - 算法能映射到当前统一 registry；
   - hyperparameters 能在对应条件子空间中原样构造；
   - 配置未被 adapter 静默修复。
3. 保留原始记录 id、dataset name、metric、原始分数、转换后的 loss、拒绝原因等 provenance。
4. 使用统一的任务排除器，在 HistoryPool 形成之前就排除目标 dataset 和同系列 dataset；不要只依赖 exact string exclusion。
5. 将检索策略固定为可审计的 `similarity` 或固定 `K` 的 `random`，记录每次 prompt 使用的 task ids 和 config ids。现有 `all` 忽略 K；若为其增加截断，需改代码并披露为预算受限变体。
6. 先用 `MODE_ZERO_SHOT` 验证运行链路（该模式不加载历史池，无需创建空目录），再用外置池验证 meta-informed；两者必须使用相同数据集、预算、随机种子和评估函数。

### 7.2 评分建议

优先级从高到低：

1. 如果原始记录中有原始 metric，按 `core/metrics.py` 的规则计算 loss；
2. 如果只有统一方向的原始 score，按已声明 metric 规则转换；
3. 只有 normalized/rank/quality 时，不生成伪造 `loss`，将记录标为不可用于严格 loss 版 LLM-CASH，或单独开展“相对质量代理”消融。

`score_percentile` 可留空；如使用，应在**同一历史数据集、同一 metric、可比评估协议**的参考配置集合内计算 `100 * count(reference_loss >= loss) / N`，与 `llm_cash.py::percentile_rank` 的方向一致。不同数据集即使同为 RMSE，也不能混排。源库已过滤低质量记录，因此这个百分位只代表声明的保留配置参考集，不代表全部 trial，更不是论文的私榜百分位。参考集合应在 top-K 提取前固定并记录。

**建议采用的默认参考集规则（尚未实现）**：

- 先完成任务隔离、语义准入、参数合法性和分数有效性过滤，再按历史任务、规范 metric、来源及已核实的评估协议分组。协议至少核对数据版本、切分或 CV 方案、预处理、训练预算和指标计算口径；仅来源相同不足以证明可比。
- 无法确认协议时，`score_percentile` 留空，不以猜测的协议编号合并。一个 task 有多个协议组时，预先选定并记录支持组，或另行扩展任务标识和解析契约；不要直接混入同一个 task 的排名。
- 默认不跨来源合并。只有源 trial 身份及配置、协议、分数均一致时才去除重复导入；不同已知 seed 的实际评估保留为不同观测，不擅自平均。身份或重复关系不明时暂不纳入百分位参考集，记录排除原因。
- 此时 N 表示去除重复导入后的评估观测数，而不一定是唯一超参数配置数；重复 seed 试验更多的配置权重更高，应披露该口径。若改为配置均权，须另行规定聚合规则。
- 在 top-K/提示词采样之前冻结参考集，保存成员 record ids、协议依据、去重规则及集合摘要；空参考集不计算百分位。该规则只定义保留历史观测的相对位置，不恢复源库已删除的 trial。

### 7.3 复现边界

当前 LLM-CASH 本地实现已经是面向统一 23 算法空间的项目适配版，并非原论文完整复现。接入本知识库后，应区分：

- **Zero-shot**：无历史任务；
- **Knowledge-adapted meta-informed**：使用本项目 SQLite 派生的只读 HistoryPool；
- **Context-Random**：从同一外置池抽样，但必须执行相同的任务/metric/系列排除。

如果使用全部 353 个任务，仍需限制 prompt 中实际注入的任务数，并报告池覆盖数、注入数、可用配置数和过滤数。

## 8. 验收清单

在任何正式实验前，建议完成以下静态/小样本验收：

### 8.1 知识库只读性

- [ ] reader 使用 SQLite `mode=ro`；
- [ ] 适配过程不调用 `put`、`flush`、`close` 写回源库；
- [ ] `cash_kb.db`、`kb_index.pkl` 的 hash/mtime 在转换前后不变；
- [ ] 所有输出都位于 `Baselines/data/knowledge_adapters/` 或其他源库之外。

### 8.2 数据语义

- [ ] dataset 名、stem、OpenML id 和系列名有统一表；
- [ ] task type 与 metric 已确定；
- [ ] 不同 metric 不混池；
- [ ] loss direction 已通过小样本人工核对；
- [ ] 每条派生记录都有源 record id 和转换状态。

### 8.3 AC

- [ ] 7 个在线元特征与离线训练特征逐列一致；
- [ ] `meta_learner.pkl` 能加载且标签均为当前 registry 算法；
- [ ] `select_features.pkl` 只对足够多配置的 pair 生效；
- [ ] fast-forward 配置能在当前 ConfigSpace 原样构造；
- [ ] 目标任务和同系列任务已做 leave-one-out；
- [ ] 记录算法预测、priority 命中和随机回退率。

### 8.4 LLM-CASH

- [ ] 每个 JSON 能被 `HistoryPool.from_dir()` 解析；
- [ ] 模型和超参数能映射到当前空间；
- [ ] 非法配置被拒绝而不是修复后沿用旧分数；
- [ ] meta-informed/context-random 都排除目标任务；
- [ ] prompt 审计记录包含 task/config 来源；
- [ ] zero-shot 与 knowledge-adapted 的唯一变量是历史知识注入。

## 9. 最终建议的实施顺序

1. **先做只读审计和转换统计**：不生成模型，不运行 LLM；统计可解析任务数、算法覆盖、metric 覆盖、可构造配置数和拒绝原因。
2. **先完成 LLM-CASH 外置 HistoryPool**：契约清晰、无需训练 RF，最容易验证“知识库确实被使用”。
3. **再构建 AC 的 7 维元特征和多配置 `all_data`**：先验证字段定义和数据集隔离，再训练 `meta_learner`/priority 资产。
4. **最后做 baseline dry-run 和小规模人工核验**：确认配置没有被静默修复、分数方向正确、prompt/adapter 没有泄漏。
5. **正式实验时分别报告 faithful/adapted 版本**：明确 AC 与 LLM-CASH 是在项目统一空间和评估协议上的适配实现，不把外置派生资产或 CRS 原生指标描述成原论文原始输入。

## 10. 关键补充：不能把格式兼容误当成实验等价

### 10.1 已见到的真实记录障碍

本次使用只读 SQLite 连接抽查 3 条记录，不代表全库分布：

| 源记录 | 实际内容 | 适配结论 |
|---|---|---|
| `askl_52cb62d8afe8a6a3` | `gradient_boosting` 含 `max_bins`、`l2_regularization`、`early_stop`，同时含 quantile-transformer 参数 | 不能只按同名映射到 sklearn 普通 GradientBoosting；须核查 AutoSklearn 源组件实现及其参数变换 |
| `askl_256badb40980de89` | `passive_aggressive` 同时带类别合并、缺失填充、分位数缩放参数；metric 为 `average_precision` | 只保留模型超参数会改变流水线；现有 baseline 的 metric 注册不包含 average_precision，不能改名冒充 roc_auc |
| `askl_7df5e0051d37def0` | `mlp` 使用 `hidden_layer_depth`、`num_nodes_per_layer`、`early_stopping="train"`；metric 为 `log` | 需按来源转换网络结构与训练语义；`log` 极性/含义尚未核实，暂不计入严格评分池 |

据此建议把记录分为三类：

1. **语义可映射**：算法实现、参数变换、指标语义有明确依据；可作为带来源标记的历史证据，但历史切分/预算仍不等于当前评估。
2. **仅可迁移候选**：去除流水线、裁剪参数或填充未知默认值会改变模型。可作为明确声明的 warm-start 候选，不能宣称历史分数是新配置的实测值；若要成为带当前协议分数的证据，需另行授权在库外重新评估并计入预算。
3. **无法解释**：算法、任务或 metric 语义无法确认；拒绝并记录，不伪造缺失数据。

完整配置合法性校验只是必要条件，不足以证明源流水线与 baseline 等价。第一阶段应先量化三类覆盖率，不能承诺 49 个源算法全部映射到统一空间。

### 10.2 AC 必须修改的具体接入点

以下均为后续建议，本文没有实施代码修改：

- [ac.py:95-103](baselines/hpo/ac.py#L95-L103)：支持显式外置资产目录；四个路径在模块导入时已计算，事后仅覆盖 `ROOT` 不会重新计算它们。
- [ac.py:386](baselines/hpo/ac.py#L386)：`X = df[feature_cols].fillna(X.mean())` 在赋值前引用局部变量 X，有至少 5 条有效配置时才可能暴露该错误。须先构造 X，再按数值/类别列分别处理缺失；旧文档将其仅归于 pandas 版本问题不准确。
- [ac.py:388-406](baselines/hpo/ac.py#L388-L406)：one-hot 后的重要度不能与原始参数列直接 zip；须按编码列到原参数的映射汇总，统一输出无前缀参数名。
- [ac.py:1051-1065](baselines/hpo/ac.py#L1051-L1065)：严格留出目标任务后，目标名 priority 查询必然失去依据。建议在**历史任务中先按同算法/metric/有效性过滤，再按 AC 七维 L2 找近邻**，从该历史 pair 取优先级；这属于需披露的近邻迁移适配，不是原代码已有能力。另一选择是在目标训练/验证部分做 probe，但所有 probe 必须计入在线预算，禁止接触测试结果。
- [ac.py:489-583](baselines/hpo/ac.py#L489-L583)：fast-forward 同样应先过滤有该算法有效配置的历史任务，再选最近邻，避免最近任务缺该算法而直接放弃；统一 `label=-loss` 的越大越好排序。
- [ac.py:1067-1113](baselines/hpo/ac.py#L1067-L1113)：从 runner 注入的任务合法空间派生子空间；明确未搜索参数的固定值，保留条件和 forbidden 约束，最终配置需能在 runner 全空间中构造。不能仅删除超参数后依赖模型隐式默认值。
- [ac.py:985-998](baselines/hpo/ac.py#L985-L998)：使用与 runner 相同 target/drop 列及可访问训练数据边界。RF 标签建议定义为该历史任务、选定 metric、可比来源中各算法最佳合法记录的 argmin loss；未观测算法不当作失败，并报告历史搜索预算不均造成的 best-of-history 偏差。

`all_data.pkl` 的 key 不含 metric，因此兼容旧接口的资产包必须按 task type/metric 分开，不能把多个 metric 塞进同一个 key。RF 与 priority 的训练数据也必须先按外层目标任务/系列留出，不能训练一个包含所有评测任务的模型再只在 fast-forward 排除目标。

Auto-CASH 原论文面向分类；将七维特征（含目标类别比例和类别数）直接用于回归缺乏原方法依据。建议分类作为主比较，回归明确标为扩展并分别训练，不能混成同一个未经说明的 Auto-CASH 结果。

### 10.3 LLM-CASH 必须修改或澄清的接入点

- [llm_cash.py:1988-2034](baselines/hpo/llm_cash.py#L1988-L2034)：最小路线是外置 JSON，随后设置 `history_pool_dir` 指向 **tasks 子目录**；另一路线是显式注入已构造的 `HistoryPool`，需要改构造/工厂接口，现有 `from_records(adapter=...)` 不会自动被正常入口使用。
- [run_llm_cash.py](examples/run_llm_cash.py)：当前默认 zero-shot；切换模式、历史目录与实际传入的检索策略都要配置到实例。注释中的模块级 `RETRIEVAL_STRATEGY` 赋值不会替代 `__post_init__` 中直接使用的默认 `RETRIEVAL_ALL`。
- `all` 当前忽略 k；“all 限制 K”不是现成功能。若采用近邻 top-K，需要作为预算受限适配披露；可保留小型、预先冻结的支持任务池内的 all 作为对照。还要限制每任务配置数和总 token，而非只限制任务数。
- Meta-informed 与 Context-Random 应先得到相同的允许历史任务集合；配置级随机采样会偏向记录多的任务，若改成任务均匀采样，必须声明采样分布发生改变。
- [llm_cash.py:249-250](baselines/hpo/llm_cash.py#L249-L250) 的 `TEST_SIZE=0.3` 与 [runner.py:29-36](baselines/evaluation/runner.py#L29-L36) 外层 0.2 测试划分不一致。应由实际 split 产生 metadata；目标任务统计不得从测试标签生成。历史 metadata 也须记录统计使用的数据范围。
- JSON 示例中的空 `metadata.dataset` 仅展示解析结构，不是可用知识。必须填入与目标任务可比的样本数、特征统计、目标类型等；任务标签存在启发式判定历史，不能把归一化的 `task_type=0.5` 直接解码成 classification。
- Zero-shot 本身不加载历史池，测试时无需创建空目录；meta-informed 的空/损坏目录应作为配置错误，不能以静默降级掩盖。

### 10.4 证据与本次工作边界

主要实现依据：

| 主题 | 代码位置 |
|---|---|
| SQLite 构造器会设置 WAL、建表、commit | [cash_storage.py:23-54](../DATA/Storage/cash_storage.py#L23-L54) |
| 紧凑索引与重建路径 | [kb_index.py](../DATA/Storage/kb_index.py) |
| 原始指标、超参数写入及 CQ 过滤 | [3.Build_CASH_KB.py:229-268](../DATA/raw_sources/pipelines/3.Build_CASH_KB.py#L229-L268) |
| NormalizedPerformanceScore 与 RankScore 生成 | [_pipeline_common.py:189-326](../DATA/raw_sources/pipelines/_pipeline_common.py#L189-L326) |
| AC 七维定义及加载接口 | [ac.py:67-194](baselines/hpo/ac.py#L67-L194)、[ac.py:981-1163](baselines/hpo/ac.py#L981-L1163) |
| LLM-CASH 历史对象、JSON 读取与检索 | [llm_cash.py:1178-1485](baselines/hpo/llm_cash.py#L1178-L1485) |
| 统一配置构造 | [llm_cash.py:803-890](baselines/hpo/llm_cash.py#L803-L890)、[search_space.py](baselines/core/search_space.py) |

本次执行了 SQL SELECT 规模统计、3 条完整记录字段抽样、AC 本地小型 pickle 读取和静态代码核查；未执行训练、LLM 调用、知识转换导出或 baseline 修改。最初规模统计使用普通 SQLite 连接但仅执行 SELECT，后续抽样使用 `mode=ro`；没有取得完整的前后文件 hash，因此不将本次检查描述成已通过严格字节级不可变验收。没有主动执行任何知识库写操作。

尚未完成：49 类算法逐类映射、全部 metric 分布、严格可映射记录覆盖率、源流水线等价性及历史评估 split/预算核验。文中“建议目录、适配器、训练产物”均是后续实施方案，不是已生成资产。

## 11. 总结

现有知识库为两个 baseline 的知识驱动适配提供了大量可复用资产，**但严格映射后的有效覆盖率尚未统计，不能仅凭 361 万条就保证完全适配**。它不是 AC 或 LLM-CASH 可以直接读取的格式。真正需要新增的是**只读转换和方法侧派生资产**，不是修改知识库：

- 对 AC，核心工作是把现有记录转换为与 AC 七维元特征、算法标签、多配置超参数历史和 loss 语义一致的离线资产，并修正/规避命名、泄漏、单配置 priority 和静默 fallback 问题。
- 对 LLM-CASH，核心工作是把 SQLite 嵌套记录转换成任务级 `TaskRecord` JSON/内存对象，完成算法/参数/metric/loss 映射，并显式处理任务隔离和 prompt 规模。
- 两者都必须保留 provenance、拒绝原因和回退率；否则“接入知识库”无法被验证，也无法解释最终性能。
