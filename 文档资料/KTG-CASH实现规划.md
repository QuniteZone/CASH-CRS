# KTG-CASH 实现规划

> 对应设计文档：[第二阶段求解CASH问题优化设计方案V4.md](../%E7%AC%AC%E4%BA%8C%E9%98%B6%E6%AE%B5%E6%B1%82%E8%A7%A3CASH%E9%97%AE%E9%A2%98%E4%BC%98%E5%8C%96%E8%AE%BE%E8%AE%A1%E6%96%B9%E6%A1%88V4.md)

> 本文只回答一件事：如果现在开始实现 KTG-CASH，代码放哪、每个文件干什么、要改哪些既有入口、制品怎么组织、哪些细节会出问题。不讨论方法价值，只讨论怎么落地。

---

## 0. 结论先行

| 目标 | 工作量 | 说明 |
| --- | --- | --- |
| 离线地形块 v1（344×23 的 V/E/Q + 族级依赖） | 3–4 个工作日 | 含构建、校验、holdout、覆盖报告；构建一次约 2–4 小时 |
| 运行时无 LLM 版（确定性生成 + 状态机 + 在线更新） | 3–4 个工作日 | 用来验证合法率、预算、块激活、复合块、任务层，不接 LLM 也能跑满 50 次 |
| 接入 LLM + 修复循环 + 审计 | 2–3 个工作日 | 生成式方法的主体风险集中在这里 |
| 先导 5 数据集 + 修问题 | 2 天 | 先导通过后再开 35 数据集 |
| 论文级（35 数据集 + 8 组消融 + 重跑两个对照） | 再 2–3 周 | 主要是跑批、排错与结果分析 |

实现顺序：**离线块 → 运行时无 LLM 生成 → 在线更新 → LLM → 先导 → 正式跑批**。LLM 是最后接入的一层，前四步全部可以在没有 LLM 的情况下验证。

### 0.1 已确认的四条架构决策（2026-11-06）

| \# | 决策 | 结论 | 影响 |
| --- | --- | --- | --- |
| 1 | 运行时代码底座 | 复制 `KT-CASH.py` 为 `KTG-CASH.py` | 第三个分叉；用契约测试锁住第一阶段行为 |
| 2 | 目标元特征口径 | 35 个目标一律按全数据集口径（100%）全量重抽，不复用缓存；60% 训练划分只作预注册敏感性检查 | CASH-CRS 与 KT-CASH 的 35 个数据集全部重抽并重跑 |
| 3 | 在线更新 | 第一版完整实现任务层追加与收缩重排 | 状态管理复杂度上升，但符合 V4 全文 |
| 4 | 离线构建范围 | 全量 V/E/Q + 族级依赖；块级依赖 v1 不建 | 约 2–4 小时构建，支持复合块合并 |

### 0.2 三个必须先做、否则结果不可用的前置项

1. **元特征口径统一。** 35 个目标全部从 Benchmark CSV 全量重抽（100%），一律不读缓存——包括知识库中已有的 9 个来源数据集，也按同一路径重抽。目标向量只算一次并连同 CSV 哈希、`nr_inst`、`meta_feature_scope` 持久化。CASH-CRS 与 KT-CASH 的 35 个数据集结果全部按同一口径重跑，不复用任何旧结果。运行元数据写 `fair_isolation_claim=false`。
2. **地形块 holdout。** 知识库里包含 9 个基准数据集（cpu_act、houses、elevators 等）。地形块默认版本必须把 35 个基准数据集整体排除；复合块的近邻候选同样排除。不排除时只能作为“上界”汇报。
3. **离线止损探针。** 块建好后、写运行时之前，先用既有 4.../runs 的验证历史做一次检验：同一族内两次评估若只差一个活跃参数档位，块内 Δz 的符号能否预测在线验证分的改进方向。命中率 ≤0.55 就停，先回头检查块的定义，而不是继续写生成器。

### 0.3 元特征口径：全数据集提取（2026-11-06 决定）

**决定。** 35 个目标全部用 100% 全量数据抽取 168 维元特征，与 344 个来源缓存同口径；60% 训练划分只作预注册敏感性检查，不进入主表。

**理由：检索保真。** 元特征的作用是回答“目标像知识库里的谁”，两侧必须用同一把尺子测量。若目标走 60% 而来源走 100%，`nr_inst` 被系统性记为 $0.6F$，landmarking 的实际拟合样本从 $0.70F$ 降到 $0.42F$，目标在特征空间中被看成更小、更难的数据集，检索会偏向更小、更难的来源。这种偏移有方向、不能靠换随机种子消除，会直接污染“元特征匹配是否值得保留”这个消融的结论。全量口径下两侧都取 100% 数据，10k 行上限也一致，检索距离恢复同义。

**已知代价与处理。** landmarking、info-theory 的类别熵、complexity、model_structure 四组特征会读到测试划分。这是全量口径的固有代价，处理方式是：

- 运行元数据写 `meta_feature_scope=full_dataset` 与 `fair_isolation_claim=false`；
- 论文的限制声明如实写明“元特征在完整数据集上提取，包含测试划分信息”；
- 60% 口径作为预注册敏感性检查：同一批数据集重算，只报告 top-10 邻居重合率与最终得分差，不进入主表；
- 需要区分的是：测试集不参与配置拟合与验证选择，元特征只影响检索起点。主结论的隔离性来自划分本身，元特征的全量口径是检索保真的代价，两者在论文中分别陈述，不能合并成“完全无泄漏”。

**实现口径。**

- 新增 `meta_feature_source=extract_full`：绕过 `raw_training_data`，直接读完整 benchmark CSV；10k 行上限与来源缓存一致。
- 35 个目标一律走 `extract_full`，不读缓存；即使知识库中存在同名来源向量，也不复用。
- 目标向量只算一次，落盘带 CSV sha256、`nr_inst`、`meta_feature_scope`；第二阶段不重算。

**代价。** CASH-CRS 与 KT-CASH 的 35 个数据集全部重抽并重跑（共 70 次方法运行）；344 个来源向量与 `Normalization_Stats_iqr.json` 不动。

---

## 1. 与 V4 设计文档需要先校正的九处口径

以下不是文字润色，是写代码前必须定死的语义。设计文档的现有表述在实现层面存在歧义或矛盾，逐条给出落地口径。

### 1.1 “未测节点”不是节点

V4 的提示词示例列了“未测节点：max_depth&gt;16 × min_samples_leaf 1-5 × n_estimators 512（当前地形块无记录，属外推）”，但节点表只收有记录的区间组合，这个组合并不在 $V$ 里。

**落地口径：** 未测节点是“区间网格上的组合减去节点表中已存在的组合”，运行时由代码枚举，不是知识库对象。提示词最多列 3 个，按与当前节点的汉明距离升序取，并标注 `extrapolation`。它们不参与边、不参与百分位、不作为生成落点，只能作为“这块地图还没走过”的提示。

### 1.2 活跃参数按族固定，不按块固定

V4 第（二）节第 1 步读起来像“每个块各自选活跃参数”。若真按块选，同一族在不同数据集上的节点坐标不同，复合地形块的节点对齐就无法定义。

**落地口径：** 活跃参数**按族全局固定**，在 `families.yaml` 中冻结。选取依据是该族在全库的累计记录覆盖（不是单块），取 3–4 个；同一族的所有块共用这套坐标。这样跨数据集的节点可以直接按区间组合对齐，复合块、族级依赖、族级先验才有一致的语义。

### 1.3 平衡度检验的对象是控制变量，不是“其余活跃参数”

V4 说“把其余活跃参数按区间分层构成列联表，计算两端的标准化均值差”。但相邻的定义已经要求“其余活跃参数落在同一区间”，两端在这些参数上完全相同，列联表退化为一点，检验恒通过。

**落地口径：** 平衡度检验的对象是**控制变量**——该族可调、但未进入节点坐标的参数（如随机森林的 `max_features`、`min_samples_split`、`subsample`）。对每个控制变量计算两端记录的标准化均值差，取最大值；超过 0.2 记 `unadjusted`。若该族没有控制变量，直接记 `adjusted`。提示词中对 `unadjusted` 的边降权并注明。

### 1.4 方向一致率需要定义“没有来源”的情形

**落地口径：** 按 `Source` 字段分组，每组独立估计 Δz；一致率 = 与总体估计同号的组数 / 总组数。只有一个来源时记 1.0，同时写 `single_source=true`；提示词中该边标注“单来源”。

### 1.5 $z$ 的退化情形

若某块内 `config_quality` 的 $\sigma<10^{-12}$，$z$ 无定义。**落地口径：** 该块全部记录 $z=0$，标记 `zero_variance`，并直接判为稀疏；不参与族级先验、不参与依赖估计。

### 1.6 族级先验的加权方式

V4 只说“同一族的全部地形块汇总”，没有给权重。**落地口径：** 对每个 `(family, param, 区间对)`，以各块的可用边数为权重加权平均 Δz；同时记录支持数据集数、同号比例、参与汇总的块数。只在 `usable=true` 的边上汇总，避免把 `unadjusted` 的边带进先验。

### 1.7 复合块的节点对齐与活跃参数

统一了 1.2 之后：复合块沿用主块的活跃参数坐标；来源块若缺少某个活跃参数（该族在某些数据集上没扫过），该来源不参与该节点对齐，其缺失记为 `unaligned`，不填 0。节点均值按记录数加权合并，边按可用边数加权（反向先取负），$Q$ 在合并后的节点上重算。

### 1.8 “当前最佳所在块”的判定

生成了新配置之后，配置本身不带来源数据集，所谓“当前最佳所在块”没有定义。**落地口径：** 每条生成候选在实例化时记录 `lineage_block`（它从哪个底座节点、哪个块起飞）；当前最佳所在块取该配置的 `lineage_block`。初始 10 条取推荐配置的来源块。审计里同时保留 `lineage_block` 与 `activated_block`（可能是复合块），两者不可混用。

### 1.9 LLM 输出是一个数组，不是单个对象

V4 的 JSON 示例是单条候选，但每轮要产出 4 条。**落地口径：** 输出为 `{"round": r, "candidates": [4 个对象], "next_round_family": {...}}`；`next_round_family` 在轮级只出现一次，不在每条候选里重复。校验器按模式数量（2/1/1）逐条检查。

---

## 2. 目录与文件职责

### 2.1 运行时：`Methods/_shared/baselines/hpo/`

```text
Methods/_shared/baselines/hpo/
├── KTG-CASH.py              # 由 KT-CASH.py 复制，类名 KTCASH → KTGCASH
└── KTG-CASH/
    ├── __init__.py          # 只导出
    ├── schema.py            # dataclass + JSON schema 常量（Candidate/Edit/ActivatedBlock）
    ├── landscape.py         # 块加载、节点定位、邻域展开、复合块合并、族级先验
    ├── prompt.py            # 提示词渲染（四部分 + 截断规则）
    ├── generate.py          # call_llm / 解析 / schema 校验 / 修复循环
    ├── instantiate.py       # 底座 → edits → ConfigSpace → 去重 → 差异度
    └── taskledger.py        # 在线任务层：z_task、节点残差、收缩重排
```

`KTG-CASH.py` 保留 KT-CASH 的：元特征抽取与归一化、知识库/索引加载、相似度检索、推荐队列构建、配置适配、`recommendation`/`diagnostics` 审计结构。

`KTG-CASH.py` 替换的：原 `_select_initial` 的覆盖度选点（保留思路、重写实现）、原 `_build_round`（候选池 → 生成）、原 LLM 策略（选择 → 生成）、原 `tell`（账本 → 任务层）。

原 `KT-CASH/rules.py`、`policy.py`、`llm.py` 不复用；`ledger.py` 可以借鉴收缩公式，但字段改为任务层语义。

因为目录名带连字符，模块导入沿用现有写法：

```python
from importlib import import_module
landscape = import_module("baselines.hpo.KTG-CASH.landscape")
```

文件头记录底本：

```bash
cd Methods/_shared/baselines/hpo
cp KT-CASH.py KTG-CASH.py
git log -1 --format=%H -- KT-CASH.py   # 写进 KTG-CASH.py 文件头
```

### 2.2 入口

```text
Methods/KTG-CASH/
├── run.py        # 20 行以内，调用 run_method_cli("KTG-CASH")
└── README.md     # 运行命令、预算口径、块版本、常见问题
```

### 2.3 离线构建：`DATA/Knowledge/ktg_cash/build/`

```text
DATA/Knowledge/ktg_cash/build/
├── derive_intervals.py          # 从搜索空间 + 知识库实际取值生成区间候选
├── select_active_params.py      # 按族选 3–4 个活跃参数，产出 families.yaml
├── build_blocks.py              # 主入口：DB → nodes/edges/quality
├── build_family_dependence.py   # 族级参数依赖
├── build_family_prior.py        # 族级边先验
├── apply_holdout.py             # 生成排除 35 个基准数据集的版本
├── validate_blocks.py           # 反称性、邻接、可用边、holdout、覆盖报告
├── preview_block.py             # 人类可读的块 dump
└── README.md                    # 构建命令、输入快照、已知数据问题
```

脚本通过 `sys.path.insert(0, "Methods/_shared")` 复用 `canonical_algorithm`、`adapt_configuration`、`build_search_space`，不复制映射表。

### 2.4 配置与制品

```text
Config/methods/ktg_cash.yaml          # 运行时配置
DATA/Knowledge/ktg_cash/
├── intervals.yaml                     # 区间定义（构建与运行共用）
├── families.yaml                      # 每族活跃参数（冻结）
└── v1/
    ├── blocks.db                      # SQLite：blocks/nodes/edges/quality/dependence/build_meta
    ├── blocks.holdout.db              # 排除 35 个基准数据集后的版本（运行时默认）
    ├── family_prior.json
    ├── family_dependence.json
    ├── coverage.csv                   # 23 族逐族覆盖
    ├── manifest.json                  # KB sha256、代码 commit、阈值、区间/族版本
    ├── build_config.yaml
    └── README.md
```

### 2.5 实验与测试

```text
experiences/6.KTG_CASH_Results/
├── README.md
├── configs/            # 先导与消融 plan YAML
├── analysis/           # 汇总脚本与 CSV
├── runs/               # gitignore
└── logs/               # gitignore

Methods/_tests/
├── test_ktg_landscape.py
├── test_ktg_instantiate.py
├── test_ktg_taskledger.py
├── test_ktg_prompt.py
└── test_ktg_contract.py
```

---

## 3. 离线构建规格

### 3.1 输入与过滤

- 读 `DATA/Storage/cash_kb.db` 的 `kv_store(key,value)`，按 `rowid` 分块 5000–10000 条流式解析，先落 `intermediate/records.parquet`。
- 每条取：数据集名、规范族、超参数、`Config_Quality`、`Source`、`task_type`。
- 过滤：`Config_Quality` 非有限丢弃；无法映射到 23 个规范族的记录单独计数（全库约 23%）；`adapt_configuration` 只保留显式映射的参数，`projected` 填充的记录不参与效应估计。
- 去重键：`(dataset, family, config_hash)`；不同 `Source` 的同一条记录保留一份，来源写入证据。

### 3.2 区间与活跃参数（冻结一次）

- 区间边界取自知识库实际扫描档位；每族每参数 3–4 档，边界值归左区间，最后一档为“&gt; 最后边界”。
- 类别型参数不分档，记为 `categorical`，不进入节点坐标。
- 活跃参数：候选 = 该族可调、≥2 档、非类别型；按全族累计记录覆盖降序取 3–4 个，冻结进 `families.yaml`。
- 产物：`intervals.yaml`、`families.yaml`、取值覆盖报告（每个边界在知识库中的出现次数）。

### 3.3 块、节点、边

逐块（dataset × family）执行：

1. 归位：每条记录按活跃参数落区间，形成 `combo`；`combo` 是节点唯一键。
2. 块内标准化：$z=(cq-\mu_L)/\sigma_L$；$\sigma<10^{-12}$ 时全块 $z=0$ 并标 `zero_variance`。
3. 节点：记录数、平均 $z$、代表配置（`cq` 中位那条）、百分位（在记录数≥3 的节点中、节点等权、并列取中位秩）。
4. 边：仅相邻节点（一个活跃参数差一档、其余相同），每对两条反向边，`dz = mean_z(src) - mean_z(dst)`。
5. 边统计量：两端记录数、平衡度（控制变量 SMD，见 1.3）、方向一致率（按 Source，见 1.4）。
6. 可估计性：可用边 = 两端≥3 且 balance=adjusted；可估参数 = 至少一条沿它的可用边；块稀疏 = 记录数&lt;200 或可用边&lt;3 或可估参数&lt;2。
7. 质量分布 $Q$：best node、百分位、$z$ 范围。

### 3.4 参数依赖（族级）

- 对每个族、每个参数对 $(i,j)$，把属于该族的所有块记录按 $j$ 的区间分层，各层内估计 $i$ 移动一档的 Δz（用块内 $z$）。
- 进入 `confirmed_dependence` 的条件：≥2 层、每层≥30 条、层间极差≥0.2、跨数据集同号比例≥0.7。
- 有完整 2×2 覆盖时，另算 $\Delta^2$。
- 产物 `family_dependence.json` 每条含：`pair_id`、族、参数对、分层效应、样本量、同号比例、status、`pooled=true`。
- 块级依赖 v1 不构建；提示词引用依赖时一律带 `pooled` 标记。

### 3.5 族级先验

- 对每个 `(family, param, 区间对)`，汇总所有 `usable=true` 的块边：以可用边数加权平均 Δz，记录支持数据集数、同号比例。
- 用于：稀疏主块的兜底入口、跨族生成的入口节点先验。
- 产物 `family_prior.json`。

### 3.6 holdout

- 读 `Config/datasets_benchmark_v2.yaml` 的 35 个数据集。
- 三种匹配：精确名、`openml_id`、名称主干（去掉 `_数字` 与 `-后缀`）。
- 生成 `blocks.holdout.db`：从 blocks/nodes/edges/quality 中删除匹配到的数据集；依赖与先验同步重算。
- `validate_blocks.py` 断言 holdout 中不出现任何基准数据集；匹配不上的写 `unmatched_benchmark_datasets.csv`，人工确认。
- 运行时默认读 holdout；若显式读全量，构建元数据标 `leakage_risk=true`，结果只能当上界。

### 3.7 SQLite schema

```sql
CREATE TABLE build_meta(key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE blocks(
  dataset TEXT, family TEXT,
  n_records INTEGER, n_failed INTEGER,
  mu REAL, sigma REAL,
  n_nodes INTEGER, n_usable_edges INTEGER, n_estimable_params INTEGER,
  best_node TEXT, z_min REAL, z_max REAL,
  sparse INTEGER, zero_variance INTEGER,
  PRIMARY KEY(dataset, family)
);

CREATE TABLE nodes(
  node_id TEXT PRIMARY KEY,
  dataset TEXT, family TEXT,
  combo TEXT,                 -- JSON: {param: interval_label}
  n_records INTEGER, mean_z REAL,
  representative_config TEXT, -- JSON
  percentile REAL, sparse INTEGER
);

CREATE TABLE edges(
  edge_id TEXT PRIMARY KEY,
  dataset TEXT, family TEXT, param TEXT,
  src_node TEXT, dst_node TEXT,
  dz REAL, n_src INTEGER, n_dst INTEGER,
  balance_smd REAL, balance_status TEXT,
  sign_agreement REAL, n_sources INTEGER, single_source INTEGER,
  usable INTEGER
);

CREATE TABLE dependence(
  pair_id TEXT, family TEXT,
  param_i TEXT, param_j TEXT,
  effect TEXT,                -- JSON: per-stratum dz
  n_strata INTEGER, n_records INTEGER,
  consistency REAL, delta2 REAL,
  status TEXT, level TEXT     -- family
);

CREATE TABLE family_prior(
  family TEXT, param TEXT,
  src_interval TEXT, dst_interval TEXT,
  dz REAL, weight REAL, n_datasets INTEGER, consistency REAL
);
```

索引：`nodes(dataset,family)`、`edges(dataset,family,param)`、`edges(src_node)`、`edges(dst_node)`。

### 3.8 manifest 与校验

`manifest.json` 至少含：KB 路径与 sha256、记录数、代码 commit、构建时间、区间版本、族版本、阈值快照、holdout 数据集列表、`families_with_edges / 23`、`blocks_sparse_ratio`。

`validate_blocks.py` 断言：

- 每条边 `dz == -reverse.dz`（浮点容差 1e-9）；
- 每个节点只属于一个块；
- 边两端属于同一块、恰好一个活跃参数不同；
- `usable` 与两端记录数、balance 一致；
- holdout 无基准数据集；
- 23 个族全部出现在 coverage，`no_rule` 型族写明原因。

---

## 4. 运行时状态机

### 4.1 初始化（首次 `ask()` 惰性执行）

1. 复用 KT-CASH 的检索初始化：加载 KB/索引、抽取并归一化目标元特征（全数据集口径 `extract_full`，100%）。
2. 加载 `blocks.holdout.db`、`family_prior.json`、`family_dependence.json`，校验 manifest 与 schema。
3. 构建推荐队列（复用 `_build_queue`），持久化完整 344 行相似度排序。
4. 按覆盖度选 10 条初始配置：同族≤2、至少覆盖 2 个族、来源尽量不同；并列按 `queue_index` 升序。
5. 初始化 `TaskLedger` 与轮次状态。

### 4.2 地形激活（每族一份）

```text
候选块 = 该族所有初始推荐配置的来源块
主块   = 记录数最多者；并列取相似度排名更靠前者（需在实现中固定，不允许任意）
若主块稀疏：
    在 holdout 后的 344 行排序里取该族前 3 个有块的来源，合并为复合块
    若不足 3 个，用可用的；若 0 个，退回族级先验
实测开始后：主块改由当前最佳的 lineage_block 决定
每次激活都写 activated_block 审计（主块/复合块/族先验、来源、距离、权重）
```

### 4.3 每轮 4 条的构造

| 轮次 | 同族 | 跨族 | 探索 | 说明 |
| --- | --- | --- | --- | --- |
| 第 1 轮 | 3 | 0 | 1 | 跨族槽位用于提交第一条预指定 |
| 第 2 轮起 | 2 | 1（上一轮预指定族） | 1 | 分类任务把 2 条同族中的 1 条改为“同族粗粒度移动” |

- **同族精修**：沿当前节点的一条可用边移动一档。
- **同族粗粒度**（仅分类）：目标节点与当前节点至少 2 个活跃参数不同，且目标节点存在；仍引用一条边说明主方向。
- **跨族**：底座为预指定族块的入口节点（`Q` 的 best node）代表配置。
- **探索**：块内随机节点，或当前最佳扰动（≥2 个参数不同），不引用边。

### 4.4 提示词组装与截断

四部分固定；数值上限：

- 邻域边：当前节点的相邻边最多 8 条，按 `|Δz|` 降序；`usable=false` 的边仍列出但标 `unadjusted`，最多 2 条。
- 依赖告警：涉及当前活跃参数的前 3 个参数对；一律标 `pooled`。
- 未测节点：最多 3 个，按汉明距离升序，标 `extrapolation`。
- 复合块：来源列表、距离、权重最多 3 行。
- 其余（已覆盖族、预算、当前最佳）各 1–3 行。

提示词整体按 token 预算截断（默认 3000 tokens，超出时先砍未测节点，再砍 `unadjusted` 边）。

### 4.5 LLM 输出与校验

```json
{
  "round": 3,
  "candidates": [
    {"mode": "same_family", "landscape_id": "...", "base_node": "V(...)",
     "edits": [{"param": "...", "from": ..., "to": ...,
                "reference": "E(...)|D(...)|null", "reason": "..."}],
     "hypothesis": "...", "question": "..."}
  ],
  "next_round_family": {"family": "catboost", "reason": "..."}
}
```

校验顺序：JSON 可解析 → 字段齐全 → 恰好 4 条 → 模式数量符合轮次 → `cross_family` 的族等于预指定族 → 引用对象在激活块中存在且与被改参数相关 → `from` 与底座配置一致（不一致时以底座为准并记 `from_mismatch`）。

### 4.6 实例化

1. `base_node` 不存在时，取当前块内汉明距离最近的节点，记录距离；并列取记录数多者。
2. 逐条应用 `edits`；参数名映射到统一搜索空间；类别型参数取合法值。
3. 条件参数（`max_depth_mode`、`max_features_mode`、`stopping_mode`）随编辑自动置位；不需要的条件参数删除。
4. ConfigSpace 校验；数值越界截断到最近合法值，类别值按有序候选就近替换，全部记录 `substituted`。
5. 规范化哈希去重（参数排序、浮点统一格式）；已评估则直接引用结果，不重复训练。
6. 差异度：`same_family` 至少一个参数不同且不落在同一节点；`explore` 至少两个参数不同。
7. 失败返回原因与合法范围；`repair_attempts` 默认 1（见第 9 节待定项）；再失败记失败并跳过，**不静默替换为随机配置**。

### 4.7 在线更新（完整实现）

每次 `tell()` 成功评估后：

1. 该配置按活跃参数映射到 `lineage_block` 的一个节点（找不到时取最近节点，记 `node_assigned_by=nearest`）。
2. 计算任务内 $z$：在同一块内、本任务已评估的配置上标准化在线验证分；块内不足 3 条或 $\sigma=0$ 时，用“相对该块当前最佳”的符号代替数值，并标 `sign_only`。
3. 节点任务均值：该节点上已评估配置的 $z_{task}$ 均值与条数 $n$。
4. 收缩后的节点得分：

$$
\hat z_{\text{node}} = z_{\text{off}} + \frac{n}{n+\lambda}\,(z_{\text{task,node}} - z_{\text{off}}),\quad \lambda=3
$$

5. 用收缩后的节点得分重算块内边值（保持反称）、`usable` 与百分位；标记 `online_updated=true`，提示词中注明明细。
6. 任务层只存在于本次运行，不写回 `blocks.db`；运行结束写入审计文件，可复现。

### 4.8 预算与停止

- 总预算 50 = 初始 10 + 40 次生成评估；失败试次计入预算（runner 的迭代次数口径）。
- 一轮中途预算耗尽，不再启动剩余候选。
- LLM 调用失败：默认中止本次运行并保留已有结果（`on_llm_failure: abort`）；消融实验可设 `degrade`，降级记录标 `fallback_reason`，且该运行不进入主结果。
- 停止条件：预算耗尽、达到预设性能目标、连续 3 轮无合法候选。

---

## 5. 需要改动的既有文件

| 文件 | 改动 | 不改的后果 |
| --- | --- | --- |
| `Methods/_shared/baselines/hpo/__init__.py` | `_ALIASES` 加 `ktg-cash`/`ktg_cash`/`ktgcash`；`load_hpo_method` 加 `ktg_cash_options` 与分支 | 工厂找不到方法 |
| `Methods/_shared/baselines/core/config.py` | `_METHOD_ALIASES`、`_CONFIG_SLUGS`、`build_constructor_options`、`run_method_cli`、`configure_llm_module` 增加 KTG-CASH | `--set` 丢失、密钥不生效、审计缺字段 |
| `Methods/_shared/baselines/evaluation/runner.py` | `StopIteration` 白名单加 KTG-CASH；审计文件保存分支加 `recommendation.json` | 预算耗尽抛异常；无法核对生成链 |
| `Methods/_shared/baselines/hpo/CASH-CRS.py`、`KT-CASH.py` | 新增 `extract_full` 模式：`_extraction_frames` 绕过 `raw_training_data`，直接读完整 CSV；模式校验枚举同步 | 35 个对照无法按全数据集口径重抽重跑 |
| `experiences/4.Baseline_Comparison_Results/common.py` | `METHOD_REGISTRY` 加一条 `KTG-CASH`（`kind: llm`）；或用 `experiences/6.../common.py` 自建 registry | 统一跑批调不到 |
| `Config/README.md` | 方法列表加 KTG-CASH，说明预算与块版本 | 文档不一致 |
| `.gitignore` | 忽略 `experiences/6.KTG_CASH_Results/{runs,logs}/`、`DATA/Knowledge/ktg_cash/intermediate/` | 大文件入库 |

**不要**修改 `experiences/4...` 的任何结果文件。KTG-CASH 的结果写到 `experiences/6.KTG_CASH_Results/`。

---

## 6. LLM 接口

- 复用 `Methods/_shared/baselines/core/llm_client.py` 的 `call_llm()` 与 `extract_json()`。
- 密钥只从环境变量读；运行前 `set -a; source Config/.env.local; set +a`，任何日志、提示词、审计文件都不得写入密钥。
- 模型与超参从 `Config/llm.yaml` 继承；`max_tokens` 至少 4096（推理模型会先输出 reasoning）。
- 每次调用保存提示词与原始回复到 `Methods/_results/prompts/ktg_cash/`，文件名带 `dataset/round/hash`。
- 解析失败：剥代码围栏 → `extract_json` → schema 校验 → 带错误信息重试一次 → 仍失败按 4.8 处理。所有原始回复进审计。
- 提示词与回复按内容哈希缓存，重跑同一配置不重复计费（可选，调试期建议开启）。

---

## 7. 测试与验收

### 7.1 单元测试

- `landscape.py`：边反称、邻接判定、可用边统计、复合块加权、holdout 断言、节点最近邻定位。
- `instantiate.py`：条件参数置位、类别值近邻替换、去重、差异度、`from_mismatch`。
- `taskledger.py`：$n=0$ 时等于离线值；$n\to\infty$ 时趋近任务均值；$\lambda$ 单调性；`sign_only` 分支。
- `prompt.py`：截断顺序、未测节点数量、复合块标注。
- `schema.py`：缺字段、模式数量不符、跨族族名不符。

### 7.2 契约测试

假 LLM（固定返回 4 条合法 JSON）跑 `iris`，`max_iterations=5`：

- history 长度 = 5；
- 每个 `ask()` 返回的配置通过 ConfigSpace；
- `tell()` 后任务层有记录；
- 审计文件包含每轮的激活块、4 条候选、引用对象、修复记录；
- 与 KT-CASH 共用同一检索 profile 时，初始 10 条一致。

### 7.3 集成测试

1 分类 + 1 回归，`max_iterations=50`，真实 LLM：

- 无非法配置进入训练；
- 无重复训练；
- 预算不超；
- `StopIteration` 被 runner 正确吞掉；
- 测试集结果写出。

验收：以上全绿，且先导 5 数据集的合法率 ≥90%、引用率 100%、修复后合法率 ≥97%。

---

## 8. 先导实验与止损

- 数据集：`scene_312`、`students-dropout`（分类），`seoul-bike`、`appliances-energy`、`concrete_compressive_strength_44959`（回归）。
- 对照：RS、CASH-CRS（全数据集口径重跑）、KT-CASH（同口径）、KTG-CASH。
- 指标：测试分、best-so-far 曲线、达到 CASH-CRS 最终最佳所需评估数、合法率、重复率、修复成功率、引用率、预指定执行率、块命中率、LLM 调用次数与 token。
- 止损：先导 5 个数据集若 KTG-CASH 在 4/5 上不优于同口径 KT-CASH，先停止扩量，检查是块的方向无效还是生成器无效（用 `shuffle_edges` 判别）。

---

## 9. 分阶段排期

| 阶段 | 内容 | 预计 | 产出 |
| --- | --- | --- | --- |
| P-1 | `extract_full` 模式、35 个目标向量全量重抽与落盘 | 0.5–1 天 | 统一口径的目标元特征 |
| P0 | fork `KTG-CASH.py`、注册、配置、假 LLM 契约测试 | 0.5–1 天 | 能跑 5 次预算的空壳 |
| P1 | 区间与活跃参数冻结 | 1 天 | `intervals.yaml`、`families.yaml`、覆盖报告 |
| P2 | 块构建 V/E/Q + 校验 | 1.5–2 天 | `blocks.db`、`coverage.csv` |
| P3 | 族级依赖、族级先验、holdout | 1–1.5 天 | `family_dependence.json`、`blocks.holdout.db` |
| P4 | 运行时激活、复合块、起点选择 | 1–1.5 天 | 无 LLM 可跑到第 10 轮 |
| P5 | 提示词、LLM 生成、实例化、修复 | 2 天 | 每轮 4 条合法候选 |
| P6 | 在线更新、预算状态机、审计 | 1–1.5 天 | 50 次完整运行 |
| P7 | 测试 + 先导 5 数据集 + 修问题 | 2 天 | 先导结果表 + 问题清单 |
| P8 | 35 数据集 + 8 组消融 + 35 个 CASH-CRS/KT-CASH 重跑 | 2–3 周 | 论文级结果 |

P0–P7 合计约 8–10 个工作日。

---

## 10. 风险与应对

| 风险 | 表现 | 应对 |
| --- | --- | --- |
| 三份分叉代码不同步 | CASH-CRS 修复不进入 KTG-CASH | 文件头记底本 commit；第一阶段只加钩子；契约测试锁队列 |
| 块构建慢 | 371 万条 JSON 解析 30–60 分钟 | 分块 + parquet 缓存；按数据集分片断点续建 |
| 复合块对齐失败 | 来源块活跃参数缺失、节点对不上 | 1.7 的 `unaligned` 规则 + 覆盖率报告 |
| 生成合法率低 | 非法值、条件参数缺失 | 实例化替换 + 修复一次 + 严格输出规范；合法率&lt;90% 回退到“只改 1–2 个参数” |
| 引用造假 | LLM 引用不存在的边 | 校验器强制对象存在且与参数相关；引用率单独统计 |
| 分类过拟合验证集 | 验证分高、测试分低 | 分类配比改为 1 精修 + 1 粗粒度；验证分接近时优先高记录数节点 |
| 在线更新放大噪声 | 任务层把 1–2 条观测当成方向 | $\lambda=3$ 收缩 + `sign_only`；更新后的值单独标注 |
| 元特征口径回退 | 有人重新打开训练划分路径 | 配置层断言 benchmark 目标必须全数据集口径；目标向量落盘带 CSV 哈希与 `meta_feature_scope` |
| 测试划分进入有监督元特征 | 审稿人质疑评估隔离 | 运行元数据写 `fair_isolation_claim=false`；论文限制声明如实写明；60% 口径作预注册敏感性检查 |
| 泄漏 | 基准数据集进入块或近邻 | holdout 版本 + 校验断言 + `leakage_risk` 标记 |
| 预算不可比 | 50 vs 100 | 同时报告“对齐 50”与“全预算”两套结果 |

---

## 11. 仍需你拍板的六个小决策

| \# | 决策 | 选项 | 我的建议 |
| --- | --- | --- | --- |
| 1 | 非法生成是否允许当轮修复 | 0 次 / 1 次 | 1 次；你在摘要里划掉了“允许修正一次”，但（四）第 5 步仍保留该机制，二者需统一 |
| 2 | LLM 失败策略 | 中止 / 降级贪心 | 主实验中止；消融实验降级并标记 |
| 3 | 分类任务的“粗粒度移动”定义 | 跨 2 个节点 / 改 2 个参数 | 改 2 个活跃参数且目标节点存在，主方向仍引用一条边 |
| 4 | 探索槽的底座 | 随机节点 / 最佳扰动 | 以最佳扰动为主，随机节点作兜底 |
| 5 | 复合块近邻数 | k=3 固定 / 按可用块动态 | 固定 3，不足时用可用的，并在审计中记录 |
| 6 | 族级先验的权重 | 可用边数 / 记录数 | 可用边数，和复合块合并的权重保持一致 |

---

## 12. 一句话总结

离线先把“每个数据集 × 每个族的地形块”建对，运行时先在没有 LLM 的情况下把预算、激活、复合块、在线更新跑通，最后再接生成——生成器只是把“沿哪条边走”变成具体参数值。任何一步省略，最后都会在 35 个数据集上以“合法率低、引用造假、块稀疏”中的某一种形式返工。