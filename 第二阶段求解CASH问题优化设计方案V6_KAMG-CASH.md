# V6 设计方案：KAMG-CASH

> 版本 v0.8（2026-11-10）

---

## 1. 总体流程

### 1.1 流程总览

```text
┌───────────────────────────────────────────────────────────────┐
│ 离线知识库                                                     │
│   KT 规则表：51 条确认规则  ──► 共性知识（静态，每轮相同）       │
│   KTG 地形：3,138 个块       ──► 个性知识（每轮按子集重新聚合）  │
└──────────────────────────────┬────────────────────────────────┘
                               │
数据集 ─► 元特征 ─► CASH-CRS 检索 ─► 推荐队列 S（50 条）
                                          │
                                          ▼
                                 评估 S 50 条（train → val）
                                          │
                                          ▼
                          历史 50 条 + 依据评估得分重排序，得到新队列
                                          │
        ┌─────────────────────────────────┘
        ▼
   ┌─► 第 r 轮（r = 1..10）
   │     1) 按照排序，取队列子集 10 条配置
   │     2) 子集涉及的数据集 × 算法族 → 多个块 → 按族聚合 = 个性知识
   │     3) 拼 prompt：任务 + 数据集概况 + 搜索空间 + 历史 + 共性知识 + 个性知识
   │     4) LLM → 5 条配置 → 校验 → 评估
   │     5) 更新历史 / 当前最优
   └──── r ← r + 1（未满 10 轮且预算未用尽）
        │
        ▼
   10 轮结束 / 预算用尽
        │
        ▼
   验证集最优 → refit train+val → test
```

总预算 $B=100$，由队列评估 50 次与 LLM 生成配置评估 50 次构成。

**选择准则。** 它回答"两个配置谁更好"，而非"用哪个指标训练"。分类任务按 $(1-\mathrm{Accuracy},\mathrm{LogLoss})$ 字典序比较，回归任务按 $(\mathrm{MSE},\mathrm{MAE})$ 字典序比较；第一项相同则比较第二项，用于打破小验证集上离散指标的并列。

### 1.3 分步说明

**步骤 0：准备**

1. 读取数据集，固定 train / val / test 切分，与基线完全一致（test 占 20%，其余按 75/25 划分为 train 与 val，最终约为 60/20/20）。
2. 仅使用 train 的**原始数据**计算数据集概况，不使用预处理后的数据，以避免 AMG 中类别特征被编码后信息退化的问题。
3. 构建当前任务的搜索空间 $\mathcal{C}$：分类任务 22 个模型，回归任务 18 个模型。

**步骤 1：CASH-CRS 检索**

1. 在 train 上计算 35 维元特征。
2. 6 个视图分别计算相似度，加权得到推荐分数。
3. 取前 50 个配置构成队列 $S$。每个条目记录：模型、超参数、源数据集、相似度、相似度排名、配置质量分。

**步骤 2：队列评估**

1. 对 $S$ 中每个配置依次执行 $E(c)$：在 train 上训练，在 val 上打分。
2. 记录：配置标识、模型、超参数、val 指标、源数据集、耗时、是否失败。
3. 配置标识相同者仅保留首次出现的条目。

**步骤 3：初始化**

1. 按选择准则 $J$ 对历史 $H$ 排序，取最优者作为当前最优配置 $c^\ast$。
2. 保留完整历史：50 个配置及其 val 指标与源数据集。
3. 统计每个算法族的已评估情况：评估条数、最优指标、中位指标。

**步骤 4：知识装配（每轮开始前执行，共 10 次）**

1. **共性知识 $K_g$**：加载 51 条 confirmed 且无条件的规则，按算法族分组，并附解读说明。每轮内容相同。
2. **个性知识 $K_s$**：
   1. 取本轮队列子集：第 $r$ 轮取队列索引 $(5(r-1)+i)\bmod 50$，$i=0,\dots,9$，即 10 条，步长 5，最后一轮回绕；
   2. 列出子集涉及的全部 $(\text{算法族},\text{源数据集})$ 对，每一对对应一个 KTG 块；
   3. 按算法族分组，将同族的块按记录数加权聚合为一个**族级地形**；
   4. 每个族级地形给出：来源（数据集数 / 块数 / 记录数）、本族参考配置、最多 8 条单参数方向、最多 2 个样本稀少区域、依赖告警：
      1. 仅聚合与当前任务类型一致的块，任务不一致的块不参与聚合；
      2. 参考配置取该族在当前队列子集内最优配置，直接以参数区间表示；不得改用其他节点顶替；
      3. 若参考配置所在节点没有可用边，只允许寻找与它恰好相差一个参数、且该参数只差一档的已测邻居作为参考点，并明确标注"参考点不是本族参考配置的位置"；找不到则不呈现该族的方向；
      4. 单参数方向不足 8 条时按实际条数呈现，不补造；
      5. 样本稀少区域指聚合后总记录数不超过 2 的节点，最多列 2 个，必须给出记录数，并排除本轮队列已覆盖的节点。
   5. 最多展示 3 个族，取子集中配置数最多的 3 个。
3. 输出两段文本：`rules_block` 与 `terrain_block`。

> **不直接呈现全部块的原因。** 10 条子集通常涉及 3–6 个算法族、5–10 个源数据集；直接呈现需 10–20 个块、百余行，内容重复且超出上下文预算。按族聚合后为 2–3 个族级地形，来源信息以标题中的计数保留，同时便于 LLM 横向比较。**聚合后过稀的处理。** 若某族聚合后节点数少于 3 或边数少于 4，则不聚合，直接呈现该族相似度最高的 1 个原始块，并标注 `single_block=true`。

**步骤 5：LLM 生成（第 $r$ 轮）**

1. 按 §3.2 构造 prompt，依次包含：任务描述、实际搜索空间（含使用规则）、训练集概况（一段话）、历史（最优 10 条与最近 10 条）、族级统计、共性知识、个性知识、输出要求。
2. 调用 LLM，温度 0.8。
3. 解析 JSON；解析失败则触发一次修复调用。
4. 逐条校验：模型名合法、参数名合法、取值位于定义域内、可被配置构建器实例化、配置标识不与 $H$ 重复。
5. 合法条目不足 5 条时随机补位，不终止流程。
6. 逐条执行 $E(c)$：train 训练，val 打分。每评估 1 条，预算减 1。
7. 更新历史 $H$、当前最优配置 $c^\ast$ 与各族统计。
8. 写入本轮日志：prompt、模型回复、合法/无效/补位条数、`source` 分布。
9. 若 $r<10$ 且预算未用尽，返回步骤 4，$r\leftarrow r+1$。

**步骤 6：终止**

10 轮结束或 100 次评估预算用尽，以先发生者为准。

**步骤 7：最终选择**

1. 在 val 上按选择准则 $J$ 取最优配置。
2. 在 train + val 上重新拟合该配置。
3. 在 test 上评估一次。
4. 写出 `final.csv.gz` 与 `recommendation.json`。

## 2. 知识的使用

### 2.1 共性知识：51 条确认规则（静态）

- 规则表共 652 条，其中 547 条为 `no_rule`（无统计结论），105 条有结论。
- 105 条 = 70 条 confirmed + 35 条 tentative；70 条 confirmed 中有 19 条带条件。
- 仅使用 **51 条 confirmed 且无条件的规则**，全部放入，不再按 $|\Delta z|$ 或算法族筛选。
- 51 条规则覆盖 12 个算法族：adaboost、bernoulli_nb、catboost、decision_tree、extra_trees、gradient_boosting、k_nearest_neighbors、libsvm_svc、lightgbm、mlp、random_forest、xgboost。
- 按算法族分组，每行一条，包含：区间迁移、$\Delta z$、支撑数据集数、符号一致率；仅适用于单一任务的规则额外标注 `[仅分类]` 或 `[仅回归]`。

### 2.2 个性知识：多块聚合为族级地形（动态）

每轮由队列子集确定所涉块，块集合随轮次变化。具体过程：

1. 子集 10 条配置去重，得到 $(\text{算法族},\text{源数据集})$ 列表。
2. 每个 $(\text{算法族},\text{源数据集})$ 对应一个块，因此涉及**多个块**；任务类型与当前任务不一致的块不参与聚合。
3. 同族的块聚合为族级地形：
   - 节点：按记录数加权平均 $z$；
   - 边：同一条边在多个块中出现时，以两端记录数的较小值加权；
   - 依赖：合并 confirmed 告警并去重。
4. 每个族展示：来源块数、总记录数、本族参考配置、最多 8 条单参数方向、最多 2 个样本稀少区域。
5. 最多展示 3 个族；过稀的族直接展示单个原始块。

**参考配置只能用真实配置。** 取该族在本轮队列子集内最优配置所映射到的节点；不用全局最优，因为地形证据来自该子集，锚点与证据无关会使方向失真。该节点没有可用边时，**不得**用其他节点顶替：若存在恰好相差一个参数、且只差一档的已测邻居，可作为参考点并注明"参考点不是本族参考配置的位置"；否则输出"该族暂无可用方向"。

**表示层与存储层分离。** 知识库用桶编号（`b0`–`b4`）存储，写入提示词前必须还原为参数区间或代表值。$z$ 与百分位只用于排序，不写入提示词；提示词只保留记录数、族内排名和每条方向的实测 $gain$。

统一定义 $gain=-\Delta z$，即**正值表示变好**，与规则方向一致。

### 2.3 知识的提示词表示与解读说明

规则与地形都要附带解读说明；说明文本由模板生成，措辞固定，只有数值与条目数随数据集变化。

```text
【解读说明】
- 每条规则描述：某算法族的某个参数从一个区间迁移到另一个区间时，配置质量的变化方向。
- Δz 为正表示迁移到右侧区间更优；为负表示变差。数值为块内标准差单位下的平均变化幅度。
- 支撑表示验证该规则的数据集数量；一致表示同号比例。两者越高，可信度越高。
- 标有 [仅分类] / [仅回归] 的规则只适用于对应任务；未标注者分类与回归均可用。
- 该方向来自 330 个数据集的平均统计，不必然适用于当前数据集；与历史冲突时以历史为准。

以下为全部 51 条规则，按算法族分组。

adaboost
  learning_rate              [0.3981,2.512) → [2.512,15.85)        Δz=-3.734  支撑=9    一致=0.78
  learning_rate               [2.512,15.85) → [15.85,100]          Δz=+1.896  支撑=7    一致=0.86

bernoulli_nb
  alpha                              [0,20) → [20,40)             Δz=-0.110  支撑=32   一致=0.72  [仅分类]
  binarize                          [0,0.2) → [0.2,0.4)           Δz=+0.137  支撑=34   一致=0.76  [仅分类]
  binarize                        [0.6,0.8) → [0.8,1]             Δz=-0.192  支撑=29   一致=0.76  [仅分类]

catboost
  l2_leaf_reg               [0.0631,0.3981) → [0.3981,2.512)      Δz=+1.288  支撑=35   一致=0.80
  l2_leaf_reg                 [2.512,15.85) → [15.85,100]         Δz=-1.362  支撑=28   一致=0.89
  learning_rate            [0.001,0.003981) → [0.003981,0.01585)   Δz=+1.916  支撑=18   一致=0.78
  learning_rate             [0.0631,0.2512) → [0.2512,1]          Δz=-1.502  支撑=47   一致=0.81

decision_tree
  max_features                     sqrt → None                    Δz=+0.178  支撑=47   一致=0.70
  min_impurity_decrease           [0,0.1) → [0.1,0.2)             Δz=-0.418  支撑=26   一致=0.81

extra_trees
  max_features                    [0.4,0.6) → [0.6,0.8)           Δz=+0.123  支撑=247  一致=0.71
  min_impurity_decrease           [0,0.1) → [0.1,0.2)             Δz=-0.275  支撑=32   一致=0.88
  min_samples_leaf                   [3,8) → [8,24)              Δz=-0.409  支撑=132  一致=0.78
  min_samples_leaf                  [8,24) → [24,69)             Δz=-0.390  支撑=76   一致=0.80
  min_samples_leaf                 [24,69) → [69,200]            Δz=-0.381  支撑=55   一致=0.89
  n_estimators                     [10,29) → [29,83)             Δz=+0.133  支撑=101  一致=0.79

gradient_boosting
  learning_rate            [1e-05,0.0002512) → [0.0002512,0.00631) Δz=+0.362  支撑=6    一致=0.83
  learning_rate              [0.1585,3.981) → [3.981,100]         Δz=-1.131  支撑=36   一致=0.81
  loss                       squared_error → absolute_error       Δz=-0.110  支撑=10   一致=0.80  [仅回归]
  n_estimators                     [10,29) → [29,83)             Δz=+0.224  支撑=94   一致=0.85
  n_iter_no_change                 [16,40) → [40,100]            Δz=+0.110  支撑=7    一致=0.71

k_nearest_neighbors
  n_neighbors                      [16,40) → [40,100]            Δz=-0.165  支撑=66   一致=0.71
  weights                       uniform → distance               Δz=+0.105  支撑=120  一致=0.71

libsvm_svc
  kernel                          rbf → sigmoid                  Δz=-0.198  支撑=51   一致=0.75

lightgbm
  learning_rate              [0.001,0.003981) → [0.003981,0.01585) Δz=+1.610  支撑=14   一致=0.79
  learning_rate               [0.0631,0.2512) → [0.2512,1]        Δz=-1.643  支撑=21   一致=0.86
  min_child_samples                [24,69) → [69,200]            Δz=-2.007  支撑=41   一致=0.95
  num_leaves                        [5,14) → [14,37)             Δz=+1.595  支撑=8    一致=0.88

mlp
  learning_rate_init     [1e-06,1.585e-05) → [1.585e-05,0.0002512) Δz=+0.144 支撑=22   一致=0.82
  learning_rate_init      [0.003981,0.0631) → [0.0631,1]          Δz=-0.126  支撑=23   一致=0.78
  max_iter                            [1,4) → [4,16)             Δz=+0.351  支撑=6    一致=1.00
  max_iter                           [4,16) → [16,63)            Δz=+0.259  支撑=7    一致=1.00
  max_iter                          [16,63) → [63,251)           Δz=+0.166  支撑=8    一致=1.00

random_forest
  criterion                  squared_error → absolute_error       Δz=-0.132  支撑=14   一致=0.93
  max_depth                          [2,5) → [5,10)              Δz=+0.461  支撑=6    一致=1.00
  max_depth                         [5,10) → [10,23)             Δz=+0.382  支撑=21   一致=0.95
  min_impurity_decrease           [0,0.1) → [0.1,0.2)             Δz=-0.681  支撑=42   一致=0.88
  min_samples_leaf                   [3,8) → [8,24)              Δz=-0.361  支撑=162  一致=0.81
  min_samples_leaf                  [8,24) → [24,69)             Δz=-0.275  支撑=98   一致=0.70
  min_samples_split                [11,24) → [24,56)             Δz=-0.268  支撑=29   一致=1.00
  min_samples_split                [24,56) → [56,128]            Δz=-0.297  支撑=28   一致=0.89
  n_estimators                     [10,29) → [29,83)             Δz=+0.156  支撑=120  一致=0.88

xgboost
  learning_rate            [1e-05,0.0002512) → [0.0002512,0.00631) Δz=+0.230  支撑=5    一致=1.00
  learning_rate              [0.1585,3.981) → [3.981,100]         Δz=-0.994  支撑=45   一致=0.87
  max_depth                          [1,2) → [2,5)               Δz=+0.194  支撑=110  一致=0.75
  n_estimators                     [10,29) → [29,83)             Δz=+0.143  支撑=107  一致=0.78
  n_estimators                   [240,693) → [693,2000]          Δz=+0.155  支撑=21   一致=0.86
  reg_lambda                   [0,204.8) → [204.8,409.6)         Δz=-0.533  支撑=24   一致=1.00
  subsample                        [0,0.2) → [0.2,0.4)           Δz=+0.163  支撑=93   一致=0.78
  subsample                      [0.2,0.4) → [0.4,0.6)           Δz=+0.111  支撑=110  一致=0.72
```

本示例为 students-dropout 第 8 轮队列子集的真实输出：10 条配置中 lightgbm 4 条、catboost 3 条、extra_trees 2 条，按族聚合后展示前 3 个族。

```text
【解读说明】
- 每条地形由若干相似数据集上同一算法族的块聚合而成，只描述该族参数空间中已实测的单参数方向。
- "本族参考配置"是本轮窗口内该族最优的已评估配置；地形不会用其他节点替代它的位置。
- 每条方向只改一个参数、移动一档；gain 为正表示该方向更好，为负表示更差。
- 排名表示本族参考配置所在节点在该族已测节点中的质量名次；记录数表示该节点的样本量。
- 单参数方向只说明"只动这一个参数"的效果；两个参数同时移动可能给出不同结果。
- 样本稀少区域（记录数 ≤2）只作探索提示，不能作为主要依据。
- 只有被该块覆盖的参数才有证据；未被覆盖的参数不要据此推断。

[族级地形 1] lightgbm（来源 2 个数据集 / 2 个块 / 425 条记录）
本族参考配置（本轮窗口内该族最优）：learning_rate=0.075（区间 [0.0631,0.2512)），num_leaves=18（区间 [14,37)），
          colsample_bytree=0.90（区间 [0.86,1]），min_child_samples=42（区间 [24,69)）
  该位置在相似数据集中共 2 条记录，没有可用的单参数实测方向；
  不存在只差一个参数、且只差一档的已测邻居，其余有边节点与它相差至少 2 个参数，参考价值不足。
  结论：该族暂无可用方向，不要据此调整 lightgbm；若要继续用它，请做组合式改动，不要做单参数微调。
样本稀少区域（记录数 ≤2，仅探索用）：
  colsample_bytree∈[0.72,0.86), learning_rate∈[0.003981,0.01585), min_child_samples∈[8,24), num_leaves∈[14,37)   2 条记录
  colsample_bytree∈[0.30,0.44), learning_rate∈[0.003981,0.01585), min_child_samples∈[24,69), num_leaves∈[14,37)   2 条记录

[族级地形 2] catboost（来源 2 个数据集 / 2 个块 / 400 条记录）
本族参考配置（本轮窗口内该族最优）：learning_rate=0.069（区间 [0.0631,0.2512)），l2_leaf_reg=2.15（区间 [0.3981,2.512)）
  depth / border_count / iterations 在该块内固定，不参与地形估计。
  该位置共 18 条记录；在本族 6 个已测节点中排名第 2。
  聚合排名第 1 的节点：learning_rate∈[0.01585,0.0631)、l2_leaf_reg∈[2.512,15.85)。
相似数据集上的单参数实测：
  learning_rate 0.069 → 降到 [0.01585,0.0631)   gain=-0.061   更差
  l2_leaf_reg   2.15  → 升到 [2.512,15.85)       gain=-0.031   更差
结论：两个方向单独看都更差。同时改两档（learning_rate 降档 + l2_leaf_reg 升档）在聚合后排名第 1，
      但两个来源数据集的排序相反（satimage 支持该组合，pendigits 不支持），该交互不够稳定，
      只宜作为一次尝试，不要当作确定结论。
样本稀少区域：无。

[族级地形 3] extra_trees（来源 1 个数据集 / 1 个块 / 56 条记录；single_block=true）
本族参考配置（本轮窗口内该族最优）：n_estimators=50（区间 [29,83)）
  min_impurity_decrease、min_samples_leaf、min_samples_split 在该块内固定，不参与地形估计。
  该位置共 14 条记录；在本族 4 个已测节点中排名第 1。
相似数据集上的单参数实测：
  n_estimators 50 → 降到 [10,29)     gain=-1.106   明显更差
  n_estimators 50 → 升到 [83,240)    gain=-0.032   略差
结论：n_estimators≈50 是该块内的峰值，方向明确；但该块只覆盖这一个参数，其余参数没有证据。
依赖：min_impurity_decrease、min_samples_leaf、min_samples_split 三者间存在 confirmed 交互；
      但本块未覆盖这三个参数，不据此给出方向。
```

---

## 3. 提示词设计

提示词的每一段都由代码按固定模板拼接，不经过任何 LLM 生成或改写，目前下面提示词是以中文呈现，实际你写代码时，需要以英文来处理。各块来源如下：

| 块 | 生成方式 |
| --- | --- |
| `search_space_block` | `ConfigurationSpace` 直接渲染模型、参数、定义域与默认值 |
| `dataset_profile` | 统计函数计算规模、特征、缺失与类别占比；领域与一句话描述从离线维护的元数据表读取；两者填入固定句式 |
| `history_block` / `family_block` | 对评测记录排序、截断、按族聚合后填入固定格式 |
| `rules_block` | 规则表过滤出 51 条后按族逐行渲染 |
| `terrain_block` | 块聚合结果按 §2.2 映射为参数区间后填入固定句式 |
| `output_example` | 固定常量 |

元数据缺失时，`dataset_profile` 只保留可计算的统计量，不补写领域描述。结论句、"该族暂无可用方向"等措辞由模板按固定条件选择，不现场生成。LLM 只根据这些已拼好的文本生成配置，不参与任何一段文字的撰写。

### 3.1 System

```text
你是一名面向表格数据的 AutoML 助手。目标是在有限预算内找到验证损失最低的配置，
而不是罗列常见模型。

每轮你会收到搜索空间、训练集概况、已评估配置、族级统计、共性知识和个性知识。

【证据优先级】
本数据集历史 > 个性知识 > 共性知识。任何知识与历史冲突时，以历史为准。
个性知识来自相似数据集，只对块内出现过的参数有效；地形写"暂无可用方向"时，
不要据此编造方向。
共性知识是跨数据集的平均方向，只用于历史证据不足时判断移动方向，不用于覆盖历史。

【选择策略】
1. 先看历史：当前最优族通常最值得继续投入。多数条目应围绕当前最优配置所在的族做
   有依据的局部改动，少数条目才用于换族或探索未覆盖区域；不要为了覆盖族数而牺牲质量。
2. 地形给出的是"只改一个参数、移动一档"的效果，不等于两个参数同时改的结果；
   地形结论建议成对尝试时，按结论执行。
3. 地形的参考点是本轮窗口内该族最优，不一定等于全局最优；与全局最优配置冲突时，
   以全局最优为准。
4. 同一轮 5 条彼此不能重复，也不能与历史中已评估的配置重复。

【硬约束】
只使用搜索空间列出的模型、参数和取值；参数名不带模型前缀；只给激活参数；
省略的参数取默认值；不写以 _mode 结尾的开关。任何越界条目会被整体作废。

【输出】
严格按 User 给出的 JSON 结构返回，不要输出解释、前后缀或 Markdown 代码块。
每条 why 要写明依据来自历史、共性还是个性；source 只能取 历史、共性、个性、探索，
并与 why 一致。证据不足时，在搜索空间内做小步探索；不要编造区间、参数、结论或历史结果。
```

### 3.2 User

```text
我有一个 {task_type} 问题，使用数据集 {dataset}。请推荐 5 个模型及其超参数。
5 条中至少 3 条用于改进历史表现最好的族，最多 2 条用于尝试其他族；不要为了覆盖族数而牺牲质量。

一、实际实验搜索空间

{search_space_block}

保持在搜索空间内：
1. 只使用上面列出的模型、参数和取值；
2. hyperparameters 里的参数名不带模型前缀（写 max_depth，不要写 xgboost__max_depth）；
3. 只给当前激活的参数；
4. 省略的激活参数使用默认值；
5. 遵守所有条件和禁止组合。

二、训练集概况

{dataset_profile}

三、已评估的配置

共 {n_eval} 条。下面按 loss 从低到高给出最好的 10 条（第一条即当前最优），另给最近的 10 条。
{history_block}

四、各算法族已评估情况

{family_block}

五、共性知识（跨数据集规则；正 = 变好）

{rules_block}

六、个性知识（相似数据集上的单参数实测；gain 正 = 变好）

{terrain_block}

七、输出要求

{output_example}

之前推荐过的模型：{tried_models}
如果还有没试过的模型族，可以考虑。

只返回 JSON：
{
  "analysis": "本轮基于什么参考信息、打算验证什么（≤120 字）",
  "configs": [
    {"model": "模型名",
     "hyperparameters": {"参数名": 取值},
     "why": "≤40 字",
     "source": "历史|共性|个性|探索"}
  ]
}
```

### 3.3 输出格式

```json
{
  "analysis": "共性提示树越多越好；个性显示当前深度已接近峰，先加树、不动深度。",
  "configs": [
    {"model": "xgboost",
     "hyperparameters": {"n_estimators": 900, "learning_rate": 0.05, "max_depth": 6},
     "why": "共性：树越多越好；个性：深度已接近峰",
     "source": "共性"}
  ]
}
```

### 3.4 修复提示

```text
以下条目无法执行：
{issues}

只重新输出这些条目，条数不变，结构相同。
只返回 JSON，不要输出解释文字。
```

### 3.5 辅助字段的构造

**搜索空间** `search_space_block`**。** 由 `ConfigurationSpace` 直接渲染，包含模型列表，以及每个模型的参数名、类型、定义域、默认值、是否对数尺度、激活条件与禁止组合。该项不可省略：LLM 不知道合法模型与参数定义域就会输出无法构建的配置。完整渲染约 1.75 万字符（分类，22 个族），紧凑渲染约 7.3 千字符；实现时保留模型名、参数名、定义域、默认值与条件，省略冗余描述。

**数据集概况** `dataset_profile`**。** 使用原始 train 统计，由代码填入固定句式，写成一段话而不是字段清单：领域与预测目标、全量规模、训练分区规模、特征数与类型、缺失率、类别数与类别占比、是否稀疏。领域与一句话描述来自离线维护的元数据表；缺失时只写可计算的统计量与任务类型，不补写描述。

```text
这是一个高等教育领域的表格分类任务：根据学生入学时的人口统计学信息、社会经济背景和首学期学业记录，预测其最终学业结局（退学、在读、毕业）。数据为 UCI students-dropout，全量 4424 条；本次仅使用训练分区 2654 条（全量按 60/20/20 切分）。共 36 个特征，均已数值化，缺失率 0.00；目标 3 类，最大类占比 0.4992、少数类占比 0.1794，类别分布不均衡；数据不稀疏。
```

**历史** `history_block`**。** 采用 trial 格式，一行一条，只放配置与结果：按 loss 从低到高取最好的 10 条，再按时间顺序附最近 10 条。§3.2 已写明"第一条即当前最优"，因此不再单列最优配置，避免与最好 10 条重复。

```text
最好的 10 条（按 loss 从低到高）：
- trial 1: model=random_forest, accuracy=0.7812, log_loss=0.4712, hyperparameters={"n_estimators": 480, "max_depth": 12}
- trial 2: model=xgboost, accuracy=0.7795, log_loss=0.4755, hyperparameters={"n_estimators": 512, "learning_rate": 0.061, "max_depth": 6}
...
最近的 10 条（按时间顺序）：
- trial 37: model=xgboost, ...
```

**族级统计** `family_block`**。** 每个已评估族一行，给出已评估数、成功数、最好损失、中位损失与最近 3 条，按收缩后的可信度排序（不是按最好分排序）：

```text
- 族 | 已评估 n | 成功 n | 最好损失 | 中位损失 | 最近 3 条
- xgboost | 14 | 14 | 0.2192 | 0.2249 | 0.2283, 0.2237, 0.2215
- random_forest | 9 | 9 | 0.2294 | 0.2350 | ...
```

**共性知识** `rules_block`**。** 直接渲染 §2.3 的 51 条规则：按算法族分组，每行写"参数 起区间 → 止区间 Δz=… 支撑=… 一致=…"，并保留 `[仅分类]` / `[仅回归]` 标记。规则只用参数名与数值区间，不引入内部编号。块内不重复标题，标题由 §3.2 的"五、共性知识"给出。

**个性知识** `terrain_block`**。** 由 §2.2 的族级地形渲染，必须遵守四条：

1. 参数一律写名称与区间（或当前值），不写 `b0`–`b4` 等内部桶编号。
2. 每条方向只写发生变化的那个参数，格式为"当前值 → 目标区间 gain=… 更差/更好"，不重复整组节点。
3. 本族参考配置没有可用边时，直接写"该族暂无可用方向"，不得用其他节点冒充它的位置；确需引用邻近节点时，必须写明"参考点不是本族参考配置的位置"。
4. 不写 $z$ 与百分位；只写记录数、族内排名、依赖告警，以及样本稀少区域（记录数不超过 2，最多 2 个，并排除本轮队列已覆盖的节点）。

这样渲染是因为 LLM 输出原始超参数，桶编号既要求它查表翻译，又容易被误读成"尚未尝试的新区域"。块内不重复标题，标题由 §3.2 的"六、个性知识"给出。

**输出示例** `output_example`**。** 使用 §3.3 的 JSON 片段，放在"七、输出要求"下、JSON 格式说明之前，只示范结构，数值不参与推荐。前面六部分已按"先事实、后知识"排好，示例放在输出处即可。

### 3.6 完整实例（真实拼接）

上面的模板用占位符表达结构；这里给出按 §3.2 顺序真实拼接的一份完整 User 提示词，用于检验模板在真实数据上是否可读、是否自洽。

实例场景：数据集 `students-dropout`，第 8 轮开始时的历史状态（85 条评估）。搜索空间与族排行榜取自同一次运行第 36 个生成槽的日志；共性/个性知识按 v0.8 规则渲染。有两处与最终实现不同，需要说明：

1. 该运行只落盘了 loss（=1−accuracy），所以历史里只有 loss；V6 实现须按 §3.5 同时记录 log_loss。
2. 搜索空间块取自现有 runner 的紧凑渲染（7,275 字符）；若按 §3.5 完整渲染（含激活条件与禁止组合），长度为 17,480 字符（22 个族）。

```text
我有一个 classification 问题，使用数据集 students-dropout。请推荐 5 个模型及其超参数。
5 条中至少 3 条用于改进历史表现最好的族，最多 2 条用于尝试其他族；不要为了覆盖族数而牺牲质量。

一、实际实验搜索空间

可用族（22）：adaboost、bernoulli_nb、catboost、decision_tree、extra_trees、gaussian_nb、gradient_boosting、hist_gradient_boosting、k_nearest_neighbors、lda、liblinear_svc、libsvm_svc、lightgbm、linear_model、mlp、multinomial_nb、passive_aggressive、qda、random_forest、ridge、sgd、xgboost

- adaboost
    algorithm: fixed SAMME
    learning_rate: float [0.01, 100.0] (log) 默认 0.1
    max_depth: int [1, 10] 默认 1
    n_estimators: int [10, 500] 默认 50
- bernoulli_nb
    alpha: float [0.0, 100.0] 默认 1
    binarize: float [0.0, 1.0] 默认 0
    fit_prior: one of ['True', 'False'] 默认 True
- catboost
    border_count: int [32, 255] 默认 128
    depth: int [1, 10] 默认 6
    iterations: int [10, 2000] 默认 100
    l2_leaf_reg: float [0.01, 100.0] (log) 默认 3
    learning_rate: float [0.001, 1.0] (log) 默认 0.1
- decision_tree
    criterion: one of ['gini', 'entropy', 'log_loss'] 默认 gini
    max_depth: int [1, 50] 默认 10
    max_features: float [1e-06, 1.0] 默认 1
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 128] 默认 2
    min_weight_fraction_leaf: fixed 0
- extra_trees
    bootstrap: one of ['True', 'False'] 默认 False
    criterion: one of ['gini', 'entropy', 'log_loss'] 默认 gini
    max_depth: int [1, 50] 默认 10
    max_features: float [1e-06, 1.0] 默认 0.5
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 128] 默认 2
    min_weight_fraction_leaf: fixed 0
    n_estimators: int [10, 2000] 默认 100
- gaussian_nb
    var_smoothing: float [1e-12, 0.01] (log) 默认 1e-09
- gradient_boosting
    criterion: one of ['friedman_mse', 'squared_error'] 默认 friedman_mse
    learning_rate: float [1e-05, 100.0] (log) 默认 0.1
    loss: one of ['log_loss'] 默认 log_loss
    max_depth: int [1, 20] 默认 3
    max_features: float [1e-06, 1.0] 默认 1
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 100] 默认 2
    n_estimators: int [10, 2000] 默认 100
    n_iter_no_change: int [1, 100] 默认 10
    subsample: float [0.5, 1.0] 默认 1
    validation_fraction: float [0.05, 0.3] 默认 0.1
- hist_gradient_boosting
    early_stopping: one of ['auto', 'True', 'False'] 默认 auto
    l2_regularization: float [0.0, 10.0] 默认 1e-08
    learning_rate: float [0.0001, 2.0] (log) 默认 0.1
    loss: one of ['log_loss'] 默认 log_loss
    max_bins: int [32, 255] 默认 255
    max_depth: int [1, 50] 默认 10
    max_iter: int [10, 2000] 默认 100
    max_leaf_nodes: int [2, 255] 默认 31
    min_samples_leaf: int [1, 200] 默认 20
    n_iter_no_change: int [5, 50] 默认 10
    validation_fraction: float [0.05, 0.3] 默认 0.1
- k_nearest_neighbors
    n_neighbors: int [1, 100] 默认 1
    p: one of ['1', '2'] 默认 2
    weights: one of ['uniform', 'distance'] 默认 uniform
- lda
    shrinkage: one of ['None', 'auto', 'manual'] 默认 None
    shrinkage_factor: float [0.0, 1.0] 默认 0.5
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- liblinear_svc
    C: float [0.03125, 32768.0] (log) 默认 1
    dual: one of ['False', 'True'] 默认 False
    fit_intercept: one of ['True', 'False'] 默认 True
    intercept_scaling: fixed 1
    loss: one of ['hinge', 'squared_hinge'] 默认 squared_hinge
    multi_class: fixed ovr
    penalty: one of ['l1', 'l2'] 默认 l2
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- libsvm_svc
    C: float [0.0078125, 32768.0] (log) 默认 1
    coef0: float [-1.0, 100.0] 默认 0
    degree: int [2, 5] 默认 3
    gamma: float [1e-06, 1024.0] (log) 默认 0.1
    kernel: one of ['rbf', 'poly', 'sigmoid', 'linear'] 默认 rbf
    max_iter: int [1000, 10000] 默认 2000
    shrinking: one of ['True', 'False'] 默认 True
    tol: float [1e-05, 0.1] (log) 默认 0.001
- lightgbm
    colsample_bytree: float [0.3, 1.0] 默认 1
    extra_trees: one of ['True', 'False'] 默认 False
    learning_rate: float [0.001, 1.0] (log) 默认 0.1
    max_depth: int [-1, 15] 默认 -1
    min_child_samples: int [1, 200] 默认 20
    n_estimators: int [10, 2000] 默认 100
    num_leaves: int [2, 255] 默认 31
    reg_alpha: float [0.0, 1.0] 默认 1e-08
    reg_lambda: float [0.0, 1.0] 默认 1
    subsample: float [0.5, 1.0] 默认 1
    subsample_freq: fixed 1
- linear_model
    C: float [0.03125, 32768.0] (log) 默认 1
    fit_intercept: one of ['True', 'False'] 默认 True
    l1_ratio: float [1e-09, 1.0] (log) 默认 0.15
    max_iter: int [100, 10000] 默认 1000
    penalty: one of ['l1', 'l2', 'elasticnet'] 默认 l2
    solver: one of ['lbfgs', 'sag', 'saga', 'newton-cg', 'newton-cholesky'] 默认 lbfgs
- mlp
    activation: one of ['tanh', 'relu'] 默认 relu
    alpha: float [1e-08, 1.0] (log) 默认 0.0001
    batch_size: int [4, 1024] 默认 200
    beta_1: fixed 0.9
    beta_2: fixed 0.999
    early_stopping: one of ['valid', 'train'] 默认 valid
    epsilon: fixed 1e-08
    hidden_layer_depth: int [1, 5] 默认 1
    learning_rate_init: float [1e-06, 1.0] (log) 默认 0.001
    max_iter: int [1, 1000] 默认 200
    n_iter_no_change: fixed 32
    num_nodes_per_layer: int [8, 1024] 默认 32
    shuffle: fixed True
    solver: fixed adam
    tol: fixed 0.0001
    validation_fraction: fixed 0.1
- multinomial_nb
    alpha: float [0.0, 100.0] 默认 1
    fit_prior: one of ['True', 'False'] 默认 True
- passive_aggressive
    C: float [1e-06, 1000.0] (log) 默认 1
    average: one of ['False', 'True'] 默认 False
    fit_intercept: one of ['True', 'False'] 默认 True
    loss: one of ['hinge', 'squared_hinge'] 默认 hinge
    max_iter: int [100, 10000] 默认 1000
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- qda
    reg_param: float [0.0, 1.0] 默认 0
    tol: float [1e-06, 0.1] (log) 默认 0.0001
- random_forest
    bootstrap: one of ['True', 'False'] 默认 True
    criterion: one of ['gini', 'entropy', 'log_loss'] 默认 gini
    max_depth: int [1, 50] 默认 10
    max_features: float [1e-06, 1.0] 默认 0.5
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 128] 默认 2
    min_weight_fraction_leaf: fixed 0
    n_estimators: int [10, 2000] 默认 100
- ridge
    alpha: float [0.01, 100.0] (log) 默认 1
    fit_intercept: one of ['True', 'False'] 默认 True
    solver: one of ['auto', 'svd', 'cholesky', 'lsqr', 'sag', 'saga'] 默认 auto
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- sgd
    alpha: float [1e-07, 1.0] (log) 默认 0.0001
    average: one of ['False', 'True'] 默认 False
    eta0: float [1e-07, 1.0] (log) 默认 0.01
    fit_intercept: fixed True
    l1_ratio: float [1e-09, 1.0] (log) 默认 0.15
    learning_rate: one of ['optimal', 'invscaling', 'constant', 'adaptive'] 默认 invscaling
    loss: one of ['hinge', 'log_loss', 'modified_huber', 'squared_hinge', 'perceptron'] 默认 log_loss
    penalty: one of ['l1', 'l2', 'elasticnet'] 默认 l2
    power_t: float [1e-05, 1.0] 默认 0.5
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- xgboost
    colsample_bytree: float [0.1, 1.0] 默认 1
    gamma: float [0.0, 50.0] 默认 0
    learning_rate: float [1e-05, 100.0] (log) 默认 0.1
    max_depth: int [1, 50] 默认 6
    min_child_weight: float [0.0, 100.0] 默认 1
    n_estimators: int [10, 2000] 默认 100
    reg_alpha: float [0.0, 100.0] 默认 0
    reg_lambda: float [0.0, 1024.0] 默认 1
    subsample: float [0.0, 1.0] 默认 1

未写出的参数取默认值。写一个不属于该族的参数，整条提议会被作废。
不要写以 _mode 结尾的开关，它们由系统自动设置。

保持在搜索空间内：
1. 只使用上面列出的模型、参数和取值；
2. hyperparameters 里的参数名不带模型前缀（写 max_depth，不要写 xgboost__max_depth）；
3. 只给当前激活的参数；
4. 省略的激活参数使用默认值；
5. 遵守所有条件和禁止组合。

二、训练集概况

这是一个高等教育领域的表格分类任务：根据学生入学时的人口统计学信息、社会经济背景和首学期学业记录，预测其最终学业结局（退学、在读、毕业）。数据为 UCI students-dropout，全量 4424 条；本次仅使用训练分区 2654 条（全量按 60/20/20 切分）。共 36 个特征，均已数值化，缺失率 0.00；目标 3 类，最大类占比 0.4992、少数类占比 0.1794，类别分布不均衡；数据不稀疏。

三、已评估的配置

共 85 条 = 队列 50 条 + 前 7 轮 35 条。下面按 loss 从低到高给出最好的 10 条（第一条即当前最优），另给最近的 10 条。
最好的 10 条：
- T60 | extra_trees | loss=0.21130 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 500}
- T62 | extra_trees | loss=0.21130 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.55, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 1000}
- T57 | extra_trees | loss=0.21243 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 150}
- T67 | extra_trees | loss=0.21356 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 2, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 500}
- T35 | extra_trees | loss=0.21469 | {"criterion": "entropy", "max_features": null, "min_impurity_decrease": 0.0, "n_estimators": 50, "random_state": 324089}
- T36 | extra_trees | loss=0.21469 | {"criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "n_estimators": 500, "random_state": 324089}
- T75 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 700}
- T82 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 4, "min_weight_fraction_leaf": 0.0, "n_estimators": 800}
- T29 | extra_trees | loss=0.21695 | {"bootstrap": false, "criterion": "entropy", "imputation": "mean", "max_features": 0.9131877270266852, "min_impurity_decrease": 0.0, "min_samples_leaf": 7.0, "min_samples_split": 16.0, "min_weight_fraction_leaf": 0.0, "rescaling": "quantile_transformer", "rescaling_quantile_transformer_n_quantiles": 275.0, "rescaling_quantile_transformer_output_distribution": "normal"}
- T50 | extra_trees | loss=0.21695 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 400}

最近的 10 条：
- T75 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 700}
- T76 | xgboost | loss=0.22825 | {"colsample_bytree": 0.5, "gamma": 0.2, "learning_rate": 0.02, "max_depth": 5, "min_child_weight": 5.0, "n_estimators": 1500, "reg_alpha": 0.5, "reg_lambda": 10.0, "subsample": 0.7}
- T77 | extra_trees | loss=0.23277 | {"bootstrap": "False", "criterion": "entropy", "max_depth": 10, "max_features": 0.6, "max_leaf_nodes": 63, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 500}
- T78 | gradient_boosting | loss=0.22938 | {"criterion": "friedman_mse", "learning_rate": 0.03, "loss": "log_loss", "max_depth": 4, "max_features": 0.7, "max_leaf_nodes": 31, "min_impurity_decrease": 0.0, "min_samples_leaf": 8, "min_samples_split": 4, "n_estimators": 1000, "n_iter_no_change": 25, "subsample": 0.85, "validation_fraction": 0.1}
- T79 | lda | loss=0.50057 | {"shrinkage": "manual", "shrinkage_factor": 0.2, "tol": 1e-05}
- T80 | extra_trees | loss=0.21921 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.7, "min_impurity_decrease": 0.0, "min_samples_leaf": 2, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 600}
- T81 | hist_gradient_boosting | loss=0.23955 | {"early_stopping": "True", "l2_regularization": 0.5, "learning_rate": 0.05, "loss": "log_loss", "max_bins": 255, "max_depth": 8, "max_iter": 800, "max_leaf_nodes": 31, "min_samples_leaf": 15, "n_iter_no_change": 30, "validation_fraction": 0.15}
- T82 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 4, "min_weight_fraction_leaf": 0.0, "n_estimators": 800}
- T83 | xgboost | loss=0.22373 | {"colsample_bytree": 0.65, "gamma": 0.05, "learning_rate": 0.015, "max_depth": 4, "min_child_weight": 2.0, "n_estimators": 1800, "reg_alpha": 0.2, "reg_lambda": 4.0, "subsample": 0.85}
- T84 | liblinear_svc | loss=0.23503 | {"C": 0.25, "dual": "False", "fit_intercept": "True", "intercept_scaling": 1, "loss": "squared_hinge", "multi_class": "ovr", "penalty": "l1", "tol": 0.001}

四、各算法族已评估情况

本表为本数据集实测；按收缩后的可信度排序，不是按最好分。
- 族 | 已评估 n | 成功 n | 最好损失 | 中位损失 | 最近 3 条
- extra_trees | 20 | 20 | 0.2113 | 0.21808 | 0.23277, 0.21921, 0.21469
- xgboost | 11 | 11 | 0.21921 | 0.22486 | 0.22938, 0.22825, 0.22373
- gradient_boosting | 3 | 3 | 0.22147 | 0.22938 | 0.22938, 0.22147, 0.22938
- lightgbm | 9 | 9 | 0.22599 | 0.22938 | 0.24181, 0.23051, 0.22599
- catboost | 18 | 18 | 0.22712 | 0.24068 | 0.24068, 0.25537, 0.26215
- hist_gradient_boosting | 3 | 3 | 0.22599 | 0.23051 | 0.23051, 0.22599, 0.23955
- adaboost | 2 | 2 | 0.22712 | 0.22938 | 0.22712, 0.23164
- random_forest | 3 | 3 | 0.22938 | 0.23503 | 0.23503, 0.23503, 0.22938
- lda | 2 | 2 | 0.23503 | 0.3678 | 0.23503, 0.50057
- liblinear_svc | 2 | 2 | 0.23503 | 0.23559 | 0.23616, 0.23503
- sgd | 1 | 1 | 0.24633 | 0.24633 | 0.24633
- mlp | 2 | 2 | 0.2565 | 0.27119 | 0.28588, 0.2565
- （未评估）bernoulli_nb, multinomial_nb, passive_aggressive, ridge

五、共性知识（跨数据集规则；正 = 变好）

【解读说明】
- 每条规则描述：某算法族的某个参数从一个区间迁移到另一个区间时，配置质量的变化方向。
- Δz 为正表示迁移到右侧区间更优；为负表示变差。数值为块内标准差单位下的平均变化幅度。
- 支撑表示验证该规则的数据集数量；一致表示同号比例。两者越高，可信度越高。
- 标有 [仅分类] / [仅回归] 的规则只适用于对应任务；未标注者分类与回归均可用。
- 该方向来自 330 个数据集的平均统计，不必然适用于当前数据集；与历史冲突时以历史为准。

以下为全部 51 条规则，按算法族分组。

adaboost
  learning_rate              [0.3981,2.512) → [2.512,15.85)        Δz=-3.734  支撑=9    一致=0.78
  learning_rate               [2.512,15.85) → [15.85,100]          Δz=+1.896  支撑=7    一致=0.86

bernoulli_nb
  alpha                              [0,20) → [20,40)             Δz=-0.110  支撑=32   一致=0.72  [仅分类]
  binarize                          [0,0.2) → [0.2,0.4)           Δz=+0.137  支撑=34   一致=0.76  [仅分类]
  binarize                        [0.6,0.8) → [0.8,1]             Δz=-0.192  支撑=29   一致=0.76  [仅分类]

catboost
  l2_leaf_reg               [0.0631,0.3981) → [0.3981,2.512)      Δz=+1.288  支撑=35   一致=0.80
  l2_leaf_reg                 [2.512,15.85) → [15.85,100]         Δz=-1.362  支撑=28   一致=0.89
  learning_rate            [0.001,0.003981) → [0.003981,0.01585)   Δz=+1.916  支撑=18   一致=0.78
  learning_rate             [0.0631,0.2512) → [0.2512,1]          Δz=-1.502  支撑=47   一致=0.81

decision_tree
  max_features                     sqrt → None                    Δz=+0.178  支撑=47   一致=0.70
  min_impurity_decrease           [0,0.1) → [0.1,0.2)             Δz=-0.418  支撑=26   一致=0.81

extra_trees
  max_features                    [0.4,0.6) → [0.6,0.8)           Δz=+0.123  支撑=247  一致=0.71
  min_impurity_decrease           [0,0.1) → [0.1,0.2)             Δz=-0.275  支撑=32   一致=0.88
  min_samples_leaf                   [3,8) → [8,24)              Δz=-0.409  支撑=132  一致=0.78
  min_samples_leaf                  [8,24) → [24,69)             Δz=-0.390  支撑=76   一致=0.80
  min_samples_leaf                 [24,69) → [69,200]            Δz=-0.381  支撑=55   一致=0.89
  n_estimators                     [10,29) → [29,83)             Δz=+0.133  支撑=101  一致=0.79

gradient_boosting
  learning_rate            [1e-05,0.0002512) → [0.0002512,0.00631) Δz=+0.362  支撑=6    一致=0.83
  learning_rate              [0.1585,3.981) → [3.981,100]         Δz=-1.131  支撑=36   一致=0.81
  loss                       squared_error → absolute_error       Δz=-0.110  支撑=10   一致=0.80  [仅回归]
  n_estimators                     [10,29) → [29,83)             Δz=+0.224  支撑=94   一致=0.85
  n_iter_no_change                 [16,40) → [40,100]            Δz=+0.110  支撑=7    一致=0.71

k_nearest_neighbors
  n_neighbors                      [16,40) → [40,100]            Δz=-0.165  支撑=66   一致=0.71
  weights                       uniform → distance               Δz=+0.105  支撑=120  一致=0.71

libsvm_svc
  kernel                          rbf → sigmoid                  Δz=-0.198  支撑=51   一致=0.75

lightgbm
  learning_rate              [0.001,0.003981) → [0.003981,0.01585) Δz=+1.610  支撑=14   一致=0.79
  learning_rate               [0.0631,0.2512) → [0.2512,1]        Δz=-1.643  支撑=21   一致=0.86
  min_child_samples                [24,69) → [69,200]            Δz=-2.007  支撑=41   一致=0.95
  num_leaves                        [5,14) → [14,37)             Δz=+1.595  支撑=8    一致=0.88

mlp
  learning_rate_init     [1e-06,1.585e-05) → [1.585e-05,0.0002512) Δz=+0.144 支撑=22   一致=0.82
  learning_rate_init      [0.003981,0.0631) → [0.0631,1]          Δz=-0.126  支撑=23   一致=0.78
  max_iter                            [1,4) → [4,16)             Δz=+0.351  支撑=6    一致=1.00
  max_iter                           [4,16) → [16,63)            Δz=+0.259  支撑=7    一致=1.00
  max_iter                          [16,63) → [63,251)           Δz=+0.166  支撑=8    一致=1.00

random_forest
  criterion                  squared_error → absolute_error       Δz=-0.132  支撑=14   一致=0.93
  max_depth                          [2,5) → [5,10)              Δz=+0.461  支撑=6    一致=1.00
  max_depth                         [5,10) → [10,23)             Δz=+0.382  支撑=21   一致=0.95
  min_impurity_decrease           [0,0.1) → [0.1,0.2)             Δz=-0.681  支撑=42   一致=0.88
  min_samples_leaf                   [3,8) → [8,24)              Δz=-0.361  支撑=162  一致=0.81
  min_samples_leaf                  [8,24) → [24,69)             Δz=-0.275  支撑=98   一致=0.70
  min_samples_split                [11,24) → [24,56)             Δz=-0.268  支撑=29   一致=1.00
  min_samples_split                [24,56) → [56,128]            Δz=-0.297  支撑=28   一致=0.89
  n_estimators                     [10,29) → [29,83)             Δz=+0.156  支撑=120  一致=0.88

xgboost
  learning_rate            [1e-05,0.0002512) → [0.0002512,0.00631) Δz=+0.230  支撑=5    一致=1.00
  learning_rate              [0.1585,3.981) → [3.981,100]         Δz=-0.994  支撑=45   一致=0.87
  max_depth                          [1,2) → [2,5)               Δz=+0.194  支撑=110  一致=0.75
  n_estimators                     [10,29) → [29,83)             Δz=+0.143  支撑=107  一致=0.78
  n_estimators                   [240,693) → [693,2000]          Δz=+0.155  支撑=21   一致=0.86
  reg_lambda                   [0,204.8) → [204.8,409.6)         Δz=-0.533  支撑=24   一致=1.00
  subsample                        [0,0.2) → [0.2,0.4)           Δz=+0.163  支撑=93   一致=0.78
  subsample                      [0.2,0.4) → [0.4,0.6)           Δz=+0.111  支撑=110  一致=0.72

六、个性知识（相似数据集上的单参数实测；gain 正 = 变好）

【解读说明】
- 每条地形由若干相似数据集上同一算法族的块聚合而成，只描述该族参数空间中已实测的单参数方向。
- "本族参考配置"是本轮窗口内该族最优的已评估配置；地形不会用其他节点替代它的位置。
- 每条方向只改一个参数、移动一档；gain 为正表示该方向更好，为负表示更差。
- 排名表示本族参考配置所在节点在该族已测节点中的质量名次；记录数表示该节点的样本量。
- 单参数方向只说明"只动这一个参数"的效果；两个参数同时移动可能给出不同结果。
- 样本稀少区域（记录数 ≤2）只作探索提示，不能作为主要依据。
- 只有被该块覆盖的参数才有证据；未被覆盖的参数不要据此推断。

[族级地形 1] lightgbm（来源 2 个数据集 / 2 个块 / 425 条记录）
本族参考配置（本轮窗口内该族最优）：learning_rate=0.075（区间 [0.0631,0.2512)），num_leaves=18（区间 [14,37)），
          colsample_bytree=0.90（区间 [0.86,1]），min_child_samples=42（区间 [24,69)）
  该位置在相似数据集中共 2 条记录，没有可用的单参数实测方向；
  不存在只差一个参数、且只差一档的已测邻居，其余有边节点与它相差至少 2 个参数，参考价值不足。
  结论：该族暂无可用方向，不要据此调整 lightgbm；若要继续用它，请做组合式改动，不要做单参数微调。
样本稀少区域（记录数 ≤2，仅探索用）：
  colsample_bytree∈[0.72,0.86), learning_rate∈[0.003981,0.01585), min_child_samples∈[8,24), num_leaves∈[14,37)   2 条记录
  colsample_bytree∈[0.30,0.44), learning_rate∈[0.003981,0.01585), min_child_samples∈[24,69), num_leaves∈[14,37)   2 条记录

[族级地形 2] catboost（来源 2 个数据集 / 2 个块 / 400 条记录）
本族参考配置（本轮窗口内该族最优）：learning_rate=0.069（区间 [0.0631,0.2512)），l2_leaf_reg=2.15（区间 [0.3981,2.512)）
  depth / border_count / iterations 在该块内固定，不参与地形估计。
  该位置共 18 条记录；在本族 6 个已测节点中排名第 2。
  聚合排名第 1 的节点：learning_rate∈[0.01585,0.0631)、l2_leaf_reg∈[2.512,15.85)。
相似数据集上的单参数实测：
  learning_rate 0.069 → 降到 [0.01585,0.0631)   gain=-0.061   更差
  l2_leaf_reg   2.15  → 升到 [2.512,15.85)       gain=-0.031   更差
结论：两个方向单独看都更差。同时改两档（learning_rate 降档 + l2_leaf_reg 升档）在聚合后排名第 1，
      但两个来源数据集的排序相反（satimage 支持该组合，pendigits 不支持），该交互不够稳定，
      只宜作为一次尝试，不要当作确定结论。
样本稀少区域：无。

[族级地形 3] extra_trees（来源 1 个数据集 / 1 个块 / 56 条记录；single_block=true）
本族参考配置（本轮窗口内该族最优）：n_estimators=50（区间 [29,83)）
  min_impurity_decrease、min_samples_leaf、min_samples_split 在该块内固定，不参与地形估计。
  该位置共 14 条记录；在本族 4 个已测节点中排名第 1。
相似数据集上的单参数实测：
  n_estimators 50 → 降到 [10,29)     gain=-1.106   明显更差
  n_estimators 50 → 升到 [83,240)    gain=-0.032   略差
结论：n_estimators≈50 是该块内的峰值，方向明确；但该块只覆盖这一个参数，其余参数没有证据。
依赖：min_impurity_decrease、min_samples_leaf、min_samples_split 三者间存在 confirmed 交互；
      但本块未覆盖这三个参数，不据此给出方向。

七、输出要求

示例（仅示范格式，数值不参与推荐）：
{
  "analysis": "共性提示树越多越好；个性显示当前深度已接近峰，先加树、不动深度。",
  "configs": [
    {"model": "xgboost",
     "hyperparameters": {"n_estimators": 900, "learning_rate": 0.05, "max_depth": 6},
     "why": "共性：树越多越好；个性：深度已接近峰",
     "source": "共性"}
  ]
}

之前推荐过的模型：adaboost, catboost, decision_tree, extra_trees, gaussian_nb, gradient_boosting, hist_gradient_boosting, k_nearest_neighbors, lda, liblinear_svc, libsvm_svc, lightgbm, linear_model, mlp, qda, random_forest, sgd, xgboost
如果还有没试过的模型族，可以考虑。

只返回 JSON：
{
  "analysis": "本轮基于什么参考信息、打算验证什么（≤120 字）",
  "configs": [
    {"model": "模型名",
     "hyperparameters": {"参数名": 取值},
     "why": "≤40 字",
     "source": "历史|共性|个性|探索"}
  ]
}
```

---

## 4. 算法主循环

```python
queue = cash_crs.top_configs(dataset, k=50)          # 队列 S
evals = [evaluate(c) for c in queue]                 # 历史 H
best_cfg = argmin(evals, key=selection_key)          # 当前最优 c*

for r in range(1, 11):
    subset = queue_window(queue, r, size=10, step=5)     # 本轮队列子集
    terrains = summarize_terrain(subset, evals, max_families=3)  # 锚点=子集内各族最优
    prompt = build_prompt(task, dataset, evals, best_cfg, RULES_51, terrains, r)

    cfgs = validate(llm(SYSTEM, prompt))
    if invalid:                                          # 修复一次
        cfgs += validate(llm(SYSTEM, repair_prompt(invalid)))
    while len(cfgs) < 5:                                 # 随机补位，不终止
        cfgs.append(random_valid_config())

    for c in cfgs[:5]:
        if config_id(c) in seen:                         # 配置去重
            continue
        evals.append(evaluate(c))                        # 预算 −1
    best_cfg = argmin(evals, key=selection_key)          # 更新当前最优

refit_and_test(best_cfg)
```

无效配置不消耗预算；仅实际执行评估的配置计入 100 次预算。

---

## 5. 最终选择

在 val 上按选择准则 $J$ 取最优配置：

$$
J(c)=
\begin{cases}
(1-\mathrm{Accuracy}(c),\ \mathrm{LogLoss}(c)), & \text{分类} \\
(\mathrm{MSE}(c),\ \mathrm{MAE}(c)), & \text{回归}
\end{cases}
$$

按字典序比较，第一项相同则比较第二项。选定后在 train+val 上重新拟合，test 仅评估一次，不设晋级门。

---

## 6. 实验设计

- 主实验：35 个数据集 × 3 个随机种子，预算 100，数据切分与现有九种方法一致。
- 消融：A = 无知识；B = +共性知识；C = +共性知识+个性知识。仅改变知识输入，主循环完全相同。
- 记录项：每轮 prompt 与 response、`source` 分布、无效与补位次数。