# 第二阶段求解 CASH 问题优化设计方案 V8：KAMG-CASH

> **V8 版本说明（相对 V7）**
>
> 本版根据评审意见对知识注入层做了五项修改：
>
> 1. **规则按当前搜索状态注入**：共性规则不再整表出现，而是先按任务过滤（分类 50 条 / 回归 48 条），再按竞争族与当前参数区间筛选；当前值落在两条规则之间时保留两侧规则并读作局部曲线；每轮渲染上限默认 18 条。
> 2. **逐规则任务证据**：回放本任务历史，把证据分为 A 档（相对同族 incumbent 恰好只改该参数、且跨过规则的两个桶）与 B 档（多参数同改）；默认 `annotate`，只有显式 `filter` 才移除 A 档冲突规则，避免一次多参数混淆的反例误删规则。
> 3. **地形族槽位与参考点**：族槽位按竞争力分配并保留 1 个探索槽；参考点改为“全历史最优且可覆盖 → 最佳可覆盖 → 一参数一档邻居 → 让槽”的降级链；没有可用方向的族不再占槽。窗口只决定强调哪些源数据块。
> 4. **地形块加权**：数据集内节点/边权重按记录数（设上限 `record_cap`）归一化，数据集间按源数据集相似度加权；报告 `datasets`、`records (scan density)` 与 `effective_datasets`，避免一张密网格吞掉整族地形。
> 5. **符号口径**：规则层 $\Delta z=z_{\text{right}}-z_{\text{left}}$，地形边 $\Delta z=z_{\text{src}}-z_{\text{dst}}$，展示值 $\text{gain}=-\Delta z$；$z$ 越大越好（$cq$ 高值更优）。规则表 `direction` 字段只是桶类型，排序与展示一律用 `effect_z`。
>
> 实现见 `Methods/_shared/baselines/hpo/KAMG-CASH-v8.py`、`Methods/_shared/baselines/hpo/KAMG-CASH-v8/` 与 `Config/methods/kamg_cash_v8.yaml`。V7 文档与代码保留不变，作为对照与回退；`second_stage.compat_v7=true` 可把 V8 的新增选择逻辑全部关掉（规则/族/锚点/权重回到 V7 口径），用于消融；若需逐位复现 V7 提示词，请直接使用 KAMG-CASH（V7）方法。**本版尚未运行新实验**；第四节的结果是 V7 基线，用于对照，不是 V8 结果。

# 一、研究背景、问题分析与研究目的

## 1. 研究背景

CASH（Combined Algorithm Selection and Hyperparameter optimization）要求在给定数据集与有限评估预算下，同时决定使用哪一类算法以及该算法使用什么超参数配置。算法与超参数的联合空间远大于单一算法的超参数空间，直接把全部候选交给通用优化器搜索的代价很高。围绕这一困难，已有工作形成了三种不同的组织方式。

其一，**先缩小算法范围，再优化超参数**。Auto-Model 与 Auto-CASH 先在历史任务上训练元学习器、为新任务推荐算法，再把超参数优化限制在被推荐的算法内；Auto-TSF 同样以元学习器完成算法选择，随后用异步并行 HPO 优化所选算法的超参数。这一路线把 CASH 拆成"算法选择 + 超参数优化"两个先后阶段，是本文最直接参照的框架。

其二，**在算法与超参数的联合空间上直接搜索**。以贝叶斯优化或进化算法在联合空间内迭代采样，不在结构上显式区分两个阶段；其代价是联合空间维度高、冷启动慢。

其三，**用 LLM 一次生成完整配置**。LLM-CASH 与 AutoMHS-GPT 主张取消迭代搜索，由模型直接输出"算法 + 超参数"；其代价是提议只依赖模型先验，不利用本任务的实测反馈。

本文沿用第一条路线的两阶段结构，但两个阶段的内容与上述工作不同：第一阶段不是一次性锁定算法，而是从历史配置中检索出一批完整配置作为起点；第二阶段不是对单一算法做 HPO，而是在这批起点附近做知识引导的邻域生成。

本研究的第一阶段已经完成。CASH-CRS 以 35 维元特征在 6 个相似度视图上加权融合，从知识库的 344 个数据集中为新任务检索出 top-50 推荐队列，每个条目同时携带完整配置与可复核的来源字段（源数据集、相似度、配置质量分、组内排名、`queue_index`）。在 30 个基准数据集（14 分类、16 回归）× 3 个随机种子上，CASH-CRS 以 50 次评估预算即达到与 100 次预算基线相当的水平：分类均值 0.8799（RS 0.8789、BO 0.8789、AMG 0.8787、LLM-CASH 0.8794），回归均值 0.7596（RS 0.7288、BO 0.7348、AMG 0.7618、LLM-CASH 0.7566）；AC 仅支持分类，均值为 0.8683。

这一结果同时给出了两个判断。<span style="color: rgb(216, 57, 49);"><u>第一，检索本身已经不是瓶颈。</u></span>对 20 个严格败场的归因显示，获胜算法族 20/20 已经出现在推荐队列中，最终选中的配置 20/20 就是队列在验证集上的最优——继续放大召回、继续微调相似度权重，能带来的改进已被这个上界封住。<span style="color: rgb(216, 57, 49);"><u>第二，队列评估完之后，搜索就停止了。</u></span>队列是一次性产物，50 条配置按检索分数排序后被逐一评估，评估结果只用于"选出最好的一条"，没有用于"决定下一次试什么"。第二阶段要接管的，正是这之后的部分。

还有三项资源尚未被利用：LLM 具备生成新配置的能力（AMG 与 LLM-CASH 的实验已证明）；知识库中 371 万条配置所蕴含的参数效应从未被显式提取，第一阶段只把历史分数用于排序；队列评估产生的实测反馈没有回流到方向选择。本方案即围绕这三项资源展开。

## 2. 问题分析

CASH 的第二阶段要回答的问题是：<u>在评估预算剩余、且目标数据集与知识库没有任何重叠的条件下，如何让 LLM 依据历史经验而不是通用先验来决定下一次评估什么</u>。该问题具体表现为三个方面。

**第一、队列评估结束后，搜索没有"下一步"。** CASH-CRS 的队列由检索分数排序，而不是由实测排序；50 条评估完成后，当前最优配置即终点，既没有"在同一族内往前推一档"的机制，也没有"换一个族重开"的机制。更关键的是，这 50 条实测结果没有被当作下一轮决策的输入——它们只参与了最终选择，没有参与方向选择。这使得第二阶段即便还有预算，也只能退回随机搜索或面向全空间的贝叶斯优化，前者不利用队列，后者与队列表征不匹配。

**第二、知识库里的经验没有被提取成可注入的形式。** 知识库能回答"某算法族的某参数，在什么条件下往哪个方向调整更好"，但这些结论有三个固有缺陷：尺度不可比（不同数据集的配置质量分量纲不同）、方向未必一致（同一参数在不同数据集上可能反向）、强弱差异巨大（效应量可以相差一个数量级）。若把原始统计直接写进提示词，LLM 无法区分"支撑数据集数为 162、一致率 0.81"与"支撑数据集数为 5、一致率 0.60"的差别，弱证据会与强证据等权进入决策。因此知识必须先经过数据集内标准化、跨数据集汇总、按证据强度分级三步，转成带方向、效应量、支持数据集数与一致率的结构化规则。

**第三、LLM 的提议缺少任务内的实测参照。** AMG 与 LLM-CASH 的提示词包含任务描述、搜索空间与通用经验，但不包含当前搜索状态的局部结构：哪些配置已经评估、当前最优位于哪个参数区间、与其相差一个参数档位的邻居在相似数据集上的实测效应是多少。缺少这些参照，模型只能依据预训练分布提出"通常表现不错"的配置，而无法估计"从当前配置出发、沿某个参数方向移动一档的期望收益"。第二阶段的决策恰恰是局部的：在已评估配置集合附近选择下一批采样点，方向的正确性与步长的大小直接决定收益。若把该决策写成条件于已评估邻域 $\mathcal{N}(c)$ 的方向选择，模型需要近似的是 $p(\Delta \mid \mathcal{N}(c))$，而现有方法提供的是与任务无关的先验 $p(\Delta)$。

对应地，解决思路分三步，与后文技术路线一一对应。

第一，把跨数据集规律压成**共性知识**：按"数据集内估计参数区间效应、再跨数据集汇总"的口径统计参数规则，按支持数、一致率、效应量三阈值判成 confirmed / tentative / no_rule / conflicted，只把高置信、无条件的那一部分送进提示词，使每一条方向都可追溯、可消融。

第二，把相似数据集上的实测邻域挂到**当前配置**上，形成**个性知识**：以本轮队列子集涉及的（算法族，源数据集）块为素材，按族聚合出族级地形。V8 的参考点按“全历史最优且地形可覆盖 → 最佳可覆盖 → 一参数一档邻居 → 让槽”取，不再由窗口决定；只给“当前值 → 相邻一档”的单参数方向，并显式标注数据集数、有效数据集数、扫描密度、族内排名与样本稀少区域。

第三，用 LLM 在"历史 + 两类知识"上做**每轮 5 条的邻域决策**，实测后回写历史，形成"生成—实测—更新"的闭环；预算按 10 轮 × 5 条分配，使知识—反馈循环至少有 10 次。

## 3. 设计目的

本方案的目的是在 CASH-CRS 推荐队列的基础上，用 <span style="color: rgb(216, 57, 49);"><u>LLM 依据可计算、可查询、可追查的两类知识对象与当前任务的实测反馈</u></span>，完成有限预算内的算法选择与超参数继续优化，最终输出经真实评估验证的<span style="color: rgb(216, 57, 49);">**算法参数配置**</span>。

验证方式围绕三个可检验的子目标展开。

**第一，第二阶段是否产生增量。** 判断标准是：在同一数据划分、同一推荐队列、同一前 50 次评估的条件下，追加 50 次知识引导评估后，验证指标是否优于纯队列的终点。由于 CASH-CRS 在 50 次预算下的运行与 KAMG-CASH 的前 50 次评估完全同构，"KAMG-CASH vs CASH-CRS"即构成第二阶段的有效性消融。

**第二，增量是否具有竞争力。** 判断标准是：在相同数据集上与 RS、BO、AC、AMG、LLM-CASH 比较平均名次与配对显著性，而不是只与自己的上一阶段比较。

**第三，决策是否可审计。** 每个候选必须标注依据来源（历史 / 共性 / 个性 / 探索），据此可以统计知识参与度、无效条目比例与补位比例，回答"这一轮的 5 条到底有多少来自知识"。

---

# 二、研究方案

## 1. 总体思路

本研究提出的方法为 KAMG-CASH（Knowledge-Augmented Meta-learned Guided CASH，知识增强的元学习引导 CASH）。一句话概括：**以 CASH-CRS 的 50 条推荐队列为热启动，用共性知识（common knowledge，即 KT 规则表，KT = Knowledge Table）与个性知识（local knowledge，即 KTG 族级地形，KTG = Knowledge-Terrain Guided）装配每轮提示词，由 LLM 每轮生成 5 条配置并实测，10 轮共 50 次，最终按选择准则在验证集选优。**

总预算 $B$ 分为两段，切分依据是两段承担的任务不同。前一段解决"广度"：队列覆盖了检索得到的高相似度配置，算法族的分布由检索给出，无需 LLM 参与。后一段解决"方向"：此时已有队列的实测结果，搜索问题从"在未知空间采样"变为"在已知点附近选择下一批采样位置"，需要判断往哪个方向、走多远，而这正是 LLM 在给定证据时擅长的部分。因此后一段不采用随机采样或高斯过程，而采用知识引导的生成。

方法由六个步骤组成，其执行顺序如下图所示。

<img src="https://uniplore.feishu.cn/space/api/box/stream/download/asynccode/?code=MzlhNWU2ZDVlZDY3M2M5NTI4MzAwN2NiNTVjOWEyN2NfYVoxaEdiaWZSamhVNktId0N5ZUlvV0VWSlNtSFRpdWZfVG9rZW46U2JMa2JOUDFwb1pvMDF4YzJmNmMyeWJobjRkXzE3OTY2NDMyMzY6MTc5NjY0NjgzNl9WNA&amp;add_watermark=true&amp;scene_type=CCM" width="942" />*图：KAMG-CASH 总技术路线图。左栏为两个阶段的预算归属：第一阶段 50 次为队列热启动，第二阶段 10×5 次为知识引导生成。三个知识库均为离线知识库，与目标任务无关，只构建一次；*

## 2. 具体技术路线

### **步骤一：起点检索与队列热启动（第 0–50 次评估）**

本步骤把第一阶段的推荐队列变成后续迭代可以直接使用的**搜索起点**与**初始状态**。具体做四件事。

第一，计算元特征。在训练分区上计算 35 维元特征，6 个视图分别计算与知识库数据集的相似度，加权得到推荐分数，取前 50 个配置构成队列 $S$。

第二，按队列顺序评估。对 $S$ 中的每个配置执行 $E(c)$：在 train 上训练，在 val 上按选择准则打分。配置标识相同的条目只保留首次出现者，不重复训练。

第三，建立搜索状态。保留完整历史 $H$（50 个配置及其 val 指标、源数据集、耗时、失败标记），按 $J$ 排序得到当前最优 $c^\ast$，并统计每个算法族的已评估条数、最好指标与中位指标。

第四，固定口径。数据划分为 60/20/20，`split_seed = seed + fold`，与全部基线共享；test 只在最终配置上评估一次。

<span style="color: rgb(216, 57, 49);"><u>这一步的设计要件不是"召回更多"，而是"可配对"。</u></span>本步骤使用的检索、队列、配置、评估顺序与预算（50），与 CASH-CRS 方法本身的运行完全相同。因此"CASH-CRS 在 50 次预算下的结果"就是 KAMG-CASH 的阶段一中点，两者的差值只可能来自后 50 次评估——这是第四节消融实验成立的前提，也是本方案在实验设计上最需要守住的一条口径。

### **步骤二：构建知识层（离线，与目标任务无关）**

知识层由两类知识构成，它们回答的问题不同：共性知识（common knowledge）回答"这个参数在跨数据集的意义上该往哪调"，个性知识（local knowledge）回答"以本族当前配置为起点，把某一个参数移动一档，在相似数据集上实测效果如何"。前者覆盖广而粗，后者精确而窄。

#### （一）共性知识：KT 参数规则表（common knowledge: KT parameter rule table）

规则表（KT，Knowledge Table）回答的是：<span style="color: rgb(229, 87, 87);"><u>某个算法的某个参数，在什么条件下应当往哪个方向调整。</u></span>构建分三步。

**第一步，数据集内估计参数效应。** 对每个（数据集，族，参数），按知识库实际使用的扫描档位把参数切成 3–5 个区间（边界取自扫描值本身，不做等距切分，保证每个区间都有实测配置），在同一数据集、同一指标、同一族内把配置质量得分标准化为 $z=(cq-\mu)/\sigma$，再按区间取 $z$ 均值，得到该数据集上的"参数区间—得分"曲线。除以 $\sigma$ 是必要的：不同数据集的配置质量分量纲不同，不除则尺度大的数据集会主导后续汇总。效应量取方向两侧区间的均值差。

**第二步，跨数据集汇总。** 方向取各数据集效应量符号的多数侧，强度取各数据集效应量的**中位数**而非均值（单个数据集可能极强，均值会被效应最强的数据集代表），一致率取"符号与全局方向相同"的数据集比例，支持数取可计算的数据集数。

**第三步，状态判定。** 三个量合起来判成四种状态：`confirmed`（支持 ≥5 个数据集、一致率 ≥0.8、$|$效应量$|$ ≥0.2）、`tentative`（介于其间）、`no_rule`（可计算数据集不足）、`conflicted`（最优区间分散、无方向占多数）。只有 `confirmed` 作为方向建议进入提示词，`tentative` 只作探索提示，`no_rule` 与 `conflicted` 明确告知"此处无可用先验"。

按上述口径在知识库上算出的规则表共 652 条，其中 547 条为 `no_rule`（无统计结论），105 条有结论：70 条 `confirmed`（其中 19 条带条件）、35 条 `tentative`。<span style="color: rgb(216, 57, 49);"><u>离线候选集是 51 条 confirmed 且无条件的规则</u></span>，覆盖 12 个算法族。V8 不再把它们整表放入提示词，而是每轮做三层筛选：**任务过滤**（分类 50 条、回归 48 条）、**竞争族过滤**（只保留本轮有成功评估且仍在竞争的族，外加 1 个探索族）、**区间过滤**（只保留当前参数值所在区间及相邻区间的规则；当前值落在两条规则之间时，两侧规则都保留并标注为局部曲线）。渲染上限默认 18 条，其余以一行“已省略 N 条”提示。条件规则仍不注入（命中率不稳定），无条件规则作为“可直接读”的候选；但“稳”不等于“每轮都该看”。

规则块先写一段固定的解读说明，再按族分组逐行渲染选中的子集。每条写“参数 起区间 → 止区间 Δz=… 支撑=… 一致=…”，并附三类标记：`[local]`（当前值就在该规则起点）、`[reverse]`（当前值已在该规则终点，展示反向移动）、`[spans current interval]`（当前值落在规则两端之间，读作局部曲线）；另有 `[this task: …]` 记录本任务的逐规则证据（直接测试次数、改善次数、是否冲突）。完整 51 条仍见附录 A；V8 只改变“这一轮取哪些”，不改变规则表本身。

**规则表的边界与 V8 的处理。** 它有三个固有边界，也正是个性知识存在的理由：无法表达参数交互（单参数规则说不清“低叶子数配深树”这类组合）；没有覆盖与前沿概念（LLM 无法知道某个方向在本任务是否已经试过）；离线产物，不随实测更新。V8 新增第四层：**本任务证据**。对每条规则回放本任务历史，统计 A 档（相对同族 incumbent 恰好只改该参数、且跨过规则的两个桶）与 B 档（多参数同改、但该参数确实跨过规则的两个桶）。只有 A 档且至少 2 次直接测试均未改善才标 `conflict`；至少 1 次直接改善标 `supported`；其余为 `insufficient`。默认 `policy=annotate`：冲突规则仍出现，但附“本任务 N 次直接测试、0 次改善”；只有显式 `policy=filter` 才移除 A 档冲突规则。

#### （二）个性知识：KTG 族级地形（local knowledge: KTG family-level terrain）

"KTG"为 Knowledge-Terrain Guided（知识—地形引导）的缩写，"族级地形"（family-level terrain）是个性知识在提示词中的形态。这里的"地形"（terrain）不是连续的配置质量曲面，而是一个**离散的、按记录加权的有向邻接图**：节点是活跃参数的区间组合，每个活跃参数取一个扫描区间档位；边只在"恰有一个参数相差一档"的两个已测节点之间存在，双向各记一条，边上记录该移动的标准化质量差。所谓"局部坡度"，指的就是这些边上实测的、单参数移动一档的质量变化，而不是曲面在任意方向上的梯度。

据此，族级地形回答的是一个范围很窄的问题：**以该算法族在全部已评估历史中的最优配置为第一参考点（若地形节点覆盖它；否则用最佳可覆盖配置；再否则用一参数一档邻居），只把某一个参数移动一个相邻区间档位，配置质量在相似源数据集的实测中平均变化多少**。V8 的参考点不再由队列窗口决定。质量先在（数据集，族）内标准化为 $z=(cq-\mu)/\sigma$（$cq$ 为知识库的 Config_Quality，高值更优），再聚合到族级；单参数移动的增益记为 $\mathrm{gain}=z_{\text{dst}}-z_{\text{src}}$，正号表示移动后的区间平均更好。地形只覆盖块内出现过的参数与已测节点，因此它不回答多个参数如何组合，也不回答远离参考点的外推方向；与历史冲突时以历史为准。

地形的素材是知识库中的**地形块（terrain block）**：一个块对应一个（源数据集，算法族），记录该族在该数据集上全部已测配置及其族内标准化得分 $z$；块内的节点是参数区间组合，边连接"恰有一个参数相差一档"的两个节点，边上记录该移动的标准化质量差 $\Delta z=z_{\text{src}}-z_{\text{dst}}$。当前版本共 3,138 个块。

每轮开始前，按以下四步聚合出族级地形。

1. **取本轮队列子集。** 每轮从推荐队列中截取一个固定长度的窗口，窗口起点按固定步长逐轮后移，越界时回绕到队首。以本实验的配置为例：队列长度 50、窗口长度 10、步长 5，第 $r$ 轮取索引 $(5(r-1)+i)\bmod 50$，$i=0,\dots,9$，共 10 条，最后一轮回绕。**V8 中窗口只决定这一轮强调哪些源数据块，不再决定族槽位或参考点**；源块还可以按相似度在窗口外扩充（默认 top-6），以便使用与当前任务更相似、但不在当前窗口的历史块。
2. **定位块。** 列出子集涉及的全部（算法族，源数据集）对，每一对对应一个 KTG 块；只保留任务类型与当前任务一致的块，不一致的块不参与聚合。
3. **按族聚合（V8 口径）。** 先对每个源数据集的块做数据集内归一化：节点权重取 $\min(n_{\text{node}},\text{record\_cap})$，边权重取 $\min(n_{\text{src}},n_{\text{dst}},\text{record\_cap})$，并归一化到该数据集总权重 1；再按数据集间权重 $w_d=s_{\text{sim}}(d)$ 汇总（每个数据集最多贡献一个“票”；缺失相似度时用本轮可用相似度的中位数）。这样一张密网格不会吞掉整族地形。族级地形给出：来源计数（数据集数 / 块数 / 记录数 / **有效数据集数**）、**本族参考配置**、最多 8 条单参数方向、最多 2 个样本稀少区域，以及依赖告警。有效数据集数按 $ (\sum w)^2/\sum w^2 $ 计算；记录数只表示扫描密度，不表示数据集数。
4. **退化处理。** 若某族聚合后节点数少于 3 或边数少于 4，则不聚合，直接呈现该族相似度最高的 1 个原始块，并标注 `single_block=true`。

两个约束决定了地形能否被正确解读。其一，<span style="color: rgb(216, 57, 49);"><u>参考配置按“全历史最优且地形可覆盖 → 最佳可覆盖 → 一参数一档邻居 → 让槽”的降级链选取</u></span>，并在提示词中明确写出属于哪一种；最佳可覆盖可能明显差于全局最优，必须同时给出其 cost 与族内排名，避免 LLM 把它当成全局最优。找不到则不让该族占槽。其二，单参数方向必须是**恰好一个参数、且参数桶只差一档**；若相邻节点实际差 2 档以上，不得写成“one bucket”，只能写实际档数并标为 coarse，或直接不呈现。增益统一记为 $\mathrm{gain}=-\Delta z=z_{\text{dst}}-z_{\text{src}}$（$z$ 越大越好，因 $cq$ 为高值更优的 Config_Quality），正号表示该方向更好；规则层的 $\Delta z$ 与地形边的 $\Delta z$ 定义不同，见附录 B。

地形在提示词中的形态如下（**V7 形态示例**，数据集 students-dropout 第 8 轮，已节选；V8 会把“本轮窗口内该族最优”改为参考点来源说明，并在块头增加有效数据集数、在方向行增加桶距离）：

```text
[族级地形 2] catboost（来源 2 个数据集 / 2 个块 / 400 条记录）
本族参考配置（本轮窗口内该族最优）：learning_rate=0.069（区间 [0.0631,0.2512)），
          l2_leaf_reg=2.15（区间 [0.3981,2.512)）
  depth / border_count / iterations 在该块内固定，不参与地形估计。
  该位置共 18 条记录；在本族 6 个已测节点中排名第 2。
  聚合排名第 1 的节点：learning_rate∈[0.01585,0.0631)、l2_leaf_reg∈[2.512,15.85)。
相似数据集上的单参数实测：
  learning_rate 0.069 → 降到 [0.01585,0.0631)   gain=-0.061   更差
  l2_leaf_reg   2.15  → 升到 [2.512,15.85)       gain=-0.031   更差
结论：两个方向单独看都更差。同时改两档（learning_rate 降档 + l2_leaf_reg 升档）在聚合后排名第 1，
      但两个来源数据集的排序相反（satimage 支持该组合，pendigits 不支持），该交互不够稳定，
      只宜作为一次尝试，不要当作确定结论。
```

**为什么按族聚合而不直接给块。** 10 条子集通常涉及 3–6 个算法族、5–10 个源数据集；直接呈现需要 10–20 个块、百余行，内容大量重复（同族的多个块给出同一批参数方向），且超出提示词的上下文预算。按族聚合后剩 2–3 个族级地形，来源信息以标题中的计数保留，同时便于 LLM 横向比较族的可信度。V8 不再按窗口频次取族，而是按竞争力分配：先按本任务同族的最好损失（并列时成功次数多者优先）取前 $\text{max\_families}-\text{explore\_slots}$ 个族，再保留 $\text{explore\_slots}$（默认 1）个给评估次数最少、但至少有一次成功且有可用块的族。没有可用方向、或参考点无法落到已测邻居的族，把槽位让给下一个有证据的候选族；被跳过的族在块末以一行列出原因。窗口仍决定哪些源数据块被强调，但不再决定“哪个族有权说话”。

#### （三）两类知识的分工

两类知识不是并列的两个选项，而是同一份经验在两个分辨率上的呈现，缺任一类都会留下明确的盲区。

| 维度 | 共性知识（common knowledge，KT） | 个性知识（local knowledge，KTG） |
| --- | --- | --- |
| 来源 | 知识库全体的跨数据集汇总 | 与本任务相似的若干源数据集的实测块 |
| 粒度 | 单参数区间迁移，跨族 | 单参数一档迁移，按族聚合 |
| 时效 | 规则表静态，但每轮按任务/竞争族/当前区间重新筛选并附任务证据 | 动态，每轮随竞争力与源块重新聚合 |
| 覆盖面 | 12 个族、51 条候选；V8 每轮渲染 ≤18 条（分类 50/回归 48 先过任务过滤） | 2–3 个族、每族 ≤8 条方向，覆盖窄 |
| 风险 | 与本任务冲突时仍会给出方向；V8 用 A/B 档证据标注，默认只标注不删除 | 未覆盖的参数完全没有证据；无方向族在 V8 中让槽 |
| 在提示词中的位置 | "五、共性知识（Common knowledge）" | "六、个性知识（Local knowledge）" |

只有共性知识时，历史已到峰的地方仍会被规则推着走——规则不知道本任务的实测；只有个性知识时，队列子集未覆盖的参数没有任何方向——地形只对块内出现过的参数有证据。因此提示词中的证据优先级被写死为：<u>本数据集历史 &gt; 个性知识 &gt; 共性知识</u>，任何知识与历史冲突时以历史为准。

### **步骤三：提示词装配（固定模板，每轮一次，共 10 次）**

提示词的每一段都由代码按固定模板拼接，不经过任何 LLM 生成或改写；文档中为中文说明，实现时以英文渲染。各块的来源与生成方式如下，本节末尾给出一次实机抽取的完整提示词。

| 块 | 生成方式 |
| --- | --- |
| 搜索空间 `search_space_block` | `ConfigurationSpace` 直接渲染模型、参数、定义域、默认值、激活条件与禁止组合 |
| 数据集概况 `dataset_profile` | 由统计函数计算规模、特征、缺失率与类别占比；领域描述从离线元数据表读取；两者填入固定句式 |
| 历史 `history_block` | 按选择指标排序取最好的 10 条，再按时间顺序附最近 10 条 |
| 族统计 `family_block` | 每个已评估族一行：已评估数、成功数、最好与中位指标、最近 3 条，按收缩后的可信度排序 |
| 共性知识 `rules_block`（common knowledge） | V8：任务/竞争族/当前区间筛选后的子集（默认 ≤18 条），附 `[local]/[reverse]/[spans]` 标记与逐规则任务证据 |
| 个性知识 `terrain_block`（local knowledge） | V8：竞争力分槽 + best-coverable 参考点 + 一参数一档契约 + 相似度加权，附有效数据集数与扫描密度说明 |
| 输出示例 `output_example` | 固定常量 |

System 提示词规定四件事：**证据优先级**（本数据集历史 &gt; 个性 &gt; 共性，冲突以历史为准；规则带“本任务冲突”标注时按历史处理；地形写“暂无可用方向”时不得编造方向）；**选择策略**（多数条目围绕当前最优族做有依据的局部改动，少数用于换族或探索；5 条彼此不重复，也不与历史重复）；**参考点与可靠性**（参考点可能是全历史最优、最佳可覆盖或一参数一档邻居，提示词会写明属于哪一种；规则 support 是数据集数，地形 records 是扫描密度，跨数据集可靠度看 datasets/effective_datasets）；**硬约束**（只用搜索空间列出的模型、参数与取值，参数名不带模型前缀，只给激活参数，省略取默认值）。

User 提示词由一段任务说明加七节编号内容组成：任务与条数要求 → ①搜索空间 → ②训练集概况 → ③已评估配置（最好 10 条 + 最近 10 条）→ ④各族已评估情况 → ⑤共性知识 → ⑥个性知识 → ⑦输出要求。其中条数要求被写成显式配比："5 条中至少 3 条用于改进历史表现最好的族，最多 2 条用于尝试其他族；不要为了覆盖族数而牺牲质量。"

<span style="color: rgb(216, 57, 49);"><u>把"解读说明"写进提示词是本步骤最关键的设计。</u></span>LLM 并不知道 $\Delta z$ 的正负约定、`支撑` 与 `一致` 的含义、`single_block` 意味着证据只来自一个数据集。若不做说明，这些字段会被当作无关数字忽略，甚至被反向理解。因此每一类知识前都放一段固定说明，措辞由模板按固定条件选择，不现场生成。

**提示词完整示例（实机抽取）**

下面的提示词取自 KAMG-CASH **V7** 的一次实际运行：数据集 `iranian-churn`、seed 42、第 4 轮，文件为 `runs/kamg_cash_35ds_3seeds_b100/KAMG-CASH/iranian-churn/seed_42/attempt_1/prompts/kamg_cash_round_04.txt`。**以下为 V7 原文逐字收录，用于对照格式；V8 已按 §2.2 修改规则与地形块，并新增参考点/可靠性说明，见本节末尾的 V8 差异说明**：System 提示词、任务说明、22 个算法族的完整搜索空间、训练集概况、20 条已评估配置、各族统计、51 条共性规则、3 个族的个性知识地形与输出要求全部保留。

```text
You are an AutoML assistant for tabular data. Your goal is to find the configuration with the lowest validation loss within a limited budget, not to list common models.

Each round you receive the search space, training-set profile, evaluated configurations, per-family statistics, common knowledge, and local knowledge.

[Evidence priority]
This dataset's history > local knowledge > common knowledge. If any knowledge conflicts with history, follow history.
Local knowledge comes from similar datasets and is valid only for parameters that appear in the blocks; when the terrain says "no usable direction", do not invent a direction from it.
Common knowledge is the average direction across datasets. Use it only to judge the direction of a move when historical evidence is insufficient; do not use it to override history.

[Selection policy]
1. Look at history first: the currently best family is usually worth further investment. Most proposals should make evidence-based local changes around the family of the current best configuration; only a minority should switch families or explore uncovered regions. Do not sacrifice quality to cover more families.
2. The terrain reports the effect of changing exactly one parameter by one bucket; it is not the effect of changing two parameters at once. When a terrain conclusion recommends trying a pair, follow it.
3. The terrain reference point is the best configuration of that family within the current queue window, not necessarily the global best. If it conflicts with the global best, follow the global best.
4. The 5 proposals in one round must be distinct from each other and from all previously evaluated configurations.

[Hard constraints]
Use only the models, parameters, and values listed in the search space; do not prefix parameter names with the model name; only include active parameters; omitted parameters take their default values; do not write switches ending in `_mode`. Any out-of-range item will be discarded entirely.

[Output]
Return exactly the JSON structure given in the User message. Do not output explanations, prefixes/suffixes, or Markdown code fences.
Each `why` must state whether the evidence comes from history, common knowledge, or local knowledge; `source` must be one of `history`, `common`, `local`, `explore`, consistent with `why`. If evidence is insufficient, make a small exploratory step within the search space; do not fabricate intervals, parameters, conclusions, or historical results.

---

I have a classification problem using dataset iranian-churn. Recommend 5 models and their hyperparameters.
At least 3 of the 5 should be used to improve the family with the best historical performance; at most 2 may try other families. Do not sacrifice quality just to cover more families.

1. Actual experimental search space

Available families (22): adaboost, decision_tree, extra_trees, gradient_boosting, k_nearest_neighbors, liblinear_svc, libsvm_svc, mlp, random_forest, ridge, sgd, bernoulli_nb, gaussian_nb, lda, multinomial_nb, qda, xgboost, lightgbm, catboost, hist_gradient_boosting, linear_model, passive_aggressive

- adaboost
    algorithm: fixed SAMME
    learning_rate: float [0.01, 100] (log) default 0.1
    max_depth: int [1, 10] default 1
    n_estimators: int [10, 500] default 50
- decision_tree
    criterion: one of ['gini', 'entropy', 'log_loss'] default gini
    max_depth: int [1, 50] default 10
    max_features: float [1e-06, 1] default 1
    max_leaf_nodes: int [2, 65536] default 31
    min_impurity_decrease: float [0, 0.5] default 0
    min_samples_leaf: int [1, 200] default 1
    min_samples_split: int [2, 128] default 2
    min_weight_fraction_leaf: fixed 0
- extra_trees
    bootstrap: one of ['True', 'False'] default False
    criterion: one of ['gini', 'entropy', 'log_loss'] default gini
    max_depth: int [1, 50] default 10
    max_features: float [1e-06, 1] default 0.5
    max_leaf_nodes: int [2, 65536] default 31
    min_impurity_decrease: float [0, 0.5] default 0
    min_samples_leaf: int [1, 200] default 1
    min_samples_split: int [2, 128] default 2
    min_weight_fraction_leaf: fixed 0
    n_estimators: int [10, 2000] default 100
- gradient_boosting
    criterion: one of ['friedman_mse', 'squared_error'] default friedman_mse
    learning_rate: float [1e-05, 100] (log) default 0.1
    loss: one of ['log_loss'] default log_loss
    max_depth: int [1, 20] default 3
    max_features: float [1e-06, 1] default 1
    max_leaf_nodes: int [2, 65536] default 31
    min_impurity_decrease: float [0, 0.5] default 0
    min_samples_leaf: int [1, 200] default 1
    min_samples_split: int [2, 100] default 2
    n_estimators: int [10, 2000] default 100
    n_iter_no_change: int [1, 100] default 10
    subsample: float [0.5, 1] default 1
    validation_fraction: float [0.05, 0.3] default 0.1
- k_nearest_neighbors
    n_neighbors: int [1, 100] default 1
    p: one of ['1', '2'] default 2
    weights: one of ['uniform', 'distance'] default uniform
- liblinear_svc
    C: float [0.03125, 32768] (log) default 1
    dual: one of ['False', 'True'] default False
    fit_intercept: one of ['True', 'False'] default True
    intercept_scaling: fixed 1
    loss: one of ['hinge', 'squared_hinge'] default squared_hinge
    multi_class: fixed ovr
    penalty: one of ['l1', 'l2'] default l2
    tol: float [1e-05, 0.1] (log) default 0.0001
- libsvm_svc
    C: float [0.0078125, 32768] (log) default 1
    coef0: float [-1, 100] default 0
    degree: int [2, 5] default 3
    gamma: float [1e-06, 1024] (log) default 0.1
    kernel: one of ['rbf', 'poly', 'sigmoid', 'linear'] default rbf
    max_iter: int [1000, 10000] default 2000
    shrinking: one of ['True', 'False'] default True
    tol: float [1e-05, 0.1] (log) default 0.001
- mlp
    activation: one of ['tanh', 'relu'] default relu
    alpha: float [1e-08, 1] (log) default 0.0001
    batch_size: int [4, 1024] default 200
    beta_1: fixed 0.9
    beta_2: fixed 0.999
    early_stopping: one of ['valid', 'train'] default valid
    epsilon: fixed 1e-08
    hidden_layer_depth: int [1, 5] default 1
    learning_rate_init: float [1e-06, 1] (log) default 0.001
    max_iter: int [1, 1000] default 200
    n_iter_no_change: fixed 32
    num_nodes_per_layer: int [8, 1024] default 32
    shuffle: fixed True
    solver: fixed adam
    tol: fixed 0.0001
    validation_fraction: fixed 0.1
- random_forest
    bootstrap: one of ['True', 'False'] default True
    criterion: one of ['gini', 'entropy', 'log_loss'] default gini
    max_depth: int [1, 50] default 10
    max_features: float [1e-06, 1] default 0.5
    max_leaf_nodes: int [2, 65536] default 31
    min_impurity_decrease: float [0, 0.5] default 0
    min_samples_leaf: int [1, 200] default 1
    min_samples_split: int [2, 128] default 2
    min_weight_fraction_leaf: fixed 0
    n_estimators: int [10, 2000] default 100
- ridge
    alpha: float [0.01, 100] (log) default 1
    fit_intercept: one of ['True', 'False'] default True
    solver: one of ['auto', 'svd', 'cholesky', 'lsqr', 'sag', 'saga'] default auto
    tol: float [1e-05, 0.1] (log) default 0.0001
- sgd
    alpha: float [1e-07, 1] (log) default 0.0001
    average: one of ['False', 'True'] default False
    eta0: float [1e-07, 1] (log) default 0.01
    fit_intercept: fixed True
    l1_ratio: float [1e-09, 1] (log) default 0.15
    learning_rate: one of ['optimal', 'invscaling', 'constant', 'adaptive'] default invscaling
    loss: one of ['hinge', 'log_loss', 'modified_huber', 'squared_hinge', 'perceptron'] default log_loss
    penalty: one of ['l1', 'l2', 'elasticnet'] default l2
    power_t: float [1e-05, 1] default 0.5
    tol: float [1e-05, 0.1] (log) default 0.0001
- bernoulli_nb
    alpha: float [0, 100] default 1
    binarize: float [0, 1] default 0
    fit_prior: one of ['True', 'False'] default True
- gaussian_nb
    var_smoothing: float [1e-12, 0.01] (log) default 1e-09
- lda
    shrinkage: one of ['None', 'auto', 'manual'] default None
    shrinkage_factor: float [0, 1] default 0.5
    tol: float [1e-05, 0.1] (log) default 0.0001
- multinomial_nb
    alpha: float [0, 100] default 1
    fit_prior: one of ['True', 'False'] default True
- qda
    reg_param: float [0, 1] default 0
    tol: float [1e-06, 0.1] (log) default 0.0001
- xgboost
    colsample_bytree: float [0.1, 1] default 1
    gamma: float [0, 50] default 0
    learning_rate: float [1e-05, 100] (log) default 0.1
    max_depth: int [1, 50] default 6
    min_child_weight: float [0, 100] default 1
    n_estimators: int [10, 2000] default 100
    reg_alpha: float [0, 100] default 0
    reg_lambda: float [0, 1024] default 1
    subsample: float [0, 1] default 1
- lightgbm
    colsample_bytree: float [0.3, 1] default 1
    extra_trees: one of ['True', 'False'] default False
    learning_rate: float [0.001, 1] (log) default 0.1
    max_depth: int [-1, 15] default -1
    min_child_samples: int [1, 200] default 20
    n_estimators: int [10, 2000] default 100
    num_leaves: int [2, 255] default 31
    reg_alpha: float [0, 1] default 1e-08
    reg_lambda: float [0, 1] default 1
    subsample: float [0.5, 1] default 1
    subsample_freq: fixed 1
- catboost
    border_count: int [32, 255] default 128
    depth: int [1, 10] default 6
    iterations: int [10, 2000] default 100
    l2_leaf_reg: float [0.01, 100] (log) default 3
    learning_rate: float [0.001, 1] (log) default 0.1
- hist_gradient_boosting
    early_stopping: one of ['auto', 'True', 'False'] default auto
    l2_regularization: float [0, 10] default 1e-08
    learning_rate: float [0.0001, 2] (log) default 0.1
    loss: one of ['log_loss'] default log_loss
    max_bins: int [32, 255] default 255
    max_depth: int [1, 50] default 10
    max_iter: int [10, 2000] default 100
    max_leaf_nodes: int [2, 255] default 31
    min_samples_leaf: int [1, 200] default 20
    n_iter_no_change: int [5, 50] default 10
    validation_fraction: float [0.05, 0.3] default 0.1
- linear_model
    C: float [0.03125, 32768] (log) default 1
    fit_intercept: one of ['True', 'False'] default True
    l1_ratio: float [1e-09, 1] (log) default 0.15
    max_iter: int [100, 10000] default 1000
    penalty: one of ['l1', 'l2', 'elasticnet'] default l2
    solver: one of ['lbfgs', 'sag', 'saga', 'newton-cg', 'newton-cholesky'] default lbfgs
- passive_aggressive
    C: float [1e-06, 1000] (log) default 1
    average: one of ['False', 'True'] default False
    fit_intercept: one of ['True', 'False'] default True
    loss: one of ['hinge', 'squared_hinge'] default hinge
    max_iter: int [100, 10000] default 1000
    tol: float [1e-05, 0.1] (log) default 0.0001

Parameters not written take their default values. A proposal that contains a parameter not belonging to its family is discarded entirely.
Do not write switches ending in `_mode`; the system sets them automatically.

Stay within the search space:
1. Use only the models, parameters, and values listed above;
2. Parameter names in `hyperparameters` must not carry the model prefix (write `max_depth`, not `xgboost__max_depth`);
3. Only give currently active parameters;
4. Omitted active parameters take their default values;
5. Respect all conditions and forbidden combinations.

2. Training-set profile

This is a tabular classification task. The full dataset row count is not recorded; this run uses the training partition of 1710 rows (the full data is split 60/20/20 into train, validation, and test). There are 13 features, all numeric, with a missing rate of 0.00%; the target has 2 classes, with the largest class at 0.8433 and the smallest class at 0.1567; the class distribution is imbalanced. The data is not sparse.

3. Evaluated configurations

There are 65 evaluations. The best 10 by loss are listed first (the first line is the current best), followed by the 10 most recent.
Best 10 by loss (lowest first; the first line is the current best):
- trial 20: model=lightgbm, accuracy=0.9614, log_loss=0.1070, hyperparameters={"colsample_bytree": 0.7078449179029274, "extra_trees": "False", "learning_rate": 0.03502844787947471, "max_depth": -1, "min_child_samples": 7, "n_estimators": 100, "num_leaves": 125, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1}
- trial 59: model=mlp, accuracy=0.9614, log_loss=0.1326, hyperparameters={"activation": "tanh", "alpha": 0.02, "beta_1": 0.9, "beta_2": 0.999, "early_stopping": "train", "epsilon": 1e-08, "hidden_layer_depth": 2, "learning_rate_init": 0.0025, "max_iter": 800, "n_iter_no_change": 32, "num_nodes_per_layer": 64, "shuffle": "True", "solver": "adam", "tol": 0.0001}
- trial 55: model=mlp, accuracy=0.9614, log_loss=0.1345, hyperparameters={"activation": "tanh", "alpha": 0.01, "beta_1": 0.9, "beta_2": 0.999, "early_stopping": "train", "epsilon": 1e-08, "hidden_layer_depth": 2, "learning_rate_init": 0.003, "max_iter": 500, "n_iter_no_change": 32, "num_nodes_per_layer": 64, "shuffle": "True", "solver": "adam", "tol": 0.0001}
- trial 14: model=random_forest, accuracy=0.9596, log_loss=0.1736, hyperparameters={"bootstrap": "True", "criterion": "gini", "max_features": 0.5, "max_leaf_nodes": 35332, "min_impurity_decrease": 0.0, "min_samples_leaf": 4, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 100}
- trial 19: model=lightgbm, accuracy=0.9579, log_loss=0.0943, hyperparameters={"colsample_bytree": 0.49628058633256067, "extra_trees": "False", "learning_rate": 0.0711342832991347, "max_depth": -1, "min_child_samples": 6, "n_estimators": 100, "num_leaves": 160, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1}
- trial 48: model=mlp, accuracy=0.9579, log_loss=0.1316, hyperparameters={"activation": "tanh", "alpha": 0.0380984593105693, "beta_1": 0.9, "beta_2": 0.999, "early_stopping": "train", "epsilon": 1e-08, "hidden_layer_depth": 3, "learning_rate_init": 0.0053440288911221, "max_iter": 200, "n_iter_no_change": 32.0, "num_nodes_per_layer": 23, "shuffle": "True", "solver": "adam", "tol": 0.0001}
- trial 64: model=mlp, accuracy=0.9579, log_loss=0.1373, hyperparameters={"activation": "tanh", "alpha": 0.015, "beta_1": 0.9, "beta_2": 0.999, "early_stopping": "train", "epsilon": 1e-08, "hidden_layer_depth": 2, "learning_rate_init": 0.0027, "max_iter": 650, "n_iter_no_change": 32, "num_nodes_per_layer": 64, "shuffle": "True", "solver": "adam", "tol": 0.0001}
- trial 46: model=random_forest, accuracy=0.9579, log_loss=0.1710, hyperparameters={"bootstrap": "True", "criterion": "gini", "max_features": 0.75, "max_leaf_nodes": 34545, "min_impurity_decrease": 0.0, "min_samples_leaf": 3, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 100}
- trial 47: model=random_forest, accuracy=0.9579, log_loss=0.1710, hyperparameters={"bootstrap": "True", "criterion": "gini", "max_features": 0.75, "max_leaf_nodes": 31444, "min_impurity_decrease": 0.0, "min_samples_leaf": 3, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 100}
- trial 42: model=extra_trees, accuracy=0.9579, log_loss=0.5367, hyperparameters={"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 500}

Most recent 10 (chronological):
- trial 56: model=lightgbm, accuracy=0.9561, log_loss=0.0979, hyperparameters={"colsample_bytree": 0.78, "extra_trees": "False", "learning_rate": 0.08, "max_depth": -1, "min_child_samples": 5, "n_estimators": 100, "num_leaves": 154, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1}
- trial 57: model=lightgbm, accuracy=0.9509, log_loss=0.1026, hyperparameters={"colsample_bytree": 0.78, "extra_trees": "False", "learning_rate": 0.1, "max_depth": -1, "min_child_samples": 12, "n_estimators": 150, "num_leaves": 200, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1}
- trial 58: model=lightgbm, accuracy=0.9544, log_loss=0.1239, hyperparameters={"colsample_bytree": 0.78, "extra_trees": "False", "learning_rate": 0.08, "max_depth": -1, "min_child_samples": 5, "n_estimators": 350, "num_leaves": 154, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1}
- trial 59: model=mlp, accuracy=0.9614, log_loss=0.1326, hyperparameters={"activation": "tanh", "alpha": 0.02, "beta_1": 0.9, "beta_2": 0.999, "early_stopping": "train", "epsilon": 1e-08, "hidden_layer_depth": 2, "learning_rate_init": 0.0025, "max_iter": 800, "n_iter_no_change": 32, "num_nodes_per_layer": 64, "shuffle": "True", "solver": "adam", "tol": 0.0001}
- trial 60: model=xgboost, accuracy=0.9509, log_loss=0.1112, hyperparameters={"colsample_bytree": 0.7, "gamma": 0.0, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 1.0, "n_estimators": 1500, "reg_alpha": 0.0, "reg_lambda": 3.0, "subsample": 0.6}
- trial 61: model=lightgbm, accuracy=0.9561, log_loss=0.1070, hyperparameters={"colsample_bytree": 0.78, "extra_trees": "False", "learning_rate": 0.035, "max_depth": -1, "min_child_samples": 6, "n_estimators": 100, "num_leaves": 125, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1}
- trial 62: model=lightgbm, accuracy=0.9526, log_loss=0.0975, hyperparameters={"colsample_bytree": 0.6, "extra_trees": "False", "learning_rate": 0.06, "max_depth": -1, "min_child_samples": 6, "n_estimators": 150, "num_leaves": 160, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 1.0, "subsample_freq": 1}
- trial 63: model=lightgbm, accuracy=0.9491, log_loss=0.0963, hyperparameters={"colsample_bytree": 0.72, "extra_trees": "False", "learning_rate": 0.02, "max_depth": -1, "min_child_samples": 8, "n_estimators": 400, "num_leaves": 140, "reg_alpha": 1e-08, "reg_lambda": 1.0, "subsample": 0.85, "subsample_freq": 1}
- trial 64: model=mlp, accuracy=0.9579, log_loss=0.1373, hyperparameters={"activation": "tanh", "alpha": 0.015, "beta_1": 0.9, "beta_2": 0.999, "early_stopping": "train", "epsilon": 1e-08, "hidden_layer_depth": 2, "learning_rate_init": 0.0027, "max_iter": 650, "n_iter_no_change": 32, "num_nodes_per_layer": 64, "shuffle": "True", "solver": "adam", "tol": 0.0001}
- trial 65: model=xgboost, accuracy=0.9561, log_loss=0.1026, hyperparameters={"colsample_bytree": 0.7, "gamma": 0.0, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 1.5, "n_estimators": 1500, "reg_alpha": 0.0, "reg_lambda": 3.0, "subsample": 0.65}

4. Per-family evaluation summary

This table is measured on the current dataset; it is sorted by shrunk reliability, not by best loss.
- family | evaluated n | successful n | best loss | median loss | last 3
- lightgbm | 19 | 19 | 0.0386 | 0.0491 | 0.0439, 0.0474, 0.0509
- xgboost | 12 | 12 | 0.0439 | 0.0702 | 0.0474, 0.0491, 0.0439
- random_forest | 6 | 6 | 0.0404 | 0.0430 | 0.0772, 0.0421, 0.0421
- mlp | 5 | 5 | 0.0386 | 0.0421 | 0.0386, 0.0386, 0.0421
- catboost | 5 | 5 | 0.0456 | 0.0649 | 0.0456, 0.0544, 0.0649
- extra_trees | 4 | 4 | 0.0421 | 0.0623 | 0.0772, 0.0474, 0.0421
- linear_model | 3 | 3 | 0.1000 | 0.1000 | 0.1053, 0.1000, 0.1000
- bernoulli_nb | 3 | 3 | 0.1140 | 0.1140 | 0.1579, 0.1140, 0.1140
- lda | 2 | 2 | 0.1035 | 0.1035 | 0.1035, 0.1035
- libsvm_svc | 2 | 2 | 0.1053 | 0.1061 | 0.1053, 0.1070
- k_nearest_neighbors | 1 | 1 | 0.0526 | 0.0526 | 0.0526
- decision_tree | 1 | 1 | 0.0702 | 0.0702 | 0.0702
- sgd | 1 | 1 | 0.1000 | 0.1000 | 0.1000
- gaussian_nb | 1 | 1 | 0.2509 | 0.2509 | 0.2509
- (not evaluated) adaboost, gradient_boosting, hist_gradient_boosting, liblinear_svc, multinomial_nb, passive_aggressive, qda, ridge

5. Common knowledge (cross-dataset rules; positive = better)

[How to read]
- Each rule describes how configuration quality changes when one parameter of a family moves from one interval to another.
- A positive dz means moving to the right interval is better; a negative dz means it is worse. Values are average changes in block standard-deviation units.
- Support is the number of datasets validating the rule; agreement is the same-sign fraction. Higher values are more reliable.
- Rules marked [classification only] / [regression only] apply only to that task; unmarked rules apply to both.
- The direction is averaged over 330 datasets and does not necessarily hold for the current dataset; when it conflicts with history, follow history.

Below are all 51 rules, grouped by family.

adaboost
  learning_rate         [0.3981,2.512)    -> [2.512,15.85)          dz=-3.734  support=9  agreement=0.778
  learning_rate         [2.512,15.85)     -> [15.85,100]            dz=+1.896  support=7  agreement=0.857

bernoulli_nb
  alpha                 [0,20)            -> [20,40)                dz=-0.110  support=32  agreement=0.719  [classification only]
  binarize              [0,0.2)           -> [0.2,0.4)              dz=+0.137  support=34  agreement=0.765  [classification only]
  binarize              [0.6,0.8)         -> [0.8,1]                dz=-0.192  support=29  agreement=0.759  [classification only]

catboost
  l2_leaf_reg           [0.0631,0.3981)   -> [0.3981,2.512)         dz=+1.288  support=35  agreement=0.800
  l2_leaf_reg           [2.512,15.85)     -> [15.85,100]            dz=-1.362  support=28  agreement=0.893
  learning_rate         [0.001,0.003981)  -> [0.003981,0.01585)     dz=+1.916  support=18  agreement=0.778
  learning_rate         [0.0631,0.2512)   -> [0.2512,1]             dz=-1.502  support=47  agreement=0.809

decision_tree
  max_features          sqrt              -> None                   dz=+0.178  support=47  agreement=0.702
  min_impurity_decrease [0,0.1)           -> [0.1,0.2)              dz=-0.418  support=26  agreement=0.808

extra_trees
  max_features          [0.4,0.6)         -> [0.6,0.8)              dz=+0.123  support=247  agreement=0.709
  min_impurity_decrease [0,0.1)           -> [0.1,0.2)              dz=-0.275  support=32  agreement=0.875
  min_samples_leaf      [3,8)             -> [8,24)                 dz=-0.409  support=132  agreement=0.780
  min_samples_leaf      [8,24)            -> [24,69)                dz=-0.390  support=76  agreement=0.803
  min_samples_leaf      [24,69)           -> [69,200]               dz=-0.381  support=55  agreement=0.891
  n_estimators          [10,29)           -> [29,83)                dz=+0.133  support=101  agreement=0.792

gradient_boosting
  learning_rate         [1e-05,0.0002512) -> [0.0002512,0.00631)    dz=+0.362  support=6  agreement=0.833
  learning_rate         [0.1585,3.981)    -> [3.981,100]            dz=-1.131  support=36  agreement=0.806
  loss                  squared_error     -> absolute_error         dz=-0.110  support=10  agreement=0.800  [regression only]
  n_estimators          [10,29)           -> [29,83)                dz=+0.224  support=94  agreement=0.851
  n_iter_no_change      [16,40)           -> [40,100]               dz=+0.110  support=7  agreement=0.714

k_nearest_neighbors
  n_neighbors           [16,40)           -> [40,100]               dz=-0.165  support=66  agreement=0.712
  weights               uniform           -> distance               dz=+0.105  support=120  agreement=0.708

libsvm_svc
  kernel                rbf               -> sigmoid                dz=-0.198  support=51  agreement=0.745

lightgbm
  learning_rate         [0.001,0.003981)  -> [0.003981,0.01585)     dz=+1.610  support=14  agreement=0.786
  learning_rate         [0.0631,0.2512)   -> [0.2512,1]             dz=-1.643  support=21  agreement=0.857
  min_child_samples     [24,69)           -> [69,200]               dz=-2.007  support=41  agreement=0.951
  num_leaves            [5,14)            -> [14,37)                dz=+1.595  support=8  agreement=0.875

mlp
  learning_rate_init    [1e-06,1.585e-05) -> [1.585e-05,0.0002512)  dz=+0.144  support=22  agreement=0.818
  learning_rate_init    [0.003981,0.0631) -> [0.0631,1]             dz=-0.126  support=23  agreement=0.783
  max_iter              [1,4)             -> [4,16)                 dz=+0.351  support=6  agreement=1.000
  max_iter              [4,16)            -> [16,63)                dz=+0.259  support=7  agreement=1.000
  max_iter              [16,63)           -> [63,251)               dz=+0.166  support=8  agreement=1.000

random_forest
  criterion             squared_error     -> absolute_error         dz=-0.132  support=14  agreement=0.929
  max_depth             [2,5)             -> [5,10)                 dz=+0.461  support=6  agreement=1.000
  max_depth             [5,10)            -> [10,23)                dz=+0.382  support=21  agreement=0.952
  min_impurity_decrease [0,0.1)           -> [0.1,0.2)              dz=-0.681  support=42  agreement=0.881
  min_samples_leaf      [3,8)             -> [8,24)                 dz=-0.361  support=162  agreement=0.815
  min_samples_leaf      [8,24)            -> [24,69)                dz=-0.275  support=98  agreement=0.704
  min_samples_split     [11,24)           -> [24,56)                dz=-0.268  support=29  agreement=1.000
  min_samples_split     [24,56)           -> [56,128]               dz=-0.297  support=28  agreement=0.893
  n_estimators          [10,29)           -> [29,83)                dz=+0.156  support=120  agreement=0.875

xgboost
  learning_rate         [1e-05,0.0002512) -> [0.0002512,0.00631)    dz=+0.230  support=5  agreement=1.000
  learning_rate         [0.1585,3.981)    -> [3.981,100]            dz=-0.994  support=45  agreement=0.867
  max_depth             [1,2)             -> [2,5)                  dz=+0.194  support=110  agreement=0.755
  n_estimators          [10,29)           -> [29,83)                dz=+0.143  support=107  agreement=0.776
  n_estimators          [240,693)         -> [693,2000]             dz=+0.155  support=21  agreement=0.857
  reg_lambda            [0,204.8)         -> [204.8,409.6)          dz=-0.533  support=24  agreement=1.000
  subsample             [0,0.2)           -> [0.2,0.4)              dz=+0.163  support=93  agreement=0.785
  subsample             [0.2,0.4)         -> [0.4,0.6)              dz=+0.111  support=110  agreement=0.718

6. Local knowledge (single-parameter measurements on similar datasets; gain positive = better)

[How to read the terrain]
- Each terrain aggregates blocks of the same algorithm family measured on similar datasets; it only describes measured single-parameter directions.
- "Reference configuration of this family" is the best evaluated configuration of that family within this round's window; the terrain never substitutes another node for its position.
- Each direction changes exactly one parameter by one bucket; positive gain means the direction is better, negative means worse.
- Rank is the quality rank of the reference node among the measured nodes of this family; records is the node's sample size.
- A single-parameter direction describes only that one move; changing two parameters together may give a different result.
- Sparse regions (at most 2 records) are exploration hints only, not primary evidence.
- Only parameters covered by the block have evidence; do not infer directions for uncovered parameters.

[Family terrain 1] lightgbm (sources: 1 dataset(s) / 1 block(s) / 242 records)
  Reference configuration of this family (best in this round's window): colsample_bytree=0.7078 (interval [0.58,0.72)), learning_rate=0.03503 (interval [0.01585,0.0631)), min_child_samples=7 (interval [3,8)), num_leaves=125 (interval [97,255])
  This position has 2 records; it ranks 53 of 104 measured nodes in this family.
  The top-ranked aggregated node: colsample_bytree in [0.72,0.86), learning_rate in [0.01585,0.0631), min_child_samples in [1,3), num_leaves in [97,255].
Single-parameter measurements on similar datasets:
  colsample_bytree [0.58,0.72) -> lower to [0.44,0.58)   gain=-0.887   worse
  Note: the reference point above is not the position of this family's reference configuration; it is a measured neighbor that differs in exactly one parameter and one bucket.
  Conclusion: all listed single-parameter moves are worse. The top-ranked node differs in 2 parameters; moving toward it is a possible but unverified attempt.
Sparse regions (at most 2 records; exploration only):
  colsample_bytree in [0.72,0.86), learning_rate in [0.01585,0.0631), min_child_samples in [1,3), num_leaves in [97,255]   1 records
  colsample_bytree in [0.72,0.86), learning_rate in [0.003981,0.01585), min_child_samples in [1,3), num_leaves in [97,255]   1 records

[Family terrain 2] xgboost (sources: 2 dataset(s) / 2 block(s) / 27306 records)
  Reference configuration of this family (best in this round's window): learning_rate=0.1 (interval [0.00631,0.1585)), max_depth=2 (interval [2,5)), n_estimators=100 (interval [83,240)), subsample=0.1 (interval [0,0.2))
  This position has 132 records; it ranks 198 of 303 measured nodes in this family.
  The top-ranked aggregated node: learning_rate in [0.1585,3.981), max_depth in [1,2), n_estimators in [10,29), subsample in [0.2,0.4).
Single-parameter measurements on similar datasets:
  subsample 0.1 -> raise to [0.2,0.4)   gain=+1.285   better
  max_depth 2 -> lower to [1,2)   gain=-0.192   worse
  n_estimators 100 -> lower to [29,83)   gain=-0.189   worse
  learning_rate 0.1 -> raise to [0.1585,3.981)   gain=+0.104   better
  n_estimators 100 -> raise to [240,693)   gain=+0.019   better
  max_depth 2 -> raise to [5,10)   gain=+0.004   better
  Conclusion: the listed moves with positive gain are better; single-parameter effects only, combined changes may differ.
  Dependencies: n_estimators and subsample have a confirmed interaction; test them together rather than one at a time; max_depth and n_estimators have a confirmed interaction; test them together rather than one at a time.
Sparse regions (at most 2 records; exploration only):
  learning_rate in [0.0002512,0.00631), max_depth in [10,23), n_estimators in [10,29), subsample in [0,0.2)   2 records
  learning_rate in [0.0002512,0.00631), max_depth in [2,5), n_estimators in [10,29), subsample in [0,0.2)   1 records

[Family terrain 3] catboost (sources: 1 dataset(s) / 1 block(s) / 213 records)
  Reference configuration of this family (best in this round's window): l2_leaf_reg=3 (interval [2.512,15.85)), learning_rate=0.1 (interval [0.0631,0.2512)), border_count=128 (interval [121,166)), iterations=100 (interval [83,240))
  This position is not covered by the aggregated terrain nodes; record count and rank are unavailable.
  No usable single-parameter direction is available for this family.
  Conclusion: the reference configuration is not covered by the available terrain nodes; no terrain-based direction is available for this family.
Sparse regions (at most 2 records; exploration only):
  border_count in [210,255], iterations in [693,2000], l2_leaf_reg in [0.3981,2.512), learning_rate in [0.01585,0.0631)   1 records
  border_count in [166,210), iterations in [693,2000], l2_leaf_reg in [0.01,0.0631), learning_rate in [0.0631,0.2512)   1 records

7. Output requirements

Example (format only; the values are not recommendations):
{
  "analysis": "...",
  "configs": [
    {"model": "xgboost",
     "hyperparameters": {"n_estimators": 900, "learning_rate": 0.05, "max_depth": 6},
     "why": "common: more trees help; local: depth is already near its peak",
     "source": "common"}
  ]
}

Models already recommended: bernoulli_nb, catboost, decision_tree, extra_trees, gaussian_nb, k_nearest_neighbors, lda, libsvm_svc, lightgbm, linear_model, mlp, random_forest, sgd, xgboost
If there are model families not yet tried, consider them.

Return JSON only:
{
  "analysis": "what reference information this round uses and what it plans to verify (<=120 characters)",
  "configs": [
    {"model": "model name",
     "hyperparameters": {"parameter name": value},
     "why": "<=40 characters",
     "source": "history|common|local|explore"}
  ]
}
```

示例中有三点值得对照正文：其一，第 4 轮的“已评估配置”共 65 条，恰为 50 条队列加前 3 轮各 5 条 LLM 生成配置，说明历史块只呈现摘要而非全量；其二，共性知识写明“在 329 个源数据集上取平均方向、与历史冲突时以历史为准”，个性知识的每一族都标明来源数据集数、块数、记录数与该参考点在族内的名次；其三，catboost 族的地形明确写出“参考配置未被地形节点覆盖、无可用单参数方向”，对应正文所说的“没有证据时不给方向”，而不是编造一个方向。

**V8 在同一位置的差异。** V8 的提示词会看到：① 规则块只保留当前任务、竞争族与当前区间的子集，并带 `[this task: …]` 证据标注；② 地形族的数量与成员由竞争力决定，没有方向的族不再占槽；③ 参考点会明确写出是“全历史最优”“最佳可覆盖”还是“一参数一档邻居”，并给出 cost/rank；④ 块头显示 `datasets`、`records (scan density)` 与 `effective_datasets`；⑤ 方向行只有在桶距离为 1 时才写“one bucket”，否则写实际档数并标 coarse。

### **步骤四：LLM 邻域决策（每轮 5 条）**

每轮的结构固定为：装配提示词 → 调用 LLM → 解析 → 校验 → 修复 → 补位 → 逐条评估。

校验包含五项：模型名属于当前任务的搜索空间；参数名合法；取值位于定义域内；配置可被配置构建器实例化；配置标识不与 $H$ 重复。校验不通过的条目返回具体原因，触发**一次**修复调用，只重新输出这些条目、条数不变。修复后仍不足 5 条时，以随机合法配置补位，不终止流程；补位条数记入日志，用于审计"这一轮有多少候选真正来自 LLM"。

LLM 调用本身失败（空响应、超时、鉴权错误）时，该次运行直接中止（`on_llm_failure=abort`）。这是一个有意的选择：静默兜底会让"方法的效果"与"兜底策略的效果"混在一起，结果无法归因；中止则使失败可被看见、可被重跑。

温度取 0.8，`max_tokens` 取 8192。温度偏高的理由是本轮需要 5 条彼此不同的候选，温度过低会使 5 条退化为同一条的微小扰动，无法覆盖"局部推进 / 换族 / 探索"三种意图。

### **步骤五：实测、更新与终止**

每条合法候选执行 $E(c)$：在 train 上训练，在 val 上打分，预算减 1。非法条目与重复条目不消耗预算，只有实际执行评估的配置计入 100 次。

每次评估后更新三样：历史 $H$（追加配置、指标、来源、`source` 标注）；当前最优 $c^\ast$（只有成功完成的实测结果能替换，历史排名与 LLM 判断都不能替代）；族统计（已评估条数、最好与中位指标、最近 3 条）。三者共同构成下一轮提示词的输入。

终止条件为配置的 10 轮结束或 100 次预算用尽，以先发生者为准；若检索队列不足 50 条或去重后 WARM 预算减少，代码会自适应增加 LLM 轮数，保证总预算不出现缺口（审计中记录实际轮数）。每轮落盘 prompt、模型回复、合法/无效/补位条数、`source` 分布、`rule_ids`、`active_families`、`current_buckets` 与地形审计。

### **步骤六：最终选择与测试**

在 val 上按选择准则 $J$ 取最优配置：

$$
J(c)=
\begin{cases}
(1-\mathrm{Accuracy}(c),\ \mathrm{LogLoss}(c)), & \text{分类} \\
(\mathrm{MSE}(c),\ \mathrm{MAE}(c)), & \text{回归}
\end{cases}
$$

按字典序比较，第一项相同则比较第二项——第二项用于打破小验证集上离散指标的并列。选定后在 train+val 上重新拟合，test 仅评估一次。

最终选择直接按 $J$ 在全部已评估配置中取最优，不再增加额外的筛选环节，选择性完全交给各轮累积的实测证据。

## 3. 对比实验设计

**数据集。** 30 个基准数据集（14 分类、16 回归），单数据集不超过 10 万行。

**划分与种子。** 统一 60/20/20 切分，`split_seed = seed + fold`（fold=0），随机种子 42 / 43 / 44，所有方法共享同一划分。test 只在最终配置上评估一次。

**预算。** KAMG-CASH 与五个基线均为 100 次验证评估；CASH-CRS 为 50 次。这一不对称是消融设计的一部分，不是疏漏，其含义在消融一节与运行时间一节中专门讨论。

**对比方法与角色。** 方法配置如下表。

| 方法 | 预算 | 机制 | 在本实验中的角色 |
| --- | --- | --- | --- |
| RS | 100 | 均匀随机采样 | 无信息下界 |
| BO | 100 | 高斯过程贝叶斯优化 | 经典优化器上界 |
| AC | 100 | Auto-CASH，元学习一次性锁定算法族 | 族级锁定对照（仅分类） |
| AMG | 100 | 元学习 + LLM 生成 | 最强知识型基线 |
| LLM-CASH | 100 | 纯 LLM 生成，无知识注入 | 纯生成对照 |
| CASH-CRS | 50 | 元特征相似度检索，顺序评估队列 | 第一阶段；消融对照 |
| KAMG-CASH | 100 | 50 条队列 + 10×5 条知识引导生成 | 本方法 |
| LB-MCTS | 100（主表）/ 300（敏感性） | 树 + 每算法 GP + LLM 提案/反思 | 新增基线（**未开始**，见第 8 节） |

**指标与统计。** 分类取 Accuracy，回归取 $R^2$，均为越高越好。单元格为 3 个种子的均值 ± 样本标准差（ddof=1）。方法级比较用三项：主指标均值、逐数据集平均名次（名次按 4 位小数的显示值计算，并列同名次）、最优与次优次数。显著性用逐数据集配对的 Wilcoxon 符号秩检验（差值为 0 的数据集按标准做法剔除），并给出 Holm 逐步法校正后的显著性判定；整体差异用 Friedman 检验。

**消融设计。** 消融对象是"第二阶段是否有效"。由于 KAMG-CASH 的前 50 次评估与 CASH-CRS 在相同队列、相同划分、相同顺序下完全一致，二者构成天然的配对：同一数据集、同一种子、同一队列，唯一差别是是否追加 10×5 次知识引导评估。这一对照直接回答"后续环节是否值得"。

## 4. 可行性分析与风险说明

**风险一：预算不对称，消融结论会被高估。** KAMG-CASH 用 100 次评估，CASH-CRS 用 50 次。<u>这使"KAMG 优于 CASH-CRS"这一结论中，一部分可能来自多出来的预算，而非知识本身</u>。缓解措施有三条：其一，KAMG 的前 50 次与 CASH-CRS 完全同构，差值只可能来自后 50 次，因此该对照度量的是"第二阶段这 50 次评估的边际价值"，而不是"CASH-CRS 的最终上限"；其二，与同为 100 次的 RS / BO / AC / AMG / LLM-CASH 比较，给出同预算下的位置；其三，明确说明未做的对照——CASH-CRS 若把队列扩到 100 条，结果可能更强，本实验没有做这个对照，因此不应把"KAMG &gt; CASH-CRS"读成"知识引导优于扩充队列"。

**风险二：LLM 的不稳定性。** 温度 0.8、JSON 解析失败、空响应、生成越界参数都会出现。缓解措施是"修复一次 + 随机补位 + 失败中止"三段式，并把无效条数、修复次数、补位条数全部落盘，使"有多少候选真正来自 LLM"可以在事后统计。

**风险三：知识迁移失败。** 相似度低的任务、稀疏的块、任务类型不一致的块都会使地形失真。缓解措施是：只聚合任务类型一致的块；聚合后过稀则退化为单个原始块并显式标注 `single_block=true`；参考节点没有可用边时宁可写"该族暂无可用方向"，也不拿其他节点冒充。

**风险四：规则表是静态的，且证据稀疏。** 规则表本身仍是离线产物，不随本任务更新；V8 增加了逐规则的本任务证据层（A 档直接测试、B 档混淆测试），默认 `annotate`，只有显式 `filter` 才移除 A 档冲突规则。风险在于：100 次预算下可归因的直接证据非常稀疏（iranian-churn 三 seed 合计 300 次评估，51 条规则中仅 3 条达到两个桶各 n≥3），因此默认不硬删；真正的在线残差更新留到后续版本。缓解措施是：A/B 分档、默认只标注、把 `rule_ids` 与证据写入候选、history 与 diagnostics，积累 35 数据集后再决定是否启用 filter。

---

# 三、代码实现

## 1. 代码结构

| 环节 | 实现 |
| --- | --- |
| 统一运行入口 | `experiences/4.Baseline_Comparison_Results/run_method_comparison.py`，每个（方法，数据集，种子）一个子进程 |
| 方法实现 | `Methods/_shared/baselines/hpo/KAMG-CASH-v8.py`（运行体）、`KAMG-CASH-v8/`（rules、rule_evidence、terrain、prompt 等）、`Config/methods/kamg_cash_v8.yaml`、`Methods/KAMG-CASH-V8/run.py` |
| V7 对照 | `Methods/_shared/baselines/hpo/KAMG-CASH.py`、`KAMG-CASH/`、`Config/methods/kamg_cash.yaml` 保持不变，作为回退；`compat_v7=true` 关闭 V8 选择逻辑；逐字复现请用 V7 方法 |
| 运行目录 | `runs/<exp>/<method>/<dataset>/seed_N/attempt_M`，成功者写 `done.json`，续跑自动跳过 |
| 知识库 | `rule_table.holdout.json`（规则表）、`DATA/Knowledge/ktg_cash/v1/blocks.holdout.db`（3,138 个块） |
| 提示词与回复 | 每轮落盘 `prompts/kamg_cash_v8_round_*.txt` 与对应 response，可直接复核 |
| 聚合 | `aggregate_results.py`，按数据集 × 种子汇总为 `per_dataset_mean_pm_std.csv` 等 |
| 对比报告 | `compare_kamg_vs_baselines.py`，生成主表、方法级汇总、排名分布、配对显著性与运行时间 |

## 2. 冻结的运行参数

| 项 | 取值 |
| --- | --- |
| 总预算 | 100 次验证评估 = 队列 50 + 10 轮 × 5 |
| 队列子集窗口 | 索引 $(5(r-1)+i)\bmod 50$，$i=0,\dots,9$；**仅用于强调源块，不决定族槽位或参考点** |
| 地形规模上限 | 每轮 ≤3 个族（含 1 个探索槽）、每族 ≤8 条单参数方向、≤2 个样本稀少区域；无方向族让槽 |
| 聚合回退 | 节点数 &lt;3 或 usable 边 &lt;4 时 `single_block=true` |
| 规则筛选 | 任务过滤（分类 50 / 回归 48）+ 竞争族 + 当前/相邻区间；渲染 ≤18 条 |
| 规则证据 | A 档直接测试 + B 档混淆测试；默认 `annotate`，`filter` 仅移除 A 档冲突 |
| 地形参考 | 全历史最优且可覆盖 → 最佳可覆盖 → 一参数一档邻居 → 让槽 |
| 地形权重 | 数据集内 $\min(records,\text{record\_cap}=200)$ 归一化；数据集间 $s_{\text{sim}}$ 加权；输出 `effective_datasets` |
| 探索槽 | 1 |
| 选择准则 | 分类 $(1-\text{Acc},\text{LogLoss})$；回归 $(\text{MSE},\text{MAE})$ |
| LLM | DeepSeek `deepseek-flash`，temperature 0.8，max_tokens 8192 |
| 容错 | `repair_attempts=1`、`random_fill=true`、`on_llm_failure=abort`、`require_llm=true` |
| 线程 | `CASH_MODEL_THREADS=1`，`CUDA_VISIBLE_DEVICES=""`（不关闭时 xgboost 的 CUDA 探测会使单次 fit 慢约 600 倍） |

---

# 四、实验结果

> **版本说明**：本节及以下结果均为 **V7** 在 35 数据集 × 3 seeds 上的基线，不是 V8 结果。V8 尚未启动新实验；V8 的验证计划见 §9。

## 1. 实验设置与口径（V7 基线）

- **规模**：30 个数据集（14 分类、16 回归）× 6 个方法 × 3 个随机种子（42/43/44）。CASH-CRS 仅作为消融对照运行，不进入方法间排名与显著性检验。
- **单元格**：均值 ± 种子间样本标准差（ddof=1）。**粗体**为该数据集最优，<u>下划线</u>为次优，并列最优全部加粗；`†` 表示该单元格不足 3 个种子。AC 只支持分类，回归表无 AC 列。
- **预算**：KAMG-CASH 与 RS / BO / AC / AMG / LLM-CASH 为 100 次评估；消融对照 CASH-CRS 为 50 次。
- **名次**：按该数据集 4 位小数显示值排名，并列同名次；分类在 6 个方法间排名，回归在 5 个方法间排名。

## 2. 主表

本节报告方法间的主实验。实验分两组：**主实验**比较 KAMG-CASH 与五个基线（RS、BO、AC、AMG、LLM-CASH），六者的预算、数据划分与随机种子一致；**消融实验**比较 KAMG-CASH 与其第一阶段 CASH-CRS，用于检验第二阶段的增量，结果在消融一节单独报告，不进入本节与显著性一节的排名与显著性分析。

主实验回答三个问题：各方法在主指标上处于什么位置（平均得分与平均名次）、名次分布是否集中在前列（各名次的次数）、代价是否可接受（运行时间）。下表按任务汇总这三项；AC 仅支持分类，不参与回归比较。

**分类（14 个数据集，6 个方法）**

| 方法 | 平均得分 | 平均名次 | top-1 | top-2 | top-3 | top-4 | top-5 | top-6 | 单次中位耗时（min） | 累计（h） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KAMG-CASH | **0.8813** | **2.36** | 4 | 4 | 4 | 1 | 1 | 0 | 6.8 | 22.8 |
| LLM-CASH | 0.8794 | 2.64 | 5 | 1 | 3 | 4 | 1 | 0 | 10.7 | 14.5 |
| RS | 0.8789 | 3.71 | 2 | 3 | 2 | 2 | 0 | 5 | 10.7 | 14.1 |
| BO | 0.8789 | 3.79 | 2 | 3 | 0 | 1 | 7 | 1 | 5.6 | 15.4 |
| AMG | 0.8787 | 3.36 | 1 | 5 | 1 | 3 | 3 | 1 | 77.8 | 61.1 |
| AC | 0.8683 | 4.46 | 0 | 2 | 3 | 1 | 1 | 6 | 1.5 | 22.8 |

**回归（16 个数据集，5 个方法）**

| 方法 | 平均得分 | 平均名次 | top-1 | top-2 | top-3 | top-4 | top-5 | 单次中位耗时（min） | 累计（h） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KAMG-CASH | **0.7629** | **1.69** | 6 | 9 | 1 | 0 | 0 | 13.1 | 24.5 |
| AMG | 0.7618 | 1.88 | 8 | 3 | 4 | 1 | 0 | 107.5 | 105.4 |
| LLM-CASH | 0.7566 | 2.62 | 1 | 4 | 11 | 0 | 0 | 23.1 | 28.8 |
| BO | 0.7348 | 4.19 | 1 | 0 | 0 | 9 | 6 | 24.9 | 28.6 |
| RS | 0.7288 | 4.62 | 0 | 0 | 0 | 6 | 10 | 66.8 | 84.2 |

**对上述两张表的分析：**

1. **分类：均值不可分，名次差异集中在尾部。** 六方法均值极差仅 0.0130，平均名次却相差 2.10（2.36–4.46）。差异不在头部——LLM-CASH 的第一次数（5）高于 KAMG-CASH（4）；而在尾部——KAMG-CASH 14 个数据集中 12 个进入前三、最差第五，LLM-CASH 有 4 次第四，AMG 有 3 次第五和 1 次末位，RS 与 AC 各有 5 次和 6 次末位。<u>分类任务上方法的高下主要取决于失败数据集的数量，而非最好数据集上的领先幅度</u>。

2. **回归：KAMG-CASH 与 AMG 均值几乎相同，名次差异反映跨数据集方差。** 两者均值为 0.7629 与 0.7618，相差 0.0011；但 KAMG-CASH 的 16 个数据集全部位于前三（6/9/1），AMG 有 4 次第三、1 次第四（8/3/4/1），平均名次为 1.69 对 1.88。这说明 KAMG-CASH 的收益在数据集之间是一致的，而不是由个别数据集的高增益拉动。<u>对需要一个配置稳定迁移的 CASH 场景，跨数据集方差比峰值更有实际意义</u>。

3. **任务间的可分性差异与第二阶段的作用机制一致。** 回归呈清晰分层（KAMG-CASH 与 AMG 前二、LLM-CASH 第三、BO 与 RS 后二），分类则六方法交错。这与消融一节的验证—测试相关性分析吻合：回归上验证集信号可用于局部精修，方法差异得以保留；分类上验证集信号的噪声较大，精修收益被稀释，方法间差异更多表现为尾部的偶然胜负。因此分类上的名次优势不应被解读为稳定增益。

4. **时间成本：中位数口径下代价可控，累计值受长尾影响。** 分类单次中位 6.8 分钟，仅高于 BO（5.6）与 AC（1.5）；回归 13.1 分钟，约为 AMG 的八分之一。但分类累计耗时 22.8 h 高于 LLM-CASH 的 14.5 h，原因是累计按单次均值折算，而 KAMG-CASH 的均值被 `ova-breast`（344.8 分钟）等<u>长尾数据集抬高；成本比较应以中位数为准</u>，报告均值时需同时说明长尾来源。

口径说明：表中 top-$k$ 为**名次恰为 $k$** 的数据集数，各列互斥（top-3 不含 top-1 与 top-2），并列时相关方法同时计入该名次，每行各列之和等于数据集数（AC 为 13）；累计耗时按"单次均值 × 3 种子"折算。

### （1）分类（Accuracy，越高越好）

| 数据集 | KAMG-CASH | RS | BO | AC | AMG | LLM-CASH |
| --- | --- | --- | --- | --- | --- | --- |
| default-of-credit-card-clients_42477 | 0.8170 ± 0.0015 | <u>0.8172 ± 0.0012</u> | 0.8154 ± 0.0007 | 0.8137 ± 0.0022 | <u>0.8172 ± 0.0018</u> | **0.8178 ± 0.0019** |
| 2dplanes-cls | <u>0.9081 ± 0.0028</u> | 0.9077 ± 0.0053 | **0.9085 ± 0.0022** | 0.9072 ± 0.0021† | 0.9077 ± 0.0023 | <u>0.9081 ± 0.0056</u> |
| dry-bean | <u>0.9265 ± 0.0040</u> | 0.9253 ± 0.0037 | 0.9236 ± 0.0035 | 0.9207 ± 0.0048 | 0.9258 ± 0.0045 | **0.9274 ± 0.0025** |
| in-vehicle-coupon | <u>0.7709 ± 0.0036</u> | 0.7581 ± 0.0048 | 0.7667 ± 0.0098† | 0.7693 ± 0.0063 | 0.7687 ± 0.0019 | **0.7713 ± 0.0029** |
| online-shoppers | **0.8471 ± 0.0035** | 0.8430 ± 0.0006 | 0.8446 ± 0.0049 | 0.8451 ± 0.0052 | <u>0.8469 ± 0.0035</u> | 0.8459 ± 0.0026 |
| support2 | **0.7840 ± 0.0074** | 0.7825 ± 0.0095 | 0.7822 ± 0.0084 | 0.7791 ± 0.0103 | <u>0.7836 ± 0.0108</u> | 0.7800 ± 0.0077 |
| cpu_act_761 | 0.9343 ± 0.0041 | <u>0.9351 ± 0.0064</u> | 0.9266 ± 0.0078 | 0.9294 ± 0.0035 | **0.9365 ± 0.0048** | 0.9309 ± 0.0046 |
| delta_ailerons_803 | 0.9432 ± 0.0083 | 0.9388 ± 0.0059 | <u>0.9434 ± 0.0039</u> | <u>0.9434 ± 0.0089</u> | <u>0.9434 ± 0.0101</u> | **0.9446 ± 0.0096** |
| iranian-churn | 0.9538 ± 0.0061 | <u>0.9544 ± 0.0080</u> | 0.9526 ± 0.0106 | 0.9538 ± 0.0079 | 0.9515 ± 0.0051 | **0.9579 ± 0.0070** |
| scene_312 | 0.8963 ± 0.0144 | 0.8859 ± 0.0036 | **0.9039 ± 0.0138** | <u>0.9004 ± 0.0185</u> | 0.8894 ± 0.0064 | 0.8942 ± 0.0042 |
| obesity | <u>0.9753 ± 0.0096</u> | **0.9769 ± 0.0037** | 0.9697 ± 0.0073 | \- | 0.9705 ± 0.0069 | 0.9713 ± 0.0042 |
| ova-breast | **0.9687 ± 0.0019** | 0.9676 ± 0.0065 | <u>0.9677 ± 0.0056</u> | 0.9579 ± 0.0168 | 0.9644 ± 0.0045† | 0.9676 ± 0.0033 |
| diabetic-retinopathy | 0.7203 ± 0.0477 | **0.7420 ± 0.0133** | <u>0.7261 ± 0.0399</u> | 0.6884 ± 0.0133 | 0.7087 ± 0.0285 | 0.7188 ± 0.0567 |
| raisin | **0.8926 ± 0.0161** | 0.8704 ± 0.0170 | 0.8741 ± 0.0140 | 0.8797 ± 0.0225 | <u>0.8870 ± 0.0306</u> | 0.8759 ± 0.0280 |

### （2）回归（$R^2$，越高越好）

| 数据集 | KAMG-CASH | RS | BO | AMG | LLM-CASH |
| --- | --- | --- | --- | --- | --- |
| apartment-rent | **0.6694 ± 0.0862** | 0.6156 ± 0.0530 | 0.6329 ± 0.0613 | <u>0.6617 ± 0.0845</u> | 0.6591 ± 0.0849 |
| wine-reviews | <u>0.4213 ± 0.0011</u> | 0.4117 ± 0.0017 | 0.4152 ± 0.0058 | **0.4215 ± 0.0051** | 0.4198 ± 0.0025 |
| tetouan-power | <u>0.6102 ± 0.0014</u> | 0.5024 ± 0.0052 | 0.4927 ± 0.0562 | **0.6104 ± 0.0024** | 0.5839 ± 0.0036† |
| beijing-pm25 | <u>0.8860 ± 0.0159</u> | 0.8281 ± 0.0304 | 0.8256 ± 0.0779† | **0.8862 ± 0.0173** | 0.8498 ± 0.0199 |
| gas-turbine | **0.9111 ± 0.0020** | 0.8928 ± 0.0036 | 0.8964 ± 0.0075 | <u>0.9094 ± 0.0035</u> | 0.9089 ± 0.0034 |
| delays_zurich_transport_42495 | <u>0.2141 ± 0.0133</u> | 0.1799 ± 0.0096 | 0.1953 ± 0.0236 | **0.2154 ± 0.0146** | 0.2073 ± 0.0106 |
| superconduct_43174 | <u>0.9297 ± 0.0046</u> | 0.9203 ± 0.0083 | 0.9263 ± 0.0037 | **0.9304 ± 0.0044** | 0.9295 ± 0.0047 |
| houses_537 | **0.8569 ± 0.0079** | 0.8386 ± 0.0037 | 0.8340 ± 0.0186 | 0.8542 ± 0.0083 | <u>0.8547 ± 0.0081</u> |
| appliances-energy | **0.6252 ± 0.0062** | 0.5261 ± 0.0232 | 0.5468 ± 0.0608 | 0.6157 ± 0.0147 | <u>0.6190 ± 0.0242</u> |
| elevators_216 | **0.8856 ± 0.0061** | 0.8642 ± 0.0006 | 0.8785 ± 0.0115 | 0.8847 ± 0.0069 | <u>0.8849 ± 0.0067</u> |
| pol_201 | <u>0.8801 ± 0.0129</u> | 0.8699 ± 0.0157 | 0.8784 ± 0.0151 | 0.8791 ± 0.0145 | **0.8820 ± 0.0140** |
| seoul-bike | <u>0.7901 ± 0.0124</u> | 0.7782 ± 0.0238 | 0.7821 ± 0.0229 | **0.7958 ± 0.0154** | 0.7861 ± 0.0184 |
| parkinsons-telemonitoring | **0.9781 ± 0.0040** | 0.9647 ± 0.0106 | 0.9517 ± 0.0186 | <u>0.9731 ± 0.0069</u> | 0.9711 ± 0.0013 |
| airfoil_self_noise_44957 | <u>0.9575 ± 0.0052</u> | 0.9414 ± 0.0063 | 0.9236 ± 0.0335 | **0.9576 ± 0.0047** | 0.9489 ± 0.0046 |
| socmob_541 | 0.6626 ± 0.0312 | 0.6051 ± 0.0261 | **0.6833 ± 0.0298** | 0.6610 ± 0.0320 | <u>0.6755 ± 0.0171</u> |
| concrete_compressive_strength_44959 | <u>0.9285 ± 0.0173</u> | 0.9215 ± 0.0220 | 0.8934 ± 0.0505 | **0.9325 ± 0.0157** | 0.9248 ± 0.0127 |

## 3. 方法级汇总

先给出总的结果。30 个数据集上，KAMG-CASH 的平均名次为 2.00，在六个方法中最低；取得 10 次第一、23 次前二、28 次前三。AMG 与 LLM-CASH 的平均名次分别为 2.57 与 2.63，处于第二梯队；BO 与 RS 分别为 4.00 与 4.20；AC 为 4.46，且只覆盖 13 个分类数据集，其名次与前三次数均在 13 个数据集上计算。

| 方法 | 数据集数 | 分类均值（14） | 回归均值（16） | 平均名次 | 最优次数 | 前二次数 | 前三次数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KAMG-CASH | 30 | **0.8813** | **0.7629** | **2.00** | 10 | 23 | 28 |
| AMG | 30 | 0.8787 | 0.7618 | 2.57 | 9 | 17 | 22 |
| LLM-CASH | 30 | 0.8794 | 0.7566 | 2.63 | 6 | 11 | 25 |
| BO | 30 | 0.8789 | 0.7348 | 4.00 | 3 | 6 | 6 |
| RS | 30 | 0.8789 | 0.7288 | 4.20 | 2 | 5 | 7 |
| AC | 13 | 0.8683 | — | 4.46 | 0 | 2 | 5 |

分类（14 个数据集，6 个方法间排名）：

| 方法 | 数据集数 | 主指标均值 ± 数据集间标准差 | 平均名次 | 最优次数 | 次优次数 |
| --- | --- | --- | --- | --- | --- |
| KAMG-CASH | 14 | **0.8813 ± 0.0806** | **2.36** | 4 | 4 |
| LLM-CASH | 14 | 0.8794 ± 0.0808 | 2.64 | 5 | 1 |
| AMG | 14 | 0.8787 ± 0.0817 | 3.36 | 1 | 5 |
| RS | 14 | 0.8789 ± 0.0788 | 3.71 | 2 | 3 |
| BO | 14 | 0.8789 ± 0.0794 | 3.79 | 2 | 3 |
| AC | 13 | 0.8683 ± 0.0836 | 4.46 | 0 | 2 |

回归（16 个数据集，5 个方法间排名）：

| 方法 | 数据集数 | 主指标均值 ± 数据集间标准差 | 平均名次 | 最优次数 | 次优次数 |
| --- | --- | --- | --- | --- | --- |
| KAMG-CASH | 16 | **0.7629 ± 0.2151** | **1.69** | 6 | 9 |
| AMG | 16 | 0.7618 ± 0.2153 | 1.88 | 8 | 3 |
| LLM-CASH | 16 | 0.7566 ± 0.2154 | 2.62 | 1 | 4 |
| BO | 16 | 0.7348 ± 0.2210 | 4.19 | 1 | 0 |
| RS | 16 | 0.7288 ± 0.2290 | 4.62 | 0 | 0 |

三点需要说明。其一，分类上六个方法的均值差不超过 0.0130（0.8683–0.8813），方法之间的差别主要体现在逐数据集的名次而非平均分；回归上均值差达到 0.0341（0.7288–0.7629），差距明显。其二，回归上 KAMG-CASH 的最优次数为 6 次，低于 AMG 的 8 次，但次优次数为 9 次、AMG 为 3 次，因此平均名次反而更低（1.69 对 1.88）——KAMG 很少拿到第一，但极少掉出前二。其三，分类上 LLM-CASH 的最优次数为 5 次、高于 KAMG 的 4 次，但 KAMG 的前二次数为 8 次、LLM-CASH 为 6 次，平均名次仍以 KAMG 更优（2.36 对 2.64）。

## 4. 消融：KAMG-CASH 与 CASH-CRS

### （1）设计

CASH-CRS 是第一阶段方法本体，预算 50 次；KAMG-CASH 的前 50 次评估与它同队列、同划分、同顺序，后 50 次为知识引导生成。二者在 30 个数据集 × 3 个种子上逐数据集配对，差值只可能来自第二阶段的 50 次评估。

### （2）汇总

| 任务 | 数据集数 | CASH-CRS 均值 | KAMG-CASH 均值 | 平均 Δ | 胜-平-负 | Wilcoxon $p$ |
| --- | --- | --- | --- | --- | --- | --- |
| 分类 | 14 | 0.8799 | **0.8813** | +0.0014 | 9-1-4 | 0.279 |
| 回归 | 16 | 0.7596 | **0.7629** | +0.0033 | 14-0-2 | 0.0110 |

该对比是方法与消融对象之间的单一预设假设，不参与显著性一节基线族的多重比较校正。作为参考，若把它并入各任务的基线族（分类 $m=6$、回归 $m=5$），回归的 $p=0.0110$ 位于第四阈值 $0.05/2=0.025$ 之内，判定不变；分类的 $p=0.279$ 高于全部阈值，判定亦不变。

平均名次的变化更直观。在同时包含两者的排名族中（分类 7 个方法、回归 6 个方法），分类由 3.50 升到 2.64，回归由 3.25 升到 1.81。回归上，KAMG-CASH 由"与 LLM-CASH 同级"进入"与 AMG 并列第一梯队"。

### （3）逐数据集差异

回归上的逐数据集结果如下（Δ 为该数据集 3 种子均值的差）：

| 数据集 | CASH-CRS | KAMG-CASH | Δ | KAMG 的名次（含 CASH-CRS，共 6 个方法） |
| --- | --- | --- | --- | --- |
| beijing-pm25 | 0.8685 | 0.8860 | +0.0175 | 2 |
| seoul-bike | 0.7840 | 0.7901 | +0.0061 | 2 |
| elevators_216 | 0.8799 | 0.8856 | +0.0057 | 1 |
| concrete_compressive_strength_44959 | 0.9236 | 0.9285 | +0.0049 | 2 |
| houses_537 | 0.8522 | 0.8569 | +0.0047 | 1 |
| tetouan-power | 0.6056 | 0.6102 | +0.0046 | 2 |
| airfoil_self_noise_44957 | 0.9535 | 0.9575 | +0.0040 | 2 |
| pol_201 | 0.8774 | 0.8801 | +0.0027 | 2 |
| parkinsons-telemonitoring | 0.9756 | 0.9781 | +0.0025 | 1 |
| delays_zurich_transport_42495 | 0.2118 | 0.2141 | +0.0023 | 2 |
| apartment-rent | 0.6673 | 0.6694 | +0.0021 | 1 |
| gas-turbine | 0.9093 | 0.9111 | +0.0018 | 1 |
| wine-reviews | 0.4195 | 0.4213 | +0.0018 | 2 |
| superconduct_43174 | 0.9292 | 0.9297 | +0.0005 | 2 |
| appliances-energy | 0.6277 | 0.6252 | −0.0025 | 2 |
| socmob_541 | 0.6683 | 0.6626 | −0.0057 | 4 |

分类上 9 胜 1 平 4 负，增益集中在少数数据集：raisin +0.0185、scene_312 +0.0063、in-vehicle-coupon +0.0052、cpu_act_761 +0.0037；损失集中在 diabetic-retinopathy −0.0130、iranian-churn −0.0058、support2 −0.0009、2dplanes-cls −0.0003。ova-breast 上二者完全相等（0.9687），均为全场最优。

### （4）解读

<span style="color: rgb(216, 57, 49);"><u>第二阶段在回归上有效，在分类上增量小且不显著。</u></span>这一差异与地形所提供的信息形态一致：族级地形给出的正是"单参数移动一档"的局部方向，而局部精修只在验证—测试相关性为正的任务上有回报。此前的配对分析显示，回归的验证—测试相关约为 +0.43，分类约为 −0.76；在分类上围绕验证最优做精修，有相当概率是在拟合验证集的噪声。因此分类上的 9 胜 1 平 4 负更接近"噪声量级内的移动"，回归上的 14 胜 2 负则是稳定的同向改进。

从差距的分布看，回归的增益并不均匀：beijing-pm25 一项（+0.0175）就贡献了全部 16 个数据集平均增益的约三分之一，而 socmob_541（−0.0057）与 appliances-energy（−0.0025）为负。这说明地形在相似数据集充足、族内实测密集的任务上有效，在样本量小或族内外推跨度大的任务上会失效——后者是后续版本需要识别并抑制的情形。

还需强调消融的起点。CASH-CRS 以 50 次评估在分类上已与四个知识/优化型基线相差不超过 0.0012，回归上仅落后 AMG 0.0022，却领先 BO 0.0248 与 RS 0.0308。检索给出的队列质量本身很高，第二阶段可改进的空间本就有限；KAMG-CASH 的增量是在这一高起点上取得的，而不是从一个弱基线起步。

## 5. 与五个基线的配对显著性与多重比较校正

| 任务 | 对比 | 数据集数 | 胜-平-负 | 平均 Δ | Wilcoxon $p$ | Holm 校正（α=0.05） |
| --- | --- | --- | --- | --- | --- | --- |
| 分类 | vs AC | 13 | 10-1-2 | +0.0057 | 0.0093 | **显著** |
| 分类 | vs AMG | 14 | 11-0-3 | +0.0026 | 0.0100 | **显著** |
| 分类 | vs BO | 14 | 10-0-4 | +0.0024 | 0.104 | 不显著 |
| 分类 | vs LLM-CASH | 14 | 9-0-5 | +0.0019 | 0.153 | 不显著 |
| 分类 | vs RS | 14 | 9-0-5 | +0.0024 | 0.153 | 不显著 |
| 回归 | vs RS | 16 | 16-0-0 | +0.0341 | 3.1e-05 | **显著** |
| 回归 | vs BO | 16 | 15-0-1 | +0.0281 | 7.6e-04 | **显著** |
| 回归 | vs LLM-CASH | 16 | 14-0-2 | +0.0063 | 0.0076 | **显著** |
| 回归 | vs AMG | 16 | 8-0-8 | +0.0011 | 0.348 | 不显著 |

Holm 校正的判定方式是标准逐步法：把同任务的 $m$ 个 $p$ 值升序排列，第 $i$ 个与 $\alpha/(m-i+1)$ 比较，首次不通过即停止并判定其余全部不显著。分类 $m=5$，首阈值为 $0.05/5=0.01$；回归 $m=4$，首阈值为 $0.05/4=0.0125$。消融对比（KAMG-CASH 与 CASH-CRS）不属于这一族，单独在消融一节报告。

Friedman 检验：分类 $p=0.037$（6 个方法，13 个完整数据集），回归 $p=2.5\times10^{-9}$（5 个方法，16 个数据集）。两个任务上都拒绝"各方法表现相同"的原假设，但拒绝的强度差别很大——分类只是勉强越过 0.05，回归则是压倒性的。

结果可以概括为三句话。

**回归上，KAMG-CASH 的优势经多重比较校正后依然成立。** 对 RS、BO、LLM-CASH 三项在同任务 4 个对比中经 Holm 逐步法判定为显著，其中对 RS 的未校正 $p$ 为 $3.1\times10^{-5}$、对 BO 为 $7.6\times10^{-4}$。对 AMG 的差值为 +0.0011，8 胜 8 负，$p=0.348$，两者在统计上不可区分。

**分类上，KAMG-CASH 对 AC 与 AMG 的优势经校正后显著，对其余三个基线不显著。** 对 AC 的未校正 $p=0.0093$，越过首阈值 $0.01$；对 AMG 的 $p=0.0100$，越过第二步阈值 $0.0125$。两者都处在阈值边缘，但按标准逐步法判定为显著；对 BO、LLM-CASH、RS 的 $p$ 均高于 0.1，且平均 Δ 只有 0.0019–0.0024，属于同一梯队内的差异。

**综合两个任务，KAMG-CASH 在回归上稳定优于传统优化器与 LLM 基线，在分类上不劣于任何一个基线。** 分类对五个基线的平均 Δ 全为正，其中对两个知识型/元学习基线达到显著；回归对三个基线的平均 Δ 为正且显著，对最强基线 AMG 打平。这一位置与研究背景一节的判断一致：检索已经给出高质量起点，第二阶段的增量主要体现在回归这类验证—测试相关性为正的任务上。

## 6. 运行时间

| 方法 | 数据集数 | 单次均值（min） | 单次中位（min） | 全部运行累计（h） | KAMG / 本方法 中位倍率 | KAMG 更快的占比 |
| --- | --- | --- | --- | --- | --- | --- |
| AMG | 30 | 111.0 | 88.7 | 166.5 | 0.11× | 29/30 |
| RS | 30 | 65.5 | 18.7 | 98.2 | 0.54× | 19/30 |
| AC | 13 | 35.1 | 1.5 | 22.8 | 4.86× | 1/13 |
| KAMG-CASH | 30 | 31.5 | 11.3 | 47.3 | 1.00× | — |
| BO | 30 | 29.3 | 16.4 | 43.9 | 1.16× | 13/30 |
| LLM-CASH | 30 | 28.9 | 15.3 | 43.3 | 0.70× | 24/30 |
| CASH-CRS（消融对照） | 30 | 6.3 | 2.0 | 9.5 | 6.99× | 0/30 |

两点说明。

其一，KAMG-CASH 的中位单次耗时为 11.3 分钟，累计 47.3 小时（30 数据集 × 3 种子），与 BO（43.9 h）、LLM-CASH（43.3 h）同一量级，约为 AMG（166.5 h）的 28%。

其二，均值被个别数据集拉高（最大 344.8 分钟，出现在 `ova-breast`；其次为 `superconduct_43174` 的 119.8 分钟），**<u>因此以中位数为准更可靠</u>**；累计一列按"单次均值 × 3 种子"折算，其中 AC 只含 13 个数据集（回归不支持），其余均为 30 个。

## 7. 结论与边界

**结论一：第二阶段是有效的，但有效性主要落在回归上。** 在同等队列、同等划分、只追加 50 次知识引导评估的条件下，KAMG-CASH 在回归上 14 胜 2 负、均值 +0.0033、单一预设对比 $p=0.011$，平均名次由 3.25 提升到 1.81（同时包含两者的排名族）；分类上 9 胜 1 平 4 负、均值 +0.0014、不显著（$p=0.279$）。

**结论二：与五个基线相比，KAMG-CASH 在回归上处于第一梯队，在分类上位于第一梯队并显著优于两个知识型基线。** 回归对 RS、BO、LLM-CASH 在 4 个对比中经 Holm 校正后显著，对 AMG 不显著（8 胜 8 负，$p=0.348$）；分类对 AC 与 AMG 经校正后显著（$p=0.0093$、$0.0100$），对 BO、LLM-CASH、RS 不显著（平均 Δ 0.0019–0.0024）。

**结论三：成本可控。** 中位单次 11.3 分钟，约为 AMG 的 1/9，与 BO、LLM-CASH 同量级。

**边界一：消融受预算不对称影响。** KAMG-CASH 100 次、CASH-CRS 50 次。本实验度量的是"后 50 次评估的边际价值"，不是"知识引导 vs 扩充队列"的对照；后者未做，不能在本文中下结论。

**边界二：只有 3 个随机种子。** 种子间标准差在部分数据集上接近甚至超过方法间差值（如 diabetic-retinopathy 的 0.0477），单数据集层面的名次不稳定。方法级结论依赖跨数据集的配对检验，不应据单个数据集的胜负推广。

**边界三：知识层是静态的。** 51 条规则在 10 轮中不更新，地形也只来自相似数据集的离线块，不包含本任务的在线回写。后续版本应实现"规则 + 本任务收缩残差"的在线更新，并做"无知识 / 仅共性 / 共性 + 个性"的三臂消融，把两类知识的增量分开度量。

---

## 8. 新增对比基线：LB-MCTS（未开始）

> **状态：未开始（2026-12-07）。** 本节是实验计划与口径说明，不是结果。 LB-MCTS 的代码已在本项目 `Methods` 框架内实现，并通过冒烟测试；但**尚未在 正式基准上跑任何一组结果**。下面所有表格中的“未开始”均指正式实验未做。

### 8.1 为什么增加这条基线

LB-MCTS（NeurIPS 2026, arXiv:2601.12355）是当前"LLM + BO + 树搜索"路线中最接近 本方案第二阶段工作的对比对象：它同样面临"算法族选择 + 族内精化"，同样用 LLM 做语义提案，也同样用代理模型做定量搜索。把它放进对比，可以回答两个问题：

1. 在**同等 100 次预算**下，本方案的检索/知识引导是否仍优于"在线树搜索 + LLM"；
2. 若不优，差距是来自**预算/算法臂数**，还是来自**实现口径**。

### 8.2 实现状态与两套口径

代码落在 `Methods/_shared/baselines/hpo/LB-MCTS.py`，入口与 RS/BO/AMG 完全同构 （`Methods/LB-MCTS/run.py` + `Config/methods/lb_mcts.yaml`）。当前提供三套口径 （主表 / 22-18 论文验证 / 可选 8 算法参照）：

| 要素 | 论文 | `adapted`（主表用） | `fidelity: paper`（22/18 验证） | 可选 `paper8`（审稿防御） |
| --- | --- | --- | --- | --- |
| 算法数 | 8 | **22 分类 / 18 回归**（本项目空间） | **22 / 18**（同一空间，不过滤） | 按论文 Table 1 过滤到 **8** |
| 评估预算 | 300 | **100**（主表）/ 300（敏感性） | **300** | **300** |
| warmup | 3/算法 | 100 次用 1；300 次用 3 | **3/算法** | **3/算法** |
| GP 核 | Matérn-5/2 × Hamming | **Matérn-5/2 × Hamming**（两个 length_scale 由 GP 拟合） | 同左 | 同左 |
| STM 相似度 | 该算法 GP 核 | **拟合后的 GP 核** | 同左 | 同左 |
| 根节点先验 | 代理模型预测 softmax | **surrogate 先验** | 同左 | 同左 |
| HP 层叶子 | "未完全扩展"节点 | **"未完全扩展"节点** | 同左 | 同左 |
| 回溯奖励 | 相对改进率 | **按论文** | **按论文** | **按论文** |
|  |  | **按论文** | **按论文** | **按论文** |
| LLM | gpt-4o-mini | deepseek-flash（本项目） | 可配置；默认 deepseek | 可配置；默认 deepseek |
| 数据集 | AMLB 104 | 本项目 30 个 v2 数据集（14 分类 / 16 回归） | 同左（10 子集或 30 全量） | 10 子集 |
| 指标 | Balanced Accuracy / MSE | Accuracy / MSE | 同左 | 同左 |

> **关键口径：** 主表和 22/18 的 `fidelity: paper` **都在你自己的完整搜索空间上**运行，**不会**过滤到论文 8 算法。`paper_algorithm_filter=true` 只用于 `paper8` 这个可选参照，回答"论文 8 算法设置下它能不能恢复"；它不是主表。
> ****注意：** LB-MCTS 与 V7 主表使用同一套 **30 个数据集（14 分类 / 16 回归）**， 不再使用早期的 35 数据集口径；所有实验都按 `Config/datasets_benchmark_v2.yaml`中的这 30 个子集执行。
>
> 代码层面，混合核 / GP 核 STM / surrogate 先验 / paper 叶子语义 / 核超参优化 均已实现并通过冒烟测试；但**正式结果尚未产生**。

### 8.3 什么是"8 算法 / 300 子集"，为什么需要（可选）

先把主次说清楚：**主表在你自己的 22/18 搜索空间上跑，不使用 8 算法过滤。**“8 算法 / 300 子集”是一个**可选的审稿防御实验**：

- **8 算法**：论文 Table 1 的 8 个算法（分类用 LogisticRegression，回归用 Ridge）；
- **300 次评估**：论文的预算；
- **子集**：只选 **10 个代表性数据集**（5 分类 + 5 回归），**1 个 seed**；
- **目的**：回答“论文 8 算法设置下，LB-MCTS 能不能恢复”，不进入主表。

它回答的是一个审稿人可能会问的问题：

> "LB-MCTS 在 100 次/22 算法下输，是因为它需要 300 次/8 算法，还是因为实现被 削弱？"

由于实现的四个组件（混合核、GP 核 STM、surrogate 先验、paper 叶子）现在在主表 里也已经是论文口径，这个子集主要隔离的是**预算 + 臂数**两个因素，而不是实现 shortcut。若时间/算力有限，可以只做 22/18 的 300 次敏感性（P0-2），不做 8 算法 子集；但审稿防御会弱一些。

必要性分级：

- 对**主表结论**：不是必需；主表只用你的 22/18 空间；
- 对**审稿防御**：建议做，尤其是审稿人可能质疑“预算/臂数不公平”时；
- 成本：10 数据集 × 1 seed × 300 次，远小于 30×3×100。

### 8.4 最小实验矩阵

| 编号 | 实验 | 数据集 / seed | 预算 | 算法 | 状态 | 目的 |
| --- | --- | --- | --- | --- | --- | --- |
| **P0-1** | 主表：LB-MCTS（adapted） | 30 v2 / 42,43,44 | 100 | 22/18 | **未开始** | 与 RS/BO/AC/AMG/LLM-CASH 同预算对比 |
| **P0-2** | 预算敏感性：LB-MCTS（paper 组件） | 30 v2（或 10 子集）/ 42,43,44 | 300 | 22/18，3 warmup | **未开始** | 证明 100 次下的差距来自预算 |
| **P1-1** | 论文忠实模式：LB-MCTS（paper） | 10 子集 / 42 | 300 | **22/18**，3 warmup | **未开始** | 在你的空间上验证论文实现口径 |
| **P1-1b** | 可选：论文 8 算法设置 | 10 子集 / 42 | 300 | 8，3 warmup | **未开始** | 审稿防御：隔离“臂数”因素 |
| **P1-2** | 消融：pure_bo / pure_llm / fixed_0.5 / no STM / no reflection | 10 子集 / 42 | 100 | 22/18 | **未开始** | 证明树、LLM、STM、反思都是"活的" |
| **P1-3** | 因素拆解：100/22 vs 300/22 vs 300/8 | 10 子集 / 42 | 100/300 | 22/18 或 8 | **未开始** | 分离“预算”与“臂数” |
| **P2-1** | 诊断：每算法观测数、\(p_{BO}\) 轨迹、LLM 调用率、失败率、分配比例 | 随 P0/P1 记录 | — | — | **未开始** | 解释"为什么输/赢" |

优先级：**P0-1 + P0-2 必做**；P1-1 是“在你的空间上验证实现口径”的核心； P1-1b 只是可选审稿防御；P1-2 证明实现不是空壳；P1-3 用于把预算与臂数拆开。 若算力有限，P0-2 可先跑 10 个数据集 × 1 seed。

### 8.5 判定与写作规则

1. **主表只放 100 次**，并明确标注"LB-MCTS（adapted to our search space and 100-eval budget）"。不能写成"论文 LB-MCTS"或"复现 2.16/3.05"。
2. **100 次输了、300 次/22 算法变好**：写"预算不匹配，而不是方法失效"； 这是本方案 sample efficiency 的证据，不是对 LB-MCTS 的贬低。
3. **100 次和 300 次/22 算法都输**：如实报告；此时用 P1-1 证明实现没有被 shortcut 削弱，否则不能下"LB-MCTS 弱"的结论。
4. **300 次/22 算法赢了**：需要重新审视本方案的核心 claim；这是科学风险，越早 发现越好。
5. **不得**把 22 算法/100 次的结果与论文 8 算法/300 次的 2.16/3.05 直接比较； 两者的搜索空间、预算、数据、指标都不同。8 算法/300 次只作为可选的 审稿防御参照（P1-1b），不进入主表。

### 8.6 运行文件与命令

| 用途 | 文件 |
| --- | --- |
| 方法主配置（adapted，22/18） | `Config/methods/lb_mcts.yaml` |
| 论文忠实模式配置（22/18，300 次） | `Config/methods/lb_mcts_paper.yaml` |
| 论文 8 算法设置（可选审稿防御） | `Config/methods/lb_mcts_paper8.yaml` |
| 30 数据集 × 100 次 × 3 seed | `experiences/4.Baseline_Comparison_Results/configs/lb_mcts_30ds_3seeds_b100.yaml` |
| 30 数据集 × 300 次 × 3 seed（22/18，paper 组件） | `.../configs/lb_mcts_30ds_3seeds_b300.yaml` |
| 8 算法 × 300 次 × 10 数据集（可选） | `.../configs/lb_mcts_paper_10ds_300.yaml` |
| 批量冒烟（1 数据集 × 5 次） | `.../configs/lb_mcts_smoke.yaml` |
| 复现说明 | `Methods/_docs/LB-MCTS_复现说明.md` |

```bash
cd <项目根目录>
set -a; source Config/.env.local; set +a

# P0-1
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/lb_mcts_30ds_3seeds_b100.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --preset all --include-llm --confirm-llm-cost --workers 2 --llm-workers 2

# P0-2
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/lb_mcts_30ds_3seeds_b300.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --preset all --include-llm --confirm-llm-cost --workers 2 --llm-workers 2

# P1-1 / P1-3（论文忠实模式）
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/lb_mcts_paper_10ds_300.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --preset pilot --seeds 42 --include-llm --confirm-llm-cost \
  --workers 1 --llm-workers 1
```

### 8.7 未做清单

- [ ] 验证 `fidelity: paper`：混合核（含 length_scale 拟合）、GP 核 STM、surrogate 先验、paper 叶子语义（代码已实现，正式实验未做）

- [ ] P0-1：30 数据集 × 100 次 × 3 seed（adapted，22/18）

- [ ] P0-2：30 数据集（或 10 子集）× 300 次 × 3 seed（22/18，paper 组件）

- [ ] P1-1：10 数据集 × 300 次 × 1 seed（**22/18**，paper 组件）

- [ ] P1-1b：可选，10 数据集 × 300 次 × 1 seed（8 算法，审稿防御）

- [ ] P1-2：pure_bo / pure_llm / fixed_0.5 / no STM / no reflection 消融

- [ ] P1-3：100/22 vs 300/22 vs 300/8 因素拆解

- [ ] P2-1：诊断量（每算法观测数、\(p_{BO}\)、LLM 调用率、失败率、分配比例）

- [ ] 汇总：`aggregate_results.py --kind method --experiment <exp>`

- [ ] 在论文中如实声明：搜索空间、预算、warmup、数据、LLM 与论文的差异

## 9. V8 验证计划（未运行）

> **状态：未运行（2026-12-07）。** 本节是预注册的验证计划，不是结果。V8 的代码与单测已完成，但尚未在正式基准上跑任何一组 LLM 实验。

### 9.1 先做离线回放（不调用 LLM）

利用 V7 已有的 35 数据集 × 3 seeds 的 history 与 prompt，离线复算三件事：

1. **规则证据**：对每条规则统计 A 档/B 档证据，确认 `conflict/supported/insufficient` 的分布；重点核对 iranian-churn 的 `extra_trees|max_features|b2>b3` 等弱冲突是否被标出。
2. **锚点覆盖**：对每轮每个族复算“全历史最优是否可覆盖、最佳可覆盖是谁、是否只剩一参数一档邻居、是否必须让槽”，统计空槽率从 V7 的 43/90（47.8%）降到多少。
3. **一档契约**：扫描 V7 的 30 份 prompt，统计“写 one bucket 但实际桶距离 >1”的数量；V8 应降为 0。

### 9.2 Pilot（5–8 个数据集 × 3 seeds，四臂）

| 臂 | 规则 | 地形锚点 | 族槽位 | 聚合权重 |
| --- | --- | --- | --- | --- |
| A0 | V7 方法（逐字基线） | V7 | V7 | V7 |
| A1 | V8 筛选 + annotate | V7 | V7 | V7 |
| A2 | V8 筛选 + annotate | V8 best-coverable | V8 竞争力 | V7 |
| A3 | V8 筛选 + annotate | V8 best-coverable | V8 竞争力 | V8 相似度×数据集数 |

优先选上一轮 KAMG 输掉/并列的分类数据集（约 8–10 个），回归选 4–6 个。每臂保留旧 prompt 作为 baseline；指标除主指标外，记录空槽率、无效候选率、实例化失败率、每族方向数、候选 mean loss、`source` 分布。

### 9.3 全量（35 数据集 × 3 seeds）

Pilot 确认方向后再跑全量；所有 run 标注 `stage=kamg_cash_v8`、`arm`、prompt hash 与代码版本。旧 V6/V7 结果只作 baseline，不与 V8 混算。跑批前设置 `CUDA_VISIBLE_DEVICES=`，并确认单数据集行数 ≤10 万。

### 9.4 验收口径

- 空槽率 <20%；一档契约违例为 0；规则块字符数较 V7 下降 ≥30%；
- 分类/回归分别报告 top-1、平均名次、配对 Wilcoxon 与 Holm 校正；
- 任何“V8 更好”的结论必须来自配对检验，不能按单数据集胜负下结论；
- 若 A1/A2/A3 与 A0 无显著差异，则如实报告“知识层修复未转化为测试指标”，不把工程修复包装成性能提升。

---

# 附录 A：51 条确认且无条件规则

> **V8 说明**：本附录保留 51 条全集，作为离线候选池与可追溯清单。V8 运行时先按任务过滤（分类 50 / 回归 48），再按竞争族与当前区间筛选，默认每轮渲染 ≤18 条；每条规则的 `rule_id`、`effect_z` 与 `support/agreement` 用于渲染和证据回放。规则表里的 `direction` 字段只是桶类型，不用于排序或判断方向。

规则表共 652 条：547 条 `no_rule`、105 条有结论（70 条 `confirmed`，其中 19 条带条件；35 条 `tentative`）。下列 51 条为 `confirmed` 且无条件，覆盖 12 个算法族，全部进入提示词。字段含义：`Δz` 为跨数据集汇总的效应量中位数（正 = 迁移到右侧区间更好），`支撑` 为验证该规则的数据集数，`一致` 为方向同号比例。

```text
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
  reg_lambda                   [0,204.8) → [204.8,409.6]         Δz=-0.533  支撑=24   一致=1.00
  subsample                        [0,0.2) → [0.2,0.4)           Δz=+0.163  支撑=93   一致=0.78
  subsample                      [0.2,0.4) → [0.4,0.6)           Δz=+0.111  支撑=110  一致=0.72
```

按族统计共 12 族 51 条：adaboost 2、bernoulli_nb 3、catboost 4、decision_tree 2、extra_trees 6、gradient_boosting 5、k_nearest_neighbors 2、libsvm_svc 1、lightgbm 4、mlp 5、random_forest 9、xgboost 8。

# 附录 B：口径说明

1. **数据划分**：test 占 20%，其余 80% 按 75/25 划分为 train 与 val（约 60/20/20）；`split_seed = seed + fold_index`，fold=0；所有方法共用同一划分。
2. **评估口径**：val 用于训练期打分与最终选择，test 只在最终配置上评估一次；最终配置在 train+val 上重新拟合。
3. **单元格**：3 个种子（42/43/44）的均值 ± 样本标准差（ddof=1）；不足 3 个种子标 `†`。
4. **名次**：$1+\#\{v_j > v_i\}$，按 4 位小数显示值计算，并列同名次；主实验的分类在 6 个方法间排名，回归在 5 个方法间排名；消融的排名族另行注明。
5. **显著性**：逐数据集配对 Wilcoxon 符号秩检验，差值为 0 的数据集剔除；Holm 校正只在主实验的基线族内进行（分类 $m=5$，回归 $m=4$），消融对比是单一预设假设，单独报告。
6. **预算**：KAMG-CASH 与五个基线 100 次；消融对照 CASH-CRS 50 次。此不对称在消融一节与运行时间一节中已说明。
7. **复现**：`run_method_comparison.py` 逐（方法，数据集，种子）子进程运行；`aggregate_results.py` 聚合；`compare_kamg_vs_baselines.py` 生成表格。运行需设 `CASH_MODEL_THREADS=1` 与 `CUDA_VISIBLE_DEVICES=""`。
8. **符号口径（V8 统一）**：规则层 $z=(cq-\mu)/\sigma$，$cq$ 高值更优，故 $z$ 越大越好；规则效应量 $\Delta z=z_{\text{right}}-z_{\text{left}}$，正号表示迁移到右侧区间更好。地形边存储的是 $\Delta z=z_{\text{src}}-z_{\text{dst}}$，展示值 $\text{gain}=-\Delta z=z_{\text{dst}}-z_{\text{src}}$，正号表示移动后更好。两个 $\Delta z$ 不是同一个量，不能直接比较符号；规则表 `direction` 只是桶类型，排序与展示一律用 `effect_z`。
9. **知识可靠性口径**：规则的 `support` 是数据集数、`agreement` 是同号比例；地形的 `records` 是扫描密度（同一数据集内的记录数），跨数据集可靠度看 `datasets` 与 `effective_datasets=(Σw)²/Σw²`。V8 的块内权重按 `record_cap` 截断，块间按源数据集相似度 $s_{\text{sim}}$ 加权。