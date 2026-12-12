# Tree-Structured Synergy of Large Language Models and Bayesian Optimization for Efficient CASH（LB-MCTS）论文阅读报告

## 基本信息

- **题目**：Tree-Structured Synergy of Large Language Models and Bayesian Optimization for Efficient CASH
- **简称**：**LB-MCTS**（LLM–BO MCTS；论文未给正式缩写，正文以此指代）
- **作者**：Beicheng Xu、Weitong Qian、Lingching Tung、Yupeng Lu、Bin Cui（通讯作者）
- **单位**：北京大学计算机学院，高可信软件技术教育部重点实验室，北京市软硬件协同人工智能系统重点实验室
- **会议**：**NeurIPS 2026**（第 40 届神经信息处理系统大会）
- **arXiv**：`arXiv:2601.12355v3`（2026-01-18 首次提交，2026-10-14 更新；46 页，含完整附录；cs.LG）
- **代码**：论文与 arXiv 摘要均标注 `Code: https://github.com/PKU-DAIR/open-box`；NeurIPS Checklist 第 5 项称“代码作为补充材料提供”。**核查结论：截至 2026-11-30，open-box 仓库中没有 LB-MCTS 实现；但本地 NeurIPS 补充材料 zip 包含官方实现**（`16814_...Supplementary Material.zip` → `LB-MCTS_codes/`，249 个 py 文件）。详见第五节。
- **阅读版本**：本地 PDF（4,614,572 字节，46 页），正文 + 附录 A/B/C + NeurIPS 检查表
- **命名提醒**：本文 arXiv 源码的主文件名为 `LLMCASH_Nips.tex`（项目内部名 LLMCASH）；它与本项目已有的 **LLM-CASH 基线**（《LLMs as In-Context Meta-Learners》，arXiv:2510.26510）**不是同一篇工作**。写对比表时务必区分，避免同名混淆。
- **一句话**：把 CASH 的优化历史组织成一棵以“算法选择 → 配置初始化 → 配置精化”为路径的 MCTS 树，让 BO 与 LLM 在同一棵树上轮流提案，并用“代理模型可靠度”动态决定下一次由谁提案。

---

## 零、结论速览（TL;DR）

| 维度 | 结论 |
|---|---|
| **要解决的问题** | CASH 的搜索空间是分层、条件化、高维的；现有 LLM 优化器把不同算法的历史压平成一段文本，产生跨算法噪声，且缺乏显式的探索-利用机制 |
| **核心做法** | 树状态 = 共享优化轨迹；根节点用 PUCT 选算法；每个算法维护独立 GP；BO 用 EI 提案；LLM 用 PUCT 选“基础配置”并按 WARMUP / EXPLORATION / EXPLOITATION 三种指令提案；用 Kendall τ 估计 GP 可靠度，动态切换 BO/LLM |
| **主要结果** | 104 个 AMLB 数据集、300 次评估：验证集平均名次 **2.16**（次优 RB 3.49），测试集 **3.05**（次优 RB 4.43）；LLM 调用约 107/300 次；API 成本约 **$0.127/任务**（LLAMBO 为 $0.860） |
| **理论** | 定理 3.1“全局收敛”依赖未写进陈述的假设 A.1（根节点把 Ω(T) 预算分给最优分支）；证明的实际引擎是“ε>0 时 BO 被无限次选中 + BO 收敛假设”，严格说只能得到 in-probability 而非 a.s.；**并未证明 LLM 或树结构带来加速** |
| **源码** | **公开仓库没有，但 NeurIPS 补充材料有官方实现**。本地 `16814_...Supplementary Material.zip` 内含 `LB-MCTS_codes/`（249 个 py 文件，`LLMMABOptimizer` + `MCTSTree` + `ChangePathPareto` + ReAct prompt + 8 个基线脚本）。`open-box` 仍只是 BO 组件库 |
| **复现难度** | **中等偏高，但远低于从零实现**。A 档（单数据集跑通）约 1–2 人日；B 档（接入本项目 35 数据集、100 次预算）约 3–5 人日；C 档（复现论文 104 数据集主表）不建议——论文未给完整数据集清单，代码内置名单只有 95 个且与论文 104 不符 |
| **真实贡献排序** | 大规模实证（104 数据集 × 9 方法 × 300 次） > 系统整合（树 + BO + LLM + 记忆 + 切换） > 单点方法新意（多数组件已有先例） > 理论 |
| **对本研究** | 直接竞争基线，也是“算法族选择”问题最值得借鉴的工程范式；但在 100 次评估预算、约 20 个算法的本项目设定下，其“每算法 3 次 warmup”会吃掉大半预算，必须裁剪后才能公平比较 |

---

## 一、问题定位与核心思想

### 1.1 CASH 的形式化

给定候选算法集合 $\mathcal{A}=\{A_1,\dots,A_K\}$，每个算法 $A_i$ 有各自的超参空间 $\Lambda_i$，数据划分为 $\mathcal{D}_{train},\mathcal{D}_{val}$，CASH 求

$$
(A^*,\lambda^*)=\arg\max_{A_i\in\mathcal{A},\ \lambda\in\Lambda_i} F\big(A_i(\lambda,\mathcal{D}_{train}),\mathcal{D}_{val}\big). \qquad (1)
$$

关键在于：**$\Lambda_i$ 是条件子空间**——选了 XGBoost 之后，SVM 的 `C`、`gamma` 根本不活跃；反之亦然。因此 CASH 同时包含“选哪个算法族”和“在该族内怎么调参”两个层级。

### 1.2 论文对现有方法的诊断：三个挑战（C1–C3）

| 挑战 | 论文的表述 | 实质 |
|---|---|---|
| **C1 上下文利用效率** | 不同算法的历史互不迁移，但现有方法把 best/recent/全部历史不加区分地塞进 prompt | 跨算法噪声 + token 浪费；本质是**检索粒度**问题 |
| **C2 探索-利用权衡** | CASH 需要双层权衡：算法之间选哪个、算法内部去 promising 区还是未探索区 | 现有 LLM 方法没有显式机制，早熟收敛 |
| **C3 与 BO 的有效协同** | 现有混合方法只交换“扁平历史”，或用固定阈值/固定比例切换 | 缺少一个能同时容纳 BO 与 LLM 轨迹的**结构化状态** |

论文把三者归因于同一个根因：**没有一个结构化的状态来表示分层 CASH 轨迹**。于是 LLM 看到的永远是扁平、嘈杂的历史，BO 与 LLM 的交互退化为启发式交替。

### 1.3 与既有路线的谱系关系（必须看清的一点）

| 路线 | 代表 | 算法选择 | 算法内代理模型 | 历史组织 | LLM 角色 |
|---|---|---|---|---|---|
| 纯 BO / CASH | SMAC、Auto-WEKA | 把算法当类别超参联合搜 | 全局代理 | 扁平 | 无 |
| 多样性 BO | OptDivBO | 同上 | 全局 | 扁平 | 无 |
| Bandit + 局部代理 | **RB（Rising Bandit）** | Bandit 淘汰臂 | **每算法局部代理** | 扁平 | 无 |
| MCTS + BO | **MOSAIC** | MCTS/UCB | **全局 RF 代理** | 树（算法层） | 无 |
| 纯 LLM | OPRO、LLAMBO | prompt 内隐式 | 无 | 扁平文本 | 唯一提案者 |
| LLM+BO 混合 | BORA、BOPRO、SLLMBO | 固定阈值/比例 | 有 | 扁平 | 提案或提示优化 |
| **LB-MCTS** | 本文 | **根节点 PUCT** | **每算法 GP** | **完整轨迹树** | **提案 + 反思 + 记忆** |

这张表很重要：**“每算法局部代理”不是本文首创（RB 已有），“MCTS 做算法选择”也不是（MOSAIC 已有）**。本文真正新增的是：

1. 把 **HP 精化节点也纳入树**，使一次“算法 → 初始配置 → 多步改进”的完整轨迹成为可检索、可回溯的状态；
2. 让 **LLM 在树上做 PUCT 选基座节点**，并按 directive 决定“探索/利用/预热”，而不是在扁平历史上自由发挥；
3. 用 **代理模型可靠度（Kendall τ）动态切换** BO/LLM，而不是固定 50:50 或固定方差阈值；
4. 用 **Selective Tuning Memory（STM）** 把“相似起点 + 高收益”的历史尝试按 Pareto 前沿检索出来。

> **判断**：这是一篇“系统整合 + 大规模实证”型论文，而不是单点算法突破。它的价值主要在于把若干已知组件组织成一个可运行、可消融、成本可控的整体，并用 104 个数据集证明了整体有效。

### 1.4 一个容易被忽略的表述问题：这里的“MCTS”没有 rollout

经典 MCTS 的四阶段是 Selection → Expansion → **Playout/Simulation** → Backpropagation。本文的“Playout”是**真实训练并评估一个配置**（第 29 行：`Evaluate A_i with λ_new on D`），不是从节点开始做随机模拟。因此：

- 它**没有 lookahead/planning**，不能“先试算再决定”；
- 它本质上是一棵 **PUCT 引导的、节点即真实试验的搜索树**（更接近 best-first tree search / 异步 MCTS），树的作用是**组织历史与分配预算**，不是模拟未来。

这不否定方法价值（消融显示树结构确实比扁平历史好），但阅读时应把“MCTS”理解为“结构化搜索状态”，而不是 AlphaGo 式的树规划。

---

## 二、方法拆解

### 2.1 树结构：三类节点、三类动作

**节点**（Figure 1）：

| 节点 | 含义 | 维护的统计量 |
|---|---|---|
| $s_{root}$ | CASH 初始状态，包含全部候选算法 | $N_s, R_s, y^{max}_s$ |
| $s_{algo}$ | 某个算法 $A_i$ 的子问题（其超参空间 $\Lambda_i$） | 同上 |
| $s_{hp}$ | 一个具体配置 $\lambda$ 及其验证指标 $y$ | 同上 + 配置 + 反思文本 $\rho$ |

每个节点保存：访问次数 $N_s$、累计奖励 $R_s$、子树历史最优 $y^{max}_s$（以及 HP 节点的配置、性能、反思）。

**动作**：

| 动作 | 转移 | 语义 |
|---|---|---|
| $a_{sel}$ | $s_{root}\to s_{algo}$ | 选一个算法，把搜索限制在其子空间 |
| $a_{init}$ | $s_{algo}\to s_{hp}$ | 生成该算法的初始配置（LLM WARMUP 或 BO 随机搜索） |
| $a_{opt}$ | $s_{hp}\to s'_{hp}$ | 以某个已有配置为基础，提出改进配置 |

**一条轨迹** = 从根出发的节点/动作序列：选算法 → 初始化 → 反复精化。CASH 因而被重写为“找一条使最终配置验证性能最大的轨迹”。

**回溯奖励**（对路径上每个祖先 $s$，在更新 $y^{max}_s$ 之前）：

$$
r_s=\frac{[y_{new}-y^{max}_s]^+}{|y^{max}_s|},\qquad
N_s\leftarrow N_s+1,\quad R_s\leftarrow R_s+r_s,\quad
y^{max}_s\leftarrow\max(y^{max}_s,y_{new}). \qquad (\star)
$$

即“相对当前子树最优的**相对提升率**”，只奖励正向改进。这个设计使 $R_s/N_s$ 成为“该子树持续改进的趋势”，而不是绝对性能。

> **实现注意**：分母用了 $|y^{max}_s|$。首次访问时 $y^{max}_s=-\infty$，必须先初始化再计算；若指标可能为 0（如 accuracy=0）或负值（如未取负的 MSE），该式会退化或除零。论文未给处理方式。

### 2.2 算法选择：根节点 PUCT

每轮从根开始，用 PUCT 在 $K$ 个 Algo 子节点中选一个：

$$
\arg\max_{s_i\in C(s)}\Big[Q(s_i)+c_{puct}\,P(s_i)\frac{\sqrt{N_s}}{1+N_{s_i}}\Big], \qquad (2)
$$

其中 Algo 节点的价值被定义为**乘法形式**：

$$
Q(s^i_{algo})=\tilde y^{max}_{s^i_{algo}}\Big(1+\frac{R_{s^i_{algo}}}{N_{s^i_{algo}}}\Big). \qquad (4)
$$

- $\tilde y^{max}$ 是子树最优性能按**全局观测范围**做 min–max 归一化后的值；
- $R/N$ 是平均相对改进率；
- 乘法形式意味着：既看“当前最好”，也看“是否还在持续变好”。

> **量纲问题**：\(R/N\) 是相对改进率，理论上无上限，因此 \(Q\) 可以远大于 1；而 PUCT 的 \(c_{puct}=\sqrt2\) 通常是按 \(Q\in[0,1]\) 校准的。若某算法连续大幅改进，\(Q\) 会支配探索项，根节点可能过度锁定该算法。论文没有对 \(Q\) 做裁剪或归一化，这是一个实现时必须自己决定的点。

**算法先验**：对每个算法从 $\Lambda_i$ 均匀采样 $n_s=100$ 个配置，用该算法的代理模型 $f_i$ 预测，取归一化均值 $\bar v_i$，再 softmax：

$$
P(s^i_{algo})=\frac{\exp(\bar v_i)}{\sum_k \exp(\bar v_k)}.
$$

> **论文未交代的起点问题**：$t=0$ 时每个 $f_i$ 都没有训练数据，$\bar v_i$ 无法计算。合理实现应退化为均匀先验或以默认配置的性能作先验，但论文没有写。这是复现时必须自己决定的第一个细节。

### 2.3 BO 提案器：每算法一个 GP

**代理模型**：每个算法 $A_i$ 维护独立 GP $f_i$，训练集是该 Algo 子树内的全部 $(\\lambda,y)$。协方差为混合核：

$$
k(\lambda,\lambda')=k_\nu(\lambda_{cont},\lambda'_{cont})\times k_{cat}(\lambda_{cat},\lambda'_{cat}), \qquad (3)
$$

连续维用 Matérn-5/2，类别维用 Hamming 核。分开建模的好处是利用“算法间超参空间不相交”把高维联合问题降成多个低维子问题。

**候选池**（两种来源）：

1. **随机采样**：从 $\Lambda_i$ 均匀采样——对应 $a_{init}$，直接挂在 Algo 节点下；
2. **局部采样**：把子树中每个 HP 节点当作基座配置，在其邻域做小扰动——对应 $a_{opt}$，挂在对应 HP 节点下。

**选择**：用 EI 对候选池打分，取最高者。扩展动作类型由候选来源决定。

> **实现注意**：局部扰动的“小”没有定义（扰动比例、整数/类别如何扰动、条件约束如何保持）；EI 需要 GP 后验均值/方差，样本很少时数值不稳。论文未给这些工程细节。

### 2.4 LLM 提案器：树上选基座 + 指令化生成

**选择**：从 Algo 节点开始，继续用 PUCT（式 2 与式 4）在 HP 子树内下行，直到遇到“LLM 尚未完全扩展”的节点 $s_{base}$；此处对所有子节点给均匀先验。

**叶节点判定**：

- Algo 节点在生成 $n_w=3$ 个 WARMUP 初始配置前视为叶；
- HP 节点只有在 **EXPLORATION 与 EXPLOITATION 各执行过一次**后才算完全扩展，否则仍是叶。

**扩展**：给定基座配置 $\lambda_{base}$，构造四段式 prompt 并调用 LLM：

$$
(R,\lambda_{new})=\mathrm{LLM}\big(\psi,\ \mathcal{M}_i(s_{base}),\ \lambda_{base},\ d\big), \qquad (5)
$$

四要素：

1. **任务描述 $\psi$**：任务类型、样本数、特征数、优化指标；
2. **Selective Tuning Memory $\mathcal{M}_i(s_{base})$**：同算法子树中的信息性历史尝试；
3. **基础配置 $\lambda_{base}$**：本次要修改的起点（初始化时为空）；
4. **优化指令 $d$**：`WARMUP` / `EXPLORATION` / `EXPLOITATION`。

三档指令的措辞（附录 B.1）：

| 指令 | 触发场景 | 给 LLM 的话 |
|---|---|---|
| **WARMUP** | 扩展 Algo 节点，生成初始配置 | 从零提出一个有前景、且与已有尝试不同的配置；兼顾新颖性与有效性 |
| **EXPLORATION** | 在 HP 节点上探索未知区域 | 大胆修改，引入多样性，去发现潜在高性能区域 |
| **EXPLOITATION** | 在 HP 节点上局部精化 | 做小幅、增量式调整，把基座配置推向更优 |

**Playout + 反思**：新配置评估得到 $y_{new}$ 后，除 WARMUP 外，再调用一次 LLM 做反思：

$$
\rho_{new}=\mathrm{LLM}\big(\psi,\ \mathcal{M}_i(s_{base}),\ \lambda_{base},y_{base},\lambda_{new},y_{new}\big). \qquad (6)
$$

反思要求“定量、结构化、可复用”：先与历史对比定位（Triage & Compare），再归因哪个参数变化导致结果（Attribute & Synthesize），最后给一段高置信度的 `Reflection Summary` 存入节点。反思的目的不是解释单次试验，而是为后续扩展提供**语言化的方向信号**（受 Reflexion 启发）。

**BO / WARMUP 的程序化反思**（附录 B.3）：BO 局部搜索没有 LLM 反思，用固定规则拼接：

```
Bayesian Local search performed; Changed parameters:
learning_rate: 4.049957e-02 -> 4.000687e-02, n_estimators: 217 -> 231.
Performance improved from 0.5846677 to 0.59120365.
```

WARMUP 与 BO 随机搜索则记为 `"Warmup configuration."` 并附 `Initial performance: ...`。

> **实现注意**：prompt 明确要求输出 `Thought:` + `Action: {JSON}`。但论文**没有给出任何输出合法性校验、越界裁剪、类别值修复或重试策略**。在 45 维、含类别/整数/log 尺度的空间里，这是复现时最容易出问题的地方。附录 B.4 展示的是一条“一次成功”的 cmc 轨迹，不能代表真实失败率。

论文在可读性上做得较好的两点：附录 A.3 / Figure 8 给出了 Adult 数据集上**实际生成的一棵树**（可以看到每个 Algo 节点下的第一个叶子是 warm-start，之后 BO 局部搜索与 LLM 探索/利用交替）；附录 B.4 给出了 cmc 上**完整的 prompt → 输出 → 反思 → 再输出**执行轨迹。这两份材料比伪代码更能帮助实现者对齐行为。

### 2.5 Selective Tuning Memory（STM）

**动机**：不同算法的历史互不迁移，先按算法隔离；在同一算法内，还要同时检索“起点相似”和“结果好”的尝试。

**Episode 定义**：把子树中每条父子转移视为一次优化尝试

$$
e=(\lambda_p,y_p,\lambda_c,y_c,\rho_c),
$$

即父配置、父性能、子配置、子性能、子节点反思。

**相似度**：用该算法的 GP 核 $k(\lambda_p,\lambda_{base})$ 度量历史起点与当前基座的相似度；初始化尝试（父节点是 Algo 节点）相似度记为 $-\infty$。

**Global Memory**：对所有历史尝试，在二维目标 $(k(\cdot,\lambda_{base}),\ y_c)$ 上取 **Pareto 非支配集**——既相似又高性能的尝试。

**Local Memory**：从 Algo 根到 $s_{base}$ 的祖先路径上的全部尝试，保留“怎么走到这里”的轨迹。

**最终记忆**：$\mathcal{M}_i(s_{base})=M_{global}\cup M_{local}$。

> **实现注意**：论文正文说取 Pareto 前沿，prompt 示例却写 “Top-k High-Performing & Similar Historical Trials”；前沿大小没有上限，可能随试验数增长而撑爆上下文。相似度又依赖 GP 核超参，而 GP 是周期性重拟合的——**核参数变化会让同一段历史的相似度随时间漂移**，论文未讨论。

### 2.6 动态提案器选择：用代理模型可靠度做“平滑交接”

核心直觉：数据少时 LLM 的语义先验更有用；数据多时 GP 更可靠。于是为每个算法维护一个 BO 选择概率：

$$
p^i_{BO}=\max\Big(\epsilon,\ \frac{\tau_i+1}{2}\Big),\qquad \epsilon=0.05,
$$

其中 $\tau_i$ 是该算法子树上 GP 的 **Kendall 秩相关系数**：对局部数据做 k-fold 交叉验证，在验证折上比较预测排序与真实排序。每次新增 5 个观测（$|D_i|\bmod 5=0$）重算一次；初始 $p^i_{BO}=\epsilon$。每轮以 $p^i_{BO}$ 选 BO，否则选 LLM。

论文报告的实际轨迹（Figure 6，104 数据集平均）：

- $N<25$：$p_{BO}<0.3$，主要靠语义先验；
- 约 50 次：$p_{BO}\approx 0.5$，进入交接；
- 100 次以后：稳定在 **0.6–0.8**，不同算法略有差异（反映景观平滑度）；
- 平均而言，LLM 提案器在 300 次中被选中 **107 次**。

> **实现注意**：k-fold 的 $k$ 未给；每次重算要拟合 $k$ 个 GP，开销不小；小样本（$<k$）时 Kendall τ 方差极大，$p_{BO}$ 会抖动。$\epsilon=0.05$ 保证 BO 永远有机会，是理论收敛的关键，但也意味着即使 LLM 明显更好，仍有 5% 的 BO 注入。

### 2.7 算法总流程（Algorithm 1 走查）

```
输入: 数据 D, 算法集合 A 及空间 {Λ_i}, 预算 T
初始化: 根 + K 个 Algo 子节点; 每算法 D_i=∅, GP f_i, episode 集 E_i, p_BO=ε
for t = 1..T:
  1) 根节点 PUCT 选 Algo 节点 s_algo（式 2/4，先验由 f_i 采样预测得到）
  2) 若 |D_i|>0 且 |D_i| mod 5 == 0: k-fold CV 估 τ_i, 更新 p_BO
  3) 采样 z ~ Bernoulli(p_BO)
  4) if z==1:  BO 提案
       候选池 = 随机采样 ∪ 局部扰动; EI 选最优
       随机来源 → a_init（挂 Algo 节点）; 局部来源 → a_opt（挂基座 HP 节点）
     else:     LLM 提案
       PUCT 下行的基座 s_base; 构建 STM; 选 directive;
       LLM 生成 (R, λ_new); 父节点 = s_base
  5) 评估 λ_new 得 y_new
  6) 反思: BO → 程序化摘要; LLM → LLM 反思（WARMUP 除外）
  7) 新建 HP 节点 (λ_new, y_new, ρ_new), 加入 episode 集与 D_i, 周期性重拟合 f_i
  8) 回溯: 对根到新节点路径上的每个 s 更新 N_s, R_s, y_max_s
输出: 历史最优 (A*, λ*)
```

### 2.8 超参数与论文未写清的实现点

**论文明确给出的**：

| 项 | 值 | 出处 |
|---|---|---|
| 评估预算 | 300 次/数据集 | §4.1 |
| LLM 后端 | `gpt-4o-mini-2024-07-18` | §4.1 |
| 根先验采样数 $n_s$ | 100 | §4.1 |
| PUCT 探索常数 $c_{puct}$ | $\sqrt{2}$ | §4.1 |
| WARMUP 次数 $n_w$ | 3/算法 | §3.3.2 |
| BO 概率下限 $\epsilon$ | 0.05 | §3.3.3 |
| 重算 τ 的间隔 | 每 5 个观测 | §3.3.3 |
| 数据划分 | 60/20/20 | §4.1 |
| 指标 | Balanced Accuracy / MSE | §4.1 |
| 搜索空间 | 8 算法，45/46 维 | §4.1/表 1 |
| BO 组件 | OpenBox 0.8.1 | §4.1 |
| 硬件 | 24 核 AMD EPYC 7702P，80G | 附录 C.3 |

**论文没有写、复现必须自己决定的**（按影响排序）：

1. **初始算法先验**：GP 无数据时 $P(s_{algo})$ 怎么算？
2. **HP 层 PUCT 的 Q 值**：式 (4) 是为 Algo 节点写的，HP 节点用同一个公式，还是用 $R/N$ / 归一化最优？
3. **directive 的选择顺序**：HP 节点同时缺 EXPLORATION 和 EXPLOITATION 时，先做哪个？按什么规则？
4. **BO 随机初始化是否计入 $n_w=3$**：论文说 Algo 节点在“产生 3 个 WARMUP”前是叶，但 BO 随机搜索也产生初始化节点。
5. **LLM 输出约束**：越界、类别值不合法、条件不满足、JSON 解析失败时，裁剪/修复/重试/丢弃？
6. **k-fold 的 k**：Kendall τ 用几折？最小样本量？
7. **Pareto 前沿的截断**：全量前沿还是 top-k？k 是多少？
8. **局部扰动的尺度**：连续/整数/类别/log 尺度各怎么扰动？条件超参怎么保持活跃？
9. **失败试验**：评估超时/OOM 时是否入树、奖励记多少？
10. **MSE 的方向**：论文统一写“最大化 F”，但回归用 MSE（越小越好），是否取负？在哪里取？
11. **tie-breaking**：PUCT 同分、EI 同分时怎么选？
12. **反思使用的记忆**：反思考核的是提案前的 STM，还是包含本次新试验的更新后记忆？
13. **AdaBoost 的内部超参名冲突**：搜索空间里 AdaBoost 有一个名为 `algorithm` 的超参（`SAMME` / `SAMME.R`），而 CASH 的外层算法选择键在本项目中是 `__choice__`。若 prompt/解析不做命名空间隔离，LLM 输出的 `"algorithm"` 可能被误当成外层算法，覆盖族选择。实现时应统一成 `adaboost__algorithm` 之类的键。
14. **WARMUP 的 prompt 自相矛盾**：WARMUP 指令要求 LLM“分析历史数据以平衡新颖性与有效性”，但按论文 (ii)(iii)，初始化扩展时 STM 与基座配置都是空的——LLM 没有历史可分析。是否给 WARMUP 也注入算法级 top-k 历史，论文未说。
15. **回归 prompt 未参数化**：附录 B.1 的模板硬编码 “classification task”；回归任务必须替换任务类型、指标（MSE）、目标统计，论文只展示了分类示例。
16. **失败/重复试验的计数**：评估失败、NaN、超时、\(\lambda_{new}=\lambda_{base}\)、重复配置是否入树、是否进 \(D_i\)、是否计入 300 次预算，均未说明。
17. **OpenBox 版本锁定**：论文用 0.8.1，而仓库已发布 0.9.0（2026-03）；`build_gp` / `HammingKernel` 等接口在版本间有变化，复现必须锁定 0.8.1。

这 12 条不是吹毛求疵：它们直接决定“照着论文写”能否跑出同样的曲线。论文的伪代码质量在同类工作中算好的，但仍停留在“方法骨架”而非“可执行规格”。

---

## 三、理论分析：条件性的收敛保证

### 3.1 定理陈述

**定理 3.1（Global Convergence）**：若 BO 选择概率有下界 $\epsilon>0$，则当迭代数 $T\to\infty$ 时，

$$
\lim_{T\to\infty}\Big(F(\lambda^*)-\max_{t=1}^{T}F(\lambda_t)\Big)=0. \qquad (7)
$$

> **陈述与证明的前提不一致**：定理 3.1 的正文只写了“BO 选择概率有下界 $\epsilon>0$”这一个条件；但证明的第一步是“By Assumption A.1, $N^*(T)=\Omega(T)$”。也就是说，**定理陈述省略了根分配假设 A.1**，而它恰恰是证明的关键前提。这个细节在阅读时应特别注意。

**定理 A.5（有限时间全局简单 regret）**：在假设 A.1–A.3 下，以至少 $1-\exp(-\epsilon N^*(T)/8)$ 的概率，

$$
S^{Global}_T\le \min\Big\{\frac{C_{LLM}}{N^*(T)^\alpha}+\Delta_{inf},\ C_{EI}(D^{LLM}_q)\,r_{EI}(M^*(T))\Big\}. \qquad (10)
$$

### 3.2 三个假设的实际含义

| 假设 | 内容 | 性质 |
|---|---|---|
| **A.1 有限时间根分配** | 存在确定性预算 $B_i(T,\rho)$，使“根节点价值排序违反次数”以概率 $1-\rho$ 被控制；据此推出最优分支访问数 $N^*(T)=\Omega(T)$（或最坏 $\Omega(\sqrt T)$） | **实质性假设**：把“PUCT 能正确分配预算”当作前提；$B_i$ 没有闭式，依赖噪声集中不等式 |
| **A.2 有限时间 BO regret** | 在最优分支上，EI 的简单 regret 满足 $S^{BO|LLM}_m\le C_{EI}(D^{LLM}_q)r_{EI}(m)$，warm-start 只影响常数 $C_{EI}$ | 借用 Bull (2011) 的 EI 收敛率；warm-start 常数数据依赖，未刻画 |
| **A.3 LLM 提案质量** | $S^{LLM}_n\le C_{LLM}n^{-\alpha}+\Delta_{inf}$，即幂律下降但有不可约下界 | 现象学假设；$\Delta_{inf}$ 承认 LLM 单独无法收敛 |

### 3.3 证明链条

1. 由 A.1，$N^*(T)=\Omega(T)$；
2. 由 $\epsilon>0$，引理 A.4 用 Chernoff 界证明最优分支上的 BO 次数 $M^*(T)\ge \epsilon N^*(T)/2$，失败概率指数小；
3. Borel–Cantelli ⇒ $M^*(T)\to\infty$ a.s.；
4. 由 A.2，$r_{EI}(M^*(T))\to0$，BO 项收敛；
5. 全局 regret ≤ min(LLM 项, BO 项)，故收敛。∎

### 3.4 评价：骨架成立，但“almost surely / Ω(T) / 加速”三点超出实际证明

**站得住的部分**：

- 引理 A.4 的 Chernoff 论证正确：自适应概率 $p_j\ge\epsilon$ 的伯努利变量被独立同分布 $\mathrm{Bern}(\epsilon)$ 随机占优，尾部界 $ \exp(-\epsilon N^*/8)$ 成立（随机停时条件化有轻微 rigor 瑕疵，可修补）；
- “只要 BO 以正概率被无限次选中，且 BO 本身收敛，则整体收敛”——这个逻辑是对的（因为全局 regret ≤ min(LLM 项, BO 项)）；
- 即使根分配退化为 $\Omega(\sqrt T)$，$M^*(T)\to\infty$ 仍成立，收敛性不受影响（只是速率变差）。

**严格性问题**：

1. **“almost surely”没有被证明**。A.1 只对每个固定的 horizon $T$ 给概率 $\ge 1-\rho$，$\rho$ 不随 $T$ 变化、失败概率不可和。Borel–Cantelli 能用在计数事件 $ \exp(-\epsilon N^*(T)/8)$ 上（因为 $N^*(T)=\Omega(T)$ 时可和），但**不能用在 A.1 的前提本身**。严格结论只能写成“以概率 $\ge 1-\rho$ 收敛 / in probability”；要 a.s.，需要 $\sum_T \rho_T<\infty$ 并同时控制 $B_i(T,\rho_T)$ 的增长，论文两者都没给。
2. **“$N^*(T)=\Omega(T)$”需要 $B_\Sigma(T,\rho)=O(\sqrt T)$**，这不是定理条件；若 $B_\Sigma=\Theta(T)$，作者自己承认只能得到 $\Omega(\sqrt T)$。不过收敛只需 $N^*(T)\to\infty$（不需 $\Omega(T)$），所以结论对分配速率鲁棒——真正的内容只是“最优分支被访问无穷多次”。
3. **$C_{EI}(D^{LLM}_q)$ 的“沿轨迹有界”是断言**：warm-start 集随 $q$ 增长，其有界性未证；$C_{LLM},\alpha,\Delta_{inf}$ 全是自由常数。Corollary A.6 的预算表达式是这些自由常数的代数重排，作者自己注明 Eq. (11) 只是 nominal ratio、不是 hitting-time 之比。

**被高估的部分**：

1. **A.1 把要证明的东西假设掉了**。PUCT 的核心作用就是“把预算分配给最优分支”；定理却以“分配已经正确（或违反次数可控）”为前提。这不是循环论证，但使定理变成**条件性结论**：它保证的是“在树分配不坏的前提下，BO 兜底能收敛”，而不是“LB-MCTS 这个算法能收敛”。
2. **LLM 与树结构没有进入收敛性证明的引擎**。定理的引擎是“$\epsilon>0$ 的 BO + A.2”。把 LLM 换成任意提案器、把树换成扁平结构，只要保留 5% BO，证明照样成立。论文说“inherits BO's convergence guarantee while leveraging LLMs for acceleration”，前半句成立，**后半句的“acceleration”没有被证明**——A.2 的常数 $C_{EI}(D^{LLM}_q)$ 没有被假设比无 warm-start 更小，A.3 的幂律衰减是现象学假设；2.37× 是实测经验值（附录 A.2 的 Theoretical–Empirical Alignment），不是定理推论。
3. **A.3 的 $\Delta_{inf}$ 是一个诚实的“认输”**：它承认 LLM 单独有不可约误差；定理靠 min 结构让 BO 项兜底。这反而说明 LLM 的价值是“早期加速/常数改善”，而非“保证收敛”。若去掉 BO 只留 LLM，$\Delta_{inf}>0$ 会把 regret 钉在下界——纯 LLM 不收敛。
4. **per-algorithm GP 的“降维优势”没有形式化支撑**：正文只有一句“利用不相交空间降维、比全局代理更精确”。唯一能写出的形式论证是 A.2 的 $d^*$：分支维度小于全局维度会让 $r_{EI}=m^{-1/d^*}$ 衰减更快；但每分支样本 $m\approx T/K$ 被摊薄，收益与数据稀释相互抵消，论文没有比较。更关键的是，**RB 本身就使用每算法局部代理**（附录 C.3），所以这条理由无法把 LB-MCTS 与 RB 在理论上区分开；MOSAIC 用的是全局 RF，模型类不同，更无 rate 对照。
5. **有限时间界很松**：$C_{LLM},C_{EI},\Delta_{inf}$ 都不可估，A.1 的 $B_i(T,\rho)$ 也没有显式形式；因此定理 A.5 更像一个“结构化的 regret 分解”，不能用来预测实际需要多少次评估。

> **可直接写进综述的判断**：定理 3.1 的本质是“若根节点以正概率无穷次访问含全局最优的分支、且该分支内 BO 被正比例选中，则 incumbent 收敛”——即把 BO 的一致性套上 MCTS 外壳，并把“根节点能正确分配预算”当作前提。它是**条件性/解释性框架**，不是 LB-MCTS 新机制的收敛定理，更不能作为方法优越性的证据。

> **结论**：理论贡献应定位为“**不破坏 BO 收敛性的安全保证 + 一个可解释的 regret 分解框架**”，而不是“证明了树/LLM 的优越性”。对做方法的人来说，这一段可以读，但不必当成强支撑；真正支撑论文的是第 4 节的大规模实验。

---

## 四、实验分析

### 4.1 实验设置

| 项 | 设置 |
|---|---|
| 数据集 | AMLB：71 个分类 + 33 个回归 = **104 个任务** |
| 数据划分 | 60% 训练 / 20% 验证 / 20% 测试 |
| 指标 | 分类 Balanced Accuracy；回归 MSE |
| 预算 | 每个方法 **300 次配置评估**（以评估次数计，不以墙钟计） |
| 搜索空间 | 8 个算法：AdaBoost、Random Forest、Extra Trees、Gradient Boosting、Logistic Regression/Ridge、LightGBM、CatBoost、XGBoost；分类 45 维（37 连续 + 8 类别），回归 46 维 |
| BO 组件 | OpenBox 0.8.1（GP、EI、采样） |
| LLM | gpt-4o-mini-2024-07-18（所有 LLM 基线统一） |
| 基线 | SMAC、OptDivBO、RB、MOSAIC、OPRO、LLAMBO、BOPRO、BORA（共 8 个） |
| 硬件 | 24 核 AMD EPYC 7702P，80G 内存 |

**基线实现的关键公平性处理**（附录 C.3）：

- 所有 LLM 基线统一给 **3 个 LLM 生成的初始配置/算法**（与 LB-MCTS 的 WARMUP 对齐），避免“LB-MCTS warm-start 更好”的质疑；
- 纯 BO 基线走各自原生初始化；
- OPRO 只看 top-20 历史；LLAMBO 每轮 30 次 API 调用；BORA 用后验方差阈值切换；BOPRO 用 BO 优化 prompt 指令。

这个处理总体上是在**削弱 LLM 基线**（给它们更少的迭代轮次/更小的历史），但给了它们相同的 warm-start。对 LB-MCTS 最有利的对照——**同样 300 次预算、同样 warm-start、但只保留 BO 或只保留 LLM 的树结构变体**——放在了 10 数据集消融里，而不是 104 数据集主实验。

**10 个消融数据集**（表 4，OpenML ID 可用于外部核对）：

- 二分类：`ada` (190411)、`blood-transfusion` (359955)、`sylvine` (359972)、`qsar-biodeg` (359956)
- 多分类：`cmc` (359959)、`GesturePhaseSegmentation` (359970)、`connect-4` (359977)
- 回归：`house_prices_nominal` (359951)、`pol` (359946)、`quake` (359930)

样本量 748–67,557，特征数 3–79，任务类型分布与 104 个主实验集对齐；300 次评估时该子集与全集的九方法排名 Spearman 0.971 / Kendall 0.930（表 5）。

### 4.2 主结果

**验证集平均名次（Figure 3a，300 次后）**：

| 方法 | 平均验证名次 |
|---|---|
| **LB-MCTS** | **2.16** |
| RB | 3.49 |
| OptDivBO | 4.93（正文） |
| LLAMBO | 5.27（正文；LLM 基线中最好） |
| BORA | 6.07（正文） |
| OPRO / BOPRO | 5.7–6.6 区间（正文称 LLM 基线最终落在 5.27–6.63） |
| SMAC / MOSAIC | 正文未逐一给出验证名次，见 Figure 3a |

> 不要把这里的验证名次与 Figure 3b 的测试名次混用：MOSAIC 的 4.72、SMAC 的 4.86 等是**测试集**数字。

**测试集名次（Figure 3b，CD 图）**：

| 方法 | 平均测试名次 |
|---|---|
| **LB-MCTS** | **3.05** |
| RB | 4.43 |
| MOSAIC | 4.72 |
| SMAC | 4.86 |
| OptDivBO | 4.96 |
| LLAMBO | 5.46 |
| BORA | 5.75 |
| OPRO | 5.76 |
| BOPRO | 6.02 |

关键观察（论文的叙述）：

- LLM 基线只在**前约 50 次**有竞争力，之后名次持续恶化（5.27–6.63），因为它们把 CASH 当扁平空间、混用跨算法历史、缺少显式探索-利用控制；
- BO 基线中 RB 最强（局部代理 + bandit），MOSAIC 次之（解耦算法选择与 HPO），OptDivBO 因追求多样性牺牲单模型性能而垫底；
- LB-MCTS 在约 **70 次以后**稳定领先，最终验证 2.16 / 测试 3.05。

**按任务特征**（附录 C.4）：

| 任务类型 | LB-MCTS | 次优 | 差距 |
|---|---|---|---|
| 二分类 | 2.20 | 3.59 | +1.39 |
| 多分类 | 2.43 | 3.43 | +1.00 |
| 回归 | **1.88** | 3.15 | +1.27 |

- 样本量越大、特征越多，LB-MCTS 名次越好（小/中/大样本：2.31 → 2.24 → 1.94；低/中/高维：2.37 → 2.15 → 1.97）；
- 104 个任务中 **43 个 Rank-1、87 个 Rank≤3**；
- 回归表现最好，作者归因于 MSE 是连续信号，反思机制能获得“类梯度”反馈。

### 4.3 双层探索-利用的验证

**(a) 算法间资源分配**（Figure 4）：以“9 个方法 × 300 次中全局最优配置所属算法”为正确算法，统计每个方法把多少评估分给该算法。

| 方法 | 平均分配比例 | 中位数 |
|---|---|---|
| **LB-MCTS** | **0.43** | **0.49** |
| 其他基线 | 0.14–0.28 | 多数接近 0 |

论文的解读：根节点 PUCT 能识别最有希望的算法并把预算集中过去；SMAC/OPRO/MOSAIC 的中位数接近 0，说明经常过早收敛到次优算法。

> **指标本身有 oracle 偏差**：“最优算法”是由 9 个方法 × 300 次中**全局最好配置**所属算法事后定义的。如果这个全局最好配置恰好由 LB-MCTS 找到，那么 LB-MCTS 分给该算法的比例会被机械抬高（它当然会继续在自己找到的最好算法上搜索）。因此“分配比例高”与“性能好”存在部分循环；它适合做**诊断**，不适合单独作为“族选择正确”的证据。论文也没有给出“排除自身贡献后”的分配比例。

**(b) 算法内探索-利用**（Figure 5，10 数据集）：

| 变体 | 平均名次 |
|---|---|
| **LB-MCTS（双指令 + 树）** | **1.5** |
| 仅 EXPLORATION | 2.3 |
| 仅 EXPLOITATION | 2.4 |
| LB-Flat（扁平历史，OPRO 式） | 3.4 |

- 仅利用：初期涨得快，随后停滞在局部最优；
- 仅探索：收敛慢，因为不精化 promising 区域；
- LB-Flat 最差，说明“把树压平、只交换扁平历史”不足以解决 CASH——这是论文对 C1/C3 最直接的实验支撑。

**(c) 配置多样性**（附录 C.9）：以每个算法内各超参的归一化标准差（数值）与归一化 Shannon 熵（类别）衡量。仅探索多样性最高（接近随机），仅利用最低（早熟），LB-MCTS 居中——用 t-SNE 看，LB-MCTS 的 LLM 提案形成“分离的高性能簇”，仅利用则挤在一个局部邻域。

### 4.4 BO–LLM 协同的验证

**动态概率曲线**（Figure 6）：见 §2.6；平均 LLM 被选 107/300 次。

**消融**（Figure 7，10 数据集，5 个变体）：

| 变体 | 最终平均名次 | 说明 |
|---|---|---|
| **LB-MCTS（动态）** | **1.6** | 完整方法 |
| LB-MCTS (0.5) | 2.3 | 固定 50:50 |
| L-MCTS | 3.5 | 纯 LLM，无 BO |
| B-MCTS | 图中未给最终数字 | 纯 BO，无 LLM |
| LLAMBO | 4.9 | 最强纯 LLM 基线 |

论文的结论：

- 前 70 次 L-MCTS 领先，110 次后 B-MCTS 反超——LLM 擅长 warm-start，BO 擅长数据充足后的精化；
- 动态切换优于固定 50:50（1.6 vs 2.3），说明“按可靠度交接”有价值；
- L-MCTS（3.5）显著优于 LLAMBO（4.9），说明“轨迹感知的树 + 指令”比“扁平 prompt”更能发挥 LLM；
- 一个有意思的现象：LB-MCTS 在**早期也优于 L-MCTS**，作者归因于“非主导提案器的偶尔注入提供了多样性”。

> **注意**：B-MCTS 的最终数字只在图中，正文没有给；而“LLM 是否必要”这个问题，最直接的证据本应是“B-MCTS 在 104 数据集上的名次”。论文没有把 B-MCTS 放进主实验，这是第 4.6 节要讨论的一个证据缺口。

### 4.5 成本与效率

| 指标 | LB-MCTS | 对照 |
|---|---|---|
| API 成本/任务 | **$0.127** | LLAMBO $0.860（6.8×）；BOPRO/OPRO/BORA $0.11–0.18 但名次 >3.2 |
| 在 LLM 方法中的平均名次 | **1.25**（5 个方法内） | LLAMBO 2.73，其余 >3.2 |
| 优化时间占总时间比例（中位数） | **0.20** | LLAMBO 0.80，BOPRO 0.81，OPRO 0.2356，BORA 0.5841 |
| 单轮耗时（GPT-4o-mini） | LLM 13.78s；BO 2.56s；评估 63.02s | — |
| 端到端墙钟加速 | 对 RB **2.0×**，对 MOSAIC **2.2×** | 因为更少评估就能达到同样性能 |

成本结论：$0.127/任务 的前提是 gpt-4o-mini；换成 GPT-4o，附录 C.2 显示 ada 单任务就要 $3.81（约 27×），性能只从 0.8126 提到 0.8142。**性价比拐点在 4o-mini 这一档**。

> **墙钟加速比的口径存疑**：论文在固定 300 次评估的协议下报告“对 RB 2.0×、对 MOSAIC 2.2×”的端到端加速。但按论文自己的单轮耗时（LLM 13.78s + BO 2.56s + 评估 63.02s），LB-MCTS 每轮比纯 BO 多出约 13.78s 的 LLM 开销；在同样是 300 轮的情况下，它应当**更慢**而不是快 2×。合理的解释是“达到同一目标性能所需的时间”（time-to-target），但论文**没有定义目标性能或停止规则**，也没有给出 RB/MOSAIC 的每轮耗时，因此这个 2.0×/2.2× 无法从文本复算。阅读时应把它当作“作者声称的效率优势”，而不是可直接核对的数字。
>
> 同理，$0.127/任务 也无法独立复算：107/300 是“LLM 提案被选中”的次数，不是 API 调用次数；每次 LLM 提案还要一次 reflection 调用，WARMUP 又只有提案没有反思。论文没有给 token 数、输入/输出单价、重试次数。

### 4.6 关键：所有“名次”数字的口径对照

论文里出现了 2.16、3.05、1.25、1.5、1.6、1.1、1.65、1.80 等多个“平均名次”，初读极易误以为互相矛盾。它们各自对应不同的方法集合与数据集子集：

| 数字 | 出处 | 数据集 | 参与排名的方法/变体 | 含义 |
|---|---|---|---|---|
| **2.16** | §4.2 / Fig 3a | 104 | 9 个方法 | 主结论：验证集平均名次 |
| **3.05** | §4.2 / Fig 3b | 104 | 9 个方法 | 主结论：测试集平均名次 |
| **1.25** | 附录 C.7 / Fig 13a | 104 | **5 个 LLM 方法**（据图例：BOPRO/LLAMBO/OPRO/BORA/LB-MCTS） | 成本-性能图中的名次，不是 9 方法 |
| **1.5** | §4.3 / Fig 5 | 10 | 4 个树/指令变体 | 探索-利用消融 |
| **1.6** | §4.4 / Fig 7 | 10 | 5 个提案器变体 | BO-LLM 协同消融 |
| **3.5 / 2.3** | Fig 7 | 10 | L-MCTS / 固定 50:50 | 对照变体 |
| **1.65** | 附录 C.10 / Fig 15a | 10 | 4 种树搜索策略 | PUCT vs TS/UCT/ε-greedy |
| **1.1** | 附录 C.11 / Fig 16 | 10 | 2 个变体 | 有无 reflection |
| **1.80** | 附录 C.12 / Fig 17 | 10 | 6 个记忆变体 | STM 消融 |

**结论**：这些数字并不矛盾，但**不能混用**。写论文引用时必须带口径，例如“在 104 个 AMLB 数据集、9 方法比较中验证名次 2.16”；不能说“LB-MCTS 平均名次 1.25”而不提它只在 5 个 LLM 方法内排名。

> **一个可检验的疑点：消融名次不满足平均名次恒等式**。若一张图里有 \(k\) 个变体、每个变体在所有数据集上的平均名次为 \(r_i\)，则应有 \(\sum_i r_i = k(k+1)/2\)。核对论文：
> - Fig 5（4 变体）：\(1.5+2.3+2.4+3.4=9.6\)，应为 10；
> - Fig 16（2 变体）：\(1.1+1.7=2.8\)，应为 3；
> - Fig 17（6 变体）：\(1.80+2.30+2.80+3.60+4.30+5.40=20.2\)，应为 21；
> - Fig 15a（4 变体）：\(1.65+2.50+2.90+2.95=10.0\)，恰好满足。
>
> 偏差可能来自并列名次、缺失运行、取整，或**名次并不是在图中变体之间算的**（例如是在 9 个主方法中算的）。论文没有说明分母与缺失处理，因此 Fig 5/16/17 的“1.5 / 1.1 / 1.80”**不能直接横向比较**，也不能据此判断消融效应大小。这一点在引用消融结论时要特别小心。

### 4.7 消融的完整图景

**STM（附录 C.12，10 数据集，6 变体）**：

| 变体 | 名次 | 解读 |
|---|---|---|
| **完整 STM（Global + Local）** | **1.80** | 最好 |
| Global Only（Pareto 相似+高性能） | 2.30 | 知道“好解在哪”，但不知道“怎么走到这里” |
| Top-k（OPRO 式，k=20） | 2.80 | 只按性能选，相关性不足 |
| All（BORA/LLAMBO 式全历史） | 3.60 | 上下文污染，中等/冗余试验稀释信号 |
| Local Only（仅祖先路径） | 4.30 | 有轨迹但缺少高质量全局参照 |
| No Memory | 5.40 | 最差 |

这组消融是全文最有信息量的部分之一：它把“检索什么”拆成“相关性（相似度）× 性能 × 轨迹”，并证明三者都必要。Global Only > Top-k 说明**按相似度-性能 Pareto 选，比只按性能选更好**。

> **统计功效警告**：所有消融都在 **10 个数据集**上做。按 Nemenyi 检验（α=0.05）估算，k 个变体在 N=10 时的临界差异约为：k=2 → 0.62，k=4 → 1.48，k=5 → 1.93，k=6 → 2.38。对照论文的差距：
> - Fig 5：1.5 vs 2.3/2.4，差 0.8/0.9 < 1.48，**不显著**；
> - Fig 7：1.6 vs 2.3 差 0.7 < 1.93，**不显著**；vs L-MCTS 3.5 差 1.9 ≈ 临界，**边缘**；
> - Fig 16：1.1 vs 1.7 差 0.6 ≈ 0.62，**边缘**；
> - Fig 17：1.80 vs Global 2.30 差 0.5 < 2.38，**不显著**。
>
> 也就是说，消融的**方向**与论文叙事一致，但多数差距在 10 个数据集上不足以支撑“显著更好”。论文用“outperforms”描述这些点估计，严格说应写成“点估计更优，未做显著性检验”。这不否定消融的定性价值（方向一致性仍有信息量），但引用时不能当成硬结论。

**树搜索策略（附录 C.10）**：PUCT 1.65，Thompson Sampling 2.50，UCT 2.90，ε-greedy 2.95；$c_{puct}=\sqrt2$ 在 0.5/1/2/4 中表现稳健。

**反思（附录 C.11）**：有反思 1.1 vs 无反思 1.7；差距在 110 次后拉大，说明反思是“长期轨迹状态摘要器”，不是即时提分器。

**LLM 后端（附录 C.2）**：

| 后端 | ada Balanced Acc. | ada 成本 | quake MSE | quake 成本 |
|---|---|---|---|---|
| 无 LLM（纯 BO） | 0.8086 | 0 | 0.03475 | 0 |
| Gemini 2.0 Flash | 0.8078 | $0.11 | 0.03462 | $0.06 |
| **GPT-4o-mini** | **0.8126** | **$0.14** | **0.03458** | **$0.11** |
| DeepSeek-V3 | 0.8102 | $0.23 | 0.03472 | $0.14 |
| GPT-4o | 0.8142 | $3.81 | 0.03449 | $2.85 |

注意：在 ada 上 Gemini 2.0 Flash **还不如纯 BO**（0.8078 < 0.8086）；LLM 的增益并非“任何模型都稳赚”，而是“足够强的模型 + 正确的注入方式”。另外 quake 上各后端差距极小（0.03449–0.03475），说明该任务的 LLM 增益有限。

**其他补充**：

- 深度学习 + 特征工程空间（附录 C.5，10 数据集，4 个 DL 模型 31 维 + 10 维 FE）：LB-MCTS 平均名次 1.5，优于 MOSAIC/RB；
- Post-hoc 集成（附录 C.6，104 数据集）：LB-MCTS 3.17 第一，RB 4.33，OptDivBO 4.84；OptDivBO 从单模型垫底升到第三，印证“集成需要多样性”；
- 10 个消融数据集对 104 个的排名代表性（附录 C.8）：300 次时 Spearman 0.971 / Kendall 0.930，代表性很好。

### 4.8 效度威胁（Threats to Validity）

按对结论的杀伤力排序：

1. **缺少多次运行**：每个（方法，数据集）只跑一次，没有种子/方差。CD 图把 104 个数据集当样本做 Nemenyi 检验，这是 AutoML 的惯例，但它回答的是“在数据集分布上平均更好”，不是“在某个具体数据集上更可靠”。分类任务 winner's curse 风险尤其高。
2. **B-MCTS 未进主实验**：纯 BO + 树结构的变体只在 10 数据集消融中出现，且最终名次未在正文给出。因此“LLM 的贡献”在 104 数据集尺度上没有被直接隔离；我们只能从 10 数据集的 1.6 vs（图中 B-MCTS）推断。
3. **warm-start 与预算的双重不对称**：LLM 基线拿到 3 个 warm-start/算法，但它们的提案器被削弱（OPRO top-20、BORA 全历史、LLAMBO 30 次调用/轮）。LB-MCTS 则有 300 次中的约 107 次 LLM + 193 次 BO 兜底。**这是“组件更优”还是“混合预算更多”，论文没有做等预算的组件替换实验来完全排除。** 更关键的是，论文**没有说明这 3 个 warm-start 是否计入 300 次预算**：若不计入，LLM 基线多出 24 次免费评估；若计入，LB-MCTS 的 warm-start 又由根 PUCT 自适应选择，仍不等价。
4. **104 个数据集的完整清单未公布**：只给了 10 个消融集的 OpenML ID（表 4）。没有清单，主表无法逐数据集复现，也无法检查数据集选择偏差。
5. **搜索空间的精确取值未公布**：表 1 只给每个算法的超参个数（45/46 维），范围/类别/条件关系说“adapted from VolcanoML”，但没有给出文件。即使拿到代码，也未必能重建同一空间。**更关键的是调参不对称**：LB-MCTS 的 \(c_{puct},\epsilon,k,n_w,n_s\)、Pareto/top-k 等超参是在 10 个 AMLB 数据集上消融/选定的，而这 10 个又是 104 的子集；基线则沿用原论文默认值。这是“提案方法调参、基线不调参”的双重标准，构成 tuning-on-benchmark。
6. **LLM 预训练污染**：AMLB/OpenML 都是公开数据集，LLM 可能在预训练中见过。所有 LLM 方法共享这一风险，但论文没有讨论；这会高估 LLM 先验的真实泛化能力。
7. **指标与 AMLB 标准不一致**：论文用 60/20/20 holdout + Balanced Accuracy/MSE，而 AMLB 官方是 10 折 CV + 多指标；因此不能直接与 AMLB 排行榜比较。论文也没有说明 60/20/20 是否分层/按组/按时间切分——对 GesturePhaseSegmentation（时序、多受试者）和 connect-4（空间结构）这类数据，随机划分可能造成泄漏，抬高所有方法的绝对分数。
8. **成本只算 API**：$0.127 不含模型训练/评估的计算成本；在 300 次 × 63s 的评估面前，API 成本其实很小，真正的成本是算力。
9. **8 个算法的空间偏小**：真实 CASH 常见几十个算法族；根节点 PUCT 在 K 增大时的表现（先验采样、warmup 成本）没有压力测试。
10. **没有强 AutoML 基线**：没有 Random Search、默认超参、Auto-sklearn / TPOT / Auto-WEKA / H2O / LightAutoML 等完整系统。因此只能说明 LB-MCTS 优于论文自己实现的 BO/LLM 变体，**无法判断它相对成熟 AutoML 系统是否有实用优势**。
11. **Table 5 的“代表性”检验不是独立验证**：10 个消融集是 104 的子集，子集-超集相关天然偏高；正确做法是与剩余 94 个数据集比较，而不是与包含自己的全集比较。
12. **LLAMBO 的预算单位不一致**：LLAMBO 每轮生成 20 个候选、做 10 次 shuffle、共 30 次 API 调用；论文说所有基线“300 次评估”，但没说明 LLAMBO 是 15 轮还是 300 轮、候选如何计数。这会让“LLAMBO 最贵/最弱”的结论部分来自预算换算，而非方法本身。
13. **正文与表格的一处矛盾**：附录 C.2 正文称“all LLM-based variants outperform the pure-BO baseline”，但 Table 2 中 Gemini 2.0 Flash 在 ada 上是 0.8078，低于纯 BO 的 0.8086。至少有一个反例；准确说法应是“多数/平均更好”。
14. **“高维”表述需要限定**：45/46 维是 8 个算法的**联合**空间；LB-MCTS 的 GP 实际只在每个算法的 4–9 维子空间建模。把 CASH 称为高维 BO 难题没错，但方法正是靠分解规避它；与 SMAC/MOSAIC 的全局代理对比时，应说明这是“分解 vs 全局”的建模差异，而不只是“高维”难度。

---

## 五、源码、复现性与工程量评估

### 5.1 两个渠道，两个结论

需要把“公开仓库”和“补充材料”分开说：

| 渠道 | 结论 | 证据 |
|---|---|---|
| **公开 GitHub 仓库** | **没有 LB-MCTS 本体**。`PKU-DAIR/open-box` 只是论文使用的 BO 组件库 | master 749 文件 / dev 683 文件中无 `llm`/`mcts`/`cash`/`agent` 路径；最近提交 2026-03-27 的 v0.9.0；57 个组织仓库中无独立 LB-MCTS；arXiv 源码包 0 个 `.py`；作者主页只列 PDF |
| **NeurIPS 补充材料** | **包含官方实现**。本地 `16814_Tree_Structured_Synergy__Supplementary Material.zip`（929 KB，解压 3.8 MB） | `LB-MCTS_codes/`，249 个 `.py` 文件，语法全部可解析；核心是 `LLMMABOptimizer` |

**修正此前的判断**：论文 Checklist 第 5 项说“代码作为补充材料”，这句话是真的；只是代码没有进 `open-box`，也没有公开镜像。因此：

- 如果只看 GitHub，会得出“代码未发布”的结论；
- 拿到 NeurIPS supplementary 后，**官方实现是可得的**，而且包含全部 8 个基线脚本。

### 5.2 补充材料代码审计：它是什么、完整到什么程度

**代码血缘**：它不是从零写的精简复现，而是 **PKU-DAIR 的 `mindware` AutoML 框架** 的一个研究分支（249 个 py 文件，含完整的模型库、特征工程、集成、评估、配置空间、知识库）。LB-MCTS 是其中的一个新 optimizer。

**核心文件映射**：

| 论文组件 | 代码位置 | 状态 |
|---|---|---|
| LB-MCTS 主循环 | `mindware/components/optimizers/llmmab_optimizer.py` → `LLMMABOptimizer.iterate()` | ✅ |
| 三类节点 + 动作 | `mcts.py` → `CASHNode` / `HPORootNode` / `HPONode`；动作常量 `WARMUP` / `BAYESIANRANDOM` / `BAYESIANLOCAL` / `LLMEXPLORATION` / `LLMEXPLOITATION` | ✅ |
| 根节点 PUCT | `MCTSTree.selection()` + `Node._best_child()` | ✅（Q/奖励与论文不同，见下） |
| 每算法代理模型 | `LLMMABOptimizer.build_single_surrogate()` + `SMACMABOptimizer.get_surrogate_model()`（OpenBox `build_surrogate`） | ✅（默认 `prf`，需显式 `--surrogate_type gp`） |
| BO 随机/局部采样 + EI | `smacmab_optimizer.py` + OpenBox 0.8.4 | ✅ |
| LLM 提案 | `llmmcts_optimizer.py` + `third_party/opro/reactmcts_acq.py`（ReAct 循环） | ✅ |
| 选择性调优记忆（STM） | `mcts.py` → `ChangePathPareto`；`prompt.py` → `_build_mctsbwr_param_examples()` | ✅（Pareto + GP 核相似度） |
| 反思 | `prompt.py` → `_get_reflection_messages()`；`update_history()` 存 `reflection_summary` | ✅ |
| 动态提案器 | `LLMMABOptimizer.adjust_bo_probability()` | ✅（公式与论文不同） |
| 树可视化 / 轨迹日志 | `MCTSTree.visualize()`；`_record_event()` 写 `*_LLMBO_opt_traj.csv` | ✅ |
| 8 个算法 | `benchmark_mindware.py` 的 `cls_include_algorithms` / `rgs_include_algorithms` | ✅ 与论文表 1 完全一致：CatBoost/GB/LightGBM/XGBoost/AdaBoost/RF/LogReg(或 Ridge)/ET |
| 9 个方法基线 | `benchmark_mindware.py`（SMAC / RB=`block_1` / MOSAIC）、`benchmark_opro/llambo/bora/bopro.py`；OptDivBO 模块在 `mindware/modules/optdivbo/` | ⚠️ **README 引用的 `benchmark_mindware_divbo.py` 不存在** |

**数据/评估协议**：`benchmark_mindware.py` 先 80/20 划分，内层 holdout 再 75/25，等价于论文的 60/20/20；分类指标 `bal_acc`，回归 `mse`；`--epoch` 就是评估预算（论文 300）。这些与论文描述一致。

**代码与论文的四条实质差异**（引用前必须知道）：

1. **回溯奖励不是论文的相对改进率**。论文是 \(r_s=[y_{new}-y^{max}_s]^+ / |y^{max}_s|\)；代码 `MCTSTree.update_results()` 用的是离散奖励 \(1.0/0.1/0.01\) 乘以一个 sigmoid 规模的 `get_reward_scale()`，且在 warmup 重置前奖励为 0，重置后只给 top-3 warmup 节点 1.0。两者会得到不同的访问分布。
2. **\(p_{BO}\) 不是论文的 `max(ε,(τ+1)/2)`**。`adjust_bo_probability()` 用 CV 预测与真实值的“保序对比例”（pairwise concordance），不是 Kendall τ；初始 \(p_{BO}=0\)（论文是 ε=0.05），更新规则是 `+0.5` / `/2` 平滑，**没有 ε 下界**。当保序比例为 0 时，BO 可能永远不被选中（只能靠 LLM 失败时的 fallback）。
3. **`--mcts_enable_prior` 参数被忽略**：`benchmark_mindware.py` 里无论是否传该 flag，`llm_params` 都硬编码 `'mcts_enable_prior': True`。
4. **默认代理模型是随机森林**：`LLMMABOptimizer.__init__` 默认 `surrogate_type='prf'`；论文用的是 GP。必须显式传 `--surrogate_type gp`。

**其他包装问题**：

- README 写的是 **ICML 2026**，而论文是 **NeurIPS 2026**；OpenBox 写 0.8.4，论文写 0.8.1；声称 Python 3.7+，但 `torch==2.4.1` 实际要求 ≥3.8。
- `requirements.txt` 把 `openai` 钉在 **0.28.0**，但代码用的是 `from openai import OpenAI` / `client.chat.completions.create`，这是 **openai≥1.0** 的 API——按 requirements 装必失败。
- `requirements.txt` 钉 `numpy==1.19.5`，而代码里还有 `np.bool`（`meta_features.py`），在 numpy≥1.24 会报错；这解释了为什么作者锁旧版本。
- 没有 LICENSE 文件。

### 5.3 复现难度：分三档评估

| 目标 | 工作量（人日） | 主要工作 | 可行性 |
|---|---|---|---|
| **A. 跑通官方代码（单数据集 smoke test）** | **1–2 天** | 建独立 Python 3.9 环境；修正 openai/numpy 依赖；编辑 `configs.py` 的 key/base_url；准备 1 个 CSV 并放到 `get_dataset_info()` 指定路径；跑 `kc1 --epoch 5` | 高 |
| **B. 在自有 35 数据集上跑 LB-MCTS 基线（100 次评估）** | **+3–5 天** | 把 35 个数据集命名成 `cls_datasets/<name>.csv` / `rgs_datasets/<name>.csv`；确认标签列/指标；裁到 8 个算法；`--epoch 100`；解析输出与项目现有结果格式对齐；3 个种子 | 中高 |
| **C. 复现论文 104 数据集主表（300 次 × 9 方法）** | **3–6 周 + 大量算力** | 论文没给 104 个 task 的完整清单（代码内置列表只有 65 分类 + 30 回归 = 95，且与论文 71+33 不一致）；需要重建数据集、切分、缓存；跑 9 个方法 × 104 数据集 | 中低 |

**结论**：**比“从零复现”容易得多**（不用再自己实现树、STM、prompt、baseline），但**不是“下载即跑”**。A 档 1–2 天可以出第一条曲线；B 档 3–5 天可以把它作为本项目第 7 个基线；C 档不建议在没有作者数据集清单的情况下强行追求逐位复现。

**五个具体阻塞点**：

1. **数据完全没打包**。压缩包只有 2 个 RAG 知识缓存 pkl，没有 1 个 CSV；`benchmark_utils.get_dataset_info()` 硬编码 `/root/RAG/General-Transfer/examples/amlb/datasets`。
2. **104 数据集的清单仍然缺失**。`metadata_manager.py` 的 `_cls_builtin_datasets` / `_rgs_builtin_datasets` 只有 65 + 30 = 95 个名字，和论文的 71 + 33 = 104 对不上；只能作为命名参考，不能当作论文实验集。
3. **依赖考古**。`ConfigSpace==0.4.21`、`scikit-learn==1.3.2`、`openbox==0.8.4`、`numpy==1.19.5` 与本项目现有环境（ConfigSpace 0.7、sklearn 1.4、Python 3.10）不兼容；必须单独建 conda env。numpy 1.19.5 没有 cp310 wheel，实际要 Python 3.9。
4. **凭据硬编码**。`mindware/modules/configs.py` 里是 `your-api-key-here` / `your-base-url-here`，需要改源码；没有走环境变量。
5. **代码与论文的算法差异**（见 5.2 的四条）。如果目标是“复现作者的实现”，用代码；如果目标是“复现论文公式”，需要自己改 reward 和 \(p_{BO}\)。

**修复清单（A 档最短路径）**：

```bash
# 1) 独立环境（不要装进本项目现有 env）
conda create -n lbmcts python=3.9 -y
conda activate lbmcts
pip install -r requirements.txt          # 先按作者锁定版本
pip install "openai>=1.0"                # 覆盖 0.28.0，否则 OpenAI() 不存在
# 若 numpy 被升到 >=1.24，需把 meta_features.py 的 np.bool 改成 bool

# 2) 改两个文件
#    mindware/modules/configs.py: OPENAI_KEY / OPENAI_BASE_URL
#    examples/benchmark/benchmark_utils.py: datasets_dir

# 3) 冒烟
python examples/benchmark/benchmark_mindware.py \
  --task_type cls --optimizer llmmab --surrogate_type gp \
  --alternative_mode adaptive --job_id <your_dataset> \
  --output_dir ./benchmark_data --time_limit 3600 --epoch 5
```

跑通后再把 `--epoch` 提到 100/300，把 `--job_id` 换成数据集列表。

### 5.4 可直接复用的资产

| 资产 | 来源 | 能提供什么 | 注意 |
|---|---|---|---|
| **官方 LB-MCTS 实现** | 补充材料 `LLMMABOptimizer` + `MCTSTree` + `ChangePathPareto` | 树、PUCT、STM、prompt、reflection、动态切换的参考实现 | 算法细节与论文有差异；依赖旧 |
| **9 个基线脚本** | 补充材料 `examples/benchmark/` | SMAC/RB/MOSAIC/OPRO/LLAMBO/BORA/BOPRO 的直接入口 | OptDivBO 入口缺失；各基线与论文附录 C.3 的改造可能不同 |
| GP + Matérn/Hamming + EI | OpenBox 0.8.4（代码依赖） | 论文同款代理模型与采集函数 | 依赖较重；本项目已有 sklearn GP |
| 搜索空间 | ConfigSpace 0.4.21（代码）/ 0.7（本项目） | 条件超参、算法选择 | 版本 API 不同，移植需适配 |
| RAG 知识缓存 | `meta_resource/*.pkl` | 部分数据集的 LLM-generated warm-start 配置 | 只覆盖部分 task_id；新数据集会触发 LLM 调用 |

### 5.5 如果要把方法移植进本项目：仍需自研的模块

| 模块 | 说明 | 难度 |
|---|---|---|
| 树节点与统计 | 可参考 `mcts.py` 重写为轻量 dataclass | 低 |
| 根 PUCT + 奖励 | 建议按**论文公式**实现，而不是照搬代码的离散奖励 | 低 |
| 每算法 GP | 复用本项目 `bo.py` 骨架；类别编码改成 one-hot/Hamming | 中 |
| 候选池 + 局部扰动 | 条件/整数/类别扰动需自己处理 | 中 |
| STM | 参考 `ChangePathPareto`，但按本项目的 episode 结构重写 | 中高 |
| LLM prompt / 解析 | 可复用 `llm_cash.py` 的 `describe_search_space` / `build_configuration` / `_coerce_value` | 中 |
| 反思 | 两套模板：LLM / 程序化 | 低 |
| 可靠度切换 | 建议按论文 `max(ε,(τ+1)/2)` 实现，避免代码的 0 下界问题 | 中 |
| 预算与日志 | 树快照、LLM 调用统计 | 低 |

移植工作量估计：**10–15 人日**（不含调参和全量跑）。如果只是把官方代码当黑盒基线，走 5.3 的 B 档（3–5 天）更划算。

### 5.6 复现风险清单

1. **数据集不可对齐**：论文 104 个 task 的完整清单未给；代码内置名单 95 个，且与论文数量不符。
2. **搜索空间不可对齐**：论文表 1 只给每个算法的超参个数；代码的 ConfigSpace 由 mindware 模型类动态生成，版本/默认值可能变。
3. **代码-论文差异**：奖励、\(p_{BO}\)、prior 开关、默认代理模型四处不一致；照代码跑出来的是“作者实现”，不是“论文公式”。
4. **依赖脆弱**：openai 0.28 与代码 API 矛盾；numpy 1.19.5 对 Python 版本敏感；ConfigSpace 0.4 与本项目 0.7 不兼容。
5. **LLM 输出失败率未知**：代码有 `_filter_and_validate` 和重试，但失败时是“跳过候选”，会改变实际评估预算。
6. **成本**：`general_transfer=True` 会为每个算法调用 LLM 生成 warm-start 配置；104 数据集 × 8 算法 × 多次重试的 API 成本不可忽略。
7. **“MCTS” 的实现差异**：代码里 `selection` 用 10% 分位数做低性能剪枝，`update_results` 用离散奖励；这与论文的 PUCT + 相对改进奖励不是同一套数值行为。

## 六、与本研究（CASH-CRS）的关系

### 6.1 定位：既是竞争基线，也是“算法族选择”的工程范式

本研究的核心诊断（见 `项目记忆.md`）是：**算法族选择是第一矛盾**；检索覆盖与队列排序不是瓶颈；20 个严格败场中获胜家族 20/20 已在队列，最终选中也 20/20 是队列验证最优。换言之，CRS 已经解决了“候选从哪来”，瓶颈在“如何在预算内把族选对、把参数调好”。

LB-MCTS 恰好给出了一个**在运行内动态做族选择**的机制：

- 根节点 PUCT 维护每个算法的 $Q=\tilde y^{max}(1+R/N)$，同时看“当前最好”和“是否还在变好”；
- 每算法独立 GP，避免跨族历史污染；
- 用 $p_{BO}$ 随数据量平滑交接，早期靠 LLM 先验，后期靠 BO。

这与 CRS 的“跨数据集检索先验”是**互补**的：CRS 提供的是“历史经验先验”，LB-MCTS 提供的是“当前数据集上的在线分配”。一个自然的结合点是：

> 用 CRS 的检索结果初始化 LB-MCTS 的算法先验 $P(s_{algo})$ 与 warmup 配置，再用 LB-MCTS 的树搜索做 Phase 2 的局部精化。

这正好对应本项目 2026-10-24 诊断里提出的 P0 方向：“前 30 条检索 + 后 20 条 GP/UCB warm-start 局部搜索”。

### 6.2 可以直接借用的五个设计

| 设计 | 为什么值得借 | 在本项目中的落点 |
|---|---|---|
| **每算法独立代理模型** | 避免把 XGBoost 的观测用于 SVM 的 GP；与本项目 `__choice__` 条件空间天然契合 | 按 `config["__choice__"]` 过滤 `TrialHistory`，复用 `bo.py` 的 GP 骨架；但类别编码要改成 one-hot/Hamming（现有编码器输出序数 [0,1]，不能直接用于论文的混合核） |
| **根节点 PUCT + 相对改进奖励** | 把“族选择”显式化为预算分配问题；$R/N$ 捕捉“仍在变好”的趋势，比只看当前最优更适合早停/切换 | 新增 `RootSelector`，Q 值可用本项目已有的归一化验证分 |
| **可靠度驱动的提案器切换** | 比固定 50:50 更有原则；Kendall τ 可直接从现有 GP 的 CV 得到 | Phase 2 的“检索 vs BO”切换可借用同一思路：用 GP 的排序相关性决定何时停止检索、开始局部搜索 |
| **STM 的 episode 结构** | 把“一次尝试”定义为（父配置、父性能、子配置、子性能、反思），比只存最优配置更适合 LLM 推理 | 本项目的案例池可按同一结构组织；Global（Pareto 相似+性能）+ Local（祖先路径）可直接映射到“跨数据集案例 + 当前轨迹” |
| **分配比例（allocation ratio）指标** | 比 top-1/平均名次更能解释“为什么输”：是没选对族，还是选对了没调好 | 在 35 数据集对比中增加该诊断指标，区分“族选择错误”与“族内调参不足” |

### 6.3 作为基线时的公平性风险

1. **预算不一致**：论文 300 次；本项目主基准 100 次（CASH-CRS 50 次）。LB-MCTS 的优势在 70 次后才稳定，100 次预算下优势可能缩小；必须统一预算或明确声明。
2. **算法数量不一致**：论文 8 个算法；本项目注册表**并集 23 个**（分类/回归各自略少，具体以 `get_model_names_for_task` 为准）。按论文“每算法 3 个 WARMUP”，约 20 个算法要 60 次评估——**100 次预算的 60% 花在 warmup**，不可行。必须裁剪为 $n_w=1$、只对 PUCT 选中的算法 warmup，或只保留 8–10 个算法子集。
3. **指标不一致**：本项目分类用 `accuracy`，论文用 Balanced Accuracy；类别不平衡数据集上两者差异很大，不能直接引用论文结论。
4. **数据集重叠**：本项目 `pol_201` 与论文 10 个消融集中的 `pol`（OpenML task 359946 → dataset 201）**完全同源**；AMLB 本身也是 OpenML 任务封装，其他数据集可能重叠。若用 LB-MCTS 作为基线，应声明“该方法在 AMLB 上调过，而 AMLB 与本基准部分重叠”，避免把对方的调参优势当成方法优势。
5. **调参不对称**：本项目六方法的结果已固定；LB-MCTS 若使用论文默认超参（$c_{puct}=\sqrt2,n_w=3,\epsilon=0.05$），应声明“未在本基准上调参”；若要调，必须与其他方法同等对待。

### 6.4 建议的最小实验设计

**目标**：回答“在本项目的预算与空间下，树结构 + LLM 提案是否比现有六方法更好；如果更好，增益来自族选择还是族内精化”。

**阶段 1：等预算主实验（1–2 周）**

- 实现路线二选一：**(a) 官方代码黑盒**——独立 conda 环境，`benchmark_mindware.py --optimizer llmmab --surrogate_type gp --epoch 100`，按 5.3 的 B 档约 3–5 天；**(b) 移植进本项目**——按 5.5 用 ConfigSpace 0.7/sklearn 1.4 重写，约 10–15 人日。前者快、与论文实现一致；后者与现有六方法同环境、结果可直接合并。
- 数据集：35 个基准；主结果预算 100 次（与 RS/BO/AC/AMG/LLM-CASH 对齐）；另跑一版 **50 次**与 CASH-CRS 严格对齐，避免“预算更多”的质疑；
- LB-MCTS-lite：树 + 根 PUCT + 每算法 GP（EI）+ 固定 30% LLM（不做 STM/reflection，先隔离“树+LLM”的净效果）；
- 算法子集：从 23 个中选 8–10 个（与论文同族：AdaBoost/RF/ET/GB/LR/LightGBM/CatBoost/XGBoost），保证与论文可比；
- 种子：至少 3 个（42/43/44），报告均值±标准差；
- 指标：top-1 数、平均名次、best-so-far@50/@100、分配比例、LLM 调用数、墙钟。

**阶段 2：消融（10 个数据集，与论文同构）**

- B-MCTS（纯 BO + 树）、L-MCTS（纯 LLM + 树）、LB-Flat（扁平）、固定 50:50、无 STM、无 reflection；
- 目的：复现论文图 5/7/16/17 的方向；如果方向不复现，说明增益主要来自预算/空间差异，而非方法。

**阶段 3：与 CRS 的结合（可选，创新点）**

- 用 CRS 检索结果初始化根先验与 warmup；
- 对比“CRS only（50 次）”“CRS + LB-MCTS（50 + 50）”“LB-MCTS only（100）”；
- 关键问题：检索先验能否减少 warmup 成本、把省下的预算用于族内精化。

**阶段 4：诊断指标**

- 记录每个数据集的“正确族是否在候选队列”“最终选择是否队列验证最优”“预算分配给正确族的比例”；
- 用这些指标区分“族选择错误”与“族内调参不足”，直接回应本项目 2026-10-24 的 headroom 分析。

### 6.5 对本研究叙事的影响

- **支持**：LB-MCTS 的大规模实验说明“结构化历史 + 分层探索利用”确实优于扁平 LLM 优化器；这与 CRS 的“先检索、再排序”在哲学上一致（都把“选族”与“调参”分开）。
- **威胁**：如果审稿人问“为什么不用 LLM+BO 树搜索”，需要有等预算对比；LB-MCTS 在 300 次预算下的强表现会成为压力。
- **差异化**：CRS 的核心优势是**零样本/少样本**——不需要在每个数据集上跑 300 次评估，而是直接检索历史配置；LB-MCTS 需要 300 次在线评估。二者是不同 operating point，应在论文中明确“预算-性能”曲线，而不是只比单点。

---

## 七、总体评价

### 7.1 评分（5 分制）

| 维度 | 分数 | 理由 |
|---|---|---|
| **问题重要性** | 5 | CASH 的分层/条件/高维是真实痛点；LLM 历史利用是当前热点 |
| **方法新意** | 3 | 每算法 GP（RB）、MCTS 选算法（MOSAIC）、LLM 提案（OPRO/LLAMBO）、可靠度切换（BORA 的阈值版）均有先例；真正的组合创新是“完整轨迹树 + 双指令 + STM + τ 切换”的整体 |
| **技术严谨** | 3.5 | 伪代码与 prompt 完整，消融充分；但 17 处实现细节未定义，理论条件性强 |
| **实验强度** | 4.5 | 104 数据集 × 9 方法 × 300 次，含成本、集成、DL、任务特征分析；缺多次运行与 B-MCTS 主实验 |
| **可复现性** | 3 | 补充材料有官方实现，比“完全无代码”好得多；但代码与论文在奖励/\(p_{BO}\) 上有实质差异，104 数据集清单与精确搜索空间仍未给，且依赖旧版本、非 turnkey |
| **实用价值** | 4.5 | 组件成熟、成本低、易集成；对本项目的族选择问题有直接借鉴 |
| **综合** | **3.9** | 一篇“工程整合 + 大规模实证”的优秀论文，但不是“理论/算法突破”型工作 |

### 7.2 三句话总结

1. **它做对了什么**：把 CASH 的“选族—初始化—精化”轨迹显式化为一棵树，让 BO 和 LLM 在同一状态上协作，并用可靠度而非固定比例切换；104 个数据集的实证足以支撑“整体有效”。
2. **它没证明什么**：没有证明 LLM 或树结构带来收敛加速（定理只保证 BO 兜底收敛）；没有在 104 数据集上隔离“LLM vs 纯 BO+树”的贡献；补充材料虽然给了代码，但没有给 104 数据集清单，且代码的奖励与 \(p_{BO}\) 公式和论文不一致，仍做不到逐位复现主表。
3. **对本研究怎么用**：把“每算法代理 + 根 PUCT + 可靠度切换 + episode 记忆”借到 Phase 2；把 LB-MCTS 作为等预算基线（100 次、8–10 算法、3 种子），并明确声明 AMLB 重叠与调参不对称；用分配比例指标把“族选择”与“族内调参”分开归因。

---

## 附录 A：论文关键公式速查

| 编号 | 公式 | 用途 |
|---|---|---|
| (1) | $(A^*,\lambda^*)=\arg\max F(A_i(\lambda,D_{train}),D_{val})$ | CASH 目标 |
| (2) | $Q(s_i)+c_{puct}P(s_i)\sqrt{N_s}/(1+N_{s_i})$ | PUCT 选择 |
| (3) | $k_\nu(\lambda_{cont},\lambda'_{cont})\times k_{cat}(\lambda_{cat},\lambda'_{cat})$ | 混合 GP 核 |
| (4) | $\tilde y^{max}_{s_{algo}}(1+R_{s_{algo}}/N_{s_{algo}})$ | Algo 节点 Q 值 |
| (5) | $(R,\lambda_{new})=\mathrm{LLM}(\psi,\mathcal{M}_i(s_{base}),\lambda_{base},d)$ | LLM 提案 |
| (6) | $\rho_{new}=\mathrm{LLM}(\psi,\mathcal{M}_i(s_{base}),\lambda_{base},y_{base},\lambda_{new},y_{new})$ | LLM 反思 |
| (7) | $\lim_{T\to\infty}(F(\lambda^*)-\max_t F(\lambda_t))=0$ | 全局收敛 |
| — | $r_s=[y_{new}-y^{max}_s]^+/|y^{max}_s|$ | 回溯相对改进奖励 |
| — | $p^i_{BO}=\max(\epsilon,(\tau_i+1)/2)$ | 提案器选择概率 |

## 附录 B：术语对照

| 英文 | 中文 | 说明 |
|---|---|---|
| CASH | 联合算法选择与超参优化 | 本文问题 |
| Algo node / HP node | 算法节点 / 超参节点 | 树的两层 |
| WARMUP / EXPLORATION / EXPLOITATION | 预热 / 探索 / 利用 | LLM 指令三档 |
| STM | 选择性调优记忆 | 按算法隔离 + Pareto 检索 |
| Playout | 试跑/评估 | 本文指真实评估，非模拟 |
| $p_{BO}$ | BO 选择概率 | 可靠度驱动 |
| Allocation ratio | 分配比例 | 分给最优算法的评估占比 |

---

*报告完成时间：2026-11-30。论文正文与附录均基于本地 46 页 PDF 逐页核对；源码核查基于当日 GitHub API / arXiv 页面。*
