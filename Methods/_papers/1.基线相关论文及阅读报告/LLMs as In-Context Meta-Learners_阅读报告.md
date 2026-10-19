# LLMs as In-Context Meta-Learners for Model and Hyperparameter Selection 论文阅读报告

## 基本信息

- **题目**：LLMs as In-Context Meta-Learners for Model and Hyperparameter Selection
- **简称**：论文未给正式简称；**代码仓库名为 LLM-Cash**（`LLM_CASH_demo`），本报告沿用用户习惯称法 *LLMs as In-Context Meta-Learners*
- **作者**：Youssef Attia El Hili、Albert Thomas、Malik Tiomoko、Abdelhakim Benechehab、Corentin Léger、Corinne Ancourt、Balázs Kégl
- **单位**：Huawei Noah's Ark Lab（法国巴黎）、Mines Paris, PSL University（CERI 研究中心）、EURECOM（数据科学系）
- **投稿**：**ICLR 2026（已投稿，未见录用结论）**，OpenReview `https://openreview.net/forum?id=Dm5YpaSYzS`，投稿 2025-09-19 / 修改 2026-02-11；另有 **NeurIPS 2025 LLM-eval workshop** 版本（OpenReview `Ppo2SETqcE`，标题略异）
- **arXiv**：`arXiv:2510.26510`（cs.LG，**v3 = 2026-02-13**，27 页 6 图，CC BY 4.0）
- **⚠️ 本次阅读所用的本地 PDF 版本**：`LLMs as In-Context Meta-Learners for Model and Hyperparameter Selection.pdf`（1611461 字节）是 **ICLR 2026 双盲投稿版**——首页标注 `Anonymous authors / Paper under double-blind review`，版面标题为全大写。**因此作者名与代码超链接在 PDF 中均被隐去**，这一点直接决定了第六节的源码定位方式。
- **源代码**：**已定位** → `https://github.com/Y-artios/LLM_CASH_demo`（MIT License）。**但仓库并不完整**，详见第六节。
- **本文档的代码核对口径**：该仓库**已下载到本地并逐文件通读**（`LLM_CASH_demo-main/LLM_CASH_demo-main/`，55 个文件、仅 7 个 `.py`）。第二、三、六节中标注 **⚠️ 代码核对** 的结论均来自实读源码，而非 GitHub API 列表。

---

## 一、论文核心思想

本文把 CASH 问题**重新表述为一个元学习问题**：学一个推荐函数 `f: M ↦ θ`，输入是任务的**元数据**（metadata），输出是**模型配置**（模型族 + 超参数）；而 `f` 不用训练，**直接用大语言模型的 in-context learning 隐式实现**。

其立场在与既往工作的对话中确立得非常清楚：

> "Unlike prior work (Zheng et al., 2023; Zhang et al., 2024), our approach **operates without iterative validation feedback**. It also enables cross-task generalization in the meta-informed case. Importantly, we prompt the LLM to propose **complete configurations consisting of both model families and associated hyperparameters**."（§1）

> "…these approaches treat HPO in isolation and **require multiple interaction rounds**. By contrast, we address the **broader CASH problem**, producing complete model–hyperparameter configurations **in a single inference**."（§2, LLM-Based HPO）

即：它不是 HPO 方法，而是**明确宣称解决 CASH（算法选择 + 超参数优化）**、且主张**取消搜索循环**的一次前向生成。

### 与三类既有 CASH 方法的定位

| 类别 | 代表 | 本文的批评 | 本文做法 |
|------|------|-----------|---------|
| 把算法当类别超参联合搜 | Auto-WEKA, Auto-sklearn | 空间大、探索昂贵 | 不搜索，直接生成 |
| Bandit 式（臂=算法，臂内 HPO） | MaxUCB, Rising Bandits, ER-UCB | 可扩展但仍依赖大量搜索 | 不搜索，直接生成 |
| LLM + 迭代反馈 / LLM-in-BO | Zhang 2024, SLLMBO, AgentHPO | **只解 HPO、需多轮交互** | **解 CASH、单次前向** |
| （元学习做 HPO） | TNP, ALFA, SHSR, PriorBand | **仍假设模型类固定**（"still assume a fixed model class"） | 算法与超参一起产出 |

---

## 二、主要方法

### 1. 形式化（§3）

- `P_T` 为任务分布；每个任务 `T ~ P_T` 有数据集 `D` 与元数据表示 `M`；
- **`θ ∈ Θ` 同时包含模型类型与其超参数**（这是它属于 CASH 而非 HPO 的关键）；
- 目标：`θ* = argmin_{θ∈Θ} L(θ, T)`；学习 `f: M ↦ θ`，新任务给 `M` 与 k 个支撑样本 `{(M_i, θ*_i)}`，预测 `θ = f(M; M_{1:k}, θ*_{1:k})`；
- **k = 0 ⇒ Zero-Shot；k > 0 ⇒ Meta-Informed**。

### 2. 元数据模板：数据集 → Markdown（§5.1 / 附录 C.1）

统一模板，只记**聚合统计**（不逐特征罗列，否则高维数据集 prompt 会爆长）。完整 schema 示例（Abalone）：

```txt
# Metadata for kaggle_abalone
## name                  kaggle_abalone
## prediction_type       regression
## score_name            rmsle
## n_train: 90615  n_test: 60411  total_samples: 151026  train_test_ratio: 1.5
## features              total: 9  numeric: 8  numerical_range_avg: 11327.82  categorical: 1
### unique_values_per_categorical   min: 3  max: 3  median: 3  mode: 3
## missing_data          has_missing: False  total_missing_values: 0  data_density: 1.0
## target_values         min: 1  max: 29  mean: 9.697  median: 9.0  std: 3.176
                        skewness: 1.204  kurtosis: 2.613
```

论文对比了 Markdown 与 JSON 两种编码，**Markdown 省约 30% token 且不降低推荐质量**，因此能塞入更多支撑样本。

> **⚠️ 代码核对**：C.1 的那个模板是**人工排版后的示意**。实际 prompt 里的元数据块由 `prompts/utils.py: json_to_markdown()` 直接对 `metadata.json` **递归转换**生成，真实格式是 `# JSON Data` 作总标题、`## dataset` 作一级键、`**key**: value` 作标量行、`### features` 这类 `###` 作嵌套键——**与 C.1 里 `## name   kaggle_abalone` 的排版并不一致**（渲染层级、标题名都不同）。
> 同理，**超参网格也是经同一个 `json_to_markdown()` 转成 Markdown 的**（`## catboost` → `### bootstrap_type` → `**dtype**: str` / `**values**: [...]`），所以 **LLM 能看到每个超参的 `dtype` 与全部候选值**。文中提到的"Markdown 编码"并非人工撰写模板，而是这个转换器。

### 3. 两种提示策略（§5.1 / 附录 C.2、C.3）

| 策略 | 输入 | 含义 |
|------|------|------|
| **Zero-Shot** | 只有目标任务元数据 `M_j` | 纯预训练知识 |
| **Meta-Informed** | `M_j` + k 个**同预测类型**（分类或回归）的 `(M_i, θ*_i)` | 显式跨任务知识；**且明确要求模型先指出任务间相似性再推荐** |

Meta-Informed 的 system prompt 关键句："Select models and hyperparameters **based on the similarity between the new task and previous ones**…"。

> **⚠️ 更正（依据 system prompt 原文 + 源码）**：该提示词中的 "…following exactly the imput format JSON but **removing the prank and mean_score columns**" 约束的是**输出**——新任务尚未评估，本来就没有这两列。**输入侧的支撑样例是刻意保留 `mean_score` 与 `prank` 的**：它们正是"元信息"本身（见 `tasks/*/top_10_submissions.json` 的列定义，以及附录 E 中 LLM 自述"Looking at the past tasks… the top models were…"）。因此**不存在"为防止答案泄漏而剔除列"这一步**，此前对本条的理解有误，此处订正。

### 4. 配置 schema 与超参网格（§5.1 / 附录 C.2、F）

要求 LLM 输出**恰好 10 个模型**的 JSON；支持 4 个族，每族的**合法超参列表 + 离散候选网格直接写进 prompt**（保证生成落在良定义空间内，而非自由取值）：

| 族 | 参数量 | 超参（部分） |
|----|-------|-------------|
| **catboost** | 9 | bootstrap_type, border_count, grow_policy, l2_leaf_reg, learning_rate, max_depth, min_data_in_leaf, n_estimators, random_strength |
| **lgbm** | 14 | boosting_type, colsample_bynode, colsample_bytree, drop_rate, learning_rate, max_bin, max_depth, min_child_weight, min_data_in_leaf, min_split_gain, n_estimators, reg_alpha, reg_lambda, subsample |
| **xgboost** | 11 | colsample_bylevel, colsample_bynode, colsample_bytree, gamma, learning_rate, max_depth, min_child_weight, n_estimators, reg_alpha, reg_lambda, subsample |
| **skmlp** | 10 | activation, alpha, beta_1, beta_2, epsilon, layers, learning_rate_init, max_iter, n_iter_no_change, n_knots |

> **⚠️ 代码核对（空间基数）**：逐参数候选数之和为 **94 / 157 / 134 / 35**；作为**直积空间**（真正的 CASH 搜索空间）分别为 **≈4.8×10⁸（CatBoost）、≈1.6×10¹⁴（LGBM）、≈3.6×10¹¹（XGBoost）、≈2.1×10⁵（SKMLP）**，四族合计 **≈1.6×10¹⁴**。→ **空间基数并不小**；短板在**算法族只有 4 个**且**无 条件超参结构**（见第四节缺点 2）。

### 5. LLM 与输出校验（§5.1 / 附录 D）

- 模型：**DeepSeek-R1**（`deepseek-reasoner`，天然产出推理链）；
- 调用：**OpenAI SDK** 的 `client.chat.completions.create`，**T = 1.0**，其余默认（代码里另有 `seed = 42`）；
- 后处理三条规则（论文口径）：① 数值越界 → **投影到最近网格点**；② 类别值无法匹配 → **丢弃该配置并重采样**；③ JSON 结构非法 → **整体拒绝并重生成**；
- 鲁棒性检验的做法是**对 prompt 内三类元素的顺序各做独立随机置换**（支撑数据集顺序 / 模型族顺序 / 族内超参顺序，见附录 H），**不是**"每次换一组支撑样本"。

> **⚠️ 代码核对（后处理）**：`generate_models.py` 里**只实现了第 ③ 条的弱化版**——`extract_json()` 先匹配 ` ```json ` 围栏、失败则退化为抓首个 `{...}`，再用 `re.sub` 修补 `.5` 这类非法小数；**没有任何"越界投影到最近网格点"或"非法类别值重采样"的逻辑**，也**不校验输出是否真在网格内**。所以论文陈述的三条后处理规则中，**① 与 ② 在开源代码里不存在**（可能在未开源的评估侧）。
> **⚠️ 代码核对（支撑样本）**：代码是**确定性地把"全部同类且有池的任务"都放进 prompt**（`create_prompt.py` 遍历传入的 `tasks_list`），**不做子采样**（其"随机性"只来自目录遍历顺序，未排序）。

### 6. 支撑样本的来源：HEBO 产出的 Context Blends（§5.1）

Meta-Informed 用到的 `θ*_i` 不是人工标的，而是**在若干表格任务上跑大规模 HPO（HEBO, Cowen-Rivers et al. 2022）得到模型、再做 ensemble 融合**，取**对 ensemble 贡献最高的模型**作为支撑样本，称 **Context Blends**。→ **这意味着它的"知识"来自昂贵的 AutoML 搜索产物。**

### 7. 集成流水线（§5.1）

每次 LLM 调用产出的 10 个配置被当作候选基模型 → **交叉验证 bagging 训练** → **feedforward greedy blending（Caruana et al., 2004）**融合。该流水线**对 LLM 与所有基线一视同仁**。

### 8. 支撑池的实际构成与 k 的真实取值（**⚠️ 依据本地源码，此条为论文正文看不到的信息**）

- 仓库共 **22 个任务目录**，但**只有 10 个**带 `top_10_submissions.json`（支撑池），其余 12 个只有 `metadata.json`；
- 这 10 个恰是 **5 个回归 + 5 个分类**（与 README 自述一致）：
  - 回归：`abalone`、`allstate`、`blueberry`、`crab_age`、`insurance`
  - 分类：`attrition`、`credit_fusion`、`influencers`、`loan_approval`、`molecules`
- 22 个任务的预测类型分布是 **11 回归 / 11 分类**（由各 `metadata.json` 的 `prediction_type` 统计）；
- `create_prompt.py` 的筛选逻辑是三个条件的合取：`task_type in meta_json["dataset"]["prediction_type"]`（同类匹配）、`name != current_task`（排除自身）、**该任务存在 `top_10_submissions.json`**（否则只打印一行 `Warning: Missing models file … Skipping.` 后跳过）；
- ⇒ **released 仓库能实际复现的支撑规模只有 k = 4（目标任务本身在池中）或 k = 5（目标任务不在池中）**；而论文附录 C.3 的措辞是 "we include **all other challenges of the same type**"（按 11 个同类任务计应为 **k ≈ 10**）。**这是一个可核查的规模缺口**，也是复现时最需要补的部分。
- ⚠️ 与此形成张力的是：**论文 §4 的合成实验把 k 推到 100 并声称"优势随 k 增大"**，而**主实验实际运行在 k≈4–5 的低支撑区间**——主实验并没有落在它自己论证"LLM 有优势"的那个 regime 里。
- 池中每行的列 = 该族**全部超参** + `mean_score` + `prank`。以 `kaggle_abalone` 为例：catboost 2 条 / lgbm 7 条 / skmlp 1 条 = **10 条**，且**这一池里没有 xgboost**；各行 `mean_score` 多被舍入到 0.15/0.16，**区分度主要由 `prank` 提供**（15.54 ~ 66.69）。

---

## 三、实验

### 1. 动机性合成实验：Ridge λ 预测（§4 / 附录 A）

- 任务：二分类高斯数据上的 Ridge 分类器，**用随机矩阵理论的闭式解（Theorem 1）算精确测试误差**，避免交叉验证开销；
- λ 网格**论文写作** `{10^-4, …, 10^3}`（**实为 7 个点、上界 10²，见下 ⚠️**）；支撑任务数 k ∈ {1,2,5,10,15,20,50,100}；指标 = `Regret = L(λ̂) − L(λ*)`；
- 非 LLM 基线：**Context-only**（取支撑任务 λ* 的几何均值，检验 LLM 是否只是"向中心值回归"）、**Logistic regression**（用元特征监督预测 λ* 的轻量元学习器）；
- LLM：Qwen 2.5 全家桶（7B/14B/32B/72B），温度 {0.0…0.8}，5 token 生成，5000 trials（每温度 1000）。

**结论**：**只有 72B 稳定超越两条基线**，且随 k 增大优势扩大 ⇒ "**scale-dependent emergence of in-context meta-learning**"；7B–32B 与基线基本同水平。温度无显著影响（附录 A.4）。

> **⚠️ 代码核对（`synthetic_ridge/`，3 个文件共 639 行）**：
> ① **λ\* 是解析真值，不是 CV 真值**：`best_lambda.py: find_best_lambda()` 对网格逐点调用 `theory()`（内含 `fixed_point()` 不动点迭代 + RMT 公式）算出**理论**测试误差再取 argmin。而任务元数据 `(n1, n2, mu1, mu2, alpha1, alpha2)` **在信息上已完全决定 λ\***——所以这个实验测的是"**LLM 逼近一个已知解析函数的精度**"，不是"信息不完备下的选择能力"。作为受控探针是合理的，但**不宜外推为主实验难度的证据**（论文只在附录 A.3 的 Remark 里提了低维适用性，未讨论这一点）。
> ② **网格对不上**：代码 `LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]`（**7 个点，上界 10²**），而论文 §4 写的是 `Λ = {10^{-4}, 10^{-3}, …, 10^{3}}`（**8 个点，上界 10³**）——**论文比代码多一个 10³**。
> ③ 代码默认 `--k-grid` **含 k = 0**（论文的 k 集合从 1 起）、`--temperature 0.1`、`max_tokens=5`、解析失败重试 20 次；`--model` 默认是 `qwen2.5-72b-instruct`（与主实验默认 `deepseek-reasoner` 不同，**两个实验的默认 LLM 是分开设定的**）。

> ⚠️ 注意：**"规模门控"只适用于这个合成实验**，主实验用的是 DeepSeek-R1（见下）。

### 2. 主实验设置（§5.2–5.4）

| 项 | 内容 |
|---|---|
| 数据集 | **22 个 Kaggle 表格赛题**（playground + featured），覆盖回归/二分类/多分类，指标含 RMSE/MAE/RMSLE/AUC/log-loss/NLL/accuracy/F1；样本量 <2,000（horses）～数十万（media, insurance）；特征数 <10（abalone）～>1,000（molecules） |
| 指标 | **私榜百分位排名 `p_rank`**（0–100，越高越好）；跨任务取均值，**8 个随机种子**，报告 90% 置信区间 |
| 公平预算 | **所有方法一律只训 10 个模型**（训练成本是主导开销，故可视为相等的运行预算） |
| 基线 1 | **Context-Random**：从"给 LLM 的同一批 prior-task blends 池"里**均匀采样** n=10 个配置 |
| 基线 2 | **Random-Hyperopt**：每轮均匀抽一个族，族内用 **HEBO** 调参 |
| 基线 3 | **LGBM-Hyperopt**：只用 LightGBM 一族 + HEBO |
| 基线 4 | **MaxUCB-Hyperopt**：Balef et al. (2025) 的 bandit-CASH，族=臂，臂内 HEBO，α = 0.5 |
| 上界参考 | **Context Blends**（大规模 AutoML 搜索所得，不计入预算） |

### 3. 主结果（§5.5 / 附录 B.2）

| 方法 | 平均 p_rank |
|---|---:|
| Context Blends（上界，昂贵） | **77.72** |
| **Meta-Informed（本文）** | **72.69 ± 0.2** |
| Zero-Shot | 70.39 ± 0.2 |
| Context-Random | 70.02 ± 0.3 |
| Random-Hyperopt | 65.70 ± 1.1 |
| MaxUCB-Hyperopt | 62.86 ± 1.2 |
| LGBM-Hyperopt | 61.80 ± 1.1 |

- 论文主张：**Meta-Informed 显著优于 Context-Random ⇒ "the LLM is not merely sampling from the metadata, but is leveraging past tasks' information in a way that reflects genuine adaptation"**；
- LLM 方法在多数数据集上**不确定性更低**（更稳定）;
- 附录 B.2 自承的**失效区间**：小数据集（influencers、concrete_strength）、**高特征/样本比**的"宽"数据集（mercedes、molecules）表现较差；在**大样本回归**任务（mental health、media、insurance、allstate、heat flux fi、housing california）上优势最大。

### 4. 效率（§5.6）

选 6 个数据集（abalone, blueberry, covertype, heat flux fi, horses, media）。定义 **1 round = 训练 1 个配置并纳入 blending**。LLM 方法**一次前向即产出 10 个配置 = 10 rounds**；Hyperopt 可继续跑到 5/10/20/50 轮。

**结论**：6 个中 5 个上 LLM 方法在**同等 10 轮预算内打平或胜出**，Hyperopt 需更多轮次才追上；且 LLM 的 10 个候选可**并行训练**，而 Hyperopt 必须逐个串行。

### 5. 可解释性（§5.7 / 附录 E）

LLM 附带推理链，会显式把数据集属性映射到选择理由，例如：**类别特征主导 → 偏爱 CatBoost**；**回归任务数值特征多 → 建议更深的树**。附录 E 给出 abalone（零样本）、Mercedes（零样本）、abalone（元信息）、heat flux fi（元信息）等推理摘录——可看到模型确实在读支撑任务的超参取值，例如：

> "Looking at the past tasks, kaggle crab age seems similar… In kaggle crab age, the top models were CatBoost and LGBM. For example, CatBoost used bootstrap_type=Bernoulli, high border_count=1024, grow_policy=Lossguide…"

### 6. 鲁棒性与消融（§6 / 附录 H）

- **提示词顺序鲁棒性**：对支撑数据集顺序、模型族顺序、族内超参顺序各做两次独立随机扰动，22 组配对比较 **无显著差异**（paired t-test: t = −1.48, p = 0.153, df = 21；Wilcoxon p = 0.149；Cohen's d = −0.32）；
- **温度消融**：合成实验里温度 0.0–0.8 无显著影响（附录 A.4）；
- **消融主体**：Zero-Shot / Meta-Informed / Context-Random 三者构成"预训练知识 vs 跨任务知识 vs 候选池质量"的分离设计。

---

## 四、优缺点分析

### 优点

1. **问题定位准确**：明确区分"解 HPO"与"解 CASH"，并在 related work 里给出可核查的划分线（"still assume a fixed model class"），学术表达严谨。
2. **消融设计干净且有自省性**：Context-Random 基线的设定（"isolate whether improvements come from meaningful adaptation… or **simply from re-using high-quality configurations already present in the context**"）说明作者意识到"候选池质量"这一混杂因子并主动设防。
3. **评测规模与协议扎实**：22 个 Kaggle 真实榜单 + 8 seeds + 90% CI + `p_rank`（跨数据集、跨指标可比的尺度不变指标）；训练预算被强制统一为 10 个模型。
4. **成本极低**：单次前向出全部候选，无迭代、无训练、**无需 GPU**（主实验纯 API 调用），并可与训练**并行**。
5. **公平性设计到位**：集成流水线（CV bagging + greedy blending）对 LLM 与基线一致；提示词顺序与温度均有鲁棒性检验。
6. **可解释性**：推理链能揭示"元数据 → 选择"的映射，附录 E 提供了可读的实证。

### 缺点

1. **净增益偏小，"genuine adaptation"的论证力度有限**：Context-Random（70.02）与 Zero-Shot（70.39）几乎并列，而 **Meta-Informed（72.69）相对 Context-Random 仅 +2.67**。既然 Context-Random 用的是**同一批高质量配置池**，那么相当一部分性能只能归因于"池子本身好"，而非 LLM 的知识迁移。论文用"显著性"而非"效应量"来支撑"genuine adaptation"，说服力被稀释。
2. **"CASH"的算法覆盖被大幅缩水**：算法选择维度**只有 4 个取值**（CatBoost / LGBM / XGBoost / SKMLP），且每族是**无条件的均匀离散网格**。需要精确指出：其**空间基数并不小**——四族的直积分别约 **4.8×10⁸ / 1.6×10¹⁴ / 3.6×10¹¹ / 2.1×10⁵**，合计约 **1.6×10¹⁴** 个配置（见 §二.4 代码核对）。短板在**族数少（4 vs 23）**且**没有条件超参结构**（如 `boosting_type=dart` 才生效的 `drop_rate` 被拉平成与 `gbdt` 共用的自由直积）。所以更准确的说法是：**它验证的是"窄 CASH"（4 个同质提升/MLP 族），而非"宽 CASH"（异构算法池 + 条件空间）**。
3. **知识来源未被计入成本**：Meta-Informed 的支撑池由 **HEBO 大规模 HPO + ensemble 融合**产出（Context Blends，p_rank 77.72）。也就是说，**它的"先验知识"是用昂贵搜索买来的**，而这份成本在 10-model 预算的对比中被隐去了。
4. **无迭代、无反馈**：单次前向定生死，不利用验证反馈修正。论文以此为卖点，但也意味着无法像 BO/bandit 那样持续改善——§5.6 自己也承认 Hyperopt 多跑轮次会追上。
5. **预算对比不完全对称**：LLM 一次给 10 个候选（计 10 rounds）vs Hyperopt 逐次 10 次评估；效率结论依赖"per-round"这一口径，且 §5.6 只报 6/22 个数据集。
6. **适用边界明确受限**：小数据集与高特征/样本比数据集上效果差（B.2 自述）；仅在**表格数据 + Kaggle 榜单**上验证，`p_rank` 的含义还依赖该赛题的参赛者水平，跨赛题绝对可比性有争议。
7. **依赖外部付费 API**：DeepSeek-R1（或 OpenAI 兼容端点），存在成本、可复现性（服务端模型静默更新）与数据外传问题。
8. **⚠️ 代码不完整、且与论文有若干可核查的不一致**（均经本地源码实读，详见第六节）：官方仓库**只开源了 LLM 生成侧 + §4 合成实验**，训练 / bagging / greedy blending / `p_rank` / 4 个 HEBO 基线全部缺失；**`pyproject.toml` 声明依赖里没有 xgboost / lightgbm / catboost**；**支撑池只有 10/22 个任务 ⇒ 实际 k 仅 4–5，论文口径约 10**；**论文陈述的三条后处理规则中①（越界投影）与②（非法类别重采样）在代码里不存在**；**合成实验的 λ 网格代码为 10⁻⁴…10²，论文写作 …10³**。

---

## 五、与同组 CASH 论文的对比

| 维度 | Auto-Model (ICDE'20) | Auto-TSF (ICDE'25) | AutoCTR (ICDE'25) | AutoMHS-GPT (CloudNet'24) | **本文 (ICLR'26 投稿)** |
|------|:---:|:---:|:---:|:---:|:---:|
| **知识来源** | 论文实验数据 | 代理模型测试 | 元信息三元组 | GPT 预训练知识 | **预训练知识 + 跨任务 in-context 支撑样本** |
| **知识载体** | 结构化数据库 | RF 元学习器 | GNN 嵌入 | 单次 prompt | **prompt 中的元数据–配置对** |
| **是否解 CASH** | ✅ | ✅ | ✅ | ✅ | ✅（4 族联合） |
| **搜索策略** | SNA + BO/GA | 元学习器 + APHPO | MetaPredictor + 交替优化 | 单次 GPT 查询 | **单次前向生成 10 个配置，零搜索** |
| **迭代反馈** | 有 | 有 | 有（正反馈闭环） | 无 | **无（论文刻意如此）** |
| **评测规模** | 小 | 中 | 8 数据集 | **仅 1 数据集（VeReMi）** | **22 Kaggle + 8 seeds（同批次最大）** |
| **指标** | 准确率类 | MAPE 类 | AUC | Accuracy/F1 | **私榜百分位 `p_rank`** |
| **表格外的算法** | — | 时间序列 | CTR | 车联网 | **仅表格** |
| **是否需要预训练/GPU** | 需要 | 需要 | **需要 GPU** | 不需要 | **不需要（纯 API）** |
| **可复现性** | ❌ 无源码 | ❌ 无源码 | ✅ 有完整源码 | ❌ 无源码 | ⚠️ **有源码但仅一半**（见第六节） |

**一句话定位**：本文是这批工作里**评测最扎实、方法最轻、但搜索空间最小**的一篇；它与 AutoMHS-GPT 同属"LLM 直接产出配置"路线，区别在于本文引入了**显式的跨任务支撑样本**（即从"单点咨询"升级为"in-context 元学习"），并配了 22 个真实榜单的严格评测。

---

## 六、源码定位与复现性分析

### 1. 源码在什么地方（定位过程与结论）

**结论：官方实现在 `https://github.com/Y-artios/LLM_CASH_demo`（MIT License）。**

定位三步取证：

**① PDF 里没有。** 正文只有一句 `Code is available at this link.`（首页 Abstract 之后），但**这份 PDF 的超链接注解被完全剥离**。我把 `c31b0b73-…_origin.pdf` 的 **198 个 Flate 流全部 zlib 解压**后扫描，共得 **28 个可解析 URL，全部是参考文献**（arxiv / openreview / proceedings.neurips.cc / proceedings.mlr.press / aclanthology / doi.acm.org / api-docs.deepseek.com 等），**没有任何代码库地址**。

**② 缺失是"合规"的，不是漏印。** 你手上这份是 **ICLR 2026 双盲投稿版**（首页 `Anonymous authors / Paper under double-blind review`）。双盲版按规定隐去作者身份与可追溯到作者的仓库链接，因此链接被抹掉属正常做法。（对比：arXiv v3 非匿名版首页标 "A Preprint"，作者名齐全。）

**③ 改从 arXiv HTML 版取锚点。** 抓取 `https://arxiv.org/html/2510.26510v3` 的 `<a href>`，该句唯一的 github 目标即 `https://github.com/Y-artios/LLM_CASH_demo`。**交叉验证**：仓库 owner `Y-artios` = 一作 **Y**oussef **Attia** El Hili（首字母 Y + 姓 Attia），命名吻合；仓库 README 内嵌的 BibTeX 与本论文完全一致，且自称 *"the official implementation of the paper"* —— 可确认是官方仓库。

> 仓库元数据（2026-09-17 核对）：创建 2025-10-22、最后 push 2025-11-03、6 star / 1 fork、Python 3.12、MIT、默认分支 `main`。

### 2. 仓库内容盘点 —— **只开源了一半**（已下载到本地逐文件通读）

以下清单基于**本地实读**（`LLM_CASH_demo-main/LLM_CASH_demo-main/`，**55 个文件、仅 7 个 `.py`**），不是 GitHub API 列表：

```
pyproject.toml  setup.py  README.md  LICENSE  uv.lock  .python-version  .gitignore
figures/{overview_figure.png, Regret_vs_k.png, horizontal_p_rank.png}
src/llm_cash/
├── synthetic_ridge/                     # §4 合成 Ridge 实验（CLI: ridge-exp）
│   ├── ridge_exp.py          361 行     # 实验循环 + Context-only/logistic 两基线 + 提示词构造 + 指标
│   ├── best_lambda.py        199 行     # ★ Theorem 1 / RMT 闭式解 + LAMBDA_GRID
│   └── tasks.py               79 行     # Task dataclass + sample_task + metadata()
└── tabular/
    ├── generate_models.py    196 行     # ★ LLM 生成侧唯一入口（CLI: generate-models）
    ├── prompts/
    │   ├── create_prompt.py  192 行     # 拼 user prompt（网格 + 支撑样例 + 新任务）
    │   ├── utils.py          153 行     # json_to_markdown —— 论文"Markdown 编码"的真实实现
    │   ├── zero_shot_system_prompt.txt         7 行
    │   └── meta_informed_system_prompt.txt     6 行
    ├── models/{catboost,lgbm,skmlp,xgboost}/hyperparameter_grid.json   # 四族离散网格（附录 F）
    └── tasks/kaggle_*/                   # 22 个任务
        ├── metadata.json                 # ✅ 22/22 全有（附录 C.1 schema + 目标统计）
        └── top_10_submissions.json       # ⚠️ 仅 10/22 有（5 回归 + 5 分类）← 支撑样本池
```

**`pyproject.toml` 是"只开源一半"的最硬证据**（实读依赖表）：

```toml
dependencies = ["black", "numpy", "openai", "pandas", "pre-commit",
                "ruff", "scikit-learn", "scipy", "tqdm"]
```

**没有 `xgboost`、`lightgbm`、`catboost`** —— 也就是说，**连"把 LLM 给出的配置训出来"这一步，官方仓库声明的依赖都支撑不了**（skmlp 靠 `scikit-learn` 尚可，另外三族不行）。CLI 入口也只有两个：

```toml
[project.scripts]
ridge-exp       = "llm_cash.synthetic_ridge.ridge_exp:main"
generate-models = "llm_cash.tabular.generate_models:main"
```

**`generate_models.py` 的实际职责**（已读全文 196 行）：读系统提示词 → `create_user_prompt(...)` → `client.chat.completions.create(..., seed=args.seed, temperature=args.temperature)` → `extract_json()`（先匹配 Markdown 的 **json 代码围栏**、失败则退化为抓首个 `{...}`，并用 `re.sub(r"(?<![\d])\.(\d)", r"0.\1", ...)` 修补 `.5` 这类非法小数）→ 写 `models.json`。**到此为止：没有训练、没有 bagging、没有 greedy blending、没有 `p_rank`。** 且 `--base-url` 与 key 都不给时直接 `raise Exception("No base_url provided.")`（只给 api_key 时不报错，但会连 OpenAI 官方端点——详见 §九 Q1）。

**读源码额外发现的 5 个细节（论文与 README 里都看不到）**：

1. **支撑样例是 Python 原生 repr 拼进 prompt 的**：`create_prompt.py` 里 `prompt_text += json_to_markdown(meta_json) + "\n" + str(models) + "\n"` —— 元数据走 Markdown 转换器，而 top-10 池直接 `str(dict)`（单引号、`[0.15, 41.21]` 原样），**不是 JSON**。这会影响 token 数与模型解析难度。
2. **支撑任务的顺序不确定**：`generate_models.py` 用 `tasks_root.iterdir()` 取目录名，**未排序**，跨机器/文件系统顺序可能不同。附录 H 的"顺序鲁棒性"结论在源码层面其实是被"顺带"覆盖的。
3. **`--save-prompt` 会落盘 `user_prompt.txt`** —— 这是核对 prompt 真实格式最可靠的途径；但该分支打印的却是 `"Reasoning saved to 'reasoning.txt'"`（复制粘贴笔误）。
4. **README 的路径过时**：写的是 `src/tabular/tasks/`、`src/tabular/models/`，实际是 `src/llm_cash/tabular/…`，会误导复现者。
5. **两个 system prompt 里有原生拼写错误**（`adescription`、`imput`、`in an blend`），说明提示词是原样发仓的，未做清理。

**仓库中缺失的部分**（复现表 1 所必需）：

| 缺失项 | 说明 |
|---|---|
| 训练 / 交叉验证 bagging 流水线 | 10 个候选配置如何训练 |
| feedforward greedy blending | Caruana 2004 的融合实现（§5.1） |
| `p_rank` 计算 | 私榜百分位排名（§5.4） |
| 4 个 HEBO 基线 | Context-Random / Random-Hyperopt / LGBM-Hyperopt / MaxUCB-Hyperopt（附录 G） |
| Context Blends 生成脚本 | 大规模 HEBO 搜索 + ensemble（§5.1 的支撑池来源） |
| **三族训练库依赖** | `pyproject.toml` **不含** xgboost / lightgbm / catboost ⇒ 训练侧必须自行补依赖 |
| Kaggle 原始数据 | 只有 `metadata.json`（聚合统计），**无训练/测试数据** |
| 支撑样本池完整性 | `top_10_submissions.json` **只有 10/22 个任务**（abalone、allstate、attrition、blueberry、crab_age、credit_fusion、influencers、insurance、loan_approval、molecules），而 Meta-Informed 论文口径是"**同类任务全给**" ⇒ **released 仓库的 k 只有 4–5，论文口径约 10**（见 §二.8），缺口直接影响 meta-informed 的可复现性与可比性 |

### 3. 复现性分析

| 维度 | 评估 |
|------|------|
| **源代码** | ✅ 已定位 `github.com/Y-artios/LLM_CASH_demo`（MIT），但 **⚠️ 仅含 LLM 生成侧 + 合成实验**，评估侧全缺 |
| **硬件需求** | **低**。**无 GPU、无预训练**——主实验为纯 API 调用（DeepSeek-R1）；训练 10 个 CatBoost/LGBM/XGBoost/MLP 用 CPU 即可 |
| **环境依赖** | Python 3.12 + `pip install .` 或 `uv sync`；`openai`（OpenAI SDK）。⚠️ **声明依赖不含 xgboost / lightgbm / catboost**，训练侧需自行追加 |
| **LLM 依赖** | **DeepSeek-R1（`deepseek-reasoner`）**，经 `--base-url` + `--api-key` 调用，支持任意 OpenAI 兼容端点；`OPENAI_API_KEY` 环境变量亦可 |
| **数据准备** | ⚠️ **需自行下载 22 个 Kaggle 赛题数据**（仓库不含）；支撑池需自行补齐（**仅 10/22**，补齐后 k 才达到论文口径的 ~10）|
| **复现难度** | ⭐⭐⭐ **中**。方法侧（prompt + 调用）开箱即用；**难点全在"评估 harness 需自建"**（训练 + bagging + greedy blending + `p_rank` + 4 个 HEBO 基线），以及**支撑池补齐（k: 4–5 → ~10）**与 Kaggle 数据下载 |
| **可行复现路径** | 1) `uv sync` → 2) 配置 DeepSeek/OpenAI 兼容端点 → 3) `generate-models --llm-model deepseek-reasoner --task kaggle_abalone` 复现 LLM 侧 → 4) **自建训练+blending+`p_rank` 评估** → 5) 自实现 4 个 HEBO 基线 |
| **预计耗时** | LLM 侧 1–2 天；**完整复现表 1 约 1–2 周**（评估 harness 是主要工作量）|

> **对本项目的含义**：第 4、5 步恰好与本仓库已有基础设施重合——`baselines/core/trainer.py`（训练/指标）、`examples/run_all_baselines.py`（统一跑批）、以及已有的 HEBO 相关依赖（`hb.py` 走 SMAC3，MaxUCB 已有基线）。**本仓库比原作者仓库更适合承载完整复现**。

---

## 七、与你的 CASH/CRS 研究的相关性

本文是与你方法**路线最直接对撞**的一篇：同样是"知识 → 配置推荐"，同样用 LLM，同样解 CASH。差异在**知识形态**：

| 维度 | 本文（LLM-Cash） | 你的 CASH-CRS |
|------|-----------------|--------------|
| **知识形态** | **上下文支撑样本**（`(元数据, 配置)` 对，塞进 prompt） | **结构化知识库**（检索 + 排序） |
| **知识获取** | 间接: LLM 从 prompt 里的样例隐式归纳 | 显式: 特征相似度检索 → Δ 排序 |
| **推荐粒度** | 一次输出 10 个配置（ensemble 导向） | 配置推荐（CRS 检索排序） |
| **是否迭代** | ❌ 无 | 取决于你的设计 |
| **搜索空间** | 4 族 × 手工离散网格 | 23 算法 / 153 轴 ConfigSpace（含条件子空间）|
| **评测** | 22 Kaggle + `p_rank` + 10-model 预算 | 待定 |

### 三点具体启示

1. **它给了你现成的、可对标的评测协议**：`p_rank` + 22 Kaggle + 统一 10-model 预算 + 8 seeds + 90% CI。若要横向比较，**采用同一套协议与同一批赛题是最省力的可比性来源**；本文也不含 LLM-vs-LLM 横评（见下），这块空白正由你来填。
2. **`Context-Random` 是你必须设的对照基线**。它专门用来排除"性能来自候选池质量而非知识"这一混杂因子。**你的增益必须显著超过"从同一优质池里随机抽"的水平**，否则审稿人可以用本文的这条基线同样质疑你。
3. **⚠️ 知识库同源风险**：本文的支撑池来自 **HEBO 大规模搜索**。如果你的知识库与它同源（或同样由大规模 HPO 产生），那么你相对它的增量会被这条基线吃掉——**建议让两边的知识来源在叙事上明确区分**（例如强调你的知识是"结构化、可检索、跨算法泛化"的，而非"一批好配置的上下文罗列"）。
4. **它证明了"无迭代 + 单次生成"能做到 p_rank 72.7**。这既是压力也是机会：压力在于简单路线已有效；机会在于它自承的失效区间（**小数据集、高特征/样本比**）恰是"检索式知识库"可能更有优势的地方——**可作为你方法差异化的切入点**。
5. **⚠️ 对标它的 72.69 之前，必须先补支撑池**：官方仓库只放出 10 个任务（5+5）的 `top_10_submissions.json`，而 `create_prompt.py` 会**静默跳过**缺该文件的任务（只 print 一行 Warning），照搬仓库跑出的 Meta-Informed 实际只有 **k = 4–5**，论文口径却是"**同类任务全给**"（≈10）。**k 的差异会直接污染可比性**——而论文 §4 恰恰论证了"k 越大 LLM 优势越大"。因此若要引用表 1 的 72.69 做对标，**必须先把 k 补齐到论文口径**，或在报告中明确标注这是在更小 k 下的结果。

---

## 八、结论

本文是**把 CASH 明确重述为"元学习 + LLM in-context 推断"**、并主张**取消搜索循环**的代表性工作。它的贡献不在算法创新，而在三点：① 用**干净的消融设计**（Zero-Shot / Meta-Informed / Context-Random）把"预训练知识""跨任务知识""候选池质量"三者分离；② 用 **22 个 Kaggle 真实榜单 + `p_rank` + 8 seeds + 统一 10-model 预算**建立了目前这一批次里最严格的评测协议；③ 证明**无需 GPU、无需训练、单次前向**即可拿到平均 p_rank **72.69**（上界 Context Blends 77.72）。

但它的局限同样清楚：**Meta-Informed 相对 Context-Random 只净赚 +2.67**，净增益偏小；**它的"CASH"只有 4 个同质算法族**（空间基数其实不小，≈1.6×10¹⁴，短板是族数与无条件空间结构，见 §四.2）；**它的知识来自昂贵的 HEBO 搜索产物**却未计入成本；**无迭代反馈**，在小数据/宽数据上失效。

**对你而言**：这是**必须纳入对比的同类竞争对象**（同样"知识驱动 LLM 解 CASH"，年份 2025/26，有源码），且其评测协议可直接复用。但复现时须注意三点（均经本地源码核对）：① **官方仓库只开源了 LLM 生成侧**（训练 / bagging / greedy blending / `p_rank` / 4 个 HEBO 基线全缺）；② **`pyproject.toml` 声明依赖里没有 xgboost / lightgbm / catboost**，训练侧连依赖都要自己补；③ **支撑池只有 10/22 个任务**，代码会静默跳过缺失者，**实际 k 只有 4–5 而论文口径约 10**，不补齐就与表 1 的 72.69 不可比。评估 harness 与支撑池补齐这两步正好落在本仓库已有基础设施的范围内。

**源码位置（本题重点）**：`https://github.com/Y-artios/LLM_CASH_demo` —— PDF（ICLR 2026 双盲版）中的链接已被剥离，必须从 arXiv HTML 版 (`arxiv.org/html/2510.26510v3`) 的 `<a href>` 取得。**该仓库已下载到本地**：`Baselines/1.基线相关论文及阅读报告/LLMs as In-Context Meta-Learners for Model and Hyperparameter Selection.pdf-586d33cd-d6f5-4d8b-aa95-b6e7800dd977/LLM_CASH_demo-main/LLM_CASH_demo-main/`（55 个文件、7 个 `.py`）；本报告中所有 **⚠️ 代码核对** 条目均据其源码实读得出。

---

## 九、这个仓库是不是论文的 demo？能否运行、输入输出是什么、能否迁到我的数据集？

> 本节为针对"能不能用"的四问四答。**判定依据是本地源码 + `pyproject.toml` 的静态实读**（未实际执行 `uv sync` / 未实际发起 API 调用）；凡标注"需实测确认"的项，均建议先跑一次冒烟测试。

### Q1：是不是论文的 demo？能否运行？

**是官方 demo，但只是"论文的一半"。** 仓库 README 自称 *"the official implementation of the paper"*、BibTeX 与论文一致，可确认官方身份；但它的覆盖面只到**生成侧**：

| 入口 | 对应论文部分 | 能否运行 | 原因 |
|---|---|---|---|
| `ridge-exp` | §4 合成 Ridge 实验（+ 附录 A） | ✅ **完全可跑** | **自包含**：任务由代码生成（`tasks.py: sample_task`），真值由 RMT 闭式解算出（`best_lambda.py`），指标/基线/绘图数据全在 `ridge_exp.py`。依赖仅 `numpy/scipy/scikit-learn/pandas/tqdm`，全在 `pyproject.toml` 里 |
| `ridge-exp --model mean` / `--model logistic-classifier` | §4 的两条非 LLM 基线 | ✅ **可离线跑，无需任何 API key** | 只有 LLM 分支才会走 `llm_call()` → `openai.OpenAI(...)`；两个基线走 `np.mean(np.log10(...))` 与 `LogisticRegression` 纯本地计算 |
| `generate-models` | §5.1 的 LLM 生成侧 | ✅ **可跑，但只产出 `models.json`** | 拼 prompt → 调 API → 抽 JSON → 落盘。**没有训练、没有评估** |
| 表 1（22 Kaggle 的 `p_rank` = 72.69） | §5.5 主结果 | ❌ **无法复现** | 训练 / CV bagging / greedy blending / `p_rank` / 4 个 HEBO 基线 / Context Blends 生成脚本 / Kaggle 原始数据 **全部缺失**；且**声明依赖不含 xgboost/lightgbm/catboost** |

**一句话**：把它当"**提示词工程 + API 调用的可运行样例**"是成立的；当"**能复现论文表格的代码**"不成立。

**运行前提**（`generate-models` 路径）：
- **端点与 key 的实际语义比 README 说的绕**：代码是"`--base-url` 与 `--api-key`/`OPENAI_API_KEY` **都没给**"才 `raise Exception("No base_url provided.")`。三种情况分别表现为：① 两者都缺 → 仓库自抛异常；② **只给 `--api-key`** → 不报错，但会**连到 OpenAI 官方端点**（十有八九不是你要的 DeepSeek/Qwen 网关）；③ **只给 `--base-url`** → 仓库不报错，随后由 SDK 抛 api_key 未设置。⇒ **实践上必须两个都给**；
- **`--task` 必须显式传**：它既无默认值也不是 `required=True`，漏传会走到 `Path / None / "metadata.json"` → `TypeError`；
- 需要 Python **3.12**；
- 若服务端不返回 `reasoning_content`，`--save-reasoning` 只会打印 "No reasoning content found" 并跳过；
- `seed=42` 会被传进 `chat.completions.create`，但**是否生效取决于 OpenAI 兼容服务端是否支持 `seed`**（需实测确认）。

### Q2：输入是什么？输出是什么？

两个入口的 I/O 完全不同，**都不吃"真实样本数据"**——喂给 LLM 的从来只是**聚合统计与配置**。

#### A. `ridge-exp`（合成实验）

| | 内容 |
|---|---|
| **CLI 输入** | `--model`（`mean` / `logistic-classifier` / 任意 LLM 名，默认 `qwen2.5-72b-instruct`）、`--rep`（默认 100）、`--k-grid`（默认 `[0,1,2,5,10,15,20,50,100]`）、`--temperature`（默认 0.1）、`--dim`（默认 2）、`--log-dir`、`--base-url`、`--api-key` |
| **外部文件输入** | **无**。任务由 `sample_task(d)` 程序化生成：`n1,n2 ~ U{10..500}`；`mu1 = 1⃗`、`mu2 = −ε⊙1⃗`（`ε ~ U(0,2)`，保留 2 位）；`α1,α2 ~ U(0,0.9)`（保留 2 位）；协方差为 AR(1) Toeplitz `Σ_ij = α^{|i−j|}`；λ\* 由 `find_best_lambda()` 的 RMT 固定点解算出 |
| **喂给 LLM 的实际 payload** | `LAMBDA_GRID` + 每个支撑任务的 `{task_id, n1, n2, mu1, mu2, alpha_1, alpha_2, lambda_star}` + 目标任务的同结构（不含 `lambda_star`），最后要求"只输出一个数字"（`max_tokens=5`） |
| **输出** | 一个 CSV：LLM 路径 → `records_{model}_T{temp}_N{rep}.csv`；基线路径 → `records_{model}_N{rep}.csv`。列 = **`k, lambda_pred, best_lambda, regret, is_correct, grid_dist`**，每行 = 一次 (rep, k) 试验 |

#### B. `generate-models`（表格任务）

| | 内容 |
|---|---|
| **CLI 输入** | `--task`（必传）、`--zero-shot`（开关，默认 meta-informed）、`--llm-model`（默认 `deepseek-reasoner`）、`--seed`（默认 42）、`--temperature`（默认 **1.0**）、`--models-dir`、`--tasks-dir`、`--output-dir`（默认 `.`）、`--base-url`、`--api-key`、`--save-prompt`、`--save-reasoning` |
| **外部文件输入（4 类）** | ① 系统提示词 `prompts/{zero_shot,meta_informed}_system_prompt.txt`；② 目标任务的 `tasks/<task>/metadata.json`；③ meta-informed 时的**同类支撑集** `tasks/*/metadata.json` + `tasks/*/top_10_submissions.json`；④ 模型网格 `models/{catboost,lgbm,skmlp,xgboost}/hyperparameter_grid.json` |
| **实际喂给 LLM 的内容** | 超参网格（Markdown 化，含每个超参的 `dtype` 与全部候选值）+ 支撑任务的元数据与 top-10 配置 + 目标任务元数据 + （zero-shot 时）待填的 JSON 骨架 |
| **输出** | **`models.json`** —— LLM 给出的 10 个配置，结构 `{"models": {"<family>": {"columns": [...超参名...], "values": [[...], ...]}}}`；可选 `user_prompt.txt`（`--save-prompt`）与 `reasoning.txt`（`--save-reasoning`）。**输出里没有任何性能数字** |

> **关键**：`generate-models` 的输出**不能直接当结果用**。它到"10 个配置"就停止；这 10 个配置**能不能训出来、效果如何、算不算赢**，仓库一概不提供。

### Q3：能否迁移到我的数据集上？

要分成两个目标回答，结论差别很大：

#### (a) 只想"让 LLM 对我的数据集出配置" → ✅ **可以，工作量很低（约 1 天内）**

因为这部分的迁移面只有**数据描述文件**与**超参网格文件**，代码本身**不需要改**：

1. **写一个 `metadata.json`**，放在 `tasks/<my_task>/` 下，**字段必须与 `kaggle_abalone/metadata.json` 完全同构**（外层套 `dataset` 键）：
   `dataset.{name, prediction_type, score_name, n_train, n_test, total_samples, train_test_ratio, features.{total, numeric_features, numerical_range_avg, categorical_features, unique_values_per_categorical.{min,max,median,mode}}, missing_data.{has_missing, total_missing_values, data_density}, target_values.{target_min, target_max, target_mean, target_median, target_std, target_skewness, target_kurtosis}}`
2. **`prediction_type` 的措辞是有硬约束的**：代码判断是 `task_type = "regression" if "regression" in metadata["dataset"]["prediction_type"] else "classification"`。所以**必须包含子串 `regression`，否则一律被当成分类**；而支撑集筛选是 `if task_type in meta_json["dataset"]["prediction_type"]`，即分类任务要求同类任务的字符串**也含 `classification`**。**若你把类型写成 `binary-cls` 这类自定义缩写，支撑集会全部匹配失败并被静默跳过（k 变 0）**。
3. **要换算法族 → 新建网格文件即可，无需改代码**：`models/<my_family>/hyperparameter_grid.json`，格式 `{ "<param>": {"dtype": "str|int|float", "values": [...]} }`。代码自动把 `models/` 下**所有子目录**当族（`models_list = [p.name for p in models_root.iterdir() if p.is_dir()]`）。
   ⚠️ **陷阱**：`models/` 下**任何**子目录都会被当成族并要求存在 `hyperparameter_grid.json`，否则 `create_hyperparameter_grid()` 直接 `FileNotFoundError` **硬崩**（对比之下，`tasks/` 下缺文件只是 Warning + 跳过）。
4. **自定义目录要传"父目录"而不是目录本身**：代码是 `Path(args.tasks_dir) / "tasks"`，即要求 `./myroot/tasks/…` 存在；`--models-dir` 同理要求 `./myroot/models/…`。CLI 帮助文字与实际行为不一致，容易踩。
5. ⚠️ **代码不做任何输出校验**：论文所述"越界投影到最近网格点 / 非法类别重采样"在 `generate_models.py` 里**并不存在**，它只做 JSON 抽取与 `.5 → 0.5` 的小数修补。**所以迁到你的数据集后，LLM 是否给出了网格外的值，必须你自己校验。**

#### (b) 想复现论文那张表（22 Kaggle `p_rank`）→ ❌ **不可行**

训练/bagging/blending/`p_rank`/HEBO 四基线/原始数据/训练库依赖**全部不在仓库里**（详见 §六.2 的缺失清单）。

#### (c) 两个**语义层面**的迁移障碍（最容易被忽略，但会决定工作是否有意义）

- **`p_rank` 依赖"外部榜单"**：它是 Kaggle 私榜百分位排名，需要有一个公开排行榜才能定义。**你自己的数据集若没有榜单，`p_rank` 无从计算**，必须替换为你自己的指标（CV / 测试集分数）——**替换后就不能与论文的 72.69 直接对比**。
- **`Context-Random` 依赖"一批优质配置池"**：这条基线被作者用来隔离"性能来自候选池质量还是 LLM 知识"。**它要求你事先已有一批（几十个）在该数据集上验证过的配置**。若无，你不仅构造不出这条关键对照，也**无法回答"LLM 的增益是不是抽签抽来的"**——而这正是审稿必问的问题。

### Q4：还需要什么额外准备？

按优先级列出（★ = 不做就跑不通；☆ = 不做则结论不可信）：

| # | 准备项 | 说明 |
|---|---|---|
| ★ 1 | **Python 3.12 环境** | `uv sync` 或 `pip install .` |
| ★ 2 | **补装三族训练库** | `xgboost` / `lightgbm` / `catboost` **不在声明依赖里**，要自己加，否则只有 SKMLP 能训 |
| ★ 3 | **OpenAI 兼容端点 + key** | `--base-url` + `--api-key`（或 `export OPENAI_API_KEY=`）；两者都要给 |
| ★ 4 | **`metadata.json`（含 `dataset.` 前缀）** | 统计口径要与论文对齐：`train_test_ratio = n_train/n_test`、`numerical_range_avg`、`unique_values_per_categorical.{min,max,median,mode}`、`target_values.{min,max,mean,median,std,skewness,kurtosis}`。**这些是喂给 LLM 的全部信息，口径不同就是另一个任务** |
| ★ 5 | **自行准备数据集原始数据** | 仓库只有聚合统计，**一行原始数据都没有** |
| ★ 6 | **评估 harness（工作量主体）** | 训练 10 个配置 + CV bagging + feedforward greedy blending（Caruana 2004）+ 指标 + 你的 `p_rank` 等价物。**这一层仓库完全没有** |
| ☆ 7 | **同类任务的 `top_10_submissions.json`** | 仅 meta-informed 需要；列 = 该族全部超参 + `mean_score` + `prank`；**必须是"其他任务"**（当前任务会被自动排除）；论文口径要 k≈10，仓库只给了 5+5 |
| ☆ 8 | **`Context-Random` 对照基线** | 从同一配置池均匀抽 10 个。**没有它，你的增益无法与"抽签"分离** |
| ☆ 9 | **完整对标则再加 3 条 HEBO 基线** | Random-Hyperopt / LGBM-Hyperopt / MaxUCB-Hyperopt（α=0.5），需自行实现 |
| ☆ 10 | **冻结 LLM 版本与日期** | DeepSeek-R1 等服务端模型会静默升级；复现须记录调用时间与模型标识 |

### 建议的最快上手路径（3 步）

1. **先跑完全可跑的那半**，确认环境与依赖无误（**不需要 API key**）：
   `uv run ridge-exp --model mean --rep 10 --k-grid 1,2,5 --dim 2 --log-dir results/`
2. **再用 `--zero-shot --save-prompt` 跑一个已有任务**，把 `user_prompt.txt` 拿出来看清 prompt 的真实格式——**这是核对论文附录 C.1 模板与代码差异最直接的方式**（也是本报告 §二.2 那条 ⚠️ 的证据来源）：
   `uv run generate-models --task kaggle_abalone --zero-shot --llm-model deepseek-reasoner --output-dir results/ --save-prompt --base-url <URL> --api-key <KEY>`
3. **最后才是迁移**：按 Q3(a) 写好你自己的 `metadata.json` 与 `models/<family>/hyperparameter_grid.json`，先跑 zero-shot 打通链路，再决定是否要补支撑池以启用 meta-informed。**评估层与 `Context-Random` 建议直接落在本仓库已有的 `baselines/core/trainer.py` + `examples/run_all_baselines.py` 上**，比在原作者仓库里补更快。

> **总结判断**：**这个仓库值得用作"提示词与调用方式的参照实现"**（可跑、可读、许可证宽松 MIT），但**不能当作"论文复现包"**。迁移到自有数据集的**生成侧是低成本的**（写两个 JSON 即可），**真正的成本在评估侧与对照基线**——而这部分恰好是本仓库已有积累的地方。
