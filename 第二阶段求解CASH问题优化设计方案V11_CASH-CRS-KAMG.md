# KRG-CASH：面向 CASH 问题的知识引导检索与生成方法（V11）

---

# 一、研究背景、问题分析与研究目的

## 1. 研究背景

CASH（Combined Algorithm Selection and Hyperparameter optimization）\[1\] 要求在给定数据集与有限评估预算下，同时决定使用哪一类算法以及该算法使用什么超参数配置。算法与超参数的联合空间远大于单一算法的超参数空间，直接把全部候选交给通用优化器搜索的代价很高。围绕这一困难，已有工作形成了三种不同的组织方式。

其一，**先缩小算法范围，再优化超参数**。Auto-Model \[2\] 与 Auto-CASH \[3\] 先在历史任务上训练元学习器、为新任务推荐算法，再把超参数优化限制在被推荐的算法内；Auto-TSF \[4\] 同样以元学习器完成算法选择，随后用异步并行 HPO 优化所选算法的超参数。这一路线把 CASH 拆成“算法选择 + 超参数优化”两个先后阶段，是本文最直接参照的框架。

其二，**在算法与超参数的联合空间上直接搜索**。以随机搜索 \[5\]、贝叶斯优化 \[6, 7\] 或进化算法在联合空间内迭代采样，不在结构上显式区分两个阶段；其代价是联合空间维度高、冷启动慢。

其三，**用 LLM 一次生成完整配置**。LLM-CASH \[8\] 与 AutoMHS-GPT \[9\] 主张取消迭代搜索，由模型直接输出“算法 + 超参数”；其代价是提议只依赖模型先验，不利用本任务的实测反馈。

此外，以 OPRO（Large Language Models as Optimizers）\[10\] 为代表的 LLM 优化研究表明，大语言模型可以依据上下文中的历史解与目标值迭代提出新解，在提示优化及若干黑盒优化任务上表现出类似局部搜索或梯度下降的行为。但 OPRO 的优化对象主要是自然语言提示或低维连续变量，并不直接处理 CASH 的异构模型族选择、条件参数空间、配置合法性约束与验证集选择问题；本文借鉴其“历史—提议—评估”的迭代范式，并将其与结构化知识层、候选合法性校验和任务内实测反馈结合。

本文沿用第一条路线的两阶段结构，但两个阶段的内容与上述工作不同：第一阶段不是一次性锁定算法，而是从历史配置中检索出一批完整配置作为起点；第二阶段不是对单一算法做 HPO，而是在这批起点附近做知识引导的邻域生成。

本文提出的方法称为 **KRG-CASH**（Knowledge-guided Retrieval and Generation for CASH，知识引导的检索与生成方法）。其第一阶段检索模块从 168 个原始元特征中按 6 个视图选取 35 维视图特征，经带符号权重加权融合计算数据集相似度，再经分任务候选池构造、ConfigSpace 适配、融合排序与去重回填，为目标任务生成 Top-50 可执行配置队列；每个条目同时携带源数据集、相似度、配置质量分、组内排名与 `queue_index`。在 Benchmark V3 的 30 个基准数据集（14 分类、16 回归）上，所有候选算法、数据划分与评估口径统一，第一阶段队列与后续第二阶段共享同一训练/验证矩阵。第二阶段知识引导生成模块在队列热启动之后，利用离线构建的两类知识对象——**共性知识**（KT 参数规则表，回答参数在跨数据集意义上应往哪调）与**个性知识**（KTG 族级地形，回答在相似数据集上当前族参数移动一档的实测效应）——装配每轮提示词，由 LLM 每轮生成 5 条候选配置并实测，形成“生成—实测—更新”的闭环。该两阶段结构把历史配置迁移、离线统计知识与任务内反馈统一在同一个 100 次评估预算内。

进一步分析端到端搜索过程后发现了一个易被搜索算法本身掩盖的结构性问题。**共享预处理管线对所有模型族统一执行训练集拟合的 IQR 离群值裁剪。** 该操作最初用于抑制长尾特征对距离、梯度和正则化的影响，对线性模型、SVM、KNN、MLP 等尺度敏感模型有保护作用；但同一裁剪同样作用于 RandomForest \[11\]、ExtraTrees \[12\]、GBDT \[13\]、XGBoost \[14\]、LightGBM \[15\]、CatBoost \[16\] 与 HistGradientBoosting 等树模型。离线同配置对照实验显示，移除树模型的 IQR 裁剪可以在多个数据集上带来大幅改善：`online-shoppers` 分类 Accuracy 提升约 6.06pp，`pol_201` 回归 $R^2$ 提升约 0.1064，`socmob_541` 提升约 0.04\~0.20，`elevators_216` 提升约 0.015\~0.028，`airfoil_self_noise` 提升约 0.006\~0.015；与此同时，`diabetic-retinopathy` 上的非树模型 `linear_model` 在移除裁剪后下降约 2.6pp。这一对照直接揭示了 CASH 共享预处理的结构性矛盾：**同一套裁剪规则对不同模型族具有相反的归纳偏置，既可能压掉树模型依赖的尾部信号，也可能削弱非树模型需要的尺度保护。** 为此，本文将模型族自适应预处理模块 MFAP（实现名 `mfap`）作为 KRG-CASH 方法的组成部分：共享数据准备统一执行划分、插补与编码，MFAP 则在模型族确定后按树族/非树族选择 IQR 裁剪策略。该区分既保证基线之间采用一致的数据处理标准，也使模型族相关的预处理差异被显式限定在 KRG-CASH 方法内部。

本文在 100 次评估的统一预算下给出完整方法与全量验证：KRG-CASH 在 30 个数据集 × 3 个随机种子上 90/90 成功，分类平均 Accuracy 0.885988、回归平均 $R^2$ 0.782015；相对同架构但未启用 MFAP 的基础配置，分类提升 +0.5469pp（10 胜 4 负，Wilcoxon $p=0.1487$），回归提升 +0.019108（12 胜 4 负，Wilcoxon $p=0.02899$）；在六个公开基线与同架构基础配置的全部对比中，本文方法两个平均主指标均最高，回归对全部可配对基线经 Holm 校正后显著，分类均值与平均名次更优但统计证据有限。全文按问题分析、方法设计、实验验证与边界讨论的顺序展开。

## 2. 问题定义与问题分析

### 2.1 CASH 问题定义

CASH（Combined Algorithm Selection and Hyperparameter Optimization）\[1\] 是 AutoML 中的核心问题之一\[20, 21\]，要求在有限的计算或评估预算下，同时选择学习算法（或模型族）并确定其超参数配置。与仅优化单一算法超参数的传统 HPO 不同，CASH 需要在多个候选模型族之间进行选择；此外，不同模型族对数据与特征的处理需求并不相同，例如 SVM、KNN 等尺度敏感模型通常依赖特征标准化，而树模型通常不需要此类变换；AutoML 系统通常将预处理、模型选择与超参数优化组织为相互关联的 pipeline 决策\[20, 21\]。前期实验观察表明，部分处理环节的效果并非与模型族无关：同一处理策略在不同模型族上可能产生不同甚至相反的影响，模型族与处理策略之间存在条件依赖。若将此类处理环节固定为与模型族无关的统一操作，配置评估结果将混杂模型族与处理策略之间的交互效应，难以反映算法选择与超参数优化的真实差异。因此，本文将模型族相关处理策略纳入 CASH 的候选配置定义，将候选配置表示为三元组

$$
c=(f,\theta,P_f),
$$

其中 $f\in\mathcal{F}$ 为候选学习算法（模型族），$\theta\in\Theta_f$ 为模型族 $f$ 的条件超参数配置，$P_f\in\mathcal{P}_f$ 为**模型族相关处理策略**（model-family-specific processing policy），用于描述模型族 $f$ 所采用的数据变换、特征适配或其他处理环节的策略选择，$\mathcal{P}_f$ 为模型族 $f$ 允许的处理策略集合。给定候选模型族集合 $\mathcal{F}$，合法配置集合为

$$
\mathcal{C}=\bigcup_{f\in\mathcal{F}}\{(f,\theta,P_f)\mid \theta\in\Theta_f,\ P_f\in\mathcal{P}_f\}.
$$

记目标数据集为 $D=(X,y)$，任务类型为 $\tau\in\{\text{分类},\text{回归}\}$，训练集与验证集分别为 $D_{\text{train}}$ 与 $D_{\text{val}}$。CASH 在有限评估预算 $B$ 下寻找使验证损失最小的配置：

$$
c^\star=(f^\star,\theta^\star,P^\star)
=\arg\min_{c=(f,\theta,P_f)\in\mathcal{C}}\;
\mathcal{L}\big(f,\theta,P_f;D_{\text{train}},D_{\text{val}}\big)
\quad\text{s.t.}\quad
\operatorname{cost}(f,\theta,P_f)\le B,
$$

其中 $\mathcal{L}(\cdot)$ 为验证集上的损失或选择准则，$\operatorname{cost}(\cdot)$ 表示一次配置评估消耗的预算（如评估次数或时间），$P^\star$ 为最优模型族对应的处理策略。最终选定配置 $c^\star$ 后在 $D_{\text{train}}\cup D_{\text{val}}$ 上重新训练，并在独立测试集 $D_{\text{test}}$ 上评估一次，以报告泛化性能。当所有模型族使用同一个固定处理策略、即 $P_f$ 不随 $f$ 变化时，上述定义退化为经典 CASH 的二元配置 $(f,\theta)$ 形式；将 $P_f$ 显式纳入配置空间后，CASH 的决策范围同时覆盖算法选择、超参数优化与模型族相关处理策略选择。

与传统单算法超参数优化（HPO）相比，CASH 的主要困难在于：

1. 搜索空间是**异构、条件化**的：不同模型的超参数集合与可选处理策略不同，只有在选定模型族 $f$ 后其对应的 $\Theta_f$ 与 $\mathcal{P}_f$ 才被激活；
2. 算法选择、超参数优化与模型族相关处理策略选择**相互耦合**：某些模型族在特定数据集上具有先验优势，但其实际表现仍依赖相应的超参数配置与处理策略，需要通过任务内评估确认；
3. 单次配置评估代价高，CASH 通常只能进行**有限预算的序列决策**；
4. 目标数据集与候选模型族之间存在显著差异，既有历史评估知识难以直接复用，需要有效的**配置先验或搜索引导**。

上述定义和困难构成了本文方法设计的出发点。下面结合有限预算、知识利用与模型族差异，对本文需要解决的具体问题进行分析。

### 2.2 问题分析

CASH 的第二阶段要回答的问题是：**在评估预算有限、且目标数据集与知识库没有数据泄漏的条件下，如何让检索队列、离线知识与 LLM 的任务内反馈协同工作，并在不引入跨模型族信息失真的前提下完成 100 次评估内的算法与超参数联合搜索。** 该问题具体表现为以下四个方面。

**第一、队列评估结束后，搜索仍需要“下一步”，且需要适应 100 次预算的紧凑形状。** 第一阶段检索队列由检索分数排序，而不是由实测排序；队列前若干条评估完成后，当前最优配置并不是终点，继续在同一族内推进一档、换族重开或探索未覆盖区域都需要有依据的下一步决策。若按 50 条队列 + 10 轮 × 5 条 LLM 的方式分配 100 次预算，前一阶段占去一半预算，留给反馈驱动精修的轮数只有 10 轮。本文把标准预算形状固定为 **30 条队列热启动 + 14 轮 × 5 条 LLM**：队列仍然负责“广度”，但把更多轮次留给“实测—反思—再生成”的闭环，使知识层与任务内反馈能够更早介入。队列检索与后续搜索共享同一检索 profile、同一划分与同一评估口径，从而让预算分配对两类任务保持统一。

**第二、知识库里的经验没有被提取成可注入的形式。** 知识库能回答“某算法族的某参数，在什么条件下往哪个方向调整更好”，但这些结论有三个固有缺陷：尺度不可比（不同数据集的配置质量分量纲不同）、方向未必一致（同一参数在不同数据集上可能反向）、强弱差异巨大。若把原始统计直接写进提示词，LLM 无法区分“支撑数据集数为 162、一致率 0.81”与“支撑数据集数为 5、一致率 0.60”的差别。因此知识必须先经过数据集内标准化、跨数据集汇总、按证据强度分级三步，转成带方向、效应量、支持数据集数与一致率的结构化规则，再按当前搜索状态筛选注入；每一轮的方向建议还必须可追溯、可消融。

**第三、LLM 的提议缺少任务内实测参照，且在多轮低温度生成下需要防止重复提议与修复漂移。** AMG \[9\] 与 LLM-CASH \[8\] 的提示词包含任务描述、搜索空间与通用经验，但不包含当前搜索状态的局部结构：哪些配置已经评估、当前最优位于哪个参数区间、与其相差一个参数档位的邻居在相似数据集上的实测效应是多少。缺少这些参照，模型只能依据预训练分布提出“通常表现不错”的配置，而无法估计“从当前配置出发、沿某个参数方向移动一档的期望收益”。本方法通过历史块、族统计、共性规则与个性地形提供这些参照。在 `temperature=0.0` 的设置下，LLM 仍可能重复提出与历史相同的配置；如果仅展示 best-10 与 recent-10，模型看不到此前全部 LLM 提议的完整去重记忆。另一方面，若一次响应中的某些配置越过 ConfigSpace 约束，仅发送问题列表进行修复容易丢失原任务的上下文。因此本方法使用 llm-only 的紧凑 tried memory 记录此前全部 LLM 提议以避免重复，并采用 `repair_variant=full`：把完整原提示词与问题清单一并重发，减少修复漂移。

**第四、共享预处理中的统一 IQR 离群值裁剪与模型族特性不匹配。** 现有共享预处理对数值列先做均值插补，再对所有模型统一执行训练集拟合的 `_OutlierClipper(factor=1.5)`：

$$
x_{\text{clip}}=\min\left(\max\left(x,\ Q_1-1.5\,IQR\right),\ Q_3+1.5\,IQR\right).
$$

该操作对 CASH 搜索空间中的树模型与非树模型产生相反效果。对线性模型、SVM、KNN、MLP、SGD 等尺度敏感模型，IQR 裁剪可以抑制长尾特征对距离、梯度与正则化的影响，是必要的；但对树模型，裁剪是逐特征单调截断：超过上下界的全部取值被压到同一端点，尾部不同样本之间的相对次序以及可供分裂使用的阈值分辨率被折叠，而树模型本身对离群值并不依赖标准化，尾部取值往往承载重要判别信号。因此，把同一裁剪强加给全部模型族，在算法层面等价于对候选配置的输入分布施加了一种**随模型族而异的隐式假设偏差**：同一个特征表示对线性模型更安全，却对树模型更保守甚至有害。

这一判断通过“保持完整配置不变、仅切换 clip 开关”的离线对照获得直接证据（表 1）。表 1 中，`online-shoppers` 分类 Accuracy 从 0.8435 提升到 0.9041（+6.06pp，3 个随机种子复核 +5.45\~+5.49pp），`pol_201` 回归 $R^2$ 从 0.8777 提升到 0.9842（+0.1064，MSE 从 204.5 降至 26.5，降幅约 87%），`socmob_541` 从 0.639\~0.692 提升到 0.676\~0.891（+0.04\~0.20），`elevators_216` +0.015\~0.028，`airfoil_self_noise` +0.006\~0.015，`seoul-bike` +0.0135，`wine-reviews` +0.003\~0.005，`support2` +0.22pp。相反，`diabetic-retinopathy` 上的 `linear_model` 在移除裁剪后下降 2.6pp（0.7739→0.7478），说明非树尺度敏感族需要保留裁剪保护。于是正确的设计不是 `no_clip` 或维持 `default`，而是把裁剪权限下放到模型族：**树模型族不裁剪，非树尺度敏感族仍按训练集拟合 IQR clipper**，即模型族自适应预处理模块 MFAP（代码实现名 `mfap`）。

**表 1：IQR 裁剪的离线同配置对照（保持原配置不变，仅切换 clip）**

<table style="min-width: 175px;" data-md-table-layout="%7B%22c%22%3A%5B180%2C91%2C195%2C188%2C128%2C135%2C266%5D%7D">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>数据集</p></th><th colspan="1" rowspan="1"><p>任务</p></th><th colspan="1" rowspan="1"><p>指标</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>默认（IQR 裁剪，seed42）</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>同配置 no-clip</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>变化</p></th><th colspan="1" rowspan="1"><p>3 个随机种子复核</p></th></tr><tr><td colspan="1" rowspan="1"><p>online-shoppers</p></td><td colspan="1" rowspan="1"><p>分类</p></td><td colspan="1" rowspan="1"><p>Accuracy</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8435</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.9041</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+6.06pp</p></td><td colspan="1" rowspan="1"><p>seed43 +5.45pp，seed44 +5.49pp</p></td></tr><tr><td colspan="1" rowspan="1"><p>pol_201</p></td><td colspan="1" rowspan="1"><p>回归</p></td><td colspan="1" rowspan="1"><p><span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span> / MSE</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8777 / 204.5</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.9842 / 26.5</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.1064 / −87%</p></td><td colspan="1" rowspan="1"><p>seed43/44 +0.08~0.09</p></td></tr><tr><td colspan="1" rowspan="1"><p>socmob_541</p></td><td colspan="1" rowspan="1"><p>回归</p></td><td colspan="1" rowspan="1"><p><span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.639~0.692</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.676~0.891</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.04~0.20</p></td><td colspan="1" rowspan="1"><p>3 个随机种子均提升</p></td></tr><tr><td colspan="1" rowspan="1"><p>elevators_216</p></td><td colspan="1" rowspan="1"><p>回归</p></td><td colspan="1" rowspan="1"><p><span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.872~0.895</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.900~0.916</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.015~0.028</p></td><td colspan="1" rowspan="1"><p>3 个随机种子复核</p></td></tr><tr><td colspan="1" rowspan="1"><p>airfoil_self_noise_44957</p></td><td colspan="1" rowspan="1"><p>回归</p></td><td colspan="1" rowspan="1"><p><span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.9518~0.9617</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.9657~0.9672</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.006~0.015</p></td><td colspan="1" rowspan="1"><p>3 个随机种子复核</p></td></tr><tr><td colspan="1" rowspan="1"><p>seoul-bike</p></td><td colspan="1" rowspan="1"><p>回归</p></td><td colspan="1" rowspan="1"><p><span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7915</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8050</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.0135</p></td><td colspan="1" rowspan="1"><p>单次探针</p></td></tr><tr><td colspan="1" rowspan="1"><p>wine-reviews</p></td><td colspan="1" rowspan="1"><p>回归</p></td><td colspan="1" rowspan="1"><p><span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.4173</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.4222</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.003~0.005</p></td><td colspan="1" rowspan="1"><p>3 个随机种子复核</p></td></tr><tr><td colspan="1" rowspan="1"><p>support2</p></td><td colspan="1" rowspan="1"><p>分类</p></td><td colspan="1" rowspan="1"><p>Accuracy</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7924</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7946</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.22pp</p></td><td colspan="1" rowspan="1"><p>单次探针</p></td></tr><tr><td colspan="1" rowspan="1"><p>diabetic-retinopathy</p></td><td colspan="1" rowspan="1"><p>分类</p></td><td colspan="1" rowspan="1"><p>Accuracy（linear_model）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7739</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7478</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>−2.6pp</p></td><td colspan="1" rowspan="1"><p>非树模型保留裁剪的反例</p></td></tr></tbody>
</table>

对应地，本方法的解决方案分为四层，与后文技术路线一一对应：

第一，**构建并注入两类知识**：共性知识按任务、竞争族与当前区间筛选后注入，个性知识按源块聚合并给出单参数一档方向，两者与历史块共同构成 LLM 的局部证据。

第二，**固定面向 100 次预算的邻域搜索协议**：前 30 条队列评估作为热启动，后 14 轮 × 5 条 LLM 候选承担局部精修与换族探索；使用 llm-only tried memory 与 `full repair`，在 qwen4 上统一采用 `temperature=0.0`、thinking off；单 trial 超过 900 秒记为 CRASHED，防止长尾配置拖垮整个 run。

第三，**引入模型族自适应预处理模块 MFAP（实现名** `mfap`**）**：将 IQR 裁剪从共享数据准备层移到模型族相关预处理层；共享数据准备对所有方法统一执行划分、插补与编码，MFAP 在候选模型族确定后按模型族分流——树族不裁剪，非树族在当前训练集上拟合 `_OutlierClipper(factor=1.5)` 后变换 train/val/test；拟合过程不接触测试数据，最终 train+val 重拟合沿用同一逻辑。`preprocess_variant=default` 保持历史行为，`no_clip` 为全不裁剪，`mfap` 是 MFAP 的方法配置名。

第四，**全链路审计与可复核**：每轮 prompt/response、规则/地形审计、候选 `source`、`rule_ids`、`active_families`、选择结果与 `recommendation.json` 全部落盘；对本文方法与基础配置、全部基线的差异按数据集级与 seed 级配对口径报告，明确哪些差异来自预处理、哪些来自搜索与知识层，并将 MFAP 三臂消融列为最终补充实验。

## 3. 设计目的

本文以第一阶段检索队列为起点，利用 **KT/KTG 知识层、llm-only 记忆与完整修复契约，以及模型族自适应预处理模块 MFAP（实现名** `mfap`**）**，完成有限预算内的算法选择与超参数继续优化，最终输出经真实评估验证的算法参数配置。验证方式围绕四个可检验子目标展开。

**第一，整体方法是否在控制预处理影响的条件下产生可解释的增量。** 判断标准是：在 30 个数据集 × 3 个随机种子、相同数据划分与 100 次评估协议下，将本文方法（启用 MFAP）与未启用 MFAP 的同架构基础配置 `KRG-CASH-Base` 进行配对比较，并检查提升是否伴随可解释的数据集与模型族变化（特别是树模型受益的数据集）。

**第二，方法与全部基线的相对位置。** 判断标准是：本文方法与 RS \[5\]、BO \[6, 7\]、AC \[3\]、AMG \[9\]、LLM-CASH \[8\]、LB-MCTS \[17\] 六个基线在平均主指标、数据集级平均名次、Top-1 次数、配对 Wilcoxon 检验 \[18\] 与 Holm 校正 \[19\] 后的显著性上的比较；同时报告基础配置对基线的相同比较，以区分“知识层已有能力”与“MFAP 新增改进”。

**第三，MFAP（**`mfap`**）是否真正解决了预处理偏差。** 判断标准是：离线同配置探针应显示树族数据集在移除裁剪后改善、非树族保留裁剪；全量结果中最终模型族分布应以树模型为主；最终需通过 `default / no_clip / mfap`（MFAP）三臂消融把模块增量与搜索增量分离。本文报告已完成的离线证据与全量结果，三臂消融作为最终补充实验，不把未验证部分写成结论。

**第四，决策与评估是否可审计、可复现。** 每个候选必须标注依据来源（历史 / 共性 / 个性 / 探索），每轮 prompt/response 与知识审计可复核；本文方法与基线的可用数据、缺失单元、复用结果、预处理差异与统计检验假设均在文中显式记录，避免把调参优势或预处理差异误读为搜索算法优势。

---

# 二、研究方案

## 2. 具体技术路线

本文提出的方法为 **KRG-CASH**（Knowledge-guided Retrieval and Generation for CASH）。其总体流程为：先由第一阶段检索模块检索 Top-50 完整配置队列并评估前 30 条作为热启动；随后由第二阶段知识引导生成模块基于共性知识（KT 参数规则表）与个性知识（KTG 族级地形）装配每轮提示词，由 qwen4-35b-a3b 以 temperature=0、thinking off 在 14 轮内每轮生成 5 条邻域配置并实测；方法内部的模型族自适应预处理模块 MFAP 将 IQR 裁剪推迟到模型族确定之后：树族不裁剪，非树族在当前训练集上拟合 IQR 裁剪器；最终按验证集选择准则 $J(c)$ 选优，在 train+val 上重拟合后对 test 评估一次。

总预算 $B=100$ 的切分依据是两段承担的任务不同。前一段解决“起点与广度”：前 30 条队列由第一阶段检索分数排序，覆盖与目标数据集相似的历史配置与多个算法族；后一段解决“方向”：此时已有队列的实测结果与 KT/KTG 知识证据，搜索问题从“在未知空间采样”变为“在已知点附近判断往哪个方向、走多远”，由 LLM 在 14 轮中每轮生成 5 条配置并接受任务内实测反馈。MFAP 则作用于方法内部的输入分布层：它不改变共享数据准备、搜索空间、知识层与评估预算，而是保证树模型与非树模型都能在各自适合模型族的特征分布上被评估。

本文方法由以下四个环节组成，整体框架如下图所示：右侧为第一阶段多视图检索与队列热启动，左侧为离线准备的历史知识库、KT 共性规则与 KTG 个性知识，中间为第二阶段知识引导的 LLM 邻域搜索闭环；MFAP 作为 KRG-CASH 方法内部的模型族自适应预处理模块位于闭环中心，贯穿每次实测评估。

<img src="文档资料/图/KRG-CASH_框架图_v10_v9改_加第二阶段标题.png" width="1050" />*图 1：KRG-CASH 知识引导闭环框架。左侧为离线知识层（历史知识库、KT 共性规则、KTG 族级地形），右侧为第一阶段多视图检索与队列热启动（目标数据集、35 维 × 6 视图、Top-50 队列、前 30 条热启动）；中间为第二阶段知识引导 LLM 邻域搜索闭环（上下文装配、LLM 生成 5 条候选、校验与修复、实测与更新、最终选择），中心为贯穿所有实测的 MFAP（实现名* `mfap`*）模型族自适应预处理模块。*

### 2.1 准备工作：知识层构建（历史知识库 + 共性知识 + 个性知识）

**历史知识库。** 第一阶段检索使用的 CASH 历史知识库整合 AutoSklearn、Exploring One Million、PMLB、HPOBench、TabRepo、WhyBenchmark 六个公开来源与自建补充来源 RunResult，共包含 3,713,199 条配置记录、344 个数据集与 51 个算法类型标识。知识库以（数据集、指标）为单位计算 NPS、difficulty_score、RankScore 与 config_quality，并仅保留 `config_quality > 0` 的配置；数据来源、过滤、归一化、元特征提取与入库流程见附录 D。

知识层由两类知识构成，它们回答的问题不同：共性知识（common knowledge，KT）回答“这个参数在跨数据集的意义上该往哪调”，个性知识（local knowledge，KTG）回答“以本族当前配置为起点，把某一个参数移动一档，在相似数据集上实测效果如何”。前者覆盖广而粗，后者精确而窄。两类知识与对应资产均在离线阶段构建，不随目标任务改变；本方法不在线更新规则表本体。对应文件为 `DATA/Knowledge/kt_cash/v1/rule_table.holdout.json` 与 `DATA/Knowledge/ktg_cash/v1/blocks.holdout.db`。

#### （一）共性知识：KT 参数规则表（common knowledge: KT parameter rule table）

规则表回答的是：<span style="color: rgb(216, 57, 49);"><u>某个算法的某个参数，在什么条件下应当往哪个方向调整。</u></span>构建分三步。

**第一步，数据集内估计参数效应。** 对每个（数据集，族，参数），按知识库实际使用的扫描档位把参数切成 3–5 个区间（边界取自扫描值本身，不做等距切分，保证每个区间都有实测配置），在同一数据集、同一指标、同一族内把配置质量得分标准化为 $z=(cq-\mu)/\sigma$，再按区间取 $z$ 均值，得到该数据集上的“参数区间—得分”曲线。除以 $\sigma$ 是必要的：不同数据集的配置质量分量纲不同，不除则尺度大的数据集会主导后续汇总。效应量取方向两侧区间的均值差。

**第二步，跨数据集汇总。** 方向取各数据集效应量符号的多数侧，强度取各数据集效应量的**中位数**而非均值（单个数据集可能极强，均值会被效应最强的数据集代表），一致率取“符号与全局方向相同”的数据集比例，支持数取可计算的数据集数。

**第三步，状态判定。** 三个量合起来判成四种状态：`confirmed`（支持 ≥5 个数据集、一致率 ≥0.8、$|$效应量$|$ ≥0.2）、`tentative`（介于其间）、`no_rule`（可计算数据集不足）、`conflicted`（最优区间分散、无方向占多数）。只有 `confirmed` 作为方向建议进入提示词，`tentative` 只作探索提示，`no_rule` 与 `conflicted` 明确告知“此处无可用先验”。

按上述口径在知识库上算出的规则表共 652 条，其中 547 条为 `no_rule`，105 条有结论（70 条 `confirmed`，其中 19 条带条件；35 条 `tentative`）。<span style="color: rgb(216, 57, 49);"><u>运行时可注入的离线候选集是 51 条 </u></span>`confirmed`<span style="color: rgb(216, 57, 49);"><u> 且无条件的规则</u></span>，覆盖 12 个算法族。本方法不再把它们整表放入提示词，而是每轮做三层筛选：**任务过滤**（分类 50 条、回归 48 条）、**竞争族过滤**（只保留本轮有成功评估且仍在竞争的族，外加 1 个探索族）、**区间过滤**（只保留当前参数值所在区间及相邻区间的规则；当前值落在两条规则之间时，两侧规则都保留并标注为局部曲线）。渲染上限默认 18 条，其余以一行“已省略 N 条”提示。条件规则仍不注入（命中率不稳定），无条件规则作为“可直接读”的候选；但“稳”不等于“每轮都该看”。

规则块先写一段固定的解读说明，再按族分组逐行渲染选中的子集。每条写“参数 起区间 → 止区间 Δz=… 支撑=… 一致=…”，并附三类标记：`[local]`（当前值就在该规则起点）、`[reverse]`（当前值已在该规则终点，展示反向移动）、`[spans current interval]`（当前值落在规则两端之间，读作局部曲线）；另有 `[this task: …]` 记录本任务的逐规则证据（直接测试次数、改善次数、是否冲突）。完整 51 条静态规则清单见附录 A；本方法只改变“这一轮取哪些”，不改变规则表本身。

**规则表的边界与处理方式。** 它有三个固有边界：无法表达参数交互（单参数规则说不清“低叶子数配深树”这类组合）；没有覆盖与前沿概念（LLM 无法知道某个方向在本任务是否已经试过）；离线产物，不随实测更新。为此本方法加入本任务证据层：对每条规则回放本任务历史，统计 A 档（相对同族 incumbent 恰好只改该参数、且跨过规则的两个桶）与 B 档（多参数同改、但该参数确实跨过规则的两个桶）。只有 A 档且至少 2 次直接测试均未改善才标 `conflict`；至少 1 次直接改善标 `supported`；其余为 `insufficient`。默认 `policy=annotate`：冲突规则仍出现，但附“本任务 N 次直接测试、0 次改善”；只有显式 `policy=filter` 才移除 A 档冲突规则。常规配置保持 `annotate`。

#### （二）个性知识：KTG 族级地形（local knowledge: KTG family-level terrain）

“KTG”为 Knowledge-Terrain Guided（知识—地形引导）的缩写，“族级地形”（family-level terrain）是个性知识在提示词中的形态。这里的“地形”（terrain）不是连续的配置质量曲面，而是一个**离散的、按记录加权的有向邻接图**：节点是活跃参数的区间组合，每个活跃参数取一个扫描区间档位；边只在“恰有一个参数相差一档”的两个已测节点之间存在，双向各记一条，边上记录该移动的标准化质量差。所谓“局部坡度”，指的就是这些边上实测的、单参数移动一档的质量变化，而不是曲面在任意方向上的梯度。

据此，族级地形回答的是一个范围有限的问题：**以该算法族在全部已评估历史中的最优配置为第一参考点（若地形节点覆盖它；否则用最佳可覆盖配置；再否则用一参数一档邻居），只把某一个参数移动一个相邻区间档位，配置质量在相似源数据集的实测中平均变化多少。** 质量先在（数据集，族）内标准化为 $z=(cq-\mu)/\sigma$（$cq$ 为知识库的 Config_Quality，高值更优），再聚合到族级；单参数移动的增益记为 $\mathrm{gain}=z_{\text{dst}}-z_{\text{src}}$，正号表示移动后的区间平均更好。地形边存储 $\Delta z=z_{\text{src}}-z_{\text{dst}}$，展示值为 $\mathrm{gain}=-\Delta z$；$z$ 越大越好。地形只覆盖块内出现过的参数与已测节点，因此它不回答多个参数如何组合，也不回答远离参考点的外推方向；与历史冲突时以历史为准。

地形的素材是知识库中的**地形块（terrain block）**：一个块对应一个（源数据集，算法族），记录该族在该数据集上全部已测配置及其族内标准化得分 $z$；块内的节点是参数区间组合，边连接“恰有一个参数相差一档”的两个节点，边上记录该移动的标准化质量差 $\Delta z=z_{\text{src}}-z_{\text{dst}}$。当前知识库共 3,138 个块。

每轮开始前，按以下四步聚合出族级地形。

1. **取本轮队列子集。** 每轮从推荐队列中截取固定长度窗口，窗口起点按固定步长逐轮后移，越界时回绕到队首。本方法配置为窗口长度 10、步长 5：第 $r$ 轮取索引 $(5(r-1)+i)\bmod 50$，$i=0,\dots,9$，共 10 条，最后一轮回绕。窗口只决定这一轮强调哪些源数据块，不再决定族槽位或参考点；源块还可以按相似度在窗口外扩充（`source_policy=expanded`，默认 `source_top_k=6`），以便使用与当前任务更相似、但不在当前窗口的历史块。
2. **定位块。** 列出子集涉及的全部（算法族，源数据集）对，每一对对应一个 KTG 块；只保留任务类型与当前任务一致的块，不一致的块不参与聚合。
3. **按族聚合。** 先对每个源数据集的块做数据集内归一化：节点权重取 $\min(n_{\text{node}},\text{record\_cap})$，边权重取 $\min(n_{\text{src}},n_{\text{dst}},\text{record\_cap})$，并归一化到该数据集总权重 1；再按数据集间权重 $w_d=s_{\text{sim}}(d)$ 汇总（每个数据集最多贡献一个“票”；缺失相似度时用本轮可用相似度的中位数）。从而避免单个稠密网格主导整族地形。族级地形给出：来源计数（数据集数 / 块数 / 记录数 / **有效数据集数**）、**本族参考配置**、最多 8 条单参数方向、最多 2 个样本稀少区域，以及依赖告警。有效数据集数按 $(\sum w)^2/\sum w^2$ 计算；记录数只表示扫描密度，不表示数据集数。
4. **退化处理。** 若某族聚合后节点数少于 3 或边数少于 4，则不聚合，直接呈现该族相似度最高的 1 个原始块，并标注 `single_block=true`。

两个约束决定了地形能否被正确解读。其一，<span style="color: rgb(216, 57, 49);"><u>参考配置按“全历史最优且地形可覆盖 → 最佳可覆盖 → 一参数一档邻居 → 让出槽位”的降级链选取</u></span>，并在提示词中明确写出属于哪一种；最佳可覆盖可能明显差于全局最优，必须同时给出其 cost 与族内排名，避免 LLM 把它当成全局最优。找不到则不让该族占槽。其二，单参数方向必须是**恰好一个参数、且参数桶只差一档**；若相邻节点实际差 2 档以上，不得写成“one bucket”，只能写实际档数并标为 coarse，或直接不呈现。增益统一记为 $\mathrm{gain}=-\Delta z=z_{\text{dst}}-z_{\text{src}}$（$z$ 越大越好），正号表示该方向更好；规则层的 $\Delta z$ 与地形边的 $\Delta z$ 定义不同，见附录 B。

本方法使用的地形配置为：`max_families=3`、`max_directions=8`、`max_sparse_regions=2`、`shrinkage_lambda=3.0`、`composite_k=3`、`explore_slots=1`、`family_policy=competitive`、`anchor_policy=best_coverable`、`source_policy=expanded`、`source_top_k=6`、`aggregate_weight=similarity`、`record_cap=200`、`skip_empty_families=true`。每族被选中的前提是其有可用方向或可覆盖参考点；否则该族让出槽位给下一个有证据的候选族，被跳过的族在块末以一行列出原因。

#### （三）两类知识的分工

两类知识不是并列的两个选项，而是同一份经验在两个分辨率上的呈现，缺任一类都会留下明确的盲区。

| 维度 | 共性知识（common knowledge，KT） | 个性知识（local knowledge，KTG） |
| --- | --- | --- |
| 来源 | 知识库全体的跨数据集汇总 | 与本任务相似的若干源数据集的实测块 |
| 粒度 | 单参数区间迁移，跨族 | 单参数一档迁移，按族聚合 |
| 时效 | 规则表静态，但每轮按任务/竞争族/当前区间重新筛选并附任务证据 | 动态，每轮随竞争力与源块重新聚合 |
| 覆盖面 | 12 个族、51 条候选；每轮渲染 ≤18 条（分类 50 / 回归 48 先过任务过滤） | 2–3 个族、每族 ≤8 条方向，覆盖窄 |
| 风险 | 与本任务冲突时仍会给出方向；用 A/B 档证据标注，默认只标注不删除 | 未覆盖的参数完全没有证据；无方向族让出槽位 |
| 在提示词中的位置 | “五、共性知识（Common knowledge）” | “六、个性知识（Local knowledge）” |

只有共性知识时，历史已到峰的地方仍会被规则推着走——规则不知道本任务的实测；只有个性知识时，队列子集未覆盖的参数没有任何方向——地形只对块内出现过的参数有证据。因此提示词中的证据优先级被写死为：<u>本数据集历史 &gt; 个性知识 &gt; 共性知识</u>，任何知识与历史冲突时以历史为准。

### 2.2 多视图检索与队列构建

第一阶段检索模块承担两项职责：一是在没有目标任务任何实测结果之前，从历史 CASH 知识库中为目标任务构造 50 条可执行配置组成的有序队列 $S$；二是将队列前 30 条按 `queue_index` 顺序评估，作为本文方法的搜索起点与初始搜索状态。该阶段将六视图元特征相似度检索、分任务候选池采样、ConfigSpace 适配、融合排序与去重回填组织为一条离线可复现的检索流程，最终交付可供第二阶段继续消费的有序、可执行、带审计信息的配置队列。

第一阶段需要解决跨数据集配置迁移的两个基本困难：其一是**特征空间与性能空间之间的语义鸿沟**，仅依赖通用元特征距离召回的历史数据集，未必与目标数据集适合同一算法族或超参数区间；其二是**知识库的跨来源环境异构**，不同来源的指标定义、评估设置与难度不同，原始性能分数不能直接跨数据集比较。因此，知识库在构建时按（数据集、指标）分组完成极性对齐与归一化，检索阶段则在相似度之外引入历史配置质量与组内排名进行重排。

在 35 个开发数据集上的先导实验（单种子 42、50 次评估、零 API）中，第一阶段检索队列在分类上取得 6/18 个严格 Top-1、回归上取得 6/17 个严格 Top-1，分类与回归平均名次分别为 2.81 与 2.41；在 20 个严格输给基线的数据集中，获胜算法族 20/20 已出现在推荐队列中，最终选中配置 20/20 亦是队列在验证集上的最优配置。上述结果表明，继续放大召回或微调相似度权重的收益已接近上限，缺口主要位于队列之后的局部精修；这也是本文方法将 100 次预算切分为“30 条队列热启动 + 14 轮 × 5 条 LLM”的直接依据。该结果来自开发基准上的先导实验，且检索配方在开发集上选择过参数，存在 tuning-on-benchmark 偏差，仅作为设计依据而非最终对比结论。

**多视图相似度检索。** 目标数据集元特征由 `MetaFeatures.extractor` 抽取，实时路径输出 168 个原始元特征，经 `Normalization_Stats_iqr.json` 的 SymLog、IQR 边界裁剪与 MinMax 映射到知识库尺度。多视图相似度计算使用 `Config/default.yaml` 中定义的 35 个视图特征；六个视图及其维度如下。

<table style="min-width: 75px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>视图</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>维度</p></th><th colspan="1" rowspan="1"><p>实际使用的特征</p></th></tr><tr><td colspan="1" rowspan="1"><p><code>landmark_view</code></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>5</p></td><td colspan="1" rowspan="1"><p><code>elite_nn_p3</code>、<code>linear_discr_p3</code>、<code>naive_bayes_p3</code>、<code>decision_tree_p3</code>、<code>random_node_p2</code></p></td></tr><tr><td colspan="1" rowspan="1"><p><code>information_theoretic_views</code></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>6</p></td><td colspan="1" rowspan="1"><p><code>mut_inf_mean</code>、<code>mut_inf_min</code>、<code>mut_inf_median</code>、<code>joint_ent_max</code>、<code>joint_ent_median</code>、<code>target_ent</code></p></td></tr><tr><td colspan="1" rowspan="1"><p><code>complexity_views</code></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>5</p></td><td colspan="1" rowspan="1"><p><code>complexity_4</code>、<code>complexity_7</code>、<code>complexity_8</code>、<code>complexity_13</code>、<code>complexity_14</code></p></td></tr><tr><td colspan="1" rowspan="1"><p><code>model_structure_views</code></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>6</p></td><td colspan="1" rowspan="1"><p><code>tree_depth_mean</code>、<code>tree_depth_sd</code>、<code>tree_depth_min</code>、<code>tree_depth_max</code>、<code>nodes_mean</code>、<code>nodes_sd</code></p></td></tr><tr><td colspan="1" rowspan="1"><p><code>simple_statistical_views</code></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>5</p></td><td colspan="1" rowspan="1"><p><code>nr_attr</code>、<code>log_nr_attr</code>、<code>nr_num</code>、<code>ratio_bin</code>、<code>attr_to_inst</code></p></td></tr><tr><td colspan="1" rowspan="1"><p><code>statistical_distribution_views</code></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>8</p></td><td colspan="1" rowspan="1"><p><code>skewness_sd</code>、<code>mean_min</code>、<code>sd_sd</code>、<code>var_min</code>、<code>cor_median</code>、<code>cov_mean</code>、<code>cov_sd</code>、<code>cov_median</code></p></td></tr></tbody>
</table>

对于目标数据集 $T$ 与知识库候选源数据集 $D_i$，每个视图 $v$ 独立计算欧氏距离 $Dist_v(T,D_i)$，再以指数衰减转换为视图相似度：

$$
S_v(T,D_i)=\exp\left(-\frac{Dist_v(T,D_i)}{0.1\cdot D_{\max}^{v}}\right),
\qquad
S_{\text{sim}}(T,D_i)=\sum_{v=1}^{6} w_v S_v(T,D_i).
$$

其中 $D_{\max}^{v}$ 为该视图在全部知识库数据集上的最大成对距离，在留一排除之前预先计算并缓存；衰减系数 `similarity_decay=0.1`。视图权重 $w_v$ 允许带符号且不要求归一化；具体取值、权重和及相关实现口径见附录 C.2。相似度计算与召回采用以下口径：

1. **缺失值处理**：元特征中的 `None`、NaN 统一按 $0.0$ 处理；某一视图最大距离为 0 时按 1.0 防止除零。
2. **留一排除**：同时排除目标数据集本身与 `get_dataset_series` 规则归一化后的同系列数据集，避免同源数据泄漏。
3. **稳定排序**：按 $S_{\text{sim}}$ 降序排列，平局保持知识库原始顺序；只取前 $K_{\text{sim}}=50$ 个源数据集进入候选池构造。

**候选池构造与配置适配。** 候选池从相似度排序前 50 个源数据集中构建，按目标任务的合法算法集合进行兼容性过滤；`cross_task=true` 允许可合法映射的分类历史配置迁移到回归任务，反向配置通常因无法构造合法分类配置而被拒绝。分类候选池按 `config_quality` 采样，回归候选池按 `NPS` 分算法家族采样；候选记录随后调用 `adapt_configuration` 映射到目标任务的共享 ConfigurationSpace。适配失败、不支持的模型、参数越界或任务不匹配的记录会被跳过，不占来源配额与算法家族配额，并由后续排名记录回填。`top_k_config=50` 表示适配成功后的可执行队列长度。入队时继续执行 ConfigSpace 校验、配置材料化精度还原与可执行配置去重；完整检索参数与分任务覆盖见附录 C.2。

**分任务融合排序与队列构建。** 候选池经适配过滤后按下式重排：

$$
\text{score} =
w_q\cdot \text{selection\_quality}
+ w_r\cdot \text{rank\_score}
+ w_s\cdot \text{similarity\_component}
+ w_c\cdot \text{capacity\_component}
+ \text{algorithm\_bonus}.
$$

其中 `selection_quality` 在分类上取 `config_quality`、在回归上取 `NPS`；`rank_score` 为源数据集内历史排名分；`similarity_component` 为当前候选池相似度的 min-max 归一化；`capacity_component` 对 GBDT 家族以“学习率 × 树数”映射训练容量，对其他家族按配置的家族先验或零值处理；`algorithm_bonus` 为可选的家族修正项。分类采用质量主导融合，并在队列前部设置跨家族多样性探索名额；回归采用容量主导融合，并结合树家族先验与家族入队上限。最终入队还受来源上限约束，跳过记录由后续排名回填，直至队列达到 50 条或候选池耗尽；具体融合权重、容量区间、家族先验、多样性配额与入队上限见附录 C.2。

**队列热启动与预算分配。** 标准实验计划将 100 次验证评估划分为前 30 条队列热启动与后续 14 轮 × 5 条 LLM 搜索：按 `queue_index` 顺序评估前 30 条配置，配置指纹相同的条目仅保留首次出现者；若队列不足 30 条或因去重使可执行条目减少，剩余预算自动转入额外 LLM 轮次。未进入热启动的队列后半部分仍作为第二阶段知识地形窗口的源上下文。搜索状态记录完整历史 $H$（配置、验证指标、来源、耗时、失败标记、`action` 与 `source`）、当前最优配置 $c^\ast$ 与族统计，并作为后续 LLM 轮次与知识地形聚合的输入。数据划分固定为 60/20/20，`split_seed=seed+fold_index`（fold=0），全部方法共享划分；test 仅在最终配置上评估一次。实际队列审计统计见附录 B.10，标准实验参数见附录 C.2。

检索配置来自基准内调优的冻结 profile；带符号视图权重、元特征来源与缓存口径等实现边界见第 4 节风险五与附录 B.9。

### 2.3 知识引导的 LLM 邻域搜索与反馈更新

每轮以固定模板组织上下文，调用大语言模型生成 5 条候选配置，经合法性校验、修复与验证集实测后更新历史，形成“生成—实测—更新”的闭环。上下文由搜索空间、训练集概况、历史配置（最好 10 条与最近 10 条）、llm-only 紧凑记忆、族统计、共性知识规则与个性知识地形按固定模板拼接；不同信息块的定义、System 约束与修复契约见附录 E。提示词中的证据优先级固定为“本数据集历史 &gt; 个性知识 &gt; 共性知识”，当知识与本任务历史冲突时以历史为准；所有模型、参数与取值必须落入当前 ConfigurationSpace。

**LLM 邻域生成与校验修复。** 每轮借鉴上下文优化循环（OPRO）\[10\] 的“历史—提议—评估”范式，由 LLM 在给定上下文中生成 5 条候选配置。候选逐项检查模型名、参数名、参数取值域、配置可实例化性与历史重复性；校验失败的条目触发一次完整修复（重发原提示词与问题清单），修复后仍不足 5 条时以随机合法配置补位，并将补位比例写入日志。若 LLM 调用本身失败（空响应、超时或鉴权错误），本次运行显式中止而不静默退化为随机搜索，以保证失败可审计、可重跑。完整修复规则与示例见附录 E。

**实测反馈与终止。** 每条合法候选在训练集上训练并在验证集上评估，非法与重复条目不消耗评估预算；评估后更新完整历史、当前最优配置与族统计，并进入下一轮。搜索在 14 轮结束或 100 次评估预算用尽时终止；若队列不足或去重导致热启动预算减少，代码自适应增加 LLM 轮次以填满总预算。单次 trial 设有超时保护，超时记为 CRASHED 并继续搜索；每轮 prompt、响应、合法/无效/补位条数与知识审计信息落盘，候选字段定义与运行统计见附录 C.3。

### 2.4 模型族自适应预处理模块（MFAP）

第 2.1 节定义的 $P_f$ 概括模型族相关处理策略；本节给出的 MFAP 是其中面向特征分布适配的具体模块。

**模块定位与两层预处理划分。** KRG-CASH 将预处理明确划分为两层。第一层是**共享数据准备层**：数据划分、缺失值插补、类别编码、评估预算与指标口径，对六基线与 KRG-CASH 完全相同，基线之间使用同一套标准处理流程，不做逐基线定制。第二层是**模型族相关预处理层**：它在候选配置的模型族 $f$ 确定之后执行，例如 `preprocess_for_model` 已对 KNN、SVM、MLP、SGD 等模型做标准化、对朴素贝叶斯做非负平移。该层属于候选配置评估流水线的一部分。本文将此层中的异常值裁剪策略抽象为模型族自适应预处理模块 MFAP（Model-Family-Adaptive Preprocessing，代码实现名 `mfap`），并作为 KRG-CASH 方法的组成部分。因此，KRG-CASH 的候选配置可写成 $c=(f,\theta,P_f)$，其中 $P_f$ 由 MFAP 给出：

$$
P_f=
\begin{cases}
\text{no-clip}, & f\in\mathcal{T}_{\text{tree}},\\
\text{IQR-clip}(1.5), & f\notin\mathcal{T}_{\text{tree}}.
\end{cases}
$$

其中树模型族集合 $\mathcal{T}_{\text{tree}}$ 固定为 `adaboost`、`decision_tree`、`extra_trees`、`gradient_boosting`、`random_forest`、`xgboost`、`lightgbm`、`catboost`、`hist_gradient_boosting`。

**必要性一：统一 IQR 裁剪对不同模型族具有相反归纳偏置。** 现有共享预处理对数值列先做均值插补，再对所有模型统一执行训练集拟合的 `_OutlierClipper(factor=1.5)`：

$$
x_{\text{clip}}=\min\left(\max\left(x,\ Q_1-1.5\,IQR\right),\ Q_3+1.5\,IQR\right).
$$

该操作对 CASH 搜索空间中的树模型与非树模型产生相反效果。对线性模型、SVM、KNN、MLP、SGD 等尺度敏感模型，IQR 裁剪可以抑制长尾特征对距离、梯度与正则化的影响，是必要的；但对树模型，裁剪是逐特征单调截断：超过上下界的全部取值被压到同一端点，尾部不同样本之间的相对次序以及可供分裂使用的阈值分辨率被折叠，而树模型本身对离群值并不依赖标准化，尾部取值往往承载重要判别信号。因此，把同一裁剪强加给全部模型族，在算法层面等价于对候选配置的输入分布施加了一种**随模型族而异的隐式假设偏差**：同一个特征表示对线性模型更安全，却对树模型更保守甚至有害。

**必要性二：不能简单选择 default 或 no_clip。** 这一判断通过“保持完整配置不变、仅切换 clip 开关”的离线对照获得直接证据（表 1）。表 1 中，`online-shoppers` 分类 Accuracy 从 0.8435 提升到 0.9041（+6.06pp，3 个随机种子复核 +5.45\~+5.49pp），`pol_201` 回归 $R^2$ 从 0.8777 提升到 0.9842（+0.1064，MSE 从 204.5 降至 26.5，降幅约 87%），`socmob_541` 从 0.639\~0.692 提升到 0.676\~0.891（+0.04\~0.20），`elevators_216` +0.015\~0.028，`airfoil_self_noise` +0.006\~0.015，`seoul-bike` +0.0135，`wine-reviews` +0.003\~0.005，`support2` +0.22pp。相反，`diabetic-retinopathy` 上的 `linear_model` 在移除裁剪后下降 2.6pp（0.7739→0.7478），说明非树尺度敏感族需要保留裁剪保护。于是正确的设计不是 `no_clip` 或维持 `default`，而是把裁剪权限下放到模型族：**树模型族不裁剪，非树尺度敏感族仍按训练集拟合 IQR clipper**，即 MFAP。

**实现流程与无泄漏。** MFAP 采用训练阶段条件裁剪：共享预处理阶段只执行缺失值填补与类别编码，不执行 IQR 裁剪；进入 `train_model` 后，若候选模型族属于 $\mathcal{T}_{\text{tree}}$，直接使用未经裁剪的特征进行模型专属预处理与训练；否则在当前训练数据上拟合 `_OutlierClipper(factor=1.5)`，并以同一组边界变换训练集与验证/测试集。clipper 的拟合只使用训练数据，验证/测试数据不参与边界估计；最终 refit 在 train+val 上重新拟合 clipper，树族仍不裁剪，test 仅评估一次。实现细节、树族集合与兼容性见附录 C.4。

**与搜索和评测协议的关系。** MFAP 不改变共享数据准备、搜索空间、知识层、评估预算与最终选择准则，也不对模型族做硬编码偏好；模型族仍由搜索与验证指标决定，MFAP 只改变同一候选配置被评估时的特征分布。六基线采用统一的标准预处理流程，KRG-CASH 的完整方法在其内部流水线中启用 MFAP；主表定位为“基线标准预处理 vs KRG-CASH 完整方法”的完整方法对比。表 1 的离线同配置对照支持“树族不裁剪、非树族保留裁剪”的设计；完整搜索下的 `default/no_clip/mfap`（MFAP）三臂消融为本文最终补充的 MFAP 消融实验。

**最终选择与测试。** 在 val 上按选择准则 $J$ 取最优配置：

$$
J(c)=
\begin{cases}
(1-\mathrm{Accuracy}(c),\ \mathrm{LogLoss}(c)), & \text{分类} \\
(\mathrm{MSE}(c),\ \mathrm{MAE}(c)), & \text{回归}
\end{cases}
$$

按字典序比较，第一项相同则比较第二项——第二项用于打破小验证集上离散指标的并列。选定后在 train+val 上重新拟合，最终 refit 执行与搜索阶段相同的 MFAP（`mfap`）逻辑；test 仅评估一次。最终选择直接按 $J$ 在全部已评估配置中取最优，不增加额外的筛选环节；最终结果中的 `selection_rule` 字段记录为 `loss_first`。结果目录同时保存最终配置、验证分、测试指标、算法族、`n_evals`、`n_unique_configs`、`n_successful`、`queue_utilization` 与推荐审计 JSON。

## 3. 对比实验设计

**数据集。** Benchmark V3 固定 30 个数据集（14 分类、16 回归），单数据集不超过 10 万行，所有方法使用相同的数据文件与目标列；分类包含二分类与多分类，回归包含小样本与大尺度目标。

**划分与种子。** 统一 60/20/20 切分，`split_seed = seed + fold`（fold=0），随机种子 42 / 43 / 44，所有方法共享同一划分；test 只在最终配置上评估一次。

**预算。** 本文方法与六个基线均为 100 次验证评估。本文方法的预算形状为 30 条队列 + 14 轮 × 5 条 LLM = 100；基础配置 `KRG-CASH-Base` 为同架构但未启用 MFAP、采用 50 条队列 + 10 轮 × 5 条 LLM 的对照配置。本文方法单 trial 时限为 900 秒；基线与基础配置使用各自标准配置。

**数据准备与预处理口径。** 所有方法共享相同的数据划分、缺失值处理、类别编码、评估预算、评价指标与最终选择规则。六基线作为独立方法按统一的标准预处理流程运行，基线之间不进行逐方法裁剪或其他预处理定制；KRG-CASH 的完整方法在其内部流水线中启用 MFAP（模型族自适应预处理模块，实现名 `mfap`），根据当前候选模型族决定是否执行 IQR 裁剪，并已在第 2.4 节定义。该差异属于 KRG-CASH 的方法设计，而非评测协议层的差异。

**对比方法与角色。** 方法配置如下表。

<table style="min-width: 125px;" data-md-table-layout="%7B%22c%22%3A%5B200%2C58%2C328%2C173%2C147%5D%7D">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>方法</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>预算</p></th><th colspan="1" rowspan="1"><p>机制</p></th><th colspan="1" rowspan="1"><p>数据与预处理口径</p></th><th colspan="1" rowspan="1"><p>在本实验中的角色</p></th></tr><tr><td colspan="1" rowspan="1"><p>RS [5]</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100</p></td><td colspan="1" rowspan="1"><p>均匀随机采样</p></td><td colspan="1" rowspan="1"><p>既有 100 轮结果（复用）</p></td><td colspan="1" rowspan="1"><p>无信息下界</p></td></tr><tr><td colspan="1" rowspan="1"><p>BO [6, 7]</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100</p></td><td colspan="1" rowspan="1"><p>高斯过程贝叶斯优化（SMAC）</p></td><td colspan="1" rowspan="1"><p>既有 100 轮结果（复用）</p></td><td colspan="1" rowspan="1"><p>经典优化器对照</p></td></tr><tr><td colspan="1" rowspan="1"><p>AC [3]</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100</p></td><td colspan="1" rowspan="1"><p>Auto-CASH，元学习一次性锁定算法族</p></td><td colspan="1" rowspan="1"><p>既有 100 轮结果（仅分类）</p></td><td colspan="1" rowspan="1"><p>族级锁定对照（分类）</p></td></tr><tr><td colspan="1" rowspan="1"><p>AMG [9]</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100</p></td><td colspan="1" rowspan="1"><p>元学习 + LLM 生成（qwen4，temp=0）</p></td><td colspan="1" rowspan="1"><p>本文实验，默认预处理</p></td><td colspan="1" rowspan="1"><p>知识型 LLM 基线</p></td></tr><tr><td colspan="1" rowspan="1"><p>LLM-CASH [8]</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100</p></td><td colspan="1" rowspan="1"><p>纯 LLM 生成，无本任务反馈（qwen4，temp=0）</p></td><td colspan="1" rowspan="1"><p>本文实验，默认预处理</p></td><td colspan="1" rowspan="1"><p>纯生成对照</p></td></tr><tr><td colspan="1" rowspan="1"><p>LB-MCTS [17]</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100</p></td><td colspan="1" rowspan="1"><p>树搜索 + 每算法 GP + LLM 提案/反思（qwen4，temp=0）</p></td><td colspan="1" rowspan="1"><p>本文实验，默认预处理</p></td><td colspan="1" rowspan="1"><p>更接近的第二阶段基线</p></td></tr><tr><td colspan="1" rowspan="1"><p>KRG-CASH-Base</p><p>（基础配置）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100</p></td><td colspan="1" rowspan="1"><p>第一阶段检索队列 + 知识引导生成（50+10×5）</p></td><td colspan="1" rowspan="1"><p>全量实跑，默认预处理</p></td><td colspan="1" rowspan="1"><p>同架构基础配置对照</p></td></tr><tr><td colspan="1" rowspan="1"><p><strong>KRG-CASH（本文方法）</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>100</strong></p></td><td colspan="1" rowspan="1"><p><strong>30 队列 + 14×5 知识引导 LLM + MFAP</strong></p></td><td colspan="1" rowspan="1"><p><strong>全量实跑，MFAP</strong></p></td><td colspan="1" rowspan="1"><p><strong>本文方法</strong></p></td></tr></tbody>
</table>

> **公平性口径**：AMG \[9\]/LLM-CASH \[8\]/LB-MCTS \[17\] 本文实验使用 qwen4-35b-a3b、temperature=0、thinking off、100 iterations；RS \[5\]/BO \[6, 7\]/AC \[3\] 复用既有 100 轮结果（数据文件 SHA-256 已核对一致）。六基线均采用统一标准预处理语义（`preprocess_variant=default`：共享阶段仅插补与编码，模型适配阶段对数值特征列执行 IQR 裁剪），基线之间不存在逐方法预处理差异；基础配置 `KRG-CASH-Base` 采用同一标准预处理。本文方法采用 KRG-CASH 完整流水线，其中 MFAP（实现名 `mfap`）属于方法内部模块。因此本文主表定位为“基线标准预处理 vs KRG-CASH 完整方法”的完整方法对比，不将全部差异归因于搜索算法；第 3.7 节说明该边界，第 3.1 节逐项记录可用 run 与缺失单元。

**指标与统计。** 分类取 Accuracy，回归取 $R^2$，均为越高越好。单元格为 3 个随机种子的均值 ± 样本标准差（ddof=1）；主表中**粗体**为该数据集可用方法中的最优，<u>下划线</u>为次优，`†` 表示该单元格不足 3 个随机种子，`—` 表示无成功结果。方法级名次按数据集 4 位小数显示值计算，并列同名次；基础配置与六个基线、本文方法与六个基线各构成独立排名族：分类每组 7 个方法，回归每组 6 个方法（AC 只支持分类，不参与回归）；某方法在某数据集无可用结果时不参与该数据集排名，其平均名次按有结果的数据集取平均。显著性采用逐数据集配对的 Wilcoxon 符号秩检验 \[18\]；本文方法与基线、基础配置与基线的比较分别构成同任务的检验族，分类每个参考方法对 6 个基线（$m=6$），回归每个参考方法对 5 个基线（$m=5$），采用 Holm 逐步法校正 \[19\]；本文方法与基础配置的直接对比作为单一预设假设单独报告。

**消融设计。** 本文最终仅补充 MFAP 消融实验：在同一 KRG-CASH 搜索主干、相同数据划分、预算与随机种子下比较 `preprocess_variant=default`、`no_clip`、`mfap`（MFAP）三臂，记录分类/回归主指标、平均名次、配对统计与按模型族分层结果；离线同配置探针（表 1）只作为机制诊断，不替代完整搜索消融。本文方法相对基础配置 `KRG-CASH-Base` 的配对比较（见第 3.4 节）沿用现有全量结果，不再新增其他实验。

## 4. 可行性分析与风险说明

**风险一：MFAP 属于 KRG-CASH 的方法模块，主表公平性需显式声明。** 六基线按统一标准预处理流程运行；KRG-CASH 的完整方法在内部流水线中包含 MFAP，因此主表比较的是“标准基线协议 vs KRG-CASH 完整方法”，不是相同预处理下的纯搜索比较。缓解措施有三条：其一，在方法章节与第 3.1 节明确写出共享数据准备与 MFAP 的层次划分、树族集合、训练集拟合与无泄漏性；其二，论文主表明确标注该协议差异，不将全部提升归因于知识层或 LLM 搜索；其三，按既定计划补充 `default / no_clip / mfap`（MFAP）三臂完整搜索消融，报告可解释的模块贡献；不再新增其他实验。第 3.4 节最终树族占比作为机制佐证，不替代消融。

**风险二：LLM 在 temperature=0 下仍存在服务端非确定性。** 在并发批处理与连续调度下，同一代码、同一队列可能在前 30 条队列之后因 LLM 响应的细小差异产生不同搜索路径；同一数据划分、同一回归代码路径的重复运行在小数据集 `socmob_541` 上可出现测试 $R^2$ 的较大波动。缓解措施：主结论基于 30 个数据集 × 3 个随机种子的配对统计与多重比较校正，不依据单一种子或单个数据集胜负下结论；数据划分差异与 LLM 搜索差异在 3 个随机种子上平均报告；对未达到显著的结果（如分类）明确标注不显著，不做过度推断。

**风险三：知识迁移失败或规则与当前任务冲突。** 相似度低的任务、稀疏的块、任务类型不一致的块都会使地形失真。缓解措施：只聚合任务类型一致的块；聚合后过稀则退化为单个原始块并显式标注 `single_block=true`；参考节点没有可用边时宁可写“该族暂无可用方向”，也不拿其他节点冒充；规则层用 A/B 档任务证据标注，默认 `annotate`，仅在显式 `filter` 时移除 A 档冲突规则。

**风险四：验证集选择的 winner's curse 与基线缺失单元。** 最终选择按 val 指标 $J(c)$；在小数据集或跨 seed 切分差异大的数据集上，低验证 loss 未必对应最佳测试泛化；同时 AC 只覆盖分类（13 个数据集/38 次运行），AMG 缺 2 个回归数据集与少量种子，BO 缺 2 格，LB-MCTS 有 3 个失败运行。缓解措施：按可用的共同数据集做配对检验并显式列出 `n_datasets / n_runs`；主表对不可用单元格标 `—` 或 `†`；不在缺失数据上做隐式插补；在结论中把分类低显著性与回归稳健性分开陈述。

**风险五：第一阶段检索 profile 的调优偏差与元特征缓存口径。** 本文方法使用的 `krg_cash` profile 为 35 个开发数据集上调优得到的 `default/fusion_final` 冻结副本（V3 为其子集），存在 tuning-on-benchmark 偏差；按标准计划 `meta_feature_source=auto` 解析时，实际 90 次正式运行 中有 24 个（8 个数据集）命中全数据集归一化缓存，其 `train_only_metadata=false`，其余 66 个 run 使用训练分区实时抽取。缓解措施：在方法章节如实写出带符号视图权重、非归一化相似度与 profile 来源；论文若要求严格训练集元特征，需将 `meta_feature_source` 设为 `extract` 或排除缓存中的 benchmark 数据集并重跑；后续建议补充与 V3 不相交的外部 profile 作为检索敏感性对照。

**风险六：运行成本与长尾数据集。** 全量实验 90 次运行的拟合总时长约 58.7 小时（30 并发下墙钟约 5h07m），单次中位耗时 17.26 分钟，但个别数据集（如 `ova-breast`）单 run 可达数小时。本方法通过 `max_trial_seconds=900` 防止单个异常 trial 拖垮整次搜索；但最终 refit 阶段不受 trial 级超时限制，长尾仍需在论文中如实报告均值与中位数并说明来源。

---

# 三、实验结果

## 1. 实验设置与口径

- **全量实验**：本文方法：`paper_30ds_3seeds_b100_qwen4_v11`，90/90 成功，0 失败，0 超时；基础配置 `KRG-CASH-Base`：90/90 成功；基线：`paper_30ds_3seeds_b100_qwen4_baselines`，270 个实验单元全部结束（AMG 成功 80 / 超时 10；LLM-CASH 成功 88 / 超时 2；LB-MCTS 成功 87 / 失败 3），并复制复用 RS 90、BO 88、AC 38 个成功运行；合计 471 个成功运行。
- **可用数据说明**：AC 只支持分类，覆盖 13 个分类数据集 / 38 次运行（无回归）；AMG 缺 2 个回归数据集（`apartment-rent`、`tetouan-power` 全部随机种子超时）及少量种子（可用回归 14 数据集 / 39 次运行，分类 14 数据集 / 41 次运行）；BO 少 2 格（88 次运行）；LB-MCTS 有 3 个失败运行。主表与统计按可用成功运行报告并标注数据集数/runs；缺失单元格不插补。
- **指标与显示**：分类取 Accuracy，回归取 $R^2$；单元格为 3 个随机种子均值 ± 样本标准差（ddof=1）；`**粗体**` 为该数据集可用方法中的最优，<u>下划线</u>为次优，`†` 表示不足 3 个随机种子，`—` 表示无可用结果。平均名次按数据集 4 位小数显示值排名（并列同名次）；分类每组 7 个方法间排名，回归每组 6 个方法间排名（AC 不参与回归；基础配置组与本文方法组分别独立排名）。本文方法的 MFAP（实现名 `mfap`）与基线标准预处理口径不同，见第 2.4 节与第 3.7 节声明。

## 2. 主表

**30 个数据集主结果表（指标：Accuracy/$R^2$，均越高越好）**

<table style="min-width: 225px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>数据集</p></th><th colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>任务</p></th><th colspan="1" rowspan="1"><p>KRG-CASH</p></th><th colspan="1" rowspan="1"><p>AMG</p></th><th colspan="1" rowspan="1"><p>LLM-CASH</p></th><th colspan="1" rowspan="1"><p>LB-MCTS</p></th><th colspan="1" rowspan="1"><p>RS</p></th><th colspan="1" rowspan="1"><p>BO</p></th><th colspan="1" rowspan="1"><p>AC</p></th></tr><tr><td colspan="1" rowspan="1"><p>pol_201</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.9902 ± 0.0013</strong></p></td><td colspan="1" rowspan="1"><p><u>0.8904 ± 0.0135</u></p></td><td colspan="1" rowspan="1"><p>0.8894 ± 0.0138</p></td><td colspan="1" rowspan="1"><p>0.8902 ± 0.0144</p></td><td colspan="1" rowspan="1"><p>0.8699 ± 0.0157</p></td><td colspan="1" rowspan="1"><p>0.8784 ± 0.0151</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>delays_zurich_transport_42495</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.2032 ± 0.0210</strong></p></td><td colspan="1" rowspan="1"><p><u>0.2005 ± 0.0130</u></p></td><td colspan="1" rowspan="1"><p>0.1984 ± 0.0054</p></td><td colspan="1" rowspan="1"><p>0.1974 ± 0.0186</p></td><td colspan="1" rowspan="1"><p>0.1799 ± 0.0096</p></td><td colspan="1" rowspan="1"><p>0.1953 ± 0.0236</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>superconduct_43174</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><u>0.9302 ± 0.0011</u></p></td><td colspan="1" rowspan="1"><p><u>0.9302 ± 0.0015</u></p></td><td colspan="1" rowspan="1"><p><strong>0.9305 ± 0.0002</strong></p></td><td colspan="1" rowspan="1"><p>0.9298 ± 0.0006</p></td><td colspan="1" rowspan="1"><p>0.9203 ± 0.0083</p></td><td colspan="1" rowspan="1"><p>0.9263 ± 0.0037</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>online-shoppers</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><strong>0.9007 ± 0.0025</strong></p></td><td colspan="1" rowspan="1"><p><u>0.8469 ± 0.0019</u></p></td><td colspan="1" rowspan="1"><p>0.8459 ± 0.0022</p></td><td colspan="1" rowspan="1"><p>0.8445 ± 0.0053</p></td><td colspan="1" rowspan="1"><p>0.8430 ± 0.0006</p></td><td colspan="1" rowspan="1"><p>0.8446 ± 0.0049</p></td><td colspan="1" rowspan="1"><p>0.8451 ± 0.0052</p></td></tr><tr><td colspan="1" rowspan="1"><p>obesity</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p>0.9673 ± 0.0037</p></td><td colspan="1" rowspan="1"><p>0.9721 ± 0.0111</p></td><td colspan="1" rowspan="1"><p>0.9705 ± 0.0037</p></td><td colspan="1" rowspan="1"><p><u>0.9725 ± 0.0119†</u></p></td><td colspan="1" rowspan="1"><p><strong>0.9769 ± 0.0037</strong></p></td><td colspan="1" rowspan="1"><p>0.9697 ± 0.0073</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>gas-turbine</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.9113 ± 0.0027</strong></p></td><td colspan="1" rowspan="1"><p>0.9068†</p></td><td colspan="1" rowspan="1"><p>0.8983 ± 0.0043</p></td><td colspan="1" rowspan="1"><p><u>0.9069 ± 0.0026</u></p></td><td colspan="1" rowspan="1"><p>0.8928 ± 0.0036</p></td><td colspan="1" rowspan="1"><p>0.8964 ± 0.0075</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>support2</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><u>0.7836 ± 0.0101</u></p></td><td colspan="1" rowspan="1"><p>0.7833 ± 0.0152</p></td><td colspan="1" rowspan="1"><p><strong>0.7862 ± 0.0064</strong></p></td><td colspan="1" rowspan="1"><p>0.7787 ± 0.0020</p></td><td colspan="1" rowspan="1"><p>0.7825 ± 0.0095</p></td><td colspan="1" rowspan="1"><p>0.7822 ± 0.0084</p></td><td colspan="1" rowspan="1"><p>0.7791 ± 0.0103</p></td></tr><tr><td colspan="1" rowspan="1"><p>airfoil_self_noise_44957</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.9686 ± 0.0022</strong></p></td><td colspan="1" rowspan="1"><p><u>0.9530 ± 0.0098</u></p></td><td colspan="1" rowspan="1"><p>0.9366 ± 0.0064</p></td><td colspan="1" rowspan="1"><p>0.9460 ± 0.0089</p></td><td colspan="1" rowspan="1"><p>0.9414 ± 0.0063</p></td><td colspan="1" rowspan="1"><p>0.9236 ± 0.0335</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>seoul-bike</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.7991 ± 0.0169</strong></p></td><td colspan="1" rowspan="1"><p>0.7907 ± 0.0131</p></td><td colspan="1" rowspan="1"><p>0.7875 ± 0.0138</p></td><td colspan="1" rowspan="1"><p><u>0.7930 ± 0.0175</u></p></td><td colspan="1" rowspan="1"><p>0.7782 ± 0.0238</p></td><td colspan="1" rowspan="1"><p>0.7821 ± 0.0229</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>2dplanes-cls</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p>0.9100 ± 0.0030</p></td><td colspan="1" rowspan="1"><p><strong>0.9105 ± 0.0046</strong></p></td><td colspan="1" rowspan="1"><p><u>0.9103 ± 0.0065</u></p></td><td colspan="1" rowspan="1"><p>0.9069 ± 0.0012</p></td><td colspan="1" rowspan="1"><p>0.9077 ± 0.0053</p></td><td colspan="1" rowspan="1"><p>0.9085 ± 0.0022</p></td><td colspan="1" rowspan="1"><p>0.9072 ± 0.0021†</p></td></tr><tr><td colspan="1" rowspan="1"><p>cpu_act_761</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p>0.9323 ± 0.0078</p></td><td colspan="1" rowspan="1"><p>0.9337 ± 0.0036</p></td><td colspan="1" rowspan="1"><p><u>0.9341 ± 0.0034</u></p></td><td colspan="1" rowspan="1"><p>0.9329 ± 0.0032</p></td><td colspan="1" rowspan="1"><p><strong>0.9351 ± 0.0064</strong></p></td><td colspan="1" rowspan="1"><p>0.9266 ± 0.0078</p></td><td colspan="1" rowspan="1"><p>0.9294 ± 0.0035</p></td></tr><tr><td colspan="1" rowspan="1"><p>raisin</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><strong>0.8852 ± 0.0285</strong></p></td><td colspan="1" rowspan="1"><p><u>0.8815 ± 0.0161</u></p></td><td colspan="1" rowspan="1"><p><strong>0.8852 ± 0.0325</strong></p></td><td colspan="1" rowspan="1"><p>0.8778 ± 0.0200</p></td><td colspan="1" rowspan="1"><p>0.8704 ± 0.0170</p></td><td colspan="1" rowspan="1"><p>0.8741 ± 0.0140</p></td><td colspan="1" rowspan="1"><p>0.8797 ± 0.0225</p></td></tr><tr><td colspan="1" rowspan="1"><p>concrete_compressive_strength_44959</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.9277 ± 0.0172</strong></p></td><td colspan="1" rowspan="1"><p><u>0.9275 ± 0.0147</u></p></td><td colspan="1" rowspan="1"><p>0.9246 ± 0.0161</p></td><td colspan="1" rowspan="1"><p>0.9250 ± 0.0143</p></td><td colspan="1" rowspan="1"><p>0.9215 ± 0.0220</p></td><td colspan="1" rowspan="1"><p>0.8934 ± 0.0505</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>iranian-churn</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p>0.9491 ± 0.0046</p></td><td colspan="1" rowspan="1"><p>0.9509 ± 0.0063</p></td><td colspan="1" rowspan="1"><p><strong>0.9596 ± 0.0098</strong></p></td><td colspan="1" rowspan="1"><p>0.9521 ± 0.0088</p></td><td colspan="1" rowspan="1"><p><u>0.9544 ± 0.0080</u></p></td><td colspan="1" rowspan="1"><p>0.9526 ± 0.0106</p></td><td colspan="1" rowspan="1"><p>0.9538 ± 0.0079</p></td></tr><tr><td colspan="1" rowspan="1"><p>parkinsons-telemonitoring</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.9797 ± 0.0026</strong></p></td><td colspan="1" rowspan="1"><p><u>0.9777 ± 0.0037</u></p></td><td colspan="1" rowspan="1"><p>0.9717 ± 0.0046</p></td><td colspan="1" rowspan="1"><p>0.9710 ± 0.0012</p></td><td colspan="1" rowspan="1"><p>0.9647 ± 0.0106</p></td><td colspan="1" rowspan="1"><p>0.9517 ± 0.0186</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>houses_537</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.8569 ± 0.0069</strong></p></td><td colspan="1" rowspan="1"><p>0.8544 ± 0.0091</p></td><td colspan="1" rowspan="1"><p>0.8516 ± 0.0059</p></td><td colspan="1" rowspan="1"><p><u>0.8547 ± 0.0075</u></p></td><td colspan="1" rowspan="1"><p>0.8386 ± 0.0037</p></td><td colspan="1" rowspan="1"><p>0.8340 ± 0.0186</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>ova-breast</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><strong>0.9698 ± 0.0049</strong></p></td><td colspan="1" rowspan="1"><p>0.9660 ± 0.0023†</p></td><td colspan="1" rowspan="1"><p>0.9665 ± 0.0018</p></td><td colspan="1" rowspan="1"><p>0.9644†</p></td><td colspan="1" rowspan="1"><p>0.9676 ± 0.0065</p></td><td colspan="1" rowspan="1"><p><u>0.9677 ± 0.0056</u></p></td><td colspan="1" rowspan="1"><p>0.9579 ± 0.0168</p></td></tr><tr><td colspan="1" rowspan="1"><p>dry-bean</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><strong>0.9278 ± 0.0045</strong></p></td><td colspan="1" rowspan="1"><p>0.9239 ± 0.0032</p></td><td colspan="1" rowspan="1"><p>0.9242 ± 0.0047</p></td><td colspan="1" rowspan="1"><p><u>0.9255 ± 0.0037</u></p></td><td colspan="1" rowspan="1"><p>0.9253 ± 0.0037</p></td><td colspan="1" rowspan="1"><p>0.9236 ± 0.0035</p></td><td colspan="1" rowspan="1"><p>0.9207 ± 0.0048</p></td></tr><tr><td colspan="1" rowspan="1"><p>delta_ailerons_803</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p>0.9437 ± 0.0091</p></td><td colspan="1" rowspan="1"><p><u>0.9441 ± 0.0069</u></p></td><td colspan="1" rowspan="1"><p><strong>0.9462 ± 0.0069</strong></p></td><td colspan="1" rowspan="1"><p>0.9430 ± 0.0086</p></td><td colspan="1" rowspan="1"><p>0.9388 ± 0.0059</p></td><td colspan="1" rowspan="1"><p>0.9434 ± 0.0039</p></td><td colspan="1" rowspan="1"><p>0.9434 ± 0.0089</p></td></tr><tr><td colspan="1" rowspan="1"><p>scene_312</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p>0.8965 ± 0.0064</p></td><td colspan="1" rowspan="1"><p>0.8903 ± 0.0107</p></td><td colspan="1" rowspan="1"><p>0.8903 ± 0.0087</p></td><td colspan="1" rowspan="1"><p>0.8972 ± 0.0096</p></td><td colspan="1" rowspan="1"><p>0.8859 ± 0.0036</p></td><td colspan="1" rowspan="1"><p><strong>0.9039 ± 0.0138</strong></p></td><td colspan="1" rowspan="1"><p><u>0.9004 ± 0.0185</u></p></td></tr><tr><td colspan="1" rowspan="1"><p>elevators_216</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.9068 ± 0.0027</strong></p></td><td colspan="1" rowspan="1"><p><u>0.8861 ± 0.0016†</u></p></td><td colspan="1" rowspan="1"><p>0.8784 ± 0.0084</p></td><td colspan="1" rowspan="1"><p>0.8837 ± 0.0068</p></td><td colspan="1" rowspan="1"><p>0.8642 ± 0.0006</p></td><td colspan="1" rowspan="1"><p>0.8785 ± 0.0115</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>diabetic-retinopathy</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><strong>0.7449 ± 0.0215</strong></p></td><td colspan="1" rowspan="1"><p>0.7275 ± 0.0133</p></td><td colspan="1" rowspan="1"><p>0.7043 ± 0.0230</p></td><td colspan="1" rowspan="1"><p>0.7232 ± 0.0140</p></td><td colspan="1" rowspan="1"><p><u>0.7420 ± 0.0133</u></p></td><td colspan="1" rowspan="1"><p>0.7261 ± 0.0399</p></td><td colspan="1" rowspan="1"><p>0.6884 ± 0.0133</p></td></tr><tr><td colspan="1" rowspan="1"><p>beijing-pm25</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><u>0.8829 ± 0.0113</u></p></td><td colspan="1" rowspan="1"><p>0.8803 ± 0.0179</p></td><td colspan="1" rowspan="1"><p>0.8553 ± 0.0160</p></td><td colspan="1" rowspan="1"><p><strong>0.8909 ± 0.0142</strong></p></td><td colspan="1" rowspan="1"><p>0.8281 ± 0.0304</p></td><td colspan="1" rowspan="1"><p>0.8256 ± 0.0779†</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>socmob_541</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.8323 ± 0.0546</strong></p></td><td colspan="1" rowspan="1"><p>0.6675 ± 0.0252</p></td><td colspan="1" rowspan="1"><p>0.6826 ± 0.0495</p></td><td colspan="1" rowspan="1"><p>0.6687 ± 0.0048</p></td><td colspan="1" rowspan="1"><p>0.6051 ± 0.0261</p></td><td colspan="1" rowspan="1"><p><u>0.6833 ± 0.0298</u></p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>wine-reviews</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.4243 ± 0.0024</strong></p></td><td colspan="1" rowspan="1"><p><u>0.4208 ± 0.0032</u></p></td><td colspan="1" rowspan="1"><p>0.4190 ± 0.0021</p></td><td colspan="1" rowspan="1"><p>0.4187 ± 0.0023</p></td><td colspan="1" rowspan="1"><p>0.4117 ± 0.0017</p></td><td colspan="1" rowspan="1"><p>0.4152 ± 0.0058</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>tetouan-power</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.6123 ± 0.0014</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>0.5977 ± 0.0120</p></td><td colspan="1" rowspan="1"><p><u>0.5994 ± 0.0170</u></p></td><td colspan="1" rowspan="1"><p>0.5024 ± 0.0052</p></td><td colspan="1" rowspan="1"><p>0.4927 ± 0.0562</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>appliances-energy</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.6158 ± 0.0262</strong></p></td><td colspan="1" rowspan="1"><p>0.5962 ± 0.0107</p></td><td colspan="1" rowspan="1"><p>0.5693 ± 0.0007</p></td><td colspan="1" rowspan="1"><p><u>0.6132 ± 0.0215</u></p></td><td colspan="1" rowspan="1"><p>0.5261 ± 0.0232</p></td><td colspan="1" rowspan="1"><p>0.5468 ± 0.0608</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr><tr><td colspan="1" rowspan="1"><p>default-of-credit-card-clients_42477</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><u>0.8197 ± 0.0025</u></p></td><td colspan="1" rowspan="1"><p><strong>0.8201 ± 0.0015</strong></p></td><td colspan="1" rowspan="1"><p>0.8191 ± 0.0019</p></td><td colspan="1" rowspan="1"><p>0.8189 ± 0.0034</p></td><td colspan="1" rowspan="1"><p>0.8172 ± 0.0012</p></td><td colspan="1" rowspan="1"><p>0.8154 ± 0.0007</p></td><td colspan="1" rowspan="1"><p>0.8137 ± 0.0022</p></td></tr><tr><td colspan="1" rowspan="1"><p>in-vehicle-coupon</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类</p></td><td colspan="1" rowspan="1"><p><strong>0.7732 ± 0.0058</strong></p></td><td colspan="1" rowspan="1"><p><u>0.7711 ± 0.0090</u></p></td><td colspan="1" rowspan="1"><p>0.7621 ± 0.0041</p></td><td colspan="1" rowspan="1"><p>0.7690 ± 0.0025</p></td><td colspan="1" rowspan="1"><p>0.7581 ± 0.0048</p></td><td colspan="1" rowspan="1"><p>0.7667 ± 0.0098†</p></td><td colspan="1" rowspan="1"><p>0.7693 ± 0.0063</p></td></tr><tr><td colspan="1" rowspan="1"><p>apartment-rent</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归</p></td><td colspan="1" rowspan="1"><p><strong>0.6711 ± 0.0787</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>0.6212†</p></td><td colspan="1" rowspan="1"><p><u>0.6411 ± 0.0986</u></p></td><td colspan="1" rowspan="1"><p>0.6156 ± 0.0530</p></td><td colspan="1" rowspan="1"><p>0.6329 ± 0.0613</p></td><td colspan="1" rowspan="1"><p>—</p></td></tr></tbody>
</table>

> 注：分类单元格为测试 Accuracy，回归单元格为测试 $R^2$；`**粗体**` 为该数据集可用方法中的最优，<u>下划线</u>为次优，`†` 表示不足 3 个随机种子，`—` 表示无可用结果（AC 仅支持分类，回归行均记为 —）。

**对主表的解读：**

1. **整体表现。** 在统一的 30 个数据集口径下，本文方法在独立对比组内的总平均排名为 **1.87**（图 2、图 3），低于基础配置 KRG-CASH-Base 的 2.23，也低于六个基线中的 AMG（2.86）、LLM-CASH（3.37）、LB-MCTS（3.70）、BO（4.77）、RS（4.93）与 AC（5.08）；在 30 个数据集中取得 **20/30 个 Top-1、24/30 个 Top-2、26/30 个 Top-3**（其中 `raisin` 为与 LLM-CASH 并列 Top-1）。按各自可用数据均值，本文方法在 30 个数据集上的整体主指标表现最高。
2. **整体显著性。** 按统一 30 个数据集配对检验，本文方法相对六个基线的 Wilcoxon 检验经 Holm 校正后均显著（详见第 3.5 节）；在 30 个数据集上完整可用的 5 个方法中，本文方法平均名次为 1.60，Friedman 检验 $p=3.61\times10^{-9}$，Nemenyi 事后比较亦显著优于其余 4 个完整基线。
3. **局部边界。** 本文方法并非在每个数据集上都最优：`beijing-pm25`、`superconduct_43174`、`obesity`、`iranian-churn`、`scene_312` 等数据集上仍有基线方法表现更好；此外，AMG 缺 2 个回归数据集、AC 仅覆盖 13 个分类数据集，相关比较按实际共同数据集数计算。

<img src="文档资料/图/KRG-CASH_实验对比/fig_main_total_rank_7methods.png" width="900" />*图 2：KRG-CASH 与六个基线在统一 30 个数据集口径下的总体平均排名（越低越好）与 Top-1 总数。排名在“KRG-CASH + 六个基线”的独立对比组内，按各数据集 3 个随机种子均值对组内可用方法排名（并列同名次），再按分类与回归可用数据集数加权综合；括号内 Top-1 为分类与回归 Top-1 次数之和。AC 仅参与分类排名，AMG 因 2 个回归数据集超时按可用数据集参与排名；图中数值与表 3-2 一致；基础配置与本文方法的独立对比见表 3-1，不混入本图排名族。*

<img src="文档资料/图/KRG-CASH_实验对比/candidate_D_rank_vs_top1.png" width="900" />*图 3：30 个数据集上各方法的总平均排名（横轴，越低越好）与 Top-1 数量（纵轴，越高越好）。红色点为本文方法，其余为六个基线；图中标签* `V11 (CASH-CRS-KAMG)` *为历史绘图标签，对应本文方法 KRG-CASH。本文方法位于左上方，表明其在总平均排名与 Top-1 数量上均优于六个基线；排名口径同图 2，AC 仅参与分类排名。*

## 3. 方法级汇总

本节先给出本文方法与基础配置 `KRG-CASH-Base` 的总体对比（表 3-1），再给出本文方法与六个基线的独立对比（表 3-2）。表 3-1 中本文方法行的统计量对应表 3-2 的参考方法行，基础配置行对应同架构基础配置 `KRG-CASH-Base` 的独立对比结果；两行的平均得分、平均名次与 Top-$x$ 次数均分别在各自“参考方法 + 六个基线”的方法集合内计算（不在同一排名族中同时放入两个参考方法）。其中分类任务覆盖 14 个数据集（7 个方法，含仅支持分类的 AC），回归任务覆盖 16 个数据集（6 个方法，AC 不参与回归；AMG 因超时仅 14 个回归数据集可用）。名次在每个数据集内按 3 个随机种子均值的 4 位小数显示值对组内可用方法排名（并列同名次）；Top-$k$ 次数为名次不超过 $k$ 的数据集数；总平均排名为分类与回归平均名次按该方法可用数据集数加权的综合名次（AC 仅分类，故总平均排名等于其分类平均名次）。

**表 3-1：本文方法 KRG-CASH 与基础配置 KRG-CASH-Base 的对比**

<table style="min-width: 200px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>方法</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>总平均排名</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>分类均值 Acc</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>分类平均名次</p></th><th colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类 Top-1 / Top-2 / Top-3</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>回归均值 <span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span></p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>回归平均名次</p></th><th colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归 Top-1 / Top-2 / Top-3</p></th></tr><tr><td colspan="1" rowspan="1"><p><strong>KRG-CASH（本文方法）</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>1.87</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>0.8860</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>2.71</strong></p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong>6 / 8 / 10</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>0.7820</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>1.12</strong></p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong>14 / 16 / 16</strong></p></td></tr><tr><td colspan="1" rowspan="1"><p><strong>KRG-CASH-Base（基础配置）</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>2.23</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8805</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>2.64</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>3 / 9 / 10</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7629</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>1.88</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>8 / 12 / 14</p></td></tr></tbody>
</table>

> **说明：** `KRG-CASH-Base` 为与本文方法共享检索队列与知识层架构、采用默认预处理（IQR 裁剪）与 50+10×5 预算形状的同架构基础配置。本文方法与基础配置两行的分类、回归指标分别在各自“参考方法 + 六个基线”的独立排名族内计算（本文方法行与表 3-2 的参考方法行一致），总平均排名为分类与回归平均名次按可用数据集数加权得到的综合名次。

**表 3-2：本文方法** `KRG-CASH` **与六个基线的独立对比（分类 14 个数据集，7 个方法；回归 16 个数据集，6 个方法）**

<table style="min-width: 200px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>方法</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>总平均排名</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>分类均值 Acc</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>分类平均名次</p></th><th colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>分类 Top-1 / Top-2 / Top-3</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>回归均值 <span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span></p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>回归平均名次</p></th><th colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>回归 Top-1 / Top-2 / Top-3</p></th></tr><tr><td colspan="1" rowspan="1"><p><strong>KRG-CASH（本文）</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">1.87</mark></strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>0.8860</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">2.71</mark></strong></p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong>6 / 8 / 10</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong>0.7820</strong></p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">1.12</mark></strong></p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong>14 / 16 / 16</strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>AMG</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>2.86</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8801</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>3.14</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>2 / 5 / 10</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7773</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>2.57</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>0 / 8 / 13</p></td></tr><tr><td colspan="1" rowspan="1"><p>LLM-CASH</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>3.37</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8789</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>3.07</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>4 / 6 / 8</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7508</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>3.62</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>1 / 1 / 6</p></td></tr><tr><td colspan="1" rowspan="1"><p>LB-MCTS</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>3.70</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8790</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>4.71</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>0 / 2 / 3</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7581</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>2.81</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>1 / 7 / 11</p></td></tr><tr><td colspan="1" rowspan="1"><p>RS</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>4.93</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8789</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>4.36</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>2 / 4 / 6</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7288</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>5.44</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>0 / 0 / 0</p></td></tr><tr><td colspan="1" rowspan="1"><p>BO</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>4.77</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8789</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>4.57</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>1 / 2 / 2</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.7348</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>4.94</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>0 / 1 / 2</p></td></tr><tr><td colspan="1" rowspan="1"><p>AC</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>5.08</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.8683</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>5.08</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>0 / 1 / 3</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>—</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>—</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>—</p></td></tr></tbody>
</table>

结合表 3-1 与表 3-2：本文方法相对基础配置 KRG-CASH-Base 在分类上提高了平均 Accuracy（0.8805→0.8860，+0.55pp）与 Top-1 次数（3→6），但分类平均名次略升高（2.64→2.71）、Top-2 次数由 9 降至 8，说明分类收益集中于少数数据集并伴随个别数据集排名下降；在回归上，平均 $R^2$（0.7629→0.7820）、平均名次（1.88→1.12）以及 Top-1 / Top-2 / Top-3 次数（8/12/14→14/16/16）均一致改善，总平均排名由 2.23 降至 1.87。表 3-2 进一步显示，在与六个基线的独立对比中，本文方法的分类均值 0.8860、分类平均名次 2.71、分类 Top-1 / Top-2 / Top-3 为 6 / 8 / 10；回归均值 0.7820、回归平均名次 1.12、回归 Top-1 / Top-2 / Top-3 为 14 / 16 / 16，均为组内最优。

<img src="文档资料/图/KRG-CASH_实验对比/fig1_primary_metric_bars.png" width="980" />*图 4：全部基线与 KRG-CASH、KRG-CASH-Base 的平均主指标对比。左：分类平均 Accuracy；右：回归平均 $R^2$（按可用成功运行/数据集统计，AC 无回归；AMG 回归仅 14/16 个数据集可用）。*

<img src="文档资料/图/KRG-CASH_实验对比/fig2_average_rank_bars.png" width="980" />*图 5：独立对比组内的平均数据集名次（越低越好），括号内为该方法的 Top-1 次数。名次分别在“基础配置 + 六个基线”和“本文方法 + 六个基线”两个独立方法集合内按数据集 4 位小数显示值计算，不将两个参考方法放入同一排名族。*

图 4 与图 5 分别以柱状图展示分类/回归平均主指标与独立对比组内的平均名次；图 6 进一步将本文方法、基础配置与六个基线的分类 Accuracy、回归 $R^2$ 与 30 个数据集总平均排名并列汇总。

<img src="文档资料/图/KRG-CASH_实验对比/candidate_C_combined_3panel_with_V8.png" width="1100" />*图 6：KRG-CASH（V11）、基础配置 KRG-CASH-Base 与六个基线的主指标及综合排名对比。左：分类平均 Accuracy；中：回归平均 $R^2$；右：30 个数据集总平均排名（越低越好）。图中* `CASH-CRS-KAMG`*、*`CASH-CRS-KAMG-Base`*、*`V8` *为历史绘图标签，分别对应本文方法与基础配置；基础配置与本文方法的平均名次来自各自独立对比组，仅作并列展示，不构成同一排名族。*

## 4. 本文方法与基础配置的对比（含 MFAP 的端到端作用）

### （1）配对汇总

本文方法与基础配置 `KRG-CASH-Base` 在相同 30 个数据集 × 3 个随机种子、相同划分与 100 次预算下配对比较（均 90/90 成功）：

<table style="min-width: 175px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>任务</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>数据集数</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>本文方法均值</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>基础配置均值</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>Δ（本文方法−基础配置）</p></th><th colspan="1" rowspan="1"><p>胜/平/负（本文方法视角）</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>Wilcoxon <span data-math-inline="" data-latex="p" data-math-delimiter="$"></span></p></th></tr><tr><td colspan="1" rowspan="1"><p>分类（Accuracy）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>14</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.885988</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.880519</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.5469pp</p></td><td colspan="1" rowspan="1"><p>10 / 0 / 4</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.1487</p></td></tr><tr><td colspan="1" rowspan="1"><p>回归（<span data-math-inline="" data-latex="R^2" data-math-delimiter="$"></span>）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>16</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.782015</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.762907</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>+0.019108</p></td><td colspan="1" rowspan="1"><p>12 / 0 / 4</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.02899</p></td></tr></tbody>
</table>

### （2）逐数据集差异与机制对应

分类上本文方法相对基础配置的提升高度集中于 `online-shoppers`（0.9007 vs 0.8468，+5.39pp），其余依次为 `diabetic-retinopathy` +1.88pp、`scene_312` +0.56pp、`in-vehicle-coupon` +0.38pp、`support2` +0.31pp、`2dplanes-cls` +0.26pp、`dry-bean` +0.17pp、`ova-breast` +0.11pp、`cpu_act_761` +0.10pp、`default-of-credit-card-clients` +0.05pp；基础配置优于本文方法的数据集为 `iranian-churn`（−0.53pp）、`obesity`（−0.80pp）、`raisin`（−0.18pp）、`delta_ailerons`（−0.05pp）。回归上本文方法相对基础配置的增益来自 `socmob_541` +0.1520、`pol_201` +0.0997、`elevators_216` +0.0264、`airfoil_self_noise` +0.0123、`seoul-bike` +0.0120、`apartment-rent` +0.0071、`parkinsons-telemonitoring` +0.0047、`wine-reviews` +0.0037、`concrete_compressive_strength` +0.0035、`delays_zurich` +0.0021、`tetouan-power` +0.0019、`gas-turbine` +0.0002；负项为 `appliances-energy` −0.0159、`beijing-pm25` −0.0037、`houses_537` −0.0002、`superconduct_43174` −0.0002。

从模型族分布看，本文方法的 90 个最终配置中树模型族占 82 个（91.1%）：分类 42 个 run 中树族 34 个（lightgbm 14、catboost 10、xgboost 2、hist_gradient_boosting 2、gradient_boosting 2、random_forest 2、adaboost 1、extra_trees 1），非树族 8 个（mlp 4、libsvm_svc 2、linear_model 1、lda 1）；回归 48 个 run **全部为树族**（catboost 12、extra_trees 12、xgboost 11、lightgbm 6、random_forest 4、gradient_boosting 3）。回归 100% 树族与表 1 中树模型在移除 IQR 裁剪后获益的离线证据一致，也与本文方法相对基础配置的主要回归增益数据集（`socmob_541`、`pol_201`、`elevators_216`、`airfoil_self_noise`）重合；分类中仍有 8 个非树配置胜出，说明保留非树族裁剪是必要的平衡。需要再次强调：这是端到端观察与离线证据的一致性，不是 MFAP 单因素因果消融的替代。

图 7 进一步给出本文方法与基础配置相对各基线的平均提升：在分类与回归任务上，本文方法对每个基线的平均提升幅度均大于基础配置。

<img src="文档资料/图/KRG-CASH_实验对比/fig3_delta_vs_baselines.png" width="1100" />*图 7：本文方法 KRG-CASH（红）与基础配置 KRG-CASH-Base（蓝）相对六个基线的平均提升。左：分类 Δ Accuracy（参考方法 − 基线，pp）；右：回归 Δ $R^2$。柱高为共同数据集上逐数据集配对差值的均值（正值表示参考方法更优）；图中* `CASH-CRS-KAMG`*、*`CASH-CRS-KAMG-Base` *为历史绘图标签。*

## 5. 与全部基线的配对显著性与多重比较校正

本节按统一的 30 个数据集口径比较本文方法与六个基线：对每个共同数据集取 3 个随机种子主指标均值（分类为 Accuracy，回归为 $R^2$，均越高越好），以本文方法减基线得到逐数据集差值；按 4 位小数显示值统计胜 / 平 / 负，并用逐数据集双侧配对 Wilcoxon 符号秩检验 \[18\] 评估整体差异，最后在六个基线的比较族内统一进行 Holm 逐步法校正 \[19\]。由于基线覆盖度不同，AMG 缺 2 个回归数据集（可配对 28 个数据集），AC 仅支持分类（可配对 13 个分类数据集）；LLM-CASH、LB-MCTS、RS、BO 均覆盖全部 30 个数据集。

**表 3-3：本文方法与六个基线的统一 30 个数据集配对比较**

<table style="min-width: 150px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>基线</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>可配对数据集数</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>本文方法胜 / 平 / 负</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>合并 Wilcoxon <span data-math-inline="" data-latex="p" data-math-delimiter="$"></span></p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>Holm 校正 <span data-math-inline="" data-latex="p" data-math-delimiter="$"></span></p></th><th colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p>Holm 显著</p></th></tr><tr><td colspan="1" rowspan="1"><p>AMG（<strong>运行超时2个</strong>）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>28</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>21 / 1 / 6</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000452</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000904</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">是</mark></strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>LLM-CASH</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>30</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>22 / 1 / 7</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000148</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000591</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">是</mark></strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>LB-MCTS</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>30</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>25 / 0 / 5</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000197</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000591</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">是</mark></strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>RS</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>30</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>27 / 0 / 3</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000022</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.000108</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">是</mark></strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>BO</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>30</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>27 / 0 / 3</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.0000012</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.0000072</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">是</mark></strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>AC（<strong>仅支持分类</strong>）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>13</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>11 / 0 / 2</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.014648</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.014648</p></td><td colspan="1" rowspan="1" data-align="center" align="center" style="text-align: center;"><p><strong><mark data-color="#ffd700aa" style="background-color: rgba(255, 215, 0, 0.667); color: inherit;">是</mark></strong></p></td></tr></tbody>
</table>

在统一的 30 个数据集口径下，本文方法对全部六个基线的配对 Wilcoxon 检验均显著，经 Holm 校正后仍全部显著（最大校正 $p=0.0146$，来自 AC 的 13 个分类数据集；其余基线的校正 $p$ 均不超过 0.000904）。具体来看：对 BO 与 RS 均为 27 胜 0 平 3 负，对 LB-MCTS 为 25 胜 0 平 5 负，对 LLM-CASH 为 22 胜 1 平 7 负，对 AMG（28 个共同数据集）为 21 胜 1 平 6 负，对 AC（13 个共同数据集）为 11 胜 0 平 2 负。因此，在 30 个数据集整体口径下，本文方法相对全部基线的优势均具有统计显著性。

作为补充，在 30 个数据集上完整可用的 5 个方法（KRG-CASH、LLM-CASH、LB-MCTS、RS、BO）中，本文方法平均名次为 **1.60**，其余依次为 LLM-CASH 2.73、LB-MCTS 2.83、BO 3.80、RS 4.03；Friedman 检验 $\chi^2=45.20$，$p=3.61\times10^{-9}$；Nemenyi 临界差 $CD_{0.05}=1.114$，本文方法与四个完整基线的平均名次差为 1.13\~2.43，均超过临界差，事后比较均显著。AMG（缺 2 个回归数据集）与 AC（仅分类 13 个数据集）不进入该完整方法秩检验，但其在表 3-3 的共同数据集配对检验中同样显著。

> 注：统一配对检验以每个数据集的 3 个随机种子主指标均值差值为统计量，分类与回归分别使用 Accuracy 与 $R^2$（均越高越好）；AMG 缺 `apartment-rent`、`tetouan-power`，AC 仅有分类结果，故分别按 28 与 13 个共同数据集计算，其余四个基线覆盖 30 个数据集。

## 6. 运行时间

**表 3-4：本文方法、基础配置与基线的运行时间（成功运行数口径）**

<table style="min-width: 150px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>方法</p></th><th colspan="1" rowspan="1"><p>成功运行数（总 / 分类 / 回归）</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>单次均值（min）</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>单次中位（min）</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>累计拟合（h）</p></th><th colspan="1" rowspan="1"><p>说明</p></th></tr><tr><td colspan="1" rowspan="1"><p>KRG-CASH（本文）</p></td><td colspan="1" rowspan="1"><p>90（42 / 48）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>39.12</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>17.26</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>58.7</p></td><td colspan="1" rowspan="1"><p>分类中位 10.88 min；回归中位 28.38 min</p></td></tr><tr><td colspan="1" rowspan="1"><p>KRG-CASH-Base</p></td><td colspan="1" rowspan="1"><p>90（42 / 48）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>37.99</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>15.77</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>57.0</p></td><td colspan="1" rowspan="1"><p>分类中位 8.77 min；回归中位 30.37 min</p></td></tr><tr><td colspan="1" rowspan="1"><p>AMG</p></td><td colspan="1" rowspan="1"><p>80（41 / 39）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>49.57</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>15.70</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>66.1</p></td><td colspan="1" rowspan="1"><p>10 次超时</p></td></tr><tr><td colspan="1" rowspan="1"><p>LB-MCTS</p></td><td colspan="1" rowspan="1"><p>87（39 / 48）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>34.11</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>14.38</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>49.5</p></td><td colspan="1" rowspan="1"><p>3 次失败</p></td></tr><tr><td colspan="1" rowspan="1"><p>LLM-CASH</p></td><td colspan="1" rowspan="1"><p>88（42 / 46）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>27.66</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>13.50</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>40.6</p></td><td colspan="1" rowspan="1"><p>2 次超时</p></td></tr><tr><td colspan="1" rowspan="1"><p>BO</p></td><td colspan="1" rowspan="1"><p>88（41 / 47）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>29.67</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>7.09</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>43.5</p></td><td colspan="1" rowspan="1"><p>复用旧结果（少 2 格）</p></td></tr><tr><td colspan="1" rowspan="1"><p>RS</p></td><td colspan="1" rowspan="1"><p>90（42 / 48）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>65.49</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>12.67</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>98.2</p></td><td colspan="1" rowspan="1"><p>复用旧结果</p></td></tr><tr><td colspan="1" rowspan="1"><p>AC</p></td><td colspan="1" rowspan="1"><p>38（38 / 0）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>32.34</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>1.39</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>20.5</p></td><td colspan="1" rowspan="1"><p>仅分类；复用旧结果</p></td></tr></tbody>
</table>

本文方法的单次中位耗时 17.26 分钟，与 LB-MCTS（14.38）、LLM-CASH（13.50）同量级，高于基础配置的 15.77 分钟；均值受 `ova-breast` 等长尾数据集影响，应同时报告均值与中位数。全量实验在 30 并发下墙钟约 5h07m；本文方法的 LLM 用量为 1,579 calls / 19,102,887 tokens，errors=0、empty=0。

## 7. 结论与边界

**结论一：本文方法在基础配置之上取得了回归显著、分类方向一致的端到端提升。** 在 30 个数据集 × 3 个随机种子的全量协议下，本文方法分类 Accuracy 0.885988、回归 $R^2$ 0.782015；相对基础配置分类 +0.5469pp（10 胜 4 负，Wilcoxon $p=0.1487$）、回归 +0.019108（12 胜 4 负，Wilcoxon $p=0.02899$）。回归最终配置 48/48 为树族，全量 82/90 为树族，与 MFAP 对树模型尾部信息保护的机制相符。

**结论二：在统一的 30 个数据集口径下，本文方法相对全部六个基线的整体优势均具有统计显著性。** 在各自独立对比组内，本文方法的总平均排名为 1.87，优于基础配置 KRG-CASH-Base 的 2.23 及六个基线（AMG 2.86、LLM-CASH 3.37、LB-MCTS 3.70、BO 4.77、RS 4.93、AC 5.08）；在 30 个数据集上取得 20 个 Top-1、24 个 Top-2、26 个 Top-3。按统一 30 个数据集配对 Wilcoxon 检验，对六个基线经 Holm 校正后均显著（最大校正 $p=0.0146$）；在 30 个数据集上完整可用的 5 个方法中，本文方法平均名次 1.60，Friedman 检验 $p=3.61\times10^{-9}$，Nemenyi 事后比较均显著优于其余 4 个完整基线。论文写作中应以统一 30 个数据集口径报告整体显著性，并同时说明各基线的可用数据集覆盖范围。

**结论三：MFAP 是 KRG-CASH 相对现有共享预处理的主要方法模块，也是主表协议边界。** 离线同配置证据、最终树族占比与回归增益数据集三者一致地指向树模型 IQR 裁剪瓶颈；但本文主表比较的是基线标准预处理与 KRG-CASH 完整方法，不能把全部差异归因于知识层或 LLM 搜索。论文应当：(1) 在方法章节明确 MFAP 的定义、两层预处理划分与实现；(2) 补充 `default / no_clip / mfap`（MFAP）三臂完整搜索消融；(3) 将主表定位为“标准基线协议 vs KRG-CASH 完整方法”的完整方法对比，并如实报告边界。

**边界一：局部数据集仍存在更优方法，显著性为 30 个数据集整体口径。** 本文方法在 `obesity`、`iranian-churn`、`scene_312`、`appliances-energy`、`beijing-pm25`、`houses_537`、`superconduct_43174` 等少数数据集上低于部分基线或基础配置；论文不应以“每个数据集都最优”表述本文方法。整体显著性结论按统一的 30 个数据集口径成立，同时需注明 AMG 缺 2 个回归数据集、AC 仅覆盖 13 个分类数据集。

**边界二：基线数据存在不完整单元，且方法级预处理口径需显式声明。** AC 仅分类且缺 5 个分类数据集；AMG 缺 2 个回归数据集及少量种子；BO 缺 2 格；LB-MCTS 有 3 个失败运行。全部结果按可用成功运行/数据集报告并标注 `n_datasets / n_runs`；配对检验只使用共同数据集，不以插补或未说明的均值填补缺口。六基线采用统一标准预处理（`default`：模型适配阶段对数值特征列执行 IQR 裁剪），KRG-CASH 方法内部采用 MFAP（实现名 `mfap`），这一协议边界已在第 2.4 节与第 3.1 节声明。

**边界三：验证集选择与评估波动。** 最终选择只依据 val $J(c)$，`online-shoppers` 等单项对分类均值贡献大；LLM 在 temperature=0 下仍存在服务端非确定性，3 个随机种子仅覆盖数据划分变化，不能完全消除搜索路径方差。后续工作应增加多随机种子重复实验与置信区间，并在 MFAP（`mfap`）三臂消融的基础上继续分析分类弱项与验证—测试选择偏差。

---

# 四、结果与启发

## 1. 主要结果回顾

在 30 个数据集 × 3 个随机种子的标准协议下，KRG-CASH 90/90 成功；分类平均 Accuracy 0.885988、回归平均 $R^2$ 0.782015。相对同架构基础配置 KRG-CASH-Base，分类 +0.5469pp（10 胜 4 负，Wilcoxon $p=0.1487$）、回归 +0.019108（12 胜 4 负，Wilcoxon $p=0.02899$）。在统一 30 个数据集口径下，本文方法总平均排名 1.87，相对六个基线的配对 Wilcoxon 检验经 Holm 校正后均显著；在 30 个数据集中取得 20 个 Top-1、24 个 Top-2、26 个 Top-3。最终 90 个配置中树模型族占 82 个（91.1%），其中回归 48/48 全部为树族。离线同配置对照显示，移除树族 IQR 裁剪在 `online-shoppers`、`pol_201`、`socmob_541`、`elevators_216` 等数据集上带来明显提升，与 MFAP 的机制解释一致。

## 2. 研究启发

**启发一：CASH 的问题定义应从“算法 + 超参数”扩展到“算法 + 超参数 + 模型族相关处理策略”。** 传统 CASH 通常将配置写成 $c=(f,\theta)$，把数据预处理视为搜索之前的统一步骤；但前期实验表明，部分处理环节的效果依赖模型族，同一处理策略可能在不同模型族上产生不同甚至相反的作用。因此，更一般的形式是 $c=(f,\theta,P_f)$，其中 $P_f$ 表示与模型族 $f$ 相关的处理策略。AutoML 系统已开始将预处理与模型选择组织为 pipeline 决策\[20\]，AutoML 综述也将 CASH 视为有限预算下的联合优化问题\[21\]；本文实验进一步说明，在 CASH 中显式建模“模型族—处理策略”的依赖关系具有必要性。未来 CASH 基准可将处理策略纳入配置审计与搜索空间，而不再把它当作与模型无关的固定前置步骤。

**启发二：统一评测协议与方法模块需要分层设计。** 所有方法共享与模型无关的数据准备（划分、插补、编码、预算和指标），以保证基线之间的可复现性和公平性；与模型族相关的处理策略则属于方法模块，应在方法定义、实验协议和消融实验中显式声明。MFAP 的设计说明：对树模型族保留未裁剪特征、对非树尺度敏感族保留训练集拟合的 IQR 裁剪，比 `default` 的全局统一裁剪或 `no_clip` 的全不裁剪更符合不同模型族的归纳偏置。

**启发三：检索先验、离线知识与任务内反馈可以形成互补。** 第一阶段多视图检索把历史配置迁移为目标任务的候选队列，第二阶段 KT/KTG 知识与 LLM 邻域生成在队列热启动后提供方向和局部修正，100 次评估预算因此被拆分为“广度起点”与“反馈精修”两个阶段。该结果表明，在有限预算 CASH 中，历史检索提供冷启动、知识层提供可解释方向、LLM 与实测反馈负责局部搜索，三者不是相互替代关系，而是互补关系。

**启发四：模型族相关处理策略值得作为独立研究方向。** 当前 MFAP 仅针对 IQR 裁剪这一种处理环节，未来可进一步研究：处理策略如何随模型族、数据集元特征和参数配置条件化；如何在 CASH 搜索空间中联合优化 $P_f$ 与 $(f,\theta)$；以及如何在统一预算下评估处理策略搜索的收益与代价。本文的三元组问题定义与 MFAP 设计可作为这一方向的起点。

## 3. 研究边界

上述结论的适用边界包括：MFAP 的最终补充实验为 `default / no_clip / mfap` 三臂消融；主表比较为“基线标准预处理流程 vs KRG-CASH 完整方法”，不将全部差异归因于搜索算法；六基线中的部分单元存在缺失或超时，分类结果统计证据相对有限；MFAP 仅处理 IQR 裁剪，不覆盖所有模型族相关处理环节。

---

# 参考文献

\[1\] Thornton C, Hutter F, Hoos H H, et al. Auto-WEKA: Combined selection and hyperparameter optimization of classification algorithms\[C\]//Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2013: 847-855. DOI: 10.1145/2487575.2487629.

\[2\] Wang C, Wang H, Mu T, et al. Auto-Model: Utilizing research papers and HPO techniques to deal with the CASH problem\[C\]//2020 IEEE 36th International Conference on Data Engineering (ICDE). IEEE, 2020: 1906-1909. DOI: 10.1109/ICDE48307.2020.00200.

\[3\] Mu T, Wang H, Wang C, et al. Auto-CASH: A meta-learning embedding approach for autonomous classification algorithm selection\[J\]. Information Sciences, 2022, 591: 344-364.

\[4\] Mu T, Wang H, Liang C, et al. Auto-TSF: Towards proxy-model-based meta-learning for automatic time series forecasting algorithm selection\[C\]//2025 IEEE 41st International Conference on Data Engineering (ICDE). IEEE, 2025: 487-500.

\[5\] Bergstra J, Bengio Y. Random search for hyper-parameter optimization\[J\]. Journal of Machine Learning Research, 2012, 13(2): 281-305.

\[6\] Garrido-Merchán E C, Hernández-Lobato D. Dealing with categorical and integer-valued variables in Bayesian optimization with Gaussian processes\[J\]. Neurocomputing, 2020, 380: 20-35.

\[7\] Lindauer M, Eggensperger K, Feurer M, et al. SMAC3: A versatile Bayesian optimization package for hyperparameter optimization\[J\]. Journal of Machine Learning Research, 2022, 23(54): 1-9.

\[8\] El Hili Y A, Thomas A, Tiomoko M, et al. LLMs as in-context meta-learners for model and hyperparameter selection\[EB/OL\]. arXiv:2510.26510, 2025. https://arxiv.org/abs/2510.26510.

\[9\] de Souza L A C, Sammarco M, Achir N, et al. AutoMHS-GPT: Automated model and hyperparameter selection with generative pre-trained model\[C\]//2024 IEEE 13th International Conference on Cloud Networking (CloudNet). IEEE, 2024: 1-8.

\[10\] Yang C, Wang X, Lu Y, et al. Large language models as optimizers\[C\]//The Twelfth International Conference on Learning Representations (ICLR). 2024. arXiv:2309.03409. https://arxiv.org/abs/2309.03409.

\[11\] Breiman L. Random forests\[J\]. Machine Learning, 2001, 45(1): 5-32.

\[12\] Geurts P, Ernst D, Wehenkel L. Extremely randomized trees\[J\]. Machine Learning, 2006, 63(1): 3-42.

\[13\] Friedman J H. Greedy function approximation: A gradient boosting machine\[J\]. The Annals of Statistics, 2001, 29(5): 1189-1232.

\[14\] Chen T, Guestrin C. XGBoost: A scalable tree boosting system\[C\]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2016: 785-794.

\[15\] Ke G, Meng Q, Finley T, et al. LightGBM: A highly efficient gradient boosting decision tree\[C\]//Advances in Neural Information Processing Systems 30 (NeurIPS). 2017: 3146-3154.

\[16\] Prokhorenkova L, Gusev G, Vorobev A, et al. CatBoost: Unbiased boosting with categorical features\[C\]//Advances in Neural Information Processing Systems 31 (NeurIPS). 2018: 6638-6648.

\[17\] Xu B, Qian W, Tung L, et al. Tree-structured synergy of large language models and Bayesian optimization for efficient CASH\[C\]//Advances in Neural Information Processing Systems (NeurIPS). 2026. arXiv:2601.12355. https://arxiv.org/abs/2601.12355.

\[18\] Wilcoxon F. Individual comparisons by ranking methods\[J\]. Biometrics Bulletin, 1945, 1(6): 80-83.

\[19\] Holm S. A simple sequentially rejective multiple test procedure\[J\]. Scandinavian Journal of Statistics, 1979, 6(2): 65-70.

\[20\] Feurer M, Klein A, Eggensperger K, et al. Efficient and robust automated machine learning\[C\]//Advances in Neural Information Processing Systems 28 (NeurIPS). 2015: 2962-2970.

\[21\] Hutter F, Kotthoff L, Vanschoren J, eds. Automated Machine Learning: Methods, Systems, Challenges\[M\]. Cham: Springer, 2019. DOI: 10.1007/978-3-030-05318-5.

---

# 附录 A：知识层与规则表

> 本方法的离线知识层由 KT 参数规则表与 KTG 族级地形组成；运行时按当前搜索状态筛选与渲染，不修改规则表本体。

## A.1 规则表摘要

1. **规则表（**`DATA/Knowledge/kt_cash/v1/rule_table.holdout.json`**）**：
   - 总规则 652 条：`no_rule` 547 条、`confirmed` 70 条（其中 19 条带条件）、`tentative` 35 条；
   - 运行时注入候选为 51 条 `confirmed` 且无条件的规则，覆盖 12 个算法族；默认 `rule_max_rendered=18`，先做任务过滤（分类 50 / 回归 48），再做竞争族过滤与当前/相邻区间过滤；
   - 规则证据：A 档直接测试与 B 档混淆测试，默认 `rule_evidence_policy=annotate`，显式 `filter` 才移除 A 档冲突规则。
2. **族级地形（**`DATA/Knowledge/ktg_cash/v1/blocks.holdout.db`**）**：
   - 3,138 个地形块；数据集内节点/边权重按 `record_cap=200` 归一化；数据集间按相似度加权；显示 `datasets / records / effective_datasets`；
   - 每轮最多 3 个族（含 1 个探索槽）、每族最多 8 条单参数方向、最多 2 个样本稀少区域；无可用方向或参考点不可覆盖时让出槽位；
   - 参考点降级链：全历史最优且可覆盖 → 最佳可覆盖 → 一参数一档邻居 → 让出槽位；
   - 退化条件：聚合节点数 &lt;3 或可用边 &lt;4 时退化为单个原始块并标 `single_block=true`。
3. **两类知识的符号口径**：规则层 $z=(cq-\mu)/\sigma$，$cq$ 高值更优，故 $z$ 越大越好；规则效应量 $\Delta z=z_{\text{right}}-z_{\text{left}}$，正号表示迁移到右侧区间更好；地形边存储 $\Delta z=z_{\text{src}}-z_{\text{dst}}$，展示值 $\mathrm{gain}=-\Delta z=z_{\text{dst}}-z_{\text{src}}$。规则表 `direction` 只是桶类型，排序与展示一律用 `effect_z`。

## A.2 51 条确认且无条件规则

> 规则表共 652 条：547 条 `no_rule`、105 条有结论（70 条 `confirmed`，其中 19 条带条件；35 条 `tentative`）。下列 51 条为 `confirmed` 且无条件，覆盖 12 个算法族。字段含义：`Δz` 为跨数据集汇总的效应量中位数（正 = 迁移到右侧区间更好），`支撑` 为验证该规则的数据集数，`一致` 为方向同号比例。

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

# 附录 B：结果口径与复现说明

 1. **数据划分与评估**：test 占 20%，其余 80% 按 75/25 划分为 train 与 val（约 60/20/20）；`split_seed = seed + fold_index`（fold=0）；所有方法在同一 `(dataset, seed)` 上共享划分；val 用于训练期打分与最终选择，test 只在最终配置上评估一次，最终配置在 train+val 上重新拟合。
 2. **主指标与选择准则**：分类 Accuracy、回归 $R^2$，均越高越好；分类 loss 为 $1-\mathrm{Accuracy}$，回归 loss 为 MSE；最终选择 $J(c)$ 在分类为 $(1-\mathrm{Accuracy},\mathrm{LogLoss})$，回归为 $(\mathrm{MSE},\mathrm{MAE})$，按字典序比较。
 3. **单元格与名次**：3 个随机种子（42/43/44）的均值 ± 样本标准差（ddof=1）；`**粗体**` 为该数据集可用方法中的最优，<u>下划线</u>为次优，`†` 表示不足 3 个随机种子，`—` 表示无可用结果；名次按 4 位小数显示值计算、并列同名次；基础配置组与本文方法组分别独立计算名次，分类每组为 7 个方法（含 AC，仅在其 13 个分类数据集上参与），回归每组为 6 个方法（无 AC）；某方法在某数据集缺失不参与该数据集名次，其平均名次在自身可用数据集上取平均。
 4. **配对显著性**：逐数据集配对 Wilcoxon 符号秩检验 \[18\]（差值为 0 的数据集按标准做法剔除）；统一按 30 个数据集口径比较本文方法与六个基线，在六个基线的比较族内进行 Holm 逐步法校正 \[19\]；AMG 缺 2 个回归数据集（28 个共同数据集）、AC 仅分类（13 个共同数据集），其余四个基线覆盖 30 个数据集。表 3-1 与表 3-2 的平均名次、图 2、图 3 与图 5 的排名统计均使用各自独立对比组的排名口径。
 5. **基线与预处理口径**：AMG/LLM-CASH/LB-MCTS 本文实验使用 qwen4-35b-a3b、temperature=0、thinking off、100 iterations 实跑；RS/BO/AC 复用既有 100 轮结果（数据文件 SHA-256 已核对）；六基线统一采用 `preprocess_variant=default`（共享阶段仅插补与编码，模型适配阶段对数值特征列执行 IQR 裁剪；与历史标准预处理数值等价），基线之间不存在逐方法预处理差异；基础配置 `KRG-CASH-Base` 亦采用该标准语义。KRG-CASH 完整方法在内部流水线中启用 MFAP（实现名 `mfap`）；主表按第 2.4 节与第 3.7 节声明该协议边界。
 6. **标准协议**：`n_warm=30`、`n_rounds=14`、`n_candidates_per_round=5`（总预算 100）；`prompt_variant=v9mem`、`tried_scope=llm`、`repair_variant=full`；`temperature=0.0`、thinking off、`max_tokens=8192`；MFAP（实现名 `mfap`，`clip_factor=1.5`）；`max_trial_seconds=900`；LLM `timeout=600`、`max_retries=3`。`Config/methods/krg_cash.yaml` 与最新主实验计划 `experiences/4.Baseline_Comparison_Results/configs/krg_cash/main_7methods_30ds_b100_qwen4.yaml` 已按上述标准协议设置（`n_warm=30`、`n_rounds=14`、`temperature=0.0` 等）；正式复现仍以全量计划文件为准。
 7. **产物与复现脚本**：
    - 本文方法聚合：`experiences/4.Baseline_Comparison_Results/results/paper_30ds_3seeds_b100_qwen4_v11/aggregate/`
    - 基础配置聚合：`experiences/4.Baseline_Comparison_Results/results/paper_30ds_3seeds_b100_qwen4_v9/aggregate/`
    - 基线聚合：`experiences/4.Baseline_Comparison_Results/results/paper_30ds_3seeds_b100_qwen4_baselines/aggregate/`
    - 对比表与图重建：`experiences/4.Baseline_Comparison_Results/analysis/make_v11_vs_v9_baseline_comparison.py`
    - 汇总 CSV：`v11_vs_v9_baselines_per_dataset.csv`、`v11_vs_v9_baselines_method_summary.csv`、`v11_vs_v9_baselines_paired.csv`、`v11_vs_v9_direct_paired.csv`
    - 图：`文档资料/图/KRG-CASH_框架图_v10_v9改_加第二阶段标题.png`（图 1）、`文档资料/图/KRG-CASH_实验对比/fig_main_total_rank_7methods.png`（图 2）、`candidate_D_rank_vs_top1.png`（图 3）、`fig1_primary_metric_bars.png`（图 4）、`fig2_average_rank_bars.png`（图 5）、`candidate_C_combined_3panel_with_V8.png`（图 6）、`fig3_delta_vs_baselines.png`（图 7）
 8. **平台与环境**：LLM 为 `qwen4-35b-a3b`，thinking off，API key 仅由环境变量注入；`runtime.model_threads=1`、`CASH_MODEL_THREADS=1`；`CUDA_VISIBLE_DEVICES` 不设置（避免 XGBoost CUDA 探测造成单 trial 极慢）。
 9. **第一阶段检索模块复现口径**：实际 profile 为 `Config/cash_crs/profiles/krg_cash.yaml`（冻结的检索配方，源自 35 个开发数据集的调优结果，存在 tuning-on-benchmark 偏差）；六视图权重取 `Config/default.yaml` 的 `meta_features.weights`（带符号，和约为 2.4541），`exp_decay_weight` 不生效，实际衰减由 `similarity_decay=0.1` 控制。目标元特征在 `meta_feature_source=auto` 下实际来源逐 run 写入 `diagnostics.metadata_source`、`train_only_metadata` 与 `fair_isolation_claim`：正式 90 次运行 中 66 个为 `extracted_train_split`（训练分区实时抽取，168 个原始特征），24 个为 `normalized_full_dataset_cache`（8 个数据集 × 3 个随机种子命中全数据集缓存；其中 `pol_201` 因缓存 `task_type` 标记与回归任务不一致而被拒绝并回退训练集抽取）。复现严格训练集元特征须显式设置 `meta_feature_source=extract` 或清理缓存中的 benchmark 条目，并重跑受影响 run。
10. **第一阶段队列与运行审计**：正式 90 次运行中，候选池规模为 829–1025 条（均值约 950）；90/90 次运行的队列均填满 50 条（`queued_count=50`、`queue_filled=true`）。42 次分类正式运行的 50 条队列覆盖 11–16 个算法家族，且每个队列均包含 8 条位于 `queue_index=0–7` 的多样性探索槽；48 次回归正式运行的 50 条队列均只包含 5 个树家族（`extra_trees`、`random_forest`、`xgboost`、`lightgbm`、`catboost`）。全部 90 次正式运行均满足 `QUEUE=30`、`queue_warmup=30`、`served=100`、`llm_rounds=14`。队列条目记录 `config_id`、`dataset_name`、`s_sim`、`s_config_quality`、`s_rank`、`rank`、`queue_index` 与 `selection` 分项；`crs_score` 保存的是 `selection_quality`，真正用于排序的融合分在 `selection.selection_score`。

---

# 附录 C：代码实现

## C.1 代码结构

> 说明：仓库中的既有代码文件、配置与实验计划沿用开发期的历史命名；正文与图表统一使用论文方法名 KRG-CASH 与基础配置名 KRG-CASH-Base。

| 环节 | 实现 |
| --- | --- |
| 方法运行时 | `Methods/KRG-CASH/krg_cash/`（`optimizer.py`、`retrieval_runtime.py`、`rules.py`、`rule_evidence.py`、`terrain.py`、`prompt.py`、`generate.py`、`landscape.py`、`space.py`、`profile.py` 等；自包含，不继承其他方法包） |
| 历史知识库构建 | `DATA/raw_sources/pipelines/1.VerifyDocumentConsistency.py`、`1.2.CheckDatasetTaskType.py`、`1.3.FilterRecords.py`、`2.0.PrecomputeDatasetScores.py`、`2.1.ProcessRecordData.py`、`2.5.Extract_Data_FE.py`、`2.6.FeatureJsonNormalize.py`、`9_01_data_balancing.py`、`9_02_RunResult_exchange.py`、`3.Build_CASH_KB.py`（共享归一化与评分逻辑见 `_pipeline_common.py`）；产物为 `DATA/Storage/cash_kb.db`、`DATA/Storage/kb_index.pkl` 与 `DATA/raw_sources/data/Meta_Features_Norm_Cache_20260629_041033.json` |
| 第一阶段检索模块 | `Methods/KRG-CASH/krg_cash/retrieval_runtime.py`（六视图相似度、候选池、融合排序、适配与队列构建）；`DATA/Storage/cash_kb.db` 与 `DATA/Storage/kb_index.pkl`（历史配置库）；`MetaFeatures/extractor.py`（目标元特征抽取）；`Methods/_shared/baselines/core/historical_config.py`（历史配置适配层）；`Config/default.yaml`（元特征视图与权重） |
| 方法入口与配置 | `Methods/KRG-CASH/run.py`；`Config/methods/krg_cash.yaml`（方法默认配置）；`Config/cash_crs/profiles/krg_cash.yaml`（检索 profile）；`Config/default.yaml`（元特征基座） |
| 标准全量实验计划 | `experiences/4.Baseline_Comparison_Results/configs/krg_cash/main_7methods_30ds_b100_qwen4.yaml`（7 方法统一计划；MFAP 三臂消融见同目录 `ablation_*.yaml`） |
| MFAP 实现 | `Methods/_shared/baselines/core/mfap.py`（`TREE_MODEL_FAMILIES`、`normalize_variant`、`resolve_clip_policy`、`apply_mfap_clipping`：模型适配阶段按 `default/no_clip/mfap` 决定是否裁剪数值特征列）；`Methods/_shared/baselines/core/data.py`（共享阶段仅 `SimpleImputer + OrdinalEncoder`，`feature_layout` 记录数值列边界；`_OutlierClipper` 作为 MFAP 工具保留）；`Methods/_shared/baselines/core/trainer.py`（`train_model` / `predict_with_config` 调用 MFAP）；`Methods/_shared/baselines/evaluation/runner.py`（把 `feature_layout` 的 `numeric_feature_count` 传给 `RunJob`，记录 policy 与数值特征数） |
| 知识库资产 | `DATA/Knowledge/kt_cash/v1/rule_table.holdout.json`（652 条规则）；`DATA/Knowledge/ktg_cash/v1/blocks.holdout.db`（3,138 个块） |
| 基础配置对照 | `KRG-CASH-Base` 全量实验与聚合产物独立保存，作为未启用 MFAP（`mfap`）的对照 |
| 基线与结果 | `paper_30ds_3seeds_b100_qwen4_baselines`（AMG/LLM-CASH/LB-MCTS 本文实验运行 + RS/BO/AC 复用）；聚合目录 `experiences/4.Baseline_Comparison_Results/results/<experiment>/aggregate/` |
| 提示词与审计 | 每轮 `prompts/krg_cash_round_*.txt` 与对应 response；每次运行 `*.recommendation.json`、`done.json`、`*.final.csv.gz` |
| 结果对比与绘图 | `experiences/4.Baseline_Comparison_Results/analysis/make_v11_vs_v9_baseline_comparison.py` 生成全部基线对比汇总、配对检验与基线对比图；图存放于 `文档资料/图/KRG-CASH_实验对比/` |
| 文档 | `文档资料/2026-12-21 V11_全量实验结果报告.md`、`文档资料/2026-12-21 V11_smart_clip_论文方法记录.md`、`文档资料/2026-12-22 Qwen4_B100_三LLM基线_最终结果报告.md`、`文档资料/2026-12-23 V11代码规范化与审查记录.md` |

## C.2 冻结的运行参数

以下为 `paper_30ds_3seeds_b100_qwen4_v11.yaml` 中实际生效的标准全量实验配置：

| 项 | 取值 |
| --- | --- |
| 方法名 | `KRG-CASH`（论文方法名；代码目录 `Methods/KRG-CASH`，配置与 profile 统一为 `krg_cash`） |
| 总预算 | 100 次验证评估 = **队列 30 + 14 轮 × 5 条 LLM** |
| 数据集与种子 | Benchmark V3 固定 30 个数据集（14 分类 / 16 回归）；随机种子 42 / 43 / 44 |
| 模型与接口 | `qwen4-35b-a3b`，OpenAI 兼容端点；API key 仅由环境变量注入，不写入配置文件/日志/prompt |
| LLM 解码参数 | `temperature=0.0`（`method_options.temperature` 与 `second_stage.temperature` 均为 0.0）；`max_tokens=8192`；thinking off |
| 提示词与修复 | `prompt_variant=v9mem`；`tried_scope=llm`；`repair_variant=full`；`repair_attempts=1`；`random_fill=true`；`on_llm_failure=abort`；`require_llm=true`；`save_prompt=true` |
| 第一阶段检索与队列 | `profile=krg_cash`；`similarity_mode=multi_view`；`top_k_sim=50`；`top_k_config=50`；`n_push=2`；`leave_one_out=true`；`similarity_decay=0.1`；`cross_task=true`；`selection_mode=fusion`；`dedup_configurations=true`；`quality_field=nps`（回归）/ `config_quality`（分类）；`per_source_limit=20`（分类，回归为 `null`）；`per_source_family_limit=3`（回归，分类为 `null`）；`algorithm_n_push=15`（回归，分类为 `null`）；分类融合权重 0.97/0.02/0.01/0.00 + 8 个跨家族多样性槽；回归融合权重 0.20/0.05/0.05/0.70，容量区间 `[10,300]`；`second_stage.n_warm=30` |
| 知识层渲染 | `max_families=3`、`max_directions=8`、`max_sparse_regions=2`、`shrinkage_lambda=3.0`、`explore_slots=1`、`rule_max_rendered=18`、`rule_evidence_policy=annotate`、`family_policy=competitive`、`anchor_policy=best_coverable`、`source_policy=expanded`、`source_top_k=6`、`aggregate_weight=similarity`、`record_cap=200`、`skip_empty_families=true` |
| 预处理（MFAP） | `method_options.preprocess_variant=mfap`（MFAP 实现名）；`clip_factor=1.5`；共享阶段仅插补/编码；MFAP 在模型适配阶段仅对数值特征列裁剪：树族不裁剪，非树族拟合 `_OutlierClipper` |
| 超时与重试 | `method_options.max_trial_seconds=900`；LLM `timeout=600`；`max_retries=3`；全量运行级 `timeout_seconds=172800` |
| 运行资源 | `runtime.model_threads=1`；`CASH_MODEL_THREADS=1`；`CUDA_VISIBLE_DEVICES` **不设置**（避免 XGBoost CUDA 探测导致单 trial 极慢） |
| 选择准则 | 分类 $(1-\mathrm{Accuracy},\mathrm{LogLoss})$；回归 $(\mathrm{MSE},\mathrm{MAE})$ |
| 全量完成情况 | 本文方法：90/90 成功，0 失败，0 超时；三 LLM 基线在本文实验中 270/270 完成，成功 255 / 失败 3 / 超时 12（复制 RS/BO/AC 后共 471 个成功运行） |

> **方法默认 YAML 与标准全量协议的关系**：`Config/methods/krg_cash.yaml` 已采用上表标准协议（`n_warm=30`、`n_rounds=14`、`prompt_variant=full_memory`、`repair_variant=full`、`temperature=0.0`、`max_tokens=8192`、MFAP 实现名 `mfap`、`max_trial_seconds=900`）。正式复现仍建议使用全量实验计划文件，以确保 30 数据集 × 3 随机种子及所有方法级 override 完全一致。

### C.2.1 第一阶段检索与融合排序补充参数

```text
top_k_sim = 50
top_k_config = 50
n_push = 2
leave_one_out = true
similarity_mode = multi_view
similarity_decay = 0.1
cross_task = true
selection_mode = fusion
dedup_configurations = true
```

在该公共配置之上，本文方法的检索 profile 通过 `task_overrides` 为分类与回归使用不同的候选池与融合参数：

| 参数 | 分类任务实际值 | 回归任务实际值 |
| --- | --- | --- |
| `quality_field` | `config_quality` | `nps` |
| `fusion_weights`（quality / rank / similarity / capacity） | 0.97 / 0.02 / 0.01 / 0.00 | 0.20 / 0.05 / 0.05 / 0.70 |
| `per_source_limit` | 20 | `null` |
| `per_source_family_limit` | `null` | 3 |
| `algorithm_n_push` | `null`（仅受 `n_push=2` 约束） | 15 |
| `capacity_floor` / `capacity_ceiling` | 3 / 300（容量权重为 0，不参与打分） | 10 / 300 |
| `family_prior` / `algorithm_bonus` | 清空 | 启用 |
| `diversity_slots` | 8（跨非树家族探索名额） | 0 |

**融合排序分项与多样性配额的补充定义。** `selection_quality` 在分类上取 `config_quality`、回归上取 `NPS`；`rank_score` 为源数据集内历史排名分 `RankScore`；`similarity_component` 为当前候选池中 $S_{\text{sim}}$ 的 min-max 归一化（候选池内相似度跨度为 0 时取 0.5）；`capacity_component` 对 GBDT 家族计算 $\text{capacity}=\text{learning\_rate}\times\text{树数}$（树数取 `n_estimators` 或 `iterations`），按 $\text{capacity}<\text{floor}$、$\text{floor}\le\text{capacity}\le\text{ceiling}$、$\text{capacity}>\text{ceiling}$ 三段分别映射为 $\text{capacity}/\text{floor}$、1.0 与 $\max(0,1-\log_{10}(\text{capacity}/\text{ceiling}))$；对 `family_prior` 中显式列出的家族（RF、ET、HistGB、GBDT、MLP、KNN、Ridge、ElasticNet 等）优先使用给定先验，其他家族无法定义容量时取 0；`algorithm_bonus` 对部分非树家族施加配置中的负分（如 NB 家族 $-0.25$、LDA/QDA $-0.20$、部分线性/SVM/AdaBoost 家族 $-0.15$）。分类任务的 `family_prior` 与 `algorithm_bonus` 清空；回归任务保留二者。分类的跨家族多样性配额从非树家族集合（`mlp`、`k_nearest_neighbors`、`linear_model`、`ridge`、`elastic_net`、`libsvm_svc`、`liblinear_svc`、`adaboost`、`gaussian_nb`、`bernoulli_nb`、`multinomial_nb`、`lda`、`qda`、`sgd`、`passive_aggressive`、`decision_tree`）中按家族轮转选出 8 条候选，同一来源最多 1 条，并置于队列最前；具体融合权重与配额取值见上表。

### C.2.2 六视图相似度权重与口径

六视图相似度权重向量为：

$$
w=[0.5147,\ 0.5068,\ -0.9821,\ 1.4397,\ 1.9147,\ -0.9397],
$$

依次对应 landmark、信息论、复杂度、模型结构、简单统计、统计分布六个视图。需要特别说明的是：代码显式支持带符号权重，因此复杂度和统计分布视图的权重为负；权重不要求非负或归一化，六项之和约为 $2.4541$，$S_{\text{sim}}$ 也不保证落在 $[0,1]$ 内。该分数仅作为源数据集相对排序依据，并在融合阶段再按候选池做 min-max 归一化。配置中的 `exp_decay_weight: 0.05` 是历史遗留字段，实际 `compute_sim` 使用 `similarity_decay=0.1`，不使用该字段。

### C.2.3 标准实验计划设置

```yaml
second_stage.n_warm: 30
second_stage.n_rounds: 14
second_stage.n_candidates_per_round: 5
second_stage.candidate_window: 10
second_stage.candidate_step: 5
max_iterations: 100
```

## C.3 复现与审计

```bash
cd <PROJECT_ROOT>

# 1) 标准全量实验（30 个数据集 × 随机种子 42/43/44 × 100 iterations）
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/paper_30ds_3seeds_b100_qwen4_v11.yaml \
  --catalog Config/datasets_benchmark_v3.yaml \
  --preset all --include-llm --confirm-llm-cost --workers 30 --llm-workers 30

# 2) 聚合结果
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
  --kind method \
  --experiment paper_30ds_3seeds_b100_qwen4_v11 \
  --catalog Config/datasets_benchmark_v3.yaml --no-figures

# 3) 重建本文全部对比表、配对检验与基线对比图
python experiences/4.Baseline_Comparison_Results/analysis/make_v11_vs_v9_baseline_comparison.py
```

**LLM 候选字段与运行统计。** 每个合法候选携带解析后的 `model / hyperparameters / fingerprint / family / why / source / slot / origin` 字段；其中 `source` 限定为 `history / common / local / explore`，`origin` 区分 `initial / repair`，`slot_directive` 记录模型自报的槽位；规则命中写入 `rule_ids`。全量实验共调用 LLM **1,579 次**、消耗 **19,102,887 tokens**（prompt 17,930,375，completion 1,172,512），**errors=0、empty=0**，表明修复与传输链路稳定。

**审计字段建议**：论文附录至少报告 `n_eval`、`n_unique_configs`、`n_successful`、`selection_rule`、`validation_score`、最终 `config`、`algorithm`、`queue_utilization`、第一阶段 `queued_count / queue_filled / queue_shortfall / candidate_pool_count / n_candidate_datasets / metadata_source / train_only_metadata / excluded_names / excluded_series`、每轮 `source` 分布、`rule_ids`、`active_families`、`terrain` 审计、`llm_usage.jsonl` 汇总与 `done.json` 成功状态。API key 只通过 `ANTHROPIC_AUTH_TOKEN` 等环境变量注入，不写入任何仓库文件、日志或提示词。

## C.4 模型族自适应预处理模块（MFAP）实现细节

### C.4.1 实现流程与数学定义

本方法通过 `method_options.preprocess_variant=mfap`（MFAP 的代码实现名）、`clip_factor=1.5` 启用如下两阶段预处理：

```text
原始 train/val/test
  → 共享预处理：SimpleImputer + OrdinalEncoder（不做 IQR clipping）
  → feature_layout：记录 numeric_feature_count（数值特征在输出数组前段）
  → 进入模型适配阶段 train_model / predict_with_config:
       调用 mfap.apply_mfap_clipping(choice, variant, numeric_feature_count)
       ├─ policy = none（no_clip，或 mfap 下的树族）：
       │     不裁剪，直接进入 preprocess_for_model → 训练
       └─ policy = all / non_tree（default / mfap 下的非树族）：
             在训练数据上拟合 _OutlierClipper(factor=1.5)
             → clip(train)、clip(val/test)（仅数值特征列）
             → preprocess_for_model（标准化/KNN 参数修正等）→ 训练
```

树模型族集合固定为：

```python
TREE_MODEL_FAMILIES = {
    "adaboost", "decision_tree", "extra_trees", "gradient_boosting",
    "random_forest", "xgboost", "lightgbm", "catboost",
    "hist_gradient_boosting",
}
```

clipper 的拟合只使用当前训练数据，验证/测试数据只被同一 clipper 变换，不接触测试标签或统计量，因此无数据泄漏；裁剪仅作用于数值特征列（`feature_layout.numeric_feature_count`），不会改写序数编码后的类别列。在最终 refit 阶段，`preprocess_train_test` 合并 train+val 后仅做共享插补/编码，MFAP 在 train+val 上重新拟合非树族 clipper，树族仍不裁剪，test 只评估一次。`default` 策略在模型适配阶段对所有模型裁剪数值特征列，与历史全局裁剪的语义逐数值等价；`no_clip` 为全不裁剪；`mfap` 即 MFAP（Model-Family-Adaptive Preprocessing）。

### C.4.2 兼容性、边界与离线证据

`preprocess_variant` 默认仍为 `"default"`：语义上保持既有的统一裁剪行为，但裁剪执行位置由全局预处理移到模型适配阶段（输出逐数值等价）；本方法通过方法配置与全量实验 override 显式启用 MFAP（实现名 `mfap`）。因此：

1. 在算法研究中，MFAP 是对**模型族与特征分布交互**的显式建模，而不是对搜索空间或模型族的硬编码偏好；模型族选择仍由搜索与验证指标决定。
2. 表 1 的离线同配置证据显示树族数据集在移除裁剪后收益大，非树族（如 `diabetic-retinopathy` 的 `linear_model`）保留裁剪更优，这正是 MFAP 采用“树族不裁剪、非树族延迟裁剪”而不是 `no_clip` 的原因。
3. 需要强调：表 1 是同一配置下的离线探针，并非完整搜索下的因果消融；全量实验（第 3.2 节、第 3.3 节与第 3.4 节）给出了端到端结果与模型族分布佐证，MFAP 的最终补充实验为 `default / no_clip / mfap` 三臂完整搜索消融，用于把模块贡献从搜索变化中分离出来。

---

# 附录 D：历史知识库数据来源与构建流程

第一阶段检索所依赖的 CASH 历史知识库由六个公开来源与一个自建补充来源构建而成。六个公开来源为 **AutoSklearn**、**Exploring One Million**、**PMLB**、**HPOBench**、**TabRepo** 与 **WhyBenchmark**；自建补充来源为 **RunResult**，用于对知识库中记录数偏少的数据集进行受控随机搜索补全。最终知识库包含 **3,713,199 条配置记录**、**344 个数据集**与 **51 个算法类型标识**，每条记录保存源数据集、算法与完整超参数配置、评价指标及归一化后的性能统计字段。全部离线构建代码位于 `DATA/raw_sources/pipelines/`，最终产物为 `DATA/Storage/cash_kb.db` 与 `DATA/Storage/kb_index.pkl`。各来源的最终入库规模见表 2。

**表 2：CASH 历史知识库的数据来源与最终入库规模**

<table style="min-width: 125px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>数据源</p></th><th colspan="1" rowspan="1"><p>来源类型与内容</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>来源内数据集数</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>最终入库记录数</p></th><th colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>占比</p></th></tr><tr><td colspan="1" rowspan="1"><p>AutoSklearn</p></td><td colspan="1" rowspan="1"><p>Auto-sklearn 相关配置记录</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>13</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>18</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>&lt;0.01%</p></td></tr><tr><td colspan="1" rowspan="1"><p>ExploringOneMillion</p></td><td colspan="1" rowspan="1"><p>Exploring One Million Machine Learning Pipelines 配置记录</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>147</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>1,934</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.05%</p></td></tr><tr><td colspan="1" rowspan="1"><p>PMLB</p></td><td colspan="1" rowspan="1"><p>Penn Machine Learning Benchmarks 配置记录</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>122</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>2,077,179</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>55.94%</p></td></tr><tr><td colspan="1" rowspan="1"><p>HPOBench</p></td><td colspan="1" rowspan="1"><p>HPOBench 多保真 HPO 基准记录</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>29</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>1,403,158</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>37.79%</p></td></tr><tr><td colspan="1" rowspan="1"><p>TabRepo</p></td><td colspan="1" rowspan="1"><p>TabRepo 表格模型评测仓库记录</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>222</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>166,117</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>4.47%</p></td></tr><tr><td colspan="1" rowspan="1"><p>WhyBenchmark</p></td><td colspan="1" rowspan="1"><p>Why do Tree-based Models still Outperform Deep Learning on Tabular Data? 基准记录</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>26</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>52,539</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>1.41%</p></td></tr><tr><td colspan="1" rowspan="1"><p>RunResult</p></td><td colspan="1" rowspan="1"><p>针对记录稀疏数据集的随机搜索均衡补充实验</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>73</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>12,254</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>0.33%</p></td></tr><tr><td colspan="1" rowspan="1"><p>合计</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>344（跨源去重后）</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>3,713,199</p></td><td colspan="1" rowspan="1" data-align="right" align="right" style="text-align: right;"><p>100%</p></td></tr></tbody>
</table>

> 注：来源内数据集数按各来源独立统计，同一数据集可能同时出现在多个来源中；构建时按 `dataset_id` 跨源合并，最终知识库去重后为 344 个数据集。占比按最终入库记录数计算。

知识库的离线构建按以下步骤执行，实际脚本与处理逻辑均可在 `DATA/raw_sources/pipelines/` 中复核。

1. **数据源一致性校验（**`1.VerifyDocumentConsistency.py`**）。** 对六个公开来源的原始 JSON 文件与对应 CSV 文件执行五轮检查：必填字段（`algorithm`、`configuration`、`performance_score`、`metric`、`dataset_id`）是否存在且非空；`(dataset_id, algorithm, configuration)` 的 MD5 是否唯一并剔除重复记录；`dataset_id` 是否包含下划线且末段为整数；对应 CSV 是否存在且非空。校验通过后输出以 `1` 开头的标准化源文件。`1.2.CheckDatasetTaskType.py` 作为辅助审计脚本统计各来源的任务类型与指标覆盖情况。

2. **跨源数据集过滤（**`1.3.FilterRecords.py`**）。** 跨源按 `dataset_id` 聚合后执行两条过滤：（a）剔除同时包含分类与回归记录的数据集，避免任务语义混杂；（b）剔除总配置记录数少于 10 条的数据集。该步骤在六个公开来源上剔除 36 个混合类型或记录不足的数据集；随后与 RunResult 补充源合并进入 `2.1` 统一处理阶段时，共为 387 个数据集、11,133,020 条过滤后记录。过滤后的各源记录分别保存为 `DATA/raw_sources/data/1*_Filtered.json` 与 `9RunResult_Filtered.json`。

3. **基线难度预计算（**`2.0.PrecomputeDatasetScores.py`**）。** 对每个数据集分别在 XGBoost 与 RandomForest 默认配置上评估，以二者平均原始得分作为 `difficulty_score` 的原始值。评估协议与后续 Baselines 对齐：`load_csv_raw_dataset(seed=42, test_size=0.2)` 划分 dev/test，`preprocess_train_test` 仅在 dev 上拟合；每个指标使用对应任务的评估器与模型，不进行降采样或列数裁剪。该步骤不进行归一化，结果保存为 `DATA/raw_sources/data/dataset_raw_scores.json`；实际日志中 379 个数据集获得了可用的原始难度分。

4. **配置记录归一化与质量过滤（**`2.1.ProcessRecordData.py`**）。** 分三阶段执行：

   - **Phase 1：跨源合并与分组归一化。** 将 7 个过滤后源文件按 `dataset_id` 合并，对每个（数据集、指标）分组进行极性对齐与指标分类型的 NPS 归一化：$R^2$ 指标删除负值后截断至 $[0,1]$；`neg_log_loss`、`neg_rmse`、`neg_mse`、`neg_mae` 先按 $Q_1-3\cdot IQR$ 下界剔除异常低值，再做 min-max 映射到 $[0,1]$；accuracy、F1、ROC-AUC 等指标删除负值后截断至 $[0,1]$。随后在同一分组内按 NPS 降序计算 $RankScore=(n-rank+1)/n$，当分组记录数 $n\le 3$ 时乘以 0.8 的置信度折扣。Phase 1 输出 11,090,137 条带 `NormalizedPerformanceScore` 与 `RankScore` 的记录。
   - **Phase 2：难度分注入与配置质量计算。** 按 `(dataset_id, metric)` 注入与配置记录同参考系的 `difficulty_score`，并计算 $config\_quality = NPS - difficulty\_score$（该阶段不做截断，负值保留用于下一步过滤）。
   - **Phase 3：低质量过滤。** 删除 `config_quality` 缺失或 $\le 0$ 的记录（等于或劣于默认基线均不进入知识库）。该阶段共删除 7,291,238 条记录（其中 `config_quality <= 0` 计 6,997,011 条，缺失计 294,227 条），保留 **3,798,899 条**记录。

5. **数据集元特征提取（**`2.5.Extract_Data_FE.py`**）。** 从 `DATA/SourceDatasets` 读取数据集 CSV，执行与知识库一致的清洗：删除全空列、最后一列作为目标变量、数值列均值填补、类别列众数填补并做标签编码、字符串目标做标签编码。随后调用 `MetaFeatureExtractor(enable_implicit=False)` 提取显式元特征；隐式 Dataset2Vec 特征关闭。该步骤为 423 个数据集生成 **168 个显式元特征字段**（含 `task_type`），缓存于 `Meta_Features_Cache_20260629_024012.json`。

6. **元特征归一化（**`2.6.FeatureJsonNormalize.py`**）。** 对 168 个字段逐特征执行三阶段处理：先做对称对数压缩 $\operatorname{sign}(x)\ln(1+|x|)$，在压缩空间按 $Q_1/Q_3$ 计算 Tukey 边界 $[Q_1-1.5\cdot IQR,\ Q_3+1.5\cdot IQR]$，再映射至 $[0,1]$ 并将越界值截断到边界；对 $IQR=0$ 的退化特征采用中位数 $\pm$ 1% 范围作为边界。输出 `Normalization_Stats_iqr.json` 与归一化缓存 `Meta_Features_Norm_Cache_20260629_041033.json`（423 个数据集 × 168 个字段）。

7. **数据均衡补充源生成（**`9_01_data_balancing.py`**、**`9_02_RunResult_exchange.py`**）。** 针对记录数较少的数据集，在共享搜索空间内执行随机搜索试验（`DATA/Storage/rs_balancing/`）；`9_02_RunResult_exchange.py` 仅保留 `status == SUCCESS` 的 trial，并按 `(dataset, configuration)` 聚合。每个数据集只保留一个指标：分类按 `roc_auc > f1 > accuracy` 优先级，回归按 `neg_rmse > r2 > neg_mae` 优先级。该来源导出 82,205 条记录、87 个数据集；经 `2.1` 的质量过滤后保留 12,254 条记录、73 个数据集进入最终知识库。

8. **知识库组装与索引构建（**`3.Build_CASH_KB.py`**）。** 读取 7 个 `*_Processed.json` 文件与归一化元特征缓存，再次过滤 `config_quality <= 0` 或缺失记录，并剔除 core 未实现的 7 个外部模型（`FTTransformer`、`FT Transformer`、`NeuralNetTorch`、`NeuralNetFastAI`、`Resnet`、`SAINT`、`TabPFN`，共 85,700 条，其中 TabRepo 59,697 条、WhyBenchmark 26,003 条）。`Knowledge_ID` 由 `source_name + dataset_name + algorithm + hyperparameters` 计算 MD5 生成；每条记录按统一 Schema 写入 SQLite 的 `kv_store` 表，并同步构建 `kb_index.pkl` 索引快照。最终入库 3,713,199 条记录、344 个数据集、51 个算法类型标识；输入 3,798,899 条记录，剔除 85,700 条外部模型记录，无缺特征或重复入库记录。构建日志显示 96 个 worker、批次 2,000、SQLite 缓冲 50,000 行，总耗时约 936 秒。

**知识库记录 Schema 与索引结构。** 入库记录采用统一 JSON Schema，包含五个顶层字段：`Knowledge_ID`（唯一标识）、`Dataset_Meta_Info`（数据集名 `Name` 与 `Meta_Features.Explicit` 元特征字典）、`Algorithm_Configuration`（原始算法名与超参数字典）、`Performance_Outcomes`（`Original_Metric`、`Performance_Score`、`Original_Score`、`Normalized_Score`、`Rank_Score`、`Difficulty_Score`、`Config_Quality`）以及 `Source`（来源名称）。`kb_index.pkl` 保存四个部分：每个数据集的元特征字典（`dataset_features`）、按数据集组织的记录索引（`records_by_ds`：记录 ID、NPS、RankScore、config_quality 与算法索引）、算法类型列表（`algo_types_list`）与总记录数。检索阶段先用索引完成相似度计算与候选池采样，再仅对进入适配检查的候选记录查询 SQLite，避免全量扫描 23 GB 的 `cash_kb.db`。

> **元特征维度的实际口径：** `2.6.FeatureJsonNormalize.py` 输出的缓存为 168 个字段（含 `task_type`）；`3.Build_CASH_KB.py` 的 `get_meta_features` 在入库时排除 `task_type`，因此 `kb_index.pkl` 的 `dataset_features` 实际每个数据集存储 **167 个显式元特征**；第一阶段相似度计算再从其中按六视图选取 35 个特征。构建脚本中日志文案“使用全量特征 (211 维)”为历史硬编码提示，不代表当前缓存与索引的实际维度。

## D.1 配置质量口径与检索打分字段

在检索阶段，目标数据集及同系列数据集通过留一法排除，队列中的配置均来自历史知识库。知识库记录在构建阶段按 `dataset_id` 跨来源合并，并对每个（数据集、指标）分组计算以下统计量；`difficulty_score` 使用与配置记录完全一致的参考系映射，以避免不同来源与指标之间的量纲差异：

- **NormalizedPerformanceScore（NPS）**：在单一（数据集，指标）分组内按指标类型完成极性对齐、异常值处理与归一化后的性能分，取值主要在 $[0,1]$；NPS 越高表示配置在源数据集上的绝对表现越好。
- **difficulty_score**：使用 XGBoost 与 RandomForest 默认配置在同一数据集、同一指标上评估并取二者平均得到的基线难度分（`2.0` 步骤采用单一 `seed=42`，与后续 Baselines 协议对齐），采用与 NPS 相同的归一化参考系，取值在 $[0,1]$；难度越高表示该数据集的基线表现越差。
- **RankScore**：配置在源数据集同组所有配置中的相对排名分，按 $RankScore=(n-rank+1)/n$ 计算；当分组内配置总数 $n\le 3$ 时乘以 0.8 的置信度折扣。RankScore 用于区分“大家都高分”与“只有该配置一枝独秀”的情形。
- **config_quality（历史性能增益 $G_{hist}$）**：$config\_quality=NPS-difficulty\_score$，定义域约为 $[-1,1]$；正值表示该配置优于该数据集的基线难度水平。知识库构建仅保留 `config_quality > 0` 的记录，并在 `kb_index` 中将该值截断到 $[0,1]$。

候选池阶段按任务使用不同质量字段，并只保留该字段大于 0 的配置：分类使用 `config_quality`，回归使用 `nps`。这一差异直接决定了后续两类任务的候选池抽样与融合排序。

---

# 附录 E：提示词模板与修复契约

## E.1 提示词块与系统约束

提示词的每一段都由代码按固定模板拼接，不经过任何 LLM 生成或改写；文档中为中文说明，实现时以英文渲染。本方法采用 `prompt_variant=v9mem`、`tried_scope=llm` 与 `repair_variant=full`，并在 qwen4-35b-a3b 上关闭 thinking。各块的来源与生成方式如下。

| 块 | 生成方式 |
| --- | --- |
| 搜索空间 `search_space_block` | `ConfigurationSpace` 直接渲染模型、参数、定义域、默认值、激活条件与禁止组合 |
| 数据集概况 `dataset_profile` | 由统计函数计算规模、特征、缺失率与类别占比；领域描述从离线元数据表读取；两者填入固定句式 |
| 历史 `history_block` | 按选择指标排序取最好的 10 条，再按时间顺序附最近 10 条 |
| 已评估配置记忆 `tried_block` | llm-only 紧凑记忆：列出此前所有由 LLM 生成（含 LLM 修复）的配置，每行写 trial、family 与数值 5 位有效数字的 JSON 参数，用于避免温度 0 下的重复提议；队列配置不进入此块，避免稀释提示词 |
| 族统计 `family_block` | 每个已评估族一行：已评估数、成功数、最好与中位指标、最近 3 条，按收缩后的可信度排序 |
| 共性知识 `rules_block`（common knowledge） | 任务/竞争族/当前区间筛选后的子集（默认 ≤18 条），附 `[local]/[reverse]/[spans]` 标记与逐规则任务证据 |
| 个性知识 `terrain_block`（local knowledge） | 竞争力分槽 + best-coverable 参考点 + 一参数一档契约 + 相似度加权，附有效数据集数与扫描密度说明 |
| 输出示例 `output_example` | 固定常量 |

System 提示词规定四件事：**证据优先级**（本数据集历史 &gt; 个性 &gt; 共性，冲突以历史为准；规则带“本任务冲突”标注时按历史处理；地形写“暂无可用方向”时不得编造方向）；**选择策略**（多数条目围绕当前最优族做有依据的局部改动，少数用于换族或探索；5 条彼此不重复，也不与历史重复）；**参考点与可靠性**（参考点可能是全历史最优、最佳可覆盖或一参数一档邻居，提示词会写明属于哪一种；规则 support 是数据集数，地形 records 是扫描密度，跨数据集可靠度看 datasets/effective_datasets）；**硬约束**（只用搜索空间列出的模型、参数与取值，参数名不带模型前缀，只给激活参数，省略取默认值）。

User 提示词由一段任务说明加七节编号内容组成：任务与条数要求 → ①搜索空间 → ②训练集概况 → ③已评估配置（最好 10 条 + 最近 10 条 + `tried_block`）→ ④各族已评估情况 → ⑤共性知识 → ⑥个性知识 → ⑦输出要求。其中条数要求被写成显式配比：“5 条中至少 3 条用于改进历史表现最好的族，最多 2 条用于尝试其他族；不要为了覆盖族数而牺牲质量。”关键系统约束节选如下（完整模板与每轮实际提示词落盘于各 run 的 `prompts/` 目录）：

```text
You are an AutoML assistant for tabular data. Your goal is to find the configuration with the lowest validation loss within a limited budget, not to list common models.

[Evidence priority]
This dataset's history > local knowledge > common knowledge. If any knowledge conflicts with history, follow history.
Local knowledge comes from similar datasets and is valid only for parameters that appear in the blocks; when the terrain says "no usable direction", do not invent a direction from it.
Common knowledge is the average direction across datasets. Use it only to judge the direction of a move when historical evidence is insufficient; do not use it to override history.

[Selection policy]
1. Look at history first: the currently best family is usually worth further investment. Most proposals should make evidence-based local changes around the family of the current best configuration; only a minority should switch families or explore uncovered regions. Do not sacrifice quality to cover more families.
2. The terrain reports the effect of changing exactly one parameter by one bucket; it is not the effect of changing two parameters at once. If a terrain line says a move spans more than one bucket, it is a coarse direction, not a one-step move. When a terrain conclusion recommends trying a pair, follow it.
3. The terrain reference point is the best evaluated configuration of that family in the whole history if the terrain nodes cover it; otherwise the best coverable configuration; otherwise a measured one-parameter, one-bucket neighbour. The block states which case applies. If the reference is not the global best, follow the global best when they conflict.
4. Reliability: rule support is the number of datasets; terrain "records" are scan density, not the number of datasets. Read "datasets / effective datasets" for cross-dataset reliability, not raw record counts.
5. The 5 proposals in one round must be distinct from each other and from all previously evaluated configurations.

[Hard constraints]
Use only the models, parameters, and values listed in the search space; do not prefix parameter names with the model name; only include active parameters; omitted parameters take their default values; do not write switches ending in `_mode`. Any out-of-range item will be discarded entirely.
```

## E.2 修复契约（`repair_variant=full`）

当任一候选校验失败时，本方法执行：

1. **重新发送完整原 user prompt**，并附加“以下条目无法执行”的问题清单；
2. 允许修复响应重复本轮已经接受的配置，代码在修复后按指纹过滤，只保留新增合法配置；
3. 修复仍不足 `expected=5` 时，以随机合法配置补位（`random_fill=true`），并把补位条数、`action` 与来源写入日志；
4. LLM 调用本身失败（空响应、超时、鉴权错误）时，设置 `on_llm_failure=abort`、`require_llm=true`，该 run 显式中止而不静默退化为随机搜索，以便失败可被看见并可重跑。

全量实验使用 `max_tokens=8192`；qwen4-35b-a3b 关闭 thinking（通过请求体 `chat_template_kwargs.enable_thinking=false`），`temperature=0.0`。低温度降低了生成多样性，因此 llm-only 完整记忆块是必要的防重复机制；实验中的 seed 维度主要通过数据划分体现，而不是依赖 LLM 温度采样。