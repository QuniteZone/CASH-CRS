> 目的：构建从CASH知识库中推荐优异配置的优质CRS推荐方法，作为后续CASH问题求解的基础。

#### 一、实验背景与目的

##### 1. 研究背景

在自动化机器学习（AutoML）领域，CASH（Combined Algorithm Selection and Hyperparameter Optimization）问题旨在自动为给定数据集选择最优算法及超参数配置。目前高效求解CASH高度依赖于领域先验知识的有效引导\[6\~11]。传统基于启发式规则或暴力搜索的方法缺乏对任务语义的深度理解，易陷入局部最优并导致大量无效计算；而贝叶斯优化、进化算法等方法虽能进行序贯搜索，但仍需要大量评估迭代，计算成本高昂。

为此，研究者提出基于元学习的知识驱动方法来求解CASH问题，其核心思想是利用历史任务经验指导新任务的算法选择。整体策略分为两个阶段：第一阶段，构建CASH知识库\[知识库来源：1\~6]，根据目标输入数据集，从知识库中推荐一批性能优异的算法配置作为初始候选；第二阶段，针对初始候选配置，设计基于LLM的方法进行性能优化，最终实现CASH问题的高质量求解。

针对如何构建知识库并从知识库中推荐出优秀算法配置（目前基于元学习求解CASH的主流方法），现有做法的核心困境在于：跨数据集算法配置迁移的可靠性难以保证。

基于元学习的知识驱动方法需要将历史数据集上的优质配置跨越迁移到目标数据集上。这一"跨数据集"迁移的有效性取决于两个基本环节：一是如何判断源与目标之间存在可迁移的相似性（前提环节），二是如何衡量迁移后配置在新数据集上的性能优劣（评价环节）。这两个环节各自面临固有困难。

其一<span style="color: rgb(216,57,49); background-color: inherit">，在前提环节，核心难点在于如何构建合适的元特征</span>，使得元特征空间中的相似性能够有效反映数据集间算法性能的相近程度。现有元特征（如统计特征、信息论特征等）多从数据本身的可计算属性出发，其设计初衷并非用于刻画数据集在算法配置适应性上的关联。因此，依赖这些元特征计算出的相似度与算法实际性能表现之间往往存在偏差——两个数据集在元特征空间上相似，并不意味着它们对同一配置的适应性相近。这种"跨"数据集带来的特征-性能不匹配，使得"因相似而迁移"的逻辑基础本身并不稳固。

其二，<span style="color: rgb(216,57,49); background-color: inherit">在评价环节，存在跨</span> <span style="color: rgb(216,57,49); background-color: inherit">数据集</span> <span style="color: rgb(216,57,49); background-color: inherit">的&quot;</span> <span style="color: rgb(216,57,49); background-color: inherit">环境</span> <span style="color: rgb(216,57,49); background-color: inherit">异构&quot;</span>。知识库中的性能数据来源于不同的论文与实验环境，硬件配置、软件版本、评估设置等方面的差异使不同来源的性能得分缺乏统一的比较基准。这种"跨"环境带来的评价标准差异，使迁移效果的衡量缺乏可靠尺度。

上述两方面困难相互交织，导致单纯依赖特征相似度的配置迁移策略难以提供稳定的推荐性能。

针对上述问题，我们拟提出CASH-CRS（CASH-Comprehensive Recommendation Score）评估体系，通过融合元特征相似度（$$S\_{sim}$$）和历史性能增益（$$G\_{hist}$$）两个维度的信息，综合评估配置在异数据集间的迁移潜力。其中元特征相似度（$$S\_{sim}$$）用于衡量目标数据集与历史数据集在元特征空间上的接近程度，历史性能增益（$$G\_{hist}$$）用于衡量算法配置相对于该数据集上基线性能的提升幅度。

目前CASH-CRS推荐策略初步设计为两个步骤：先检索，再排序。首先从知识库中，基于元特征相似度（$$S\_{sim}$$）检索出与目标数据集最相似的top-k个数据集；然后对这top-k个数据集上的算法配置，计算其历史性能增益（$$G\_{hist}$$），综合排序后推荐出性能优异的算法配置记录。详细CASH-CRS方法见第x部分。

##### 2. 实验目的

本实验的核心目的是<u>：通过统一的实验对比，验证CASH-CRS评估体系在跨</u> <u>数据集</u> <u>算法</u> <u>配置迁移中的有效性</u>，并基于实验结果分析其不足、明确后续进一步优化方向。围绕这一目标，实验从以下几个方面展开。

首先，验证CASH-CRS两阶段推荐策略的整体有效性。目前CASH-CRS采用"先检索、再排序"的推荐流程：先通过元特征相似度（$$S_{sim}$$）从知识库中召回与目标数据集最相似的top-k个历史数据集，再基于历史性能增益（$$G_{hist}$$）对这些数据集上的算法配置进行排序，最终推荐出性能优异的配置。本实验将评估该两阶段策略相较于传统单阶段加权求和方法的改进效果，以及在统一的实验环境中，CRS推荐配置的实际性能是否优于各基线模型（如XGBoost、RandomForest等单算法默认配置）。

其次，分别考察两个维度的贡献。元特征相似度（$$S_{sim}$$）决定了召回数据集与目标数据集的匹配程度，是后续排序的基础；历史性能增益（$$G_{hist}$$）决定了在已召回数据集中如何筛选出真正优质的配置。实验将分析两个维度各自对最终推荐性能的影响，明确在当前元特征体系下，$$S_{sim}$$的检索精度是否足以支撑有效的跨数据集迁移，以及$$G_{hist}$$能否在检索结果中进一步区分配置的优劣。

最后，通过实验对比识别当前方案的不足。目前知识库共涵盖423个数据集，拟采用分层抽样的方式从中选取100个数据集构建测试基准，覆盖不同任务类型与数据规模。将CASH-CRS推荐的配置在该基准上统一运行，获取真实性能得分，并与多种基线方法进行对比，分析推荐结果在不同类型数据集上的表现差异，为后续优化提供依据。

【参考文献】
\[1] Exploring One Million Machine Learning Pipelines: A Benchmarking Study（2025，AutoML Conference）
\[2] PMLB：a large benchmark suite for machine learning evaluation and comparison（SCIEQ3，2017，BioData Mining）
\[3] HPOBench：A Collection of Reproducible Multi-Fidelity Benchmark Problems for HPO（NeurIPS 2021）
\[4] TabRepo: A Large Scale Repository of Tabular Model Evaluations and its AutoML Applications (AutoML Conf 2024）
\[5] Why do Tree-based Models still Outperform Deep Learning on Tabular Data? (NeurIPS 2022)
\[6] Auto-sklearn: Efficient and Robust Automated Machine Learning (NeurIPS 2015)
\[7] Meta-Learning from Learning Curves for Budget-Limited Algorithm Selection (SCIE Q3，2024，Pattern Recognition Letters)
\[8] Dataset2Vec: Learning Dataset Meta-Features (SCIEQ3, 2021，Data Mining and Knowledge Discovery)
\[9] PIPES: A Meta-dataset of Machine Learning Pipelines（2025，arxiv，投稿IJCNN）
\[10] 王春楠. 知识驱动的自动化机器学习关键技术研究\[D]. 哈尔滨工业大学, 2023
\[11] 何佳利. 基于知识库的自动机器学习性能优化研究\[D]. 河南科技大学, 2024

#### 二、实验方案构建

实验方案围绕验证CASH-CRS有效性这一目标展开，整体分为四个部分。首先进行前置准备工作，包括知识库构建与质量优化，以及元特征体系的梳理与改进；在此基础上，详细阐述CASH-CRS两阶段推荐方法的具体流程与关键参数；随后介绍用于对比的基线方法；最后给出评估指标的定义与计算方式。

##### 1. 前置准备

**1.1 知识库构建与质量优化**

知识库是CASH-CRS检索的数据基础。原始知识库来源于多个学术论文数据集（如TabRepo、PMLB、HPOBench等）\[1\~6]，经统一处理后存储为结构化记录，每条记录包含数据集元特征、算法类型、超参数配置以及对应的性能得分。**<u><span style="color: rgb(216,57,49); background-color: inherit">以下是一条典型的知识库记录结构</span></u>**：

```json
{
  "dataset_id": "Airlines_DepDelay_10M_42728",
  "algorithm": "CatBoost",
  "meta_features":{0,0,0,0,....},
  "Source":hpobench,
  "configuration": {"depth": 5, "learning_rate": 0.015, "l2_leaf_reg": 4.57.....},
  "performance_score": -28.65,
  "metric": "f1",
  "NormalizedPerformanceScore": 0.720,
  "RankScore": 0.256,
  "difficulty_score": 0.506,
  "config_quality": 0.214
}
```

其中各核心字段的定义及计算方式如下：

* **$$NormalizedPerformanceScore$$<u><span style="color: rgb(216,57,49); background-color: inherit">（</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">规范化</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">性能得分，取值 </span></u>$$[0,1]$$<u><span style="color: rgb(216,57,49); background-color: inherit">）</span></u>**：对同一（数据源，数据集，指标）分组内的所有配置记录，按指标类型采用差异化的归一化策略：

  * R² 指标：经极性对齐（若为 lower-better 则取负）后，删除 $$R^2 < 0$$ 的无效记录，保留记录的对齐值直接作为 NPS（即原值保持）。【考虑原因，主要是需要构建高质量的知识库，所以对于R²小于0的没有太大借鉴价值】

  * neg\_log\_loss / neg\_rmse 指标：经极性对齐后，先通过 IQR 下界（$$Q_1 - 3 \times IQR$$）过滤异常低值，再在有效取值范围内进行 Min-Max 归一化至 $$[0,1]$$。

  * 其他指标（accuracy、f1 等）：经极性对齐后，删除负值记录，保留记录的原值直接作为 NPS（与 R² 处理逻辑一致）。
    上述归一化均在单一（数据源，数据集）分组内独立进行，不同数据源间的得分因评估环境差异仍不可直接跨源比较。

* **$$difficulty\_score$$<u><span style="color: rgb(216,57,49); background-color: inherit">（</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">数据集</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">难度得分，取值 </span></u>$$[0,1]$$<u><span style="color: rgb(216,57,49); background-color: inherit">）</span></u>**：利用 XGBoost 和 RandomForest 两种算法的默认配置，各在目标数据集上运行 3 次（共 6 次评估），取原始得分的平均值，再应用与 $$NormalizedPerformanceScore$$ **完全相同的归一化逻辑**（按指标类型分治）将其映射至 $$[0,1]$$。该得分反映数据集的固有难度——难度越高，默认基线模型在该数据集上的表现越差。

* **$$RankScore$$<span style="color: rgb(216,57,49); background-color: inherit">（组内排名得分，取值 </span>$$[0,1]$$<span style="color: rgb(216,57,49); background-color: inherit">）</span>**：在同一（数据源，数据集）分组内，将所有配置按 $$NormalizedPerformanceScore$$ 降序排列，计算 $$RankScore = (n - rank + 1) / n$$；若分组内配置总数 $$n \leq 3$$，则乘以系数 $$0.8$$ 以降低小样本组的排名置信度。

* **$$config\_quality$$<span style="color: rgb(216,57,49); background-color: inherit">（配置质量得分，即前文所述的历史性能增益 </span>$$G_{hist}$$<span style="color: rgb(216,57,49); background-color: inherit">，取值约 </span>$$[-1,1]$$<span style="color: rgb(216,57,49); background-color: inherit">）</span>**：$$config\_quality = NormalizedPerformanceScore - difficulty\_score$$。该指标衡量配置相对于该数据集基线水平的提升程度——正值表示优于平均，负值表示劣于平均。

在知识库构建过程中，需要对知识库进行质量优化。原始数据中包含大量劣于默认模型的配置记录——这些配置在该数据集上的表现甚至不如scikit-learn默认参数，作为参考配置的价值有限，为了后续能够更好推荐高质量配置，因此，在构建知识库时，对每条记录计算历史性能增益（$$config\_quality =$$ NormalizedPerformanceScore $$-$$ difficulty\_score，即 $$G_{hist}$$），仅保留 $$config\_quality > 0$$ 的配置记录，即剔除那些性能增益为负的劣质配置。经此过滤，知识库从约1000万条压缩至约326万条，覆盖303个数据集、49种算法类型。

**1.2 元特征体系**

元特征是衡量数据集间相似度的基础。现有元特征体系包含211维显式元特征，涵盖统计特征、信息论特征、模型结构特征、数据复杂度特征等多个维度。这些元特征从数据的不同可计算属性出发，共同构成数据集在元特征空间中的表示。

值得注意的是，**<u><span style="color: rgb(216,57,49); background-color: inherit">当前元特征的构成仍以通用统计量为主，其设计初衷并非专门服务于跨</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">数据集</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">配置迁移任务。后续优化的核心方向是构建能直接</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">编码</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">&quot;数据集-</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">算法</span></u> <u><span style="color: rgb(216,57,49); background-color: inherit">适应性关系&quot;的元特征</span></u>**——即元特征应能反映不同算法在该数据集上的相对表现差异，而不仅仅是数据本身的统计分布属性。例如，将各算法默认配置在该数据集上的性能得分作为元特征视图，即可直接编码数据集对不同算法的偏好模式，这比通用统计量更贴近迁移任务的本质需求。
为进一步提升元特征对数据集间算法性能相似性的刻画能力，本实验拟借鉴多视图特征融合的思路\[20]，将211维元特征按属性类别拆分为若干独立视图，每个视图单独计算相似度后再加权融合。通过这种方式，即使某个视图在特定场景下失效（例如统计特征视图对分布偏移不敏感），其他视图仍可能捕捉到数据集间的结构相似性，从而提高跨数据集迁移的鲁棒性。

**<u><span style="color: rgb(216,57,49); background-color: inherit">元特征多视图参考做法【文档中启发部分包含我对Booster方法对CRS的一些思考】</span></u>**：[ Booster：This is Going to Sound Crazy, But What If We Used Large Language Models to Boost Automatic Database Tuning Algorithms By Leveraging Prior History? We Will Find Better Configurations More Quickly Than Retraining From Scratch!](https://uniplore.feishu.cn/wiki/AL1jwDiKuioqJjkcd3fcSS6Xnrd)

```plaintext
  目标数据集元特征（211维）
    ↓ 拆分为独立视图
  统计视图(65维) → 相似度 s₁
  信息论视图(21维) → 相似度 s₂  
  复杂度视图(15维) → 相似度 s₃
  树结构视图(20维) → 相似度 s₄
  算法响应视图(5维) → 相似度 s₅
  .......
    ↓ 加权融合
  s_total = w₁s₁ + w₂s₂ + w₃s₃ + w₄s₄ + w₅s₅
```

##### 2. CASH-CRS推荐方法

CASH-CRS采用"先检索、再排序"的两阶段推荐策略，整体流程如下：

$$目标数据集 \xrightarrow{S_{sim}检索} 相似数据集集合 \xrightarrow{G_{hist}排序} 推荐配置列表$$

**第一阶段：基于多视图元特征的相似度检索**

在第一阶段中，核心任务是从知识库中检索出与目标数据集最相似的历史数据集。但这里的"相似"并非指数据统计分布上的接近，而是&#x6307;**<span style="color: rgb(216,57,49); background-color: inherit">对</span> <span style="color: rgb(216,57,49); background-color: inherit">算法</span> <span style="color: rgb(216,57,49); background-color: inherit">配置的适应性相近</span>**——即与目标数据集在元特征空间上相似的源数据集，其上的优质配置有较大概率也能在目标数据集上表现良好。然而，如何在元特征空间中构建出能够有效反映这种"算法适应性相似度"而非仅仅"统计分布相似度"的度量方式，正是本方法面临的核心难点。

为了进一步实现这一目标，借鉴多视图特征融合的思路\[20]，将211维元特征按属性类别拆分为若干独立视图（View），每个视图单独计算相似度后再加权融合。具体而言，将元特征划分为以下五个视图：

* **统计视图**（约65维）：包括均值、方差、偏度、峰度等基本统计量，捕捉数据的中心趋势与分布形态。

* **信息论视图**（约40维）：包括熵、互信息、条件熵等特征，刻画数据的复杂度与不确定性。

* **模型结构视图**（约35维）：包括基于简单模型（如决策树桩）的拟合特性特征，反映数据的可分性程度。

* **数据复杂度视图**（约20维）：包括Fisher判别比、重叠度量等特征，衡量数据在分类/回归中的难易程度。

* **算法响应视图**（约5维）：即各默认算法（RandomForest、XGBoost、SVM、LogisticRegression、MLP）在该数据集上的性能得分，直接编码数据集的"算法偏好信号"。

* xxxxxx

对于目标数据集 $$T$$ 和知识库中的任一历史数据集 $$D_i$$，分别计算每个视图下的相似度。以欧氏距离计算各视图的相似度分量：

$$S_v(T, D_i) = \exp\left(-\frac{Dist_v(T, D_i)}{0.1 \cdot D_{max}^v}\right)$$

其中 $$Dist_v$$ 为在第 $$v$$ 个视图的共有特征上计算的欧氏距离，$$D_{max}^v$$ 为该视图下所有距离的最大值。然后将各视图相似度加权融合为综合相似度：

$$S_{sim}(T, D_i) = \sum_{v=1}^{5} w_v \cdot S_v(T, D_i)$$

其中 $$w_v$$ 为各视图的融合权重，满足 $$\sum w_v = 1$$。算法响应视图作为"算法偏好信号"的直接编码，赋予较高权重，其余视图权重通过实验调整。最后按照 $$S_{sim}$$ 降序排列，选取最相似的前 $$K_{sim}$$ 个数据集作为候选数据集池（实验中拟取 $$K_{sim}=30$$）。

**第二阶段：配置级质量排序**

对第一阶段检索出的 $$K_{sim}$$ 个数据集，收集其上的所有算法配置记录，以历史性能增益 $$G_{hist}$$ 为主排序键进行降序排列。$$G_{hist}$$ 的计算方式为：

$$G_{hist} = \text{NormalizedPerformanceScore} - \text{difficulty\_score}$$

其中NormalizedPerformanceScore为该配置在该数据集上的规范化性能得分，difficulty\_score为该数据集的难度得分（基于该数据集上所有配置的平均表现计算）。$$G_{hist} > 0$$ 表示该配置在该数据集上优于平均水平，用于跨数据集评估算法配置质量情况，其值越大表示相对于基线性能的提升越多。

排序完成后，施加同源约束：同一个源数据集最多贡献 $$N_{push}$$ 个配置（实验中拟取 $$N_{push}=2$$），避免推荐列表被某个数据集的配置过度占据。最终取排序靠前的 $$K_{config}$$ 个配置作为推荐结果（实验中拟取 $$K_{config}=25$$）。

注意：为了保证测试的客观性，在CASH-CRS测试过程中，均采用留一法评估。即在对测试数据集 $$T$$ 进行检索时，采用留一法：将 $$T$$ 及其同系列数据集的所有配置记录临时从知识库中排除，仅使用其他数据集作为检索来源。这模拟了真实场景——新数据集不会出现在知识库中，避免了因 $$S_{sim}(T, T)=1.0$$ 导致的数据泄露问题。

##### 3. 对比基线

为评估CASH-CRS的推荐效果，设置以下基线方法作为对比参照：

* **单算法默认配置**：使用scikit-learn中各算法的默认超参数。选取RandomForest、XGBoost、SVM、LogisticRegression、MLP五种算法，作为基本的性能参照点。

* **随机采样**：从知识库中随机抽取若干配置（排除测试集自身），用于衡量在没有检索机制辅助下的平均配置性能水平。

运行过程中，不同任务类型使用不同的性能指标进行评价：

* 分类任务：使用F1分数作为评价指标。（准确率（Accuracy）、ROC-AUC 为备选）

* 回归任务：使用MRAE（Mean Relative Absolute Error）作为评价指标。（R²分数为备选）

为保证各配置得分的可比性，选择的F1\MRAE指标取值范围均为0-1。

##### 4. 评估指标

本实验从推荐质量和推荐上限两个维度评估CASH-CRS的性能表现。

**平均实际性能**（AvgRealPerf@K）：衡量推荐列表的整体质量。对每个测试数据集，取其推荐列表前 $$K$$ 个配置在该数据集上实际运行得分的均值，再对所有测试数据集求算术平均，得到 AvgRealPerf@K。

$$AvgRealPerf@K = \frac{1}{|T|} \sum_{D_i \in T} \frac{1}{K} \sum_{c \in TopK_{i}} norm\_score(c, D_i)$$

其中 $$T$$ 为测试集集合，$$K$$ 为推荐列表长度，$$TopK_i$$ 为在数据集 $$D_i$$ 上推荐的前K个配置，$$norm\_score(c, D_i)$$ 为配置 $$c$$ 在 $$D_i$$ 上的归一化实际性能得分。该指标反映推荐配置整体的平均表现水平。

**最佳实际性能**（BestRealPerf@K）：衡量推荐列表的质量上限。对每个测试数据集，取其推荐列表前 $$K$$ 个配置中在该数据集上的最高实际运行得分，再对所有测试数据集求算术平均，得到 BestRealPerf@K。

$$BestRealPerf@K = \frac{1}{|T|} \sum_{D_i \in T} \max_{c \in TopK_{i}} norm\_score(c, D_i)$$

该指标反映推荐列表中最好那条配置的实际表现，考量CRS能否将真正优秀的配置推荐到靠前位置。

主优化目标设定为 $$K=5$$ 下的 AvgRealPerf@5，同时考察 $$K=1, 3, 5, 10$$ 多个档位。

**归一化折损累计收益**（nDCG@K）：与 AvgRealPerf@K 的均值计算不同，nDCG@K 按位置对推荐得分进行折损处理——排名靠前的配置赋予更高权重，排名靠后的配置权重依次衰减，从而更合理地反映推荐列表中配置的排序质量。其计算方式为：

$$nDCG@K = \frac{1}{|T|} \sum_{D_i \in T} \frac{DCG_i@K}{IDCG_i@K}, \quad DCG_i@K = \sum_{c \in TopK_i} \frac{2^{norm\_score(c, D_i)} - 1}{\log_2(rank_c + 1)}$$

其中 $$IDCG_i@K$$ 为理想排序下的最大 DCG 值。该指标能够区分"推荐列表整体尚可但排序混乱"和"推荐列表排序合理且靠前配置优质"两种情形，弥补 AvgRealPerf 对排序信息不敏感的不足。

【参考文献】
\[20] Zhang, William et al. “This is Going to Sound Crazy, But What If We Used Large Language Models to Boost Automatic Database Tuning Algorithms By Leveraging Prior History? We Will Find Better Configurations More Quickly Than Retraining From Scratch!” Proceedings of the ACM on Management of Data 4 (2025): 1 - 29.



#### 三、后续工作

基于前述实验结论与问题分析，后续工作分为两条主线同步推进：一是继续优化CASH-CRS推荐方法本身，解决元特征表征能力不足和相关性评估方法错误等核心问题；二是扩展CASH知识库的数据来源，引入网络竞赛真实数据以弥补学术基准数据在场景多样性和配置质量上的局限。两者相辅相成——优化后的推荐方法需要更优质的知识库作为支撑，而扩充后的知识库也为推荐方法的改进提供了更丰富的训练与验证数据。

##### 1. CASH-CRS推荐方法优化

###### 1.1 优化元特征体系

后续优化围绕以下方向展开：

**（一）重构多视图元特征融合框架。** 借鉴多视图特征融合思路，将211维元特征拆分为统计视图、信息论视图、模型结构视图、数据复杂度视图和算法响应视图五个独立视图，各视图独立计算相似度后再加权融合。其中算法响应视图（各默认算法在数据集上的性能得分）可直接编码数据集的"算法偏好信号"，应赋予较高权重。

**（二）重构设计元特征。** 目前元特征的构成以通用统计量为主，其设计初衷并非服务于跨数据集配置迁移任务，导致元特征空间中数据集间的"相似度"与算法实际性能表现之间存在系统性偏差。需要思考，如何设计/找到一种具有可解释性、且能够捕捉到不同数据集对不同算法的偏好模式的元特征。（设计元特征时需要同步解决特征冗余与维度浪费等问题）【但目前还没有太好的思路】

**（三）重构数据处理流程。** 目前从知识库构建到最终利用CASH-CRS推荐配置，相关过程中代码实现存在一些小bug，需要优化排查一下。



###### 1.2 修正相关性评估方法

实验分析发现，当前CRS有效性评估存在方法论层面的根本问题：当前做法：correlation( sim(目标数据集, 源数据集), CRS推荐配置在目标集上的绝对性能得分 )。该方法的隐含假设是"sim越高→推荐越好→绝对性能得分越高"，但在跨数据集场景下不成立——绝对性能得分受数据集难度影响过大，一个复杂数据集上即便CRS推荐结果很好，其绝对得分也可能很低。

后续将纠正为以下评估方式：correlation( sim(目标数据集, 源数据集), 实际迁移效果=CRS推荐配置得分-目标数据集基线得分 )，通过减去目标数据集基线得分，排除数据集难度对评估的干扰，直接度量"CRS带来的性能改善量"与"数据集间相似度"之间的关系——这才是sim值应预测的目标。该修正将应用于后续所有实验的评估流程中，确保优化方向的判断依据可靠。



##### 2. 扩充CASH知识库数据来源

当前知识库数据主要来自学术基准（Auto-sklearn、PMLB、TabRepo、HPOBench、WhyBenchmark等），存在任务分布不均衡（分类任务占比超90%）、场景偏理想化、缺乏真实竞赛"解法路径"等局限。为此，计划从网络竞赛平台采集真实CASH相关数据，与现有学术基准形成互补。

**目标平台**：

| 平台                             | 数据类型                         | 核心价值                |
| ------------------------------ | ---------------------------- | ------------------- |
| Kaggle                         | 竞赛元数据、Notebook方案、Leaderboard | 全球最大竞赛平台，方案质量高、场景丰富 |
| OpenML                         | 竞赛任务运行记录                     | 结构化好，介于学术基准与真实竞赛之间  |
| DrivenData / Tianchi / AIcrowd | 优胜方案、竞赛结果                    | 补充特定领域（公益、国内工业场景）数据 |

**技术路线**：初步构建配套的数据采集流程，覆盖四大平台的数据获取工具。核心流程包括：通过平台API批量获取竞赛列表与Notebook资源；利用AST静态分析从Notebook代码中提取算法类型、超参数配置与性能指标；对非结构化讨论文&#x672C;**<span style="color: rgb(216,57,49); background-color: inherit">采用LLM辅助抽取核心策略与</span> <span style="color: rgb(216,57,49); background-color: inherit">调参</span> <span style="color: rgb(216,57,49); background-color: inherit">经验</span>**；最终将异构数据统一映射至CASH知识库Schema存储。

**整体实施分为四个阶段**：Phase 1 数据采集基础设施搭建（Kaggle API集成、批量下载管道）→ Phase 2 信息抽取引擎开发（AST解析、参数提取、LLM辅助抽取）→ Phase 3 数据处理与整合（清洗标准化、Schema映射、质量评估）→ Phase 4 知识库融合验证（与现有学术基准统一索引、A/B测试验证推荐效果提升）。

竞赛数据的核心价值不在于数量大（预期约28,000条高质量记录），而在于方案质量高、场景真实、包含学术界难以获得的"高阶调参知识"。这些数据将在知识库中扮演"标杆"与"补充"角色，与学术基准数据形成互补。

