> 计划快速构建CASH知识库，来验证知识驱动CASH问题求解的有效性。
>
> * **<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">阅读相关论文，寻找CASH问题知识库存储形式</span>**
>
> * 初步构建一个小型特定领域知识库，供初步验证使用
>
> * 初步验证知识驱动CASH问题求解有效性
>
>
>
> 后续可以考虑一下把自动特征工程所需要知识库一并进行构建了。

### 1. 初步拟定的技术路线（**知识驱动的CASH问题智能化求解与优化研究**）

本研究拟利用大语言模型（LLM）内置的机器学习先验知识，结合知识边界识别和选择性检索增强生成（RAG）机制，构建智能化CASH问题求解方法。传统CASH方法面临搜索效率低下和求解质量不高的挑战，而LLM的引入可利用其推理能力和知识表示来指导算法选择与超参数优化。然而，LLM在CASH领域的知识边界可能导致信息缺失或幻觉问题。为此，我们首先构建专用数据集，使用不确定性估计和置信度校准等指标量化LLM的知识边界（不涉及微调），以识别边界内外查询。然后，基于往年竞赛实践经验和论文性能数据构建知识库，实现选择性RAG：若查询超出边界，则检索知识库补充知识；否则，直接利用LLM内部知识。这种机制能避免冗余检索，提升效率和准确性。具体实现遵循分层优化策略，主要步骤如下。

**（1）知识边界探索基准：** 构建关于CASH问题领域的问答基准，初步拟采用<span style="color: rgb(36,91,219); background-color: inherit">不确定性估计（如基于</span> <span style="color: rgb(36,91,219); background-color: inherit">token</span> <span style="color: rgb(36,91,219); background-color: inherit">概率的</span> <span style="color: rgb(36,91,219); background-color: inherit">信息熵</span> <span style="color: rgb(36,91,219); background-color: inherit">计算）和</span> <span style="color: rgb(36,91,219); background-color: inherit">置信度</span> <span style="color: rgb(36,91,219); background-color: inherit">校验指标（如提示集成自评概率）</span>来量化LLM的知识边界。这一基准用于识别查询是否超出LLM的知识范围，从而决定是否激活RAG机制。
**（2）边界判别模型构建**：<span style="color: rgb(36,91,219); background-color: inherit">训练一个知识边界的判别模型，来实现持久化实时化的CASH领域的知识边界判别模型</span>。初步准备把边界测试基准、测试知识边界情况和边界判别情况构建训练数据集，最后用以训练判别模型。

**（3）知识库构建：** 收集超参数优化和CASH相关<span style="color: rgb(36,91,219); background-color: inherit">研究论文</span>中的实验结果，这些结果对比了算法在优秀超参数配置下于不同任务实例的性能，提供宝贵的指导信息以减少搜索空间。同时，<span style="color: rgb(36,91,219); background-color: inherit">整合近两年内100+次竞赛实践经验和网络真实</span> <span style="color: rgb(36,91,219); background-color: inherit">ML</span> <span style="color: rgb(36,91,219); background-color: inherit">管道数据</span>，构建知识库。该知识库包含算法-超参数配置-性能指标的映射关系，通过知识驱动方式快速了解算法在各种场景下的性能特点，为后续算法选择粗筛提供选择依据。

**（4）算法搜索空间粗筛：** <span style="color: rgb(36,91,219); background-color: inherit">基于知识边界查询结果和构建的知识库，对模型+参数配置进行粗筛，实现搜索空间的</span> <span style="color: rgb(36,91,219); background-color: inherit">剪枝</span> <span style="color: rgb(36,91,219); background-color: inherit">压缩</span>。通过选择性RAG，若查询超出LLM边界，则检索知识库补充碎片化性能信息，并整合为一致的映射关系（如拟合数据集特征与最佳算法的对应）。这一步骤确保在压缩搜索空间的同时，提高识别Top-K最佳候选算法命中率，显著减少无效候选。

**（5）超参数调优与优化：** 在粗筛后，将CASH问题转化为面向特定候选算法的超参数调优问题，进一步降低搜索空间和难度。结合LLM推理能力、知识库和经验库，生成针对性提示引导参数推荐。若需补充，则通过RAG检索历史最佳配置。最终评估并选出最佳模型+参数配置，提供理由和解释，实现探索与利用的动态平衡。

研究内容的概览情况如图4所示。

![](images/CASH问题知识库-图片3.png)



### 2. CASH问题知识库及存储形式

#### 阅读论文：**Auto-sklearn: Efficient and Robust Automated Machine Learning  (NeurIPS 2015)**

* **论文核心**：提出了基于元学习的“热启动”（Warm-starting）机制。通过计算数据集的元特征，在知识库中检索相似数据集的最佳配置作为贝叶斯优化的初始点。

* **参考价值**：①该论文设置有<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">经验库</span>，可作为参考。②可以参考其设置的数据集<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">元</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">特征选择</span>，同时可以借鉴其元特征<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">相似度</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">计算方法</span>。（L1距离）

  * 经验库中经验信息分门别类进行存放，按照任务类型+指标等共计92类，内部都会存储有每个数据集元特征信息、在不同算法上面的最佳表现、对应算法的相关配置等。

  * 元特征共分为四大类：简单统计特征（19个）、统计学特征（8个）、信息论特征（10 个）、Landmarking特征（6个）。<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">共计43个特征</span>，其中Landmarking 元特征是通过在数据集上运行简单的机器学习算法来获取其**准确率性能（小亮点）**。它们能捕捉数据集中更深层次的结构信息，例如是否线性可分。

  | 简单元特征：共 19 个，描述数据规模、维度、缺失值和特征类型比例。![](images/CASH问题知识库-image.png) | 统计元特征：共 8 个，描述数值型特征的分布形状（通过 Kurtosis 和 Skewness 衡量）。![](images/CASH问题知识库-image-1.png) | 信息论元特征：共 10 个，描述类别标签分布和分类特征的复杂度。![](images/CASH问题知识库-image-2.png) | Landmarking 元特征：共计6个，这些特征通过在数据集上运行简单的机器学习算法（通常使用 5 折交叉验证）来获取其准确率性能。它们能捕捉数据集中更深层次的结构信息，例如是否线性可分。![](images/CASH问题知识库-image-3.png) |
  | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |

  * （数据集）元特征相似度计算方法，使用 L1 距离 (Manhattan Distance)，各个特征之间的绝对差值，就是曼哈顿举例（出租车距离）

    $Distance(D_a, D_b) = \sum_{i=1}^{m} |MF_a^{(i)} - MF_b^{(i)}| $，其中 $MF^{(i)}$ 是第 $i$ 个元特征的值

* **笔记**：[ Auto-sklearn: Efficient and Robust Automated Machine Learning](https://uniplore.feishu.cn/wiki/GsDbwSNndi1bVMksIQIcdnU6nLs)



#### **阅读论文：Meta-Learning from Learning Curves for Budget-Limited Algorithm Selection (SCIE Q3，2024，Pattern Recognition Letters)**

* **论文核心**：结合了学习曲线（Learning Curves）和元特征，在计算预算有限的情况下进行算法选择。

* **参考价值**：②论文也采用元学习方法，设计有<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">数据集</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">元特征</span>。②论文引入“动态性能轨迹——<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">学习曲线</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">”这个特征</span>，论文证明对性能提升有帮助。

  * 本论文中涉及的元特征如下，其中有用的基础元特征仅有<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">14个左右</span>，大致分为基础统计特征、数据类型与结构特征、其他特征

  <table>
  <thead>
  <tr>
  <th><pre><code class="language-yaml">usage = 'AutoML challenge 2014'
  name = 'dorothea'                #数据集名称
  task = 'binary.classification'   #任务类型
  target_type = 'Binary'           #目标变量类型
  feat_type = 'Binary'             #特征类型
  metric = 'auc_metric'            #评估指标
  feat_num = 100000                #特征总数
  target_num =     1               #目标变量的维度数
  </code></pre></th>
  <th><pre><code class="language-python">label_num =     2                #类别标签数
  train_num =   800                #训练集样本数
  valid_num =   350                #验证集样本数
  test_num =   800                 #测试集样本数
  has_categorical =     0          #是否包含类别性特征
  has_missing =     0              #是否包含缺失值
  is_sparse =     1                #是否为稀疏数据
  time_budget = 100                #时间预算
  </code></pre></th>
  </tr>
  </thead>
  </table>

  * 另外，本论文在动态过程中，还融入了算法学习曲线这个“动态性能轨迹”特征，在运行（不完全运行算法）算法中，记录学习曲线，并把学习曲线作为决策/采取下一步的支撑。论文证明，动态性能轨迹“学习曲线”的融入提升了预测最佳准确算法的准确度。`它不看单点性能，而是看 趋势 （Slope/Trend）。如果曲线早早平缓了，说明潜力耗尽，直接丢弃（Early Stopping）；如果曲线还在陡峭上升，值得继续投资。`

* **笔记**：[ Meta-Learning from Learning Curves for Budget-Limited Algorithm Selection](https://uniplore.feishu.cn/wiki/XsHLwKPVsi45BUkBwg5c3Fs7nmc)



#### **阅读论文：Dataset2Vec: Learning Dataset Meta-Features (SCIEQ3, 2021，Data Mining and Knowledge Discovery)**

* **论文核心**：提出了一种学习数据集**自动构造元特征**的方法，替代传统的手工设计特征。

* **参考价值**：①提出一种基于深度网络模型的<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">元</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">特征提取器</span>。②定义了一种数据集相似&#x5EA6;**<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">【问题：Dataset2Vec只支持分类，不支持回归.....】</span>**

  * Dataset2Vec 的核心思想是"<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">从数据中学习如何表征数据</span>"。其核心工作流程包括：采样->编码->训练->应用

  ![](images/CASH问题知识库-image-4.png)

  * 不同方法提取的元特征的2D嵌入可视化（MDS）。从左至右：MF1、MF2、Neural Statistician、Dataset2Vec。可以看出（图四）Dataset2Vec能清晰地将三种不同类型的合成数据集（Circles/Moon/Blobs）区分开，展现了更好的类内紧凑性和类间分离度。并且后续对比实验结果表明，**<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">Dataset2Vec能够对于如HPO特定任务抽取出性能较好、相关性高的元特征</span>**。

  * 数据集相似度：首先做&#x4E86;**“自相似性”**&#x7684;定义。然后利用 Dataset2Vec 网络模型 $\hat{\phi}$来提取数据集元特征向量，利用向量距离来衡量数据集相似性。

    * 绝对相似：一个数据集的子集（Subset）肯定与该数据集本身的另一个子集相似。

    * 绝对不相似：一个数据集的子集肯定与完全另一个数据集（如Iris vs MNIST）的子集不相似。

  * **训练目标**：

$Distance(\hat{\phi}(B_{pos1}), \hat{\phi}(B_{pos2})) \rightarrow 0$ （拉近同源数据）

$Distance(\hat{\phi}(B_{pos1}), \hat{\phi}(B_{neg})) \rightarrow \infty$ （推远异源数据）

* **笔记**：[ Dataset2Vec：learning dataset meta-features](https://uniplore.feishu.cn/wiki/L1fvwG9g1i4nP4kgko4cUYWknEf)



#### 阅读论文：PIPES: A Meta-dataset of Machine Learning Pipelines（2025，arxiv，投稿IJCNN）

* **论文核心**：提出 **PIPES**，一个旨在实现多样性和完整性的机器学习管&#x9053;**<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">元</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">数据集</span>**（Meta-dataset）

* **参考价值**：在 **300 个数据集**上运行了所有可能的 **9,408 个管道组合，**&#x5E76;提出了**145个元特征**

  * PIPES 定义了一个包含 5 个节点的固定管道结构，涵盖了机器学习流程的各个环节。作者基于 Auto-sklearn 的常用方法选择了以下技术（详见论文 Table I）： (2种)**缺失值填补、 (3种)类别编码、(7种)数据缩放、(14种)特征预处理、 (16种)分类算法**

  * **总组合数**：$2 \times 3 \times 7 \times 14 \times 16 = 9,408$ 个管道。<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">【但是</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">原始数据</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">集并未包含参数配置，故无法使用】</span>

  * **元特征 (Meta-Features)**：每个数据集均提取出145个元特征，共分为六类：12个简单特征、48个统计特征、13个信息论特征、24个基于模型的特征、14个简单算法性能特征、34个数据复杂度特&#x5F81;**<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">【能够参考所构建元特征】</span>**

* **笔记**：[ PIPES：A Meta-dataset of Machine Learning Pipelines](https://uniplore.feishu.cn/wiki/Ej42wq7aIizdVbk6Da1cfUw4nXb)



#### **下面是能够用以支撑构建CASH知识库的相关基准**

初步判断，下面基准均能够获取历史运行结果，能够用以构建CASH知识库。

1. Exploring One Million Machine Learning Pipelines: A Benchmarking Study（2025，AutoML Conference）

**介绍**：在211个多样化数据集上，16个<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">分类</span> <span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">算法</span>，评估500个不同的管道配置，随机搜索调参，总计产生超过<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">100万次</span>管道运行。

**笔记**：[ Exploring One Million Machine Learning Pipelines：A Benchmarking Study](https://uniplore.feishu.cn/wiki/QsvLwOohZiw4rLkG71DcfdFAnbb)

* PMLB：a large benchmark suite for machine learning evaluation and comparison（SCIEQ3，2017，BioData Mining）

**介绍**：165个<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">分类</span>数据集，使用scikit-learn中的13种常用机器学习算法，Grid Search调参。<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">【大约有550万条数据】</span>

**笔记**：[ PMLB：a large benchmark suite for machine learning evaluation and comparison](https://uniplore.feishu.cn/wiki/JZFMw7DU3ildFgkfg7McJ30anyh)

* HPOBench：A Collection of Reproducible Multi-Fidelity Benchmark Problems for HPO（NeurIPS 2021）

**介绍**：5个算法，13中超参数优化方法，大约20个数据集，大约有几十万条记录配置<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">【高质量的参数配置】</span>

**笔记**：[ HPOBench：A Collection of Reproducible Multi-Fidelity Benchmark Problems for HPO](https://uniplore.feishu.cn/wiki/Sk4dwGXbLiRuOPk6pPxc4KYenDe)

* TabRepo: A Large Scale Repository of Tabular Model Evaluations and its AutoML Applications (AutoML Conf 2024）

**介绍**：200个OpenML数据集，十多个算法构成了1310个模型配置，每个模型运行3次不同随机种子，【大约70多万条数据】

**笔记**：[ TabRepo：A Large Scale Repository of Tabular Model Evaluations and its AutoML Applications](https://uniplore.feishu.cn/wiki/JPi4wmBIoieMo9ktBvFcCY6Bn5b)

* Why do Tree-based Models still Outperform Deep Learning on Tabular Data? (NeurIPS 2022)

**介绍**：45个openML数据集，3个树形模型（RandomForest, GradientBoostingTrees, XGBoost），随机搜索400次，大约有<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">5.4万条</span>数据

**笔记**：[ Why do tree-based models still outperform deep learning on typical tabular data](https://uniplore.feishu.cn/wiki/WYuyw07U0iDvfPkObkdcXezsnAb)


已经完成情况：单独分析每个基准数据集，分析存储数据集情况，确定需要如何使用数据集，并撰写单独的提取代码按照数据集——算法——配置——性能记录进行提取，其中提取性能记录时需要注意清洗无效记录（包括重复记录数据、无效配置数据、包含特征工程的无关环节）。最后得到如下记录数据

#### 数据处理情况

| 论文                                                | ML运行记录条数   | 数据集 | 算法 | 实际可用记录条数<br />（清洗后） | 涵盖任务内容 | 备注             |
| ------------------------------------------------- | ---------- | --- | -- | ------------------- | ------ | -------------- |
| **Auto-sklearn(NeurIPS 2015)**                    | 17244      | 140 | 15 | 2526                | 分类     |                |
| **Exploring One Million（2025，AutoML Conference）** | 1055000    | 211 | 16 | 9129                | 分类     | 十折交叉验证，大量是无效重复 |
| **PMLB（SCIEQ3，2017，BioData Mining）**              | 8,292,328  | 165 | 13 | 8060786             | 分类     |                |
| **HPOBench（NeurIPS 2021）**                        | 24,591,427 | 29  | 5  | 3056992             | 分类     | 模型、数据集太少       |
| **TabRepo(AutoML Conf 2024）**                     | 1,106,432  | 244 | 11 | 369049              | 分类、回归  | 以分类任务为主        |
| **Why do Tree-based(NeurIPS 2022)**               | 380,645    | 45  | 8  | 363394              | 分类、回归  |                |
| **共计**                                            | 3544,3076  |     |    | 1186,1876           |        |                |


问题：
1. 现在有一千万条数据，但其中分类任务数据占比超90%，因此数据集中不同任务占比严重不均衡。回归类任务严重缺乏。
2. 目前知识库的来源主要是具有几篇代表性论文，还缺乏真实竞赛平台的比赛经验。


后续处理：数据集还需要进一步清洗，不同论文涉及数据集有重叠，需要把重叠数据集进行过滤，保留每个数据集的单独版本，然后进行特征提取。



### 3. CASH知识库构建

![](images/CASH问题知识库-diagram.png)

基于上述调研与分析，本研究拟构建一个多源融合、多模态特征驱动的 CASH 知识库。该知识库旨在连接任务空间（数据集元特征）与解空间（算法配置），为后续的知识驱动优化提供核心支撑。

#### 1. 元特征

分别参考了这几篇论文相关特征设计，针对**分类+回归任务设计的元特征体系**。为了全面刻画数据集特性，我们将采用 **"显式统计元特征 + 隐式语义元特征"** 相结合的双模态元特征体系：

```yaml
Auto-sklearn: Efficient and Robust Automated Machine Learning  (NeurIPS 2015)
Meta-Learning from Learning Curves for Budget-Limited Algorithm Selection (SCIE Q3，2024，Pattern Recognition Letters)
PIPES: A Meta-dataset of Machine Learning Pipelines（2025，arxiv，投稿IJCNN）
知识驱动的自动化机器学习关键技术研究_王春楠
Dataset2Vec: Learning Dataset Meta-Features (SCIEQ3, 2021，Data Mining and Knowledge Discovery)
```

* **显式元特征 (Explicit)**：

  * 基于 **Auto-sklearn、PIPES** 与 **PyMFE** 等参考定义，提取以下六类特征（共计147个）：简单特征、统计特征、信息论特征、简单模型特征、模型结构特征、数据复杂度。（19+49+23+21+20+15）

| 特征类别 (Group)                                   | 基础特征 (Base Feature) | 核心函数 (Function)<br />                              | 聚合函数/变体 (Aggregations/Variants)                                | 数量估计    | 描述 (Detailed Description)                                                                                                 |
| ---------------------------------------------- | ------------------- | -------------------------------------------------- | -------------------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------- |
| **1. 简单特征**<br />**【19个】**<br />               | 任务类型                | `task_type`                                        |                                                                | 1       | 任务为分类还是回归任务，取值为1（分类任务）、0（回归任务）                                                                                            |
|                                                | 样本与特征计数             | `nr_inst`, `nr_attr`                               | 原值 + Log变换                                                     | 4       | **数据规模度量**：样本总数 (N)、特征总数 (P)及其对数形式，衡量数据量级与维度。                                                                             |
|                                                | 特征类型计数              | `nr_num`, `nr_cat`, `nr_bin`                       | 原值 + 占比 (`ratio_`)                                             | 6       | **特征类型分布**：数值型、类别型、二值型特征的绝对数量及在总特征中的占比，衡量数据类型的混合程度。                                                                       |
|                                                | 数据集比例               | `attr_to_inst`, `inst_to_attr`                     | 原值                                                             | 2       | **维度-样本比**：P/N 和 N/P，用于衡量是“高维小样本”还是“低维大样本”问题。（行列比值）                                                                       |
|                                                | 缺失值统计               | `nr_missing`, `nr_inst_missing`, `nr_attr_missing` | 原值 + 占比 (`ratio_`)                                             | 6       | **数据完整性**：缺失值总数、含缺失值的行数、含缺失值的特征数及其在总数中的占比，衡量数据稀疏度。                                                                        |
| **2. 统计特征**<br />**【49个】**<br />               | 偏度 (Skewness)       | `skewness`                                         | `mean`, `sd`, `min`, `max`, `median`, `range`, `kurtosis`      | 7       | **分布非对称性**：所有数值特征偏度的统计汇总。衡量特征分布偏离正态分布的程度（左偏/右偏）。                                                                          |
|                                                | 峰度 (Kurtosis)       | `kurtosis`                                         | `mean`, `sd`, `min`, `max`, `median`, `range`, `kurtosis`      | 7       | **分布陡峭度**：所有数值特征峰度的统计汇总。衡量特征分布的尾部厚度与峰值尖锐程度。                                                                               |
|                                                | 均值 (Mean)           | `mean`<br />                                       | `mean`, `sd`, `min`, `max`, `median`, `range`, `kurtosis`      | 7       | **中心趋势分布**：计算每个特征的均值，再统计这些均值的分布情况（如均值的方差衡量不同特征量级的差异）。                                                                     |
|                                                | 标准差 (StdDev)        | `sd`<br />                                         | `mean`, `sd`, `min`, `max`, `median`, `range`, `kurtosis`      | 7       | **离散程度分布**：计算每个特征的标准差，再统计这些标准差的分布情况。                                                                                      |
|                                                | 方差 (Variance)       | `var`                                              | `mean`, `sd`, `min`, `max`, `median`, `range`, `kurtosis`      | 7       | **变异性分布**：计算每个特征的方差，再统计这些方差的分布情况，衡量特征值的波动范围。                                                                              |
|                                                | 相关性 (Correlation)   | `cor` (Pearson，皮尔逊相关系数), `cov` (Covariance，协方差)    | `mean`, `sd`, `min`, `max`, `median`, `range`                  | 12      | **特征共线性**：计算特征间的相关系数矩阵，统计其分布情况。衡量特征间的冗余度与线性相关性。                                                                           |
|                                                | 特征稀疏性               | `sparsity`                                         | `mean`, `sd`                                                   | 2       | **数值稀疏度**：特征中零值<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">/空值</span>的占比统计，衡量数据的稠密程度。    |
| **3. 信息论特征**<br />**【23个】**                    | 属性熵                 | `attr_ent`                                         | `mean`, `sd`, `min`, `max`, `median`, `range`                  | 6       | **特征信息量**：每个特征的信息熵（Entropy）统计。数值特征可通过**离散化 (Binning)** 计算熵，衡量特征本身包含的不确定性或信息量。                                             |
|                                                | 互信息                 | `mut_inf`                                          | `mean`, `sd`, `min`, `max`, `median`, `range`<br />            | 6       | **特征-目标关联**：特征与目标间的互信息。分类任务计算离散互信息；回归任务采用连续互信息 (kNN估计) 计算。衡量特征对任务的贡献度（预测能力）                                               |
|                                                | 联合熵                 | `joint_ent`                                        | `mean`, `sd`, `min`, `max`, `median`, `range`                  | 6       | **联合不确定性**：特征与目标的联合熵统计，衡量两者共同的信息量。回归任务需要对连续目标进行离散化后处理。                                                                    |
|                                                | 目标熵                 | `target_ent`                                       | 原值<br />                                                       | 1       | **目标分布熵**：目标变量的不确定性。分类为类别熵；**回归任务**为目标值离散化后的熵（或微分熵），衡量分布均匀性。熵越高表示类别分布越均匀，越低表示类别越不平衡。                                      |
|                                                | 等效属性数               | `eq_num_attr`                                      | 原值                                                             | 1       | **有效特征数**：`TargetEntropy / Mean(MutualInfo+epsilon)`。衡量预测目标所需的信息量。                                                        |
|                                                | 信噪比                 | `ns_ratio`                                         | 原值                                                             | 1       | **噪声比例**：基于熵和互信息的信噪比。回归任务基于上述通用化指标计算。衡量特征中非预测性信息（噪声）的比例。                                                                  |
|                                                | 相关强度                | `cor`<br />                                        | `mean`, `sd`<br />                                             | 2<br /> | **相关性强度**：计算特征之间的相关性强度，使用**距离相关（Distance Correlation）**                                                                   |
| **4. 简单模型特征**<br />**【21个】**                   | 简单模型性能<br />        | `best_node`, `elite_nn`, `one_nn`<br />            | 分类：`accuracy`, `kappa`, `f1`<br />回归：`r2`, `rmse`, `mae`       | 9       | **局部/简单结构**：捕捉数据的线性可分性与局部平滑性。<br />分类：决策树桩（单层树）、精英近邻、1NN 在数据上的性能。<br />回归：均值预测器、精英近邻回归、1NN回归                              |
|                                                | 线性模型性能              | `linear_discr`, `naive_bayes`                      | 分类：`accuracy`, `kappa`, `f1`<br />回归：`r2`, `rmse`, `mae`<br /> | 6       | **线性可分性**：衡量数据是否满足线性或独立性假设。<br />分类：线性判别分析 (LDA)、朴素贝叶斯 (NB) <br />回归：线性回归 (Linear Regression)、Lasso回归                     |
|                                                | 树模型性能               | `decision_tree`, `random_node`                     | 分类：`accuracy`, `kappa`, `f1`<br />回归：`r2`, `rmse`, `mae`       | 6       | **非线性结构**：衡量数据是否需要复杂的非线性边界。<br />分类：完整决策树、随机节点模型<br />回归：回归树 (CART)、随机节点回归                                                |
| **5. 模型结构特征（决策树模型的结构属性）**<br />**【20个】**<br /> | 树深度                 | `tree_depth`<br />                                 | `mean`, `sd`, `min`, `max`                                     | 4       | **决策边界复杂度**：基于未剪枝决策树训练后的分支深度统计。深度越深，说明分类边界越复杂。                                                                            |
|                                                | 树宽度/形状              | `tree_width`, `tree_shape`                         | `mean`, `sd`, `min`, `max`                                     | 8       | **树拓扑结构**：每一层节点数的统计。衡量决策树的“胖瘦”程度，反映数据的层次结构。                                                                               |
|                                                | 叶节点                 | `leaves`                                           | `mean`, `sd`, `min`, `max`                                     | 4       | **子空间数量**：叶节点数量统计。衡量特征空间被分割成了多少个纯净的子区域。                                                                                   |
|                                                | 节点数                 | `nodes`                                            | `mean`, `sd`, `min`, `max`                                     | 4       | **规则数量**：总节点数统计。衡量描述数据所需的逻辑规则总量。                                                                                          |
| **6. 数据复杂度（分类）**<br />**【15个】**<br />          | 重叠度                 | `f1`,  `f2`, `f3`                                  | `mean`, `sd`                                                   | 6       | **类别重叠**：（F1 ：Fisher判别比最大值）、F2：各特征重叠区域体积)、（F3：特征最大效率）衡量类别在高维空间中的分离难度。                                                     |
|                                                | 线性可分性               | `l1`                                               | `mean`, `sd`                                                   | 2       | **线性边界误差**：L1(线性插值误差)。直接度量数据的线性可分程度。                                                                                      |
|                                                | 邻域特性                | `n1`, `n2`, `n3`                                   | `mean`, `sd`<br />                                             | 6       | **局部几何结构**：N1(最小生成树中不同类连接比例), N2(类内/类间距离比), N3(1NN误差率)，衡量数据流形的复杂性。                                                        |
|                                                | 网络/密度               | `t1`<br />                                         | `mean`<br />                                                   | 2       | **空间密度**：（**T1**局部类别纯度）以样本为中心的超球体类别纯度，用来衡量类别的局部聚集程度。                                                                      |
| **6. 数据复杂度 (回归)【15个】**<br />                   | 目标平滑度 <br />        | `loc_var_ratio`, `y_grad`, `knn`<br />             | `mean`, `sd`                                                   | 6       | **响应曲面平滑性**：&#xA;loc\_var\_ratio: 局部方差与全局方差之比，衡量局部波动性。&#xA;y\_grad: 基于近邻差分的平均梯度估计。&#xA;knn: 局部变异系数                        |
|                                                | 分布复杂性               | `bimodal`, `kl_norm`, `diff_ent`<br />             | `原值`<br />                                                     | 3       | **目标分布形态**：&#xA;bimodal: 双峰系数，检测目标值是否存在多模态，检测多模态&#xA;kl\_norm: 目标分布与正态分布的KL散度，衡量正态偏离度&#xA;diff\_ent: 连续目标变量的微分熵估计，衡量分布复杂度 |
|                                                | 非线性依赖               | `sp_pe_diff`, `dist_corr`, `mic_est`               | `原值`<br />                                                     | 3       | **复杂依赖强度**：衡量超越线性相关的复杂依赖&#xA;sp\_pe\_diff: 秩相关与线性相关系数的差值绝对值。&#xA;dist\_corr: 距离相关系数，衡量非线性独立性。&#xA;mic\_est: 最大互信息系数的快速估计。 |
|                                                | 几何覆盖度               | `intr_dim`, `hole_size`, `uniform`<br />           | `原值`                                                           | 3       | **流形结构特征**：&#xA;intr\_dim: MLE估计的内在维度。&#xA;hole\_size: 特征空间最大空洞(最大近邻距离)。&#xA;uniform: 样本分布均匀性(平均/最大近邻距离比)。                |

* **隐式元特征 (Implicit)**：<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">【工作进行中】</span>

  * 利用 **Dataset2Vec** 模型基于深度学习**自动提取数据集**的向量化表示特征（Embedding），该特征向量在区分不同数据集特性方面具有显著优势，且作为显式特征的有力补充。



#### 3.2 知识库 Schema 设计

知识库将采用 **Document-based (如 JSON)** 格式存储。以下是核心结构的 JSON Schema 定义及具体数据示例：

```json
[
  {
    // --- 基础信息模块 ---
    "Dataset_ID": "openml_31",
    "Dataset_Name": "credit-g",
    "Source": "TabRepo",  // 数据来源基准，用于区分不同的实验环境

    // --- 元特征模块 (统一计算) ---
    "Meta_Features": {
      // 显式统计特征 (基于 PyMFE/Auto-sklearn)
      "Explicit": {
        "Simple": {
          "NumberOfInstances": 1000,
          "NumberOfFeatures": 20,
          "NumberOfClasses": 2,
          "RatioOfMissingValues": 0.0,
          ...
        },
        "Statistical": {
          "MeanSkewnessOfNumericFeatures": 0.52,
          "MeanKurtosisOfNumericFeatures": -0.88,
          ...
        },
        "Info_Theoretic": {
          "ClassEntropy": 0.98,
          "MeanMutualInformation": 0.12,
          ...
        },
        "Landmarking": {
          "Landmark1NN": 0.72,
          "LandmarkDecisionTree": 0.74,
          ...
        }
      },
      // 隐式语义特征 (基于 Dataset2Vec)
      "Implicit": {
        "Embedding_Vector": [0.12, -0.56, 0.88, 0.04, "...(64-dim vector)..."]
      }
    },

    // --- 算法配置模块 ---
    "Algorithm": "XGBoost",
    "Configuration": {
      "learning_rate": 0.1,
      "max_depth": 6,
      "n_estimators": 100,
      "subsample": 0.8,
      "colsample_bytree": 0.8
    },

    // --- 性能表现模块 ---
    "Performance": {
      "Metric": "accuracy",
      "Score": 0.785,          // 验证集/测试集得分
      "Training_Time": 12.5,   // 训练耗时 (秒)
      "Rank": 1,               // 在该数据集同源基准中的相对排名
      "Normalized_Score": 0.95 // (可选) 归一化得分，用于跨基准比较
    }
  },
  {
    // --- 示例 2: 来自 AMLB 的 AutoGluon 记录 ---
    "Dataset_ID": "openml_168335",
    "Dataset_Name": "MiniBooNE",
    "Source": "AMLB",
    "Meta_Features": {
      "Explicit": { "NumberOfInstances": 130064, "NumberOfFeatures": 51, "...": "..." },
      "Implicit": { "Embedding_Vector": ["..."] }
    },
    "Algorithm": "AutoGluon",
    "Configuration": {
      "preset": "best_quality",
      "time_limit": 3600
    },
    "Performance": {
      "Metric": "auc",
      "Score": 0.988,
      "Training_Time": 3580.0,
      "Rank": 1
    }
  }
]
```



#### 3.3 初步计算结果

初步利用之前AutoFE的20个数据集进行元特征——**<span style="color: rgb(216,57,49); background-color: rgba(255,246,122,0.8)">显式特征提取代码编写</span>**。完成147个元特征提取。

[ Benchmarks概述](https://uniplore.feishu.cn/wiki/VqLxwqFHbiEOCpka80ecnD25npg?from=from_copylink\&sheet=b0H34N)

![](images/CASH问题知识库-image-5.png)

[meta\_features\_results.json](files/CASH问题知识库-meta_features_results.json)




* 元特征都需要做Z-score归一化处理，便于后续进行处理。
* 隐式元特征 (Implicit) 利用 Dataset2Vec 模型提取，直接作为向量存储，无需归一化。需要做好版本管理。目前参数情况如下：
  * 模型：Dataset2Vec
  * 输入：原始数据集（CSV 格式）
  * 输出：64 维向量表示
  * 训练：基于 140 个数据集的 OpenML 知识库，采用默认参数

相关注意事项：
* 数据集版本与溯源处理：每条记录需要做好source_id（如OpenML ID）、paper_ref（引用的论文ID）、version（数据集版本）、source_url（数据集来源URL）、dataset_name（数据集名称）、collection_date（数据集采集日期）等字段。
* 多目标处理：一方面记录不同主指标（accuracy, f1, auc，rmse/mae/r2等），还需要记录时间、内存、失败标志等。【因为并不是我实际运行，有些字段是可选的，根据需要填写】
* 补充任务源：引入回归任务源（HPOBench/TabRepo）补齐场景覆盖，并在知识库中写明任务类型与适用指标。

#### 3.4 异构数据统一评估与标准化体系 (取代简单方案)

面对千万级记录（10M+）且来源包含6大异构基准（Auto-sklearn, TabRepo, HPOBench等）的实际情况，由于数据在**不同的硬件算力**、**不同的交叉验证策略**、**不同的评价指标**下生成，直接对比绝对性能（如直接比较准确率或耗时）会产生严重偏差（即“关公战秦琼”）。

为此，本知识库必须建立一套**“抗环境干扰”的多维度统一评估体系**。该体系由四个核心层级构成，用于在知识库中科学地量化和挑选“最优记录”。

##### 核心层级一：指标规范化 (Metric Normalization)
解决“异名同义”与“方向不一致”问题，将所有原始性能指标对齐到一个可比较的标尺上。
*   **统一命名**：建立映射字典。如将 `error_rate`, `err` 统一映射为 `accuracy`；将 `neg_rmse`, `root_mean_squared_error` 统一映射为 `rmse`。
*   **统一方向（越大越好）**：为了后续排序逻辑的统一，所有指标必须转换为“越大越好（Maximize）”形式。
    *   *示例*：某记录原始指标为 `error_rate: 0.05`，则转换后为 `Standardized_Metric: accuracy, Standardized_Score: 0.95`。
    *   *示例*：某记录原始指标为 `rmse: 12.5`，则转换后为 `Standardized_Score: -12.5`。

##### 核心层级二：组内相对性能评估 (Relative Performance) —— 消除环境壁垒
这是抹平硬件和测试管道差异的**最关键步骤**。我们不看绝对得分，而是看该配置在**它当时所处环境中的“相对地位”**。
*   **Rank_Percentile（相对百分位排名）**：在同一个 `(Source_ID, Dataset_ID, Task_Type)` 分组内，对所有配置的 `Standardized_Score` 进行排序。
    *   **公式**：$Rank\_Percentile = \frac{Rank - 1}{N - 1}$ （其中 $N$ 为该实验下的总配置数，Rank=1 代表得分最高）。
    *   **直观解释**：假设 Dataset A，在普通 PC (基准1) 上最优算法得分 0.90，在超算集群 (基准2) 上最优算法得分 0.95。如果看绝对得分，系统会永远推荐超算的配置；但引入 `Rank_Percentile` 后，这两个配置的相对排名可能都是 $0.0$，即各自环境的 "Top 1%"，从而都能作为优质配置入选。
*   **Performance_Score（相对效用分）**：反转百分位，使其符合“越大越好”。公式：$Performance\_Score = 1 - Rank\_Percentile$。

##### 核心层级三：代价感知评估 (Cost-Aware Adjustment) —— 引入时间惩罚
CASH 问题不仅追求高精度，还受限于计算预算（Budget-Limited）。在同等精度下，训练更快的配置优先级更高。
*   **引入训练时间衰减**：在相对效用分的基础上，结合算法的训练时间计算综合得分。
    *   **公式示例**：$Cost\_Aware\_Score = Performance\_Score - \lambda \cdot \log_{10}(1 + Training\_Time)$ （$\lambda$ 为时间惩罚系数，可根据实际任务预算调整）。
    *   **直观解释**：配置 A (精度Top 1%, 耗时10秒) vs 配置 B (精度Top 0.5%, 耗时1000秒)。配置 B 仅提升了极小的排名，却多花了100倍时间，其 $Cost\_Aware\_Score$ 将低于 A，从而优先推荐 A。

##### 核心层级四：相似度加权推荐效用 (Similarity-Weighted Utility)
当面对一个全新的数据集 $D_{new}$ 时，历史配置的价值取决于历史数据集 $D_{hist}$ 与新数据集的相似程度。
*   **综合推荐公式**：
    $$Utility\_Score = W_{sim}(D_{new}, D_{hist}) \times Cost\_Aware\_Score$$
    *   $W_{sim}$ 是通过 Dataset2Vec 提取的 64 维隐式向量计算得出的相似度（如余弦相似度转换到 [0,1] 区间）。距离越近，该历史记录的权重越高。

---

**升级后的知识库 Schema 示例（体现多维评估）：**

```json
"Performance": {
  // 1. 原始记录（用于溯源与查证）
  "Original_Metric": "error_rate",
  "Original_Score": 0.05,
  "Training_Time_Sec": 45.2,
  
  // 2. 层级一：统一规范化指标 (统一向 "越大越好" 转换)
  "Standardized_Metric": "accuracy",  
  "Standardized_Score": 0.95,         
  
  // 3. 层级二 & 三：相对与代价评估指标
  "Relative_Performance": {
    "Total_Configs_In_Group": 500,    // 组内总尝试次数 (N)
    "Rank": 5,                        // 绝对排名
    "Rank_Percentile": 0.008,         // 处于 Top 0.8% (5-1)/(500-1)
    "Performance_Score": 0.992,       // 相对效用分 (1 - 0.008)
    "Cost_Aware_Score": 0.975         // 扣除时间惩罚后的得分 (供系统直接排序)
  },

  // 辅助上下文（用于确定分组比较范围）
  "Evaluation_Context": {
    "Source_ID": "TabRepo_2024",
    "Task_Type": "classification",
    "CV_Scheme": "10-fold"
  }
}
```

#### 3.5 知识库物理存储与架构设计（面向千万级规模 10M+ Records）

针对您提出的**千万级记录（10M+）**规模挑战，简单的文本文件（JSONL）扫描已无法满足实时检索需求。必须采用**"索引-数据分离"**的存储策略，利用现代数据库技术解决**随机读取（Random Access）**的I/O瓶颈。

**1. 规模估算与可行性分析**
*   **数据体量**：假设 1000万 (10M) 条记录，单条记录约 2KB (含特征流、配置、元数据)。
    *   **磁盘占用**：$10^7 \times 2KB \approx 20GB$。
    *   **向量内存**：$10^7 \times 64 \text{dim} \times 4 \text{bytes} \approx 2.5GB$。
*   **结论**：
    *   **内存压力小**：2.5GB 的向量索引完全可以放入单机内存，**FAISS** 毫无压力。
    *   **I/O瓶颈大**：20GB 的数据无法全量加载。如果使用 JSONL，查找某一行需要遍历文件，速度极慢。
    *   **解决方案**：引入支持 **Key-Value (O(1)复杂度)** 快速查找的存储引擎。

**2. 推荐架构：三层存储体系 (Tiered Storage)**

| 层级 | 组件技术选型 (推荐) | 核心作用 | 针对 10M+ 的优势 |
| :--- | :--- | :--- | :--- |
| **L1 索引层** | **FAISS** (HNSW Index) | **向量检索** <br>(Query Vector $\rightarrow$ Top-K IDs) | 专为亿级向量设计，单机内存即可实现毫秒级相似度搜索。 |
| **L2 速查层** | **LMDB** (或 **SQLite**) | **文档提取** <br>(ID $\rightarrow$ JSON Detail) | **关键层**。LMDB 是内存映射数据库，读取速度接近内存拷贝，且无服务端开销。适合根据 ID 毫秒级拉取完整的 JSON 知识上下文。 |
| **L3 分析层** | **Parquet** | **批量统计** <br>(OLAP Analysis) | **列式存储**。压缩比高 (20GB $\rightarrow$ ~5GB)，适合做"统计所有 XGBoost 在不同数据集上的平均提升率"等全库分析任务。 |

**3. 知识驱动的 RAG 工作流（高性能版）**

1.  **用户输入**：新数据集 $D_{new}$。
2.  **特征计算**：计算 $D_{new}$ 的显式特征和 Dataset2Vec 向量。
3.  **L1 向量召回**：
    *   调用 **FAISS**，输入向量，返回 Top-5 相似历史记录的 ID List：`['run_89757', 'run_12306', ...]`。
4.  **L2 极速提取**：
    *   使用 ID 在 **LMDB** 中进行 `get(id)` 操作。
    *   **耗时**：< 5ms（相比扫描 JSONL 快数千倍）。
    *   **获取内容**：完整的特征工程流程 (`Feature_Engineering_Process`) 和参数配置。
5.  **LLM 推理**：将提取的结构化知识组装进 Prompt，发送给 LLM。

**4. 扩展：特征工程知识 Schema 设计**
为了支持**自动特征工程 (AutoFE)**，在 Schema 中预留 `Feature_Engineering_Process` 字段，存储**构建过程（Recipe）**而非仅仅是结果。

```json
{
  "Knowledge_ID": "run_89757",
  "Dataset_Meta_Info": {
    "ID": "openml_31",
    "Meta_Features": {
      "Explicit": { ... },       // 用于 L1 距离/规则过滤
      "Implicit_Emb": [ ... ]    // 用于 FAISS 向量检索
    }
  },
  
  // 核心：特征工程知识 (知识蒸馏的重点)
  // 存储从原始数据到入模数据的完整变换链路，供 LLM 学习 "Why & How"
  "Feature_Engineering_Process": [
    {
      "Step_Order": 1,
      "Operation": "LogTransformation",
      "Target_Columns": ["income", "revenue"],
      "Reasoning": "Skewness > 3.0, reduce distributional shift" // 知识点
    },
    {
      "Step_Order": 2,
      "Operation": "TargetEncoding",
      "Target_Columns": ["city"],
      "Parameters": { "smoothing": 10 }
    }
  ],

  "Algorithm_Configuration": {
    "Algorithm": "LightGBM",
    "Hyperparameters": { ... }
  },

  "Performance_Outcomes": { ... }
}
```


