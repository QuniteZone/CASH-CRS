![](images/3f48b7b3bbed126ba16a2a45a9be3750b68d5fff34b358865674caa319da541e.jpg)

# 河南科技大学

# 专业硕士学位论文

# 基于知识库的自动机器学习性能优化研究

# Research on Performance Optimization of Automatic Machine Learning Based on Knowledge Base

学位申请人： 何佳利

指导教师： 刘勇 教授

合作教师： 孙泽宇 教授

专业领域： 计算机技术

学位类别： 电子信息硕士

2024年06月

# 摘要

自动机器学习（Automated Machine Learning, AutoML）作为一种简化机器学习（Machine Learning, ML）模型生成流程的工具，能够减少人类专家在模型生成过程中的参与程度。利用知识库辅助 AutoML 可以结合先验知识且通过自动化的方法优化模型超参数、调整机器学习管道配置，从而生成高精度机器学习模型。但在跨领域任务中，由于不同领域的数据分布和特征存在差异，导致 AutoML 缺乏领域相关的通用性超参数和管道选择的决策知识。知识图谱（Knowledge Graph, KG）作为图结构的知识库，相较于基于本体的静态数据知识积累，其丰富的实体和关系能表征 AutoML 历史训练过程的数据集和超参数等，有效地连接不同领域的任务，实现元数据的融合和共享，为新的数据集任务提供超参数和管道配置的有效参考知识。针对 AutoML 中跨领域任务的超参数和管道配置的选择缺乏先验知识指导，导致模型的最终性能不够理想的问题，进行如下研究：

（1）针对自动机器学习在跨领域数据集任务中的超参数优化问题，提出了一种基于元学习知识图谱的超参数推荐方法，该方法构建并训练了一个基于知识图谱的超参数推荐指导模型（KGHPO），该模型将包含了不同领域数据集、任务、算法和超参数等元数据信息的知识图谱作为有效知识支撑，利用知识图谱嵌入技术将超参数优化问题转化为图谱中实体节点和关系的挖掘问题，将实体和关系映射到连续的向量空间中，通过计算向量之间的距离获得实体节点的相似性，从而捕捉数据集和超参数节点之间的语义关系，可以深入探索和研究自动机器学习中不同领域任务的关联关系。利用图神经网络学习向量之间的关系和模式，并通过多层网络的传播和聚合提取相关关系，引入注意力机制的计算增加对领域相关关系的优先级设定，为给定数据集找到相似度较高的任务实体，从中提炼出适合给定数据集的超参数组合元知识，从而在元知识的帮助下指导非专家用户完成超参数的选择工作。通过有无知识图谱推荐超参数元知识的对比实验，在不同的机器学习数据集上进行的准确率实验结果值高于没有知识图谱推荐情况下AutoML工具生成的性能结果，证明所提方法优于传统自动机器学习工具生成的模型性能。

（2）针对当前AutoML工具在训练模型过程中管道的全局优化这一问题，提出了一种基于知识图谱的遗传算法管道选择方法（GA-AutoML-PL）。对TPOT（基于树的管道优化工具）中遗传算法逐步优化管道配置进行改进，将TPOT的随机生成个体改进为利用知识图谱推荐的领域相关优先的几组候选管道。由于模型生成过程中每一个步骤都有多个不同的解决方案，所提方法利用知识图

谱的元知识对管道中每个步骤的可行方案进行推荐，帮助生成遗传算法的初始种群，使得初始种群中的个体更有可能包含问题的优质解，从而实现遗传算法更快地收敛到全局最优解，通过遗传算法的选择、交叉和变异等操作，模拟不同管道之间的组合和进化过程，通过定义适应度函数选择表现更好的个体进行多轮遗传操作，最终保留并输出适应度最高的个体，即自动机器学习中的最优管道配置。从主流机器学习数据集上进行的对比实验结果来看，在其中四个数据集上得到的Accuracy值相较于改进前的TPOT工具提高了1-2个百分点，其中在Tic-tac-toe数据集上提高了5个百分点，证明了所提方法在某些场景下具有更优的效果。

关键词：自动机器学习；超参数推荐；管道选择；知识图谱；遗传算法

论文类型：研究类

选题来源：其他

# ABSTRACT

Automated Machine Learning (AutoML) is a tool that simplifies the Machine Learning (ML) model generation process by reducing the involvement of human experts in the model generation process. Using knowledge base-assisted AutoML can generate highly accurate machine learning models by combining a priori knowledge and optimizing model hyperparameters and adjusting machine learning pipeline configurations in an automated way. However, in cross-domain tasks, due to the differences in data distribution and features of different domains, AutoML lacks domain-related generic hyperparameters and decision knowledge for pipeline selection. Knowledge Graph (KG), as a graph-structured knowledge base, can characterize the datasets and hyperparameters of AutoML's historical training process, etc., with its rich entities and relationships, as compared to ontology-based knowledge accumulation of static data, effectively connecting tasks in different domains, realizing metadata fusion and sharing, and provide effective reference knowledge of hyperparameters and pipeline configuration for new dataset tasks. To address the lack of a priori knowledge to guide the selection of hyperparameters and pipeline configurations for cross-domain tasks in AutoML, which leads to unsatisfactory final performance of the model, the following research is conducted:

(1) Aiming at the hyper-parameter optimization problem of automatic machine learning in cross-domain dataset tasks, a hyper-parameter recommendation method based on meta-learning knowledge graph is proposed, which constructs and trains a hyper-parameter recommendation guidance model based on the knowledge graph (KGHPO), which takes the knowledge graph, which contains meta-data information about datasets, tasks, algorithms, and hyper-parameters in different domains, as an effective knowledge support. Using knowledge graph embedding technology to transform the hyperparameter optimization problem into a mining problem of entity nodes and relations in the graph, mapping entities and relations into a continuous vector space, obtaining the similarity of entity nodes by calculating the distance between vectors, and thus capturing the semantic relations between the dataset and hyperparameter nodes, which allows for the in-depth exploration and study of the associative relations of tasks in different domains in automatic machine learning. The graph neural network is utilized to learn the relationships and patterns between the

vectors and extract the correlations through the propagation and aggregation of the multilayer network, and the computation of the attention mechanism is introduced to increase the priority setting of the domain correlations, to find the task entities with higher similarity for a given dataset, from which the meta-knowledge of hyperparameter combinations that are suitable for a given dataset can be extracted, so as to guide the non-expert users to complete the hyper-parameter with the help of the meta-knowledge Selection. Through the comparison experiments with and without knowledge graph recommendation hyperparametric meta-knowledge, the accuracy experiments conducted on different machine learning datasets resulted in higher values than the performance results generated by AutoML tool without knowledge graph recommendation, which proves that the proposed method outperforms the performance of models generated by traditional automated machine learning tools.

(2) Aiming at the problem of global optimization of pipelines in the training model process of current AutoML tools, a genetic algorithm pipeline selection method based on knowledge graph (GA-AutoML-PL) is proposed. The genetic algorithm step-by-step optimization of pipeline configurations in TPOT (Tree-based Pipeline Optimization Tool) is improved by improving the randomly generated individuals of TPOT to several sets of candidate pipelines prioritized by domain relevance recommended using the knowledge graph. Since there are several different solutions for each step in the model generation process, the proposed method utilizes the meta-knowledge of the knowledge graph to recommend feasible solutions for each step in the pipeline, which helps to generate the initial population of the genetic algorithm, making it more likely that the individuals in the initial population will contain high-quality solutions to the problem, and thus realizing the genetic algorithm to converge to the global optimal solution faster, through the selection, crossover, and mutation of genetic algorithm operations such as selection, crossover and mutation, which simulate the combination and evolutionary process among different pipelines, and select better-performing individuals for multiple rounds of genetic operations by defining a fitness function, and ultimately retain and output the individual with the highest fitness, i.e., the optimal pipeline configuration in automatic machine learning. From the results of the comparison experiments conducted on mainstream machine learning datasets, the Accuracy values obtained on four of the datasets are improved by 1-2 percentage points compared to the pre-improvement TPOT tool, of which 5 percentage points are

improved on the Tic-tac-toe dataset, which proves that the proposed method has a better result in some scenarios.

KEY WORDS: Automated machine learning; Hyperparameter recommendations; Pipeline selection; Knowledge graph; Genetic algorithm

Dissertation type: Research

Subject source: Others

# 目录

# 第1章绪论 1

1.1 课题的研究背景及意义  
1.2 课题国内外研究现状 ..... 2

1.2.1 自动机器学习的研究现状 ..... 2  
1.2.2知识图谱推荐系统的研究现状 4  
1.2.3 结合知识图谱推荐和自动机器学习的研究现状 ..... 5

1.3 论文的主要研究内容 ..... 6  
1.4 论文结构安排 7

# 第2章 基本理论及技术 9

2.1 经典自动机器学习工具和框架 ..... 9

2.1.1 Auto-Weka 10  
2.1.2 Auto-Sklearn 11  
2.1.3 TPOT 11  
2.1.4 Autostacker 12  
2.1.5 ATM 13

2.2 注意力机制 ..... 14  
2.3 基于图神经网络的推荐融合 17  
2.4 遗传算法 ..... 20  
2.5 本章小结 ..... 23

# 第3章 基于元学习知识图谱的超参数推荐 25

3.1 引言 25  
3.2相关工作 27

3.2.1 自动机器学习的知识图谱构建 ..... 27  
3.2.2 融合注意力机制的知识图谱推荐 31

# 3.3 基于知识图谱的超参数推荐指导模型(KGHPO) 32

3.3.1 实体节点的映射 32  
3.3.2 模型设计及架构 34  
3.3.3 损失函数的设置 37

# 3.4 实验验证及分析 38

3.4.1 数据集介绍 38  
3.4.2 评价指标和对比模型 ..... 40  
3.4.3 实验设置 41  
3.4.4知识图谱TOP-K推荐实验结果及分析 41  
3.4.5 与经典 AutoML 工具对比实验结果及分析 ..... 45

3.5 本章小结 ..... 48

第4章 基于元学习知识图谱的管道选择 49

4.1 引言 49  
4.2 预备知识 ..... 50

4.2.1 自动机器学习的管道选择 50  
4.2.2 遗传算法优化原理 ..... 51

4.3 基于知识图谱的遗传算法管道选择(GA-AutoML-PL) ..... 53

4.3.1 算法对比描述 ..... 53  
4.3.2 算法流程设计 55  
4.3.3 遗传算法个体表示 ..... 56  
4.3.4 适应度评估函数 ..... 57

4.4 实验验证及分析 ..... 57

4.4.1 数据集介绍 ..... 57  
4.4.2 评价指标和对比模型 ..... 58  
4.4.3 实验设置 58  
4.4.4 GA-AutoML-PL 方法在数据集上的实验结果及分析 ..... 61  
4.4.5 GA-AutoML-PL 方法和 TPOT 在更多数据集上的对比分析 62

4.5 本章小结 64

第5章 结论 65

5.1 研究总结 65  
5.2 未来展望 66

参考文献 67

# 第1章 绪论

# 1.1 课题的研究背景及意义

在大数据快速发展的同时，机器学习（ML）技术已经深入渗透到众多领域，可以从数据中提取有用的信息进行预测和分析。自动机器学习（AutoML）将机器学习技术应用于现实问题，利用算法和计算机技术实现端到端流程的自动化，帮助用户快速构建高质量的机器学习模型同时显著减轻人工处理的工作负担，能够提升生成模型的效率和准确性，并增强其泛化能力。然而，在处理不同领域的数据集时，由于可选的算法种类繁多，在特定的机器学习场景下，为数据集和任务挑选恰当的超参数和配置合适的管道，无疑是一项艰巨的任务。其中，在机器学习模型的训练之前，超参数的预先设定是至关重要的环节，这些参数在模型训练之前必须被精心选择和配置，不能通过训练过程本身来学习，而是需要通过专家经验或特定算法进行设定，这些超参数在调控模型复杂度方面发挥着关键作用，例如神经网络的层数和每层的神经元数量控制模型的复杂度，复杂度过低的模型可能无法充分学习数据的特征，导致欠拟合，而复杂度过高的模型容易在训练数据上表现良好但在测试数据集上表现较差，即过拟合。通过调整超参数的设置可以最大化模型的预测和分类的精度及准确性。除超参数之外，管道的选择涉及预处理步骤、特征选择方法、模型类型等多个环节，这些环节的组合决定了模型最终的学习效果和预测精度和准确性。目前的一些自动机器学习工具通常使用预设的超参数搜索策略，并且一种自动机器学习工具使用特定的算法库，容易造成技术锁定，从而无法处理多个领域所有可能的情况和任务，对于一些领域的数据集或任务可能需要手动调整超参数才能获得最佳性能。

专家经验较机器学习而言在超参数设置上具备更高的准确性，但其效率却大打折扣，并且持续学习新的技术和方法对模型的不断更新尤为重要。借助知识图谱这一图结构的知识库，能够系统地将模型的超参数值等进行高效记录与存储，从而实现对模型训练历史的精准追溯与复用，进一步改善模型的性能。在推荐系统中，融入知识图谱作为辅助信息，能够有效解决数据稀疏和冷启动问题，显著提升推荐准确性，并增强推荐结果的可解释性，从而提升用户体验和系统性能。通过基于自动机器学习的知识图谱，为给定的数据集推荐与其具有相似属性信息的任务所设置的超参数值和管道配置，实现依据知识经验选择的高准确性优势与跨数据集和跨任务间的通用性价值。同时知识图谱还可以为给定的数据集和任务推荐领域优先的候选机器学习管道配置作为遗传算法的初始个体进行最优管道选择。

综上所述，利用基于自动机器学习的知识图谱作为知识参考，为给定数据集和任务推荐相似属性任务的超参数值设置和管道配置，可以实现在减少人工干预的前提下还能够利用专家的专业知识来优化超参数设置和管道选择的配置，为优化自动机器学习生成模型的预测准确性贡献一份价值。

# 1.2 课题国内外研究现状

# 1.2.1 自动机器学习的研究现状

大数据时代的到来使得机器学习在各个领域的应用越来越广泛，然而由于传统的机器学习过程中对超参数的设置和特征工程等步骤需要大量的人工干预和调整，这使得非专业人士难以充分利用机器学习的优势。为了解决这一问题，自动机器学习（AutoML）[1]的概念被提出，致力于通过开发自动化工具和方法，以降低机器学习的技术门槛，让更多的人能够轻松地构建高性能的模型，Alamin等人[2]介绍了AutoML旨在通过自动执行ML管道中的许多重复性任务，包括数据的收集与预处理、特征工程、模型设计、超参数配置优化和模型评估，来实现ML开发向非领域专家普及。AutoML的历史可以追溯到1990年代，当时的研究者开始研究如何自动化地选择合适的机器学习算法。在2000年代，随着机器学习算法的增多和数据集的规模扩大，自动机器学习的需求逐渐增加。2010年代是AutoML的快速发展期，随着大数据时代的到来，自动机器学习的需求更加迫切，许多研究机构和企业开始关注自动机器学习的问题，2017年Google推出了革命性的AutoML系统，它能够自主设计深度神经网络，随后在2018年1月发布了首个产品Cloud AutoML，作为云服务对外开放。作为业内起步最早且技术最为成熟的自动机器学习系统，已经在多个领域展现了其卓越的效能。特别是在图像分类、机器翻译、文本分类等领域，该系统取得了显著的成就。此外，该系统支持迁移学习和超参数搜索等功能，为机器学习领域注入了新的活力。Zeng等人[3]提出了一个基于Google Cloud AutoML的实验性机器学习模型的非手工制作的神经网络，通过评估AutoML技术在全玻片图像中识别浸润性导管癌的可行性，并且通过精确召回率曲线下面积（AuPRC）测量的结果优于早期研究中报告的结果，证明了AutoML方法在医学领域的成熟性和可行性。

当前，随着人工智能技术的不断发展，AutoML 的算法和方法也在不断进步，更智能的搜索算法、更高效的调优策略不断涌现，使得 AutoML 更加强大和高效。同时，AutoML 的应用领域也在不断拓展，尤其在监督学习领域之外，如强化学习等领域。随着技术的进步和应用的拓展，AutoML 的发展前景广阔，个性化定制、模型解释性等方向逐渐成为研究重点，以满足更多应用场景的需求。

研究者们不断致力于发掘更为高效的超参数优化技术，其中贝叶斯优化、遗传算法、进化算法、网格搜索[4]等作为前沿方法，帮助自动发现最佳模型的超参数，提高模型性能。Shahriari等人[5]介绍了贝叶斯优化作为一种高效的设计选择联合优化工具，其应用日趋广泛，同时能够实现更大的自动化以提高产品质量和人力生产力，作者同时考虑了许多用于构建贝叶斯优化系统的设计决策并调查了这些方法的成功应用。Ryan等人[6]介绍了用于近似贝叶斯效用函数后验分布的计算方法，以及计算贝叶斯效用函数的方法和用于寻找最佳设计的搜索算法。Sourabh等人[7]讨论了遗传算法及其变体的应用以及在各个研究领域的适用性，证明交叉、突变和选择等遗传算子在缓解早熟收敛中的作用并且得到了广泛的研究，提供了遗传算法的研究来源以及各个组成部分的信息。Cao等人[8]围绕遗传编程特征合成的理念，通过非超参数优化的手段来优化 TPOT 工具生成的管道，利用新特征的合成进行数据预处理，让种群在不断进化迭代中找到最优目标，以达到对自动机器学习工具 TPOT 所搜索到的机器学习管道进一步优化性能的目的。Yang等人[9]提出一种基于网格的进化算法（GrEA）来解决多目标优化问题，利用基于网格方法的潜力，增强对最优解的选择压力并确保解决方案分布的广泛性与均匀性，通过参数化研究解释了网格中参数的有趣见解，为不同特征的问题指出了有用的值。Ali等人[10]使用机器学习模型支持向量机，并使用蚁蜂群算法、遗传算法、鲸鱼优化算法和粒子群优化对支持向量机进行优化，并进行了计算复杂度比较来确定最有效的超参数优化策略。针对神经网络结构（NAS）[11]，研究者们致力于自动搜索最优网络架构，通过强化学习、进化算法等方法，实现针对特定任务的最佳神经网络结构发现。He Xin等人[12]对 AutoML 研究进行了详细和系统的回顾，比较了现有的 NAS 算法在不同数据集上的性能和效率并讨论了 NAS 的不同研究方向。迁移学习和元学习这两个领域对于自动化机器学习的研究至关重要，迁移学习[13]利用相关任务的知识来提升目标任务的性能，而元学习则关注于从多个任务中学习，以快速适应新任务。

市场上涌现的诸多AutoML工具和框架，如Auto-sklearn、TPOT、H2O.ai和Microsoft的Azure AutoML等，这些工具帮助用户简化模型构建流程。Matthias等人[14]引入了基于scikit-learn的强大的新AutoML系统Auto-Sklearn，除了执行必要的数据预处理之外，还能从类似数据集上表现优异的模型中学习，并在优化过程中自动构建性能最佳的模型集合，通过元学习（Meta-learning）对参数配置过程优化，从而确保跨数据集的泛化能力和性能优化。Nick E等人[15]提出了AutoGluon-Tabular，聚焦于如何更有效地集成多个模型，并通过堆叠这些模型形成多层结构来优化模型的预测能力。Frank H等人[16]提出了Auto-WEKA，解决

了算法选择和超参数优化的组合问题，还解决了使用贝叶斯优化的问题，致力于帮助非专业用户更有效地识别适合其应用程序的 ML 算法和超参数设置。处理多模态数据和多任务学习[17]是近期研究的热点，因为现实世界中的数据越来越复杂，自动机器学习需要适应这些复杂性，并能够处理多个领域不同类型的数据和任务，AutoML 领域在不断创新和进步，为更广泛的用户提供更方便、高效和准确的机器学习解决方案。

总的来说，自动机器学习在模型选择、超参数优化等方面打破了固有的研究思维，在日益丰富的数据资源中减少了人工干预和手动操作的成本，成为未来机器学习领域的重要发展方向，但是目前的自动机器学习更多关注模型及超参数的搜索技术，没有充分利用领域相关的通用性决策知识来提高生成模型的性能。

# 1.2.2 知识图谱推荐系统的研究现状

传统的推荐系统通常依赖于用户的历史行为数据来生成推荐结果，但这种方法在数据稀疏和冷启动等问题上存在一定的局限性。而知识图谱（KG）作为一种异质图的辅助信息，现实世界中的复杂事物和关联可以通过实体化的方式加以具象化，进而构建出直观且易于理解的知识图谱，可以有多种不同类型的节点和关系且具有很强的信息表达能力，能够更准确地捕捉实体和实体之间的关联关系，从而进行更精确的个性化推荐。

将知识图谱作为辅助信息融入推荐系统中，已被证实为显著提升推荐准确性的有效策略，其对于优化用户体验和增强系统性能具有显著贡献。黄平等人[18]提出了基于知识图谱和注意力机制的推荐模型，将用户和项目特征与知识图谱的实体结合，通过将用户和项目特征向量共同输入多层感知机（MLP）来计算交互概率从而实现推荐。电子科技大学的惠孚等人[19]提出一种结合知识图谱与注意力机制的推荐方法，通过项目与实体对齐，构建包含多层结构的推荐模型，该模型能够高效融合特征并生成推荐候选集，从而满足各类内容的个性化推荐需求。

知识图谱嵌入（KGE）[20]技术旨在从知识库中学习实体与关系的低维嵌入表示，以实现对知识库的高效存储与推理，把KG中的多种实体类型、关系类型和语义结构表示为低维向量输入到机器学习模型中来实现更高效的计算，并且获得更为可靠的推荐结果。近几年随着神经网络的兴起，出现了利用神经网络解决KGE问题的模型[21]，包括ConvE、CapsE等。王文湛等人[22]利用知识图谱嵌入的方法引入外部知识，将节点和关系映射成连续向量，得到每个节点和关系的嵌入向量进行汇总，证明了外部知识的引入对于模型识别是有效的。唐宏等人[23]提出一种将知识图谱作为辅助信息进行嵌入的模型，结合深度学习中的神经网络及注意力机制生成用户自适应表示，在电影领域数据集进行仿真验证，用其结果

表明所提模型进行TOP-K推荐具有更好的性能。

图神经网络（GNN）作为一种深度学习模型，能够用于处理图形数据并且很好地捕获和利用图形数据中的复杂关系，一些图神经网络模型不仅能够学习节点的表示还可以进行知识的推理和预测，因此在知识图谱推荐中具有特别的优势[24]。当前大部分关于 GNN 推荐系统的研究主要聚焦于图卷积网络（Graph Convolutional Network，GCN）[25]这一分支领域，致力于挖掘图结构数据的深层次信息提升推荐性能。吴国栋等人[26]针对现有推荐方法没有充分运用相关特征信息导致推荐效果不理想的问题，对知识图谱增强的图神经网络推荐进行了研究，通过引入作为图结构的知识图谱，并运用图神经网络技术对其进行深度处理与分析实现个性化推荐。刘欢等人[27]通过引入影响因子优化邻居节点特征权重的聚合过程，实现了对知识图谱结构与语义信息的深度学习，有效将知识图谱与图神经网络推荐模型结合并从中挖掘用户实体，从而提升推荐结果的多样性。

综上所述，研究者对知识图谱推荐系统已经做了一些探索和工作，但是基于知识图谱作为知识库为自动机器学习领域推荐技术上的先验决策知识仍然研究较少，具有更广阔的研究空间。

# 1.2.3 结合知识图谱推荐和自动机器学习的研究现状

近几年自动机器学习领域快速发展，同时也伴随着海量领域数据的产生，对于该领域数据的挖掘工作较少并且缺乏深入的探索和研究，因此，通过构建自动机器学习的知识图谱来挖掘其实体及其关联关系进行分析和利用，可以深入探索和研究自动机器学习中数据的价值。

在自动机器学习中，知识图谱（KG）可以用于改进各种任务，如分类、聚类、推荐和异常检测等。例如，在分类任务中，可以使用知识图谱来提取与分类任务相关的特征，并使用这些特征来训练分类器。在聚类任务中，KG可以发现相似的实体或关系并将它们聚类在一起。在推荐任务中，KG中的信息可以生成更加个性化和可解释的推荐结果。在异常检测任务中，可以通过比较知识图谱中的实体和关系与模型中的预测结果来发现异常情况。李鹏宇等人[28]提出了一种基于知识图谱和自动机器学习的软件缺陷预测方法，实现知识图谱推荐优质软件缺陷预测模型作为自动化搜索的热启动输入条件，根据不同的软件缺陷预测评价指标，优化不同最佳的模型结构。曹先帅等人[29]针对机器学习领域丰富的算法资源存在的信息过载问题，通过挖掘机器学习领域知识构建了机器学习知识图谱并依托该知识图谱进行精确的机器学习算法推荐，为给定机器学习场景推荐合适的算法。王春楠等人[30]针对现有自动机器学习算法没能充分利用相关知识提高算法性能的问题，提出将知识融入自动机器学习技术中，并针对超参数优化、算

法选择与超参数调优联合及神经架构自动搜索等关键问题，设计了高效的知识驱动算法，从而充分利用相关知识优化算法性能。

综上所述，研究者结合知识图谱推荐和自动机器学习已经做了一些研究工作，但在自动机器学习跨领域任务中，由于不同领域的数据特性、问题定义和业务需求存在差异，传统的超参数和管道选择方法往往难以直接应用，缺乏领域相关的通用性超参数和管道选择的决策知识，因此本文将基于知识图谱展开对领域相关的通用性超参数和管道选择的研究。提出一种基于元学习知识图谱的超参数推荐方法，该方法构建并训练了一个基于知识图谱的超参数推荐指导模型（KGHPO），具体而言，本文将首先构建一个涵盖多个领域的综合知识图谱，其中不仅包括各个领域数据集的数据特征、模型表现等信息，还包括领域间的关联性和相似性等知识，然后利用这个知识图谱，通过图嵌入、图神经网络等技术，挖掘出领域间通用的超参数设置和管道模式。在超参数优化设置方面，本文通过分析不同领域下相同或相似任务的超参数表现，发现其中的规律和趋势，并据此生成领域相关的通用性超参数推荐，同时考虑领域间的差异性，通过调整超参数的取值范围或优先级等方式实现跨领域的超参数自适应。在管道的全局优化方面，提出一种基于知识图谱的遗传算法管道选择方法（GA-AutoML-PL），本文根据知识图谱中的领域间关联性和相似性，将各种常见的数据预处理方式、特征工程、模型选择等相关技术进行推荐，然后根据当前领域数据集任务的具体需求和数据特性，通过遗传算法进行组合选优。

# 1.3 论文的主要研究内容

本文围绕基于元学习知识图谱的推荐对自动机器学习中的超参数优化和管道全局优化进行了研究，通过元学习知识图谱的实体和关系表征自动机器学习中历史训练的元数据，为跨领域数据集和任务提供通用性的元知识参考，采用元知识指导思想优化超参数和管道的选择，从而提升自动机器学习生成模型的预测性能。

（1）针对跨领域数据集任务的超参数优化，目前的自动机器学习更多关注模型及超参数的搜索技术，没有充分利用领域相关的通用性决策知识来提高生成模型的性能。本研究通过构建一个自动机器学习的知识图谱，旨在通过知识图谱对多个领域的自动机器学习任务进行集成，对不同领域的数据集、任务、算法和超参数等元数据建立对应实体及其关联关系作为有效知识支撑。利用知识图谱嵌入技术捕捉数据集实体和超参数实体之间的语义关系，引入融合注意力机制的图神经网络优化节点嵌入表示，增加对领域相关关系的优先级设定，动态调整领域相关的权重大小，为给定数据集找到相似度较高的任务实体，从中提炼出适合给

定数据集的超参数组合元知识，从而为非专家用户在参考性元知识的指导下选择更适合数据集任务的超参数，并通过知识图谱的有效性实验对所提方法进行验证。

（2）针对AutoML工具训练模型过程中管道的全局优化，目前的AutoML工具在训练模型全流程的管道时受到实现方式和算法选择的限制，本研究通过元学习知识图谱推荐领域相关优先的几组候选管道，使得几组管道中包含了每个步骤的多个不同解决方案提供更多优质解的可能性，将其作为初始种群，利用遗传算法全局优化的思想，通过选择、交叉和变异等操作模拟不同管道之间的组合和进化过程，通过定义适应度函数选择表现最好的管道。通过和传统AutoML工具进行对比实验，对所提方法基于知识图谱的元知识是否达到全局优化的有效性进行验证，从而达到对自动机器学习性能优化的目的。

# 1.4 论文结构安排

本文内容共分为五个章节，各章节内容将依次展开论述：

第一章，绪论。本章节对本课题的研究背景及其深远意义进行了简明扼要的介绍与分析，总结了自动机器学习、知识图谱推荐系统以及结合知识图谱推荐和自动机器学习的研究现状，接着简要地说明了本课题的主要研究内容，最后对论文结构进行了概述。

第二章，基本理论及技术。本章介绍了几种经典自动机器学习的相关工具和框架：Auto-Weka、Auto-Sklearn、TPOT、Autostacker 和 ATM。此外，在该章节还介绍了注意力机制、基于图神经网络的推荐融合和遗传算法的相关理论。

第三章，基于元学习知识图谱的超参数推荐。本章首先简要介绍了两个相关工作：自动机器学习领域的知识图谱构建和融合注意力机制的知识图谱推荐模型。然后详细介绍了本文提出的基于知识图谱的超参数推荐指导模型（KGHPO），给出了该模型的实体节点映射、模型设计及架构、损失函数的设置，还做了相关的实验，证明了所提方法的有效性。

第四章，基于元学习知识图谱的管道选择。本章首先简要介绍了相关知识储备：自动机器学习的管道选择和遗传算法优化原理。接着详细介绍了本文提出的基于知识图谱的遗传算法管道选择方法（GA-AutoML-PL），介绍了该方法的算法对比描述、算法流程设计、遗传算法个体表示、适应度评估函数。最后在相关的数据集上做了有效性验证以及相关的对比实验，结果表明所提方法是可行且有效的。

第五章，结论。本章节对全文进行了精炼的总结与前瞻性的展望，着重概括了本论文的主要创新点及其潜在价值，并对下一步工作进行了描述。

# 第2章 基本理论及技术

# 2.1 经典自动机器学习工具和框架

不像传统机器学习在数据集中拟合一个模型那样简单，自动机器学习研究的核心在于自动化地执行机器学习流程中的关键步骤，包括特征工程、模型选择和超参数调优，以实现机器学习管道的高效化。其中大多数AutoML框架使用的固定ML管道如图2-1所示，有效简化了AI学者和工程师手动调整网络结构及超参数的复杂过程。AutoML的通用结构如图2-2所示，虽然多数AutoML框架的类型各不相同，但是优化器与评估器作为AutoML框架的关键构成部分，共同支撑着自动机器学习流程的高效运行，并且在这些组件的基础之上实现候选超参数生成、函数评估和反馈的迭代优化的过程。

![](images/3307a64029077db093e6e153960740d0ca3c88eb17a081cdd7f899cb84e306cc.jpg)  
图2-1大多数AutoML框架使用的固定ML管道

![](images/6c90ba9cbddabc2b1fdd3e2fa0699256b1144bff050e681e896689e22b6c5255.jpg)  
Fig. 2-1 Fixed ML pipeline used by most AutoML frameworks  
图2-2通用AutoML框架示意图  
Fig. 2-2 Schematic diagram of the generic AutoML framework

AutoML的核心目标在于通过自动化来高效应用机器学习算法，从而提升模型构建和优化的效率。若给定ML算法集合  $A = \{A_{1},A_{2},\dots ,A_{n}\}$  和超参数空间  $\Lambda = \{\lambda_1,\lambda_2,\ldots ,\lambda_n\}$ ，AutoML旨在寻找最优模型  $A^{*}$  和最佳超参数  $\lambda^{*}$ ，从而将损失函数  $\mathcal{L}$  降到最低，为实现这一目标，一般做法是将数据集  $D$  按一定比例分成训练集 $D_{train}$  和验证集  $D_{test}$  。其中，训练集被用于模型训练以优化模型参数，而验证集则用于评估模型性能，通过预测其中的数据解得  $\mathcal{L}$ ，公式（2-1）表示AutoML优化目标的定义。

$$
A ^ {*}, \lambda^ {*} \in \operatorname * {a r g m i n} _ {A _ {j} \in A, \lambda \in \Lambda} \frac {1}{k} \sum_ {i = 1} ^ {k} \mathcal {L} \left(A _ {j}, \lambda , D _ {\text {t r a i n}} ^ {i}, D _ {\text {t e s t}} ^ {i}\right) \tag {2-1}
$$

本文选择对 Auto-Weka、Auto-Sklearn、TPOT、Autostacker、ATM 的开源框架深入分析，选择的原因有 1. 它们提供了 Python API 接口，便于集成和定制，Windows 系统下提供该软件的免费试用版，供用户体验使用；2. 无需具备深入的数据知识背景、无需指定模型和超参数搜索范围，用户只需要提供数据集，即可实现模型训练的自动化。

# 2.1.1 Auto-Weka

Auto-Weka[31]开创性地运用贝叶斯优化技术，实现了高度参数化机器学习框架的自动化实例过程，它建立在Weka[32]之上，使用的是基于序列模型优化器SMAC[33]以及贝叶斯优化程序TPE来解决算法选择和超参数优化（CASH）的艰巨问题，通过贝叶斯优化技术迭代地建立算法、超参数的模型，并利用这些模型来识别空间中值得研究的新点。Auto-Weka这个自动机器学习工具利用了Weka中的所有学习算法，并且使得非专家可以更容易地为给定的应用程序场景构建高质量的分类器，该工具往往要优于标准算法选择和超参数优化方法，特别是在大型数据集上。

其中，若给定一个学习算法的集合  $\mathcal{A}$  以及有限数量的训练数据  $D = \{(x_{1}, y_{1}), \ldots, \{(x_{n}, y_{n})\}$ ，模型选择的目标是确定最具泛化性能的算法  $A^{*} \in \mathcal{A}$ 。将 D 分解为不相交的训练集和验证集  $D_{train}^{(i)}$  和  $D_{valid}^{(i)}$ ，通过将  $A^{*}$  应用于  $D_{train}^{(i)}$  学习算法  $f_{i}$ ，并在  $D_{valid}^{(i)}$  评估这些函数的预测性能来评估泛化性能。这样模型选择问题可以写成如公式（2-2）所示：

$$
A ^ {*} \in \underset {A \in \mathcal {A}} {\operatorname {a r g m i n}} \frac {1}{k} \sum_ {i = 1} ^ {k} \mathcal {L} (A, D _ {\text {t r a i n}} ^ {(i)}, D _ {\text {v a l i d}} ^ {(i)}) \tag {2-2}
$$

其中  $\mathcal{L}(A, D_{train}^{(i)}, D_{valid}^{(i)})$  是  $A$  在  $D_{train}^{(i)}$  训练和在  $D_{valid}^{(i)}$  上评估得到的损失。

优化学习算法A的超参数  $\lambda \in \Lambda$  的问题与模型选择相似，但关键差异在于超

参数的连续性、高维空间特性及其设置间的相关结构，这些特性为优化过程提供了额外的利用空间。给定  $\mathrm{n}$  个超参数  $\lambda_{1},\ldots ,\lambda_{n}$  及其所属域  $\Lambda_{1},\ldots ,\Lambda_{n}$ ，超参数空间  $\Lambda$  是这些域的叉积的子集： $\Lambda \in \Lambda_1\times \dots \times \Lambda_n$ 。超参数优化问题可以写成如公式（2-3）所示：

$$
\lambda^ {*} \in \min  _ {\lambda \in \Lambda} \frac {1}{k} \sum_ {i = 1} ^ {k} \mathcal {L} \left(A _ {\lambda}, D _ {\text {t r a i n}} ^ {(i)}, D _ {\text {v a l i d}} ^ {(i)}\right) \tag {2-3}
$$

给定一组算法  $\mathcal{A} = \{\mathrm{A}^{(1)},\dots ,\mathrm{A}^{(\mathrm{k})}\}$  及其相关的超参数空间  $\Lambda^{(1)},\dots ,\Lambda^{(\mathrm{k})}$ , 将组合算法选择和超参数优化问题（CASH）定义为公式（2-4）所示:

$$
A _ {\lambda^ {*}} ^ {*} \in \min  _ {A ^ {(j)} \in \mathcal {A}, \lambda \in \Lambda^ {(j)}} \frac {1}{k} \sum_ {i = 1} ^ {k} \mathcal {L} \left(A _ {\lambda} ^ {(j)}, D _ {\text {t r a i n}} ^ {(i)}, D _ {\text {v a l i d}} ^ {(i)}\right) \tag {2-4}
$$

# 2.1.2 Auto-Sklearn

Auto-Sklearn[34]在 Auto-Weka 的基础之上进行扩展构建组合算法和超参数优化问题，选择 Scikit-learn[35]作为基础 ML 框架，采用贝叶斯搜索优化机器学习管道中的数据预处理、特征预处理及分类器，借助元学习[36]技术初始化算法和超参数，最终通过集成学习整合多个管道形成完整模型，其框架如图 2-3 所示。在 Auto-Weka 中，评估具有五个组件的集成的性能需要构建和评估五个模型，相比之下，在 Auto-Sklearn 中，集成基本上是免费的，并且可以在优化过程中混合和匹配在任意时间评估的模型。

![](images/9ebf0cd81fa85eaa475e13917ff494dd7d5fac757161e1aefa12deb002967a06.jpg)  
图2-3 Auto-Sklearn 框架示意图  
Fig. 2-3 Schematic diagram of Auto-Sklearn framework

# 2.1.3 TPOT

TPOT[37]借助遗传算法来构建特征预处理并且对管道进行建模，相较于传统的网格搜索方法，展现出显著的优势，是一种用于寻找和生成最佳数据科学管道

代码的工具，针对给定的问题领域自动设计和优化机器学习管道，其整体架构如图2-4所示。TPOT工具从Scikit-learn库中选择算法，并借助遗传编程技术，自动地设计并优化数据之间的转换和机器学习模型序列，进而提高监督学习数据集的建模性能，这种优化方法赋予该工具提供多样化管道的能力。

![](images/fdca608ba6c4cc64817057b91b3f6d74def508d7e2f20e065eb994c78d70f026.jpg)  
图2-4TPOT框架示意图  
Fig. 2-4 Schematic diagram of the TPOT framework

# 2.1.4 Autostacker

Autostacker 是一个基于进化算法的 AutoML 框架[38]，其机器学习流程的构建采用了层次叠加的方式，该框架涵盖了预处理、特征工程、算法和超参数等多个环节，旨在实现更高效的机器学习流程优化，而非单纯寻找最优流程，如图 2-5 所示。Autostacker 支持多种不同的 ML 库，如 TensorFlow、Pytorch、Scikit-learn 等，方便用户灵活选择不同的工具和技术，生成一个包含多个 ML 流程的集合。

![](images/dd4e02023a4e22b967f9763dcc5c30db05841f91bc1ad01c0eb6a11099193158.jpg)  
图2-5Autostacker框架示意图  
Fig. 2-5 Schematic diagram of Autostacker framework

# 2.1.5 ATM

Auto-Tune Models[39]（ATM）是一种多用户机器学习服务，可以托管在任何云或集群的分布式计算基础设施上，对于该框架的概述如图2-6所示，用于自动化分类建模和超参数调整，对于不同的多个数据集生成了多个分类器，并对这些分类器的结果进行了记录，涵盖了性能、模型和元信息等多方面的内容，且能够在错误发生时记录任何错误，可供未来参考或分析，并向用户提供用于预测的最终优化模型。对不同的AutoML技术进行集成并进行测试，可以说是一个在数百个数据集上训练的数十万个分类器组成的数据库存储库。

![](images/f13e5706b51fcfc461658eeb357168984cc746f8d1202f79a1a7a6f540fa0411.jpg)  
图2-6ATM系统概述图  
Fig. 2-6 ATM system overview diagram

不同于 Auto-Weka、Auto-Sklearn 和 TPOT，这三个 AutoML 框架都有自己专有的模型搜索、调优方法和一组超参数，而且是被开发在本地机器上运行的单用户系统，而不是在基于云的环境中进行的多用户系统。其次，这些框架并不跟踪当前状态，包括之前运行的实验、这些实验的结果和超参数等。而 ATM 中用户将其数据集上传到存储器中，并将其注册到 ModelHub 数据库中，ATM 工作人员查询 ModelHub 以获取运行分类器，并将结果报告给 ModelHub。

表2-1详细对比了上述自动机器学习框架在搜索优化ML流程和使用技术方面的差异。从结果中可以看出，现有的AutoML框架主要聚焦于ML流程中的特征增强、算法和超参数选择的搜索优化，其中SMAC贝叶斯优化算法和进化算法遗传编程GP为主要的配置空间搜索方法。同时，部分框架还结合元学习和集成学习技术，分别用于加快搜索优化进程和提升ML生成模型的性能。

表 2-1 AutoML 工具优化流程及方法技术应用的对比  
Tab. 2-1 Comparison of AutoML tool optimization process and method technology application  

<table><tr><td>AutoML
工具</td><td>强化
数据</td><td>强化
特征</td><td>超参
优化</td><td>方法
策略</td><td>评估
策略</td><td>元
学习</td><td>集成
学习</td></tr><tr><td>Auto-Weka</td><td>0</td><td>1</td><td>1</td><td>SMAC</td><td>CV</td><td>0</td><td>1</td></tr><tr><td>Auto-Sklearn</td><td>0</td><td>1</td><td>1</td><td>SMAC</td><td>CV</td><td>1</td><td>1</td></tr><tr><td>TPOT</td><td>0</td><td>1</td><td>1</td><td>GP</td><td>CV</td><td>0</td><td>0</td></tr><tr><td>Autostacker</td><td>0</td><td>1</td><td>1</td><td>GP</td><td>CV</td><td>0</td><td>1</td></tr><tr><td>ATM</td><td>0</td><td>1</td><td>1</td><td>Hybrid</td><td>CV</td><td>0</td><td>0</td></tr></table>

备注：“0”未使用该技术，“1”使用该技术，“Hybrid”混合开发技术，“CV”为交叉验证。

# 2.2 注意力机制

如今的推荐系统引入了知识图谱技术，因其包含丰富的信息内容并且信息之间有着很强的关联性，可以很大程度上解决传统推荐技术数据稀疏、冷启动和推荐内容单一的难题，而且随着对推荐算法的研究与探索，研究人员发现推荐模型中引入注意力机制可以得到更好的效果，接下来本节将简要阐述注意力机制的相关理论。

2014年Google[40]提出注意力机制（Attention Mechanism，AM），这是一种基于神经网络的模型设计想法，来源于对人类视觉注意力系统的研究。相较于传统的神经网络模型中的每个输入被平等对待，并且对于不同部分没有进行加权处理，注意力机制能够为输入的不同部分分配不同的权重，让模型处理输入序列的时候关注到最相关的部分，通常情况下，这种机制能在计算能力和资源受限制时，将计算资源分给更重要的任务。注意力机制可以被视作一种函数，该函数将查询向量 query 映射至由一系列键-值对（key-value）所构成的集合中，其抽象表达的处理过程如图2-7所示。

![](images/d485b54aa4fa796fbd02f5fdc1f603b0b98a0b76de5dafeda9f762ef5bc5ef7a.jpg)  
图2-7 注意力机制示意图  
Fig. 2-7 Schematic of the attention mechanism

其中，Query为目标target的一个元素，该集合中的每个元素均由<key=value>组成。最常见的注意力机制是基于Softmax函数的加权求和，首先，为了获取注意力数值，需计算查询向量与各个键向量之间的相似性，随后利用Softmax函数得到对应的权重系数，最后利用这些权重系数对值向量进行加权求和，从而得到所需的注意力数值。在计算相似性时，常采用点积、余弦相似性或多层感知机网络等方法。

为了计算注意力分布，需要给定输入向量  $X = [X_{1}, X_{2}, \ldots, X_{N}]$  来存储相关信息，确定变量  $i \in [1, n]$  以标识所选取信息在  $X$  中的位置，引入查询向量  $q$  用于查找特定的  $X_{i}$  信息，并利用注意力计算函数  $s(\cdot)$  来执行计算过程。 $s(\cdot)$  的形式如表 2-2 所示：

表 2-2 注意力计算函数  
Tab. 2-2 Attention computation function  

<table><tr><td>模型</td><td>公式</td></tr><tr><td>点积模型</td><td>s(xi,q) = xiTq</td></tr><tr><td>缩放点积模型</td><td>s(xi,q) = xiTq/√d</td></tr><tr><td>双线性模型</td><td>s(xi,q) = xiT Wq</td></tr><tr><td>加性模型</td><td>s(xi,q) = VT tanh (Wxi + Uq)</td></tr></table>

查询向量  $q$  和输入向量  $X_{i}$  为注意力计算函数  $s(\cdot)$  的输入，两者之间计算得出的相关性为注意力得分。利用 Softmax 函数对得分进行归一化处理，得出查询向量  $q$  对各个输入向量  $X_{i}$  的注意力权重分布，如公式（2-5）所示：

$$
a _ {i} = \operatorname {S o f t m a x} \left(s \left(x _ {i}, q\right)\right) = \frac {\exp (s \left(x _ {i} , q\right))}{\sum_ {i = 1} ^ {n} \exp (s \left(x _ {i} , q\right))} \tag {2-5}
$$

在多分类问题中常使用 Softmax 函数，在经过 Softmax 处理之后，数值的取值范围变为（0，1）来表示每个分类结果的概率值，基于概率值使得模型能够确定最佳的预测目标。以注意力分布  $a_{i}$  作为权重，对各个向量进行加权求和计算，最终得到一个综合的注意力值，如公式（2-6）所示：

$$
\operatorname {A t t e n t i o n} (X, q) = \sum_ {i = 1} ^ {n} a _ {i} x _ {i} \tag {2-6}
$$

综上所述，一个普通注意力值的计算过程如图2-8所示：

![](images/352af1e826a6848b69c3a5b521003ad226fec6d67f705f70e97c82a7acea3f7a.jpg)  
图2-8 普通注意力值的计算过程  
Fig. 2-8 Calculation process of common attention value

如果  $\mathrm{n}$  个输入数据通过键值对形式呈现, 那么通过给定查询向量  $q$  以及相应的键  $k_{i}$ , 公式 (2-7) 所示即为注意力权值的的计算公式:

$$
a _ {i} = \operatorname {S o f t m a x} \left(s \left(k _ {i}, q\right)\right) = \frac {\exp \left(s \left(k _ {i} , q\right)\right)}{\sum_ {j = 1} ^ {n} \exp \left(s \left(k _ {j} , q\right)\right)} (i = 1, 2, \dots , n) \tag {2-7}
$$

利用注意力权重  $a_{i}$  对键值对中的值进行加权求和，从而获得一个综合的注意力值，如公式（2-8）所示：

$$
A t t e n t i o n ((K, V), q) = \sum_ {j = 1} ^ {n} a _ {j} v _ {j} (j = 1, 2, \dots , n) \tag {2-8}
$$

图2-9所示即为键值对注意力值的计算过程，可见，如果“键”“值”相同的时候，键值对注意力可以视为普通的注意力机制。

![](images/afe64c85af5ec8c4652a5a211f5c709715ffbbcb47ba4d64d880b30c9d3aed0f.jpg)  
图2-9 键值对注意力值的计算过程  
Fig. 2-9 Calculation process of attention value for key/value pairs

# 2.3 基于图神经网络的推荐融合

知识图谱是一种强大的知识网络结构，以三元组的形式进行构建，通过知识图谱对关系进行搜索和捕获能够更高效地获取潜在关系。多项研究证明在推荐系统中引入知识图谱作为外部辅助信息能够很大程度上提高推荐的准确性，它能够有效应对传统推荐系统面临的数据稀疏和冷启动挑战，为推荐算法提供了更为稳健和高效的解决方案。

目前基于知识图谱的推荐模型存在三种主要的融合方法，分别是基于路径的融合、基于嵌入的融合以及基于图神经网络的融合，本文基于第三种图神经网络的方法，通过学习 AutoML 领域知识图谱中实体的语义表示，捕捉用户-项目（数据集-超参数）之间的高阶关系，提高对于 AutoML 超参数的推荐性能。例如 Wang HW 等人[41]提出的 KGCN 模型，为生成物品的嵌入表示，首先将候选物品的远处邻居信息聚合至其近处邻居，最终再将这些信息汇总至物品本身。Wang X 等人提出的 KGAT 模型，为了建模用户与物品之间的高阶连接关系，构建了一个用户-物品图，并利用嵌入传播技术来捕捉这些关系，通过这种方式理解用户与物品之间复杂的交互，从而优化推荐结果[42]。

$\mathrm{GCN}^{[43]}$  是一种基于图的卷积神经网络，它通过持续聚合节点及其邻居的信息，学习并提取出节点的高层次特征表示，如公式（2-9）所示：

$$
h _ {v} ^ {l + 1} = \sigma \left(w _ {l + 1} \left(\sum_ {u \in N (v) \cup v} \frac {h _ {u} ^ {l}}{\sqrt {| | N (u) | | | | N (v) | |}}\right)\right) \tag {2-9}
$$

其中， $\left|\left|N(u)\right|\right|$ 、 $\left|\left|N(v)\right|\right|$  代表了节点  $u$  和节点  $v$  的度， $\sigma$  表示激活函数， $W_{l+1}$  表示第  $(l + 1)$  层线性转换的权重矩阵，因此，在聚合过程之中，邻居节点被赋予了不同的权重，如图 2-10 所示：

![](images/e01c4abfde57764b8f9f813c487b4147a894afe9fdf288b5e93a27dc145a2aa2.jpg)  
图2-10 GCN中邻居节点权重  
Fig. 2-10 Weights of neighbor nodes in GCN

KGCN（KG+GCN）推荐系统的知识图谱卷积神经网络，被提出用于捕捉知识图谱中实体之间的高阶结构接近度。给定一对候选用户  $u$  和项目  $v$  ，设  $\mathcal{N}(v)$  表示与  $v$  直接相连的实体集合， $r_{e_i, e_j}$  表示实体  $e_i$  和  $e_j$  之间的关系。使用函数  $g: \mathbb{R}^d \times \mathbb{R}^d \to \mathbb{R}$  （如内积）来计算用户与关系之间的得分，从而量化用户与实体间的关联强度，如公式（2-10）所示：

$$
\pi_ {r} ^ {u} = g (u, r) \tag {2-10}
$$

其中， $u \in \mathbb{R}^d$  和  $r \in \mathbb{R}^d$  分别是用户  $u$  和关系  $r$  的表示， $d$  表示维数。一般而言， $\pi_r^u$  表征了关系  $r$  对于用户  $u$  的重要性。例如，一个数据集可能对与其相似的数据集共享同一超参数有更多的潜在兴趣，而另一个数据集可能更关心相似数据集的类型。

为了有效表征项目  $v$  的拓扑邻近结构，计算了  $v$  邻域节点的线性组合，以捕捉其局部图结构的特征，如公式（2-11）所示：

$$
v _ {\mathcal {N} (\mathrm {v})} ^ {u} = \sum_ {e \in \mathcal {N} (\mathrm {v})} \tilde {\pi} _ {r _ {v, e}} ^ {u} e \tag {2-11}
$$

其中  $\tilde{\pi}_{r_{v,e}}^{u}$  是归一化用户关系得分，如公式（2-12）所示：

$$
\tilde {\pi} _ {r _ {v, e}} ^ {u} = \frac {\exp \left(\pi_ {r _ {v , e}} ^ {u}\right)}{\sum_ {e \in \mathcal {N} (\mathrm {v})} \exp \left(\pi_ {r _ {v , e}} ^ {u}\right)} \tag {2-12}
$$

KGCN 的框架如图 2-11 所示:

![](images/7bbce7ac674866745e558d785e7fb1aae30fb3828778f47a0c889fc6802e4d0b.jpg)  
图2-11KGCN框架图

![](images/7cdfa0249f308784f59a0862a4d1941587fffbdfc3046e501d68894ee67a3923.jpg)  
Fig. 2-11 The frame diagram of KGCN

图注意网络  $\mathrm{GAT}^{[44]}$  是一种基于空间的卷积图神经网络，相较于 GCN 不同的是，它创新地引入了注意力机制，通过区分邻居节点的权重并关注其变化，实现了对节点向量表示的精确更新，如公式（2-13）所示：

$$
h _ {v} ^ {l} = \sigma \left(\sum_ {u \in N (v) \cup v} a _ {v u} ^ {l} w _ {l} h _ {u} ^ {l - 1}\right) \tag {2-13}
$$

其中， $w_{l}$  表示的是第  $l$  层线性转换的参数矩阵， $a_{vu}^{l}$  代表节点  $v$  以及邻居节点  $u$  两者之间关系的注意力权重，如公式（2-14）所示：

$$
a _ {v u} ^ {l} = \operatorname {s o f t m a x} \left(g \left(a ^ {T} \left[ w ^ {l} h _ {v} ^ {l - 1} \right\vert \left\vert w ^ {l} h _ {u} ^ {l - 1} \right]\right)\right) \tag {2-14}
$$

$g(\cdot)$  表示激活函数，  $a$  表示可学习的参数，通过softmax函数，节点  $\mathcal{V}$  与其他节点的注意力权重被归一化，确保它们的总和为1，从而实现权重的有效分配。上述过程如图2-12所示：

![](images/e44d954e0ae009a04d9f4030c914ff299c63b48e72052ac6c8fd6e23e20d1ca3.jpg)  
图2-12GAT中邻居节点权重  
Fig. 2-12 Weights of neighbor nodes in GAT

# 2.4 遗传算法

在搜索过程中，基于种群的元启发式算法通过运用多个候选解决方案来保持种群的多样性，从而有效避免了解决方案陷入局部最优状态。其中，遗传算法（Genetic Algorithm，GA）作为元启发式算法的一种常见形式，源自对生物系统的计算机模拟研究。通过模拟自然选择和遗传机制中的复制、交叉和变异等现象，遗传算法实现了一种高效的随机全局搜索优化方法。

遗传操作中的核心步骤包括选择、交叉和变异，这些操作旨在筛选出对当前群体而言更接近目标函数的优秀个体，以确保其能够进入下一代并参与进一步的优化过程，对该过程不断迭代最终得到最优目标解[45]。表2-3首先介绍了在遗传算法中的常见专用学术名词。

表 2-3 遗传算法常见专用学术名词  
Tab. 2-3 Genetic algorithm common special academic terms  

<table><tr><td>常见名词</td><td>简介</td></tr><tr><td>个体(Individual)</td><td>目标解</td></tr><tr><td>染色体(Chromosome)</td><td>目标解编码</td></tr><tr><td>位串(Bit String)</td><td>个体的表示形式</td></tr><tr><td>基因(Gene)</td><td>表示个体的特征</td></tr><tr><td>适应度(Fitness)</td><td>目标解的评价函数值</td></tr></table>

对于实际的工程问题首先会转换为数学模型，其中遗传算法中的个体表示待优化的参数，然后利用编码机制，通过对个体进行映射得到相应的参数表现形式[46-47]。基本的遗传算法表示方法如下：  $SGA = (C, E, P_0, M, \Phi, \Gamma, \Psi, T)$

其中， $C$  代表个体的编码策略， $E$  用于评估个体的适应度， $P_0$  为初始种群， $M$  指定种群规模， $\Phi$ 、 $\Gamma$ 、和  $\Psi$  分别表示选择、交叉和变异操作，而  $T$  则定义了算法的终止条件。

其中，遗传操作的步骤如下：

# 1. 选择操作

选择操作基于个体的适应度值进行，旨在从旧种群中按一定概率筛选出表现优良的个体，进而组成新种群并繁衍下一代。以轮盘赌法为例，个体的选中概率与其适应度值  $f_{i}$  呈正比关系，通过公式（2-15）可计算出个体  $i$  在种群数  $M$  中的选中概率：

$$
P _ {i} = \frac {f _ {i}}{\sum_ {k = 1} ^ {M} f _ {k}} \tag {2-15}
$$

在确定个体选择概率后，通过生成[0,1]范围内的均匀随机数来选择参与交叉操作的个体。在选择过程中，概率较高的个体更有可能被多次选中，进而使其遗传基因在种群中得到扩展；相反，那些选择概率较低的个体，由于竞争力不足，更有可能面临被淘汰。

# 2. 交叉操作

交叉操作是通过从种群中随机选择两个个体，然后交换它们的染色体片段来组合遗传信息的过程，有效地将父代个体的优良特征传递给子代，进而生成具有新特性的个体。

在实际应用中，单点交叉算子因其高效性而备受青睐。该算子通过随机选定一个交叉点，在配对的染色体上执行基因交换，从而创造出新的遗传信息，其执行方式如图2-13所示：

![](images/3a053280b88a3a7c2c01574ca2cbfa76699ed80999e2432c759ad0ad597916c1.jpg)  
图2-13 单点交叉算子示意图  
Fig. 2-13 Flowchart of the single-point crossover operator

除了单点交叉算子外，还存在其他多种交叉算子：

(1) 均匀交叉。以相同的概率在配对的染色体基因序列上选择位置进行交叉, 从而生成全新的基因序列。  
(2) 双点交叉或多点交叉。通过随机在配对的染色体上设定两个或多个交叉点, 并执行相应的交叉运算, 可以改变染色体基因序列的遗传操作方式。  
(3) 算术交叉。采用线性组合的方式对配对的染色体进行交叉, 从而实现对染色体基因序列的改造。

# 3. 变异操作

变异操作旨在避免遗传算法陷入局部最优解，实际应用中常采用单点变异（位变异），通过改变基因序列中特定位的值（如将二进制编码中的0变为1，1变为0），引入新的遗传信息，该过程如图2-14所示：

![](images/bb91a48a2f741765a1a670053b4a03fb387a0fcefbae91bfda05bc2153bcbb8a.jpg)  
图2-14 变异操作图  
Fig. 2-14 Mutation operation graph

经过选择、交叉和变异等遗传操作，当前群体  $P(t)$  得以进化，生成包含更多优良个体特征的下一代群体  $P(t + 1)$ 。

# 4. 终止判断条件

在遗传算法中，常见的终止条件包括设置最大遗传代数、收敛阈值以及达到特定的目标函数值。

上述遗传算法的流程如图2-15所示：

![](images/c7cfe2a12b3d4f04206fa7e570de5c5df6cee7fd125223daa25ed30051e90f74.jpg)  
图2-15 遗传算法流程图  
Fig. 2-15 Flowchart of genetic algorithm

# 2.5 本章小结

在本章中，简要概述了本文所涉及的基础理论及相关技术，分别介绍了目前比较经典的自动机器学习工具和框架、注意力机制、基于图神经网络的推荐融合和遗传算法。在介绍经典自动机器学习工具和框架章节中，介绍了Auto-Weka、Auto-Sklearn、TPOT、Autostacker和ATM五种现实生活中应用较多的AutoML工具和框架并进行了比较。在基于图神经网络的推荐融合章节中介绍了用于处理图形数据的图卷积网络GCN、图卷积网络在知识图谱领域应用的知识图卷积网络KGCN和结合了知识图谱和图注意力机制的知识图谱注意力网络GAT。在遗传算法章节中，介绍了遗传算法在选择、交叉和变异时的一般操作过程。

# 第3章 基于元学习知识图谱的超参数推荐

# 3.1 引言

针对专家知识利用不足、超参数缺乏跨任务和跨数据集的通用性问题，在近几年里，出现了大量的自动模型选择和超参数调优算法和系统，更多的研究重点在于利用不同的算法提出新的AutoML工具和框架，每一个都声称在搜索空间的能力上比另一个更好，然而在利用这些工具的同时使得机器学习专家又迷失在一个巨大的选择空间中：应该使用哪种AutoML方法[48]，如何利用专家知识调整超参数。这无疑为相关领域的研究人员学习和使用带来了巨大的检索压力，同时造成了信息过载问题。设想通过模型推荐系统，利用建模各种技术之前在不同数据集上的性能表现，基于一个自动机器学习的知识图谱，该知识图谱包含了自动机器学习领域的主要实体、实体的属性以及实体之间的关系，例如自动机器学习领域的数据集、算法、任务和超参数等实体及其之间的关系，通过该知识图谱将其应用到下游的超参数推荐任务中提高推荐的准确性，将推荐的超参数应用在自动机器学习任务中，对有推荐超参数和无推荐超参数两种情况下的自动机器学习生成的模型预测准确性进行比较。

目前对基于知识图谱增强的推荐系统主要有如下研究：

1. 引入注意力机制的推荐。Wang等人[42]引入注意力机制对不同的尾实体重要性进行区分，进而对不同邻居实体节点的重要性进行区分，从而对高阶邻居进行建模，来挖掘更多的高阶邻居信息，该研究的显著优势在于对邻居节点影响的精细化处理，从而能够更精确地描绘用户与项目的嵌入表示。该研究提出的一种知识图谱注意力网络（KGAT）的整体框架如图3-1所示。荣沛等人[49]通过引入语义注意力机制来区分不同路径的重要性，有效避免了不相关实体的干扰，从而提升了推荐的准确性。Qu等人[50]基于对用户-项目的邻域信息的考虑，引入了双注意力网络对高阶邻域信息进行整合，其显著优势在于丰富了节点连通性的表示，进而有助于精准捕捉交互图中复杂的结构模式。  
2. 引入路径信息的推荐。Wang X 等人[51]基于对用户-项目交互信息背后意图的深入考虑，利用不同用户和项目之间的路径信息来建模用户意图，其优势在于有效识别用户意图和关系路径，进而提升推荐结果的可解释性。Sha 等人[52]基于不同路径信息的考量，深入挖掘用户-项目对之间的高阶子图，引入距离感知路径采样策略，通过构建并传播采样路径对应的子图，实现了对子图的路径划分，有效缓解了知识图谱传播中的噪声问题。

![](images/a314aa1c27bf09241cd0033f08ebc5658ba859937d47d7dbf0b6cc854b366b6c.jpg)  
图3-1KGAT整体框架图  
Fig. 3-1 The overall framework of KGAT

3. 引入其他方法的推荐。Tai等人[53]引入用户与属性实体间的交互，改进了图卷积网络聚合实体嵌入的方式，并综合考虑多视图项目属性，增强了对用户的表示，一定程度上提升了推荐结果。Lyu等人[54]结合了规则学习和图神经网络，在用户-项目之间的语义信息、项目实体之间的连接性上进行了研究，其优势在于将用户及项目之间较长范围的语义信息有效捕获，并且有助于挖掘实体之间的连通性，使其对各种信息能够高效编码。梁顺攀等人[55]增加了关系紧密度的计算，将对于目标节点而言更重要的邻域进行选择，通过采样邻居节点，优先选择更相似的邻居进行采样，从而有效避免了不相关节点在计算过程中的干扰。

伴随着推荐技术和人工智能的不断发展，越来越多的研究者关注基于知识图谱增强的图神经网络推荐。借助知识图谱其中丰富的辅助知识信息，再加上图神经网络在处理图结构的数据方面有着天然优势，因此基于知识图谱增强的图神经网络推荐，首先有助于提高自动机器学习中超参数的推荐精度，其次能够缓解自动机器学习中数据集和任务的数据稀疏及冷启动的问题。基于上述研究，本文采用结合注意力机制和基于自动机器学习知识图谱的图神经网络推荐方式，将数据集和任务视为推荐任务中的用户，将超参数视为推荐任务中的项目。通过构建自动机器学习的知识图谱，将其视为图结构的知识库，借助元学习[56]的思想，利用自动机器学习知识图谱中记录的先前任务数据，提取先验知识，为新场景任务的学习提供有针对性的指导，对给定的新场景下的数据集和任务寻找与其最相似的任务实体并参考其超参数设定，以此来模拟专家依靠经验对相似任务的判断和通过手工设置超参数取得高性能的操作，借助知识图谱代替人工选择超参数的繁杂步骤。

本章的主要贡献可概括为：

1. 构建了一个自动机器学习的知识图谱。  
2. 将注意力机制和自动机器学习的知识图谱推荐进行融合，通过为机器学习任务推荐超参数来优化模型性能。  
3. 和其他先进方法相比，所提方法能够帮助用户根据任务需求来确立领域相关优先的超参数，有效提高了自动机器学习工具的预测和分类性能。

# 3.2 相关工作

在这一部分中，主要介绍了对于自动机器学习的知识图谱的构建、融合了注意力机制和基于自动机器学习知识图谱的图神经网络推荐超参数模型。

# 3.2.1 自动机器学习的知识图谱构建

一般而言，知识图谱的构建可分为通用型和领域型两类。通用知识图谱注重知识的广度，因此构建全局性、完整的本体层颇具挑战，所以在多项研究中通用知识图谱的构建通常采用自底向上的方式，即从具体的数据和实例出发，逐步向上构建出更为抽象和全面的知识体系。而对于领域知识图谱而言，其面向的是某一特定的领域，所以分类层次、数据的组织方式更加容易确定，适合采用自顶向下的方式进行构建，也就是参照预先定义的顶层概念对其进行细化并填充实体。本文构建的自动机器学习的知识图谱属于领域知识图谱，所以本文采用的方式是自顶向下构建自动机器学习的知识图谱。

自动机器学习知识图谱构建过程中包含知识表示、知识抽取及知识存储三个步骤。对于本文所构建的自动机器学习知识图谱中主要包含了自动机器学习领域的实体、不同实体各自的属性和不同实体之间的关联关系，基于该知识图谱进行后续的推荐任务。上述流程如图3-2所示：

知识表示，即本体建模，是指设计自动机器学习知识图谱中模式层的过程。基于本体能够表达知识的组织形式，同时进行查询和推理等任务。在对自动机器学习领域进行调研之后，暂未发现有公认的能够复用的本体模型，因此在本文中深入剖析了该领域的数据特性，结合研究中使用较多的机器学习领域知识图谱实体，总结出本文所需的自动机器学习领域当中主要的实体：数据集、所属领域、模型、算法、AutoML工具和性能指标共六个核心类。通过添加每个类下的实体及其属性来完成知识的实例化。

![](images/9de7c2b9549784210f12ba6021d490bbfedbacc9b8410982bcce07707c20626b.jpg)  
图3-2 自动机器学习知识图谱构建示意图  
Fig. 3-2 Schematic diagram of automatic machine learning knowledge graph construction

对于自动机器学习知识图谱的知识抽取是构建过程中较为关键的一步。本文将自动机器学习领域的垂直网站视为主要的知识来源，比如GibHub、PapersWithCode等，借助正则表达式等爬虫技术，过滤出网页中涉及的AutoML相关知识，图3-3展示了PapersWithCode网站中的一个典型网页组织结构，图3-4进一步展示了如何对该网页进行解析并且获取数据。

Computer Vision

![](images/cab2fefec30f9fbe5af41da9c8a4a12a2ca7293e51b0dbf6e8ba244da0027b9b.jpg)

Semantic Segmentation

307 benchmarks

5299 papers with code

![](images/7126b28f970d00769e54e09948fd9313c49d41c77cb7d6240bc50153179c24e8.jpg)

Image Classification

457 benchmarks

3852 papers with code

![](images/5c9d7ef8d2f64bfa688d1a3df76ace0cf720e244d8d61e7addf99bc19335ba40.jpg)

Object Detection

344 benchmarks

3779 papers with code

![](images/77e942f24cf4b11535a897e98b5edc71fc3193bd8f0e5e57d2e5e31553152b11.jpg)

Representation Learning

16 benchmarks

3761 papers with code

![](images/7b00f6a750e4b3bbb2d9ea47e38ec59118aaece1a6c7081741d465603a722934.jpg)

Contrastive Learning

1 benchmark

2242 papers with code

See all 1747 tasks

Natural Language Processing

![](images/8ce65e24c0d3f7141f2d92dbc330b9fe6450b8f4f4d42c39d4ddf741411fe605.jpg)  
Fig. 3-3 An example of the organizational structure of the Papers With Code website

Language Modelling

64ben

4645 papers with code

![](images/cb8ac78b1e5817a1ff66da52a120b11865b80389abc44f4986fcd85397300940.jpg)

Decoder

3547 papers with code

![](images/37e6912bb5a398d9726f081e635167b41b7a7a5b6c269b10ddf17bfaf85f43f5.jpg)

Translation

3 benchmarks

3218 papers with code

![](images/2658ee6d3d07bace3bd4fdc0d3e35cee12168a607e20dbce0166e85c983b6109.jpg)  
图3-3PapersWithCode网站的组织结构示例

Question Answering

228 benchmarks

2945 papers with code

![](images/6a2e1cd79117ec53fbf837051abe8946130be36f611734cc5d4b3ea1947a2f33.jpg)

Machine Translation

97 benchmarks

2176 papers with code

See all 785 tasks

![](images/1193e60b805de7eea3d265cf4e61bcc9a66fa3cb96fe4cf7bfb5cb62d978be84.jpg)  
图3-4PapersWithCode网站相关解析示例

![](images/871edd767810e613b9be6e8e03613c22e9acb014318138282a79755226b64dad.jpg)  
Fig. 3-4 Papers With Code website related parsing example

对于知识存储部分，采取基于图数据库的方式对自动机器学习知识图谱进行存储，本文应用开源的图数据库 Neo4j 对自动机器学习知识图谱中的知识和数据进行存储。图 3-5 所示为基于图数据库存储的自动机器学习知识图谱中的部分示例。

![](images/9c0cba6ccd75efc638e51e5729492553e30ec796e9178f0a1df2f829b57f7320.jpg)  
图3-5基于知识图谱存储的部分示例  
Fig. 3-5 Some examples based on knowledge graph storage

其中，自动机器学习知识图谱包含多种机器学习算法在不同数据集上的评估结果，包括具有代表性的学习算法以及相应超参数，并为这些超参数设定了对应候选值，如表3-1所示。例如，决策树中考虑的特征数应在0到特征数的范围内，并且  $K$  均值中的聚类数应不大于数据点的大小。

表 3-1 候选算法模型及对应超参数候选值  
Tab. 3-1 Candidate algorithmic models and corresponding hyperparameter candidates  

<table><tr><td>算法模型</td><td>超参数</td><td>候选值范围</td><td>间隔</td></tr><tr><td rowspan="7">RandomForestClassifier</td><td>n_estimators</td><td>[100~1200]</td><td>100</td></tr><tr><td>max_depth</td><td>[2~30]</td><td>2</td></tr><tr><td>min_samples_split</td><td>[1~99]</td><td>2</td></tr><tr><td>min_samples_leaf</td><td>[1~99]</td><td>2</td></tr><tr><td>max_features</td><td>[sqrt,log2,None]</td><td>无</td></tr><tr><td>criterion</td><td>[gini,entropy]</td><td>无</td></tr><tr><td>bootstrap</td><td>[Ture,False]</td><td>无</td></tr><tr><td rowspan="8">XGBClassifier</td><td>max_depth</td><td>[3~25]</td><td>2</td></tr><tr><td>gamma</td><td>[0.05~0.9]</td><td>0.05</td></tr><tr><td>min_child_weight</td><td>[1~9]</td><td>2</td></tr><tr><td>subsample</td><td>[0.1~0.9]</td><td>0.1</td></tr><tr><td>colsample_bytree</td><td>[0.1~0.9]</td><td>0.1</td></tr><tr><td>reg_alpha</td><td>[0.0~1.0]</td><td>0.1</td></tr><tr><td>reg_lambda</td><td>[0.01~0.1]</td><td>0.01</td></tr><tr><td>learning_rate</td><td>[0.005~0.1]</td><td>0.005</td></tr><tr><td rowspan="6">DecisionTreeClassifier</td><td>criterion</td><td>[gini,entropy]</td><td>无</td></tr><tr><td>splitter</td><td>[best,random]</td><td>无</td></tr><tr><td>max_depth</td><td>[2~30]</td><td>2</td></tr><tr><td>min_sample_split</td><td>[1~99]</td><td>2</td></tr><tr><td>min_sample_leaf</td><td>[1~99]</td><td>2</td></tr><tr><td>max_features</td><td>[sqrt,log2,None]</td><td>无</td></tr><tr><td rowspan="3">SVC</td><td>C</td><td>[0.0005~0.01]</td><td>0.0005</td></tr><tr><td>kernel</td><td>[linear,poly,rbf,sigmoid]</td><td>无</td></tr><tr><td>class_weight</td><td>[balanced,None]</td><td>无</td></tr></table>

续表 3-1  
Continued 3-1  

<table><tr><td>算法模型</td><td>超参数</td><td>候选值范围</td><td>间隔</td></tr><tr><td rowspan="5">KNeighborsClassifier</td><td>n_neighbors</td><td>[2~100]</td><td>2</td></tr><tr><td>weights</td><td>[uniform,distance]</td><td>无</td></tr><tr><td>algorithm</td><td>[auto,ball_tree,kd_tree,brut]</td><td>无</td></tr><tr><td>leaf_size</td><td>[5~50]</td><td>5</td></tr><tr><td>p</td><td>[1~5]</td><td>1</td></tr><tr><td rowspan="3">AdaBoostClassifier</td><td>n_estimators</td><td>[100~1200]</td><td>100</td></tr><tr><td>learning_rate</td><td>[0.1~1.0]</td><td>0.1</td></tr><tr><td>algorithm</td><td>[SAMME,SAMME.R]</td><td>无</td></tr><tr><td rowspan="6">ExtraTreesClassifier</td><td>n_estimators</td><td>[100~1200]</td><td>100</td></tr><tr><td>criterion</td><td>[gini,entropy]</td><td>无</td></tr><tr><td>max_features</td><td>[sqrt,log2,None]</td><td>无</td></tr><tr><td>max_depth</td><td>[1~29]</td><td>2</td></tr><tr><td>min_samples_split</td><td>[1~99]</td><td>2</td></tr><tr><td>min_samples_leaf</td><td>[1~99]</td><td>2</td></tr><tr><td rowspan="6">BaggingClassifier</td><td>n_estimators</td><td>[100~1200]</td><td>100</td></tr><tr><td>max_samples</td><td>[0.1~0.9]</td><td>0.1</td></tr><tr><td>max_features</td><td>[0.1~0.9]</td><td>0.1</td></tr><tr><td>bootstrap</td><td>[True,False]</td><td>无</td></tr><tr><td>bootstrap_features</td><td>[True,False]</td><td>无</td></tr><tr><td>warm_start</td><td>[True,False]</td><td>无</td></tr></table>

# 3.2.2 融合注意力机制的知识图谱推荐

基于知识图谱的推荐模型凭借其独特的优势，能够有效解决推荐系统面临的数据稀疏、冷启动及内容单一等核心问题。因此本文基于构建的自动机器学习知识图谱进行超参数的推荐，对于推荐模型的选择是基于图神经网络的推荐系统，结合图卷积网络的方法来捕捉用户（数据集）和项目（超参数）之间的高阶关系，以此来提高最终的推荐性能。同时，通过在图神经网络的推荐系统中融合注意力机制的思想，对重要的信息数据自动捕获，本文选择对领域实体信息注重更多的

重要性得到领域相关优先的相似实体，对候选项目与目标项目之间相似性大小进行不同的注意力权重分配，对应的表达式如公式（3-1）所示：

$$
A (i, j) = \sum_ {l = 1} ^ {L} S (j, K _ {i}) \times V _ {i} \tag {3-1}
$$

其中， $A(i,j)$  是候选项目  $j$  和目标项目  $i$  对应的注意力分值， $S(j,K_i)$  是项目  $j$  和项目  $i$  之间的相似度， $V_i$  是项目  $i$  的值。

输入数据集-超参数三元组矩阵  $P_{u}^{h}$  对其进行降维变成低维向量  $P_{im}$ ，之后输入至注意力层得到对应的注意力分数，对不同项目的注意力分值进行输出以此来分配个性化权重，对于注意力分数越高的项目其重要性也越高，对应的表达式如公式（3-2）所示：

$$
A _ {u} = \sum_ {u \in I _ {u} ^ {+}} S (j, P _ {i m}) \times V _ {i} \tag {3-2}
$$

式中  $I$  为输入层的输入数据， $P_{im}$  是对用户-项目经过卷积操作之后的集合， $S(j, P_{im})$  是候选项目  $j$  和用户-项目集合中的项目之间的相似度， $V_i$  是用户  $i$  于目标用户-项目集合当中的权值。

# 3.3 基于知识图谱的超参数推荐指导模型(KGHPO)

本节将详细地介绍基于知识图谱的超参数推荐指导模型（KGHPO），该模型作为基于注意力机制的知识图谱推荐模型，为自动机器学习工具在超参数确定方面提供了有效的指导方法，并给出相应的设计理念和模型框架。

# 3.3.1 实体节点的映射

本文提出的方法旨在提升现有自动机器学习工具在机器学习任务上的预测性能，通过对自动机器学习领域构建知识图谱作为图结构的超参数等元数据的参考知识库，融合注意力机制的自动机器学习知识图谱推荐模型对给定数据集的相关实体进行自动捕获所需数据信息，找到与给定数据集最相似的几组候选数据集，参照这几组候选数据集所采用的AutoML工具及其超参数配置，将其配置应用至给定数据集上，为给定数据集寻找最适合的超参数组合，使其达到最佳预测效果。

在初始数据输入层，利用知识图谱当中丰富的信息，将用户-项目交互的用户（给定数据集）映射至自动机器学习知识图谱中对应的实体，如图3-6所示。

充分利用用户-项目交互数据集的任务类型、规模及所属领域等信息，构建与自动机器学习知识图谱中相应实体的映射关系。一般情况下，在推荐系统中每个用户均可与知识图谱中的实体相对应，从而获取丰富的结构化知识数据，并且在后续模型训练的过程中，也可以使得结果更加接近其真实语义。

![](images/76b43083b2817dde9e880f6f008814544345b640ff7384f7fa3d4c1196779e5f.jpg)  
图3-6项目与实体映射示例图  
Fig. 3-6 Example project and entity mapping diagram

在用户-项目交互图当中，对于用户一端通过多种关系连接着很多相应的实体，而这些实体又可以通过其他关系连接到其他对应的用户，通过注意力机制为所属领域、数据集大小等分配不同的权值，找到自动机器学习知识图谱中与给定数据集相似的候选用户（数据集）。 $M$  个用户  $u$  和  $N$  个项目  $v$  之间的交互可表示为  $Y = R_{M \times N} = \{y_{uv} | u \in U, v \in V\}$ ，其中用户和项目之间的交互包括使用哪个AutoML工具、如何配置超参数等，其中  $y_{uv}$  如公式（3-3）所示：

$$
y _ {u v} = \left\{ \begin{array}{l l} 1 & (u, v \text {发 生 交 互}) \\ 0 & (u, v \text {未 发 生 交 互}) \end{array} \right. \tag {3-3}
$$

因为知识图谱本身数据量比较庞大，所以将与推荐无关的多余信息比如与推荐项目无关联的实体节点和关系去除，对自动机器学习知识图谱进行预处理及预训练的操作来提高建模的性能。同时，对于本文使用的数据集，对其需要预先构建对应有交互的用户-项目以及项目属性的知识图谱。通过对构建的自动机器学习知识图谱以及使用的数据集首先进行预处理之后，再对其使用TransR来进行预训练，通过对实体节点和之间的关联关系的数据信息嵌入到连续向量空间当中，得到低维度的嵌入向量。

通过知识图谱传播和注意力机制来获得用户（数据集）的偏好特征，得到与其相似的几组候选用户的项目（超参数）特征，此时就有了使用AutoML工具前的超参数推荐，来完成对给定数据集使用何种AutoML工具和如何配置超参数的

指导操作，通过使用基于推荐的超参数 AutoML 工具得到的性能指标和使用 AutoML 工具默认的超参数得到的性能指标进行对比，判断所提方法能否在 AutoML 工具基础上提升其预测性能。

# 3.3.2 模型设计及架构

基于上一章所介绍的相关理论及技术和上一节介绍的内容，给出本文提出的基于知识图谱的超参数推荐指导模型（KGHPO）的架构如图3-7所示：

![](images/cf4c6bf9ca56d0f4d7c212588623649e08efc696506df29a6d4b829f3021edc4.jpg)  
图3-7KGHPO模型架构图  
Fig. 3-7 Diagram of the KGHPO model architecture

1. 数据输入层。基于第三章第2节构建的自动机器学习知识图谱以及本文使用的数据集作为用户，首先进行知识图谱中相应实体的映射，来完成对推荐项目（超参数）和知识实体的对齐。  
2. 知识图谱嵌入层。首先对知识图谱进行预处理操作，为本文使用的数据集构建用户-项目的交互图以及项目的属性知识图谱，其次去掉知识图谱中与推荐项目无连通的节点和关系，以此来提取出和推荐项目有关的子知识图谱 sub-KG，目的是减少训练的数据量。之后利用 TransR 把节点和关系嵌入至连续向量空间中进行预训练的操作，该训练过程采用随机生成负例的方法，旨在增强知识图谱中图结构间的差异性，进而提升模型准确性，其损失函数  $\mathcal{L}$  详见公式（3-4）所示：

$$
\mathcal {L} = \sum_ {(h, r, t, t ^ {\prime}) \in G} \max  (0, f (h, r, t) - f (h, r, t ^ {\prime})) \tag {3-4}
$$

上述式子中， $f(h, r, t)$  和  $f(h, r, t')$  分别为正负样本的得分，其中将正样本替换尾实体得到负样本。将所有的正样本得分叠加，将所有的负样本得分减少，最终达到收敛的目的。通过随机梯度下降在预训练的过程当中对模型进行不断优化，最终能够得到知识图谱中节点和关系的预训练向量。

3. 特征提取层。首先进行协作传播，通过 one-hot 编码的形式对用户交互过程中的协作信号进行编码，并且将知识图谱与其结合来获得更好效果的嵌入向量表示以此提高推荐的结果。对于和同一个项目有过交互的用户而言，他们之间会有可能存在相似行为偏好，所以对用户交互过的其他项目来说就可能用来描述该项目的特征表示。公式（3-5）定义了针对同一用户，其历史交互的协作项目集  $V_{u}$  与知识图谱中实体对齐后得到的项目实体集  $E(v)$  的映射关系。其中  $E(v)$  的表达如公式（3-6）所示：

$$
V _ {u} = \left\{v _ {u} \mid u \in \{u \mid y _ {u v} = 1 \}, y _ {u v _ {u}} = 1 \right\} \tag {3-5}
$$

$$
E (v) = \{e | \left(v _ {u}, e\right) \in A, v _ {u} \in V _ {u} \} \tag {3-6}
$$

其中  $u$  代表用户， $v$  代表项目， $y_{uv}$  表示用户  $u$  和项目  $v$  之间的交互矩阵，而  $y_{uv_u}$  则代表用户  $u$  和协作项目集  $v_u$  之间的交互矩阵，其中  $A$  为项目与知识图谱中实体之间的对应集合。

其次进行知识图谱传播，对知识图谱中的链接采取从近到远的方式逐层传播来形成用户在知识图谱中的相关实体集，对用户潜在的向量进行有效捕捉，以此来提升模型对用户的表示能力。在经过了  $l$  层的传播之后用户的实体集  $E_{u}^{l}$  如公式（3-7）所示：

$$
E _ {u} ^ {l} = \{t | (h, r, t) \in G a n d h \in E _ {u} ^ {l - 1} \}, l = 1, 2, \dots , H \tag {3-7}
$$

其中当  $l$  为0的时候， $E_u^0$  表示用户在知识图谱传播过程中的初始实体集合， $H$  是最大的传播层数。在知识图谱的传播过程当中可以得出用户的第  $l$  层三元组集合  $S_u^l$  ，如公式（3-8）所示：

$$
S _ {u} ^ {l} = \{(h, r, t) | (h, r, t) \in G a n d h \in E _ {u} ^ {l - 1} \}, l = 1, 2, \dots , H \tag {3-8}
$$

但是如果知识图谱中一些头实体和关系存在差异时，其尾实体的潜在向量表示就会不一样。例如某个用户 A 使用 AutoML 工具 A' 并且配置超参数 A 时性能最好，那么将该用户配置的超参数 A 作为头实体，在知识图谱中进行第一层传播连接到 A 的 AutoML 工具 B'，然后进行第二层传播连接到 B' 配置的超参数 B，然而经过实验表明，用户 A 配置超参数 B 的效果并不好。在嵌入三元组集合时，针对尾实体的差异性分配相应的注意力权重，以此更准确地建模用户特征，如图 3-8 所示：

![](images/e1f00b189926940363a678938286a1931d5ce91d7bf0554fae2622b91025b880.jpg)  
图3-8 注意力权重分配示意图  
Fig. 3-8 Attention weight distribution diagram

其中，注意力函数  $\pi (\cdot)$  由注意力网络来实现，把头实体和关系作为输入然后计算两者的相关性，得到注意力得分，如公式（3-9）和（3-10）所示：

$$
\pi \left(h _ {i}, r _ {i}\right) = \sigma \left(W _ {2} R e L U \left(W _ {1} z _ {0} + b _ {1}\right) + b _ {2}\right) \tag {3-9}
$$

$$
z _ {0} = \operatorname {R e L U} \left(W _ {0} \left(h _ {i} \mid \mid r _ {i}\right) + b _ {0}\right) \tag {3-10}
$$

上述公式中的  $h_{i}$  和  $r_{i}$  分别表示知识图谱第  $l$  层三元组的集合中, 第  $i$  个三元组当中的头实体及关系的嵌入,  $\sigma(\cdot) 、 R E L U(\cdot)$  分别表示了 Sigmoid 激活函数及非线性激活函数,  $W 、 b$  两者都是可训练的权重及偏差,  $||$  表示的是拼接。

通过对这些得分使用 Softmax 函数进行归一化处理，得到尾实体于不同的头实体及关系下的注意力分布，如公式（3-11）所示：

$$
p _ {i} = \operatorname {S o f t m a x} \left(\pi \left(h _ {i}, r _ {i}\right)\right) = \frac {\exp \left(\pi \left(h _ {i} , r _ {i}\right)\right)}{\sum_ {\left(h ^ {\prime} , r ^ {\prime} , t ^ {\prime}\right) \in S _ {u} ^ {l}} \exp \left(\pi \left(h _ {i} ^ {\prime} , r _ {i} ^ {\prime}\right)\right)} \tag {3-11}
$$

将所得到的注意力分布  $p_{i}$  看作权重，然后对尾实体嵌入向量  $t_{i}$  进行加权求和操作得到一个对应的注意力值，也就是用户传播第  $l$  层时的三元组表示，如公式（3-12）表示：

$$
e _ {u} ^ {l} = \sum_ {i = 1} ^ {| S _ {u} ^ {l} |} p _ {i} t _ {i}, l = 1, 2, \dots , H \tag {3-12}
$$

知识图谱传播过程中，用户的初始实体集传播机制类似于声波源的逐层扩散，具体表达如公式（3-13）所示：

$$
e _ {u} ^ {0} = \frac {\sum_ {e \in E _ {u} ^ {0}} e}{\left| E _ {u} ^ {0} \right|} \tag {3-13}
$$

最终在经过注意力机制处理之后，用户在知识图谱中得到的三元组尾部属性集合  $E(u)$  如公式（3-14）所示：

$$
E (u) = \{e _ {u} ^ {0}, e _ {u} ^ {1}, \dots , e _ {u} ^ {l} \}, l = 1, 2, \dots , H \tag {3-14}
$$

# 3.3.3 损失函数的设置

在模型预测层，将用户特征向量和用户偏好特征向量拼接得到最终用户特征向量  $u_{L}$ ，对用户和项目之间的交互概率 score 使用多层感知机预测，如公式（3-15）所示：

$$
s c o r e = \sigma \left(\mathrm {F} \left(u _ {L}, v _ {L}\right)\right) \tag {3-15}
$$

其中  $\sigma$  表示非线性Sigmoid激活函数，F是一个有  $L$  层的多层感知机。

本文所提KGHPO模型的损失函数分为两部分：一部分是模型预测的损失值  $L_{p}$  。另一部分是防止过拟合的正则化项  $L_{\lambda}$  。对于模型的优化采用的是贝叶斯个性化排名算法（BPR）[57]，学习过程中采用Adam优化器[58]以自适应地调整学习率，并利用交叉熵损失函数实现  $L_{p}$  的计算，如公式（3-16）所示：

$$
L _ {p} = \sum_ {u \in U, v \in V} - \left(y _ {u v} \log \sigma \left(u ^ {T} v\right) + \left(1 - y _ {u v}\right) \log \left(1 - \sigma \left(u ^ {T} v\right)\right)\right) \tag {3-16}
$$

为有效防止过拟合，引入了正则化项  $L_{\lambda}$ ，具体表达如公式（3-17）所示：

$$
L _ {\lambda} = \lambda_ {1} (| | W | | _ {2} ^ {2} + | | b | | _ {2} ^ {2} + | | E | | _ {2} ^ {2} + \sum_ {r \in R} | | R | | _ {2} ^ {2}) \tag {3-17}
$$

最后将  $L_{p} 、 L_{\lambda}$  代入公式（3-18）中：

$$
L o s s = L _ {p} + L _ {\lambda} \tag {3-18}
$$

其中， $u$  代表用户， $v$  代表项目， $W$ 、 $b$  表示的是神经网络参数， $E$ 、 $R$  表示的是实体及关系的嵌入矩阵， $y_{uv}$  表示用户  $u$  及项目  $v$  之间的交互矩阵， $\lambda_1$  表示正则化参数。综上所述，对于模型的训练过程如算法3-1所示：

# 算法3-1：基于知识图谱的超参数推荐指导模型

输入：用户和项目交互矩阵 Y，知识图谱 G

1：初始化神经网络中的所有参数  
2: 计算用户  $u$  的  $S_{u}^{l}$  
3: for 训练迭代次数 do  
4：在batchsize内对Y正负采样  
5: 在batchsize内对G正负采样  
6：使用公式（3-4）得到项目特征向量

# 算法3-1：基于知识图谱的超参数推荐指导模型

7: 将 Y 中的 minibatch、 $S_u^l$  传入模型，通过知识图谱传播计算用户的偏好特征向量  $u_p$  
8: 使用注意力机制计算用户特征向量  $u_{H}$ , 并和  $u_{p}$  拼接得到最终用户特征向量  $u_{L}$  
9：采用公式（3-16）的BPR算法计算损失值  
10: 使用 Adam 优化器更新神经网络的参数  $\theta$

11: end for

输出：预测：  $score = \mathrm{F}(\mathrm{u},\mathrm{v}|\theta)$

# 3.4 实验验证及分析

# 3.4.1 数据集介绍

本文从开放的学术平台PapersWithcode、Kaggle、OpenGL等收集数据，对机器学习领域的数据集、算法及其属性、使用的AutoML工具及其性能和其他实体进行搜索。其中，OpenGL网站允许用户上传数据集供公众使用且跟踪各种机器学习管道的结果，支持超过19000个数据集可供下载，收集的数据涵盖了强化学习、自然语言处理等多个领域，包含208个ML数据集，764个ML算法，52种ML任务。本实验使用的数据集如表3-2所示，利用本文提出的KGHPO模型寻找其相似数据集和任务并推荐候选超参数。

表 3-2 数据集相关信息表  
Tab. 3-2 Table of information about the datasets  

<table><tr><td>编号</td><td>名称</td><td>大小</td><td>特征数量</td></tr><tr><td>1</td><td>Adult</td><td>48842</td><td>14</td></tr><tr><td>2</td><td>WDBC</td><td>569</td><td>32</td></tr><tr><td>3</td><td>HTRU 2</td><td>17898</td><td>9</td></tr><tr><td>4</td><td>Spambase</td><td>4601</td><td>57</td></tr><tr><td>5</td><td>Diabetic Retinopathy Debrecen</td><td>1151</td><td>20</td></tr><tr><td>6</td><td>Car Evaluation</td><td>1728</td><td>21</td></tr><tr><td>7</td><td>Iris</td><td>150</td><td>3</td></tr><tr><td>8</td><td>Phishing Websites Data Set</td><td>11055</td><td>30</td></tr><tr><td>9</td><td>Cardiotocography</td><td>2126</td><td>23</td></tr><tr><td>10</td><td>Turkiye-student</td><td>5820</td><td>33</td></tr></table>

其中，Adult是机器学习领域的公开数据集，是对多个国家人口收入普查的结果，该数据集常用来评估机器学习的分类性能。该数据集共包含48842条记录，其中年收入大于50k美元的占比  $23.93\%$  ，年收入小于50k美元的占比  $76.07\%$  。该数据集的类变量为年收入是否超过50k美元，属性变量则包括年龄、工种、学历、职业等14类重要信息。其中有8类属于类别离散型变量，另外6类属于数值连续型变量。对有缺失值的记录进行剔除后共有45222条数据记录。本章所做实验的结果基于对该数据集进行缺失处理后的数据集得到。对该数据集的特征属性描述如表3-3所示。

WDBC 全称是威斯康星州乳腺癌诊断数据集，该机器学习数据集用来进行乳腺癌诊断，能够通过 Python 机器学习框架 Scikit-learn 中数据集获取模型导入。该数据集包含了 569 个样本，每个样本有 32 个特征，其中包括 ID、标签、半径、纹理、面积等 30 个实值输入特征。该数据集中的样本分为 357 个 Benign（良性肿瘤）和 212 个 Malignant（恶性肿瘤），总体维度是（569，32）。实际应用中，研究者们常使用决策树、支持向量机等算法对 WDBC 数据集进行分类和预测。WDBC 数据集的特征属性及相关描述如表 3-4 所示。

表 3-3 Adult 数据集相关描述  
Tab. 3-3 Description of the Adult dataset  

<table><tr><td>特征值（属性值）</td><td>数据类型</td><td>简要描述</td></tr><tr><td>Sex</td><td>离散型</td><td>性别</td></tr><tr><td>Age</td><td>连续型</td><td>年龄</td></tr><tr><td>Race</td><td>离散型</td><td>种族</td></tr><tr><td>Education</td><td>离散型</td><td>教育背景</td></tr><tr><td>Education-num</td><td>离散型</td><td>受教育时长</td></tr><tr><td>Occupation</td><td>离散型</td><td>职业</td></tr><tr><td>Workclass</td><td>离散型</td><td>公司级别</td></tr><tr><td>Hours-per-week</td><td>连续型</td><td>每周工作时间</td></tr><tr><td>Fnlwt</td><td>连续型</td><td>人口普查员序号</td></tr><tr><td>Income</td><td>离散型</td><td>收入</td></tr></table>

表 3-4 WDBC 数据集相关描述  
Tab. 3-4 Description of the WDBC dataset  

<table><tr><td>特征值（属性值）</td><td>数据类型</td><td>简要描述</td></tr><tr><td>ID</td><td>实数型</td><td>样本ID序号</td></tr><tr><td>Diagnosis</td><td>离散型</td><td>诊断类型</td></tr><tr><td>Perimeter_mean</td><td>实数型</td><td>周长_均值</td></tr><tr><td>Area_mean</td><td>实数型</td><td>面积_均值</td></tr><tr><td>Smoothness_mean</td><td>实数型</td><td>平滑度_均值</td></tr><tr><td>Compactnessstandard</td><td>实数型</td><td>紧密性_标准差</td></tr><tr><td>Concavity_std</td><td>实数型</td><td>凹度_标准差</td></tr><tr><td>concave points_worst</td><td>实数型</td><td>凹点_最差值</td></tr><tr><td>Symmetry_worst</td><td>实数型</td><td>对称性_最差值</td></tr><tr><td>fractal dimension_worst</td><td>实数型</td><td>分型维度_最差值</td></tr></table>

# 3.4.2 评价指标和对比模型

# 1. 评价指标

考虑到本文使用上述两种数据集来对模型进行训练和验证，其中设置每个数据集的  $70\%$  用来训练模型， $30\%$  用来测试模型，首先对多次实验得到的平均值以及使用三个评价指标来对推荐模型TOP-K的推荐性能进行评判，分别是精确率Precision@K、归一化折损累积增益NDCG@K和召回率Recall@K，该指标表示的是用来衡量整体推荐算法对用户交互记录项目和候选项目之间相似性的大小。其次是将推荐的候选超参数应用至AutoML工具中和AutoML工具使用的默认超参数作对比，本文使用AUC、Accuracy及F1分数作为衡量AutoML工具生成模型性能的指标，使用Std表示实验测试性能的标准差。

# 2. 对比模型

在进行TOP-K推荐任务时，本文将所提出的KGHPO和其他较先进的基线模型进行对比。对各个基线模型的介绍如下：

BPR[57]：基于传统的矩阵分解模型，该方法不采用知识图谱，采用贝叶斯分析法优化。

CKE[60]：一个具有代表性的基于嵌入的使用知识图谱的方法，基于正则化方法。

RippleNet[61]: 借鉴记忆网络的思路，通过基于知识图谱的用户偏好传播机

制来实现精准推荐。

KGCN[41]：该方法使用知识图谱并且基于图神经网络来对知识图谱的高阶邻居信息进行捕获，并且对关系分配不同的权重。

在进行经典 AutoML 工具对比实验中，本文使用 Auto-Sklearn、TPOT 和 ATM 三种自动机器学习工具进行对比验证，同时增加 SMAC-WS[62]基于贝叶斯优化和元学习技术的自动超参数优化工具包、传统算法 TPE[63]和 CMA-ES[64]进行对比验证，以证明本文所提方法的有效性。

# 3.4.3 实验设置

本文通过构建好的自动机器学习知识图谱嵌入到融合了注意力机制的图卷积神经网络中，并且在 Pytorch[65]上实现 KGHPO，其中设置每个数据集的  $70\%$  用来训练模型， $30\%$  用来测试模型，对图结构嵌入的维度设置为64，节点邻居的采样数量设置为8，对图卷积迭代数量设置为2，使用Adam优化器对本模型进行自适应调整，将批次处理大小设置为128。对使用的基线模型的嵌入维度都设置为64。对基线模型RippleNet、KGCN的跳数设置为2，其中对于基线模型RippleNet的内存大小设置为32，对于KGCN的样本数设置为8，聚合器设置为相加。

# 3.4.4 知识图谱TOP-K推荐实验结果及分析

在本文的实验参数设置下，通过上节所述的基线模型BPR、CKE、RippleNet、KGCN和本文所提模型KGHPO在Adlut数据集的基础上进行了相关指标的对比分析，其具体数据表现如表3-5所示：

表 3-5 Adult 数据集上的不同算法实验结果对比分析  
Tab. 3-5 Comparative analysis of experimental results of different algorithms on Adult dataset  

<table><tr><td>算法</td><td>precision@15</td><td>recall@15</td><td>NDCG@15</td></tr><tr><td>CKE</td><td>0.0252</td><td>0.0833</td><td>0.0816</td></tr><tr><td>BPR</td><td>0.0322</td><td>0.1106</td><td>0.1021</td></tr><tr><td>RippleNet</td><td>0.0434</td><td>0.1227</td><td>0.1251</td></tr><tr><td>KGCN</td><td>0.0516</td><td>0.1541</td><td>0.1393</td></tr><tr><td>KGHPO</td><td>0.0544</td><td>0.2734</td><td>0.1769</td></tr></table>

其中，本文所提模型与上述基线模型分别针对三个指标进行数据对比，首先是在 Adult 数据集上三个指标的变化，如图 3-9 所示：

![](images/034e27eb9d09de35400ec5c95ecab808d8feccdc28669d2bc8274d428ba306e0.jpg)  
(a) Adult 数据集上 Precision 指标对比图

![](images/9773761213362727a2711e05e9766c0c07f0d936f55f4030f0b2cd07f1f419fe.jpg)  
(b) Adult 数据集上 Recall 指标对比图

![](images/5d95c41978e1a40f3071d9dd32d366b55a62628a41528df2af555b51975ce422.jpg)  
(c) Adult 数据集上 NDCG 指标对比图  
图3-9 Adult数据集上三个指标的变化图  
Fig. 3-9 Plot of the changes of the three metrics on the Adult dataset

经过图3-9对比分析可知，针对数据集Adult，本文所提KGHPO模型要优于上述四个基线模型。

其次，将本文所提模型与上述基线模型分别针对三个指标在数据集WDBC上进行数据对比，实验数据变化如图3-10所示：

![](images/214357bab3377be53d706da5e9793f07bf8071f324f8ff2fb9ce1d26cf731110.jpg)  
(a) WDBC 数据集上 Precision 指标对比图

![](images/1ee3b6e6e4bddd51d629aaf895fecad85133ed2448172ab8aa6e141c7a0157c1.jpg)  
(b) WDBC 数据集上 Recall 指标对比图

![](images/b58eb379295e688b060baca16d3c79609f0902f2303c7b5bdfbe2f46569fdcfa.jpg)  
(c) WDBC 数据集上 NDCG 指标对比图  
图3-10 WDBC数据集上三个指标的变化图  
Fig. 3-10 Plot of the changes of the three metrics on the WDBC dataset

通过对图3-10的对比分析，同样可以得出在相同的WDBC数据集的情况下，将本文所提模型KGHPO和上述四个基线模型进行对比分析，可以看出本文所提模型KGHPO要优于基线模型。

接下来在TOP-K指标发生变化时，对所使用的数据集在三个关键性能指标上进行了深入的横向对比分析，对比结果如图3-11所示：

![](images/fef4961e5518719a63915ae0d04af49241d10cb527af7de1adab142584f7fbfc.jpg)  
(a)KGHPO模型的Precision指标

![](images/e21f51144962f2d10ebb943b0459b818b23d858cb5dd10b9cb3323493b73c9f8.jpg)  
(b) KGHPO 模型的 Recall 指标

![](images/e17198258a90da0c64de0ebf869b13492c91dd2f789975409c48b391406297bd.jpg)  
(c) KGHPO 模型的 NDCG 指标  
图3-11KGHPO模型在数据集上的横向对比图  
Fig. 3-11 Horizontal comparison plot of KGHPO model on datasets

经过如上对比分析，可见本文所提模型KGHPO在多个数据集上的三个不同性能指标的变化趋势。其中，在相同的K值情况下，Adult数据集获得的指标要优于WDBC数据集获得的指标，分析可知这是由于本文使用的两个数据集的稀疏度不同，虽然两个数据集在三个不同指标下的差距不大，但可以得知本文所提模型KGHPO在一定程度上能够缓解数据集存在的数据稀疏问题。

根据上述实验结果分析，本文有如下观察：

1. 知识图谱有效性分析：相比于传统的推荐模型，基于知识图谱的模型在三个性能指标上的表现要更优，表明在推荐系统中引入知识图谱丰富的关系和信息后能够有效提高推荐的性能。  
2. 注意力机制有效性分析：基于知识图谱的混合方法RippleNet和KGCN和

其他基线模型相比性能更优，但是相比之下其性能效果不如KGHPO，这是因为KGHPO中融入了注意力机制的思想，对重要的信息数据自动捕获并且对候选项目与目标项目之间相似性大小进行了不同的注意力权重分配。

3. 模型 CKE 相比传统模型 BPR 要弱，表明基于图结构信息的 CKE 模型使用的正则化方法可能并没有更好利用图中的知识信息，因为该模型对于知识图谱中正确的三元组进行规范化并没有考虑到高阶信息的连接。

# 3.4.5 与经典 AutoML 工具对比实验结果及分析

为了探索基于自动机器学习知识图谱的超参数推荐指导模型所推荐的超参数对于AutoML工具是有效的，基于上节TOP-K推荐实验结果，将KGHPO推荐的TOP-20的超参数数据应用到不同的AutoML工具中（性能指标结果取20组的最优值），在数据集下进行验证对比，分别对有超参数指导情况下的AutoML工具性能和无超参数指导（默认超参数）情况下的AutoML工具性能进行对比，其中本文使用Auto-Sklearn、TPOT和ATM三种自动机器学习工具作为无超参数指导的情况进行对比验证，同时增添SMAC-WS、TPE和CMA-ES方法进行对比验证，其中Accuracy性能对比结果如表3-6所示，Std性能对比结果如表3-7所示，图3-12是在Adult数据集下两种情况的性能指标对比结果，图3-13是在WDBC数据集下两种情况的性能指标对比结果。

![](images/c26047a5ab6f02f0f625ec7321d0c6b913217a500f0cb2535105d078da01ca44.jpg)  
图3-12 Adult数据集下两种情况的性能指标对比图  
Fig. 3-12 Comparison plot of the performance metrics for the two cases under the Adult dataset

![](images/9ea145fcb8ea14dee4a2575adf81a9b65848a287cd3601ea388c9a11d20b8ee8.jpg)  
图3-13 WDBC数据集下两种情况的性能指标对比图  
Fig. 3-13 Comparison plot of the performance metrics for the two cases under the WDBC dataset

表 3-6 与其他优化方法的 Accuracy 性能结果对比分析  
Tab. 3-6 Comparative analysis of Accuracy performance results with other optimization methods  

<table><tr><td rowspan="3">数据集</td><td colspan="4">优化方法</td><td colspan="3">传统方法</td></tr><tr><td>Ours</td><td>Auto-Sklearn</td><td>TPOT</td><td>ATM</td><td>SMAC-WS</td><td>TPE</td><td>CMA-ES</td></tr><tr><td>Acc</td><td>Acc</td><td>Acc</td><td>Acc</td><td>Acc</td><td>Acc</td><td>Acc</td></tr><tr><td>1</td><td>0.949</td><td>0.934</td><td>0.939</td><td>0.944</td><td>0.931</td><td>0.930</td><td>0.926</td></tr><tr><td>2</td><td>0.947</td><td>0.932</td><td>0.937</td><td>0.943</td><td>0.935</td><td>0.933</td><td>0.927</td></tr><tr><td>3</td><td>0.981</td><td>0.981</td><td>0.980</td><td>0.978</td><td>0.980</td><td>0.979</td><td>0.980</td></tr><tr><td>4</td><td>0.974</td><td>0.973</td><td>0.970</td><td>0.966</td><td>0.956</td><td>0.953</td><td>0.954</td></tr><tr><td>5</td><td>0.967</td><td>0.965</td><td>0.953</td><td>0.947</td><td>0.955</td><td>0.945</td><td>0.947</td></tr><tr><td>6</td><td>0.987</td><td>0.982</td><td>0.981</td><td>0.982</td><td>0.975</td><td>0.960</td><td>0.966</td></tr><tr><td>7</td><td>0.973</td><td>0.953</td><td>0.966</td><td>0.970</td><td>0.969</td><td>0.950</td><td>0.952</td></tr><tr><td>8</td><td>0.974</td><td>0.973</td><td>0.969</td><td>0.973</td><td>0.971</td><td>0.965</td><td>0.960</td></tr><tr><td>9</td><td>0.973</td><td>0.963</td><td>0.960</td><td>0.969</td><td>0.963</td><td>0.967</td><td>0.969</td></tr><tr><td>10</td><td>0.875</td><td>0.872</td><td>0.865</td><td>0.870</td><td>0.866</td><td>0.864</td><td>0.868</td></tr></table>

表 3-7 与其他优化方法的 Std 性能结果对比分析  
Tab. 3-7 Comparative analysis of Std performance results with other optimization methods  

<table><tr><td rowspan="3">数据集</td><td colspan="4">优化方法</td><td colspan="3">传统方法</td></tr><tr><td>Ours</td><td>Auto-Sklearn</td><td>TPOT</td><td>ATM</td><td>SMAC-WS</td><td>TPE</td><td>CMA-ES</td></tr><tr><td>Std</td><td>Std</td><td>Std</td><td>Std</td><td>Std</td><td>Std</td><td>Std</td></tr><tr><td>1</td><td>0.24%</td><td>0.56%</td><td>0.52%</td><td>0.54%</td><td>0.51%</td><td>0.71%</td><td>0.46%</td></tr><tr><td>2</td><td>0.38%</td><td>0.49%</td><td>0.41%</td><td>0.46%</td><td>0.37%</td><td>0.79%</td><td>0.43%</td></tr><tr><td>3</td><td>0.16%</td><td>0.39%</td><td>0.35%</td><td>0.36%</td><td>0.34%</td><td>0.93%</td><td>0.36%</td></tr><tr><td>4</td><td>1.22%</td><td>1.30%</td><td>1.31%</td><td>1.25%</td><td>1.26%</td><td>1.94%</td><td>1.34%</td></tr><tr><td>5</td><td>0.56%</td><td>0.71%</td><td>0.93%</td><td>0.97%</td><td>0.95%</td><td>0.94%</td><td>0.65%</td></tr><tr><td>6</td><td>0.29%</td><td>0.31%</td><td>0.28%</td><td>0.33%</td><td>0.18%</td><td>0.73%</td><td>0.12%</td></tr><tr><td>7</td><td>0.27%</td><td>0.49%</td><td>0.50%</td><td>0.57%</td><td>0.44%</td><td>1.21%</td><td>0.35%</td></tr><tr><td>8</td><td>0.15%</td><td>0.35%</td><td>0.26%</td><td>0.37%</td><td>0.29%</td><td>0.62%</td><td>0.17%</td></tr><tr><td>9</td><td>0.23%</td><td>0.46%</td><td>0.49%</td><td>0.36%</td><td>0.29%</td><td>0.82%</td><td>0.14%</td></tr><tr><td>10</td><td>0.35%</td><td>0.45%</td><td>0.42%</td><td>0.49%</td><td>0.41%</td><td>0.74%</td><td>0.36%</td></tr></table>

数据集分别在AUC、Accuracy、F1分数、Std四个不同性能指标上基于有无推荐超参数值的横向对比（其中，KGHPO是有推荐超参数值的情况）如图3-14所示：

![](images/cc5296ab097869e4d84663e0da6e9cae49615e967e2f808a6f0fe5de88b9c42f.jpg)  
(a) 数据集下的AUC指标对比

![](images/fa904f4405e6fe728d8a764ce9f64a80d08494327bf288aaa67a4b4d91eff6b2.jpg)  
(b) 数据集下的 Accuracy 指标对比

![](images/3eec6901d0897ca47c0f2a15bbba8d90c311b5c184ec6e336270bbd586434134.jpg)  
(c) 数据集下的 F1-score 指标对比  
图3-14数据集下四个性能指标的横向对比图  
Fig. 3-14 Horizontal comparison plots of the four performance metrics under the datasets

![](images/9fcef19ff0a305b9ab978843086c74aa5ac7cfba9e08c60e2c088b4390ba6e79.jpg)  
(d) 数据集下的 Std 指标对比

由上图可知，在有超参数指导情况下的AutoML工具性能整体上要比其他经典AutoML工具及传统优化方法使用默认超参数值时要好。

根据图3-12、图3-13、图3-14可作如下分析：通过对自动机器学习领域构建知识图谱作为图结构的超参数等数据的参考知识库，融合注意力机制的自动机器学习知识图谱推荐模型对给定数据集的相关实体进行自动捕获所需数据信息，找到与给定数据集最相似的几组候选数据集。通过建模各种技术之前在不同领域数据集上的性能表现，将其作为参考指导值代替了专家经验选择超参数时的人工步骤，并且根据实验结果可知所提方法要比AutoML工具搜索的超参数效率要高，有效加强自动机器学习系统的智能化和决策能力。

# 3.5 本章小结

本章设计并提出了一个基于知识图谱的超参数推荐指导模型（KGHPO），前期首先在多个机器学习领域的网站收集数据信息构建了一个自动机器学习知识图谱，一定程度上缓解了数据稀疏和冷启动的问题，加上融合了注意力机制的图神经网络能够捕捉到用户（数据集）之间的高阶关系。最后在机器学习领域常用数据集上进行实验，首先通过TOP-K推荐实验证明了将基于自动机器学习的知识图谱作为辅助信息能够取得更优的超参数，然后对推荐的超参数值应用至Auto-Sklearn、TPOT、ATM三个经典AutoML工具中，验证了基于知识图谱推荐的超参数的有效性。由此可以证明知识图谱可以作为一个知识库提供有效知识指导。

# 第4章 基于元学习知识图谱的管道选择

# 4.1 引言

在机器学习中，管道（pipeline）通常指的是一个包含多个步骤的工作流。在每个步骤过程中，可能涉及多个工具和技术，如数据预处理、特征选择、模型训练、超参数调整等关键步骤。自动机器学习的发展和崛起为广大研究者和从业者提供了一种更加高效的方式来构建和优化机器学习流程，并且对于非专业人员也更易于使用。在自动机器学习中，自动生成的管道可以帮助自动化和标准化这些步骤，以此来提高效率和质量。例如算法不再由人工选择，而是通过自动搜索空间中的模型和超参数来寻找最佳的配置；数据预处理步骤能够自动高效地处理缺失值、异常值，并实现数据标准化与编码，确保数据质量，在这个步骤数据被清理、转换和归一化以满足模型的输入要求；特征选择步骤涉及到从原始的数据中提取或构建对于模型训练有益的特征，可以根据特征的重要性和相关性自动选择特征子集，包括选择最重要的特征、生成新的特征或对现有特征进行转换；在模型选择阶段，AutoML系统会尝试采用多种机器学习模型，包括决策树（Decision Tree）、支持向量机（SVM）和神经网络（NN）等，其目的就是要找到在给定任务上表现最好的模型。其中，每个机器学习模型都有一组超参数，这些参数不是由模型从数据中学习得到而是在训练之前需要手动设置，其目的是要找到最佳的超参数组合以最大化模型性能；模型评估步骤是管道的最后阶段，对选择的模型评估其在未训练过的数据上的性能，通常使用交叉验证或保留集（holdout set）等方法进行评估。除此之外，通过自动机器学习生成管道的过程用户同时还可以更好地理解完整流程的状态和性能，例如用户可以查看每个步骤的执行时间和资源消耗，以及模型训练过程中的准确率、损失函数等指标。

在基于遗传算法进行管道选择的研究中，TPOT是最经典的例子。TPOT是基于树的管道优化工具，其通过优化过程最终生成一个机器学习管道，是一个使用比较广泛的AutoML工具，是Olsaon等人[66]开发的基于树结构的管道优化工具，其采用遗传算法对特征预处理以及管道进行构建，相对网格搜索方法来说更有优势，能够最大程度上使得机器学习模型最终的预测性能得到提升。受TPOT启发，将机器学习中的数据预处理、特征选择、模型训练及超参数调整等核心步骤抽象为遗传编程的树型结构节点进行优化，在遗传编程的原始集（Primitive Set）中集成了特征工程使用技术、机器学习模型和超参数，旨在通过优化监督学习任务中的分类准确率来指导进化方向，这样的集成方式有助于最大化分类性

能，确保进化过程更加高效的同时在限定时间内得到相对最优的机器学习管道。尽管 TPOT 能在一定程度上优化 ML 管道，但其当前不足之处在于其性能受到实现方式和算法选择的限制。鉴于此，本文结合遗传算法管道合成的思想，探索在训练模型过程中寻找全局最优管道，以期能够进一步提升 AutoML 工具的预测性能。

因此，本文提出一种基于知识图谱的遗传算法管道选择方法（GA-AutoML-PL），该方法旨在利用遗传算法对种群的演化过程进行模拟并且找到最优配置的原理，将知识图谱推荐的领域相关优先的几组候选管道作为种群个体，然后对每个个体的性能通过适应度函数进行评估，与TPOT不同的是，TPOT将一个机器学习管道中的步骤作为种群个体，而本方法是将知识图谱推荐的领域相关优先的候选管道作为个体来随机生成一组初始种群，对适应度较高的个体执行交叉和变异操作，以生成新一代的个体，目的是模拟不同管道之间的组合，重复执行选择、交叉和变异操作，直至满足预设的终止条件，当满足终止条件时遗传算法中输出的最后一代即为本研究所需的最优的自动机器学习管道。

# 4.2 预备知识

在这一节中，将简要介绍一些与自动机器学习管道相关的研究工作，并且重点解释遗传算法优化管道选择的原理。

# 4.2.1 自动机器学习的管道选择

自动机器学习工具利用机器学习技术自动设计、训练、优化和部署机器学习模型的整个流程，通过AutoML用户能够更快速地构建和部署机器学习全流程，提高模型的准确性和其他性能，同时降低人工干预和专业知识的要求。

首先在数据预处理部分，对Auto-Sklearn来说，它是使用贝叶斯优化和元学习等技术构建的自动机器学习框架，该框架对于缺失值采用插值、删除或使用其他特征的均值等方式进行处理，为了使数据符合正态分布，Auto-Sklearn通过将每个特征减去均值然后除以标准差的方式自动对数据进行标准化；对Auto-Weka来说，该工具采用平均值填充缺失的数值属性，而对于名义属性（nominal）则利用其众数（mode，即出现频率最高的值）来替代缺失值，例如在信用评分模型中，客户类型（如优质客户、风险客户）可以作为nominal属性用于预测客户的信用风险；对TPOT来说，对于缺失值的自动处理包括填充缺失值或者删除含有缺失值的行；对于ATM来说，其自动识别和删除异常值、缺失值等不符合要求的数据，或者使用数据转换技术如特征缩放、标准化等将数据转换为适合模型训练的形式。

其次在特征选择部分，Auto-Sklearn 使用特征选择方法如过滤式、包裹式和嵌入式来自动选择最优特征子集，其目标是减少特征数量来提高模型精度和运行时间，采用特征选择技术如递归特征消除法（RFE）来剔除不相关或冗余的特征；Auto-Weka 基于元方法和集成方法利用单个基本分类器及其参数作为输入，并从连续间隔、整数范围和其他离散集中获取值；ATM 利用递归特征消除法等贪婪优化算法，旨在寻找最佳性能的特征子集。

在模型选择和超参数优化部分，Auto-Sklearn 通过整合网格搜索和随机搜索实现超参数优化，并提供了基于 sklearn 的封装功能，使得用户能够直接利用 sklearn 中的机器学习模型进行高效应用；Auto-Weka 考虑了 WEKA 中的多个分类算法，支持多种分类器算法，如决策树、朴素贝叶斯和支持向量机等，通过启发式搜索和随机搜索来进行超参数优化；TPOT 使用遗传算法进行自动模型选择和超参数优化，通过进化算法来探索可能的流水线空间并且自动选择最优模型和超参数组合；ATM 提供不同的自动机器学习工具来简化特征选择、转换和模型选择过程，其更侧重于自动机器学习流程的简化。

最后在模型评估部分，大多数AutoML工具采用交叉验证策略评估模型性能，即在训练数据集上训练模型，并利用验证数据集评估其性能，通过准确率、精确率、召回率和F1分数等指标综合衡量模型效果，一些工具和框架还支持自定义评估函数以适应不同的评估需求。

综上所述，对于Auto-Sklearn、Auto-Weka、TPOT、ATM而言它们都使用一些方法来搜索最佳的模型配置帮助用户构建高性能的机器学习模型，差异在于它们基于不同的机器学习模型库使用了不同的方法和优化策略来自动化生成机器学习管道，所以其最终生成的模型性能也是不同的。

# 4.2.2 遗传算法优化原理

遗传算法是一种模拟自然选择和遗传机理的搜索算法，它将问题的每个可能解编码为个体（染色体），多个个体组成种群（所有可能解的集合），通过模拟繁殖、杂交和突变过程来寻找最优解。

为方便说明，引出如下例子。给定一个函数表示为公式（4-1）：

$$
y = x ^ {4} + x ^ {3} + x ^ {2} + x \tag {4-1}
$$

上述公式旨在解决如何通过计算机自动生成最相似的表达形式。首先要给出一组包含变量和操作符节点的合理的原始集，从公式（4-1）看出此函数需使用加法“+”以及指数，其中将四个  $x$  相乘得到  $x^4$  ，同时需要除法“/”、减法“-”在回归函数数值过大时进行调整，同时增加正余弦和取反的相关操作符，得到原始集如公式（4-2）所示：

$$
o p e r a t o r s e t = \{+, -, \times , /, n e g, \sin , \cos \} \tag {4-2}
$$

除此之外，如果不指定函数的变量可能会得到公式（4-3）的错误表达：

$$
y = z ^ {4} + h ^ {3} + x ^ {2} + x \tag {4-3}
$$

所以通过使用终结符集（Terminal Set）对可选参数变量或者常量进行指定，根据式（4-1）设定其对应的终结符集如公式（4-4）所示：

$$
\text {t e r m i n a l} = \{x, - 1, 0, 1 \} \tag {4-4}
$$

最终得到原始集（Primitive Set），该集合由上述操作符集以及终结符集共同构成，并且在原始集中随机抽取每次所需的节点。

在上述例子中，设定遗传算法当中的种群为100，进化代数设置为100，对应使用交叉以及变异的概率为0.6、0.1推动进化进程，使用基于Python的遗传算法进化计算框架DEAP[67]最终得到的树形结构为图4-1所示：

![](images/03daa1ae8b7255eed47b7eea56b5f4b03e6fb038917891da6e4546cf39dc8202.jpg)  
图4-1 使用DEAP框架生成的符号回归  
Fig. 4-1 Symbolic regression generated using the DEAP framework

对上图所示的树形结构转化为程序代码为：add(add(x,0),mul(add(add add(mul(mul(x,x),x),add(mul(x,x),x)),0),0),x))。在优化过程中，对最终生成的程序在定义域内  $x \in [-1.0,1.0)$  设置间隔为0.1的方式来获得20个点，将这些点作为函数的输入参数，将种群个体的适应度设置为最终计算得到的函数值以及公式（4-1）的均方误差MSE，优化方向就是将该值进行最小化，得到上述种群的MSE error的值为0.1005。

本研究将通过上述遗传思想，在知识图谱推荐的领域相关优先的管道前提下，

将其作为个体找到最适合给定数据集的管道配置。

# 4.3 基于知识图谱的遗传算法管道选择(GA-AutoML-PL)

本节将详细地介绍基于知识图谱的遗传算法管道选择方法（GA-AutoML-PL），该方法基于知识图谱推荐的领域相关优先的候选管道前提下，利用遗传算法对其进行优胜劣汰，能够有效针对非单一条件下的 AutoML 工具选择出全局最优解，即最优管道配置，并给出相应的算法描述和流程设计。

# 4.3.1 算法对比描述

本文提出的方法旨在选择出对于给定数据集来说最优的管道配置，上一章已证明将自动机器学习知识图谱作为参考知识库能为给定数据集和任务找到适合的超参数并提高其性能结果，本章将首先在不同AutoML工具没有知识图谱推荐的超参数情况前提下，将多个管道视作遗传算法的个体，并对其进行遗传操作，通过最后得到的性能指标来验证遗传算法对于管道选择的有效性。然后在不同AutoML工具得到知识图谱推荐的超参数指导下生成多个管道，同样将其作为遗传算法的个体并进行遗传操作，一方面验证遗传算法的有效性，另一方面验证知识图谱推荐的作用。上述设计的目标均是为了优化自动机器学习生成模型的预测性能。

对于遗传算法来说，该算法不仅克服了群体搜索领域的局限性，还可以在全局性解决方案上进行收集信息和探索，遗传算子在搜索时只使用适应度函数作为过滤指标在很大程度上能够减少搜索过程当中的工作量。对于应用了遗传算法的TPOT工具而言，该工具的实现形式通过将AutoML要搜索的ML模型和超参数定义成原始集、终结符集和操作符集等作为元素集合，通过定义种群的大小，当种群经过generation代数的进化后，说明TPOT搜索到了其认为最适合的机器学习管道，此时其输出即为一个进化历史最优的机器学习管道。在其训练过程中，TPOT以交叉验证的方式对机器学习管道的性能进行全面评估，TPOT的核心代码如算法4-1所示。

# 算法4-1：TPOT算法[8]

输入：原始集 Primitive Set：多个类型的常用机器学习模型及对应超参数的集合。终端集 Terminal Set：机器学习管道的输入、操作符集 Operator：各种整合多个 Dataflow 的机器学习方法、进化代数 generation、种群大小 Population、交叉概率 pMate、变异概率 pMutate 和样本数据集 dataset

输出：一个历史最优的机器学习管道

# 算法4-1：TPOT算法[8]

1．初始化种群：记录 代数  $= 0$  
2. do  
3. ML 管道集合 = ML 管道组成编译种群中的单个个体  
4. 种群每个个体的 fitness = 每个管道的 dataset 上的 cv-10 准确率的平均  
5. 对种群进行选择、交叉、变异操作  
6. 记录代数  $=$  记录代数  $+1$  
7. While 记录代数  $<$  generation  
8. 返回进化历史中最优的机器学习管道

鉴于 TPOT 应用遗传算法的思想，本文的 GA-AutoML-PL 方法的目的同样是为给定数据集找到最适合于该数据集的机器学习管道，但不局限于 TPOT 这一个自动机器学习工具，所以在该方法中表示为个体的管道不局限于 TPOT 中的机器学习模型和超参数。通过模拟进化过程，持续搜索并优化问题的解决方案，同时增加了多个最优解的可能性。GA-AutoML-PL 方法的核心代码如算法 4-2 所示。

# 算法4-2：GA-AutoML-PL方法

输入：样本数据集 dataset、原始集 Primitive Set、种群大小 Population、进化代数 generation、交叉概率 pMate、变异概率 pMutate、种群选择函数

输出：历史最优的机器学习管道

1．初始化种群；设定最大进化代数MaxGen//每个个体表示一个基于知识图谱推荐的候选AutoML管道  
2. for（Gen = 0; Gen<MaxGen; Gen++) do //主循环  
3. fitness[i] = 评估函数(i) //评估函数根据实际任务需求定义，例如准确率、召回率等  
4. 对种群执行选择、交叉和变异操作  
5.  $\mathrm{Pop} = \mathrm{Pop\_new} / /$  替换种群  
6. 记录代数  $=$  记录代数  $+1$  
7. end for  
8. 返回进化历史中最优的机器学习管道

同样是基于遗传算法的理论，和 TPOT 相比，本文所提 GA-AutoML-PL 方法与其目的相同，都是要找到全局最优的管道配置。但是所优化的目标不同，TPOT 是基于遗传算法优化一个管道，而 GA-AutoML-PL 方法则是根据已有管道进行后续优化，可以说 GA-AutoML-PL 方法是经过知识图谱根据领域相关优先推荐后对其进行基于遗传算法的全局优化，同时将问题变成了对自动机器学习工具在跨领域任务上得到全局最优管道的问题，并且整个解空间也发生了变化，通

过一层一层的选择，保持解的多样性有助于发现更多可能的最佳管道配置。将本文所提GA-AutoML-PL方法和TPOT优化原理的不同进行详细对比，具体如表4-1。

表 4-1 TPOT 和 GA-AutoML-PL 的区别和侧重点  
Tab. 4-1 Differences and emphases between TPOT and GA-AutoML-PL  

<table><tr><td>方法</td><td>TPOT</td><td>GA-AutoML-PL</td></tr><tr><td>目标</td><td>为给定数据集自动寻找最合适的机器学习管道</td><td>在给定数据集和知识图谱推荐的候选管道的前提下，自动寻找最优的管道</td></tr><tr><td>个体</td><td>表示的是机器学习管道</td><td>知识图谱根据领域相关优先推荐的候选管道</td></tr><tr><td>原始集</td><td>不同的传统ML模型，如决策树、支持向量机等及其对应的超参数搜索范围，以及各种机器学习方法，如预处理技术、特征工程方法。</td><td>候选管道中包含的各种机器学习模型和方法，以及对应的超参数空间</td></tr><tr><td>特性</td><td>基于传统机器学习管道的AutoML</td><td>基于知识图谱推荐的自动机器学习管道增强</td></tr></table>

# 4.3.2 算法流程设计

基于第二章所介绍的遗传算法相关理论及技术和上一节介绍的算法描述，给出本文提出的基于知识图谱的遗传算法管道选择方法（GA-AutoML-PL）的流程如图4-2所示。

在管道选择过程中，首先初始化遗传算法的个体和相关参数，每个个体代表着一个基于知识图谱推荐的领域相关优先的AutoML管道。在遗传算法的进化过程中，首先根据给定的训练集生成管道个体，并计算对应的适应度评估函数以评价个体的优劣。随后，通过遗传算法的选择、交叉和变异操作对个体进行更新，并在每次更新后继续计算其适应度评估函数，直至达到最大迭代次数。最终，挑选出具有最大适应度值的个体，即为最优管道配置。

获得最优的管道个体构造之后进入到性能评估过程。在性能评估过程当中，原始管道个体对应的管道配置都将变换为新的进化后的配置值，随着进化过程的进行，原始数据集的特征对应的训练数据和测试数据将不断更新。新生成的管道配置将结合新的训练数据，重新输入到AutoML中开始建模训练，然后在更新后

的测试数据集上测试所得模型以评估其预测性能，从而全面评价经过遗传算法进化后的管道个体。

![](images/4c107d5f5a07c9476f670cd36737975b5edcd4b1705e7e56c805954210f393c1.jpg)  
图4-2GA-AutoML-PL方法流程图  
Fig. 4-2 GA-AutoML-PL methodology flowchart

针对上述管道选择方法，本文所提方法对遗传算法中个体的表示和适应度评估函数进行改进，因此本文将主要探讨遗传算法中个体的表示和适应度评估函数的设计。

# 4.3.3 遗传算法个体表示

基于知识图谱的遗传算法管道选择方法中，遗传算法的个体可以表示为自动机器学习管道各个步骤的不同配置，具体来说，个体通常由单一的染色体或由一系列基因共同构成，每个基因代表一个特定的管道配置。个体的基因可表示为二进制字符，从而每个基因对应一个二进制位，对于基因的长度可以根据问题的复杂度以及搜索空间的大小进行调整，例如一个机器学习管道由多个步骤组成则每

个步骤都可以由一个基因表示，对基因的取值可以是 0 或 1，分别表示该基因被排除或被选中；将个体的基因表示为整数，整数基因可以对应于机器学习管道中的不同配置，例如一个管道中有多个超参数，每个超参数可以由一个基因表示，基因的取值范围可以是整数集合以此来表示该超参数的不同可能取值；当个体的基因表示为实数，则实数基因对应于机器学习管道中的连续性参数或连续型配置，例如一个管道中的某个参数是一个连续的实数范围则该参数可以由一个实数基因表示。

# 4.3.4 适应度评估函数

除了个体表示之外，适应度评估函数的设定同样对进化过程的质量产生重要影响，这一函数的设置直接关系到个体优劣的评价。适应度评估函数用来评估个体的“生存能力和繁殖能力”，其值越高表示该个体越符合问题的要求，GA-AutoML-PL方法采用的适应度评估函数融合了建模准确度和非重叠度指标，形成ANO函数，该函数作为进化过程的指导，优化遗传算法的搜索效率。其中采用每个个体中管道的准确率性能指标作为建模准确度进行度量。在多目标问题处理中通常有两种方式：1. 基于非支配解；2. 基于数学计算的方式将多目标变为单目标继而进行处理。本文所提方法采用第二种方式将多目标指标转换为单指标，因为第一种方式中基于非支配解处理方式相对更复杂。将多目标指标转换为单目标指标的方式有乘法“×”和加法“+”，因为建模准确度指标和数据分布对于适应度评估函数来说都是重要的目标，所以这两个指标值都不能过低，故本文所提方法使用的适应度评估函数以乘法的方式对两个指标进行计算，公式（4-5）所示为适应度评估函数ANO：

$$
A N O (X) = A C C (X) * N O D (X) \tag {4-5}
$$

其中， $X$  是进化后的个体基因对应的数据， $ACC(X)$  是该管道对应的交叉验证准确率， $NOD(X)$  是非重叠度指标，后续实验中采取10折交叉验证的方式得到交叉验证准确率。

# 4.4 实验验证及分析

# 4.4.1 数据集介绍

除了3.4.1节所述的Adult和WDBC数据集，本实验使用的数据集还增添了WBC数据集、Tic-tac-toe数据集和Iris（鸢尾花）数据集，使用这三个数据集是为了对比TPOT和GA-AutoML-PL方法进行的独立实验，为了考察同样基于遗传算法GA-AutoML-PL方法在鉴于TPOT的前提下优化任务的效果。其中，威斯康星州乳腺癌细胞核特征数据集（WBC）和WDBC数据集均专用于乳腺癌诊断，

为相关领域研究提供了宝贵的数据资源，但之间存在一些差异，WBC数据集主要关注细胞核的形态学特征，涵盖了细胞核在10个方面的32维特征数据，具体包括半径、纹理、周长、面积等关键指标，而WDBC数据集相对更为全面，WBC数据集则更关注于细胞核的特征分析。Tic-tac-toe数据集全称为井字棋数据集，井字棋是一种决策类下棋游戏，该数据集是一个多类分类任务的数据集，主要用于预测玩家在井字棋游戏中的下一步行动，其中每个样本代表棋盘上的一个状态，包括棋盘上所有方块的标记，每个样本有9个属性，即棋盘的9个方块的状态，其目标是根据这些属性来预测玩家下一步的最佳行动。Iris（鸢尾花）数据集是机器学习任务中常用的分类实验数据集，该数据集包含了三种不同种类的鸢尾花（Iris-setosa、Iris-versicolor、Iris-virginica）的150个样本，每个样本均具有四项特征：花萼长度、花萼宽度、花瓣长度和花瓣宽度，这四个属性被用来预测鸢尾花属于上述三个种类中的哪一类[68]。

# 4.4.2 评价指标和对比模型

在 4.3.4 节中提到本方法基于遗传算法中的适应度评估函数由每个个体中管道的准确率性能指标组成，所以本实验针对数据集在各个模型上的准确率（ACC）进行操作。

采用 AutoML 知识图谱推荐管道中的原始模型作为参照，与 TPOT 及本文提出的 GA-AutoML-PL 方法进行对比，以验证遗传算法在提升性能方面的有效性。其中，经过知识图谱的推荐预选，给定数据集最终确定了以下参考模型以供对比：GRU-SVM、Linear Regression、MLP、Nearest Neighbor、Softmax Regression、SVM。

# 4.4.3 实验设置

尽管AutoML工具能自动化地搜索机器学习管道，其基础模型集的搜索范围仍然受到一定的限制，所以对于TPOT来说需要预先设置一些超参数，包括种群大小、进化代数等。以下是针对TPOT和本文所提GA-AutoML-PL方法中遗传算法相关的预设超参数，分别如表4-2、表4-3所示，在WDBC数据集中使用到的基准模型及TPOT和本文所提GA-AutoML-PL方法对应的参数配置如表4-4所示，其中在TPOT中搜索到的最优机器学习管道如表4-5所示。

表 4-2 TPOT 的遗传算法超参数设置  
Tab. 4-2 GA hyperparameter Settings for TPOT  

<table><tr><td>超参数</td><td>设置值</td></tr><tr><td>Population</td><td>10</td></tr><tr><td>Generation</td><td>10</td></tr><tr><td>选择操作使用的算法</td><td>3-tournament（锦标赛算法）[69]</td></tr><tr><td>交叉方式及对应概率</td><td>单点交叉：90%</td></tr><tr><td>变异方式及对应概率</td><td>单点变异：10%</td></tr><tr><td>适应度函数</td><td>一般基于准确率</td></tr><tr><td>搜索时间</td><td>1-7分钟（基于core i7）</td></tr></table>

表 4-3 GA-AutoML-PL 方法的超参数设置  
Tab. 4-3 Hyperparameterization of the GA-AutoML-PL methodology  

<table><tr><td>参数名</td><td>参数值</td><td>描述</td></tr><tr><td>Population</td><td>10</td><td>每一轮迭代中，个体的个数</td></tr><tr><td>Generation</td><td>10</td><td>取值10</td></tr><tr><td>适应度函数</td><td>公式（4-5）所示：ANO(X)=ACC(X)*NOD(X)</td><td>将基于知识图谱推荐的管道得到的准确率和非重叠度指标结合得到的ANO函数</td></tr><tr><td>交叉方式及概率</td><td>单点交叉，交叉概率：50%</td><td>选择相邻两个个体进行交换操作[70]</td></tr><tr><td>变异方式及概率</td><td>单点变异，变异概率：20%</td><td>对个体中特定基因实施变异操作</td></tr><tr><td>选择算法</td><td>3-tournament</td><td>锦标赛算法</td></tr></table>

表4-4中，机器学习模型的超参数由第一列所示，第二列及第三列给出用于对比的基准模型及其对应超参数，第四列表示TPOT管道模型以及本文所提GA-AutoML-PL方法，因为本文所提方法基于TPOT工具的遗传算法原理，所以对TPOT和GA-AutoML-PL使用相同的超参数配置。

表 4-4 基准模型及 TPOT 和 GA-AutoML-PL 对 WDBC 搜寻出的模型超参数  
Tab. 4-4 The benchmark model and the model hyperparameters searched by TPOT and GA-  
AutoML-PL on WDBC  

<table><tr><td>超参数</td><td>GRU-SVM</td><td>Linear Regres-sion</td><td>MLP</td><td>Nearest Neighb or</td><td>Softmax Regressio n</td><td>SVM</td><td>*TPOT</td><td>*GA-AutoML-PL</td></tr><tr><td>BatchSize</td><td>128</td><td>128</td><td>128</td><td>N/A</td><td>128</td><td>128</td><td></td><td></td></tr><tr><td>Cell Size</td><td>128</td><td>N/A</td><td>[500,500, 500]</td><td>N/A</td><td>N/A</td><td>N/A</td><td></td><td></td></tr><tr><td>Dropout Rate</td><td>0.5</td><td>N/A</td><td>None</td><td>N/A</td><td>N/A</td><td>N/A</td><td rowspan="3" colspan="2">搜索到的最优机器学 习管道在表4-5</td></tr><tr><td>Epochs</td><td>3000</td><td>3000</td><td>3000</td><td>1</td><td>3000</td><td>3000</td></tr><tr><td>Learning Rate</td><td>1e-3</td><td>1e-3</td><td>1e-2</td><td>N/A</td><td>1e-3</td><td>1e-3</td></tr><tr><td>Norm</td><td>L2</td><td>N/A</td><td>N/A</td><td>L1,L2</td><td>N/A</td><td>L2</td><td></td><td></td></tr><tr><td>SVM C</td><td>C=5</td><td>N/A</td><td>N/A</td><td>N/A</td><td>N/A</td><td>C=5</td><td></td><td></td></tr><tr><td>评估方式</td><td colspan="6">训练、测试集划分：70%、30%</td><td>管道性能 的CV-10</td><td>公式(4-5) 中的 ANO</td></tr></table>

表 4-5 搜索到的最优机器学习管道  
Tab. 4-5 The best machine learning pipeline found  

<table><tr><td>数据集</td><td>TPOT搜索的最优ML管道配置[8]</td></tr><tr><td>Adult</td><td>GradientBoostingClassifier(input_matrix,learning_rate=0.1,max_depth=4,max_features=0.6500000000000001,min_samples_leaf=15,min_samples_split=10,n_estimators=100,subsample=0.8500000000000001)</td></tr><tr><td>WDBC</td><td>PCA(iterated_power=8,svdSolver=&quot;randomized&quot;),LogisticRegression(C=10.0,dual=False,max_iter=2000,penalty=&quot;12&quot;)</td></tr><tr><td>WBC</td><td>RandomForestClassifier(bootstrap=True,criterion=&quot;entropy&quot;,max_features=0.15000000000000002,min_samples_leaf=7,min_samples_split=19,n_estimators=100)</td></tr><tr><td>Tic-tac-toe</td><td>GradientBoostingClassifier(learning_rate=0.5,max_depth=4,max_features=0.25,min_samples_leaf=17,min_samples_split=12,n_estimators=100,subsample=0.900000000000001)</td></tr><tr><td>Iris</td><td>PolynomialFeatures(degree=2,include.bias=False,interaction_only=False),Decision TreeClassifier(criterion=&quot;gini&quot;,max_depth=5,min_samples_leaf=5,min_samples_split=9)</td></tr></table>

# 4.4.4 GA-AutoML-PL方法在数据集上的实验结果及分析

1. 首先在 WDBC 数据集上进行实验并分析。将 TPOT 和本文所提 GA-Auto ML-PL 方法通过 WDBC 数据集进行实验，并将其实验结果和其他基准模型进行对比。

从表4-5可知，TPOT在WDBC数据集上搜索到的管道中给出的模型是LogisticRegression模型，该模型通过PCA降维数据预处理，将计算功率法的迭代次数设置为8，在数据量大且维度多同时主成分数目比例较低时设置svdSolver='randomized'，默认选择L2正则化。

WDBC 数据集在 GRU-SVM、Linear Regression、MLP、Nearest Neighbor-L1、Nearest Neighbor-L2、Softmax Regression、SVM、TPOT、GA-AutoML-PL上得到的准确率如表 4-6 所示，从中得知，对于 WDBC 数据集，在常用的基准参考模型中表现良好的只有 MLP 多层感知器，其准确率能够达到  $99.04\%$  。而 WDBC 数据集在其他的基准模型上产生的准确率结果没有在 TPOT 和 GA-AutoML-PL 上效果好。并且同是基于遗传算法，本文提出的 GA-AutoML-PL 所得结果要优于 TPOT。

表 4-6 在 WDBC 数据集上的各个模型性能结果  
Tab. 4-6 Performance results for each model on WDBC dataset  

<table><tr><td>算法</td><td>Accuracy (%)</td><td>来源</td></tr><tr><td>GRU-SVM</td><td>93.75</td><td>[71][72]</td></tr><tr><td>Linear Regression</td><td>96.09</td><td></td></tr><tr><td>MLP</td><td>99.04</td><td></td></tr><tr><td>Nearest Neighbor-L1</td><td>93.56</td><td></td></tr><tr><td>Nearest Neighbor-L2</td><td>94.73</td><td></td></tr><tr><td>Softmax Regression</td><td>97.65</td><td></td></tr><tr><td>SVM</td><td>96.09</td><td>[71]</td></tr><tr><td>*TPOT</td><td>97.51</td><td></td></tr><tr><td>*GA-AutoML-PL</td><td>99.11</td><td></td></tr></table>

2. 接着在 Adult 数据集上进行实验并分析。将 TPOT 和本文所提 GA-AutoML-PL 方法通过 Adult 数据集进行实验，并将实验结果与其他基准模型进行了对比。

实验结果如表 4-7 所示。其中列出了 UCI 中 Adult 数据集对应页面的官方提供的其他基准模型以及研究学者们提供的一些相关实验结果，还列出了 TPOT 和

本文所提方法 GA-AutoML-PL 对应的实验结果。

表 4-7 在 Adult 数据集上的各个模型性能结果  
Tab. 4-7 Performance results for each model on Adult dataset  

<table><tr><td>采用的算法</td><td>错误率（%）</td><td>来源</td></tr><tr><td>C4.5</td><td>15.54(+/-0.30)</td><td rowspan="3">[73]</td></tr><tr><td>NBTree</td><td>14.10(+/-0.28)</td></tr><tr><td>Naive-Bayes</td><td>16.12(+/-0.30)</td></tr><tr><td>C4.5-auto</td><td>14.46</td><td rowspan="6">[74]</td></tr><tr><td>Nearest-neighbor(1)</td><td>21.42</td></tr><tr><td>Nearest-neighbor(3)</td><td>20.35</td></tr><tr><td>XGBoost[75]</td><td>13.28</td></tr><tr><td>*TPOT</td><td>13.31</td></tr><tr><td>*GA-AutoML-PL</td><td>12.32</td></tr></table>

从表中所列实验结果可知，本文所提方法GA-AutoML-PL要优于一般的基准模型，相比人工设计的算法XGBoost要略有优势，并且比同样基于遗传算法的TPOT所得结果要略优一些。

# 4.4.5 GA-AutoML-PL 方法和 TPOT 在更多数据集上的对比分析

上节实验针对本文所提方法 GA-AutoML-PL 和其他的基准模型进行对比实验来评估所提方法在遗传算法的基础上对管道优化的有效性。本节将同样基于遗传算法的 TPOT 和 GA-AutoML-PL 方法进行综合对比分析，探索所提方法在基于遗传算法的 TPOT 的基础上所作的改进是否得到优化。TPOT 和 GA-AutoML-PL 在不同数据集上进行实验得到的分类准确率对比结果如图 4-3 所示。

其中，针对每个数据集进行两种度量，TPOT（cv-10）是TPOT工具搜索到一个管道后，通过实施10折交叉验证对初始数据进行评估。GA-AutoML-PL则是经过知识图谱推荐的领域相关优先的管道作为遗传算法的个体进行遗传操作得到最优管道的准确率，其中为了综合考虑进化过程中的准确性和计算效率，本实验基于上一章知识图谱推荐的TOP-20的个体作为种群大小。

GA-AutoML-PL和TPOT在多个通用数据集上进行实验得到的具体准确率数据如表4-8所示。

![](images/663bddd684a937dc36528936a0ba2dcbce8e2ffc501c4dcdc940936e0b67bfe0.jpg)  
图4-3 TPOT和GA-AutoML-PL在多个通用数据集上的对比结果  
Fig. 4-3 Comparison results of TPOT and GA-AutoML-PL on multiple general datasets

表 4-8 TPOT 和 GA-AutoML-PL 的对比实验  
Tab. 4-8 Comparative experiments of TPOT and GA-AutoML-PL  

<table><tr><td>数据集</td><td>特征个数</td><td>方法</td><td>准确率（%）</td></tr><tr><td rowspan="2">Adult</td><td rowspan="2">14</td><td>TPOT</td><td>86.69</td></tr><tr><td>GA-AutoML-PL</td><td>87.68</td></tr><tr><td rowspan="2">WDBC</td><td rowspan="2">30</td><td>TPOT</td><td>97.51</td></tr><tr><td>GA-AutoML-PL</td><td>99.11</td></tr><tr><td rowspan="2">WBC</td><td rowspan="2">10</td><td>TPOT</td><td>96.43</td></tr><tr><td>GA-AutoML-PL</td><td>97.33</td></tr><tr><td rowspan="2">Tic-tac-toe</td><td rowspan="2">9</td><td>TPOT</td><td>90.45</td></tr><tr><td>GA-AutoML-PL</td><td>96.75</td></tr><tr><td rowspan="2">Iris</td><td rowspan="2">4</td><td>TPOT</td><td>97.23</td></tr><tr><td>GA-AutoML-PL</td><td>98.87</td></tr></table>

从上述实验中所使用到的五个数据集分别使用不同的方法得到的准确率可知，本文所提方法GA-AutoML-PL相比TPOT而言，该方法在基于遗传算法的TPOT的基础之上做出改进，其在不同的数据集上得到的准确率性能都要优于TPOT，证明了所提方法具有更优的效果。

# 4.5 本章小结

本章首先介绍 AutoSklearn、Auto-Weka、TPOT、ATM 这几种不同的 AutoML 工具完成机器学习全流程时每个步骤存在差异，所以它们对同一个数据集来说得到的性能结果可能不同。接着介绍了遗传算法的优化原理，并在遗传算法的基础之上介绍了基于知识图谱的遗传算法管道选择方法（本文所提方法）。基于以上理论，对比分析了 TPOT 和在 TPOT 基础上进行改进的本文所提方法以及几个常用的机器学习基准模型在 WDBC、Adult、WBC、Tic-tac-toe 和 Iris 这几个不同数据集上的表现，从实验结果中证明了本文所提优化方法在基于遗传算法并且在 TPOT 基础上进行改进能够得到更优越的性能。

# 第5章 结论

# 5.1 研究总结

自动机器学习（AutoML）能够自动执行机器学习（ML）中的重复性任务，从而减少人工干预并且提高工作效率，旨在降低机器学习应用的门槛，使得非机器学习领域的专家用户也能轻松利用机器学习在更多实际场景中的应用。但是不同领域的任务存在数据上的差异，AutoML面对不同领域数据集和任务时缺乏领域相关的超参数和管道选择的先验知识支撑，训练模型时局限于一个特定的机器学习库技术，导致在执行新任务时无法全局性地考虑到领域相关的知识。为解决该问题，本文旨在探索基于知识库对自动机器学习性能优化的作用，并且在知识图谱的图结构知识库基础上对于自动机器学习的优化效果进行了研究，主要贡献如下：

（1）针对基于知识图谱在跨领域数据集任务中超参数优化的问题，本文在知识图谱提供领域相关元知识的基础上，提出了一种基于知识图谱的超参数推荐指导模型（KGHPO）。该模型基于本文构建的自动机器学习的知识图谱，将不同领域的数据集、任务、算法和超参数等实体节点及其属性信息作为元数据信息，融合注意力机制和图神经网络的推荐系统，更多关注领域相关的数据集和超参数之间的高阶关系，实现相似数据集任务的超参数值指导参考，并将推荐的超参数值应用至AutoML工具中。通过知识图谱推荐有效性实验证明，知识图谱推荐能为给定数据集带来更准确的超参数推荐，从而提高机器学习模型的预测准确性。同时本文还做了与经典自动机器学习工具的对比实验，证明了所提模型在自动机器学习超参数优化方面优于一般自动机器学习工具。  
（2）针对当前AutoML工具在训练模型过程中管道的全局优化这一问题，提出了一种基于知识图谱的遗传算法管道选择方法（KG-AutoML-PL）。该方法在基于遗传算法的TPOT工具上进行改进，将知识图谱推荐的领域相关优先的几组候选管道替代TPOT原始的随机个体，通过遗传操作模拟不同管道之间的组合得到适应度最高的个体，即最优的机器学习管道。通过将知识图谱推荐的领域相关优先的几组候选管道作为基准进行对比实验，证明了本文所提方法对机器学习模型的预测和分类性能优化具有一定有效性。同时通过对比TPOT工具和本文所提方法在多个不同数据集上的性能表现，证明了本文所提方法在基于遗传算法的同时对TPOT工具进行改进能够得到更优的性能表现。

# 5.2 未来展望

本文针对自动机器学习的预测和分类性能优化进行了深入研究，提出了两种优化自动机器学习性能的方法。通过实验验证了所提方法的有效性和可行性，为机器学习领域的发展提供了有力支持。但同时存在如下一些不足之处，仍需要在今后的学习中进行更深入的研究。

（1）在本文所提的第一种方法中，对于数据集和任务的超参数推荐是引入了自动机器学习的知识图谱作为先验知识，该知识图谱作为一个知识库给予相似任务的参考值，但是随着新技术和方法的不断出现，要不断对该知识图谱进行完善和补全，才能保证推荐结果的最优性，所以未来将针对自动机器学习知识图谱的补全工作进行研究，使之能够实时囊括到最新的数据集和任务实体及其属性信息。  
(2) 在本文所提的第二种方法中, 所提方法对数据集的训练和验证采用了机器学习中的分类任务, 因此提出的方法对于机器学习的回归、聚类等任务学习能力较弱, 在未来的工作中需要继续引入对于分类任务以外的任务类型来训练本文所提方法, 使之能够针对自动机器学习中不同的任务类型进一步优化其性能。  
（3）在本文提出的两种方法中，无论是基于知识图谱的推荐模型还是基于遗传算法的管道选择，当模型参数较大时需要的训练时间也较长，导致所占内存也较高，未来将继续优化所提模型和方法。将针对所提方法朝着更多新技术和更多类型的任务发展，使得所提模型和方法能够在更多机器学习任务场景中实时应用。

# 参考文献

[1] Chauhan K, Jani S, Thakkar D, et al. Automated Machine Learning: The New Wave of Machine Learning[C]. IEEE. 2020 2nd International Conference on Innovative Mechanisms for Industry Applications (ICIMIA). Bangalore: IEEE, 2020: 205-212.  
[2] Alamin, Uddin, Gias, et al. Challenges and Barriers of Using Low Code Software for Machine Learning[CP/OL]. https://arxiv.org/pdf/2211.04661.pdf, 2022-11-09.  
[3] Zeng Y, Zhang J. A Machine Learning Model for Detecting Invasive Ductal Carcinoma with Google Cloud AutoML Vision[J]. Computers in Biology and Medicine, 2020, 122(1): 2-8.  
[4] Petro, Pavlo. Grid Search, Random Search, Genetic Algorithm: A Big Comparison for NAS[CP/OL]. http://arxiv.org/pdf/1912.06059.pdf, 2019-12-12.  
[5] Shahriari B, Swersky K, Wang Z, et al. Taking the Human Out of the Loop: A Review of Bayesian Optimization[J]. Proceedings of the IEEE, 2016, 104(1): 148-175.  
[6] Ryan E G, Drovandi C C, Mcgree J M, et al. A Review of Modern Computational Algorithms for Bayesian Optimal Design[J]. International Statistical Review, 2016, 84(1): 128-154.  
[7] Sourabh K, Sumit S C, Vijay K. A Review on Genetic Algorithm: Past, Present, and Future[J]. Multimedia Tools and Applications, 2021, 80(4): 8091-8126.  
[8] 曹京勋. 基于遗传编程特征合成的 AutoML-TPOT 管道优化方法[D]. 长春：吉林大学，2021: 20-52.  
[9] Yang S, Li M, Liu X, et al. A Grid-Based Evolutionary Algorithm for Many-Objective Optimization [J]. IEEE Transactions on Evolutionary Computation, 2013, 17(5): 721-736.  
[10] Ali Y A, Awwad E M, Razgan M, et al. Hyperparameter Search for Machine Learning Algorithms for Optimizing the Computational Complexity[J]. Processes, 2023, 11(2): 349-368.  
[11] Lu ZC, Cheng R, Jin YC, et al. Neural Architecture Search as Multiobjective Optimization Benchmarks: Problem Formulation and Performance Assessment[CP/OL]. https://arxiv.org/pdf/2208.04321.pdf, 2022-08-08.  
[12] He X, Zhao KY, Chu XW. AutoML: A survey of the state-of-the-art[J]. Knowledge-Based Systems, 2021, 212(5): 11-26.  
[13] Pan SJ, Yang Q. A Survey on Transfer Learning[J]. IEEE Transactions on Knowledge and Data Engineering, 2010, 22(10): 1345-1359.  
[14] Matthias F, Aaron K, Katharina E, et al. Auto-sklearn: Efficient and Robust Automated Machine Learning[M]. Switzerland: Springer Cham, 2019: 113-134.  
[15] Nick E, Jonas M, Alexander S, et al. AutoGluon-Tabular: Robust and Accurate AutoML for

Structured Data[CP/OL]. https://arxiv.org/pdf/2003.06505.pdf, 2020-05-13.  
[16] Frank H, Chris T, Holger H, et al. Auto-WEKA: Combined Selection and Hyperparameter Optimization of Classification Algorithms[C]. Rayid Ghani. Proceedings of the 19th ACM SIGKDD international conference on Knowledge discovery and data mining. New York: Association for Computing Machinery, 2013: 847-855.  
[17] 张钰, 刘建伟, 左信. 多任务学习[J]. 计算机学报, 2020, 43(7): 1340-1378.  
[18] 黄平. 基于知识图谱和注意力机制的推荐系统研究与实现[D]. 武汉：中南财经政法大学，2023: 3-60.  
[19] 惠孚，田玲，高辉，等．一种基于知识图谱与注意力机制的推荐方法：CN115374288A, CN202210890992.4[P]. 2022.  
[20] 延照耀，丁苍峰，马乐荣，等. 面向图神经网络的知识图谱嵌入研究进展[J]. 计算机科学与探索, 2023, 17(8): 1793-1813.  
[21] 李志飞. 基于神经网络的知识图谱推理研究[D]. 武汉：华中师范大学，2022: 14-81.  
[22] 王文湛. 融合知识图谱嵌入和自注意力机制的中文文本蕴含识别方法研究与应用[D]. 南昌: 南昌大学, 2023: 8-55.  
[23] 唐宏, 范森, 唐帆, 等. 融合知识图谱与注意力机制的推荐算法[J]. 计算机工程与应用, 2022, 58(5): 94-103.  
[24] Cheng H T, Koc L, Harmsen J, et al. Wide & deep learning for recommender systems [CP/OL]. http://arxiv.org/pdf/1606.07792.pdf, 2016-06-24.  
[25] 彭永梅, 童向荣. 基于知识图谱的轻量级图卷积网络推荐[J]. 南京大学学报(自然科学), 2023, 59(6): 937-946.  
[26] 吴国栋, 王雪妮, 刘玉良. 知识图谱增强的图神经网络推荐研究进展[J]. 计算机工程与应用, 2023, 59(4): 18-29.  
[27] 刘欢，李晓戈，胡立坤，等. 基于知识图谱驱动的图神经网络推荐模型[J]. 计算机应用, 2021, 41(7): 1865-1870.  
[28] 李鹏宇, 江云松, 高猛. 基于知识图谱和自动机器学习的软件缺陷预测[J]. 空间控制技术与应用, 2021, 47(02): 10-16.  
[29] 曹先帅. 基于知识图谱的机器学习算法推荐模型研究及实现[D]. 济南：山东大学，2022: 4-51.  
[30] 王春楠. 知识驱动的自动化机器学习关键技术研究[D]. 哈尔滨: 哈尔滨工业大学, 2023: 3-20.  
[31] Kotthoff L, Thornton C, Hoos H H, et al. Auto-WEKA 2.0: Automatic Model Selection and Hyperparameter Optimization in WEKA[J]. Journal of Machine Learning Research, 2017,

18(25): 1-5.  
[32] Witten I H, Frank E. Data Mining: Practical Machine Learning Tools and Techniques[M]. Morgan Kaufmann: Morgan Kaufmann, 2011: 607-629.  
[33] Hutter F, Hoos H H, Leyton-Brown K. Sequential Model-based Optimization for General Algorithm Configuration[C]. Carlos A. International Conference on Learning and Intelligent Optimization. Berlin: Springer, 2011: 507-523.  
[34] Feurer M, Falkner S, Eggensperger K, et al. Auto-Sklearn 2.0: Hands-free AutoML via Meta-Learning[J]. Journal of Machine Learning Research, 2022, 23(261): 1-61.  
[35] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python[J]. Journal of Machine Learning Research, 2011, 12(1): 2825-2830.  
[36] Vilalta R, Drissi Y. A Perspective View and Survey of Meta-learning Via Hierarchical Planning[J]. Machine Learning, 2018, 107(8): 1495-1515.  
[37] Olson R S, Urbanowicz R J, Andrews P C, et al. Automating Biomedical Data Science Through Tree-Based Pipeline Optimization[C]. Giovanni Squillero. European Conference on the Applications of Evolutionary Computation. Switzerland: Springer Cham, 2016: 123-137.  
[38] Chen B, Wu H, Mo W, et al. Autostacker: A Compositional Evolutionary Learning System [C]. Hernan Aguirre. Proceedings of the Genetic and Evolutionary Computation Conference. New York: Association for Computing Machinery, 2018: 402-409.  
[39] Swearingen T, Drevo W, Cyphers B, et al. ATM: A Distributed, Collaborative, Scalable System for Automated Machine Learning[C]. 2017 IEEE International Conference on Big Data(Big Data). Boston: IEEE, 2017: 151-162.  
[40] Mnih V, Heess N, Graves A, et al. Recurrent Models of Visual Attention[C]. 28th Annual Conference on Neural Information Processing Systems 2014, Montreal Canada: Proceedings, 2014: 2204-2212.  
[41] Wang HW, Zhao M, Xie X, et al. Knowledge Graph Convolutional Networks for Recommender Systems[C]. Ling Liu. The World Wide Web Conference. New York: Association for Computing Machinery, 2019: 3307-3313.  
[42] Wang X, He XN, Cao YX, et al. KGAT: Knowledge Graph Attention Network for Recommendation[C]. Ankur Teresesai. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. New York: Association for Computing Machinery, 2019: 950-958.  
[43] Kipf T N, Welling M. Semi-Supervised Classification with Graph Convolutional Networks[CP/OL]. http://arxiv.org/pdf/1609.02907.pdf, 2016-09-09.

[44] Fan H, Zhong Y, Zeng G, et al. Improving Recommender System Via Knowledge Graph Based Exploring User Preference[J]. Applied Intelligence, 2022, 52(7): 10032-10044.  
[45] Mirjalili S. Genetic algorithm[J]. Evolutionary Algorithms and Neural Networks: Theory and Applications, 2019: 43-55.  
[46] 李敏强, 寇纪淞, 林丹, 等. 遗传算法的基本理论与应用[M]. 北京: 科学出版社, 2002: 3-23.  
[47] Haldurai L, Madhubala T, Rajalakshmi R. A Study on Genetic Algorithm and its Applications[J]. International Journal of Computer Sciences and Engineering, 2016, 4(10): 139-143.  
[48] Humm B G, Zender A. An Ontology-Based Concept for Meta AutoML[C]. John Macintyre. Artificial Intelligence Applications and Innovations: 17th IFIP WG 12.5 International Conference. Greece: AIAI 2021, 2021: 117-128.  
[49] 荣沛, 苏凡军. 基于知识图注意网络的个性化推荐算法[J]. 计算机应用研究, 2021, 38(2): 398-402.  
[50] Qu Y, Bai T, Zhang W, et al. An End-to-End Neighborhood-Based Interaction Model for Knowledge-Enhanced Recommendation[C]. Zhu XQ. Proceedings of the 1st International Workshop on Deep Learning Practice for High-Dimensional Sparse Data. New York: Association for Computing Machinery, 2019: 1-9.  
[51] Wang X, Huang T, Wang D, et al. Learning Intents Behind Interactions with Knowledge Graph for Recommendation[C]. Jure Leskovec. Proceedings of the Web Conference 2021. New York: Association for Computing Machinery, 2021: 878-887.  
[52] Sha X, Sun Z, Zhang J. Attentive Knowledge Graph Embedding for Personalized Recommendation[CP/OL]. http://arxiv.org/pdf/1910.08288.pdf, 2019-10-18.  
[53] Tai C Y, Wu M R, Chu Y W, et al. Jimmy Huang. MVIN: Learning Multiview Items for Recommendation[C]. Proceeding of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval. New York: Association for Computing Machinery, 2020: 99-108.  
[54] Lyu XZ, Li GY, Huang JC, et al. Rule-Guided Graph Neural Networks for Recommender Systems[C]. Lalana Kagal. International Semantic Web Conference 2020. Switzerland: Springer Cham, 2020: 384-401.  
[55] 梁顺攀, 涂浩, 王荣生. 融合重要性采样和池化聚合的知识图推荐算法[J]. 小型微型计算机系统, 2021, 42(5): 967-971.  
[56] 李凡长, 刘洋, 吴鹏翔. 元学习研究综述[J]. 计算机学报, 2021, 44(2): 422-446.  
[57] Rendle S, Freudenthaler C, Gantner Z, et al. BPR: Bayesian Personalized Ranking from Implicit

Feedback[CP/OL]. https://arxiv.org/ftp/arxiv/papers/1205/1205.2618.pdf, 2012-05-09.  
[58] Kingma D P, Ba J. Adam: A Method for Stochastic Optimization[CP/OL]. http://arxiv.org/pdf/1412.6980.pdf, 2014-12-22.  
[59] 任进军, 王宁. 人工神经网络中损失函数的研究[J]. 甘肃高师学报, 2018, 23(2): 61-63.  
[60] Zhang F, Yuan N J, Lian D, et al. Collaborative Knowledge Base Embedding for Recommender Systems[C]. Balaji Krishnapuram. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: Association for Computing Machinery, 2016: 353-362.  
[61] Wang H, Zhang F, Wang J, et al. Ripplenet: Propagating User Preferences on the Knowledge Graph for Recommender Systems[C]. Alfredo Cuzzocrea. Proceedings of the 27th ACM International Conference on Information and Knowledge Management. New York: Association for Computing Machinery, 2018: 417-426.  
[62] Abdulai J D, Amengu AA, Katsriku FA, et al. Abdulai J D, Amengu AA, Katsriku FA, et al. CBU-SMAC: An Energy-Efficient CLUSTER-BASED UNIFIED SMAC Algorithm for Wireless Sensor Networks[J]. Journal of Ambient Intelligence and Humanized Computing, 2024, 15(4): 2073-2092.  
[63] Tao S, Peng P, Li Y, et al. Supervised Contrastive Representation Learning with Tree-structured Parzen Estimator Bayesian Optimization for Imbalanced Tabular Data[J]. Expert Systems with Applications, 2024, 237: 2-24.  
[64] Karmakar B, Kumar A, Mallipeddi R, et al. CMA-ES with Exponential based Multiplicative Covariance Matrix Adaptation for Global Optimization[J]. Swarm and Evolutionary Computation, 2023, 79(2): 1-9.  
[65] Imambi S, Prakash K B, Kanagachidambaresan G R. Programming with TensorFlow: Solution for Edge Computing Applications [M]. Switzerland: Springer Cham, 2021: 87-104.  
[66] Randal S.Olson, Jason H.Moore. TPOT: A Tree-Based Pipeline Optimization Tool for Automating Machine Learning[C]. Automatic Machine Learning. Switzerland: Springer Cham, 2016: 151-160.  
[67] Fortin F A, Rainville F M, Gardner M A, et al. DEAP: Evolutionary Algorithms Made Easy[J]. Journal of Machine Learning Research, 2012, 13(1): 2171-2175.  
[68] 郭秀娟, 李庆凯, 孟庆楠, 等. 基于朴素贝叶斯算法分析鸢尾花数据集分类[J]. 工业和信息化教育, 2022, 6: 82-84.  
[69] Benny S, Daniel K. Domination in 3-tournaments[J]. Journal of Combinatorial Theory, 2017, 146: 165-168.

[70] Montana D. Strongly Typed Genetic Programming[J]. Evolutionary Computation, 2014, 3(2): 199-230.  
[71] Agarap A F. On Breast Cancer Detection: An Application of Machine Learning Algorithms on the Wisconsin Diagnostic Dataset[C]. Genci Capi. In Proceeding of the 2nd International Conference on Machine Learning and Soft Computing. New York: Association for Computing Machinery, 2018: 5-9.  
[72] Agarap A F. A Neural Network Architecture Combining Gated Recurrent Unit(GRU) and Support Vector Machine(SVM) for Intrusion Detection in Network Traffic Data[C]. In Proceedings of the 2018 10th International Conference on Machine Learning and Computing. New York: Association for Computing Machinery, 2018: 26-30.  
[73] Kohavi R. Scaling up the Accuracy of Naive-Bayes Classifiers: A Decision-Tree Hybrid[C]. Evangelos Simoudis. In Proceedings of the Second International Conference on Knowledge Discovery and Data Mining. Portland: AAAI Press, 1996: 202-207.  
[74] Hold-Geoffroy Y, Gagnon O, Parizeau M. Once You SCOOP, No Need to Fork[C]. Scott Lathrop. In Proceedings of the 2014 Annual Conference on Extreme Science and Engineering Discovery Environment. New York: Association for Computing Machinery, 2014: 1-8.  
[75] Chung K M, Kao W C, Sun C L, et al. Radius Margin Bounds for Support Vector Machines with the RBF Kerne[J]. Neural Computation, 2003, 15(11): 2643-2681.