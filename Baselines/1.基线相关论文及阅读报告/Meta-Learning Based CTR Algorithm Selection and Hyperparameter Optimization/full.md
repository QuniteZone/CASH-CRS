# Meta-learning Based CTR Algorithm Selection and Hyperparameter Optimization

1 Chunnan Wang Harbin Institute of Technology Harbin, China WangChunnan@hit.edu.cn

4<sup>th</sup> Xintong Song Harbin Institute of Technology Harbin, China 20s103144@stu.hit.edu.cn

2<sup>nd</sup> Junzhe Wang Harbin Institute of Technology Harbin, China 23S003026@stu.hit.edu.cn

5<sup>th</sup> Tianyu Mu Harbin Institute of Technology Harbin, China mutianyu@hit.edu.cn

3<sup>rd</sup> Xiang Chen King Abdullah University of Science and Technology Thuwal, Saudi Arabia xiang.chen@kaust.edu.sa

6<sup>th</sup> Hongzhi Wang\* Harbin Institute of Technology Harbin, China wangzh@hit.edu.cn

Abstract—The existing Click-Through Rate (CTR) algorithms have their own advantages and are sensitive to hyperparameters. Quickly obtaining a high-performance CTR model for the new task can bring good application efects. However, ordinary users fail to do so due to the lack of domain knowledge. In this paper, we remedy this defciency by proposing AutoCTR, an efcient meta-learning based Combined Algorithm Selection and Hyperparameter Optimization (CASH) algorithm, to help nonexpert users quickly fnd the best CTR model. In AutoCTR, we introduce the meta-learning technique to make full use of the meta-information w.r.t. CTR to guide for the new CTR task. Specifcally, we utilize the meta-information to learn characteristics and representations of CTR algorithms with diferent settings. We use these meta experiences combined with few evaluation information on the target CTR dataset to efciently exploring the huge CTR CASH search space for the new task. The CTR model representation method has signifcant infuence on the quality of the learned meta experiences. To further enhance the experiences quality, we also design a Graph Neural Network (GNN) based embedding learning method. This method can link diferent CTR models through their components, and thus quickly learning higher-quality model representations. Extensive experimental results show that AutoCTR can quickly select suitable CTR models for diferent CTR tasks. Compared with the existing CASH algorithms, which ignore meta-information or rely on a huge amount of meta-information, AutoCTR is more reasonable and efcient.

Index Terms—Click-through rate prediction, combined algorithm selection and hyperparameter optimization, meta-learning, graph neural network, automated machine learning

## I. Introduction

The Click-Through Rate (CTR) prediction, which estimates the probability that a user will click on an item, is an important research topic in the feld of online advertising [1], [2]. It has attracted extensive attention in recent years, and many CTR algorithms have been proposed to solve this problem [3], [4].

These existing CTR algorithms have their own advantages suiting for diferent CTR tasks. In addition, their performance scores vary a lot under diferent hyperparameter settings. Therefore, algorithm selection and hyperparameter optimization works are necessary for obtaining a high-performance CTR model (a CTR model means a CTR algorithm with a specifc setting in this paper), that is well-suited for the new CTR task. However, due to the lack of domain knowledge, which is, for example, the knowledge about the principles of the algorithms, the signifcance of hyperparameters, the type of CTR datasets that each CTR algorithm specializes in, and so on, it is impractical for ordinary users quickly choose a suitable CTR model from the huge number of solutions for a given task, leading to poor practical efects.

![](images/83efcd4677d1f9fbb3ab82d44e3f41b4c7016b60261ff41bd99315b1f4940d1a.jpg)  
Fig. 1. <sub>AutoCTR</sub> can make full use of the meta-information to quickly guide the optimal model search on the new dataset. It can help non-expert users to quickly fnd the optimal CTR model for the given dataset from the huge CTR model search space.

CASH, which learns to automatically select the suitable algorithm with the optimal hyperparameter setting for the given dataset, is an important topic in the Automated Machine Learning (AutoML). Many CASH algorithms have been proposed and can be roughly divided into two categories, i.e., sequential optimization based on meta-learning and combinatorial optimization without meta-learning.

The former ones [5]–[7] make full use of the meta-information w.r.t. the performance of diferent models on diferent datasets, to learn the mapping relation between the dataset and the best algorithm. They can quickly determine a suitable algorithm according to the learned mapping relation and features of the new dataset. Then optimizes algorithm’s hyperparameters using efective Hyperparameter Optimization (HPO) technique, thus obtaining optimal model for the given task. This kind of CASH algorithms is extremely efcient, but infexible in the algorithm selection. They require lots of meta-information, which is difcult to collect, to ensure the rationality of the algorithm selection. When there are few meta-information, the learned mapping relation may bring wrong guidance on algorithm selection and thus achieving poor performance. The latter ones [8], [9] simultaneously select the algorithm and optimize the hyperparameter during the search phase. They adjust search direction only according to the evaluation results on the new task. This kind of CASH algorithms are more fexible in selecting the best algorithm, but are less efcient in their inability to utilize valuable meta experience.

Two types of CASH algorithms have their own advantages and disadvantages. In this paper, we combine their advantages and propose a combinatorial optimization CASH solution AutoCTR, to efciently search for the optimal CTR model for the new task. In AutoCTR, we introduce the meta-learning technique to make full use of the meta-information, i.e., historical experience information from other CTR datasets, and thus efectively guiding the CTR CASH tasks for new datasets. The idea of AutoCTR is shown in Fig. 1.

<sub>Meta</sub> <sub>Experience</sub> <sub>Learning.</sub> Considering that (1) the number of datasets involved in the meta-information may be few; (2) the CTR CASH search space is very large, and meta-information may not be enough for determining the best algorithm, we do not follow previous works to learn the mapping relation between the dataset and the best CTR algorithm. Instead, we learn the meta experiences that do not heavily rely on massive metainformation and are also benefcial for understanding the search space. Specifcally, we utilize meta-information to quickly learn:

<sup>(1)</sup> Performance Mapping Experience<sup>:</sup> <sup>The</sup> <sup>mapping</sup> <sup>rela-</sup> tion between the CTR model with the dataset and the performance.

<sup>(2)</sup> Model Representation Experience<sup>:</sup> <sup>The</sup> <sup>features</sup> <sup>of</sup> <sup>a</sup> great amount of CTR models in the search space.

Meta-Learning Based Search Strategy. <sup>In</sup> <sup>the</sup> <sup>search</sup> <sup>phase,</sup> we make full use of the above meta experiences to efectively guide the optimal CTR model search. Specifcally, we use the learned mapping experience, model representation experience, combined with the evaluation information on the target dataset, to quickly adjust and learn the features of the given dataset. Then, we use the learned mapping experience, model representation, combined with the target dataset representation, to quickly flter out efective CTR models from the huge search space.

GNN-Based Embedding Learning. <sup>The</sup> <sup>CTR</sup> <sup>model</sup> <sup>repre-</sup> sentation method has signifcant infuence on the quality of the learned meta experiences. To further enhance the quality of the learned meta experiences, in AutoCTR, we also design a Graph Neural Network (GNN) based embedding learning method.

Specifcally, we notice that the CTR CASH search space is huge, and the scale of the meta-information is generally relatively small. In this case, only using the independent embeddings to represent diferent CTR models in the search space can make it hard to learn high-level representations of CTR models that are not involved in the meta-information, making the learned meta experience less efective. To solve this problem, in AutoCTR, we use the GNN technique to link diferent CTR models in the search space through their components, and gain higher-level and higher-quality representations of diferent CTR models by quickly learning representations of small amount of components. This GNN-based embedding learning method can greatly improve the quality of the learned meta experiences, making the learned mapping experience more accurate. At the same time, this kind of meta experiences can guide the search strategy of AutoCTR to explore the search space scientifcally, just like domain knowledge does. This enables AutoCTR to search for CTR models with better performance, as if it were a skilled human CTR expert.

It is worth noticing that AutoCTR is designed for continuous adaptation to new datasets. As we encounter more target datasets, the meta-knowledge about CTR algorithms and datasets grows, enabling faster and more efcient adaptation. In practice, when continuously encountering new CTR datasets, AutoCTR accelerated the search process allowing for rapid adaptation while also updating the meta-knowledge base to continuously improve its performance on new datasets. Compared to methods like grid search and other CASH algorithms, AutoCTR utilizes prior knowledge to perform efcient model searches in a large search space, which reduces computational costs and enables continuous adaptation to new datasets. This makes AutoCTR more scalable and useful in real CTR workloads.

Extensive experimental results show that AutoCTR can quickly select suitable CTR models for diferent CTR tasks. Our proposed meta-learning based search strategy and GNNbased embedding learning method can efectively improve the search efciency. Compared with the existing CASH solutions, which ignore meta-information or rely on a huge amount of meta-information, our proposed AutoCTR algorithm is more reasonable and efcient.

Our major contributions are summarized as follows:

1. <sub>Efciency</sub>: We design the meta-learning based search strategy to reasonably use meta-information to quickly understand the target CTR dataset and efciently flter out high-quality CTR models from the huge CTR CASH space.

2. <sub>Novelty</sub>: We design the GNN-based embedding learning method to learn high-level features of CTR models in the CTR CASH space using small-scale meta-information.

3. <sub>Efectiveness</sub>: Extensive experiments show that the performance of our proposed AutoCTR algorithm is superior compared to other CASH algorithms.

The remainder of this paper is organized into fve sections. Section II introduces the existing CTR model and CASH algorithms. In Section III, we defne the search target and present the AutoCTR, an efective CTR CASH method based on metalearning, to quickly search for the optimal CTR model from the huge search space. Section IV evaluates the performance of AutoCTR compared to the existing CASH methods. Finally, we conclude and present the future work in Section V.

## II. Related Works

In this part, we briefy review the existing CTR prediction algorithms and the existing CASH algorithms.

## A. Click-Through Rate Prediction

Click-Through Rate (CTR) prediction is an essential part of recommendation and advertising systems, and its efectiveness can directly afect the performance of these systems. Due to its importance, various CTR models have been proposed.

Deep crossing [10] is considered as the most typical and basic algorithm of deep learning CTR algorithm, which covers the most typical element of the deep CTR algorithms, i.e., the embedding layer. FNN [11] and PNN [12] modifes the embedding layer to improve performance. Subsequently, a number of algorithms have emerged that combine Liner Regression as the Wide part with MLP as the Deep part, such as Wide&Deep [13], Deep&Cross [14], DeepFM [15], AFM [16], NFM [17] and xDeepFM [18]. DIN [19] uses the Attention mechanism on deep neural networks. Based on this, DIEN [20] uses GRU to capture the evolution of user interest and DSIN [21] divides the user’s historical click behavior into diferent sessions. FiBiNET [22] combines feature importance and bilinear feature interaction. AutoInt [23] uses the multi-head self-Attention. Not only that, but new CTR algorithms [2], [4], [24]–[34] are emerging.

In addition to the classic CTR algorithms mentioned above, there have been some recent CTR algorithms that use techniques similar to AutoCTR. For example, [35] proposes an online meta-learning algorithm to optimize local model aggregation in federated learning for CTR prediction, enhancing learning efciency and fnal model performance. GME [36] has a similar macro-idea as our algorithm and proposes a graph meta embedding model to quickly learn the embedding of new IDs in CTRs. GACE [37], a graph-based cross-page ads embedding generation method, designs a weighted undirected graph network as a pre-training module and employs a graph attention network to synthesize the information between multipage to learn the embedding of ads. These CTR algorithms may use techniques similar to AutoCTR, such as GNN and metalearning, to learn knowledge or embeddings related to user IDs and interests in CTR problems.

Although these methods employ meta-learning and GNN techniques, they focus on specifc CTR prediction tasks and are not directly comparable to AutoCTR. AutoCTR is designed to search for an optimal CTR model within the search space consisting of various existing CTR algorithms and hyperparameters, whereas the methods in [35]–[37] are concrete CTR algorithms and still rely on manual hyperparameter tuning. These methods could instead be part of the search space within AutoCTR rather than baseline competitors, as AutoCTR operates on a broader level by optimizing across multiple CTR algorithms and hyperparameter confgurations. We will detail this in Section III.

## B. Combined Algorithm Selection and Hyperparameter Optimization

The Combined Algorithm Selection and Hyperparameter Optimization (CASH) is one of the most fundamental problems in AutoML. It can help users to efectively and quickly select the suitable algorithm and hyperparameter settings for the given task instance. It has attracted great attention due to its importance, and many efective algorithms have been proposed.

Auto-WEKA [8] frst defnes the CASH problem, uses a hyperparameter to represent candidate algorithms, and then converts the CASH problem into an HPO problem. Rising Bandits [9] solves high-dimensional problems in Bayesian optimization with Multi-Armed Bandits (MAB). It uses Bayesian optimization methods to solve the HPO problem of each machine learning algorithm, and introduces MAB method to simulate the algorithm selection process. To further improve the search efciency, Auto-Model [5] extracts experimental results from previously published machine learning papers to create a knowledge base, making the selection of algorithms more intelligent and automated. Also, Auto-CASH [6] introduces the meta-learning method to guide the optimal algorithm selection and obtains high-quality solutions in the short time.

In order to visualize and compare diferent CASH algorithms, Table I shows a comparison of the search strategies of the CASH algorithms, the selection order of the algorithm and the hyperparameters, the sources of meta-information, and the ways in which the meta-information is utilized. It can be seen that these methods basically do not use meta-information, or adopt the method of searching the algorithm frst and then adjusting the hyperparameters. Instead, in order to learn from meta-information in a more fexible and efective way, we treat each algorithm and hyperparameters setting as a whole model, and learn the mapping between models and their performance on diferent datasets. The details will be described in Section III.

In existing research, several works have also inspired our study. For example, [38] proposes an improved bandit-based HPO method that enhances evaluation ability and optimization performance. [39] introduces an efcient HPO approach with explainable analysis, improving HPO efciency. [40] is an AutoML optimization strategy that reduces runtime by selecting a small, representative data subset for initial pipeline training, achieving signifcant speedup with minimal accuracy loss. [41] empirically evaluates how downsampling afects pipeline performance in genetic programming-based AutoML for large tabular datasets, addressing scalability challenges in generating high-quality pipelines within limited time.

Although our work primarily focuses on CTR prediction, the methodologies and insights from these studies are highly relevant and benefcial to our research. However, these methods also face the cold-start problem, where it is difcult to efectively utilize known information and experience when faced with an unknown dataset or task, resulting in low efciency and a tendency to fall into local optima. These studies emphasize the importance of optimizing algorithms and hyperparameters in complex data environments.

## III. Our Methods

In this section, we propose the AutoCTR algorithm to realize the quick search for the optimal CTR model, i.e., a suitable CTR algorithm with the best hyperparameter setting. In AutoCTR, we frstly extract practical experience from the meta-information to quickly understand CTR models in the huge search space (Section III-B). Then, we design the meta-learning based search strategy to improve search efciency on the new task by fully considering meta experiences and evaluation results on the new task (Section III-C). Finally, we introduce the GNN-based embedding learning method, which is designed in AutoCTR to improve the quality of the learned meta experiences (Section III-D). Section III-A gives the related concepts on CTR and the defnition of the CTR CASH problem. Fig. 2 is the overall framework of our AutoCTR algorithm.

TABLE I  
Comparison of CASH algorithms, including the utilization of meta-information

<table><tr><td>CASH Algorithm</td><td>Search Order</td><td>Meta Information</td><td>Meta Utilization</td></tr><tr><td>Rising Bandit</td><td>Algorithm selection followed by hyperparameter tuning</td><td>No meta information is used</td><td>-</td></tr><tr><td>SMAC</td><td>Treat the algorithm as a kind of hyperparameter</td><td>No meta information is used</td><td>-</td></tr><tr><td>TPE</td><td>Treat the algorithm as a kind of hyperparameter</td><td>No meta information is used</td><td>-</td></tr><tr><td>Auto-Model</td><td>Algorithm selection followed by hyperparameter tuning</td><td>Using meta-information from existing research papers</td><td>Learn the mapping between algorithms and their performance</td></tr><tr><td>AutoCTR</td><td>Model each algorithm and each of its possible hyperparameter settings as a whole</td><td>Models performance information on known datasets</td><td>Learning the mapping between models in the search space and their performance on different datasets</td></tr></table>

## A. Related Concepts and Problem Defnition

Related Concepts on CTR. <sup>Given ? users</sup> $U = \{ u _ { 1 } , \dots , u _ { m } \}$ and ? items $V = \{ \nu _ { 1 } , . . . , \nu _ { n } \}$ , the user-item interactions are denoted as $Y ~ = ~ \{ ( u , \nu , y _ { u \nu } ) ~ | ~ u ~ \in ~ U , \nu ~ \in ~ V \}$ , where $y _ { u \nu } { = } 1$ only if ? has clicked ?. Each real-happened interaction has a timestamp $t _ { s }$ and context ?. We organize the user behavioral history as $H _ { u } = \{ b _ { 1 } ^ { u } , b _ { 2 } ^ { u } , \ldots , b _ { T } ^ { u } \}$ , in which $b _ { i } ^ { u } = \left( u , \nu _ { i } , c _ { i } , t _ { s _ { i } } \right)$ stands for $i ^ { \mathrm { { t h } } }$ behavior record of user ? sorting by timestamp.

The goal of a CTR model (which is a CTR algorithm with a specifc hyperparameter setting) is to accurately predict the probability of target user ? clicking target item ? given historical behaviors of ? under context ?, which is formulated as:

$$
\widehat {y _ {u v} ^ {M}} = M (u, v, c | H _ {u}; \eta)\tag{1}
$$

where ? is a CTR model with parameters ?, and $\widehat { y _ { u \nu } ^ { M } }$ is the prediction of model ?.

<sub>CTR</sub> <sub>CASH</sub> <sub>Problem.</sub> Given a set of CTR algorithms <sub>A</sub>, we use $\Lambda _ { i }$ to denote the hyperparameter setting space of algorithm $A _ { i } \in { \mathcal { A } }$ . We use $\begin{array} { r } { \mathbb { M } = \bigcup _ { A _ { i } \in \mathcal { A } } \{ \mathbf { A } _ { i } \} \times \Lambda _ { i } } \end{array}$ to represent the joint search space of CTR algorithm and hyperparameter setting, i.e., the CTR CASH search space. Given a CTR dataset ?, the goal of the CTR CASH problem is to search for the optimal CTR model $M ^ { * } \in$ M for ?:

$$
\begin{array}{l} M ^ {*} = \underset {M \in \mathbb {M}} {\arg \min} \mathbf {L o g l o s s} (M, D) \\ = \underset {M \in \mathbb {M}} {\arg \min} - \frac {1}{| D |} \sum_ {(u, v, y _ {u v}) \in D} \left(y _ {u v} \times \log (\widehat {y _ {u v} ^ {M}}) + (1 - y _ {u v}) \times \log (1 - \widehat {y _ {u v} ^ {M}})\right) \end{array}\tag{2}
$$

where <sub>Logloss(</sub>?, ?<sub>)</sub> is the Logloss score of the CTR model $M \in \mathbb { M }$ , we use $\mathcal { L } ( M , D )$ to represent the Logloss score in the following context to save space, and $\widehat { y _ { u \nu } ^ { M } }$ is the prediction of ? on $( u , \nu )$ , i.e., the predicted possibility that the user ? might click the item ?.

## B. Meta Experience Learning

The CTR CASH search space M is generally huge. Directly exploring M without prior experience will lead to a cold start problem, making the search strategy very inefcient. To tackle this problem, we introduce the meta-learning technique in AutoCTR. We aim to make full use of meta-information to help us quickly understand the representation and performance features of CTR models in the search space M and thus providing an efective guide for the search strategy.

In this part, we frstly introduce the related defnition of the meta-information. Then, we discuss the meta experiences we required and how to learn them from the meta-information.

Related Defnition on Meta-Information. <sup>In</sup> <sup>AutoCTR,</sup> <sup>we</sup> use a triple $< M , D , \mathcal { L } ( M , D ) > \mathrm { t o }$ represent a piece of metainformation, where ? <sub>∈</sub> M denotes a CTR model, ? represents a CTR dataset on which the performance has been evaluated and $\mathcal { L } ( M , D )$ denotes the ground-truth Logloss performance of the model ? on this dataset. We use the symbol <sub>MetaInfo</sub> to represent all the collected meta-information, which contains performance information on diferent CTR models and diferent CTR datasets:

$$
\mathbf {M e t a I n f o} = \{<   M, D, \mathcal {L} (M, D) > | M \in \mathbb {M}, D \in \mathcal {D} \}\tag{3}
$$

where <sub>D</sub> is a set of datasets involved in <sub>MetaInfo</sub>.

Meta Experiences Required. <sup>In</sup> <sup>AutoCTR,</sup> <sup>we</sup> <sup>need</sup> <sup>to</sup> <sup>ex-</sup> tract performance mapping experience and model representation experience from <sub>MetaInfo</sub>, thus helping us quickly understand features of CTR models in the search space M from the perspective of performance and representation. The detailed introduction of two kinds of meta experiences is as follows.

1) Performance Mapping Experience: <sup>In</sup> <sup>AutoCTR,</sup> <sup>we</sup> need to use the known meta-information <sub>MetaInfo</sub> to learn a meta predictor <sub>MetaPredictor</sub> that can guide us reasonably select the high-performance CTR models from the search space M under diferent CTR datasets. This <sub>MetaPredictor</sub> needs to efectively learn the relationships between the CTR dataset and the high-performance CTR models and thus being able to reasonably guide the new CTR task.

![](images/e8bda42adf3f8d2209c71bbad6f59cddfc07ffcaedc44b8405def2ed4ab3cd1b.jpg)  
Fig. 2. The overall framework of AutoCTR algorithm. In AutoCTR, we pretrain a <sub>MetaPredictor</sub> that maps the CTR model embedding $M _ { j }$ and the data embedding 𝐷<sub>𝑖</sub> to the Logloss performance score of $M _ { j }$ on $D _ { i }$ using the meta-information. After that, in the search phase, we frst modify and train the embedding representation of the new dataset $D _ { n e w } .$ . We then combine the characteristics of $D _ { n e w }$ with <sub>MetaPredictor</sub> to quickly flter out the efective CTR models from the huge search space. After continuously alternating the above two steps, <sub>NewInfo</sub> and embedding of $D _ { n e w }$ can be updated, and AutoCTR can recommend the best CTR model solution.

```txt
Algorithm 1 Meta Experience Learning Method
Require: MetaInfo = { < M, D, L(M, D) >}, a relational graph on CTR model composition G, number of optimization rounds O
Ensure: Well-trained meta predictor MetaPredictor, well-trained node embeddings of the input graph MEMb
1: MEMb ← Initialize node embeddings of the input graph G
2: MetaPredictor ← Initialize a meta predictor equipped with a data embedding layer DEMb, an APPNP layer APPNP and a fully connection layer FC
3: while optimization round < O do
4: for < M, D, L(M, D) > ∈ MetaInfo do
5: # Get MetaPredictor's prediction according to Equation 5 and Equation 12
6: G(M) ← Sample a ego graph w.r.t. CTR model M from G
7: MEMb' ← APPNP(MEmb[G(M)], G(M))
8: MEMb[M] ← MEMb'[M]
9: MetaPredictor(M, D) ← FC[MEmb[M], DEMb[D]]
10: # Accumulate MetaPredictor's loss value according to Equation 6
11: Lmeta ← Lmeta + (MetaPredictor(M, D) - L(M, D))²
12: end for
13: Optimize weights of MetaPredictor and MEMb by minimizing Lmeta using gradient descent
14: end while
15: return MetaPredictor, MEMb
```

Previous CASH works generally learn the mapping relation between the dataset and the best CTR algorithm in MetaPredictor<sup>:</sup>

$$
\mathbf {M e t a P r e d i c t o r} (\mathbf {F e a} [ D ]) \Leftrightarrow \underset {M \in \mathbb {M}} {\arg \min} \mathcal {L} (M, D)\tag{4}
$$

where <sub>Fea[</sub>𝐷<sub>]</sub> denotes the vector feature of dataset 𝐷. However, as discussed in Section I: (1) the number of datasets <sub>|D|</sub> involved in <sub>MetaInfo</sub> may be few; (2) the search space M is large and <sub>MetaInfo</sub> are not enough for determining the best algorithm $( | \mathbf { M e t a I n f o } | \ \ll \ | \mathbb { M } | )$ . This makes it hard to obtain enough accurate training data to optimize <sub>MetaPredictor</sub> in Equation 4. Furthermore, few inaccurate training data will greatly reduce the <sup>precision</sup> <sup>of</sup> MetaPredictor<sup>.</sup>

In AutoCTR, we do not follow previous works but to learn the mapping relation between the CTR model with the dataset and the performance in <sub>MetaPredictor</sub>.

$$
\begin{array}{r l} \mathbf {M e t a P r e d i c t o r} (M, D) & = \mathbf {F C} \left[ \widetilde {\mathbf {M E m b}} [ M ], \mathbf {D E m b} [ D ] \right] \\ & \Leftrightarrow \mathcal {L} (M, D) \end{array}\tag{5}
$$

where <sub>FC</sub> is a fully connection layer, <sub>MEmb</sub> is the representations of the CTR model in the search space M obtained by a novel GNN based embedding method (detailed introduction are given in Section III-D) and <sub>DEmb</sub> is an embedding layer used for learning dataset features.

Diferent from the meta predictor defned in Equation 4, this meta predictor <sub>MetaPredictor</sub> does not heavily rely on massive meta-information <sub>MetaInfo</sub> and is also benefcial for understanding the performance features of the models in M. It can directly take <sub>MetaInfo</sub> as training data to optimize <sub>MetaPredictor</sub> using the following loss function and thus achieving high prediction performance.

$$
\sum_ {<   M, D, \mathcal {L} > \in \text { MetaInfo }} \left(\mathbf {F C} \left[ \widetilde {\mathbf {M E m b}} [ M ], \mathbf {D E m b} [ D ] \right] - \mathcal {L}\right) ^ {2}\tag{6}
$$

In the following contents, we use <sub>MetaPredictor</sub> to denote the meta predictor defned in Equation 5 only. Note that the embedding of CTR datasets, the GNN enhanced CTR model embedding is parts of MetaPredictor, and they will be optimized with the execution of the loss function in Equation 6 above.

2) Model Representation Experience: <sup>In</sup> <sup>AutoCTR,</sup> <sup>we</sup> also extract efective model representation experience from <sub>MetaInfo</sub> under the guidance of a novel GNN based embedding learning method.

Specifcally, we note that <sub>MEmb</sub> is the key to this <sub>MetaPredictor</sub>, i.e., the quality of the learned model representations can greatly afect the precision of <sub>MetaPredictor</sub> in Equation 5. Considering that the search space M is huge and the number of CTR models involved in the collected <sub>MetaInfo</sub> is generally small, which makes the model representation challenging. In AutoCTR, we do not take a common embedding layer as <sub>MEmb</sub>. Instead, we design a GNN based embedding learning method to improve quality of the model representations, and thus improving the prediction ability of this <sub>MetaPredictor</sub>.

In this GNN based embedding learning method, we make full use of <sub>MetaInfo</sub> and the potential composition relationships among CTR models to represent diferent CTR models more accurately. We will introduce this GNN based embedding learning method in details in Section III-D.

Algorithm 1 summarizes the overall workfow of the meta experience learning method in AutoCTR. In AutoCTR, we execute this meta experience learning method ofine, and gain efective <sub>MetaPredictor</sub> and high-level model representations to help AutoCTR’s search strategy to improve its search efciency and quality.

## C. Meta-Learning Based Search Strategy

In this part, we make full use of the meta experiences obtained in Section III-B to efectively guide the optimal CTR model search on the new dataset $D _ { \mathrm { n e w } }$ . Given the obtained meta experiences, we apply an alternating iteration method in the meta-learning based search strategy to quickly understand the target dataset and search for the optimal CTR model in turn.

Specifcally, we notice that the pre-learned meta predictor <sub>MetaPredictor</sub> needs a high-level representation of the new dataset $D _ { \mathrm { n e w } }$ to predict the performance of diferent CTR models on the target CTR dataset $D _ { \mathrm { n e w } }$ . Therefore, we frstly use the learned meta experiences combined with the evaluation information on the given dataset to quickly adjust and learn the effective representation of $D _ { \mathrm { n e w } }$ . With this dataset embedding, we can use the learned meta experiences, including <sub>MetaPredictor</sub> and efective representations <sub>MEmb</sub>, to efectively explore the huge CTR CASH search space M and quickly guide the search on $D _ { \mathrm { n e w } }$ . The detailed introduction is as follows.

<sub>Detailed</sub> <sub>Workfow.</sub> Our meta-learning based search strategy includes the following two steps: (1) quickly learn representations of the target dataset <sub>DEmb</sub> $\left[ D _ { \mathrm { n e w } } \right]$ ; (2) quickly search for the best CTR Model $M ^ { * } \in \mathbb { M }$

STEP 1: Fast Learning of New Dataset Features. <sup>After</sup> obtaining well-trained <sub>MetaPredictor</sub>, we take the method of controlling variables to quickly learn the feature representation of the new dataset $D _ { \mathrm { n e w } }$ . Specifcally, we control the parameters of the meta predictor <sub>MetaPredictor</sub> to remain unchanged, and modify and train the embedding representation of $D _ { \mathrm { n e w } }$ using the performance information on the new dataset, thus quickly learning the characteristics of $D _ { \mathrm { n e w } }$

$$
\begin{array}{l} \mathbf {L} _ {\text { data }} = \sum_ {<   M, D _ {\text { new }}, \mathcal {L} > \in \text { NewInfo}} \left(\text { MetaPredictor } (M, D _ {\text { new }}) - \mathcal {L}\right) ^ {2} \\ \mathbf {D E m b} [ D _ {\text { new }} ] = \underset {\mathbf {E m b} [ D _ {\text { new }} ]} {\arg \min} \mathbf {L} _ {\text { data }} \end{array}\tag{7}
$$

<sup>where</sup> NewInfo $= \left\{ < { \cal M } \in \mathbb { M } , D _ { \mathrm { n e w } } , { \mathcal L } ( { \cal M } , D _ { \mathrm { n e w } } ) > \right\}$ denotes the collected performance information on the target dataset $D _ { \mathrm { n e w } }$ during the search phase.

STEP 2: Quick Search for the Best Model. <sup>With</sup> <sup>the</sup> <sup>high-</sup> level new dataset representation <sub>DEmb</sub> $[ D _ { \mathrm { n e w } } ]$ . We can combine <sub>MetaPredictor</sub> with the high-level model representations to flter out efective CTR models from our search space.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Meta-Learning Based Search Strategy
Require: A target dataset $D_{\text{new}}$, search space $\mathbb{M}$, a relational graph on CTR model composition $\mathcal{G}$, pre-trained meta predictor MetaPredictor, pre-learned node embeddings of the input graph MEMb, number of search rounds $S$
Ensure: An optimal CTR model $M^{*} \in \mathbb{M}$ on the target dataset $D_{\text{new}}$
1: NewInfo $\leftarrow \emptyset$
2: while search round $&lt; S$ do
3: # Update representations of the target dataset according to Equation 7
4: for $&lt; M, D_{\text{new}}, \mathcal{L}(M, D_{\text{new}}) &gt; \in$ NewInfo do
5: MetaPredictor $(M, D_{\text{new}}) \leftarrow$ Get MetaPredictor's prediction according to Algorithm 1's Line 6-9
6: $\mathbf{L}_{data} \leftarrow \mathbf{L}_{data} + (\mathbf{MetaPredictor}(M, D_{\text{new}}) - \mathcal{L}(M, D_{\text{new}}))^2$
7: end for
8: DEmb $[D_{\text{new}}] \leftarrow$ optimize DEmb $[D_{\text{new}}]$ by minimizing Ldata using gradient descent
9: # Search for the best CTR model according to Equation 9
10: $M_{rand}^{list} \leftarrow$ Random sample some well-performed CTR models from NewInfo and some CTR models from $\mathbb{M}$
11: $\mathcal{G}(M_{rand}^{list}) \leftarrow$ Sample a ego graph w.r.t. $M_{rand}^{list}$ from $\mathcal{G}, M_{samp}^{list} \leftarrow$ CTR models in $\mathcal{G}(M_{rand}^{list})$
12: $\mathbf{MEmb'} \leftarrow$ APPNP(MEmb[$\mathcal{G}(M_{rand}^{list})$], $\mathcal{G}(M_{rand}^{list})$)
13: $\widetilde{\mathbf{MEmb}}[M] \leftarrow \mathbf{MEmb}'[M], M \in M_{samp}^{list}$
14: MetaPredictor $(M, D_{\text{new}}) \leftarrow$ FC[$\widetilde{\mathbf{MEmb}}[M], \mathbf{DEmb}[D_{\text{new}}]$], $M \in M_{samp}^{list}$
15: $M^{*} \leftarrow$ arg min$_{M \in M_{samp}^{list}}$ MetaPredictor $(M, D_{\text{new}})$
16: # Fine tune and update
17: Fine tune MetaPredictor and MEMb according to Equation 10 every few rounds
18: NewInfo $\leftarrow$ NewInfo $\cup\{M^{*}, D_{\text{new}}, \mathcal{L}(M^{*}, D_{\text{new}})\}$
19: end while
20: $M^{*} \leftarrow$ CTR model with the lowest Logloss in NewInfo
21: return $M^{*}$
</div>

$$
\begin{array}{l} M ^ {*} = \underset {M \in \mathbb {M}} {\arg \min} \mathcal {L} (M, D _ {\text {new}}) \\ = \underset {M \in \mathbb {M}} {\arg \min} \mathbf {M e t a P r e d i c t o r} (M, D _ {\text {new}}) \\ = \underset {M \in \mathbb {M}} {\arg \min} \mathbf {F C} \Big [ \widetilde {\mathbf {M E m b}} [ M ], \mathbf {D E m b} [ D _ {\text {new}} ] \Big ] \end{array}\tag{8}
$$

where <sub>MEmb</sub> <sub>[</sub>?<sub>]</sub> can be obtained by the pre-learned <sub>MEmb</sub> combined with the APPNP part of the <sub>MetaPredictor</sub>, and the detailed process will be introduced in Section III-D. Note that predicting the performance of all CTR models in M is costly. In order to further the search efciency, in AutoCTR, we randomly sample some well-performed CTR models from <sub>NewInfo</sub> and some CTR models from the search space M. We only analyze the performance of these sampled CTR models and some CTR models similar to them, which are denoted by $\mathbb { M } _ { s a m p } ^ { l i s t } .$ , for searching the best CTR model, so as to further reduce the search cost.

$$
M ^ {*} = \underset {M \in \mathbb {M} _ {s a m p} ^ {l i s t}} {\arg \min} \mathbf {F C} \left[ \widetilde {\mathbf {M E m b}} [ M ], \mathbf {D E m b} [ D _ {\text { new }} ] \right]\tag{9}
$$

The valuable performance mapping experience contained in <sub>MetaPredictor</sub> pre-learned in Section III-B can help us quickly select suitable CTR models according to the characteristics of the $D _ { \mathrm { n e w } } ,$ guide us to more efciently and more efectively explore the huge CTR CASH search space. Note that in the search phase of AutoCTR, we also add a fne-tune mechanism <sup>to</sup> MetaPredictor<sup>.</sup> <sup>We</sup> <sup>fne-tune</sup> MetaPredictor <sup>every</sup> <sup>certain</sup> number of iterations using both <sub>MetaInfo</sub> and <sub>NewInfo</sub> (loss function shown as follows), making the <sub>MetaPredictor</sub> ft better with the target dataset $D _ { \mathrm { n e w } }$ , thereby guiding a more exact model selection process.

$$
\sum_ {<   M, D, \mathcal {L} > \in \text { MetaInfo } \cup \text { NewInfo }} \left(\text { MetaPredictor } (M, D) - \mathcal {L}\right) ^ {2}\tag{10}
$$

<sub>Iterative</sub> <sub>Execution.</sub> In the search phase of AutoCTR, we continuously alternate the above two steps. Specifcally, in STEP 2, the best CTR model $M ^ { * }$ obtained in each round will be independently trained and evaluated to obtain its performance on $D _ { \mathrm { n e w } }$ . Then this new record will be put into the performance information collector <sub>NewInfo</sub> and used for Emb $[ D _ { \mathrm { n e w } } ]$ training in the subsequent STEP 1.

In this way, more and more performance information on the target dataset $D _ { \mathrm { n e w } }$ can help us to obtain increasingly better target dataset representation <sub>DEmb</sub> $[ D _ { \mathrm { n e w } } ]$ . Furthermore, the higher-quality <sub>DEmb</sub> $[ D _ { \mathrm { n e w } } ]$ can guide us to select the best model more accurately. In AutoCTR, two steps alternately reciprocate to obtain better CTR CASH performance.

Algorithm 2 summarizes the overall workfow of the metalearning based search strategy in AutoCTR. In AutoCTR, we execute this search strategy online, and quickly gain the optimal CTR model for the target CTR dataset under the guidance of meta experiences pre-learned in Algorithm 1.

<sub>Summary</sub> <sub>of</sub> <sub>Advantages.</sub> The advantages of our proposed meta-learning based search strategy are as follows.

• Adaptive dataset feature representation<sup>:</sup> <sup>Our</sup> <sup>search</sup> strategy applies adaptive dataset feature representation method $\mathbf { D E m b } [ D _ { \mathrm { n e w } } ]$ . It can dynamically adjust and optimize the representation of the target dataset as new performance information is added. Unlike manually designed feature extraction and augmentation methods, this method can automatically learn performance-related highorder feature representations of the target dataset, and at the same time, it can efectively alleviate the difculty of feature selection and extraction.

• Utilize meta experiences to improve search efciency<sup>:</sup> Our search strategy utilizes pre-learned <sub>MetaPredictor</sub> to fully understand and learn the mapping relationships between various datasets, models and performance. When selecting the best solution on the new dataset, our search strategy does not need to evaluate great amount of CTR models so as to gain efective selection basis from scratch. It can leverage pre-obtained mapping relation for fast and more accurate inference, greatly reduce useless evaluations and improve the search efciency.

## D. GNN Based Embedding Learning Method

It can be noted that <sub>MetaPredictor</sub> requires vectorized representations of each CTR models in the search space M, i.e., requires efective <sub>MEmb</sub> representation method.

A common method is to implement <sub>MEmb</sub> by directly using an embedding layer. However, this method considers each CTR model in M to be independent, ignoring the details of its composition, which can not exploit the relationships with regard to composition to improve the learning quality of the model embeddings. When the number of CTR models covered by the meta-information <sub>MetaInfo</sub> is very small, it is impossible to obtain valid representations of the large number of CTR models that are not covered. This can mislead the search strategy and reduce the efciency and efectiveness of the search strategy.

To make up for this defect, in AutoCTR, we design a GNN based embedding learning method to improve quality of the model representations. In this embedding learning method, we make full use of meta-information <sub>MetaInfo</sub> combined with the potential composition relationships among CTR models to represent diferent CTR models more accurately.

Idea of GNN based Embedding Representation. <sup>We</sup> construct a relational graph $\mathcal { G }$ to expose the associative relationships between diferent CTR models in M in terms of their compositions. This is done by connecting each models with its components, including its algorithm name and hyperparameter settings, and thus indirectly linking models with the same components in ${ \mathcal { G } } .$

Example of $_ { \mathcal { G } }$ An relation graph example is shown in Fig. 2. We use purple circles to indicate each diferent CTR models in the search space M, blue circles to indicate specifc hyperparameter settings (each contains a particular hyperparameter name and its specifc setting value) and green circles to indicate the algorithm names. The lines in the relation graph indicate that a specifc hyperparameter setting or model name is used for a particular CTR model. When we discuss a specifc CTR model, e.g. $M _ { 3 } \in \mathbb { M }$ in ${ \mathcal { G } } .$ , we can quickly obtain all its components, i.e. $h _ { 2 } , m _ { 1 }$ and $h _ { 6 } .$ , under the guidance of $\mathcal { G }$ . Thus, for two CTR models, if the same algorithm is used, i.e., the two models are connected to the same algorithmic nodes, then they are likely to have a lot of common hyperparameter connectivity. And if the two models come from diferent CTR algorithms, then they may still use some similar training setups, i.e., the same ? node connectivities exist, while models from diferent algorithms may also use some widely used hyperparameters such as hidden size, for example. Based on the above process, we can quickly obtain the associated CTR models through the relation graph <sub>G</sub>.

To get a higher-order representation of a particular CTR model $M \in \mathbb { M }$ , we introduce APPNP [42], a state-of-the-art GNN technique to take full advantage of its component features and the solution representation associated with it to refne its higher-order representation. The formulatons are as follows:

$$
\begin{array}{l} \mathbf {M E m b} ^ {*} = \mathbf {A P P N P} (\mathbf {M E m b} [ \mathcal {G} ], \mathcal {G}) \\ \widetilde {\mathbf {M E m b}} [ M ] = \mathbf {M E m b} ^ {*} [ M ] \end{array}\tag{11}
$$

where <sub>MEmb</sub> is a common embedding layer which contain embeddings of all nodes, including CTR model nodes and their component nondes, in the relation graph <sub>G</sub>. <sub>MEmb [</sub>?<sub>]</sub> denotes the high-level model embedding w.r.t. ? <sub>∈</sub> M learned by the GNN technique.

<sub>Graph</sub> <sub>Sampling.</sub> We notice that Equation 11 need to put the entire graph structure and the embedding of all the CTR models into the GNN for computation. However, the relation graph <sub>G</sub> is genetally huge consisting of huge amount of CTR models, $\mathrm { e . g . }$ our search space M contains hundreds of thousands of CTR models, and putting such huge graph directly into the GNN for computation would be very time-consuming. Therefore, in AutoCTR we propose to sample <sub>G</sub> according to the target model $M \in \mathbb { M }$ and construct an ego subgraph w.r.t. ? for analysis:

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 3 AutoCTR Algorithm
1: # Offline Execution
2: MetaPredictor, MEMb ← Run Algorithm 1 and get a well-trained meta predictor
3: # Online Execution
4:  $M^{*}$  ← Run Algorithm 2 and find an optimal CTR model from the search space M for the target dataset  $D_{new}$ 
5: Output ( $D_{new}, M^{*}$ )
</div>

$$
\mathbf {M E m b} ^ {\prime} = \operatorname{APPNP} \left(\mathbf {M E m b} [ \mathcal {G} (M) ], \mathcal {G} (M)\right)
$$

$$
\widetilde {\mathbf {M E m b}} [ M ] = \mathbf {M E m b} ^ {\prime} [ M ]\tag{12}
$$

where $\mathcal { G } ( M )$ denotes an ego graph in the whole graph $\mathcal { G }$ sampled at the centre of the CTR model $M \in \mathbb { M }$

Note that, although the above GNN based learning method is efective, it is time consuming to derive the embeddings of all the CTR models in M. Therefore, in STEP 2 of Section III-C, we randomly sample some high-performance CTR models from the <sub>NewInfo</sub> and some CTR models from the search space M, which are denoted by $\mathbb { M } _ { r a n d } ^ { l i s t }$ . We only analyze the performance of CTR models involved in $\overset { \cdot } { \boldsymbol { G } } ( \mathbb { M } _ { r a n d } ^ { l i s t } )$ , which are denoted by $\mathbb { M } _ { s a m p } ^ { l i s t } .$ , for quickly searching for the best CTR model. Algorithm 2’s Line 10-13 summarizes this workfow, and Algorithm 2’s Line 6-8 summarizes the workfow of the GNN based learning method in the meta experience learning part of AutoCTR.

## E. AutoCTR Algorithm

Algorithm 3 summarizes the workfow of AutoCTR algorithm. For a specifc CTR task, for a new CTR dataset, AutoCTR can quickly obtain the embedding of the new dataset through ofine learned MetaInfo, model embeddings, and the performance predictor. By combining the emebdding of the new dataset with the CTR model embeddings, we use the trained performance predictor to estimate the performance of each model in the search space on the new dataset, thereby conducting an efcient search. AutoCTR’s ofine part executes the meta experience learning method in Algorithm 1 to obtain a welltrained meta predictor and high-level embeddings to support the subsequent search tasks. Then, AutoCTR executes the online part by running Algorithm 2, it deals with diferent CTR CASH tasks with the help of the meta experience provided by the ofine part. The ofine part of AutoCTR can be executed once or periodically, and then share the meta experience obtained by it in diferent tasks. Therefore, it does not cost too much time. As for the online part of AutoCTR, it’s running time is mainly determined by the search rounds ? and the scale of the target dataset $D _ { \mathrm { n e w } }$ set by the users. When ? and the scale of $D _ { \mathrm { n e w } }$ are small, the evaluation cost in the search phase is small, and therefore AutoCTR’s online part can be fnished quickly.

<sub>Time</sub> <sub>Complexity.</sub> The main time cost of the AutoCTR algorithm is consumed by the following three parts: data representation learning, best model search and <sub>MetaPredictor</sub> optimization. With the increase of the search rounds, more performance information can be collected for learning and optimization assisting in searching for better models. Suppose the average complexity of data representation learning using a piece of information is ? <sub>(</sub>? <sub>)</sub>, then the overall time cost of this step is $O ( S ^ { 2 } \times T )$ , where ? is the search rounds of the algorithm. Suppose the average complexity of training <sub>MetaPredictor</sub> using a piece of information is $O ( P )$ , then the <sub>MetaPredictor</sub> optimization step costs $O ( S ^ { 2 } \times P )$ overall. As for the model search step, in each iteration, an ego graph related to $M _ { r a n d } ^ { l i s t }$ is sampled for <sub>MetaPredictor</sub> selection. Denote the scale of the sampled ego graph as $N \times | M _ { r a n d } ^ { l i s t } |$ , where ? is the average node degree, then the complexity of model search step is $O ( N \times | M _ { r a n d } ^ { l i s t } | )$ . In all, the time complexity of AutoCTR algorithm is $O ( S ^ { ' 2 } \times T + S ^ { 2 } \times P + N \times | M _ { r a n d } ^ { l i s t } | )$

TABLE II  
Statistical information of the CTR datasets used in our experiments.

<table><tr><td>Dataset</td><td># Users</td><td># Items</td><td># Categories</td><td># Samples</td></tr><tr><td>Clothing Shoes&amp;Jewelry</td><td>22,363</td><td>12,101</td><td>220</td><td>176,139</td></tr><tr><td>Pet Supplies</td><td>19,856</td><td>8,510</td><td>307</td><td>137,980</td></tr><tr><td>Sports&amp;Outdoors</td><td>35,598</td><td>18,357</td><td>1,072</td><td>260,739</td></tr><tr><td>Beauty</td><td>3,783</td><td>2,658</td><td>179</td><td>54,225</td></tr><tr><td>Movies&amp;TV</td><td>35,896</td><td>28,589</td><td>15</td><td>752,676</td></tr><tr><td>Electronics</td><td>39,991</td><td>22,048</td><td>673</td><td>561,100</td></tr><tr><td>MovieLens-100K</td><td>943</td><td>1,682</td><td>10</td><td>100,000</td></tr><tr><td>MovieLens-1M</td><td>6,040</td><td>3,900</td><td>10</td><td>1,000,209</td></tr></table>

## IV. Experiments

In this section, we examine the performance of AutoCTR algorithm. Firstly, we compare AutoCTR with the state-of-theart CASH algorithms to analyze the efectiveness of AutoCTR (Section IV-B). Then, we conduct ablation experiments to analyze the signifcance of meta-learning and the GNN-based embedding learning method designed in AutoCTR (Section IV-C). Finally, we analyze the efect of two important paramaters on the performance AutoCTR (Section IV-D).

Section IV-A gives the the experimental setup. All our experiments are implemented using Pytorch and are executed on the GeForce RTX 3090 GPU machine.

## A. Experimental Settings

<sub>Datasets.</sub> The datasets are divided into the meta part and the searchpart. The meta information is obtained from the meta part datasets,on which we completely train and evaluate sampled CTR models. The search part datasets are used as the target new datasets for model searching. The specifc datasets of these two parts are as follows:

<sub>•</sub> Meta datasets: 3 Amazon datasets<sup>1</sup>, i.e., <sub>Clothing</sub> Shoes&Jewelry<sup>,</sup> Pet Supplies<sup>,</sup> <sup>and</sup> Sports&Outdoors<sup>.</sup> <sup>This</sup> kind of dataset contains product reviews in diferent categories and metadata information of the products.

<sub>•</sub> Search datasets: 3 Amazon datasets, i.e., <sub>Beauty</sub>, <sub>Movies&TV</sub>, and <sub>Electronics</sub>; And 2 MovieLens datasets , <sup>i.e.,</sup> MovieLens-100k <sup>and</sup> MovieLens1m<sup>.</sup> <sup>This</sup> <sup>kind</sup> <sup>of</sup> dataset records the ratings of users on diferent movies.

TABLE III  
The validation performance, including validation AUC and validation Logloss, of the optimal CTR model search by different CASH algorithms. The bold values in the table indicate the best CASH algorithm on the corresponding dataset, and the underlined values INDICATE THE SECOND BEST

<table><tr><td rowspan="2">Dataset</td><td colspan="5">Validation AUC / Logloss (%)</td></tr><tr><td>AutoCTR</td><td>Rising Bandit</td><td>SMAC</td><td>TPE</td><td>Random Search</td></tr><tr><td>Beauty</td><td>0.8228/0.5170</td><td>0.7866/0.5525</td><td>0.8103/0.5323</td><td>0.8248/0.5194</td><td>0.8041/0.5421</td></tr><tr><td>Movies and TV</td><td>0.8237/0.5141</td><td>0.8130/0.5351</td><td>0.8225/0.5262</td><td>0.8183/0.5218</td><td>0.8146/0.5291</td></tr><tr><td>Electronics</td><td>0.7727/0.5700</td><td>0.7604/0.5801</td><td>0.7714/0.5629</td><td>0.7703/0.5705</td><td>0.7586/0.5803</td></tr><tr><td>MovieLens-100k</td><td>0.9085/0.3807</td><td>0.8975/0.4058</td><td>0.8974/0.4052</td><td>0.9019/0.3894</td><td>0.8990/0.4046</td></tr><tr><td>MovieLens-1M</td><td>0.9544/0.2705</td><td>0.9455/0.3022</td><td>0.9429/0.3047</td><td>0.9551/0.2678</td><td>0.9497/0.2877</td></tr></table>

Detailed statistical information is shown in Table II. For each dataset, we divide it into a training set, a validation set and a test set in the ratio of 3:1:1. We use validation set to examine the performance of CTR models during the search, and report the test performance of the CTR models searched by each CASH algorithms to examine the performance of AutoCTR.

<sub>Evaluation</sub> <sub>Metrics.</sub> In the experiments, we use two popular evaluation metrics: <sub>AUC</sub> (Area Under ROC curve) and <sub>Logloss</sub> (cross entropy), to measure the performance of the CTR model [2], [43]. It is noticeable that a slightly higher <sub>AUC</sub> or lower <sub>Logloss</sub> at 1<sub>‰</sub>-level is regarded signifcant for CTR prediction task, which has also been pointed out in existing works [14], [22], [23], [44]–[50].

<sub>Compared</sub> <sub>Algorithms.</sub> In the experiments, we compare AutoCTR with the following 5 state-of-the-art CASH algorithms to examine the efectiveness and the efciency.

<sub>•</sub> Random Search: A commonly used CASH baseline, which randomly select CTR models from the search space without using any previous knowledge.

<sub>•</sub> Rising Bandit [9]: A bandit based CASH algorithm which allows to remove candidate algorithms with lower performance so that more resources can be allocated to more promising models.

<sub>•</sub> SMAC [51]: A Bayesian Optimization (BO) based CASH algorithm which uses random forest as the surrogate model, utilizes previous trials’ information to predict the next CTR model to be evaluated.

<sub>•</sub> TPE [52]: A BO based CASH algorithm which uses tree parzen estimator as the surrogate model to estimate where the maximum reward model is.

<sub>•</sub> EnhancingBHPO [38]: A recently proposed enhanced bandit based HPO algorithm which constructs two kinds of folds to facilitate better evaluation of the confguration in the cross-validation process.

Note that AutoCTR is a non-parallel algorithm, so it has not been compared with parallel CASH algorithms such as [39].

<sub>Implementation</sub> <sub>Details.</sub> In our experiments, the CTR model search space M consists of 18 state-of-the-art CTR algorithms <sup>3</sup> with diferent hyperparameter setting spaces. We also describe the search space construction details including all the hyperparameters in our source code <sup>4</sup>

TABLE IV  
The best test performance, including AUC and Logloss, of the Top-10 CTR models search by different CASH algorithms.

<table><tr><td rowspan="2">Dataset</td><td colspan="6">Test AUC / Logloss (%)</td></tr><tr><td>AutoCTR</td><td>Rising Bandit</td><td>SMAC</td><td>TPE</td><td>Random Search</td><td>EnhancingBHPO</td></tr><tr><td>Beauty</td><td>0.8306/0.5130</td><td>0.7956/0.5473</td><td>0.8129/0.5279</td><td>0.8273/0.5111</td><td>0.8104/0.5339</td><td>0.7929/0.5513</td></tr><tr><td>Movies and TV</td><td>0.8358/0.4998</td><td>0.8194/0.5383</td><td>0.8410/0.5006</td><td>0.8233/0.5159</td><td>0.8298/0.5114</td><td>0.8210/0.5366</td></tr><tr><td>Electronics</td><td>0.7824/0.5608</td><td>0.7762/0.5649</td><td>0.7794/0.5608</td><td>0.7753/0.5649</td><td>0.7700/0.5705</td><td>0.7774/0.5645</td></tr><tr><td>MovieLens-100k</td><td>0.9073/0.3819</td><td>0.8995/0.3983</td><td>0.9031/0.3933</td><td>0.9056/0.3970</td><td>0.9011/0.3927</td><td>0.9002/0.4092</td></tr><tr><td>MovieLens-1M</td><td>0.9577/0.2615</td><td>0.9538/0.2766</td><td>0.9472/0.2947</td><td>0.9572/0.2653</td><td>0.9546/0.2735</td><td>0.9441/0.3054</td></tr></table>

In AutoCTR, we use aforementioned Amazon CTR datasets for <sub>MetaInfo</sub> construction. For each dataset, we randomly select 100 CTR models from M for evaluation, and thus construct the <sub>MetaInfo</sub> with 700 performance records. With the <sub>MetaInfo</sub>, we use an Adam optimizer with the learning rate of 1e-3 for <sub>MetaPredictor</sub> pre-training. We set the GNN scale, which denotes the number of neighboring CTR models contained in the sampled ego graph <sub>G</sub> <sub>[</sub>?<sub>]</sub> in Equation 12, to 100 by default.

In the search phase, we perform a total of ? <sub>=</sub> 100 iterations of search. For each iteration, we train the searched CTR model with 8 epochs and evaluate it using the validation set. We fnetune the <sub>MetaPredictor</sub> every single iteration using an Adam optimizer with the learning rate of 1e-5.

As for the compared CASH algorithms and CTR algorithms, we follow the implementation details reported in their papers, and control the budget of each CASH algorithm to be the same.

It is important to note that for the enhanced rising bandit method EnhancingBHPO, the reward for the model selection is based on the 5-fold cross-validation performance. This approach tends to yield higher validation performance than typical validation methods, as the validation set in one fold may be used as part of the training set in another. Due to this inherent advantage, the validation performance of EnhancingBHPO cannot be fairly compared with that of standard validation approaches. Consequently, we report only the test performance of the best model selected by EnhancingBHPO in our experiments and exclude EnhancingBHPO from the validation performance curves of other CASH algorithms shown in Fig. 3.

## B. Performance Evaluation

In this part, we compare AutoCTR with other CASH algorithms to analyze the efectiveness and importance of AutoCTR respectively. We evaluate the inference performance of each searched model based on validation results. After executing each CASH algorithm, we retrain the selected CTR models and compare their inference performance on the test dataset.

Comparison with CASH Algorithms. <sup>The</sup> <sup>validation</sup> <sup>and</sup> test performance of diferent CASH algorithms are shown in Table III and Table IV, respectively. We can observe that <sub>AutoCTR</sub> outperforms the other fve CASH algorithms, which ignore the valuable meta experiences, comprehensively considering the performance on fve CTR datasets, and discovering very competitive CTR models within the same search time.

![](images/c6992690bb62659db7ab7ac03cf65ab1b3f433c7771b4724e18efe9bd0a484e9.jpg)  
Fig. 3. The inference performance of the model searched during the run of each CASH algorithm on the validation datasets. Curves about Search Time/h and the Logloss of the optimal CTR model searched are given. Each point on the curve is the performance of the best CTR model searched so far by this CASH algorithm at the current time point.

Take the result on Beauty as an example, AutoCTR achieves an AUC of 0.8228 and 0.8306 on the validation set and test set respectively, and in comparison, the fnal performance of the other CASH algorithms is generally not as good as that of AutoCTR. Although the AUC of TPE on the validation set was 0.002 higher than that of AutoCTR, its AUC on the test set is 0.8273, which is clearly not as good as the result of AutoCTR.

These results demonstrate the efectiveness of our proposed algorithm. With the help of the meta experience learning method, AutoCTR can take full advantage of the historical experiences to better understand the given dataset and the CTR models in the search space, thus providing better recommendation results more efciently.

<sub>Search</sub> <sub>Efciency</sub> <sub>Analysis.</sub> We further analyze the performance of diferent CASH algorithms at diferent search phases, and results are shown in Fig. 3. From Fig. 3 we can see that at the same time, our AutoCTR algorithm can fnd better CTR models compared with other CASH algorithms. In particular, our algorithm works well at the early stage of the search. It can fnd good CTR models more quickly compared with the other CASH algorithms ignoring meta experience.

Taking the Movies and TV dataset as an example, at a relatively early time point of 0.1 hour, AutoCTR has found a well-performed CTR model, while the other CASH algorithms need about an hour or even more time to search for a CTR model with the same or better performance.

These results show the efciency of AutoCTR. The <sub>MetaPredictor</sub> can learn the higher-order representations of the CTR models in advance, which is benefcial for AutoCTR to quickly understand the features inherent in diferent models and quickly fnd suitable CTR models.

<sub>Single</sub> <sub>Algorithm</sub> <sub>Analysis.</sub> We further analyze the best test performance (the best test AUC score) achieved by the 18 CTR algorithms involved in our search space, and list the details of the best model searched on diferent datasets to examine the importance of applying CASH to the CTR area. Results are shown in Fig. 4.

From Fig. 4 we can see that, in general, a single CTR algorithm can not ft all CTR datasets and the optimal CTR model solution is diferent on diferent datasets. This proves the starting point of our algorithm, which is to fnd the most suitable CTR model quickly for diferent datasets. Flexibly and automatically select the appropriate CTR model for the give task is signifcant. It can provide great convenience for using the existing CTR models, making the existing techniques to create more practical values.

![](images/cba441964066a6647fc2d358dd4f5164bab360e6c1b8a281541290b490448496.jpg)  
Fig. 4. Performance of diferent CTR models on diferent Datasets. The best model for each dataset is as follows: <sub>{</sub>MovieLens-100k: DIN, MovieLens1m: DIEN, AmazonBeauty: DCNMix, AmazonElectronics: DIEN, AmazonMovies: DIN<sub>}</sub>.

TABLE V  
The validation performance, including validation AUC and validation Logloss, of the optimal CTR model search by <sub>AutoCTR</sub> and AutoCTR without Meta or GNN.

<table><tr><td rowspan="2">Dataset</td><td colspan="3">Validation Performance (AUC / Logloss (%))</td></tr><tr><td>AutoCTR</td><td>AutoCTR without Meta-learning</td><td>AutoCTR without GNN</td></tr><tr><td>MovieLens-100k</td><td>0.9085/0.3807</td><td>0.9004/0.4192</td><td>0.9042/0.4072</td></tr><tr><td>Electronics</td><td>0.7727/0.5700</td><td>0.7703/0.5710</td><td>0.7706/0.5708</td></tr></table>

This also proves the diversity of the algorithms in our search space as well as the generalization ability and robustness of our search strategy. It is worth mentioning that in our experiments we use a search space consisting of 18 CTR algorithms and their hyperparameters, and the scale of such a search space is very large, and with the diversity available, such a search space fully proves the search and meta-learning capability of AutoCTR. When the user specifes newly proposed CTR algorithms as candidate CTR algorithms, AutoCTR can guide an efcient model search based on the existing meta-knowledge.

Meanwhile, the results in Fig. 4 provide corroboration and further guidance for the design of our search space, because the best performing algorithms and hyperparameters are largely diferent on diferent datasets, and the limitation of the search space has a great impact on the performance of the search algorithms, which may lead to the algorithms ignoring the good models at the beginning. So we need to make the search space as inclusive of all possibilities as possible at the beginning, and at the same time, gradually focus the search space under the guidance of the proposed meta-learning mechanism to improve the efciency and performance of the search.

## C. Ablation Experiments

We further investigate the efect of the meta-learning based search strategy and the GNN based embedding learning, two core components of our search strategy, on the performance of AutoCTR algorithm using the following two variants of AutoCTR, thus verifying the innovations presented in this paper.

TABLE VI  
The best test performance, including AUC and Logloss, of the Top-10 CTR models search by <sub>AutoCTR</sub> and AutoCTR without Meta or GNN.

<table><tr><td rowspan="2">Dataset</td><td colspan="3">Test Performance (AUC / Logloss (%))</td></tr><tr><td>AutoCTR</td><td>AutoCTR without Meta-learning</td><td>AutoCTR without GNN</td></tr><tr><td>MovieLens-100k</td><td>0.9073/0.3819</td><td>0.9022/0.3914</td><td>0.9011/0.3954</td></tr><tr><td>Electronics</td><td>0.7824/0.5608</td><td>0.7759/0.5645</td><td>0.7771/0.5652</td></tr></table>

![](images/f5d169b16301fc010ba7a8d4af7b5066ce3eb41a378a8953320146cb9129181e.jpg)

![](images/a649d8ed8e3ba4cc61fc2eb906948333e53774689e5b386a3c726f23678bad43.jpg)  
Fig. 5. Ablation Results on Meta-Learning and GNN on MovieLens-100k dataset and Electronic dataset. With the help of Meta-Learning and GNN, AutoCTR can fnd better CTR models within the same time.

<sup>1.</sup> AutoCTR without Meta-learning<sup>:</sup> <sup>This</sup> <sup>version</sup> <sup>of</sup> <sup>Au-</sup> toCTR algorithm does not pre-train <sub>MetaPredictor</sub>

2. <sub>AutoCTR</sub> <sub>without</sub> <sub>GNN</sub>: This version of AutoCTR algorithm replaces the GNN-based embedding learning method with a common Embedding layer

1) With and Without Meta-learning and GNN: <sup>Correspond-</sup> ing results are shown in Fig. 5, Table V and Table VI. We can see that the AutoCTR algorithm with meta-learning removed or GNN removed is defcient in the speed of searching out the appropriate CTR model, which shows the importance of metalearning and GNN. Besides, we fnd that the performance of AutoCTR without Meta-learning <sup>is</sup> <sup>much</sup> <sup>worse</sup> <sup>than</sup> AutoCTR <sub>without</sub> <sub>GNN</sub>. This shows that meta experience provided by Meta-learning contributes more to the AutoCTR algorithm compared with the embedding improvement brings by GNN.

Meta-Learning based search strategy can quickly guide the model selection according to the performance mapping experience, while GNN can quickly obtain an efcient representation of each model and improve the rationality of the decision. Both of them are benefcial to improve the search performance and therefore the design of AutoCTR is reasonable.

<sub>2)</sub> <sub>The</sub> <sub>Importance</sub> <sub>of</sub> <sub>GNN:</sub> To further demonstrate the efect of the GNN on the learning ability of <sub>MetePredictor</sub>, in Fig. 6, we plot the training loss and test loss curves of <sub>MetaPredictor</sub> with and without the GNN based embedding learning method. The training loss curve can examine the convergence of <sub>MetaPredictor</sub>, while the test loss curve can examine its predictive ability over the entire search space.

We can see that in the test loss curve on the right of the fgure that the <sub>MetaPredictor</sub> with GNN gradually increases its prediction ability as the number of epochs increases, while the <sub>MetaPredictor</sub> without GNN gets worse and worse prediction ability instead. Comparing the curve of training loss on the left of the fgure, we fnd that the <sub>MetaPredictor</sub> with GNN converges to a certain training loss value and then stabilizes, while the training loss of the <sub>MetaPredictor</sub> without GNN continuously decreases with an obvious tendency of overftting.

![](images/47257ab9c277f20dfdc58a0a2db6621aabe0312a700d09c2a9c469a446db0aec.jpg)

![](images/8bba851d70f5466119f72483ecacffa4b78ca761a1fb854c64b0baf6007febf3.jpg)  
Fig. 6. <sub>MetaPredictor</sub>’s training loss curve and test loss curve on the Video dataset. With the help of GNN, <sub>MetaPredictor</sub> can predict the performance of other CTR models in the search space more reasonably.

TABLE VII  
The test performance, including test AUC and test Logloss, of the best CTR models search by AutoCTR with different meta scales.

<table><tr><td rowspan="2">Dataset</td><td colspan="4">Test Performance (AUC / Logloss (%))</td></tr><tr><td>meta scale=0.0</td><td>meta scale=0.3</td><td>meta scale=0.7</td><td>meta scale=1.0</td></tr><tr><td>MovieLens-100k</td><td>0.9008/0.3937</td><td>0.9016/0.3901</td><td>0.9073/0.3871</td><td>0.9073/0.3819</td></tr><tr><td>Electronics</td><td>0.7748/0.5690</td><td>0.7758/0.5672</td><td>0.7821/0.5651</td><td>0.7824/0.5608</td></tr></table>

These results show the importance of applying GNN in the MetaPredictor<sup>.</sup> <sup>With</sup> <sup>the</sup> <sup>help</sup> <sup>of</sup> <sup>GNN,</sup> <sup>in</sup> MetaPredictor<sup>,</sup> <sup>the</sup> embedding of one CTR model can be used to learn other models with correlation. This makes it possible to efectively generalize to the whole search space by extracting and analyzing correlation and high-dimensional features based on the CTR models in the limited metadata set. Therefore, the predictive ability of our designed GNN-based <sub>MetaPredictor</sub> can increase efectively.

## D. Parameter Analysis

In this section, we further investigate the impact of three parameters on the performance of the AutoCTR algorithm: the meta scale, the GNN scale, and the number of model samples, both with and without NewInfo, when selecting the best models (line 10 in Algorithm 2)

<sub>1)</sub> <sub>Meta</sub> <sub>Scale</sub> <sub>Analysis.:</sub> In the meta parameter analysis, we adjust the meta scale, which indicates what proportion of <sub>MetaInfo</sub> we use for <sub>MetePredictor</sub> pre-training. Through Table VII and Fig. 7, we can see that as the meta scale increases, the performance of the CTR model searched by AutoCTR has a signifcant upward trend. This shows the positive efect of the size of <sub>MetaInfo</sub> on the fnal performance, further indicating the importance of the <sub>MetaPredictor</sub> pre-training stage.

According to the results, in the furture works, we can enrich meta information <sub>MetaInfo</sub> by considering more CTR datasets, providing stronger meta experience to guide the search strategy and thus further improving the performance of AutoCTR.

<sub>2)</sub> <sub>GNN</sub> <sub>Scale</sub> <sub>Analysis:</sub> In the GNN parameter analysis, we adjust the GNN scale, which denotes the number of neighboring CTR models contained in the sampled ego graph <sub>G</sub> <sub>[</sub>?<sub>]</sub> in Equation 12. We can see from Table VIII and Fig. 8 that the search performance of AutoCTR algorithm increases and then decreases with the increase of the GNN graph scale.

![](images/31579c327fb320a86d8bd39b5ddb9329c543d169f9aaab8e55ac33f474e8d809.jpg)

![](images/3e0097c9adb1d584b82bfff5b63926034e2b5657bad52c6e519f41dea3c2f1ff.jpg)  
Fig. 7. The test performance, including test AUC and test Logloss, of the best CTR models search by AutoCTR with diferent meta scales.

The reason for the increase is that as the number of the neighboring CTR models increases, the correlation between the models becomes more accurate, and it is benefcial for GNN to extract their high order features. But as the GNN scale increases further, too many neighboring models are involved, making GNN hard to optimize, reducing the algorithm performance.

According to the above results, we can set the GNN scale to a moderate value, e.g., around 150, when executing the AutoCTR algorithm, and thus maximizing the efect of the GNN based embedding learning and making AutoCTR efective.

3) Model Sampling Scales Analysis: <sup>In</sup> <sup>the</sup> <sup>optimal</sup> <sup>model</sup> sampling phase in each search iteration, i.e. line 10 in Algorithm 2, we sample a certain number of models both from the previously evaluated high-performing models in the NewInfo and from the unexplored search space, and then analyze and flter the similar models centered on them to obtain the optimal model. Combining these two model sets allows the algorithm to explore high-quality models efciently while minimizing sample bias and avoiding local optima. However, the impact of sampling scale on algorithm performance requires further analysis. In this section, we adjust the number of CTR models sampled from NewInfo and randomly from the search space, to examine the impact of the number of model samples on the performance of AutoCTR. Specifcally, in the AutoCTR that we compare with other CASH algorithms, we sample 5 models from NewInfo and 32 from the search space. Here, we also compare it with the numbers of 3/16, 10/64, and 15/96. The results are shown in Table IX.

We can see that the performance of the CTR model searched by AutoCTR increases with the number of model samples. This shows that the more models are sampled, the more comprehensive the search space is covered, and the more likely it is to fnd the best CTR model. However, the performance decreases when the number of model samples is too large. This is because including too many unexplored models from the search space makes it difcult for the search strategy to focus on high-performing models, reducing search efciency. Therefore, we can set the number of model samples to a moderate value, e.g., around 5/32, when executing the AutoCTR algorithm, thus maximizing the search performance of AutoCTR.

## V. Conclusions

In this paper, we propose the <sub>AutoCTR</sub> algorithm, applying CASH to the CTR prediction feld to help ordinary users realize fast and automatic CTR model selection and tuning. In

TABLE VIII  
The test performance, including test AUC and test Logloss, of the best CTR models search by AutoCTR with different GNN graph scales.

<table><tr><td rowspan="2">Dataset</td><td colspan="4">Test Performance (AUC / Logloss (%))</td></tr><tr><td>GNN scale=50</td><td>GNN scale=150</td><td>GNN scale=200</td><td>GNN scale=250</td></tr><tr><td>MovieLens-100k</td><td>0.9027/0.3965</td><td>0.9069/0.3871</td><td>0.9073/0.3871</td><td>0.9011/0.4166</td></tr><tr><td>Electronics</td><td>0.7776/0.5634</td><td>0.7813/0.5601</td><td>0.7741/0.5668</td><td>0.7733/0.5699</td></tr></table>

![](images/a96277bbc271eb188f22acff5f531b40e6fa4a025d26e15350231e885e9c837f.jpg)

![](images/475fa5b853452f8a352f1c2b52e2929c152d9fb2d2dd3d54238779783c4b622f.jpg)  
Fig. 8. The test performance, including test AUC and test Logloss, of the best CTR models search by AutoCTR with diferent GNN graph scales.

TABLE IX  
The test performance, including AUC and Logloss, of the best CTR models search by AutoCTR with different number of model samples.

<table><tr><td rowspan="2">Dataset</td><td colspan="4">Test Performance (AUC / Logloss (%)</td></tr><tr><td>3/16</td><td>5/32</td><td>10/64</td><td>15/96</td></tr><tr><td>MovieLens-100k</td><td>0.9005/0.3921</td><td>0.9073/0.3819</td><td>0.9022/0.3976</td><td>0.9002/0.4027</td></tr><tr><td>Electronics</td><td>0.7807/0.5609</td><td>0.7824/0.5608</td><td>0.7821/0.5583</td><td>0.7710/0.5698</td></tr></table>

AutoCTR, we introduce the meta-learning technique to improve the search efciency. Our proposed meta-learning based search strategy method can efectively combine meta experience and the known evaluation information on the target task to quickly learn the characteristics of the target task and adjust the best solution. It can achieve good search results even when the scale of the meta-information or the search budget is small. In addition, we propose a GNN-based embedding learning method, which can utilize the relationships among diferent CTR models to quickly understand the huge CTR CASH search space, improve the search quality, and help the search strategy to signifcantly improve the search performance. Extensive experimental results demonstrate the efciency, rationality and efectiveness of our AutoCTR algorithm. Compared with the existing CASH methods, AutoCTR is more fexible and practical, and it can fnd better solutions within the short time. In this paper, we only consider the single-fdelity model evaluation method. In future works, we will try to fuse multi-fdelity evaluation techniques to further improve the search efciency and reduce the computational cost of AutoCTR.

## Acknowledgment

This work is supported by National Natural Science Foundation of China (NSFC) (62232005, 62202126). We also appreciate the support from China Mobile Group Heilongjiang Co., Ltd. @ on our research,the research is jointly completed by both parties.

[1] Z. Huang, M. Tao, and B. Zhang, “Deep user match network for <sup>click-through</sup> <sup>rate</sup> <sup>prediction,”</sup> <sup>in</sup> Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information <sub>Retrieval</sub>, 2021, pp. 1890–1894.

[2] J. Qin, W. Zhang, X. Wu, J. Jin, Y. Fang, and Y. Yu, “User behavior retrieval for click-through rate prediction,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>43rd</sub> International ACM SIGIR Conference on Research and Development in Information Retrieval<sup>,</sup> <sup>2020,</sup> <sup>pp.</sup> <sup>2347–2356.</sup>

[3] R. Wang, R. Shivanna, D. Cheng, S. Jain, D. Lin, L. Hong, and E. Chi, “Dcn v2: Improved deep & cross network and practical lessons for webscale learning to rank systems,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>Web</sub> <sub>Conference</sub> <sub>2021</sub>, 2021, pp. 1785–1797.

[4] W. Cheng, Y. Shen, and L. Huang, “Adaptive factorization network: Learning adaptive-order feature interactions,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>AAAI</sub> Conference on Artifcial Intelligence<sup>,</sup> <sup>vol.</sup> <sup>34,</sup> <sup>no.</sup> <sup>04,</sup> <sup>2020,</sup> <sup>pp.</sup> <sup>3609–</sup> 3616.

[5] C. Wang, H. Wang, T. Mu, J. Li, and H. Gao, “Auto-model: utilizing research papers and hpo techniques to deal with the cash problem,” in 2020 IEEE 36th International Conference on Data Engineering (ICDE)<sup>.</sup> IEEE, 2020, pp. 1906–1909.

[6] T. Mu, H. Wang, C. Wang, Z. Liang, and X. Shao, “Auto-cash: A metalearning embedding approach for autonomous classifcation algorithm <sup>selection,”</sup> Information Sciences<sup>,</sup> <sup>2022.</sup>

[7] T. Mu, H. Wang, S. Zheng, Z. Liang, C. Wang, X. Shao, and Z. Liang, “Tsc-automl: Meta-learning for automatic time series classifcation algo-<sup>rithm</sup> <sup>selection,”</sup> <sup>in</sup> 2023 IEEE 39th International Conference on Data <sub>Engineering</sub> <sub>(ICDE)</sub>, 2023, pp. 1032–1044.

[8] C. Thornton, F. Hutter, H. H. Hoos, and K. Leyton-Brown, “Auto-weka: Combined selection and hyperparameter optimization of classifcation <sup>algorithms,”</sup> <sup>in</sup> Proceedings of the 19th ACM SIGKDD international conference on Knowledge discovery and data mining<sup>,</sup> <sup>2013,</sup> <sup>pp.</sup> <sup>847–</sup> 855.

[9] Y. Li, J. Jiang, J. Gao, Y. Shao, C. Zhang, and B. Cui, “Efcient automatic <sup>cash</sup> <sup>via</sup> <sup>rising</sup> <sup>bandits,”</sup> <sup>in</sup> Proceedings of the AAAI Conference on <sub>Artifcial</sub> <sub>Intelligence</sub>, vol. 34, no. 04, 2020, pp. 4763–4771.

[10] Y. Shan, T. R. Hoens, J. Jiao, H. Wang, D. Yu, and J. Mao, “Deep crossing: Web-scale modeling without manually crafted combinatorial features,” in Proceedings of the 22nd ACM SIGKDD international conference on knowledge discovery and data mining<sup>,</sup> <sup>2016,</sup> <sup>pp.</sup> <sup>255–262.</sup>

[11] W. Zhang, T. Du, and J. Wang, “Deep learning over multi-feld categorical <sup>data,”</sup> <sup>in</sup> European conference on information retrieval<sup>.</sup> <sup>Springer,</sup> <sup>2016,</sup> pp. 45–57.

[12] Y. Qu, H. Cai, K. Ren, W. Zhang, Y. Yu, Y. Wen, and J. Wang, “Productbased neural networks for user response prediction,” in <sub>2016</sub> <sub>IEEE</sub> <sub>16th</sub> International Conference on Data Mining (ICDM)<sup>.</sup> <sup>IEEE,</sup> <sup>2016,</sup> <sup>pp.</sup> 1149–1154.

[13] H.-T. Cheng, L. Koc, J. Harmsen, T. Shaked, T. Chandra, H. Aradhye, G. Anderson, G. Corrado, W. Chai, M. Ispir <sub>et</sub> <sub>al.</sub>, “Wide & deep learning <sup>for</sup> <sup>recommender</sup> <sup>systems,”</sup> <sup>in</sup> Proceedings of the 1st workshop on deep learning for recommender systems<sup>,</sup> <sup>2016,</sup> <sup>pp.</sup> <sup>7–10.</sup>

[14] R. Wang, B. Fu, G. Fu, and M. Wang, “Deep & cross network for ad click predictions,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>ADKDD’17</sub>, 2017, pp. 1–7.

[15] H. Guo, R. Tang, Y. Ye, Z. Li, and X. He, “Deepfm: a factorizationmachine based neural network for ctr prediction,” <sub>arXiv</sub> <sub>preprint</sub> arXiv:1703.04247<sup>,</sup> <sup>2017.</sup>

[16] J. Xiao, H. Ye, X. He, H. Zhang, F. Wu, and T.-S. Chua, “Attentional factorization machines: Learning the weight of feature interactions via <sup>attention</sup> <sup>networks,”</sup> arXiv preprint arXiv:1708.04617<sup>,</sup> <sup>2017.</sup>

[17] X. He and T.-S. Chua, “Neural factorization machines for sparse predictive <sup>analytics,”</sup> <sup>in</sup> Proceedings of the 40th International ACM SIGIR conference on Research and Development in Information Retrieval<sup>,</sup> <sup>2017,</sup> <sup>pp.</sup> 355–364.

[18] J. Lian, X. Zhou, F. Zhang, Z. Chen, X. Xie, and G. Sun, “xdeepfm: Combining explicit and implicit feature interactions for recommender <sup>systems,”</sup> <sup>in</sup> Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery & data mining<sup>,</sup> <sup>2018,</sup> <sup>pp.</sup> <sup>1754–1763.</sup>

[19] G. Zhou, X. Zhu, C. Song, Y. Fan, H. Zhu, X. Ma, Y. Yan, J. Jin, H. Li, and K. Gai, “Deep interest network for click-through rate prediction,” <sup>in</sup> Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery & data mining<sup>,</sup> <sup>2018,</sup> <sup>pp.</sup> <sup>1059–1068.</sup>

[20] G. Zhou, N. Mou, Y. Fan, Q. Pi, W. Bian, C. Zhou, X. Zhu, and K. Gai, “Deep interest evolution network for click-through rate prediction,” in Proceedings of the AAAI conference on artifcial intelligence<sup>,</sup> <sup>vol.</sup> <sup>33,</sup> no. 01, 2019, pp. 5941–5948.

[21] Y. Feng, F. Lv, W. Shen, M. Wang, F. Sun, Y. Zhu, and K. Yang, “Deep session interest network for click-through rate prediction,” <sub>arXiv</sub> <sub>preprint</sub> arXiv:1905.06482<sup>,</sup> <sup>2019.</sup>

[22] T. Huang, Z. Zhang, and J. Zhang, “Fibinet: combining feature importance and bilinear feature interaction for click-through rate prediction,” in Proceedings of the 13th ACM Conference on Recommender Systems<sup>,</sup> 2019, pp. 169–177.

[23] W. Song, C. Shi, Z. Xiao, Z. Duan, Y. Xu, M. Zhang, and J. Tang, “Autoint: Automatic feature interaction learning via self-attentive neural networks,” <sup>in</sup> Proceedings of the 28th ACM International Conference on Information and Knowledge Management<sup>,</sup> <sup>2019,</sup> <sup>pp.</sup> <sup>1161–1170.</sup>

[24] Y. Yang, B. Xu, S. Shen, F. Shen, and J. Zhao, “Operation-aware neural networks for user response prediction,” <sub>Neural</sub> <sub>Networks</sub>, vol. 121, pp. 161–168, 2020.

[25] H. Liu, J. Lu, X. Zhao, S. Xu, H. Peng, Y. Liu, Z. Zhang, J. Li, J. Jin, Y. Bao <sub>et</sub> <sub>al.</sub>, “Kalman fltering attention for user behavior modeling in ctr <sup>prediction,”</sup> Advances in Neural Information Processing Systems<sup>,</sup> <sup>vol.</sup> <sup>33,</sup> pp. 9228–9238, 2020.

[26] Z. Li, W. Cheng, Y. Chen, H. Chen, and W. Wang, “Interpretable clickthrough rate prediction through hierarchical attention,” in <sub>Proceedings</sub> of the 13th International Conference on Web Search and Data Mining<sup>,</sup> 2020, pp. 313–321.

[27] C. Xu and M. Wu, “Learning feature interactions with lorentzian factor-<sup>ization</sup> <sup>machine,”</sup> <sup>in</sup> Proceedings of the AAAI Conference on Artifcial <sub>Intelligence</sub>, vol. 34, no. 04, 2020, pp. 6470–6477.

[28] G. Zhou, W. Bian, K. Wu, L. Ren, Q. Pi, Y. Zhang, C. Xiao, X.-R. Sheng, N. Mou, X. Luo <sub>et</sub> <sub>al.</sub>, “Can: revisiting feature co-action for click-through <sup>rate</sup> <sup>prediction,”</sup> arXiv preprint arXiv:2011.05625<sup>,</sup> <sup>2020.</sup>

[29] Y. Luo, H. Zhou, W.-W. Tu, Y. Chen, W. Dai, and Q. Yang, “Network on network for tabular data classifcation in real-world applications,” <sup>in</sup> Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval<sup>,</sup> <sup>2020,</sup> <sup>pp.</sup> <sup>2317–</sup> 2326.

[30] W. Xu, H. He, M. Tan, Y. Li, J. Lang, and D. Guo, “Deep interest with hierarchical attention network for click-through rate prediction,” <sup>in</sup> Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval<sup>,</sup> <sup>2020,</sup> <sup>pp.</sup> <sup>1905–</sup> 1908.

[31] Q. Pi, G. Zhou, Y. Zhang, Z. Wang, L. Ren, Y. Fan, X. Zhu, and K. Gai, “Search-based user interest modeling with lifelong sequential behavior data for click-through rate prediction,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>29th</sub> <sub>ACM</sub> International Conference on Information & Knowledge Management<sup>,</sup> 2020, pp. 2685–2692.

[32] S.-T. Shi, W. Zheng, J. Tang, Q.-G. Chen, Y. Hu, J. Zhu, and M. Li, “Deep time-stream framework for click-through rate prediction by tracking <sup>interest</sup> <sup>evolution,”</sup> <sup>in</sup> Proceedings of the AAAI Conference on Artifcial <sub>Intelligence</sub>, vol. 34, no. 04, 2020, pp. 5726–5733.

[33] Z. Xiao, L. Yang, W. Jiang, Y. Wei, Y. Hu, and H. Wang, “Deep multiinterest network for click-through rate prediction,” in <sub>Proceedings</sub> <sub>of</sub> the 29th ACM International Conference on Information & Knowledge <sub>Management</sub>, 2020, pp. 2265–2268.

[34] X. Li, C. Wang, B. Tong, J. Tan, X. Zeng, and T. Zhuang, “Deep time-aware item evolution network for click-through rate prediction,” in <sub>Proceedings</sub> of the 29th ACM International Conference on Information & Knowledge <sub>Management</sub>, 2020, pp. 785–794.

[35] X. Liu, B. Twardowski, and T. K. Wijaya, “Online meta-learning for model update aggregation in federated learning for click-through rate prediction,” 2022. [Online]. Available: https://arxiv.org/abs/2209.00629

[36] W. Ouyang, X. Zhang, S. Ren, L. Li, K. Zhang, J. Luo, Z. Liu, and Y. Du, “Learning graph meta embeddings for cold-start ads in <sup>click-through</sup> <sup>rate</sup> <sup>prediction,”</sup> <sup>in</sup> Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information <sub>Retrieval</sub>, ser. SIGIR ’21. ACM, Jul. 2021. [Online]. Available: http://dx.doi.org/10.1145/3404835.3462879

[37] H. Wang, Y. Du, C. Jin, Y. Li, Y. Wang, T. Sun, P. Qin, and C. Fan, <sub>GACE:</sub> Learning Graph-Based Cross-Page Ads Embedding for Click-Through <sub>Rate</sub> <sub>Prediction</sub>. Springer Nature Singapore, Nov. 2023, pp. 429–443.

[38] Y. Chen, Z. Wen, J. Chen, and J. Huang, “Enhancing the performance of bandit-based hyperparameter optimization,” in <sub>2024</sub> <sub>IEEE</sub> <sub>40th</sub> <sub>Interna-</sub> tional Conference on Data Engineering (ICDE)<sup>,</sup> <sup>2024,</sup> <sup>pp.</sup> <sup>967–980.</sup>

[39] T. Mu, H. Wang, H. Tang, and X. Shao, “Shrinkhpo: Towards explainable parallel hyperparameter optimization,” in <sub>2024</sub> <sub>IEEE</sub> <sub>40th</sub> <sub>International</sub> Conference on Data Engineering (ICDE)<sup>,</sup> <sup>2024,</sup> <sup>pp.</sup> <sup>4897–4910.</sup>

[40] T. Lazebnik, A. Somech, and A. I. Weinberg, “Substrat: A subsetbased optimization strategy for faster automl,” <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>VLDB</sub> <sub>Endowment</sub>, vol. 16, no. 4, pp. 772–780, 2022.

[41] F. Zogaj, J. P. Cambronero, M. C. Rinard, and J. Cito, “Doing more with less: characterizing dataset downsampling for automl,” <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>VLDB</sub> <sub>Endowment</sub>, vol. 14, no. 11, pp. 2059–2072, 2021.

[42] J. Klicpera, A. Bojchevski, and S. G ¨unnemann, “Predict then propagate: Graph neural networks meet personalized pagerank,” in <sub>ICLR</sub>, 2019.

[43] O. Chapelle, E. Manavoglu, and R. Rosales, “Simple and scalable response prediction for display advertising,” <sub>ACM</sub> <sub>Trans.</sub> <sub>Intell.</sub> <sub>Syst.</sub> <sub>Technol.</sub>, vol. 5, no. 4, pp. 61:1–61:34, 2014.

[44] H. Li, Y. Zhang, Y. Zhang, H. Li, and L. Sang, “Dcnv3: Towards next generation deep cross network for ctr prediction,” <sub>arXiv</sub> <sub>preprint</sub> arXiv:2407.13349<sup>,</sup> <sup>2024.</sup>

[45] B. Chen, Y. Wang, Z. Liu, R. Tang, W. Guo, H. Zheng, W. Yao, M. Zhang, and X. He, “Enhancing explicit and implicit feature interactions via information sharing for parallel deep ctr models,” in <sub>Proceedings</sub> <sub>of</sub> the 30th ACM international conference on information & knowledge <sub>management</sub>, 2021, pp. 3757–3766.

[46] F. Wang, Y. Wang, D. Li, H. Gu, T. Lu, P. Zhang, and N. Gu, “Cl4ctr: A contrastive learning framework for ctr prediction,” in <sub>Proceedings</sub> <sub>of</sub> the Sixteenth ACM International Conference on Web Search and Data <sub>Mining</sub>, 2023, pp. 805–813.

[47] J. Zhu, J. Liu, S. Yang, Q. Zhang, and X. He, “Open benchmarking for click-through rate prediction,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>30th</sub> <sub>ACM</sub> international conference on information & knowledge management<sup>,</sup> 2021, pp. 2759–2769.

[48] J. Zhu, J. Liu, W. Li, J. Lai, X. He, L. Chen, and Z. Zheng, “Ensembled ctr prediction via knowledge distillation,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>29th</sub> <sub>ACM</sub> International Conference on Information & Knowledge Management<sup>,</sup> 2020, pp. 2941–2958.

[49] X. Ling, W. Deng, C. Gu, H. Zhou, C. Li, and F. Sun, “Model ensemble for click prediction in bing search ads,” in <sub>Proceedings</sub> <sub>of</sub> <sub>the</sub> <sub>26th</sub> international conference on world wide web companion<sup>,</sup> <sup>2017,</sup> <sup>pp.</sup> <sup>689–</sup> 698.

[50] Q. Chen, C. Pei, S. Lv, C. Li, J. Ge, and W. Ou, “End-to-end user behavior retrieval in click-through rateprediction model,” <sub>arXiv</sub> <sub>preprint</sub> arXiv:2108.04468<sup>,</sup> <sup>2021.</sup>

[51] F. Hutter, H. H. Hoos, and K. Leyton-Brown, “Sequential modelbased optimization for general algorithm confguration,” in <sub>Learning</sub> <sub>and</sub> <sub>Intelligent</sub> <sub>Optimization</sub>, C. A. C. Coello, Ed. Berlin, Heidelberg: Springer Berlin Heidelberg, 2011, pp. 507–523.

[52] J. Bergstra, D. Yamins, and D. Cox, “Hyperopt: A python library for optimizing the hyperparameters of machine learning algorithms,” <sub>Python</sub> for Scientifc Computing Conference<sup>,</sup> <sup>pp.</sup> <sup>1–7,</sup> <sup>01</sup> <sup>2013.</sup>