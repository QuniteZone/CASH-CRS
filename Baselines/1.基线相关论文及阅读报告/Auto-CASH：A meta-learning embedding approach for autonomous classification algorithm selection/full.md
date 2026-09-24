# Auto-CASH: A meta-learning embedding approach for autonomous classification algorithm selection

![](images/1873b34d039c647432f7eaa0c019f761aa4eb0734c1ecfc6c882d282df257288.jpg)

Tianyu Mu <sup>a,</sup>⇑<sup>,1</sup>, Hongzhi Wang <sup>a,b,</sup>⇑, Chunnan Wang <sup>a</sup>, Zheng Liang <sup>a</sup>, Xinyue Shao <sup>a</sup>

<sup>a</sup> Harbin Institute of Technology, No. 92, West Dazhi Street, Harbin, China

<sup>b</sup> Peng Cheng Laboratory(PCL), No. 2, Xingke 1st Street, Nanshan, Shenzhen, China

## a r t i c l e i n f o

Article history: Received 14 July 2021 Received in revised form 26 December 2021 Accepted 19 January 2022 Available online 24 January 2022

Keywords: Classification Autonomous algorithm selection Hyperparameter optimization Deep Q-Network Meta-learning AutoML

## a b s t r a c t

With years of development, machine learning algorithms have excellent performance in some tasks of data analysis and data mining. To apply machine learning to new tasks, suitable algorithm and hyperparameters selection techniques, which is known as Combined Algorithm Selection and Hyperparameter optimization problem, are in demand. In the field of data analysis, how to automate the algorithm selection process has become a hot research topic in recent years. Most of the existing approaches are developed under the background of Automated Machine Learning with high time or space complexity. To alleviate the issue, an approach extracts and learns from prior experience based on metalearning theory named Auto-CASH is proposed in this paper. One of the major drawbacks of existing meta-learning methods is that they rely too much on human expertise to extract and filter knowledge that guides subsequent training. Auto-CASH can automatically select features of tasks by introducing a reinforcement learning strategy. Thus Auto-CASH becomes less dependent on human expertise. Besides, two pruning strategies when processing Hyperparameter Optimization to improve efficiency are firstly proposed. Extensive experiments on classification tasks are conducted and results demonstrate that Auto-CASH outperforms state-of-the-art CASH approaches and popular AutoML systems with less time cost.

 2022 Elsevier Inc. All rights reserved.

## 1. Introduction

Machine learning (ML) approaches have been used widely. Many algorithms (or models) [1] have been developed for specific problems [2]. However, for different datasets, the performance of these algorithms varies considerably. One learning algorithm cannot outperform another one in all aspects and problems [3]. Therefore, it is necessary to choose the most suitable algorithm and hyperparameters for a specific task. Such job is usually accomplished by domain experts according to their experiences and a series of experiments. While each algorithm has a complex hyperparameter configuration space. Even for an expert with adequate domain knowledge, it is hard to make an ideal selection among various algorithms and their complex hyperparameter space. Nonetheless, the suitable solution for the particular task instance is still desperately needed in practice. In the face of such situation, Thornton et al. presented the Combined Algorithm Selection and Hyperparameter optimization problem(CASH) [4], aiming at selecting a suitable algorithm and configuring its hyperparameters for specific scenarios automatically.

Despite several works have already shown similar ideas [5], Thornton et al. first gave the formulaic definition of the CASH problem and introduced the model they proposed - Auto-WEKA [4]. It uses a hyperparameter to represent candidate algo rithms, thereby converting the CASH problem into a hyperparameter optimization problem (HPO). However, Auto-WEKA will iterate online round by round to find the best solution, thus suffering from high time and space cost. One of the current phenomena is that many research papers related to ML have been proposed with extensive experiments, which detailed analyze the performance of many related algorithms with certain hyperparameter settings on different tasks. Such reported experimental results are pretty valuable to guide effective algorithm selection and reduce the search space. Thus, an approach adopt these experience to deal with the CASH problem are proposed and named Auto-Model [6]. Different from Auto-WEKA, Auto-Model extracts experimental results from previously published ML papers to create a knowledge base, making the selection of algorithms more intelligent and automated. The knowledge base can be updated with continuous training. A steady flow of training data will enhance the knowledge base gradually replacing the experience of experts. To the best of our knowledge, Auto-Model is the state-of-the-art CASH solver and performs better than Auto-WEKA on classification problems. Nevertheless, the quality of used paper will affect the effectiveness of the entire model, too much manual work is needed for evaluating each paper’s contribution to the knowledge base. Two main shortcomings are still need to be addressed. a) The use of experience is still insufficient. In addition to using experience for training acceleration and assisting in algorithm selection, we should dig deeper into the information hidden inside the experience and find a suitable way to express the experience in order to fully demonstrate its value. b) Auto-Model extracts features of each task manually, which is a very inefficient and poorly interpretable choice. Although continuous experiments and attempts have been made to select the best set of feature com binations in the experimental results, final result may still fall into the local optimal solution.

How to reduce manual intervention in ML applying has gradually become a hot research topic [7]. The term Automated Machine Learning (AutoML) usually describes techniques (or systems) which can automate the ML pipeline. Although AutoML methods such as Auto-sklearn [8] can solve the CASH problem, they need to evaluate the candidate algorithms on data through a continuous exploration–exploitation trade off, which requires a large calculation and time consumption, and may lead to a local optimal solution. Another effective approach to address the CASH problem is meta-learning [9]. With training on the meta-data extracted from prior experience, the meta-learner is capable of recommending an optimal algorithm for new tasks [10]. The process of using experience to train the meta-learner is a deeper mining and application of experience, which also solves the first defect of Auto-Model we proposed in the previous paragraph. However, existing meta-learning-based methods cannot automatically determine the extracted meta-data, which still relies on human expertise. While existing solutions are effective for some scenarios, two major challenges remain unresolved. On the one hand, the whole workflow needs to be more automated. An effective strategy should automatically choose the meta-features <sup>2</sup>used. Selection of meta-features is a crucial step in meta-learning, while current approaches almost rely on human expertise. On the other hand, CASH has buckets effect. Although existing Hyperparameter Optimization (HPO) approaches such as Bayesian Optimization can achieve optimal performance [11], the high computation cost and massive computing requirements prevent them applying on the real CASH scenarios with complex search space.

Above all, existing work in AutoML cannot tackle those challenges well, which makes them inefficient in practice. The most effective way to improve efficiency is utilizing prior experience to train the model. Thus, we propose Auto-CASH, an approach based on meta-learning. The main research topic of our work is automatic model selection and hyperparameter optimization in the field of AutoML, mainly using meta-learning to guide algorithm selection and reinforcement neural networks to achieve automatic feature extraction and selection. Our approach focuses on the following 3 objectives

a. Utilization of experiences. For the first challenge (also the second defect of Auto-Model), Auto-CASH represents the task as a feature vector and model the algorithm selection experience as the mapping from analysis task to its optimal process algorithm. A meta-learner is trained with the knowledge to identify high-performing algorithms for solving new tasks. By sufficiently utilizing the extracted prior experience, our approach is lightweight and efficient in practice. Auto-CASH utilizes Deep Q-Network (DQN)[12], a reinforcement learning approach, to automatically select meta-features. Compared to previous work, including Auto-Model, Auto-CASH utilizes a smaller number of meta-features, yet achieves better results. Then it leverages the meta-data of raw training datasets using the meta-feature to train a meta-learner. Since Random Forest (RF) is sensitive to the complex relationship among meta-features, it is used for the meta-learner. With RF, Auto-CASH achieves good performance and an acceptable time cost in algorithm selection. The advantages of DQN and RF and why they are better suited to our approach are as follows.

Advantages of Deep Q-Network. In Auto-CASH, the selection of meta-feature is transformed into a continuous action decision problem, which can be solved by Reinforcement Learning (RL) approaches. To the best of our knowledge, this is the first time that a reinforced policy is used to simulate a human expert using learned empirical knowledge to perform automatic feature selection. An RL approach includes two entities: the agent and the environment. The interactions between the two entities are as follows. Under the state $s _ { t } ,$ the agent takes an action $a _ { t }$ and get a corresponding reward $r _ { t }$ from the environment, and then the agent enters next state $s _ { t + 1 }$ . The action decision process will be repeated until the agent meets termination conditions.

Continuous action decision problems have the following characteristics.

For various actions, the corresponding rewards are usually different.

The reward for an action is delayed.

<sup>-</sup> The value of the reward for an action is influenced by the current state.

The feature selection problem is also a sequential decision problem, where the importance of each feature becomes different with the combination of features that have been selected. Whether a feature is selected or not also plays a significant role in the selection of other features. Q-learning [13] is a classical value-based RL algorithm to solve the continuous action decision problems. Let $Q ( s _ { t } , a _ { t } )$ value represent the reward of action $a _ { t }$ in state $s _ { t } .$ . The main idea of Q-learning is to fill in the Q-table with $Q ( s _ { t } \in$ allStates; $\mathbf { \delta } a _ { t } \in a l l A c t i o n s )$ value by iterative training. At the beginning of the training phase, i.e. exploring <sup>ð 2 2 Þ</sup>the environment, the Q-table is filled up with the same random initial value. As the agent explores the environment continuously, the Q-table will be updated using Eq. (1).

$$
Q (s, a) \leftarrow Q (s, a) + \alpha [ r + \gamma m a x _ {a ^ {\prime}} Q (s ^ {\prime}, a ^ {\prime}) - Q (s, a) ]\tag{1}
$$

For large enough states, it is clear that Q-table can no longer cope with such a situation, because it will lead to memory explosion and extreme consumption of hardware resources. Deep Q-Network (DQN)[12] is proposed, which uses neural network (NN) to analyze the reward of each action under a specific state. The input of DQN is current state, and the output is the estimated reward for each action under this state. The agent then randomly chooses actions with a probability of $\varepsilon ( 0 < \varepsilon < 1 )$ <sub>and chooses actions with a probability of 1</sub> e <sub>that can bring the maximal reward. It is called</sub> e <sub>greedy explo-</sub> <sup>ð Þ  </sup>ration strategy, which can balance the exploration and the exploitation. In the beginning, the system will maximize the <sub>exploration space completely randomly. As training continues,</sub> e <sub>will gradually decrease from 1 to 0. Finally it will be fixed</sub> to a stable exploration rate. In the training phase, DQN uses the strategy shown in Equation (1) to update the parameter values of NN. Under the state s, the agent selects action a which can obtain a maximum cumulative reward r according to NN, and then enters state $s \prime .$ <sub>The parameters should be updated right now.</sub> c<sub>;</sub> a <sub>denote the discount factor and learning rate,</sub> respectively. The difference between the true Q-value and the estimated Q-value is $\alpha [ R ( s , a ) + \gamma m a x _ { a ^ { \prime } } Q ( s ^ { \prime } , a ^ { \prime } ) - Q ( s , a ) ] [ 1 4 ]$ <sub>The value of</sub> a <sub>determines the speed of learning new information, and the value of</sub> $\dot { \gamma }$ <sup>½ ð Þ þ ð Þ  ð Þ</sup>means the importance of future rewards.

DQN has two mechanisms to make it act more like a human being: 1) Experience Replay. Each time the DQN is updated, we can randomly extract some previous experiences stored in the experience base to learn. Randomly extracting disrupts the correlation between experiences and makes update process more efficient. 2) Fixed Q-target. We use two NNs with the same structure but different parameters to predict the estimated and target Q-value, respectively. NN for the estimated Q-value has the latest parameter values, while for target Q-value, it has previous parameters. With these two mechanisms, DQN becomes more intelligent and makes the application of its selected features better.

Advantages of Random Forest for algorithm selection. Random Forest is chosen as the meta-learner to rank the algorithms and select the one that best fits the input task for two reasons. First, this model has high predictive ability for classification tasks and do not require many computational resources and complex hyperparameter tuning processes [15]. Second, Random Forest is sensitive to the internal influences among the complex meta-features selected by DQN when training.

b. Efficiency of Hyperparameter Optimization. Hyperparameter Optimization (HPO) algorithm aims to search optima hyperparameter configurations that can maximize the performance of the algorithm selected by the meta-learner. Some hyperparameters with a wide range of values make the HpO space very complicated, Considering the variation and evolution mechanisms of Genetic Algorithm (GA) can approximate optimal solution with time constraints [16]. So, for the second challenge, a new HPO approach is designed based on it. Two mechanisms are used to ensure fast convergence of the GA in order to improve the efficiency of HPO process. a) Potential Priority. Before tuning, Auto-CASH measures the impact of each hyperparameter on performance improvement and then prune based on it. This allows prioritizing the limited time and computational resources for optimizing high-potential hyperparameters to obtain the highest performance improvement. b) Fastforward Initialization. The Hyperparameter configuration of each algorithm in the experience base extracted from the papers is used as the initialization population of the GA instead of the random initialization population. The biggest advantage of this is to use prior experience to fast-forward the genetic process from the initial to the intermediate generations as a way to increase the convergence speed. Experimental results demonstrate that our approach can save a quarter of the time compared with existing work, which improves the efficiency significantly

c. Automation of the entire approach. Auto-CASH employs a reinforcement policy and trains a network that automatically selects the task features to be extracted and transforms them into meta-data, which not only reduces human intervention but also takes into account the complex correlations among features. To the best of our knowledge, this is the first time that a reinforcement learning strategy is used for automatic feature engineering. In this way, feature selection, which used to rely heavily on expert experience, is turned into a task that automatically extracts features based on the user’s input dataset. Fig. 1 is the brief flow chart of Auto-CASH. When users invoke our algorithm, they can only provide the data of tasks and candidate algorithms. Our approach automatically selects the best algorithm for the uploaded task in turn, and performs hyperparameter optimization to provide the user with a configured model.

![](images/ac325cbe651e591f53cc2f2981aa683bd3b9336e80256782e2addf60dd824015.jpg)  
Fig. 1. Brief workflow of Auto-CASH.

Next is the introduction of the potential application scenarios for Auto-CASH. Firstly, the most possible scenario is for a user with little or no experience in classification algorithms who wants to quickly choose a better algorithm for his task, and Auto-CASH can eliminate some of his learning time for this expertise. Secondly, if a team or a user does not have enough time or human effort to make an algorithm selection, they can use our approach to save time. Thirdly, if the number of algorithms to be selected is too large, Auto-CASH can be applied for initial screening of algorithms to select a small range of high performance algorithms to ease the burden of subsequent algorithm selection.

The major contributions of this paper are summarized as follows:

1. A novel approach to solve Combined Algorithm Selection and Hyperparameter Selection problem. Auto-CASH, a meta-learning based approach for the Combined Algorithm Selection and Hyperparameter optimization (CASH) problem, is proposed. It represents the task as a feature vector and model the algorithm selection experience as the mapping from analysis task to its optimal process algorithm. A meta-learner is trained with the knowledge to identify high-performing algorithms for solving new tasks. By sufficiently utilizing the extracted prior experience, our approach automatically selects the optimal algorithm for a new task, while being very efficient and lightweight in practice. Then a genetic search with our two prune strategies is applied for configuring the hyperparameters for selected algorithm before.

2. A new algorithm for automatic feature selection. Meta-data plays a crucial role in the field of meta-learning, and the selection and processing of meta-data has a great impact on the final results. In practice, automatically selection of metafeatures can lead to efficient and intelligent methods. Auto-CASH employs a reinforced policy and trains a network that automatically selects the task features to be extracted and transforms them into meta-data, which not only reduces human intervention but also takes into account the complex correlations among features. To the best of our knowledge, this is the first study that combines reinforcement learning policy and meta-learning to solve CASH.

3. Improve the efficiency of Combined Algorithm Selection and Hyperparameter Selection problem solving from multiple perspectives. First, workflow in Auto-CASH reduces the search space, which is the most critical part of the efficiency improvement. Suppose that there are m algorithms to be selected, and each algorithm has n hyperparameters with p values. Existing work have a m n p search space while it is reduced to m n p in ours. Accordingly, the complexity of the <sup>  þ </sup>approach is reduced from O m n p to O m n p . Second, the HPO process is the most time consuming process, we <sup>ð   Þ ð þ  Þ</sup>propose two empirical-based optimization strategies, i.e. Potential Priority and Fast-forward Initialization, to improve the optimization efficiency of the genetic algorithm and the overall efficiency of solving CASH. We believe that limited time should be prioritized to tune parameters with higher potential. Before tuning, we measure the impact of each hyperparameter on performance improvement and then prune the hyperparameter search space based on it. Then we perform genetic search with the hyperparameter configuration of the historical experience closest to the new task. With these two strategies, the complexity of our approach is reduced from $O ( m + n \cdot p )$ to $O ( m + n ^ { \prime } \cdot p ^ { \prime } )$ , where $n ^ { \prime } < n , p ^ { \prime } < p .$

<sup>ð þ  Þ ð þ  Þ</sup>4. Performance validation. Extensive experiments are conducted on classification tasks, and the results show that our method outperforms existing AutoML approaches with the efficiency significantly improved.

The structure of this paper is as follows. Section 2 analyzes related work and introduces concepts about HPO. Section 3 describes the workflow and some implementations of our model. Section 4 introduces the methodology for automatically meta-feature selection. We evaluates the performance of Auto-CASH and compares it with early work in Section 5. Finally, we draw a conclusion and give our future research directions in Section 6.

## 2. Related work

In this section, we will introduce the latest studies on automatic algorithm selection and hyperparameter optimization, respectively.

## 2.1. Automatic algorithm selection

There has been an increasing trend to apply AutoML approaches [2] to automate algorithm selection [15]. Existing approaches are typically based on Bayesian Optimization [11], tree-based classifier [17], Deep RL [18], and Genetic Algorithm [19]. Based on the Bayesian Optimization framework SMAC, Auto-WEKA [4] is one of the first approaches to automated CASH, which converts the CASH problem into an HPO problem. However, Auto-WEKA simultaneously optimizes hyperparameters for 40 ML algorithm models, suffering from high time and space cost. It is inefficient to choose only one algorithm as the optimal one in the end, although it takes a long time for all these algorithms to be tuned. In the search and verification process, although some algorithms have similar performance to the optimal algorithm, only the algorithm with the best performance is selected in Auto-WEKA, which leads to a waste of a valuable part of the verification process. To avoid this sit uation, Auto-sklearn [8] combines some algorithms with similar performance into an optimal model by assigning weights to them. Auto-sklearn is based on the implementation of scikit-learn library, so the algorithm list is not as abundant as Auto-WEKA, but the combination of models with different weights makes a variety of model combinations to be chosen in the end. Auto-sklearn tries to draw on some existing validation results, and similar ideas are worthy of more widespread application. Auto-Model [6] leverages experimental results of published ML papers to create a knowledge base, for priority relationship among candidate algorithms. It is not an ideally automated framework, since heavy human labor is required to rate these papers. Previous work has conducted in-depth research on how to extract experience manually, but neglected how to automatically convert experience into data that can be used for training. Our approach solves this defect through the meta-data.

There is also a category of approaches based on meta-learning that considers the role of experience and meta-features to guide the task in the present moment. Existing meta-learning based studies for automatic algorithm selection more concentrate on expressing relationships between algorithm performance and tasks characteristics [20]. Therefore, a great number of meta-features have been employed by existing works, which can be divided into three categories:

1. Statistical information meta-feature is the most intuitive way to describe datasets. These meta-features involves the num: ber of records, mean, variance, entropy, etc. All of them have formulae and proven theoretical implications. They are Efficient, easy to calculate and intuitive, which are the biggest advantages.

2. Hyperparameter setting meta-feature is used to represent characteristics of the model applied to datasets. For example, the number of max depth of random forest, the learning rate, etc.

3. Evaluation meta-feature is based on estimated performance of a model on the test datasets, e.g. time, accuracy, AUC, etc. They are usually more expensive to acquire, since some complex models cannot be easily evaluated.

AutoGRD [17] is very innovative in proposing a new meta-feature, which extracts graphical meta-features from a graphbased representation for dataset. However, graph-based representation of the relationships between tasks (datasets) is not straightforward, and the measures are difficult to define. Auto-Di [21] combines dataset-based and embedding-based metafeatures to train a meta-learner. After training, it can estimate and rank a list of algorithms on specific datasets. These works contributing to meta-feature extraction and generation have led to a wider range of meta-feature selection as well.

Automatic algorithm selection also plays an important role in the database field, and in the last two years some methods have emerged to optimize and build intelligent databases. Oracle first proposed a complete CASH system and brought it online named Oracle AutoML [22], adding it to their paid database system application. In their approach they use paralle processing to evaluate different algorithms and hyperparameters optimization for the task, and update the algorithms and hyperparameters configuration through communication among pipelines. Such an approach is not complicated, but we believe that it requires Oracle’s powerful servers and mature parallel technology and environment to be stable and efficient, and it is expensive to use. AutoSmart [23] is the first automated process in the database field, including data processing, model selection, table merge and other operations. This is also the latest result in the field up to the time of writing this paper. However, we believe that there is still room for optimization by combining experience to accelerate.

## 2.2. Hyperparameter optimization techniques

The problem of HPO has a long history, dating back to almost last century [24]. This problem aims at optimizing some specific parameters related to the model in order to improve performance of the model and reproducibility of the work In this section, we will give definition of HPO problem and introduce some existing studies, respectively.

Let and denote a learning algorithm with n hyperparameters $\lambda _ { 1 } , \lambda _ { 2 } , \ldots \lambda _ { n }$ and a dataset, respectively. The domain of $\lambda _ { i }$ <sup>A D</sup>is denoted by $\Lambda _ { i } .$ So the overall hyperparameter space K is a subset of Cartesian product of these domains: $\Lambda \subseteq \Lambda _ { 1 } \times \Lambda _ { 2 } \times \ldots \Lambda _ { n }$ , Given a score function $\mathcal { F } ( A , \mathcal { D } )$ , the HPO problem can be written as Eq. (2), where $\mathcal { A } _ { \lambda }$ means algorithm <sup> </sup>with a hyperparameter configuration $\lambda \left( \lambda \in \Lambda \right)$ .

$$
\lambda^ {*} = \arg \max _ {\lambda \in \Lambda} \mathcal {F} (\mathcal {A} _ {\lambda}, \mathcal {D})\tag{2}
$$

Some approaches are proposed, including Grid Search [25], Random Search [26], Hyperband[27], Bayesian Optimization [28], and Genetic Algorithm[29].

Grid Search is the most basic HPO approach. Users define a finite set of values for each hyperparameter, then grid search can evaluate the Cartesian product of these sets. Obviously, this approach is strongly influenced by dimensions of the hyperparameters, and the search space is geometrically expanded for each additional hyperparameter. So an intuitive improvement is applying random combinations of hyperparameters to replace the Cartesian product, which is named Random Search. But this method is not stable, because no one can guarantee a random result.

Therefore, some methods that can predict the performance in the search process are proposed. Learning curve-based HPO approach more focus on the predictive termination, where a continuous learning curve is used to represent the performance trend during optimization, and the HPO process stops if the configuration is predicted to not reach the expected value. Usually a search result is evaluated using the weight values of multiple metrics to make a comprehensive evaluation. Freeze– thaw Bayesian optimization [30] is a typical representative of this type of approach. While it is limited by no sharing infor mation among evaluated configurations and the new one, in other words no leveraging of assessment experience.

A more intuitive and theoretically based HPO method based on Bayesian theory was proposed, which computes and explores the hyperparameter distribution of possible higher performance gains through Bayesian distribution. Bayesian Optimization (BO)[31] is a black-box global optimization approach that almost has the best performance among the above-mentioned HPO approaches. It uses a surrogate model to fit the target function, then predict the distribution of the surrogate model based on Bayesian theory iterative. However, it is time-consuming to explore the surrogate model using Bayesian theory and historical data. When encountering a model with high complexity, although BO can provide the optimal HPO results, the execution time is hardly unacceptable. Kirthevasan et al. [32] optimizes these shortcomings, while it has little effect on data sets with large amounts of data.

Genetic Algorithm (GA)[19] adopts an evolutionary optimization method to accelerate convergence. It is a stochastic global search and optimization method developed by imitating the biological evolution mechanism of nature. GA works by encoding hyperparameters configuration and random initializing population, then iteratively produces the next generation through selection, crossover and mutation steps. The iteration stops when one of the stopping criteria is met, and finally the optimal individual (i.e., configuration) is treated as the solution for HPO problem. GA sometimes has difficulty in controlling the convergence rate, resulting in easy to fall into local optimal solutions or take a long search time. Sherpa [33] is the latest HPO toolkit so far, it implements the HPO algorithms mentioned above, but the improvement effect for them is not good enough. While in this paper we propose two mechanisms based on experience to resolve this issue.

Literature Summary. The existing work in the area of algorithm selection has the following drawbacks.

1) The algorithm has a long running time and low efficiency due to the large search space. The running time is mainly limited by the search space, so here we analyze the space complexity of feasible solutions. Suppose that there are m algorithms to be selected, and each algorithm has n hyperparameters with p values. Apparently the search space of Auto-WEKA is m n p. Auto-sklearn takes a smart approach to reduce the complexity of the search by reducing the number <sup> </sup>of candidate algorithms, but the complexity is difficult to evaluate because of the need to constantly measure the combination of weight coefficients. However. from the actual use of the results. the complexity is not reduced.

2) The use of existing approaches requires more human expertise in the process. For example, Auto-Model uses papers to build a knowledge base, but the papers used need to be continuously updated to ensure the excellent performance of the knowledge base, and how to measure the papers used to build the knowledge base is extremely demanding human expertise, which is difficult to decide even for some researchers.

3) The collection and use of historical experience is neglected. Work in the field of HPO also faces the problem of longer running times due to the more complex search space. Since most HPO algorithms are randomized and cannot analyze the time complexity, it is difficult to analyze and optimize them from the perspective of computational complexity. Our work investigates and optimizes the above defects, and the details are shown in Section 3 and 4.

## 3. Approach overview

In this section, a formulaic definition of the problem in this study and introduction of the workflow in Auto-CASH are described. Then the criterion used in Auto-CASH and its advantage are discussed. In the end, the implementations of algorithm selection and GA-based HPO are shown.

## 3.1. Problem definition

Definition 1 (Combined Algorithm Selection and Hyperparameter Optimization problem) Given a new task $T _ { n e w } ,$ our goal is to find an algorithm with a tuned hyperparameter configuration that can have maximal performance. It can be expressed as Eq. 3, where the $\mathcal { V } ( \mathcal { L } , \mathcal { A } _ { \lambda } , T _ { o l d } , T _ { n e w } )$ measures the performance of a model generated by algorithm with hyperparameters <sup>k</sup> <sup>VðL A Þ</sup>leveraging experience observed from previous tasks $T _ { o l d }$ and evaluated on $T _ { n e w } .$ <sup>A</sup>. In the real world, we can only have finite tasks $( T _ { o l d } , T _ { n e w } ) \sim T$ for experience extracting and training, thus we need try to approximate the expectation.

$$
(\mathcal {A}, \lambda) ^ {*} = \arg \max _ {\lambda \in \Lambda} \mathbb {E} _ {(T _ {o l d}, T _ {n e w}) \sim \mathcal {T}} \mathcal {V} (\mathcal {L}, \mathcal {A} _ {\lambda}, T _ {o l d}, T _ {n e w})\tag{3}
$$

## 3.2. Workflow

As described by [17], current CASH approaches mostly suffer from high time cost [34]. On the one hand, they merge the hyperparameter space for all candidate algorithms and optimize them simultaneously, which is a high dimensional search space. The complex space also makes the method easy to fall into a locally optimal solution if there is no enough time. On the other hand, the optimization strategy is based on Bayesian Optimization [8], a method that has been illustrated to be less efficient in high dimensional space [35].

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1: Auto-CASH approach.

Input: The training datasets  $D_{train}$ ; The candidate algorithm set Alg; The datasets needs for autonomous algorithm selection and HPO D;

Output: An optimal algorithm alg and its hyperparameter setting  $\lambda_{alg}$ ;

1: for allD ∈  $D_{train}$  do

2:  $A^{*} = \arg\max_{A \in alg} F_{score}(A, D)$ 

3: Experience base ← ( $A^{*}, D$ )

4: end for

5: Select  $M_{list}$  according to  $D_{train}$  ▷ Refer to Algorithm 2

6: for allE ∈ Experience do

7:  $E + M_{list} \rightarrow meta-vector V_{E}$ 

8:  $V_{all} \leftarrow V_{all} \cup V_{E}$ 

9: end for ▷ Leverage selected meta-features to convert experience to meta-data.

10: Initialize a Random Forest rf ▷ Meta-learner

11: rf.fit( $V_{all}$ )

12: alg ← rf.predict( $T_{New}$ ) ▷ The trained meta-learner is used to automatic algorithm selection

13: for allλ ∈ Λ of alg do ▷ Potential Priority

14:  $\Lambda^{*} \leftarrow Top-K potential λ$ 

15: end for

16: Initialize  $\Lambda^{*}$  with Experience base ▷ Fast-forward Initialization

17:  $\lambda_{alg} \leftarrow GeneticSearch(alg, \Lambda^{*})$  ▷ Refer to Section 3.5

18: return alg,  $\lambda_{alg}$ ;
</div>

In order to improve the efficiency of CASH, an increasingly popular trend is to select algorithms first, and then optimize hyperparameters [34]. Table 1 shows experimental results for Auto-WEKA and Auto-Model on 3 datasets. We use Auto-WEKA and Auto-Model to perform algorithm selection for the datasets in the table, output the currently selected algorithms at different time points, and finally summarize them into a table. The experimental results are very informative, and the final algorithm is fixed in almost 2 min, which means most time is used for HPO. If the two steps discussed above can be optimized separately, the time cost will be reduced apparently. Therefore, we determine to accelerate algorithm selection based on meta-learning. Then HPO technique is used to optimize selected algorithm performance. There are two main advantages: (a) The search space is reduced significantly. Suppose there are m algorithms to be selected, and each algorithm has n hyperparameters with p values. Auto-WEKA has a m n p search space while it is m n p in Auto-CASH. (b) The algorithm selected by the meta-learner making full use of knowledge can improve the lower limit of the result performance

The workflow and pseudo code of Auto-CASH is shown in Fig. 2 and Algorithm1, respectively. The whole workflow is divided into two phases, the experience extraction and offline working phase. The trained meta-learner can handle new tasks, and our HPO approach makes sure maximize the speed of genetic search convergence. Specifically, firstly in the experience base building phase, Auto-CASH extracts the experiences from previous tasks and training the meta-learner for the next step. Then the RF trained with previous experience selects an optimal algorithm for new tasks. At last, HPO is executed to search the optimal hyperparameter configuration for the algorithm selected before.

Analysis of Algorithm1 line by line are as follows. First of all, from Line 1 to 4 Auto-CASH chooses the optimal algorithm with our new metric criterion shown in Section 3.3. In the next phase, we employ DQN to automatically determine the metafeatures for representing datasets, as shown in Line 5. Then the experience we observed are converted to the meta-data, as shown from Line 6 to 9. A random forest model are initialized as the surrogate model of a meta-learner, which will fit and train on the meta-data. Given a meta-feature vector of a new task, the trained meta-learner can predict the label for it, as described in Line 12 and Section 3.4. At last, in Line 17, we apply GA-based approach described in Section 3.5 to search for the optimal hyperparameter configuration.

## 3.3. Metric criterion

For classification algorithms, the most commonly used metric criterion is accuracy. However, accuracy is highly influenced by the test-train data set splitting. Thus, a more balanced metric criterion should be considered from multiple perspectives. AUC is the area under the ROC [36] curve, which represents the classifier’s ability to classify positive and negative examples [37]. The accuracy and AUC usually turn out to be conflicted on an unbalanced dataset. For example, in a cancer dataset, there may be only 1% of cancer records(negative cases). If all records are classified as positive cases, the accuracy value is 0:99, but the AUC value is only 0:5. Therefore, optimizing both accuracy and AUC can be treated as a multiobjective optimization problem. A classic multi-objective optimization method [38] is weighted sum, represented as $F _ { s c o r e } = w _ { 1 }$ accuracy w AUC in our problem. While these two are important indicators for evaluating a model from different perspectives, more complicated calculations are needed for computing reasonable weight coefficients. Therefore, we adopt a concise way to represent the score function of Auto-CASH, shown as Eq. (4).

Table 1  
Algorithms selected in different time limit. The final algorithm is fixed in a subset very early.

<table><tr><td>Dataset</td><td>Approach</td><td>1 min</td><td>2 min</td><td>4 min</td><td>8 min</td></tr><tr><td rowspan="2">Audiology</td><td>Auto-WEKA</td><td>LMT</td><td>KStar</td><td>KStar</td><td>KStar</td></tr><tr><td>Auto-Model</td><td>LMT</td><td>KStar</td><td>KStar</td><td>KStar</td></tr><tr><td rowspan="2">Mammo</td><td>Auto-WEKA</td><td>DecisionTable</td><td>RandomTree</td><td>RandomTree</td><td>RandomTree</td></tr><tr><td>Auto-Model</td><td>RandomTree</td><td>RandomForest</td><td>RandomTree</td><td>RandomForest</td></tr><tr><td rowspan="2">Balance-scale</td><td>Auto-WEKA</td><td>LMT</td><td>LWL</td><td>LWL</td><td>LWL</td></tr><tr><td>Auto-Model</td><td>LMT</td><td>LMT</td><td>LWL</td><td>LWL</td></tr></table>

![](images/c9166533ddc160ba13fdd95465583d7e39b92651487d53413846620d08643804.jpg)  
Fig. 2. The Auto-CASH workflow. With training based on the observed experience extracted from new tasks, our approach can work offline when it is trained comprehensively. Both in the training of the meta-learner and the initialization phase of the genetic search, we make full use of experience to improve efficiency.

$$
F _ {s c o r e} = a c c u r a c y \cdot A U C\tag{4}
$$

## 3.4. Automatic algorithm selection

Algorithm selection is based on the meta-learning theory [9], a subfield of AutoML, aims to learn from prior task experience to reduce computation for similar task [39]. It can be divided into 3 steps.

1. The first step is extracting the meta-features(such as, class entropy, variance) of training datasets. Different from classical meta-learning frameworks, our approach automatically determines the used meta-features through DQN (refer to Section 4). Each task $t _ { j } \in \mathcal { T }$ is described with a meta-feature vector $m ( t _ { j } ) = ( m _ { j , 1 } , . . . m _ { j , k } )$ of k meta-features. This can be used <sup>2 T ð Þ ¼ ð Þ</sup>to measure similarity, for instance, L1 distance among tasks. Thus information from the most similar tasks can be transferred to new task.

2. Then for each previous task, meta-feature vector and its optimal algorithm are collected as meta-data. Assume that there are totally n previous tasks and k selected meta-features. the finally meta-data is described as $\mathbb { E } _ { n \times ( k + 1 ) } .$ . The $k + 1 ^ { t h }$ variable <sup>ð þ Þ þ</sup>represents its optimal algorithm. Meta-data is regarded as the experience and the basis of meta-learner training.

3. Finally, the trained meta-learner will recommend an algorithm for a new task according to its extracted meta-feature vec tor. In this way, our work reduces human labor by extracting and applying the experience through meta-learning.

A RF model serves as the surrogate model of meta-learner, which is blessed with three advantages. (a) We use some complex meta-features to represent the datasets. RF is sensitive to the internal influences among these meta-features when training. (b) RF has a high prediction accuracy after a series of experiments [15]. (c) Training a RF needs less human labor than Auto-Model [6], which has to evaluate and extract rules in published papers. On this basis, the autonomous algorithm selection only cost a few seconds.

## 3.5. Hyperparameter optimization

Some hyperparameters with a wide range of values make the HPO space very complicated. Under this situation, Genetic Algorithm can obtain better results within a shorter time [16], so Genetic-Algorithm-based HPO is designed. However it still has some drawbacks that lead to less convergence in the case of very complex data sets. Auto-CASH employs two optimization strategies that can reduce search space of GA leveraging experience and some estimates

## 3.5.1. Potential priority

First, not all hyperparameters have the same influence on the final optimization results [26], so reducing the dimension of hyperparameters is the first step. Auto-CASH chooses the hyperparameters based on the performance improvement after tuning. According to the Occam’s razor principle, in order to reduce the complexity of algorithm, we only select the hyperparameters that will bring a relatively large effect improvement for tuning. This kind of pruning will minimize the feasible solution search space and make GA converge more efficiently

Let and $\mathcal { D } _ { \nu a l }$ denote a learning algorithm with n hyperparameters $\lambda _ { 1 } , \lambda _ { 2 } , \ldots \lambda _ { n }$ and validation dataset, respectively. Given a performance improvement function $I ( \mathcal { A } _ { \lambda _ { i } } , \mathcal { D } _ { \nu a l } )$ , the pruning can be formulated as Eq. 5. <sup>h</sup> is the threshold we set, which is 0.3 times the maximum of performance improvement. $\mathcal { A } _ { \lambda _ { i } }$ denotes algorithm with an optimized hyperparameter $\lambda _ { i } .$

$$
\begin{array}{l l} \lambda_ {l i s t} & = \{\lambda_ {i} | i \in [ 1, n ], I (\mathcal {A} _ {\lambda_ {i}}, \mathcal {D} _ {v a l}) > \theta \} \\ \theta & = 0. 3 \cdot \max _ {i \in [ 1, n ]} I (\mathcal {A} _ {\lambda_ {i}}, \mathcal {D} _ {v a l}) \end{array}\tag{5}
$$

## 3.5.2. Fast-forward initialization

After selecting more ‘‘crucial” hyperparameters, we want to reduce the search space even further. So it is natural to think of reducing the search range of each hyperparameter. In our experience base, we not only record the optimal algorithms for each dataset, but also the hyperparameter configurations of these algorithms. To obtain such optimal configuration, some analysis and discussion are given as follows.

Definition 2 (<sup>d</sup>-k-neighborhood): Given a Genetic Algorithm GA with hyperparameter space K, a ratio bound <sup>d</sup> and a given original hyperparameter $\lambda _ { 0 } , \ G A ^ { k } ( \lambda _ { 0 } )$ represents the random variable $\lambda \in \Lambda$ after k generations of GA. Thus, the <sup>d</sup>-kneighborhood of $\lambda _ { 0 }$ is defined as follows.

$$
N (\lambda_ {0}, \delta , k) = \{\lambda | P \{G A ^ {k} (\lambda_ {0}) = \lambda \} > \delta \}\tag{6}
$$

$N ( \lambda _ { T _ { n e w } } , k , \delta )$ is a neighborhood filled with values from where can we reach the optimal solution after k generations with possibility of <sup>d</sup>. Therefore, given two possiblity bound $\delta _ { 1 } \leqslant \delta _ { 2 }$ , and two numbers of generations $k _ { 1 } \leqslant k _ { 2 } .$ , we have:

$$
\begin{array}{l} N (\lambda_ {\mathcal {T} _ {n e w}}, k, \delta_ {1}) \subset N (\lambda_ {\mathcal {T} _ {n e w}}, k, \delta_ {2}) \\ N (\lambda_ {\mathcal {T} _ {n e w}}, k _ {1}, \delta) \subset N (\lambda_ {\mathcal {T} _ {n e w}}, k _ {2}, \delta) \end{array}\tag{7}
$$

Our observation is that the hyperparameter settings are similar for the same algorithm for different tasks. We assume that there is a sweet spot for each algorithm and the hyperparameter combinations within this region are more widely adaptable. For a target task $\mathcal { T } _ { n e w } ,$ a task $\mathcal { T } _ { 1 }$ in observed experiences who share the same candidate algorithm with $\mathcal { T } _ { n e w } ,$ <sup>T</sup>and the number of generation $k ,$ <sup>T</sup>our assumption can be demonstrated with the following equation:

$$
\delta_ {0} = \min _ {\delta} \{\lambda_ {1} \in N (\lambda_ {n e w}, k, \delta) \} \propto \operatorname{sim} \left(\mathcal {T} _ {1}, \mathcal {T} _ {n e w}\right)\tag{8}
$$

where sim $( \mathcal { T } _ { 1 } , \mathcal { T } _ { n e w } )$ denotes the similarity between tasks, $\lambda _ { n e w }$ represents the optimal hyperparameter configuration for <sub>new</sub>.

To accelerate the convergence of GA, our goal is to find an original hyperparameter $\lambda _ { 0 }$ where:

$$
\begin{array}{l l} \lambda_ {0} & = \arg \max m i n _ {\delta} \{\lambda_ {1} \in N (\lambda_ {n e w}, k, \delta) \} \\ & = \arg \max s i m (\mathcal {T} _ {1}, \mathcal {T} _ {n e w}) \\ & = \arg \min d i s (\lambda_ {1}, \lambda_ {n e w}) \end{array}\tag{9}
$$

Based on the discussion above, if the primordial population can be initialized from this region, the process of random initialization followed by evolution to reach here can be omitted, In other words, Auto-CASH selects the “closest” (similar) historical experience as the initialization of GA by calculating the L2 distance between the meta-feature vectors representing different tasks, which is another way to leverage the experiences that we worked hard to gain. Effect of Fast-forward Initialization is demonstrated on algorithm Random $\mathsf { F o r e s t } ^ { 3 }$ with all training datasets and show the experimental result in Fig. 3. Genetic search is performed on each of the three hyperparameters and the acceleration was perfect, all reaching the performance optimum within 15 generations. Experimental results in [40] also illustrate this strategy significantly speed up convergence when tuning for SVM. The optimal hyperparameter combination was found within almost 10 generations.

![](images/7a1808a227df30535c0e3cb763052486c25727d2ac9e645b5f329e0b6053ab30.jpg)  
Fig. 3. Performance improvement for tuning three hyperparameters of Random Forest, respectively. All reach convergence within 20 generations, even 15 generations.

![](images/9e093879348ee2b33a73738af3d3373071d3d3cb0fe5741c9f168e71920cf005.jpg)  
Fig. 4. Transition between states examples.

Above all, the HPO process can be summarized in the following four steps:

1. In the beginning, we utilize binary code to encode hyperparameters and initializes the original population with our two optimization strategies.

2. Then, the batch of individuals with the best fitness are selected <sup>4</sup> for next generation.

3. Two binary sequences (individuals) randomly exchange their sub sequences in the same position to show the crossover process. And the binary digits of individuals alters randomly as mutation.

4. For each subsequent generation, the hyperparameter configuration is returned as the HPO result if the termination condition has been reached; otherwise, the above steps will be iteratively executed.

## 4. Automatic meta-feature selection

The major challenge of meta-learning is the quality of selected meta-features [41]. Due to the fact that meta-features have complicated correlation between each other, it is difficult to determine which to be used based on human expertise. An ideal scenario is to train a model to automatically select the appropriate meta-features from a set to be selected based on the characteristics of the dataset. A well-studied approach focusing on the influence of multiple candidate selection is DQN [12]. The key is how to transform meta-feature selection into the automatic continuous decision problem that DQN outperforms. This goal can only be achieved through proper definition of the state, action, reward, and transition between states in the DQN environment. It is also a major contribution of our work. In the rest of this section, we will introduce the methodology of DQN environment construction and details of selection process.

Given a collection of candidate meta-features $M F ( | M F | = m )$ , the state s is the meta-feature selected from MF. Each action a selects a specific meta-feature mf $\in M F .$ <sup>ðj j ¼ Þ</sup>. The eventually selected meta-features form an optimal meta-feature list $M _ { l i s t } ( M _ { l i s t } \subseteq M F , | M _ { l i s t } | _ { m a x } = n , n < m )$ <sup>2</sup>. The reward $r _ { a }$ of action a is the probability of selecting the optimal algorithm by per-<sup>ð j</sup>forming action a.

According to above stipulation, we adopt an m-bit binary number to encode all states. Each bit represents a meta-feature in MF. In a specific state s, if the meta-feature mf is selected, its corresponding bit is encoded as 1. Otherwise, it is encoded as 0. Thus, there are totally $2 ^ { m }$ states and m actions. The example in Fig. 4 can explain the transition among states more clearly. Under the start state $S _ { 0 } ,$ , no meta-feature is selected, so all m bits are 0. After performing some actions, the state is $S _ { j } .$ The next action is to choose $m f _ { m }$ , so the mth bit of the number is set 1. These steps will be repeated until the termination state.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm2: Automatic meta-feature selection approach.

Input: The meta-feature candidates list  $MF(|MF| = m)$ ; The limit of optimal meta-feature list  $|M_{list}|_{max} = n (n &lt; m)$ ; The limit of episode  $e_{max}$ ;

Output: The optimal meta-feature list  $M_{list}$ ;

1: Construct state set S and action set A;

2: Estimate reward R of each  $a \in A$ ;

3: for  $i = 1; i &lt; e_{max}; i++do$ 

4: Initialize  $M_{list} = \varnothing$  and all candidate  $M_{list}$  set  $M_{all} = \varnothing$ ;

5: Start state =  $s_0$ , current state  $s = s_0$ ;

6: while  $|M_{list}| &lt; n do$ 

7: Initialize the DQN using S, A, and R;

8: Use DQN to find the optimal action  $a_{best}$  for s;

9:  $M_{list} \leftarrow M_{list} \cup a_{best}$ ;

10:  $s \leftarrow s$  perform  $a_{best}$ ;

11: end while

12:  $M_{all} \leftarrow M_{all} \cup M_{list}$ ;

13: end for

14: return  $M_{list} = \arg\max(M_{all})$ ;
</div>

All meta-feature selection steps are summarized in Algorithm3. At first, as shown in Line 1, we construct the state set S and action set A. Then we estimate the reward of each action R, which is shown in Line 2. The DQN environment is initialized as (S; A, R). For each training iteration, DQN starts from $S _ { 0 } ,$ , and chooses the maximal reward action in each next step (Line 4– 10). After decoding the termination state, the training results are obtained. We repeat above steps and eventually obtain the optimal meta-feature list from numerous training results(Line 14).

Compared with traditional feature selection methods(filter-based [42], wrapper-based [43]), the most significant advantage of DQN is that it will continuously improve the selection results according to the reinforced policy. At start, the lack of experience makes the selection of DQN have a deviation from reality. As the training progresses, DQN will adjust its parameters such as learning rate and discount rate according to the deviation and make next selection more reasonable. Eventually, the network parameters become stable, and the selected meta-features achieve optimal effect. This progressive learning mechanism optimizes the selection result. Experimental results demonstrate the effectiveness of our proposed approach and are shown in Section 5.

## 5. Evaluation

To verify the performance of the proposed approach, extensive experiments on classification tasks are conducted and the results are shown as follows.

## 5.1. Experimental setup

For all experiments in this paper, the setup is as follows:

1. Datasets All datasets used are real-world datasets from UCI Machine Learning Repository and Kaggle. The datasets cover fields such as biology, medicine, classification of common objects in life, statistics of natural phenomena. The most significant advantage of using real-world datasets is that it can improve the practicality of our model in real life and lay the foundation for future research. Data list is summarized in Table 2.

2. Evaluation 10-fold cross validation accuracy, AUC, and relative maximum value (RMV) are used as the indicator to evaluate performance of classification algorithms on datasets. RMV is the ratio between result’s capability to the best capability achieved by evaluated approach on the same dataset.

3. Baselines This part compares Auto-CASH to four baselines, which can be divided into two categories. (a) Optimized approaches to the CASH problem. Auto-WEKA: a framework transforms CASH into a hierarchical HPO problem, in which the selection of algorithms is recognized as a hyperparameter. Auto-Model [6], utilizing a knowledge base to store some experiences. (b) Popular AutoML systems. Auto-sklearn [8]: based on Bayesian Optimization to give a weighted mixture of algorithms. TPOT [19]: a genetic machine learning pipeline designer. Compared with another type of baseline, the biggest disadvantage of the AutoML system is that they ignore the optimization of time cost.

4. Performance convergence and iteration limits When the performance fluctuates less than 0.1% for five consecutive iterations, it is considered to have converged. To ensure efficient execution, the maximum number of iterations of the GA for HPO is 50.

Table 2  
All datasets used in our experiments.

<table><tr><td>nursery</td><td>squash-unstored</td><td>anneal.ORIG</td><td>credit-a</td><td>eucalyptus</td></tr><tr><td>optdigits</td><td>unbalanced</td><td>arrhythmia</td><td>credit-g</td><td>eye_movements</td></tr><tr><td>page-blocks</td><td>vehicle</td><td>audiology</td><td>cylinder-bands</td><td>glass</td></tr><tr><td>pasture</td><td>vote</td><td>australian</td><td>dermatology</td><td>grub-damage</td></tr><tr><td>pendigits</td><td>vowel</td><td>autos</td><td>diabetes</td><td>heart-c</td></tr><tr><td>postoperative</td><td>waveform-5000</td><td>balance-scale</td><td>ecoli</td><td>heart-h</td></tr><tr><td>segment-challenge</td><td>weather.nominal</td><td>bank</td><td>lung-cancer</td><td>heart-statlog</td></tr><tr><td>segment-test</td><td>weather.numeric</td><td>breast-cancer</td><td>mbagrade</td><td>hepatitis</td></tr><tr><td>segment</td><td>white-clover</td><td>breast-w</td><td>molecular-biology</td><td>hypothyroid</td></tr><tr><td>sick</td><td>wine</td><td>bridges_version1</td><td>monks-1_test</td><td>ionosphere</td></tr><tr><td>sonar</td><td>zoo</td><td>bridges_version2</td><td>monks-1_train</td><td>iris.2D</td></tr><tr><td>soybean</td><td>schlvote</td><td>car</td><td>monks-2_test</td><td>iris</td></tr><tr><td>spambase</td><td>solar-flare_1</td><td>cmc</td><td>monks-2_train</td><td>kr-vs-kp</td></tr><tr><td>spectf_test</td><td>solar-flare_2</td><td>colic</td><td>monks-3_test</td><td>labor</td></tr><tr><td>squash-stored</td><td>anneal</td><td>contact-lenses</td><td>monks-3_train</td><td>landsat_test</td></tr><tr><td>Acut</td><td>EEG Eye</td><td>Yeast</td><td>Balloon</td><td>MAGIC Gamma</td></tr><tr><td>Cardiotocography</td><td>ISOLET</td><td>abalone</td><td>primary-tumor</td><td>mushroom</td></tr><tr><td>Hayes-Roth</td><td>mfeat-karhunen</td><td>MEU-Mobile KSD</td><td>Musk2</td><td>Mammo(graphic)</td></tr><tr><td>landsat_train</td><td>mfeat-morphological</td><td>blood</td><td>Pittsburghv1_material</td><td>Teaching assistant</td></tr><tr><td>letter</td><td>molecular</td><td>Wall following</td><td>Pittsburghv1_type</td><td>climate</td></tr><tr><td>liver-disorders</td><td>Flag</td><td>Hepatitis</td><td>Pittsburghv2_type</td><td>work</td></tr><tr><td>lymph</td><td>Wholesale</td><td>Cylinder bands</td><td>Bupa</td><td>Avila</td></tr><tr><td>mfeat-factors</td><td>Crowdsourced Mapping</td><td>Echocardiogram</td><td>Vertebral</td><td>parkinsons</td></tr><tr><td>mfeat-fourier</td><td>Lenses</td><td>Musk1</td><td>relax</td><td>Shuttle</td></tr></table>

Table 3  
For Random Forest, the performance improvement after tuning the three hyperparameters respectively.

<table><tr><td>hyperparameter</td><td>-K</td><td>-depth</td><td>-I</td></tr><tr><td>Improvement(%)</td><td>3.5(±0.1)</td><td>6(±0.1)</td><td>1.1(±0.1)</td></tr></table>

Referring to the methodology in Section 3.5, we first test the performance improvement of hyperparameters for each alg. We use GA to tune hyperparameter K; depth, and I, respectively for $a l g$ Random Forest. The effect of each parameter on <sup>  </sup>the final performance improvement is different, which is shown in Table 3. After tuning depth, we can achieve a 6 percent improvement, while I can only improve 1:1 percent(lower than $\theta = 0 . 3 \times 6 = 1 . 8 )$ <sup></sup>. Thus for alg RF, we decide to tune <sup> ¼  ¼</sup>depth and K in HPO. We run the above process for each candidate algorithm to determine the hyperparameters to be <sup> </sup>tuned. All 23 candidate algorithms and their categories are summarized in Table 4. To ensure the fairness of the performance, we use the algorithm implemented in WEKA, which is an open source software. The source code can refer to https://svn. cms.waikato.ac.nz/svn/weka/branches/stable-3-8/. We wrap the jar package and invoke it using Python.

The candidate meta-feature set also plays a crucial role, which is supposed to capture various aspects of the datasets and easy to calculate. Our work adapts dataset-based statistical meta-features because they can intuitively describe the features of datasets. Refer to works of Wang et al. [6], eventually candidate meta-features are summarized as follows. These metafeatures are easy to calculate during algorithm selection.

mf : Class number in target attribute.

mf : Class information entropy of target attribute.

<sup>-</sup> mf : Maximum proportion of single class in target attribute.

mf : Minimum proportion of single class in target attribute.

mf : Number of numeric attributes.

<sup>-</sup> mf : Number of category attributes.

<sup>-</sup> mf : Proportion of numeric attributes.

mf : Total number of attributes.

mf : Records number in the dataset.

<sup>-</sup> mf : Class number in category attribute with the least classes.

<sup>-</sup> mf : Class information entropy in category attribute with the least classes.

<sup>-</sup> mf : Maximum proportion of single class in category attribute with the least classes.

mf : Minimum proportion of single class in category attribute with the least classes.

<sup>-</sup> mf : Class number in category attribute with the most classes.

mf : Class information entropy in category attribute with the most classes.

$m f _ { 1 5 } \colon$ Maximum proportion of single class in category attribute with the most classes.

$m f _ { 1 6 } \colon$ Minimum proportion of single class in category attribute with the most classes.

Table 4  
All classification algorithms in Auto-CASH. To ensure the fairness of the performance, we use the code implemented in WEKA, which is an open source software.

<table><tr><td>Category</td><td>Algorithm</td></tr><tr><td>lazy</td><td>IBK, KStar, LWL</td></tr><tr><td>meta</td><td>LogitBoost, RandomSubSpace, RandomCommittee, MultiClassCls, AttributeSelectedCls, Vote, ClassificationViaRegression, Bagging, AdaBoost</td></tr><tr><td>trees</td><td>J48, LMT, RandomForest, RandomTree</td></tr><tr><td>rules</td><td>JRip, DecisionTable</td></tr><tr><td>bayes</td><td>NaiveBayes, BayesNet</td></tr><tr><td>functions</td><td>Logistic, MultilayerPerceptron, SMO</td></tr></table>

$m f _ { 1 7 } \colon$ Minimum average value in numeric attributes.

$m f _ { 1 8 } \colon$ Maximum average value in numeric attributes.

mf : Minimum variance in numeric attributes.

\- $m f _ { 2 0 } { \mathrm { : } }$ : Maximum variance in numeric attributes.

$m f _ { 2 1 } { \mathrm { : } }$ Variance of average value in numeric attributes.

$m f _ { 2 2 } \colon$ Variance of variance in numeric attributes.

## 5.2. Experimental results

In order to adequately validate the performance of Auto-CASH, statistical tests and experimental results were conducted to compare with the two categories of methods in baselines respectively.

## 5.2.1. Comparison with solutions of Combined Algorithm Selection and Hyperparameter Selection problem

The experiment is conducted on 120 datasets, 15 of which serve as validation sets and the rest are training sets. After training the DQN, Auto-CASH can obtain the optimal meta-feature vector. Then we extract meta-data and train the metamodel for evaluating performance of Auto-CASH on validation datasets. Primary results of the experiment are shown in Table 5 and Table 6. From the results in Table 5, it is clear that our approach has the highest average RMV on both accuracy and AUC of all of the CASH approaches evaluated. And it demonstrates that the new metric criterion plays an important role in optimizing both accuracy and AUC with few computation cost. The fine-tuned algorithms recommended by Auto-CASH achieve top performance at a ratio of 73.3% on accuracy, which is a significant improvement compared with the baselines. For AUC, 40% datasets reach the optimal value, which is equal to Auto-Model and slightly higher than Auto-WEKA. This conclusion is also supported by Table 6, which provides AUC and accuracy value given by evaluated approaches on each validation dataset.

Analysis. The definition of the search space has a greater impact on the results of the automatic selection of the algorithm than the design of an efficient search method. The results of statistical tests and significance analysis show that Auto-CASH achieves SOTA results in the current methods. This is achieved thanks to a sequential process of algorithm selection and HPO for the selected algorithm. In CASH problems, the verification process of HPO is extremely costly, so the number of HPOs in one algorithm selection process should be minimized, which will significantly improve the efficiency and probability of finding the optimal result. With the sequential search strategy, the search space is divided into two categories: algorithm-only and hyperparameter-only. Auto-CASH can efficiently select a quite suitable classification algorithm with the help of well-trained meta-learner, and utilize the left time to find the optimal hyperparameter setting for optimizing the performance of selected algorithm, whereas, Auto-WEKA considers a huge search space which contains the algorithms and their hyperparameters, and unable to find out suitable algorithms in a short time. As the comparison, Auto-WEKA needs to waste much time on evaluating inappropriate classification algorithms with various hyperparameter settings. Therefore, its performance is lower than that of Auto-CASH.

The knowledge developed from historical experience can guide and help in the selection of algorithms for new tasks, but the format in which the knowledge is employed plays an important role. Auto-model, also known as a CASH solution, performs better than Auto-WEKA, which we believe is with the help of historical experiences, and clearly facilitates algorithm selection for current tasks. However, I think that our approach is more comprehensive in extracting and processing historical experience, because Auto-Model extracts knowledge from the data in papers and builds a knowledge base, but the experimental hardware conditions are not the same between papers, so the validity of many measures is doubtful. In addition, the experience in the knowledge base needs to be searched to match the knowledge needed of the current task when guiding a new task, which reduces the efficiency when recommending algorithms for new tasks. Therefore, in Auto-CASH, after in-depth research and comparison, it is more efficient to train a machine learning agent model using historical expe: rience than just building a knowledge base, and it also has more theoretical performance guarantee. As a comparison, our method is more consistent in terms of the experimental hardware conditions among different papers. We adopted model-free reinforcement learning strategy to select features according to specific datasets, and the effect of feature selection from the data-driven perspective is better than the traditional feature selection method. We also designed experiments in Section 5.3 to prove our idea.

Table 5  
The average RMV of accuracy, AUC, and $F _ { s c o r e }$ on validation datasets.

<table><tr><td>Measure</td><td>Auto- CASH</td><td>Auto- Model</td><td>Auto- WEKA</td></tr><tr><td>Average RMV(accuracy)</td><td>0.991</td><td>0.974</td><td>0.903</td></tr><tr><td>Average RMV(AUC)</td><td>0.977</td><td>0.973</td><td>0.941</td></tr><tr><td>Average RMV(Fscore)</td><td>0.995</td><td>0.934</td><td>0.917</td></tr></table>

## Table 6

Accuracy and AUC of Auto-CASH, Auto-Model, and Auto-WEKA on validation datasets. Bold font denotes the best result.

<table><tr><td rowspan="2">Dataset</td><td rowspan="2">Records</td><td rowspan="2">Attributes</td><td rowspan="2">Classes</td><td colspan="3">Accuracy</td><td colspan="3">AUC</td></tr><tr><td>Auto-CASH</td><td>Auto-Model</td><td>Auto-WEKA</td><td>Auto-CASH</td><td>Auto-Model</td><td>Auto-WEKA</td></tr><tr><td>Avila</td><td>20867</td><td>10</td><td>12</td><td>0.998</td><td>0.991</td><td>0.988</td><td>0.996</td><td>0.994</td><td>0.881</td></tr><tr><td>Nursery</td><td>12960</td><td>8</td><td>3</td><td>0.966</td><td>0.936</td><td>0.951</td><td>0.988</td><td>0.992</td><td>0.967</td></tr><tr><td>lymph</td><td>148</td><td>18</td><td>6</td><td>0.919</td><td>0.855</td><td>0.878</td><td>0.94</td><td>0.923</td><td>0.93</td></tr><tr><td>Climate</td><td>540</td><td>19</td><td>2</td><td>0.887</td><td>0.90</td><td>0.751</td><td>0.971</td><td>0.988</td><td>0.788</td></tr><tr><td>Australian</td><td>690</td><td>14</td><td>2</td><td>0.851</td><td>0.806</td><td>0.804</td><td>0.986</td><td>0.994</td><td>0.982</td></tr><tr><td>Anneal</td><td>798</td><td>38</td><td>6</td><td>0.993</td><td>0.961</td><td>0.978</td><td>0.996</td><td>0.992</td><td>0.997</td></tr><tr><td>Squash-stored</td><td>52</td><td>24</td><td>3</td><td>0.712</td><td>0.648</td><td>0.60</td><td>0.603</td><td>0.628</td><td>0.785</td></tr><tr><td>Vowel</td><td>990</td><td>14</td><td>11</td><td>0.912</td><td>0.847</td><td>0.154</td><td>0.995</td><td>0.903</td><td>0.674</td></tr><tr><td>Zoo</td><td>101</td><td>18</td><td>7</td><td>0.989</td><td>0.980</td><td>0.95</td><td>0.998</td><td>1.0</td><td>1.0</td></tr><tr><td>Breast-W</td><td>699</td><td>9</td><td>2</td><td>0.947</td><td>0.964</td><td>0.964</td><td>0.992</td><td>0.991</td><td>0.987</td></tr><tr><td>Iris</td><td>150</td><td>4</td><td>3</td><td>0.971</td><td>0.973</td><td>0.968</td><td>0.996</td><td>0998</td><td>0.998</td></tr><tr><td>Diabetes</td><td>768</td><td>9</td><td>2</td><td>0.788</td><td>0.752</td><td>0.772</td><td>0.841</td><td>0.839</td><td>0.820</td></tr><tr><td>Musk1</td><td>476</td><td>166</td><td>2</td><td>0.958</td><td>0.941</td><td>0.951</td><td>0.958</td><td>0.944</td><td>0.993</td></tr><tr><td>Promoter</td><td>106</td><td>57</td><td>2</td><td>0.853</td><td>0.891</td><td>0.845</td><td>0.854</td><td>0.892</td><td>0.844</td></tr><tr><td>Blood</td><td>748</td><td>5</td><td>2</td><td>0.716</td><td>0.653</td><td>0.693</td><td>0.712</td><td>0.69</td><td>0.609</td></tr></table>

Performance validation of Auto-CASH. In order to show the significance of the Auto-CASH results, a statistical validation test is used to prove our conclusion. The Wilcoxon test is a famous non-parametric statistical test method outperforms t-test [44]. Wilcoxon test ranks different performances of two algorithms for each sampled dataset and compares ranks for positive and negative differences by ignoring the signs. We check the results obtained from the different CASH solutions against our approach and use them to obtain the performance distribution of different methods. The true performance of each approach is demonstrated by calculating the variability between the performance distributions.

As an example, we will show the steps of Wilcoxon test with a single sample of all datasets in Table 6. Comparison of accuracy for Auto-CASH and Auto-Model is shown in Table 7 Let $d _ { i }$ be the difference between accuracies of the two approaches on the i-th sampled dataset. The rank are obtained according to the absolute values of differences. Let $R ^ { + }$ and $R ^ { - }$ be the sum of positive differences rank and negative differences rank, respectively. Their computing formulas are shown as Eq. 10 and 11, respectively. Let T denote the smaller of sums, which is calculated by $T = m i n ( R ^ { + } , R ^ { - } )$ . The hypothesis of the Wilcoxon test is $H _ { 0 } ;$ <sup>¼ ð Þ</sup>:The performance scores generated by the two approaches are from the same distribution and do not differ significantly. $H _ { 1 }$ :The performance scores generated by the two methods come from different distributions.

$$
R ^ {+} = \sum_ {d _ {i} > 0} r a n k (d _ {i}) + \frac {1}{2} \sum_ {d _ {i} = 0} r a n k (d _ {i})\tag{10}
$$

$$
R ^ {-} = \sum_ {d _ {i} <   0} r a n k (d _ {i}) + \frac {1}{2} \sum_ {d _ {i} = 0} r a n k (d _ {i})\tag{11}
$$

Results. By calculation, for this sampling, Wilcoxon test of Auto-CASH against Auto-WEKA p value 0 0015. This result implies that we have a 0.997 probability (confidence level of $\alpha = 0 . 0 1 , N = 1 5 )$ of rejecting $H _ { 0 }$ <sup> ¼</sup>and accepting $H _ { 1 }$ . We uses the <sup>¼ ¼</sup>same method to calculate Auto-CASH against Auto-Model, and the p value 0 025. The result is also obvious that there is a 0.95 probability (confidence level $\alpha = 0 . 0 5 , N = 1 5 )$ of rejecting $H _ { 0 }$ <sup> ¼</sup>and receiving $H _ { 1 }$ . To avoid the specificity of single sam-<sup>¼ ¼</sup>pling, we repeated the average sampling ten times, and the results of $p$ value are shown in Fig. 5. Finally, the average p value of accepting $H _ { 1 }$ <sup></sup>for the Auto-CASH against Auto-WEKA and Auto-Model is 0.002 and 0.019, respectively. The <sup></sup>multi-sampling results show that the Auto-CASH method performs better than two baselines, and there are significant advantages.

## 5.2.2. Comparison with automated machine learning systems

To illustrate the practicality of Auto-CASH, two popular AutoML systems are chosen as baselines. Auto-sklearn employs a search strategy based on Bayesian optimization, and TPOT adopts evolutionary algorithms to find the optimal solution. Unlike our approach, these AutoML systems pay more attention to the final performance, ignoring the optimization of efficiency. As a result, they suffer from low efficiency with time constraints. Detailed results shown in Table 8 also proves our approach is more efficient on the 12 validation datasets.

Comparison of accuracy for Auto-CASH and Auto-WEKA for each dataset.

<table><tr><td>Data</td><td>Auto-WEKA</td><td>Auto-CASH</td><td>difference</td><td>Rank</td></tr><tr><td>Avila</td><td>0.988</td><td>0.998</td><td>+ 0.01</td><td>4</td></tr><tr><td>Nursery</td><td>0.951</td><td>0.966</td><td>+ 0.015</td><td>5.5</td></tr><tr><td>lymph</td><td>0.878</td><td>0.919</td><td>+ 0.041</td><td>11</td></tr><tr><td>Climate</td><td>0.751</td><td>0.887</td><td>+ 0.136</td><td>14</td></tr><tr><td>Australian</td><td>0.804</td><td>0.851</td><td>+ 0.047</td><td>12</td></tr><tr><td>Anneal</td><td>0.978</td><td>0.993</td><td>+ 0.015</td><td>5.5</td></tr><tr><td>Squash-stored</td><td>0.60</td><td>0.712</td><td>+ 0.112</td><td>13</td></tr><tr><td>Vowel</td><td>0.154</td><td>0.912</td><td>+ 0.758</td><td>15</td></tr><tr><td>Zoo</td><td>0.95</td><td>0.989</td><td>+ 0.039</td><td>10</td></tr><tr><td>Breast-W</td><td>0.964</td><td>0.947</td><td>- 0.017</td><td>8</td></tr><tr><td>Iris</td><td>0.968</td><td>0.971</td><td>+ 0.003</td><td>1</td></tr><tr><td>Diabetes</td><td>0.772</td><td>0.788</td><td>+ 0.016</td><td>7</td></tr><tr><td>Musk1</td><td>0.951</td><td>0.958</td><td>+ 0.007</td><td>2</td></tr><tr><td>Promoter</td><td>0.845</td><td>0.853</td><td>+ 0.008</td><td>3</td></tr><tr><td>Blood</td><td>0.693</td><td>0.716</td><td>+ 0.023</td><td>9</td></tr></table>

![](images/9059871ba5211ca0278a12874593131bb9aea065cbb4e5ef1c841bd68212a0ba.jpg)  
Fig. 5. Results of ten times random sample for Wilcoxon test among three CASH solutions.

Test accuracy of compared AutoML systems on 12 validation datasets. Auto-CASH uses the same training datasets as above experiment. Because Auto-sklearn gives result of mixed multiple algorithms (A weighted classifier combination, e.g. 0:4 adaboost 0:32 libsvm svc 0:22 passive aggressive 0:06 gaussian nb), the AUC value is meaningless.

<table><tr><td>Dataset</td><td>Records</td><td>Attributes</td><td>Classes</td><td>TPOT</td><td>Auto-sklearn</td><td>Auto-CASH</td></tr><tr><td>Cmc</td><td>1473</td><td>10</td><td>3</td><td>0.538</td><td>0.547</td><td>0.554</td></tr><tr><td>Musk1</td><td>476</td><td>166</td><td>2</td><td>0.95</td><td>0.909</td><td>0.958</td></tr><tr><td>Vertebral</td><td>310</td><td>6</td><td>2</td><td>0.795</td><td>0.892</td><td>0.913</td></tr><tr><td>Mammo(graphic)</td><td>961</td><td>5</td><td>2</td><td>0.843</td><td>0.815</td><td>0.855</td></tr><tr><td>Dermatology</td><td>358</td><td>34</td><td>6</td><td>0.97</td><td>0.963</td><td>0.986</td></tr><tr><td>Diabetes</td><td>768</td><td>8</td><td>2</td><td>0.77</td><td>0.753</td><td>0.788</td></tr><tr><td>Live-disorder</td><td>345</td><td>6</td><td>2</td><td>0.721</td><td>0.75</td><td>0.756</td></tr><tr><td>Opdigits</td><td>5620</td><td>64</td><td>10</td><td>0.986</td><td>0.989</td><td>0.983</td></tr><tr><td>Sonar</td><td>208</td><td>60</td><td>2</td><td>0.73</td><td>0.841</td><td>0.865</td></tr><tr><td>Teaching assistant</td><td>151</td><td>5</td><td>3</td><td>0.56</td><td>0.652</td><td>0.657</td></tr><tr><td>Vehicle</td><td>946</td><td>18</td><td>4</td><td>0.763</td><td>0.744</td><td>0.863</td></tr><tr><td>Wine</td><td>178</td><td>13</td><td>3</td><td>0.962</td><td>0.962</td><td>0.977</td></tr></table>

Analysis. There are two main reasons why our work achieves substantially performance improvement: (a) The metamodel chosen by our approach has an excellent predictive performance for the optimal algorithm. It is more efficient than Auto-WEKA’s continuous iteration to predict the performance distribution. Meta-learning theory maximizes the use of knowledge contained in experience; (b) The meta-feature selected by DQN can represent the characteristics of the dataset more comprehensively. DQN deeply excavates the relationship among the meta-features and avoids the overlapping of feature information representation to the greatest extent. We reduce the number of meta-features to 7, and it is 11 in Auto-Model. All in nuts, the design of Auto-CASH that utilizes the experience learned before to give better results for new tasks is reasonable and meaningful, and the results compared to the state-of-the-art CASH solutions, and AutoML systems revea the merits of our approach.

A combination of empirical learning (e.g., meta-learning) is more effective in the field of automatic algorithm selection than iterative search-only. Although iterative optimization search round after round may find the optimal algorithm, it is easy to fall into time constraints. For the AutoML method, it is common that the runtime requirement is long because in order to be ‘‘Auto” enough, many search techniques are used to enhance the automation, which is a time for performance approach. In the design and optimization of Auto-CASH, we chose to balance the execution time with the performance of the algorithm. Therefore, the most prominent feature of Auto-CASH compared to these methods is that the algorithm selection step is accelerated by meta-learning instead of iteratively trying to select from many algorithms. Although it may not be possible to select the optimal algorithm, the meta-learner trained with sufficient experience has good prediction performance and combined with our proposed two pruning strategies genetic search, so that even if the best algorithm is not selected, it will still approach the optimal performance. This is why our method has the highest RMV value (Table 5), which means that the algorithm and hyperparameters chosen by Auto-CASH for the task has the highest probability of being close to the actual optimal algorithm.

Performance validation of Auto-CASH. In order to show the significance of the Auto-CASH results, a statistical validation test is used to prove our conclusion. Wilcoxon test is stilled used here the same as above section to verify the performance of our approach. The calculation of statistic value and hypothesis readers can refer to Section 5.2.1. In addition, in Section 5.2.1 we have provided an example to demonstrate the specific calculation process, so we will not repeat it here. Wilcoxon test is applied for Auto-CASH against TPOT and Auto-sklearn, respectively. To avoid the specificity of single sampling, we repeat the average sampling ten times, and results of p value are shown in Fig. 6. According to the calculation of sampled data, the <sup></sup>average p value of Auto-CASH against TPOT and Auto-sklearn is 0.001 and 0.002 respectively (confidence level $\left\{ \alpha = 0 . 0 0 2 , N = 1 5 \right\}$ and $\left\{ \alpha = 0 . 0 0 4 , N = 1 5 \right\}$ , respectively), which means the probability of accepting $H _ { 1 }$ is 0.998 and <sup>f ¼ ¼ g f ¼ ¼ g</sup>0.996. Statistical data and experimental results demonstrate the significant superiority of our approach compared to baselines.

## 5.3. Discussions

We show the major results and analyze them in above section, and additional observations and analysis during the exper iments are discussed in this section.

The impact of meta-features is in a large range. For each meta-feature, we randomly select some batches containing it. Based on each batch of meta-features, we construct and train a RF model. We repeat above steps multiple times for each batch size, and the average accuracy of RF is the reward. Fig. 7 shows the estimated reward for meta-features in Auto-CASH. From the results, these meta-features increase the RF predictive accuracy by up to 24 percent, which shows the sig nificant impact on the RF training effect and conveys the importance of the automatic selection of meta-feature methods.

Too many meta-features do not mean enough information gain. The relationship between the number of meta-feature for representing a dataset and the accuracy RMV are presented in Fig. 8. It is obvious that when the number is relatively small

![](images/39cee3af2dd9ffbcb795e251c7da2a9c46b72e99f842550dde7063373130cae8.jpg)  
Auto-CASH & TPOT Auto-CASH & Auto-sklearn  
Fig. 6. Results of ten times random sample for Wilcoxon test between two AutoML solutions.

![](images/7df2ff4826db92744be83f84ee81a537bb098ab6c443b437d6b9c2cd87e92711.jpg)  
Fig. 7. Performance for each meta-feature.

![](images/a9f5e7ebd738db6eebab43bbc1ade6f241b65598268473226a03f9f7c84b2201.jpg)  
Fig. 8. The number of meta-feature has a great influence on the average accuracy RMV.  
Table 9

Categories of 23 candidate statistical meta-features. For category attributes, we concentrate on the inter-class dispersion degree and the maximum range of class proportion. For numeric attributes, we are more concerned about the center and extent of fluctuation. Besides, we also take the global numeric information of records and attributes into consider.

<table><tr><td>Category</td><td>mf index</td></tr><tr><td>Category information entropy</td><td>1,10,14</td></tr><tr><td>Proportion of classes in different type of attributes</td><td>2,3,6,11,12,15,16</td></tr><tr><td>Average value</td><td>17,18</td></tr><tr><td>Variance</td><td>19,20,21,22</td></tr><tr><td>Number of instances</td><td>0,4,5,7,8,9,13</td></tr></table>

Table 10  
After fine-tuning, the hyperparameter values setting of DQN.

<table><tr><td>HYP</td><td>State</td><td>Action</td><td>Memory</td><td> $\gamma$ </td><td> $\alpha$ </td></tr><tr><td>Value</td><td> $2^{23}$ </td><td>23</td><td>800</td><td>0.95</td><td>0.0001</td></tr></table>

(less than 7), each additional meta-feature could achieve a large improvement on average RMV. It indicates that the meta features adopted are not enough to represent all the essence of the training datasets. However, the information gain brought by more meta-features is gradually decreasing with the increase on number. DQN is introduced to find a group of minimum meta-features that can represent the feature of the datasets to the maximum extent. In this way, Auto-CASH optimizes the training effect of meta-model and achieves better algorithm selection results than baselines.

The meta-feature selected by DQN can comprehensively represent the datasets. Compared with Auto-Model, we use fewer meta-features, and Auto-CASH achieves a better performance in most cases as shown in Table 6. It proves that DQN does improve the efficiency of CASH through meta-feature selection. However, our approach suffers from stability because that of DQN depends on the setting of hyperparameters slightly. That is one possible shortcoming of our approach. After tuning various hyperparameter combinations, we finally controlled DQN to converge around 1,500 epochs. The hyperparameter of our DQN model are listed in Table 10. According to [45], we adapt two mechanisms to make DQN acts more like human being: Experience Replay and Fixed Q-target. Finally we get the $M _ { l i s t } = \{ m f _ { 0 } , m f _ { 2 } , m f _ { 4 } , m f _ { 6 } , m f _ { 7 } , m f _ { 9 } , m f _ { 1 3 } \}$ among the outputs of fine-tuned DQN. Let us analyze the result given by DQN and our previous manual selected meta-feature list. In Auto

![](images/d958930e39042f0ee51b8ccec543883a57a91767deba2eedf7db11e54444736e.jpg)

(a) Comparison of classification accuracy of different feature selection algorithms under KNN classifier.  
![](images/1286f4eb89cf95e8e15d71214b84477b604c9871a702273fa5c105f90587b802.jpg)  
(b) Comparison of classification accuracy of different feature selection algorithms under LSVM classifier  
Fig. 9. Experimental results of different feature selection approaches.

![](images/060ba48dcf4920f45b77b5aa90f1eba2ef087fd56fb846bd31b0ef73c0482278.jpg)

(c) Comparison of classification accuracy of different feature selection algorithms under Naive Bayes classifier.  
![](images/36655ce438e91fae500fb0e877d0b6d2932b7ba633574501203f5c178229e667.jpg)  
(d) Comparison of classification accuracy of different feature selection algorithms under Decesion Tree classifier.

Model, we finally define the $M _ { l i s t } ^ { A M } = \{ m f _ { 1 } , m f _ { 3 } , m f _ { 4 } , m f _ { 5 } , m f _ { 8 } , m f _ { 9 } , m f _ { 1 0 } , m f _ { 1 1 } , m f _ { 1 7 } , m f _ { 1 8 } , m f _ { 1 9 } \}$ with series of experiments. To <sup>¼ f g</sup>facilitate the analysis of different points, the 23 meta-features are classified here into the following five categories and are shown in Table 9. According to the classification, the meta-features used in Auto-Model are spread over these five categories, while the results given by DQN are more concentrated in the second and fifth categories. While this is an interesting phenomenon, it does make sense. Once we know the number of instances and the proportion of different categories among them, we can calculate the values of mean, variance, and information entropy. In other words, the first, third and fourth categories of meta-features can be derived from the second and fifth meta-features as a basis. DQN’s selection prefers these foundations, while being richer in informative meta-features.

To demonstrate our automatic meta-feature selection approach is effective, we also conduct comparative experiments with traditional feature selection approaches. We used different feature extraction algorithms for the classification task dataset to extract features and then ran the classification algorithm on the new dataset with the final accuracy as a measure. The baselines are as follows. a) FCBF [46], which is a fast filtering feature selection algorithm, a symmetrical uncertainty (SU) based method. b) SVM-RFE [47], which is a sequential backward selection algorithm based on the maximum interval principle of SVM and is an embedding approach. It trains the sample by the model, then sorts each feature with a score, removes the feature with the smallest score, then trains the model again with the remaining features for the next iteration, and finally selects the desired number of features. c) SVM with L2 regularization feature selection approach, which is a wrapper based approach. Experimental results on different classifiers and datasets are shown in Fig. 9. Experimental results demonstrate that the features extracted using the reinforcement learning strategy can better represent the dataset and achieve the highest classification accuracy.

Auto-CASH achieves better performance in shorter time. Compared to baselines, we save about a quarter of time cost while obtaining the same or better results (5 min for CASH solutions and 30 min for AutoML systems) with 230 s average. The experimental results demonstrate that our approach reduces the search space of the optimal solution of the CASH problem and makes full use of experience, thereby improving the efficiency of solving the CASH problem.

Limitations of our work. Although our approach has many innovative points, it also has some limitations. First, the list of algorithms and the set of meta-features are limited, which may not be suitable for some classification tasks, and we hope to improve the scalability of the method in future studies, for example, by supporting users to upload custom algorithms to the list of algorithms to be selected. Second, at present, Auto-CASH only supports the dataset of classification tasks in tabular format, and we would like to extend it to other tasks, such as time series classification tasks, in the future.

## 6. Conclusion and future work

In this paper, we propose Auto-CASH, an approach combined with meta-learning and reinforcement learning for the CASH problem. By transforming the selection of meta-feature into a continuous action-selection problem, Auto-CASH can automatically solve it utilizing Deep Q-Network. Thus it significantly reduces human labor in the training. For a particular task, Auto-CASH enhances the performance of the recommended algorithm within an acceptable time. Experimental results demonstrate that Auto-CASH outperforms state-of-the-art CASH approaches and popular AutoML systems on efficiency. While our approach still have some limitations, for example, the candidate algorithm list is fixed resulting in less flexibility.In future work, we plan to improve the scalability of Auto-CASH, for example, by customizing the list of algorithms and extending the types of tasks supported. Besides, we plan on applying neural architecture search (NAS) techniques to find a DQN structure that can improve its stability and speed up the training of the network

## Credit authorship contribution statement

Tianyu Mu: Writing – original draft, Writing – review & editing, Conceptualization, Methodology, Formal analysis, Visualization, Software, Validation, Investigation. Hongzhi Wang: Writing – original draft, Writing – review & editing, Conceptualization, Methodology, Supervision, Project administration, Funding acquisition. Chunnan Wang: Visualization, Validation, Conceptualization. Zheng Liang: Methodology, Visualization, Writing – original draft. Xinyue Shao: Writing – original draft, Resources.

## Declaration of Competing Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Acknowledgements

This paper was supported by NSFC grant (U1866602, 71773025). The National Key Research and Development Program of China (2020YFB1006104).

## References

[1] M. Lindauer, J.N. van Rijn, L. Kotthoff, The algorithm selection competitions 2015 and 2017, Artif. Intell. 272 (2019) 86–100.

[2] B. Taylor, V.S. Marco, W. Wolff, Y. Elkhatib, Z. Wang, Adaptive deep learning model selection on embedded systems, ACM SIGPLAN Notices 53 (6) (2018) 31–43.

[3] C. Schaffer, Cross-validation, stacking and bi-level stacking: Meta-methods for classification learning, in, Selecting Models from Data, Springer (1994) 51–59.

[5] A. Ławrynowicz, J. Potoniec, Pattern based feature construction in semantic data mining, International J. Semantic Web Inf. Syst. 10 (1) (2014) 27–65.

[6] C. Wang, H. Wang, T. Mu, J. Li, H. Gao, Auto-model: Utilizing research papers and hpo techniques to deal with the cash problem, in: 2020 IEEE 36th International Conference on Data Engineering (ICDE), IEEE, 2020, pp. 1906–1909.

[7] M. Feurer, F. Hutter, Hyperparameter optimization, in: Automated Machine Learning, Springer, Cham, 2019, pp. 3–33..

[8] M. Feurer, A. Klein, K. Eggensperger, J.T. Springenberg, F. Hutter, Auto-sklearn: Efficient and robust automated machine learning..

[9] F. Hutter, L. Kotthoff, J. Vanschoren, Automated Machine Learning, Springer, 2019.

[10] B.M. Lake, T.D. Ullman, J.B. Tenenbaum, S.J. Gershman, Building machines that learn and think like people, Behavioral and brain sciences 40..

[11] M. Feurer, J.T. Springenberg, F. Hutter, Initializing bayesian hyperparameter optimization via meta-learning, in: Twenty-Ninth AAAI Conference on Artificial Intelligence, 2015..

[12] V. Mnih, K. Kavukcuoglu, D. Silver, A. Graves, I. Antonoglou, D. Wierstra, M. Riedmiller, Playing atari with deep reinforcement learning, arXiv preprin arXiv:1312.5602..

[13] C.J. Watkins, P. Dayan, Q-learning, Mach. Learn. 8 (3–4) (1992) 279–292.

[14] F.S. Melo, Convergence of q-learning: A simple proof, Institute Of Systems and Robotics, Tech. Rep. (2001) 1–4.

[15] T. Doan, J. Kalita, Selecting machine learning algorithms using regression models, in: 2015 IEEE International Conference on Data Mining Workshop (ICDMW), IEEE, 2015, pp. 1498–1505.

[16] N. Mori, M. Takeda, K. Matsumoto, A comparison study between genetic algorithms and bayesian optimize algorithms by novel indices, in: Proceedings of the 7th annual conference on Genetic and evolutionary computation, 2005, pp. 1485–1492.

[17] N. Cohen-Shapira, L. Rokach, B. Shapira, G. Katz, R. Vainshtein, Autogrd: Model recommendation through graphical dataset representation, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 821–830.

[18] I. Drori, Y. Krishnamurthy, R. Rampin, R. Lourenço, J. One, K. Cho, C. Silva, J. Freire, Alphad3m: Machine learning pipeline synthesis, in: AutoML Workshop at ICML, 2018..

[19] R.S. Olson, I.H. Moore, Tpot A tree-based pipeline optimization tool for automating machine learning, in, Automated Machine Learning, Springer (2019 151–160.

[20] S.N. das Dôres, L. Alves, D.D. Ruiz, R.C. Barros, A meta-learning framework for algorithm recommendation in software fault prediction, in: Proceedings of the 31st Annual ACM Symposium on Applied Computing, 2016, pp. 1486–1491.

[211 R. Vainshtein, A. Greenstein-Messica, G. Katz, B. Shapira, L. Rokach. A hybrid approach for automatic model recommendation, in: Proceedings of the 27th ACM International Conference on Information and Knowledge Management, 2018, pp. 1623–1626.

[22] A. Yakovlev, H.F. Moghadam, A. Moharrer, J. Cai, N. Chavoshi, V. Varadarajan, S.R. Agrawal, S. Idicula, T. Karnagel, S. Jinturkar, et al, Oracle automl: a fast and predictive automl pipeline, Proc. VLDB Endowment 13 (12) (2020) 3166–3180.

[23] Z. Luo, Z. He, J. Wang, M. Dong, J. Huang, M. Chen, B. Zheng, Autosmart: An efficient and automatic machine learning framework for temporal relationa data, in: Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining, 2021, pp. 3976–3984.

[24] R. Kohavi, G.H. John, Automatic parameter selection by minimizing estimated error, Machine Learning Proceedings 1995, Elsevier (1995) 304–312

[25] D.C. Montgomery, Design and analysis of experiments, John Wiley & Sons (2017).

[26] J. Bergstra, Y. Bengio, Random search for hyper-parameter optimization, J. Mach. Learn. Res. 13 (2012) 281–305.

[27] L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, A. Talwalkar, Hyperband: A novel bandit-based approach to hyperparameter optimization, J. Mach. Learn. Res. 18 (1) (2017) 6765–6816.

[28] E. Brochu, V.M. Cora, N. De Freitas, A tutorial on bayesian optimization of expensive cost functions, with application to active user modeling and hierarchical reinforcement learning, arXiv preprint arXiv:1012.2599..

[29] D. Whitley, A genetic algorithm tutorial, Stat. Comput. 4 (2) (1994) 65–85.

[30] K. Swersky, J. Snoek, R.P. Adams, Freeze-thaw bayesian optimization, arXiv preprint arXiv:1406.3896..

[31] J. Snoek, O. Rippel, K. Swersky, R. Kiros, N. Satish, N. Sundaram, M. Patwary, M. Prabhat, R. Adams, Scalable bayesian optimization using deep neura networks, in: International conference on machine learning, 2015, pp. 2171–2180.

[32] K. Kandasamy, K.R. Vysyaraju, W. Neiswanger, B. Paria, C.R. Collins, J. Schneider, B. Poczos, E.P. Xing, Tuning hyperparameters without grad students: Scalable and robust bayesian optimisation with dragonfly, J. Mach. Learn. Res. 21 (81) (2020) 1–27, http://jmlr.org/papers/v21/18-223.html.

[33] L. Hertel, J. Collado, P. Sadowski, J. Ott, P. Baldi, Sherpa: Robust hyperparameter optimization for machine learning, SoftwareX 12 (2020) 100591.

[34] Y. Li, J. Jiang, J. Gao, Y. Shao, C. Zhang, B. Cui, Efficient automatic cash via rising bandits, AAAI (2020) 4763–4771.

[36] D.M. Powers, Evaluation: from precision, recall and f-measure to roc, informedness, markedness and correlation..

[37] T. Fawcett, An introduction to roc analysis, Pattern Recogn. Lett. 27 (8) (2006) 861–874.

[38] L. Xiujuan, S. Zhongke, Overview of multi-objective optimization methods, J. Syst. Eng. Electron. 15 (2) (2004) 142–146.

[39] E. Pinto C. Soares I. Mendes-Moreira Towards automatic generation of metafeatures, in: Pacific-Asia Conference on Knowledge Discovery and Data Mining, Springer, 2016, pp. 215–226.

[40] T.A. Gomes, R.B. Prudêncio, C. Soares, A.L. Rossi, A. Carvalho, Combining meta-learning and search techniques to select parameters for support vector machines, Neurocomputing..

[41] P. Brazdil, C.G.G. Carrier, C. Soares, R. Vilalta, Metalearning: Applications to data mining, Cognitive Technologies..

[42] C. Lazar, J. Taminau, S. Meganck, D. Steenhoff, A. Coletta, C. Molter, V. de Schaetzen, R. Duque, H. Bersini, A. Nowe, A survey on filter techniques for feature selection in gene expression microarray analysis, IEEE/ACM Trans. Comput. Biol, Bioinf, 9 (4) (2012) 1106–1119.

[43] A.G. Karegowda, M. Jayaram, A. Manjunath, Feature subset selection problem using wrapper approach in supervised learning, Int. J. Comput. Appl. 1 (7) (2010) 13–17.

[44] J. Demšar, Statistical comparisons of classifiers over multiple data sets, J. Mach. Learn. Res. 7 (2006) 1–30

[45] V. Mnih, K. Kavukcuoglu, D. Silver, A.A. Rusu, I. Veness, M.G. Bellemare, A. Graves. M. Riedmiller, A.K. Fidieland, G. Ostroyski, et al. Human-level control through deep reinforcement learning, Nature 518 (7540) (2015) 529–533.

[46] L. Yu. H Liu Feature selection for high-dimensional data: A fast correlation-based filter solution, in: Proceedings of the 20th international conference on machine learning (ICML-03), 2003, pp. 856–863.

[47] P.A. Mundra, I.C. Rajapakse, Sym-rfe with mrmr filter for gene selection, IEEE Trans. Nanobiosci, 9 (1) (2009) 31–37