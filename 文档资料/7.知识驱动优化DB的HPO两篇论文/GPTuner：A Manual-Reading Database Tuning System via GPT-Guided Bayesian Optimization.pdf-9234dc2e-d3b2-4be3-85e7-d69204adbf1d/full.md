# GPTuner: A Manual-Reading Database Tuning System via GPT-Guided Bayesian Optimization

Jiale Lao

Sichuan University

solidlao.jiale@gmail.com

Jianping Wang

Northwest Normal University

2022222119@nwnu.edu.cn

Wanghu Chen

Northwest Normal University

chenwh@nwnu.edu.cn

Yibo Wang

Sichuan University

wangyibo.cs@gmail.com

Yunjia Zhang

University of Wisconsin-Madison

yunjia@cs.wisc.edu

Mingjie Tang∗

Sichuan University

tangrock@gmail.com

Yufei Li

Sichuan University

liyufeievangeline@gmail.com

Zhiyuan Cheng

Purdue University

cheng443@purdue.edu

Jianguo Wang

Purdue University

csjgwang@purdue.edu

## ABSTRACT

Modern database management systems (DBMS) expose hundreds of configurable knobs to control system behaviours. Determining the appropriate values for these knobs to improve DBMS performance is a long-standing problem in the database community. As there is an increasing number of knobs to tune and each knob could be in continuous or categorical values, manual tuning becomes impractical. Recently, automatic tuning systems using machine learning methods have shown great potentials. However, existing approaches still incur significant tuning costs or only yield sub-optimal performance. This is because they either ignore the extensive domain knowledge available (e.g., DBMS manuals and forum discussions) and only rely on the runtime feedback of benchmark evaluations to guide the optimization, or they utilize the domain knowledge in a limited way. Hence, we propose GPTuner, a manual-reading database tuning system that leverages domain knowledge extensively and automatically to optimize search space and enhance the runtime feedback-based optimization process. Firstly, we develop a Large Language Model (LLM)-based pipeline to collect and refine heterogeneous knowledge, and propose a prompt ensemble algo rithm to unify a structured view of the refined knowledge. Secondly, using the structured knowledge, we (1) design a workload-aware and training-free knob selection strategy, (2) develop a search space optimization technique considering the value range of each knob, and (3) propose a Coarse-to-Fine Bayesian Optimization Framework to explore the optimized space. Finally, we evaluate GPTuner under different benchmarks (TPC-C and TPC-H), metrics (throughput and latency) as well as DBMS (PostgreSQL and MySQL). Compared to the state-of-the-art approaches, GPTuner identifies better configurations in 16x less time on average. Moreover, GPTuner achieves up to 30% performance improvement (higher throughput or lower latency) over the best-performing alternative.

## PVLDB Reference Format:

Jiale Lao, Yibo Wang, Yufei Li, Jianping Wang, Yunjia Zhang, Zhiyuan Cheng, Wanghu Chen, Mingjie Tang, and Jianguo Wang. GPTuner: A Manual-Reading Database Tuning System via GPT-Guided Bayesian Optimization. PVLDB, 17(8): 1939 - 1952, 2024.

doi:10.14778/3659437.3659449

## PVLDB Artifact Availability:

The source code, data, and/or other artifacts have been made available at https://github.com/SolidLao/GPTuner.

## 1 INTRODUCTION

Modern Database Management Systems (DBMS) expose hundreds of configurable parameters (i.e., knobs) to control their runtime behaviours [37]. The selection of appropriate values for these knobs is crucial to improve DBMS performance, constituting a long-standing challenge within the database community [54]. Given the high dimensionality of the configuration space (e.g., PostgreSQL v14.9 has 346 knobs), and the inherent heterogeneity of these knobs (due to their continuous and categorical domains), database administrators (DBAs) encounter substantial difficulties in identifying promising configurations tailored to specific query workloads. The magnitude of this challenge becomes even more pronounced in the cloud environment, where the underlying physical configurations can significantly vary among distinct DBMS instances [38].

To reduce the manual tuning efforts of DBAs, state-of-the-art approaches automate the knob tuning via Machine Learning (ML) techniques, including Bayesian Optimization [8, 14, 23, 53, 63, 64] and Reinforcement Learning [6, 26, 50, 61]. These ML-based tuning systems follow the main concept of “trial and error” to explore the configuration space iteratively, balancing between the exploration of unseen regions and the exploitation of known space.

While these methods do possess the potential to reach wellperforming knob configurations eventually, they still incur significant tuning costs [22, 23]. Previous studies [6, 62, 63] have revealed that state-of-the-art systems still require hundreds to thousands iterations to reach an ideal configuration, with each iteration taking minutes or more to execute the target workload. Such high tuning costs stem from their inefficiency in handling: (1) the large number of knobs that requires tuning, and (2) the wide search space of possible values for each knob. For the first difficulty, most approaches either select a fixed subset of knobs [6, 8, 14, 22, 61, 69], sacrificing the flexibility to choose workload-relevant knobs, or execute workloads numerous times to identify important knobs [21, 53, 62], which is resource-intensive. Regarding the second difficulty, most approaches use the default value ranges provided by DBMS vendors [6, 8, 14, 23, 26, 53, 61, 63, 64]. However, the default value ranges are excessively broad for flexibility, which complicates the tuning process and introduces the risk of system crashes [38, 54].

Table 1: Tuning Knowledge Utilization

<table><tr><td>Knob</td><td>shared_buffers</td><td>random_page_cost</td></tr><tr><td>Default Range</td><td>[0.125MB, 8192 GB]</td><td> $[0, 1.79769 \times 10^{308}]$ </td></tr><tr><td>Guidance</td><td>“shared_buffers” can be 25% of the RAM but no more than 40% ... [39]</td><td>“random_page_cost” can be 1.x if disk has a speed similar to SSDs ... [41]</td></tr><tr><td>DBA</td><td>The machine has a 16 GB RAM. Thus we can set “shared_buffers” from 16 GB × 25% = 4 GB to 16 GB × 40% = 6.4 GB.</td><td>The machine uses SSDs as disks. Thus we can set “random_page_cost” to a value from 1.0 to 2.0.</td></tr><tr><td>Improved Range</td><td>[4 GB, 6.4 GB]</td><td>[1.0, 2.0]</td></tr></table>

In contrast to ML-based tuning approaches that adjust the DBMS solely based on performance statistics, human DBAs often rely on domain knowledge for tuning (e.g., DBMS manuals and discussions from DBMS forums). Unlike performance statistics, external domain knowledge directly reveals tuning hints, including the important knobs and typical value ranges for each knob. First, there are discussions on which knobs significantly impact DBMS performance. For instance, in web forums like Hacker News, it is commonly mentioned that parallel knobs (e.g., “max\_parallel\_workers\_per\_gather”) are crucial for OLAP workloads, while I/O-related knobs (e.g., “max\_wal\_size”) are important for OLTP workloads [17]. Second, there are typical value ranges summarized for knobs. Table 1 provides two examples of extracting improved value ranges from natural language tuning guidance. For knob “shared\_buffers”, instead of using the default value range [0.125 MB, 8192 GB], the improved value range can be [4 GB, 6.4 GB] since the guidance suggests setting the value between 25% and 40% of the RAM (on a machine with 16 GB of RAM). For knob “random\_page\_cost”, we can try out value range [1.0, 2.0] rather than $\left[ 0 , 1 . 7 9 7 6 9 \times 1 0 ^ { 3 0 8 } \right]$ if the machine uses SSDs as disks. We can observe that these hints are highly valuable in reducing the search space of ML-based methods and thus expedite convergence and achieve better performance.

Therefore, to mitigate the high tuning costs of ML-based techniques, it is desirable to design a knob-tuning system leveraging domain knowledge to enhance the optimization process. However, this is non-trivial for the following challenges. C1. It is challenging to unify a structured view of the heterogeneous domain knowledge while balancing a trade-off between cost and quality. Domain knowledge typically comes in the form of DBMS manuals and discussions on the web forums. To leverage such knowledge in the ML-based techniques, we need to transfer it into a unified machine-readable format (i.e., structured data). However, preparing such a structured view involves a complex and lengthy workflow: data ingestion, data cleaning, data integration and data extraction [35], and existing approaches cannot meet our trade-off between cost and quality. They either demand domain specific training [44], which is more complicated in our scenario since it requires expert knowledge to annotate DBMS tuning knowledge, or they rely on strong assumptions that lack flexibility (e.g., focusing on specific document format) [12, 30, 31]. C2. Even with the prepared structured knowledge, we lack a way to integrate the knowledge into the optimization process. The inherent design of optimization algorithms like Bayesian Optimization [45] and Reinforcement Learning [18] does not support the integration of external domain knowledge directly, necessitating extensive modifications to their standard workflows. For approaches that manually summarize static rules from domain knowledge, the resulting rules cannot capture the nuances of all workloads, and the updates of environments can make them out of date [10, 24]. To address the challenges above, we propose GPTuner, a manualreading database tuning system that leverages domain knowledge automatically and extensively to enhance the optimization process.

![](images/35c073be258f09631e1d0f80e76dac32c8cdf62ac0215eed48e8f2f50968ff7d.jpg)

<details>
<summary>line chart</summary>

| Iteration | GPTuner | DB-BERT |
| --------- | ------- | ------- |
| 0         | 1.50    | 1.50    |
| 20        | 0.80    | 1.00    |
| 40        | 0.75    | 0.95    |
| 60        | 0.72    | 0.93    |
| 80        | 0.70    | 0.92    |
| 100       | 0.68    | 0.90    |
</details>

(a) TPC-H Benchmark

![](images/49621062ea0d807bf11bbe9151c809ec259a6da40713ee01af5368f1ce1137a2.jpg)

<details>
<summary>line chart</summary>

| Iteration | GPTuner | DB-BERT |
| --------- | ------- | ------- |
| 0         | 2900    | 2900    |
| 20        | 3200    | 3100    |
| 40        | 3250    | 3150    |
| 60        | 3275    | 3175    |
| 80        | 3285    | 3185    |
| 100       | 3290    | 3190    |
</details>

(b) TPC-C Benchmark  
Figure 1: GPTuner vs. DB-BERT

Facing the challenge C1, we develop a Large Language Model (LLM)-based pipeline to collect and refine heterogeneous knowledge, and propose a prompt ensemble algorithm to unify a structured view of the refined knowledge. In light of the brittle nature of LLM and its inevitable hallucination problem (see Section 3 for more details), we design an LLM-based pipeline incorporating two error correction mechanisms (i.e., step 2 is a filter of step 1 and step 4 is both an evaluator and a rewriter of step 3). First, we prepare heterogeneous tuning knowledge from various resources (data ingestion). Second, we filter out noisy knowledge (data cleaning). Third, we summarize the multi-source knowledge by handling the possible conflict in a priority way (data integration). Fourth, we ensure the summarization result is factually consistent with source contents (data correction). Finally, we develop a prompt ensemble algorithm to construct a structured view of the knowledge (data extraction).

Regarding the challenge C2, we use the structured knowledge to (1) design a workload-aware and training-free knob selection strategy, (2) develop a search space optimization technique considering the value range of each knob, and (3) propose a novel knowledge-based optimization framework to explore the optimized space. Before the tuning process, we optimize the search space in terms of the space dimensionality and the values in each dimension. For space dimensionality, we leverage the text analysis ability of LLM to simulate the knob selection process of DBAs, considering the characteristics of DBMS, workload, specific query and knob dependencies. For values in each dimension, we discard meaningless regions, highlight promising space and take special situations into consideration. Next, we develop a novel Coarse-to-Fine Bayesian Optimization Framework. At first, since it is non-trivial to reduce the size of search space while still retaining the potential for optimal results [16], we seek help from domain knowledge to carefully design two search spaces of different granularity. Next, the two spaces are explored sequentially by BO from coarse granularity to fine granularity, with a bootstrap technique to serve as a bridging mechanism. This framework balances between the efficiency of coarse-grained search and the thoroughness of fine-grained search.

We are aware of only one work DB-BERT [50] that utilizes a pretrained language model to read manuals and uses the mined hints to guide a reinforcement learning algorithm. It exhibits rapid convergence as it benefits from the information gained via text analysis. However, it only yields sub-optimal performance since it utilizes the domain knowledge narrowly and suffers from the inadequate exploration of search space. GPTuner tackles these limitations and thus achieves faster convergence and better performance improvement. As shown in Figure 1, GPTuner significantly outperforms DB-BERT on two representative benchmarks (TPC-H and TPC-C) with different optimization objectives (latency and throughput). It is important to note that GPTuner is a distinct approach compared to DB-BERT, and its efficacy does not stem from simply substituting the language model. We verify this by replacing the BERT model in DB-BERT with GPT-4 and compare it with GPTuner again. More details are provided in Section 2.3.

We compare GPTuner against DB-BERT and other state-of-theart approaches that do not use text as input. We consider different benchmarks (TPC-C and TPC-H), metrics (throughput and latency), and DBMS (PostgreSQL and MySQL). GPTuner identifies better configurations in 16x less time on average, achieving up to 30% performance improvement over the best-performing alternative. In addition to performance comparison, we manually prepare and open-source two datasets1, and conduct experiments to evaluate GPTuner’s robustness and scalability. Moreover, we discuss and present the overheads introduced in GPTuner using different language models. In summary, we make the following contributions:

• We propose GPTuner, a novel manual-reading database tuning system that leverages domain knowledge automatically and extensively to enhance the knob tuning process.  
• We develop an LLM-based pipeline to collect and refine domain knowledge, and propose a prompt ensemble algorithm to unify a structured view of the refined knowledge.  
• We design a workload-aware and training-free knob selection strategy, develop an optimization method for the value range of each knob, and propose a Coarse-to-Fine Bayesian Optimization framework to explore the optimized space.  
• We open-source the built domain knowledge for PostgreSQL and MySQL, two datasets for the evaluation of LLM, to enable the further study within the database community.  
• We conduct experiments and costs analysis to evaluate the effectiveness, scalability and robustness of GPTuner.

## 2 BACKGROUND AND RELATED WORK

## 2.1 Database Knob Tuning

DBMS expose tens to hundreds of configurable knobs to control their runtime behaviours [54]. The DBMS knob tuning problem is to select an appropriate value for each knob to optimize the DBMS performance (e.g., throughput or latency) on a certain workload (e.g., a workload is a set of SQL statements). Formally, given a set of configurable knobs $\theta _ { 1 } , \ldots , \theta _ { n }$ along with their domains $\Theta _ { 1 } , . . . , \Theta _ { n } .$ , the configuration space is defined as $\Theta = \Theta _ { 1 } \times \cdot \cdot \cdot \times \Theta _ { n } .$ . We want to find a configuration ${ \boldsymbol { \theta } } ^ { * } \in { \boldsymbol { \Theta } }$ to maximize DBMS performance $f \colon$

$$
\boldsymbol {\theta} ^ {*} = \underset {\theta \in \boldsymbol {\Theta}} {\arg \max} f (\theta) \tag {1}
$$

Finding an optimal solution for this problem is challenging. Firstly, there are hundreds of knobs to tune in DBMS. Secondly, the knobs themselves vary widely – some have continuous numerical values, while others are categorical, making the problem even more complicated since it is hard to model heterogeneous space. Three kinds of approaches are proposed: heuristic-based, Bayesian Optimization (BO)-based [45] and Reinforcement Learning (RL)-based [18].

• Heuristic-based. Rule-based methods rely on manually created rules to explore the space in a predefined way [10, 24]. Searchbased methods explore the space according to several heuristics (e.g., avoid to revisit explored regions and explore nearby regions to improve the current optimum) [4, 69].

• BO-based. BO-based methods [8, 14, 23, 53, 63, 64] follow the generic BO framework to search for an optimal configuration: (1) fitting a probabilistic surrogate model to map the relation between knob configuration and DBMS performance, (2) selecting the next configuration that maximizes acquisition function.

• RL-based. RL-based methods explore search space with a trialand-error strategy. The essence is to balance between exploring unexplored space and exploiting known regions, which is achieved by the interactions between an agent (e.g., neural network) and the target environment (e.g., DBMS) [6, 26, 52, 57, 61].

Performance Comparison. According to [62], a BO-based method, Sequential Model-based Algorithm Configuration (SMAC) [28] yields the best performance since it is efficient in modeling the heterogeneous search space. We view it as the current state-of-theart that does not take text as input and aim to improve it further.

## 2.2 Language Models

The field of Natural Language Processing (NLP) has seen great progress with the advent of LLM. Notably, ChatGPT [32] and GPT-4 [36] have demonstrated great prowess across a wide range of tasks. The impact of LLM extends beyond the scope of NLP to the database community, experiencing a surge in the adoption of LLM to enhance DBMS, including data profiling [34, 49, 65], code generation [9, 43, 51, 59], workload analysis [19, 47, 56] and tablebased question answering [20, 58, 66]. When using LLM, there are three typical choices: (1) training a model from scratch, (2) fine-tuning an existing model, and (3) using a pre-trained model without parameter modifications. The first two options require a relatively large amount of resources, including hardware resources and training data. Given the impressive in-context learning ability

![](images/15767e7cc17202ef9a56897f1532ea3d2c701ad74b56113287da2e007e83368d.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph TD
  A["Domain Knowledge"] --> B["Naive use of LLM is inadequate"]
  B --> C["How to utilize structured domain knowledge?"]
  C --> D["Important Knobs Extraction"]
  D --> E["DBA"]
  D --> F["LLM"]
  D --> G["defective"]
  G --> H["wrong"]
    
    subgraph Domain Knowledge
  I["Hacker News"] --> J["Shared_buffers and work_mem are crucial for most workloads. Write-heavy OLTP benefits from WAL (eg. max_wal_size) and autovacuum adjustments. Read-only OLAP workloads see gains from Postgres' parallel settings (max_parallel_workers_per_gather)."]
  K["POSTGRESQLCO.NF"] --> L["Knob: random_page_cost Set it to 1.x (e.g.&quot;1.2&quot;) if your disk technology has a random access profile similar to that of SSDs."]
  M["PostgreSQL Manual"] --> N["Knob: effective_io_concurrency This setting controls concurrent disk I/O operations in PostgreSQL. Raising it increases parallel I/O requests per session. Valid range: 1 to 1000 or zero to disable asynchronous I/O."]
        O["Knowledge from web forums, manuals ..."]
    end
    
    subgraph Structured Domain Knowledge
        P["d.f.t./s.g.t. d.f.t./s.g.t. s.g.t. special min | previous approach ✓ | ideal approach ✓ | specific X | ✓ |<br>        Q[✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        R["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        S["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        T["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        U["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        V["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        W["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        X["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        Y["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        Z["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AA["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AB["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AC["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AD["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AE["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AF["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AG["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AH["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AI["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AJ["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AK["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AL["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AM["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AN["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
        AO["✓"] | ✓ | ✓ | ✓ | ✓ | ✓ |
  AP["✓"] --> AQ["No valid"]
    end
```
</details>

\* “s.g.t. ” means “suggested” and “d.f.t.” means “default”, “o” means some approach handles this value manually

Figure 2: Motivating Example

of GPT-4, we have chosen the third option and use GPT-4 as our default model unless noted otherwise.

Table 2: Comparison between DB-BERT and GPTuner

<table><tr><td>Criterion</td><td>DB-BERT</td><td>GPTUNER</td></tr><tr><td>Language Model</td><td>BERT</td><td>GPT-4</td></tr><tr><td>Workload-Aware Knob Selection</td><td>no</td><td>yes</td></tr><tr><td>Fine-Tuning</td><td>yes</td><td>no</td></tr><tr><td>Filter Noise</td><td>no</td><td>yes</td></tr><tr><td>Space Type</td><td>Discrete</td><td>Heterogeneous</td></tr><tr><td>Optimization Algorithm</td><td>Reinforcement Learning</td><td>Coarse-to-Fine BO</td></tr><tr><td>Considered Knowledge</td><td>Suggested Value</td><td>Suggested Value Bound Constraint Special Cases</td></tr></table>

## 2.3 Enhancing DBMS Knob Tuning with LMs

With the vast corpus of tuning guidance available on the internet or provided by DBMS vendors, language models can be harnessed to “read the manual” and provide structured tuning hints to enhance the knob tuning approaches. As the state-of-the-art LM-enhanced tuning approach, DB-BERT [50] models the tuning process as a series of “multiple choice question answering problem”, and uses Reinforcement Learning to fine-tune a pre-trained BERT model to answer these problems. While DB-BERT converges fast as it benefits from the text analysis, it only yields sub-optimal performance. We summarize the main differences between GPTuner and DB-BERT in Table 2. Please refer to our technical report [1] for more details.

## 3 MOTIVATION

M1: ML-based methods still incur significant tuning costs. State-of-the-art ML-based tuning methods require hundreds to thousands of iterations to reach a good DBMS knob configuration.

Such high tuning expenses stem from the inefficiency of runtime feedback-based optimization algorithms. Specifically, the feedback information is limited (i.e., a few benchmark runs cannot provide a complete picture of the DBMS performance under all conditions) and unstable (i.e., DBMS performance is not guaranteed to improve after each step of knob tuning). Given such weak feedback, it takes a substantial number of observations for ML models to have sufficient confidence in predictions, especially when the space is complex.

M2: Domain knowledge helps, but not well-exploited. Extensive tuning knowledge has continually accumulated in the form of natural language and such knowledge is invaluable. As shown in Figure 2 (left part), we can identify which knobs are worth tuning and gain insights of the typical value settings for knobs (e.g., suggested values to try, range constraint and special values). However, such wisdom seems exclusive to DBAs. There are approaches that utilize the static rules summarized by DBAs to tune DBMS. Unfortunately, these rules cannot capture the nuances of all workloads, and the updates of environments can make these rules out of date. M3: LLM is a notable step forward, but not adequate yet. While it is acknowledged that domain knowledge is useful, such wisdom is considered inaccessible to machines due to the barriers in natural language understanding. Recently, the advent of LLM makes it possible to leverage such knowledge since we can utilize LLM to transfer the knowledge into a machine-readable format (e.g., structured data like JSON and relational table). However, this process is challenging. First, since domain knowledge typically comes in the form of DBMS documents and discussions from forums, it involves a complex and lengthy workflow to process such heterogeneous and noisy knowledge: data ingestion, data cleaning, data integration and data extraction. Second, the brittle nature of LLM (i.e. small modifications to the prompt can cause large variations in the outputs) and the hallucination problem of LLM (i.e., LLM generates answers that seem correct but are factually false) make it even more pronounced. For instance, as shown in Figure 2 (middle part), LLM can generate contents that are defective and even wrong.

![](images/0972439340a42fec421e2ec68ec855192b45cad3a340cf07ba6366a59995971f.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph TD
  A["GPT-4 Manual Web"] --> B["Client"]
  B --> C["① User Request"]
  B --> D["Target Workload"]
  B --> E["DBMS"]
  B --> F["Optimization Objective"]
  B --> G["⑦ System Output"]
  B --> H["Knob Configuration"]
    
  I["② Knowledge Preparation"] --> J["Tuning Lake"]
  J --> K["Knob: tmp_table_size"]
  J --> L["Knob: binlog_cache_size"]
  J --> M["Knob: shared_buffers"]
  J --> N["PARAMETER INFO"]
  J --> O["DESCRIPTION"]
  J --> P["&quot;shared_buffers&quot; can be 25% of the RAM but no more than 40%...."]
    
  Q["③ Knowledge Structuralization"] --> R["Structured Knowledge"]
  R --> S["knob"]
  R --> T["special_value"]
  R --> U["s.g.t.min"]
  R --> V["suggested_value"]
  R --> W["s.g.t.max"]
    
  X["④ Knowledge-Based Search Space Optimizer"] --> Y["⑤ Range Optimization"]
  Y --> Z["Region discard"]
  Y --> AA["Tiny feasible space"]
  Y --> AB["Virtual knob extension"]
    
  AC["Knowledge-Based Config Recommender"] --> AD["Fine Stage"]
  AC --> AE["Coarse Stage"]
    
  AF["⑥ Bayesian Optimization"] --> AG["Work_mem"]
  AF --> AH["jit × huge_pages"]
  AF --> AI["wal_buffers trace_sort × ......"]
    
  AJ["Knowledge Handler"] --> AK["knob name.json"]
  AJ --> AL["'suggested_values': 'min_value': 'max_value': 'special_value': ...'"]
    
  AK --> AM["random_page_cost null -1 null null null"]
    
  AK --> AN["wal_buffers max_connections shared_buffers"]
    
  AK --> AO["1.0 64 KB 48 27.5 GB"]
    
  AK --> AP["1.2 | | | 16 MB 120 44 GB"]
    
  AQ["Structured Knowledge"] --> AR["knob"]
  AQ --> AS["special_value"]
  AQ --> AT["s.g.t.min"]
  AQ --> AU["suggested_value"]
  AQ --> AV["s.g.t.max"]
    
  AW["⑦ System Output"] --> AX["Work_mem huge_pages wal_buffers"]
    
  AY["GPTUNER"] --> AZ["Client"]
```
</details>

Figure 3: System Overview of GPTuner

M4: The lack of a knowledge-aware optimization framework. To the best of our knowledge, no DBMS tuning framework considers structured knowledge. Algorithms like BO and RL do not support the integration of external knowledge directly, necessitating extensive modification to their standard workflows. The only information that can be used is the range constraint. However, there is much more useful information available (e.g., suggested values and special values). We present some simple ideas to utilize these values in Figure 2 (right part). Unfortunately, such naive ideas cannot serve as an effective solution, especially in the context of knob tuning where the problem is proven to be NP-hard [46].

Outline. To address the high tuning costs incurred in ML-based approaches (M1), we propose leveraging the invaluable but not well-exploited domain knowledge to enhance their efficiency (M2). However, this process is non-trivial and challenging, due to the limitations of LLM (M3) and the lack of a knowledge-aware optimization framework (M4). Therefore, we make the following technical contributions. To handle M3, we develop (1) an LLM-based pipeline with two error correction mechanisms in Section 5.1, (2) a prompt ensemble algorithm in Section 5.2. To address M4, we develop (3) an LLM-based knob selection strategy in Section 6.1, (4) three range optimization techniques in Section 6.2, and (5) a Coarse-to-Fine Bayesian Optimization Framework in Section 7. Finally, we use an ablation study to reveal the benefit of each module in Section 8.6.

## 4 OVERVIEW OF GPTUNER

Workflow. GPTuner is a manual-reading database tuning system to suggest satisfactory knob configurations with reduced tuning costs. Figure 3 presents the tuning workflow that involves seven steps. ❶ User provides the DBMS to be tuned (e.g., PostgreSQL or MySQL), the target workload, and the optimization objective (e.g., latency or throughput). ❷ GPTuner collects and refines the heterogeneous knowledge from different sources (e.g., GPT-4, DBMS manuals and web forums) to construct Tuning Lake, a collection of DBMS tuning knowledge. ❸ GPTuner unifies the refined tuning knowledge from Tuning Lake into a structured view accessible to machines (e.g., JSON). ❹ GPTuner reduces the search space dimensionality by selecting important knobs to tune (i.e., fewer knobs to tune means fewer dimensions). ❺ GPTuner optimizes the search space in terms of the value range for each knob based on structured knowledge. ❻ GPTuner explores the optimized space via a novel Coarse-to-Fine Bayesian Optimization framework, and finally ❼ identifies satisfactory knob configurations within resource limits (e.g., the maximum optimization time or iterations specified by users).

Components. GPTuner consists of three components: Knowledge Handler, Knowledge-Based Search Space Optimizer and Knowledge-Based Configuration Recommender and they work as follows:

Knowledge Handler. Knowledge Handler uses a DBMS tuning knowledge-oriented data pipeline to unify a structured view of the heterogeneous domain knowledge. At first, we propose an LLMbased pipeline to balance between cost and quality in Section 5.1. Next, we propose an LLM-based Prompt Ensemble Algorithm to transfer the refined knowledge into a structured format such that it can be utilized by machines in Section 5.2.

Knowledge-Based Search Space Optimizer. The optimizer optimizes the search space from two aspects. Firstly, it reduces the size of the search space in terms of dimensionality. Specifically, we propose a workload-aware and training-free approach to select important knobs in Section 6.1. Secondly, we optimize the search space by focusing on the value range of each knob. We propose Region Discard, Tiny Feasible Space and Virtual Knob Extension methods to discard meaningless regions, highlight promising space and handle special situations, respectively (Section 6.2).

Knowledge-Based Configuration Recommender. The recommender uses a novel Coarse-to-Fine BO Framework to compute optimal configurations. In the first stage, BO only explores a discrete subspace of the whole heterogeneous space. This subspace is small in size but promising to contain good configurations since we generate it based on the reliable domain knowledge. In the next stage, in order to avoid the overlooking problem of coarse-grained search (i.e., it is inevitable to lose some useful configurations for any space reduction technique), BO explores the heterogeneous space thoroughly with the optimizations in Section 7. After the two stages, the recommender outputs the best-performing knob configurations found within the budget limits specified by users.

## 5 KNOWLEDGE HANDLER

## 5.1 Knowledge Preparation

The Knowledge Preparation task is to collect tuning knowledge from various resources (data ingestion), filter out noisy contents (data cleaning), summarize the legal parts (data integration) and make sure the summarization is factual consistent with source contents (data correction). We provide a running example in our technical report [1] and a demonstration [25] for ease of understanding. The ultimate output is a Tuning Lake defined as follows:

Definition 1 (Tuning Lake). Tuning Lake $\mathcal { L } = \{ d _ { 1 } , d _ { 2 } , . . . d _ { n } \}$ is a set of ?? texts, where ?? is the number of configurable knobs and $d _ { i }$ is the natural language tuning knowledge for ??-th knob. For example, “set shared\_buffers to 25% of the RAM” (denoted as $d _ { i } )$ is the tuning knowledge for knob “shared\_buffers” (the ??-th knob).

Step 1: Extracting knowledge from LLM. Except for the common tuning knowledge sources (e.g., manuals and web contents), we propose utilizing LLM as a knowledge source as well. Since GPT is trained on a vast corpus related to database [3], GPT itself is an informative manual and allows us to retrieve the knowledge through prompt. In practice, we surprisingly find that GPT can give reasonable suggestions that are not included in the manuals. Such suggestions come from web contents summarized by DBAs and were used as training data for GPT. Since it is impossible to provide all web contents to any system and GPT already knows much of it, it is reasonable to use GPT as a complementary source of knowledge. In case that GPT gives nonsense suggestions, we utilize LLM to handle such abnormal situation in the next step.

Step 2: Filtering noisy knowledge. The tuning knowledge comes from various sources and its quality cannot be guaranteed. Thus we filter out noisy knowledge by modeling this process as a “binary classification problem” and utilize LLM to solve it. We provide LLM with the candidate tuning knowledge for a knob and an official system view for this knob (e.g., pg\_settings from PostgreSQL and information\_schema from MySQL). Moreover, we give a few examples in the prompt to utilize the in-context learning ability of LLM [11]. LLM evaluates whether the tuning knowledge conflicts with the system view and we discard any knowledge that does conflict.

Step 3: Summarizing knowledge from various resources. There can be multiple tuning knowledge for a knob. While such tuning guidance obeys the official system view (Step 2), they could conflict with each other $( \mathrm { e . g . }$ , different manuals provide distinct recommended values for the same knob). We handle this by manually setting priority for each information source based on its reliability. For example, official manuals are authoritative and thus have the highest priority, while

LLM has the lowest priority due to its hallucination problem. We summarize the non-contradictory guidance and delete the content with low priority for the contradictory parts.

Step 4: Checking factual inconsistency. In the last step, the summary task is completed by LLM and the generated summaries may be factually inconsistent $( { \mathrm { i . e . } }$ , the summary includes information that does not appear in the source contents or even contradicts it [55]). Since GPT outperforms previous methods as a factual inconsistency evaluator [32], we utilize GPT to check this inconsistency. For each knob, the summarization and the source contents are included in prompt for GPT to determine whether there is an inconsistency. If an inconsistency is detected, GPT is prompted to recreate the summarization. This newly generated summary, along with its source contents, are once again provided to GPT. This process is repeated until GPT identifies no errors, producing the final summarization. Robustness Study. It is important to note that the hallucination problem still remains a challenge in the NLP field, and thus we propose two error correction mechanisms (i.e., step 2 and 4 are designed to correct step 1 and 3, respectively) to minimize such impact as much as possible. To quantify their reliability, we manually prepare and open-source two datasets, and conduct experiments to measure the effectiveness of the two mechanisms. Moreover, we study the effect of domain knowledge quality (e.g., outdated and incorrect knowledge), and the LLM ability on GPTuner’s tuning performance. More details are provided in Section 8.4.

## 5.2 Knowledge Transformation

In this section, we build a structured view (namely Structured Knowledge) of the Tuning Lake such that it can be utilized by ML. Formally,

Definition 2 (Structured Knowledge). Structured Knowledge S maintains a structured view $s _ { i }$ for each tuning knowledge $d _ { i }$ from Tuning Lake $\mathcal { L } ,$ where $s _ { i }$ is defined by a set of attributes $A \ =$ $\{ a _ { 1 } , a _ { 2 } , . . . , a _ { n } \} ~ ( \mathrm { e . g . } , a _ { 1 } = s u g g e s t e d _ { - }$ ????????????) with corresponding values $V = \{ v _ { 1 } , v _ { 2 } , \ldots , v _ { n } \} ( { \mathrm { e . g . } } , v _ { 1 } = 4 G B )$ .

• Determining the Attributes. In the context of DBMS knob tuning, we primarily consider four types of attributes: suggested\_values, min\_value, max\_value and special\_value. Firstly, the most typical hint to consider is the recommended values for a knob since they performed well in the past practice and can serve as good starting points for new scenario. Secondly, we take into account the minimum and maximum values suggested in the tuning knowledge. This is because the default value ranges provided by DBMS vendors are excessively broad, complicating the optimization process (e.g., there will be a large number of values whose effect on the DBMS performance is unknown and this means ML models require much more iterations to converge to good configurations) and introducing the risk of system crashes (e.g., set memory-related knobs to a value higher than the available RAM can crash the DBMS). Finally, there are knobs with “special values” and these values are hard to be modeled by ML methods since they lead to distinct behaviours of DBMS. Thus we use special\_value to handle such special situations. The techniques to utilize these values are detailed in Section 6.2.

• Determining the Attribute Values. Extracting specific knob values for certain attributes from given texts is challenging due to the brittle nature of LLM (i.e., small modifications to the prompt can cause large variations in the LLM outputs [27]). Since it is useful to acquire a more reliable result by aggregating multiple imperfect but effective results [5, 42], we develop a Prompt Ensemble Algorithm to determine the attribute values effectively. Specifically, it involves three steps: modeling the extracting task as a Natural Language Problem such that it can be answered by LLM, varying the prompts to prepare multiple results, and aggregating these results to produce the final result:

Step 1: we model the transformation task as a series of information extraction problems. At first, we decompose the transformation task into two subtasks of extracting (1) suggested\_values, min\_value, max\_value and (2) special\_value, respectively. We tackle special\_value separately because special\_value has its own context, which will be discussed in Section 6.2. Next, we prepare the prompt for each subtask. The {????????????\_????????????} is a placeholder to be determined by task type (e.g., it is replaced with the definition of special values if we want to extract special\_value from the {??????????????????}). We also include examples in the prompt to utilize the in-context learning of LLM.

Step 2: we vary the prompts by changing the examples provided for few-shots learning. We manually prepare ?? examples and store them in an Example Pool. Then we randomly sample ?? examples for each prompt (?? ≤ ??). Specifically, we manually prepare 10 examples (?? = 10) since 10 examples are empirically good enough to meet the diversity requirement of ensemble algorithms [2]. More examples can be added if domain experts are available. Regarding the ??, more sampled examples might provide better results. However, this leads to a longer prompt with more tokens to be processed, subsequently resulting in longer processing time and higher monetary costs. Moreover, since too many examples might lead to long-context errors, we select ?? = 3 as suggested in [5].

Step 3: we aggregate the results via a majority vote strategy. LLM generates a candidate JSON for each prompt and we aggregate the results by taking an Element-Wise Majority Vote strategy, where Element refers to our target attribute. For each attribute, we rank the values extracted based on occurrence frequency and choose the value of the highest frequency as the final result for that attribute. The resulting JSON is stored in the Structured Knowledge S.

## 6 SEARCH SPACE OPTIMIZER

## 6.1 Dimensionality Optimization

In this section, we identify knobs that have a significant impact on the DBMS performance and only tune these important knobs.

Motivation. While there are hundreds of knobs in DBMS (e.g. PostgreSQL v14.9 has 346 knobs), not all of them significantly impact DBMS performance, and it is infeasible to take all knobs into account due to the curse of dimensionality. Therefore, we only select important knobs to tune. Recent studies have shown that tuning a small number of knobs is enough to yield near-optimal performance while significantly reducing tuning costs [21, 54]. Existing approaches rely on ML-based algorithms to select important knobs and this requires hundreds to thousands of evaluations on DBMS under different workloads and configurations [21, 53, 62]. Differently, DBAs seek help from manuals to select which knobs are worth tuning and this yields better performance than ML-based algorithms [54]. However, it takes significant burden for DBAs to handle hundreds of knobs. Thus, we hope to remove the tedious burden by proposing a workload-aware and training-free approach via LLM. Specifically, we prompt LLM to simulate DBA’s empirical judgement in real-world scenarios by considering the four factors:

(1) System-Level selects knobs based on the specific DBMS product. After years of tuning practice, it is empirically known which knobs are important for a certain DBMS product. For instance, it is widely discussed that we can gain substantial performance improvement by tuning “shared\_buffers” and “max\_wal\_size” from PostgreSQL, “innodb\_buffer\_pool\_size” and “innodb\_log\_file\_size” from MySQL [54]. More importantly, we find such wisdom is included in the corpus of GPT-4 [36] and we can extract it by prompting GPT-4 to recommend knobs to tune based on the DBMS product.

(2) Workload-Level selects knobs based on the workload type. The workload type is informative for selecting important knobs since different workload types have distinct requirements on DBMS resources, which are regulated by knobs. For example, one typical scenario for OLTP workload is I/O-intensive, where write operations compete for the limited disk I/O. Thus we should consider disk-related knobs like “effective\_io\_concurrency”. For analytical queries from OLAP workload, we should tune planning-related and system resource-related knobs to handle their complex structure and resource-intensive nature [67].

(3) Query-Level selects knobs based on the bottleneck of queries. It is useful for DBAs to delve into the execution plan of the timeconsuming and frequently executed queries, where an experienced DBA can diagnose performance bottlenecks and focus on related knobs. Equipped with the analysis ability of LLM [68], we can include the execution plan in the prompt such that LLM can choose the bottleneck-aware knobs. For example, if LLM detects “Sequential Scan” in the execution plan and the target table contains a large number of rows, LLM will recommend adjusting scan-related knobs like “random\_page\_cost” since it influences the PostgreSQL query planner’s bias towards index scans or sequential scans.

(4) Knob-Level complements interdependent knobs to a given target knob set. One important reason why ML techniques outperform DBA is that they can handle the dependencies between knobs [54]. However, if the given knob set contains the important knobs but excludes the interdependent knobs, such ability is wasted. Since many dependencies are explicitly mentioned in the manuals, we can leverage the text analysis ability of LLM to read the manuals and capture such knobs. For example, the official PostgreSQL document suggests “Larger settings for ‘shared\_buffers’ usually require a corresponding increase in ‘checkpoint\_segments’ ” [40], indicating that we should consider the two knobs at the same time.

Based on the above four factors, we develop the LLM-based Knob Selection as Algorithm 1. It aspires to utilize LLM F to select important knobs T from the Knob Set K for a DBMS D under a specific workload W. The algorithm starts by preparing a configurable knob set C, which excludes knobs related to debugging, security and path-setting (Line 1). Next, it selects knobs from four different levels: System Level, Workload Level, Query Level and Knob Level. In the System Level Selection, knobs hugely influencing the DBMS performance are identified, producing the set $C _ { s }$ (Line 2). During the Workload Level Selection, we provide LLM with the type of the workload (e.g., OLTP or OLAP) and the optimization target (e.g., throughput or latency) to prepare knob set $C _ { w }$ (Line 3). The Query Level Selection delves into each query $q _ { i }$ within the workload (Line 4-9). Specifically, the execution plan $\varepsilon _ { i }$ of each query is retrieved, and LLM F extracts influential knobs set $C _ { q }$ by diagnosing the performance bottlenecks of each query and identifying knobs related to the bottleneck. Finally, we leverage LLM F to replenish interdependent knobs to the union of $C _ { s } , C _ { w }$ and $C _ { q } ,$ resulting in the final Target Knob Set T (Line 10).

Algorithm 1: LLM-based Knob Selection  
Input: Knob Set K; LLM F; DBMS D; Workload W;
Tuning Lake L.
Output: Target Knob Set T.
1 Configurable Knob Set C ← FILTER(K);
// Filter out knobs that are related to debugging, security and path-setting
System Level Selection:
2 Cs ← F(C, D);
Workload Level Selection:
3 Cw ← F(C, W);
Query Level Selection:
4 Cq ← ∅;
5 for query qi in W do
6    Ei ← EXECUTE(D, qi);
    // Get execution plan for query qi from D
7    Cqi ← F(C, E);
8    Cq ← Cq ∪ Cqi;
9 end
Knob Level Selection:
10 Target Knob Set T ← F(L, Cs ∪ Cw ∪ Cq);
11 return T;

## 6.2 Range Optimization

In this section, given each knob’s unique semantics and associated tuning knowledge, we optimize the value range for each knob.

Region Discard. We utilize min\_value and max\_value to discard some regions for the following cases. (1) The regions are unlikely to result in promising performance. For knob “random\_page\_cost”, the value range regulated by DBMS is $\left[ 0 , 1 . 7 9 \times 1 0 ^ { 3 0 8 } \right]$ . Given the large value range, the algorithm is likely to sample very large values. This will lead to poor DBMS performance since it is suggested to set it to $^ { * } 1 . x ^ { * }$ if the disk has a random access profile similar to that of SSDs [41]. Equipped with this prior knowledge, we release the burden for optimizers to trial vast but meaningless space. (2) The regions could seize too many system resources. For resource-related knobs like shared\_buffers, a value close to the maximum system resource could be detrimental to other services that are running on the same machine. (3) The regions that can make the DBMS crash. For resource-related knobs, setting a value that exceeds the resource limits could prevent the DBMS from starting (e.g., we cannot set memory-related knobs to a value higher than the available RAM). Finally, the recommended range [??????\_??????????, ??????\_??????????] is much more narrow than the range provided by DBMS vendors.

Tiny Feasible Space. We use suggested\_values from Structured Knowledge to define a discrete space for each knob. Such values are valuable since they performed well in the past and can serve as good starting points for new scenario. However, they may not be suitable for all cases, as the optimal knob setting depends on the specific environment, which can be diverse. Instead of relying on these values only, we can apply a set of multiplicators for each suggested value of all numerical knobs. The intuition behind is to deviate the suggested value in different directions (smaller or bigger) with different extents. Formally, given a set of multiplicators $M = \{ m _ { 1 } , m _ { 2 } , . . . , m _ { n } \}$ and a suggested value ?? for a knob ??, the search space Ω for this knob is defined as:

$$
\Omega (k) = \{\alpha \cdot V | \alpha \in M \} \tag {2}
$$

However, this heuristic approach ignores the value ranges of knobs and the multiplication results could be useless. For example, knob “checkpoint\_timeout” has a value range from 30 to 86400 with 90 as a recommended starting point [15]. Given the maximum factor used in DB-BERT (i.e., 4) [50], the maximum value to try is $9 0 \times 4 = 3 6 0$ and this is much smaller than 86400, which means a lot of promising values are ignored. Thus we address this limitation by considering the value range and calculating the multiplicators dynamically. For knob ??, we denote its maximum (minimum) value as ?? , the multiplicator is calculated by the following formula:

$$
\alpha = 1 + \frac {\beta}{V} (U - V), \beta \in \{r _ {1}, r _ {2}, \dots , r _ {n} \mid r _ {i} \in [ 0, 1 ] \} \tag {3}
$$

where $\beta$ is a scaling coefficient with a value from 0 to 1, and the ?? candidate values ???? are predefined by users. The choice of ?? determines the deviation direction (e.g., maximum makes value bigger while minimum makes it smaller) and $\beta$ controls the changing extends. Specifically, ?? remains the same or is extended to the maximum (minimum) when $\beta$ is set to 0 and 1, respectively. For $\beta$ value between 0 and 1, suggested value ?? moves proportionally to its maximum (minimum). In our experiments, $\beta \in \{ 0 , 0 . 2 5 , 0 . 5 \}$ . We conduct this deviation process for all numerical knobs and the resulting discrete space is our Tiny Feasible Space, where Tiny means the possible number of values for knobs is significantly reduced, and Feasible indicates the chosen values are promising.

Virtual Knob Extension. This extension is to handle knobs that use special values to do something different from what the knobs normally do [22, 38]. For example, knob “lock\_timeout”, with a value range from 0 to 2147483647, controls the maximum allowed duration of any wait for a lock. When it is set to zero, the timeout function is disabled, making $^ { \ast } 0 ^ { \ast }$ a special value. However, optimizers may never trial this value (even though it could be optimal) since the likelihood of sampling it is extremely low [22] and the DBMS performance will be modeled to degrade as the knob value converges to zero [38]. Thus, we develop a Virtual Knob Extension technique as outlined in Algorithm 2. Firstly, we utilize Structured Knowledge to select which knobs have the special values (Line 1). Such information is explicitly provided in official documents [40] and thus can be understood and summarized by Knowledge Handler (Section 5.1). Secondly, we add “virtual knobs” (control\_knob, normal\_knob and special\_knob) for these knobs (Line 3). control\_knob is a knob with a value of zero or one to determine which value range will be used (Line 6). normal\_knob and special\_knob represent the normal and the special value range of the original knob, respectively. Based on the value of control\_knob, only one of normal\_knob and special\_knob will be activated (Line 7-11). Above technique makes the special values of knobs to be considered by optimizers.

Algorithm 2: Virtual Knob Extension  
Input: Knob Set K; Skill Library S; Optimizer O.
Virtual Knobs Generation:
1 Use S to identify special knobs $R \subset K$ ;
2 for $r \in R$ do
3    Create virtual knobs
    {control_knob, normal_knob, special_knob} for r;
4 end
Virtual Knobs Utilization:
5 for round = 1 to number of iterations do
6    O chooses a value from $\{0, 1\}$ for control_knob;
7    if control_knob is 0 then
8    | Activate normal_knob in O;
9    else
10    | Activate special_knob in O;
11    end
12 end

## 7 CONFIGURATION RECOMMENDER

In this section, we discuss how to search the optimized space.

Basic Idea of Bayesian Optimization. Bayesian Optimization is a sequential model-based algorithm [45]. It consists of two core components: the surrogate model and the acquisition function. A surrogate model takes a configuration as input and predicts the DBMS performance. The acquisition function evaluates the utility of candidate configurations (e.g., Probability of Improvement (PI) or Expected Improvement (EI)), and we choose the next configuration with the maximum utility. After the surrogate model is initialized, BO works iteratively as follows: (1) selecting the next configuration by maximizing acquisition function, (2) evaluating the configuration on DBMS and updating the surrogate model with the new observation. This process is repeated until it runs out of resources. Limitation of Bayesian Optimization. The key to the success of BO-based methods is its surrogate model. Recent works utilize random forest as the surrogate model to leverage its efficiency in modeling high-dimensional and heterogeneous search space, achieving the state-of-the-art performance [48, 62]. However, the number of samples required to have sufficient confidence in predictions could still be significant [22, 23]. Specifically, it requires hundreds of iterations to achieve satisfactory performance, which is resource-intensive and time-consuming. The key observation of this work is that such iteration cost could be significantly reduced if we integrate the domain knowledge into the optimization process, which motivates the following novel optimization framework.

Coarse-to-Fine Bayesian Optimization Framework. The intuition behind is to take advantages of the efficiency of coarse-grained search (i.e., we aim to acquire non-optimal but effective solutions with low expenses) and the thoroughness of fine-grained search (i.e., we aim to find the possible optimal solutions by exploring the space thoroughly). Algorithm 3 describes the workflow and highlights the main differences from the basic BO algorithm.

Coarse-grained Stage. In the first stage, we only explore part of the whole space. It is a widely adopted approach to discretize the value ranges of parameters evenly for coarse-grained search. However, we will lose too many promising solutions because such space reduction technique is inherently imprecise and non-adaptive. We seek help from knowledge to reduce the space while still retaining the potential for optimal results. Specifically, we explore the Tiny Feasible Space (Line 1) defined in Section 6.2, which is small but reliable because it comes from manuals. Following previous works [14, 22, 62], we initialize the surrogate model with ten samples (?? = 10) generated by Latin Hypercube Sampling (LHS) [33], which distributes samples evenly across the whole space. Instead of sampling points from the whole space P, we sample from the Tiny Feasible Space T (Line 2). After the samples are evaluated on D (Line 3) and the surrogate model is initialized (Line 4), we explore T with the BO algorithm for C iterations (Line 5-8). After the coarse-grained stage, we try out ?? + C configurations and this already yields non-optimal but promising results in practice, owing to the guidance of domain knowledge.

Fine-grained Stage. Since it is inevitable to lose some important configurations for any space reduction technique, we explore the space thoroughly until we run out of resource limits or reach expected performance improvement (Line 13-17). However, this process could be exhausting, especially when there are hundreds of knobs to tune. Thus we make optimizations to enhance the search: (1) we bootstrap BO with the samples from the first stage (Line 10), (2) we narrow down space P with the Region Discard technique (Line 11), and (3) we take into account the knobs with special values with the Virtual Knob Extension technique (Line 12). Please refer to our technical report [1] for a detailed discussion on our bootstrap.

Algorithm 3: Coarse-to-Fine BO Framework. Blue underlined text highlights differences to original BO algorithm.  
Input: DBMS D; Surrogate Model M; Acquisition Function A; Workload W; Structured Knowledge S; Whole Space P; Coarse Threshold C; Initial Number n.

Output: Knob Configuration X.

1 Generate Tiny Feasible Space T from S;

2 Generate n samples $p_{i} \in T$ with space-filling design (LHS);

3 Evaluate samples on D to get performance $y_{i}$ ;

4 Update M with observations $\{(p_{i}, y_{i})\}$ ;

Coarse Stage:

5 for i = 1 to C do

6 $\vec{x}_{i} \leftarrow \arg \max_{\vec{x} \in T} \mathcal{A}(\vec{x})$ ;

7 Evaluate $\vec{x}_{i}$ on D to get performance $y_{i}$ ;

8 Update M with $(\vec{x}_{i}, y_{i})$ ;

9 end

Fine Stage:

10 Reuse the surrogate model M from Coarse Stage;

11 Apply Region Discard on P to get $P'$ ;

12 Apply Virtual Knob Extension on $P'$ to get $P''$ ;

13 while not stopping condition do

14 $\vec{x}_{i} \leftarrow \arg \max_{\vec{x} \in P''} \mathcal{A}(\vec{x})$ ;

15 Evaluate $\vec{x}_{i}$ on D to get performance $y_{i}$ ;

16 Update M with $(\vec{x}_{i}, y_{i})$ ;

17 end

18 $X \leftarrow \arg \max_{\vec{x}_{i}} y_{i}$ ;

19 return X;

## 8 EXPERIMENTAL EVALUATION

## 8.1 Experimental Setup

Workloads. Following the setup of DB-BERT [50], we use TPC-H (OLAP type) with scale factor 1 and TPC-C (OLTP type) with factor 200 as our benchmarks. TPC-C uses ten terminals with unlimited arrival rate and the implementations are from BenchBase [13].

Hardware. We conduct our experiments using a cloud server with a 24-core Intel Xeon E5-2676 v3 CPU, 110 GB of RAM and a 931 GB WD SSD. We utilize a GeForce RTX 2080 Ti with 22 GB of memory. Baselines. GPTuner is implemented with SMAC3 library [29] and uses OpenAI completion API [36]. We compare it with state-of-theart methods: DDPG++ [54] is a RL-based approach, GP is a Gaussian Process-based optimizer used in iTuned [14] and OtterTune [53], SMAC [62] is the best-performing BO-based method with random forest as its surrogate, and DB-BERT is a database tuning tool [50] that uses BERT for text analysis to guide a RL algorithm.

Tuning Settings. We run experiments with PostgreSQL v14.9 and MySQL v8.0. Following previous works [22, 61, 62], all algorithms tune the same 60 and 40 knobs of PostgreSQL and MySQL respectively. We run three tuning sessions for each method, with each session consisting of 100 iterations and each iteration requires a stress test for the target workload. Aligning with the latest experimental evaluation [62], we optimize throughput for OLTP workload and 95-th percentile latency for OLAP workload, reporting the median and quartiles of the best performances. Please refer to our technical report for more details on the tuning settings [1].

## 8.2 Performance Comparison

Optimizing for PostgreSQL. As shown in Figure 4, GPTuner finds the best performing knob configuration with significantly less iterations in both benchmarks. For example, GPTuner rapidly achieves significant performance improvement and reaches nearoptimal latency (44.4% less latency) with only 20 iterations in terms of TPC-H benchmark. Moreover, GPTuner continues to achieve a 12.7% reduction of latency after the 20-th iteration. While DB-BERT presents similar performance in the first 20 iterations (37.5% less latency), it fails to further reduce the latency (only 3.4% reduction). For methods that do not use domain knowledge, they converge much slower than GPTuner (26x slower on average) and fail to find a configuration comparable to GPTuner (35.6% worse on average). The results on TPC-C are similar to that on TPC-H, where GPTuner converges 12.6x faster and reaches the highest throughput. On average, GPTuner takes 92.6% less optimization time to achieve the best performance of the baselines. In the rest of the experiments, we focus on sample efficiency only (see Section 8.5 for a discussion). Optimizing for MySQL. The results on MySQL are presented in Figure 5, which are similar to that on PostgreSQL. In terms of TPC-H, GPTuner significantly reduces the latency by 48.5% at the very beginning, surpassing the best performance achieved by all other baselines within 100 rounds. For TPC-C, GPTuner achieves the highest throughput of 1029 tx/s over the default 240 tx/s, which is 10% and 131.7% better than DB-BERT and DDPG++, respectively. Notably, GP and SMAC fail to have considerable performance improvement on both benchmarks. This is because the default value ranges provided by DBMS vendors are excessively broad, making the optimizers struggle to explore the vast search space without the guidance of domain knowledge.

![](images/187b339f708a815cd807625e4966560e6bc8f755e6a42e0ae2027eb27e2f87ee.jpg)

<details>
<summary>line chart</summary>

| Iteration | GPTuner Latency (s) | SMAC Latency (s) | GP Latency (s) | DB-BERT Latency (s) | DDPG++ Latency (s) | GPTuner Throughput (tx/s) | SMAC Throughput (tx/s) | GP Throughput (tx/s) | DB-BERT Throughput (tx/s) | DDPG++ Throughput (tx/s) |
| --------- | ------------------ | ---------------- | -------------- | ------------------- | ------------------ | ------------------------- | ---------------------- | -------------------- | ------------------------ | ----------------------- |
| 0         | 1.5                | 1.5              | 1.5            | 1.5                 | 1.5                | 3200                      | 3200                   | 3200                 | 3200                     | 3200                    |
| 20        | 1.0                | 1.5              | 1.4            | 1.0                 | 1.5                | 3100                      | 3100                   | 3100                 | 3100                     | 3100                    |
| 40        | 0.75               | 1.25             | 1.2            | 0.9                 | 1.5                | 3050                      | 3050                   | 3050                 | 3050                     | 3050                    |
| 60        | 0.75               | 1.0              | 1.1            | 0.9                 | 1.5                | 3000                      | 3000                   | 3000                 | 3000                     | 3000                    |
| 80        | 0.75               | 0.9              | 1.1            | 0.9                 | 1.5                | 3050                      | 3050                   | 3050                 | 3050                     | 3050                    |
| 100       | 0.75               | 0.9              | 1.1            | 0.9                 | 1.5                | 3250                      | 3250                   | 3250                 | 3250                     | 3250                    |
</details>

Figure 4: Best performance over iterations on PostgreSQL

![](images/01a751da87a50ddbd26fb8eca9a7bc0adf9f81c938f6f7b2777612e1d3c642da.jpg)

<details>
<summary>line chart</summary>

| Iteration | GPTuner (95th %-tile Latency) | SMAC (95th %-tile Latency) | GP (95th %-tile Latency) | DBBERT (95th %-tile Latency) | DDPG++ (95th %-tile Latency) | GPTuner (TPC-H) | SMAC (TPC-H) | GP (TPC-H) | DBBERT (TPC-H) | DDPG++ (TPC-H) | GPTuner (TPC-C) | SMAC (TPC-C) | GP (TPC-C) | DBBERT (TPC-C) | DDPG++ (TPC-C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 4.0 | 7.0 | 7.0 | 4.0 | 7.0 | 1000 | 250 | 950 | 950 | 250 | 250 | 250 | 250 | 950 | 450 |
| 20 | 4.0 | 7.0 | 7.0 | 4.0 | 7.0 | 1000 | 250 | 950 | 950 | 250 | 250 | 250 | 250 | 950 | 450 |
| 40 | 4.0 | 7.0 | 7.0 | 4.0 | 5.5 | 1000 | 250 | 950 | 950 | 250 | 250 | 250 | 250 | 950 | 450 |
| 60 | 4.0 | 7.0 | 7.0 | 4.0 | 5.5 | 1000 | 250 | 950 | 950 | 250 | 250 | 250 | 250 | 950 | 450 |
| 80 | 4.0 | 7.0 | 7.0 | 4.0 | 5.5 | 1000 | 250 | 950 | 950 | 250 | 250 | 250 | 250 | 950 | 450 |
| 100 | 4.0 | 7.0 | 7.0 | 4.0 | 5.5 | 1000 | 250 | 950 | 950 | 250 | 250 | 250 | 250 | 950 | 450 |
TPC-H Benchmark: bottom-left is better; TPC-C Benchmark: top-left is better.
</details>

Figure 5: Best performance over iterations on MySQL

## 8.3 Scalability Study

Database Size. We study the impact of database size on tuning performance by varying the scale factor of TPC-H from 1 to 10 and 50. As shown in Figure 6, compared to other methods, GPTuner finds better configurations in much fewer iterations in all sizes. When the factor is 50, GPTuner identifies a configuration better than any other methods just in the 30-th iteration and finally achieves a 42.5% reduction in latency. An interesting observation is that knowledgeenhanced approaches (i.e., GPTuner and DB-BERT) are affected by the increasing of database sizes slightly, while other methods suffer from it. This can be attributed to the fact that the complexity of modeling the relation between configurations and DBMS performance is higher in larger sizes, since more performance bottlenecks are revealed. GPTuner learns such experience directly from domain knowledge rather than through iterative trial and error, and thus showcases superior performance, a result similar to that in [50].

![](images/3f12f1a8f294b0350d175d8a81f4bfa1e23a5f1e7335b6b752e599124750c1fb.jpg)  
Figure 6: Effect of Database Size on Tuning Performance (bottom-left is better)  
Figure 7: Effect of Knowledge Quality (bottom-left is better)

![](images/faca1700a65b08e893e4d4673d93edad01f993808347a7c3c419b7dade9094a9.jpg)

<details>
<summary>line chart</summary>

| Iteration | 95th %-tile Latency (s) |
| --------- | ------------------------ |
| 0         | 1.50                     |
| 20        | 0.75                     |
| 40        | 0.75                     |
| 60        | 0.75                     |
| 80        | 0.75                     |
| 100       | 0.75                     |
</details>

![](images/309bb37d449d157a3f79e8122b57f2bc6930aee98c3e306b3254d6ebdd70ae56.jpg)

<details>
<summary>line chart</summary>

| Iteration | SMAC  | GP    | PTuner |
| --------- | ----- | ----- | ------ |
| 0         | 1.50  | 1.50  | 1.50   |
| 20        | 1.25  | 1.25  | 1.50   |
| 40        | 1.25  | 1.25  | 1.50   |
| 60        | 1.25  | 1.25  | 1.50   |
| 80        | 1.25  | 1.25  | 1.50   |
| 100       | 1.25  | 1.25  | 1.50   |
</details>

![](images/24a8430ff503a940393cf49840ec07ad8e37f0409ec9193848a97d728577d984.jpg)

<details>
<summary>line chart</summary>

| Iteration | 95th %-tile Latency (s) |
| --------- | ------------------------ |
| 0         | 1.5                      |
| 20        | 1.3                      |
| 40        | 1.3                      |
| 60        | 1.0                      |
| 80        | 1.0                      |
| 100       | 1.0                      |
</details>

![](images/d2061d8e9bab51f4e4027b791fe33f3212523ddf926a453f26d788dab677202e.jpg)

<details>
<summary>line chart</summary>

| Iteration | GPTuner-4 | GPTuner-3.5 | DB-BERT | GPTuner-4 | DB-GPT-4 |
| --------- | --------- | ----------- | ------- | --------- | -------- |
| 0         | 1.5       | 1.5         | 1.5     | 1.5       | 1.5      |
| 20        | 0.8       | 1.0         | 0.9     | 0.9       | 0.9      |
| 40        | 0.7       | 0.9         | 0.8     | 0.8       | 0.8      |
| 60        | 0.7       | 0.8         | 0.7     | 0.7       | 0.7      |
| 80        | 0.7       | 0.7         | 0.7     | 0.7       | 0.7      |
| 100       | 0.7       | 0.7         | 0.7     | 0.7       | 0.7      |
</details>

Figure 8: Effect of Space Dimensionality on Tuning Performance (bottom-left is better)  
Figure 9: Effect of Language Models (bottom-left is better)

Search Space Dimensionality. We study the impact of space dimensionality on tuning performance by varying the number of target knobs from 50 to 100 and 150. Note that DB-BERT is excluded in this experiment since it relies on a frequency-based selection strategy to tune only a fixed set of knobs mentioned in the input documents (e.g., it tunes 22 knobs when tuning TPC-H for PostgreSQL), making it infeasible to manually control the number of target knobs [50]. As shown in Figure 8, GPTuner consistently showcases the best performance in all space sizes. While other approaches perform well in low-dimensional case, their performance deteriorates in high-dimensional cases. This is because although the space dimensionality is fixed for all methods, GPTuner still benefits from its Range Optimization as discussed in Section 6.2.

## 8.4 Robustness Study

Effect of Error Correction Mechanisms. We measure the reliability of the two mechanisms with two manually prepared datasets. (1) Evaluating step 2 as a filter of step 1. Firstly, we utilize GPT-4 to generate domain knowledge for 150 knobs from PostgreSQL, and then conduct a survey with a team of five database experts to annotate the generated knowledge. Among all pieces of knowledge, 123 of them are consistent with the system\_view of PostgreSQL and the remaining 27 are not. Next, we use GPT-4 to filter out noisy knowledge as discussed in Section 5.1. GPT-4 performs well in this task by identifying 20 pieces of noisy knowledge out of 27 pieces with a recall rate of 74%, and classifying 109 pieces of correct knowledge out of 123 pieces with a specificity rate of 88.6%. In summary, equipped with our step 2 as a filter of noisy knowledge, we improve the accuracy of input knowledge from 82% to 94%.

(2) Evaluating step 4 as a corrector of step 3. At first, we prepare domain knowledge from GPT-4, manuals and web for 150 knobs from PostgreSQL. Next, we use GPT-3.5 and GPT-4 to complete step 3 and step 4, where they result in 7 and 4 inconsistencies respectively and rewrite all of them correctly. Since the number of inconsistencies is low and we want to further evaluate the LLM’s reliability, we additionally prepare a dataset containing 50 summaries that are factual inconsistent with the original knowledge. Among the 50 incorrect pieces of knowledge, GPT-4 detects 39 of them are incorrect with an accuracy of 78%, and rewrite all of them correctly with an accuracy of 100%. The degradation of accuracy can be attributed to the complexity and diversity of the manually prepared knowledge, which pose challenges for LLM to process. Given that GPT-4 detects and corrects all inconsistencies in the real dataset, it is feasible to utilize GPT-4 as a corrector of step 3.

Effect of Domain Knowledge Quality. We study how GPTuner’s performance is affected by the quality of input domain knowledge. (1) Outdated Knowledge. We only use PostgreSQL manual of version 9.1 as the knowledge input for GPTuner to tune PostgreSQL v14.9, and this version is denoted as “GPTuner-outdated”. (2) Inaccurate Knowledge. Firstly, we use the domain knowledge with an accuracy of 82% and 94% from the “Evaluating step 2 as a filter of step 1” part, which are denoted as “GPTuner-82” and “GPTuner” respectively. Next, we use the knowledge from the “Evaluating step

Table 3: Initial Profiling Overheads Statistics

<table><tr><td rowspan="3">Complex.</td><td rowspan="3">Knob #n</td><td colspan="9">Tuning Lake</td><td colspan="9">Structured Knowledge</td></tr><tr><td colspan="3">Token (k)</td><td colspan="3">Money (USD)</td><td colspan="3">Time (s)</td><td colspan="3">Token (k)</td><td colspan="3">Money (USD)</td><td colspan="3">Time (s)</td></tr><tr><td>3.5</td><td>4</td><td>4-turbo</td><td>3.5</td><td>4</td><td>4-turbo</td><td>3.5</td><td>4</td><td>4-turbo</td><td>3.5</td><td>4</td><td>4-turbo</td><td>3.5</td><td>4</td><td>4-turbo</td><td>3.5</td><td>4</td><td>4-turbo</td></tr><tr><td rowspan="4">O (n)</td><td>50</td><td>124.4</td><td>160.1</td><td>148.8</td><td>0.2</td><td>6.0</td><td>2.1</td><td>833.0</td><td>4155.0</td><td>3023.0</td><td>558.0</td><td>578.0</td><td>558.4</td><td>0.9</td><td>18.7</td><td>5.9</td><td>1183.0</td><td>4888.0</td><td>1805.0</td></tr><tr><td>100</td><td>254.6</td><td>324.1</td><td>300.4</td><td>0.4</td><td>12.2</td><td>4.2</td><td>1679.0</td><td>7939.0</td><td>6021.0</td><td>1121.0</td><td>1162.7</td><td>1105.5</td><td>1.7</td><td>37.8</td><td>11.7</td><td>2371.0</td><td>9738.0</td><td>4985.0</td></tr><tr><td>150</td><td>379.5</td><td>482.7</td><td>443.9</td><td>0.6</td><td>18.2</td><td>6.2</td><td>2450.0</td><td>11742.0</td><td>8626.0</td><td>1690.9</td><td>1738.4</td><td>1657.7</td><td>2.6</td><td>56.4</td><td>17.5</td><td>3574.0</td><td>13958.0</td><td>6729.0</td></tr><tr><td>average</td><td>2.5</td><td>3.2</td><td>3.0</td><td>0.003</td><td>0.1</td><td>0.04</td><td>16.3</td><td>78.3</td><td>57.5</td><td>11.3</td><td>11.6</td><td>11.1</td><td>0.02</td><td>0.4</td><td>0.1</td><td>23.8</td><td>93.1</td><td>44.9</td></tr></table>

4 as a corrector of step 3” part. Specifically, among all the target knobs, we randomly select half of them and assign the factual inconsistent knowledge to them. This procedure is repeated for five times and we present two representative results, which are denoted as “GPTuner-50-1” and “GPTuner-50-2”, respectively.

As shown in Figure 7, the higher the knowledge quality, the better the tuning performance. Note that outdated knowledge only affects tuning performance slightly, while inaccurate knowledge impacts tuning performance with different degrees. This is related to our motivation in Section 6.1, highlighting that some knobs are crucial in determining DBMS performance and GPTuner benefits a lot if the knowledge about these important knobs is correct. On one hand, in production environment, we encourage users to double check such knowledge. On the other hand, given that GPTuner under the noisy knowledge inputs is still better than the best optimizer without knowledge input (i.e., SMAC), we believe GPTuner is robust enough to learn from mistakes in its BO stage and achieve satisfactory performance optimization ultimately.

Effect of Different Language Models. We analyze the effect of LLM on tuning performance. Specifically, DB-BERT is upgraded to use GPT-4 (“DB-GPT-4”), and GPTuner is tested with “gpt-3.5- turbo” and “gpt-4” (“GPTuner-3.5” and “GPTuner-4”). As shown in Figure 9, DB-BERT does not benefit from the improvement of language model, implying its design is less dependent on the quality of language model. Both versions of GPTuner outperform DB-BERT methods, and GPTuner significantly benefits from GPT-4, demonstrating its ability to leverage more sophisticated LLM.

## 8.5 Cost Analysis

There are two kinds of overheads in the context of DBMS knob tuning: (1) Initial Profiling Overhead, and (2) Runtime Overhead. Initial Profiling Overhead is the time required to collect training samples or to pre-train models before the real tuning process (e.g., Otter-Tune [53] demands “over 30k trials per DBMS” to collect training samples). Runtime Overhead is the time taken by an optimizer to suggest the next configuration to evaluate. In practice, runtime overhead (e.g., < 1 second for SMAC [62]) is much less than the DBMS evaluation time (e.g., minutes to hours), and thus recent works focus on sample efficiency (i.e., the number of DBMS evaluation times it takes to reach a given level of performance improvement) rather than the optimization time [22, 62]. Since GPTuner introduces no extra runtime overhead compared to the BO-based optimizer, we only discuss the Initial Profiling Overhead next.

Given a specific DBMS product (e.g., PostgreSQL and MySQL), we only need to conduct domain knowledge-related stages for one time. We can use the built results repeatedly in the future until there are major version updates for that DBMS, introducing a large number of changes of knob features (e.g., DBMS vendors extensively add new knobs, delete old knobs or even change the functions of existing knobs). We present the number of tokens consumed, the monetary costs and the time required using three language models under three different number of target knobs. As presented in Table 3, the computational complexity is proportional to the number of target knobs (i.e., ?? (??) where n is the number of target knobs), and the costs scale almost linearly with the increasing of ??. Without parallelism optimization, it takes “gpt-4-turbo” about 2101.6k tokens, 23.7 USD and 4 hours to finish the knowledge preparation and transformation for 150 knobs from PostgreSQL. Given that the built results are reusable, and the costs of GPTuner are much lower than previous approaches (e.g., it takes more than three months to initialize the knowledge base for OtterTune and this base requires rebuilding from scratch for changes in hardware components and software versions [8, 53]), we conclude that the costs introduced in GPTuner are feasible and practical.

## 8.6 Ablation Study

We conduct a comprehensive ablation study to reveal the benefits of each module in GPTuner. We omit this study due to space limitation, please refer to our technical report [1] for more details.

## 9 CONCLUSION AND OUTLOOK

This paper introduces GPTuner, a manual-reading database tuning system that leverages domain knowledge to enhance the knob tuning process. Extensive experiments are conducted to demonstrate the effectiveness, scalability and robustness of GPTuner.

Online Tuning. We follow the tuning paradigm of most existing approaches by tuning a copy DBMS offline, and then deploy the satisfactory configuration on the DBMS in production environment. However, it takes considerable resources to make a copy DBMS for offline tuning. The lack of a practical online tuning paradigm comes from the fact that a configuration sampled from the large configuration space could make the system crash, and such insecurity is disastrous to online services. In the future, we will explore how to use domain knowledge to eliminate dangerous configurations.

Optimizing other Data Processing Systems. The idea of using domain knowledge to enhance black-box optimization algorithms is generic, and can be utilized to enhance other data processing systems like Spark [60] and Flink [7]. In the future, we will identify and solve the unique challenges when targeting at other systems.

## ACKNOWLEDGEMENTS

Jianguo Wang acknowledges the support of the National Science Foundation under Grant Number 2337806.

## REFERENCES

[1] 2024. GPTuner: full version. https://github.com/SolidLao/GPTuner/blob/main/ gptuner-technical-report.pdf  
[2] Toufique Ahmed and Premkumar Devanbu. 2023. Few-shot training LLMs for project-specific code-summarization. In Proceedings of the 37th IEEE/ACM International Conference on Automated Software Engineering (ASE ’22). Asso ciation for Computing Machinery, New York, NY, USA, Article 177, 5 pages. https://doi.org/10.1145/3551349.3559555  
[3] Sihem Amer-Yahia, Angela Bonifati, Lei Chen, Guoliang Li, Kyuseok Shim, Jianliang Xu, and Xiaochun Yang. 2023. From Large Language Models to Databases and Back: A discussion on research and education. arXiv:2306.01388 [cs.DB]  
[4] Jason Ansel, Shoaib Kamil, Kalyan Veeramachaneni, Jonathan Ragan-Kelley, Jeffrey Bosboom, Una-May O’Reilly, and Saman Amarasinghe. 2014. OpenTuner: An Extensible Framework for Program Autotuning. In Proceedings of the 23rd International Conference on Parallel Architectures and Compilation (Edmonton, AB, Canada) (PACT ’14). Association for Computing Machinery, New York, NY, USA, 303–316. https://doi.org/10.1145/2628071.2628092  
[5] Simran Arora, Avanika Narayan, Mayee F. Chen, Laurel Orr, Neel Guha, Kush Bhatia, Ines Chami, Frederic Sala, and Christopher Ré. 2022. Ask Me Anything: A simple strategy for prompting language models. arXiv:2210.02441 [cs.CL]  
[6] Baoqing Cai, Yu Liu, Ce Zhang, Guangyu Zhang, Ke Zhou, Li Liu, Chunhua Li, Bin Cheng, Jie Yang, and Jiashu Xing. 2022. HUNTER: An Online Cloud Database Hybrid Tuning System for Personalized Requirements. In Proceedings of the 2022 International Conference on Management of Data (Philadelphia, PA, USA) (SIGMOD ’22). Association for Computing Machinery, New York, NY, USA, 646–659. https://doi.org/10.1145/3514221.3517882  
[7] Paris Carbone, Asterios Katsifodimos, Stephan Ewen, Volker Markl, Seif Haridi, and Kostas Tzoumas. 2015. Apache flink: Stream and batch processing in a single engine. The Bulletin of the Technical Committee on Data Engineering 38, 4 (2015).  
[8] Stefano Cereda, Stefano Valladares, Paolo Cremonesi, and Stefano Doni. 2021. CGPTuner: A Contextual Gaussian Process Bandit Approach for the Automatic Tuning of IT Configurations under Varying Workload Conditions. Proc. VLDB Endow. 14, 8 (apr 2021), 1401–1413. https://doi.org/10.14778/3457390.3457404  
[9] Zhoujun Cheng, Tianbao Xie, Peng Shi, Chengzu Li, Rahul Nadkarni, Yushi Hu, Caiming Xiong, Dragomir Radev, Mari Ostendorf, Luke Zettlemoyer, Noah A. Smith, and Tao Yu. 2023. Binding Language Models in Symbolic Languages. arXiv:2210.02875 [cs.CL]  
[10] Benoît Dageville and Mohamed Zait. 2002. SQL Memory Management in Oracle9i. In Proceedings of the 28th International Conference on Very Large Data Bases (Hong Kong, China) (VLDB ’02). VLDB Endowment, 962–973.  
[11] Damai Dai, Yutao Sun, Li Dong, Yaru Hao, Shuming Ma, Zhifang Sui, and Furu Wei. 2023. Why Can GPT Learn In-Context? Language Models Secretly Perform Gradient Descent as Meta-Optimizers. In Findings of the Association for Computational Linguistics: ACL 2023. Association for Computational Linguistics, Toronto, Canada, 4005–4019. https://doi.org/10.18653/v1/2023.findings-acl.247  
[12] Xiang Deng, Prashant Shiralkar, Colin Lockard, Binxuan Huang, and Huan Sun. 2022. Dom-lm: Learning generalizable representations for html documents. arXiv preprint arXiv:2201.10608 (2022).  
[13] Djellel Eddine Difallah, Andrew Pavlo, Carlo Curino, and Philippe Cudré- Mauroux. 2013. OLTP-Bench: An Extensible Testbed for Benchmarking Relational Databases. PVLDB 7, 4 (2013), 277–288. http://www.vldb.org/pvldb/ vol7/p277-difallah.pdf  
[14] Songyun Duan, Vamsidhar Thummala, and Shivnath Babu. 2009. Tuning Database Configuration Parameters with ITuned. Proc. VLDB Endow. 2, 1 (aug 2009), 1246–1257. https://doi.org/10.14778/1687627.1687767  
[15] EDB. 2023. https://www.enterprisedb.com/blog/tuning-maxwalsize-postgresql  
[16] Matthias Feurer and Frank Hutter. 2019. Hyperparameter optimization. Automated machine learning: Methods, systems, challenges (2019), 3–33.  
[17] HackerNews. 2023. https://news.ycombinator.com/item?id=28869509  
[18] Peter Henderson, Riashat Islam, Philip Bachman, Joelle Pineau, Doina Precup, and David Meger. 2018. Deep reinforcement learning that matters. In Proceedings of the AAAI conference on artificial intelligence, Vol. 32.  
[19] Shrainik Jain, Bill Howe, Jiaqi Yan, and Thierry Cruanes. 2018. Query2Vec: An Evaluation of NLP Techniques for Generalized Workload Analytics. arXiv:1801.05613 [cs.DB]  
[20] Zhengbao Jiang, Yi Mao, Pengcheng He, Graham Neubig, and Weizhu Chen. 2022. OmniTab: Pretraining with Natural and Synthetic Data for Few-shot Table-based Question Answering. arXiv:2207.03637 [cs.CL]  
[21] Konstantinos Kanellis, Ramnatthan Alagappan, and Shivaram Venkataraman. 2020. Too Many Knobs to Tune? Towards Faster Database Tuning by Pre-Selecting Important Knobs. In Proceedings of the 12th USENIX Conference on Hot Topics in Storage and File Systems (HotStorage’20). USENIX Association, USA,  
Article 16, 1 pages.  
[22] Konstantinos Kanellis, Cong Ding, Brian Kroth, Andreas Müller, Carlo Curino, and Shivaram Venkataraman. 2022. LlamaTune: Sample-Efficient DBMS Configuration Tuning. Proc. VLDB Endow. 15, 11 (jul 2022), 2953–2965. https: //doi.org/10.14778/3551793.3551844  
[23] Mayuresh Kunjir and Shivnath Babu. 2020. Black or White? How to Develop an AutoTuner for Memory-Based Analytics. In Proceedings of the 2020 ACM SIGMOD International Conference on Management of Data (Portland, OR, USA) (SIGMOD ’20). Association for Computing Machinery, New York, NY, USA, 1667–1683. https://doi.org/10.1145/3318464.3380591  
[24] Eva Kwan. 2002. Automatic Configuration for IBM ® DB 2 Universal Database TM Compressing years of performance tuning experience into seconds of execution. https://api.semanticscholar.org/CorpusID:15267980  
[25] Jiale Lao, Yibo Wang, Yufei Li, Jianping Wang, Yunjia Zhang, Zhiyuan Cheng, Wanghu Chen, Yuanchun Zhou, Mingjie Tang, and Jianguo Wang. 2024. A Demonstration of GPTuner: A GPT-Based Manual-Reading Database Tuning System. In Companion of the 2024 International Conference on Management of Data (Santiago, Chile) (SIGMOD ’24). Association for Computing Machinery, New York, NY, USA, 4. https://doi.org/10.1145/3626246.3654739  
[26] Guoliang Li, Xuanhe Zhou, Shifu Li, and Bo Gao. 2019. QTune: A Query-Aware Database Tuning System with Deep Reinforcement Learning. Proc. VLDB Endow. 12, 12 (aug 2019), 2118–2130. https://doi.org/10.14778/3352063.3352129  
[27] Yifei Li, Zeqi Lin, Shizhuo Zhang, Qiang Fu, Bei Chen, Jian-Guang Lou, and Weizhu Chen. 2022. On the advance of making language models better reasoners. arXiv preprint arXiv:2206.02336 (2022).  
[28] Marius Lindauer, Katharina Eggensperger, Matthias Feurer, André Biedenkapp, Difan Deng, Carolin Benjamins, Tim Ruhkopf, René Sass, and Frank Hutter. 2022. SMAC3: A Versatile Bayesian Optimization Package for Hyperparameter Optimization. Journal of Machine Learning Research 23, 54 (2022), 1–9. http: //jmlr.org/papers/v23/21-0888.html  
[29] Marius Lindauer, Katharina Eggensperger, Matthias Feurer, André Biedenkapp, Difan Deng, Carolin Benjamins, Tim Ruhkopf, René Sass, and Frank Hutter. 2022. SMAC3: A Versatile Bayesian Optimization Package for Hyperparameter Optimization. Journal of Machine Learning Research 23, 54 (2022), 1–9. http: //jmlr.org/papers/v23/21-0888.html  
[30] Colin Lockard, Prashant Shiralkar, and Xin Luna Dong. 2019. Openceres: When open information extraction meets the semi-structured web. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers). 3047–3056.  
[31] Colin Lockard, Prashant Shiralkar, Xin Luna Dong, and Hannaneh Hajishirzi. 2020. Zeroshotceres: Zero-shot relation extraction from semi-structured webpages. arXiv preprint arXiv:2005.07105 (2020).  
[32] Zheheng Luo, Qianqian Xie, and Sophia Ananiadou. 2023. ChatGPT as a Factual Inconsistency Evaluator for Text Summarization. arXiv:2303.15621 [cs.CL]  
[33] Michael D. McKay. 1992. Latin Hypercube Sampling as a Tool in Uncertainty Analysis of Computer Models. In Proceedings of the 24th Conference on Winter Simulation (Arlington, Virginia, USA) (WSC ’92). Association for Computing Machinery, New York, NY, USA, 557–564. https://doi.org/10.1145/167293.167637  
[34] Avanika Narayan, Ines Chami, Laurel Orr, Simran Arora, and Christopher Ré. 2022. Can Foundation Models Wrangle Your Data? arXiv:2205.09911 [cs.LG]  
[35] Fatemeh Nargesian, Erkang Zhu, Renée J Miller, Ken Q Pu, and Patricia C Arocena. 2019. Data lake management: challenges and opportunities. Proceedings of the VLDB Endowment 12, 12 (2019), 1986–1989.  
[36] OpenAI. 2023. GPT-4 Technical Report. arXiv:2303.08774 [cs.CL]  
[37] Andrew Pavlo, Gustavo Angulo, Joy Arulraj, Haibin Lin, Jiexi Lin, Lin Ma, Prashanth Menon, Todd C Mowry, Matthew Perron, Ian Quah, et al. 2017. Self-Driving Database Management Systems.. In CIDR, Vol. 4. 1.  
[38] Andrew Pavlo, Matthew Butrovich, Lin Ma, Prashanth Menon, Wan Shen Lim, Dana Van Aken, and William Zhang. 2021. Make Your Database System Dream of Electric Sheep: Towards Self-Driving Operation. Proc. VLDB Endow. 14, 12 (jul 2021), 3211–3221. https://doi.org/10.14778/3476311.3476411  
[39] PostgreSQL. 2023. https://www.postgresql.org/docs/current/runtime-configresource.html  
[40] PostgreSQL. 2023. https://www.postgresql.org/docs/current/index.html  
[41] PostgresqlCO.NF. 2023. https://postgresqlco.nf/  
[42] Omer Sagi and Lior Rokach. 2018. Ensemble learning: A survey. Wiley Interdisciplinary Reviews: Data Mining and Knowledge Discovery 8, 4 (2018), e1249.  
[43] Torsten Scholak, Nathan Schucher, and Dzmitry Bahdanau. 2021. PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models. arXiv:2109.05093 [cs.CL]  
[44] Jaeho Shin, Sen Wu, Feiran Wang, Christopher De Sa, Ce Zhang, and Christopher Ré. 2015. Incremental knowledge base construction using deepdive. In Proceedings of the VLDB Endowment International Conference on Very Large Data Bases, Vol. 8. NIH Public Access, 1310.  
[45] Jasper Snoek, Hugo Larochelle, and Ryan P Adams. 2012. Practical bayesian optimization of machine learning algorithms. Advances in neural information processing systems 25 (2012).  
[46] David G. Sullivan, Margo I. Seltzer, and Avi Pfeffer. 2004. Using Probabilistic Reasoning to Automate Software Tuning. In Proceedings of the Joint International Conference on Measurement and Modeling of Computer Systems (New York, NY, USA) (SIGMETRICS ’04/Performance ’04). Association for Computing Machinery, New York, NY, USA, 404–405. https://doi.org/10.1145/1005686.1005739  
[47] Xiu Tang, Sai Wu, Mingli Song, Shanshan Ying, Feifei Li, and Gang Chen. 2022. PreQR: Pre-training Representation for SQL Understanding. In Proceedings of the 2022 International Conference on Management of Data (Philadelphia, PA, USA) (SIGMOD ’22). Association for Computing Machinery, New York, NY, USA, 204–216. https://doi.org/10.1145/3514221.3517878  
[48] Chris Thornton, Frank Hutter, Holger H. Hoos, and Kevin Leyton-Brown. 2013. Auto-WEKA: Combined Selection and Hyperparameter Optimization of Classification Algorithms. In Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (Chicago, Illinois, USA) (KDD ’13). Association for Computing Machinery, New York, NY, USA, 847–855. https://doi.org/10.1145/2487575.2487629  
[49] Immanuel Trummer. 2021. Can deep neural networks predict data correlations from column names? arXiv preprint arXiv:2107.04553 (2021).  
[50] Immanuel Trummer. 2022. DB-BERT: A Database Tuning Tool That "Reads the Manual". In Proceedings of the 2022 International Conference on Management of Data (Philadelphia, PA, USA) (SIGMOD ’22). Association for Computing Machinery, New York, NY, USA, 190–203. https://doi.org/10.1145/3514221.3517843  
[51] Immanuel Trummer. 2023. Demonstrating GPT-DB: Generating Query-Specific and Customizable Code for SQL Processing with GPT-4. Proceedings of the VLDB Endowment 16, 12 (2023), 4098–4101.  
[52] Immanuel Trummer, Junxiong Wang, Ziyun Wei, Deepak Maram, Samuel Moseley, Saehan Jo, Joseph Antonakakis, and Ankush Rayabhari. 2021. SkinnerDB: Regret-bounded Query Evaluation via Reinforcement Learning. ACM Trans. Database Syst. 46, 3, Article 9 (sep 2021), 45 pages. https://doi.org/10.1145/3464389  
[53] Dana Van Aken, Andrew Pavlo, Geoffrey J. Gordon, and Bohan Zhang. 2017. Automatic Database Management System Tuning Through Large-Scale Machine Learning. In Proceedings of the 2017 ACM International Conference on Management of Data (Chicago, Illinois, USA) (SIGMOD ’17). Association for Computing Machinery, New York, NY, USA, 1009–1024. https://doi.org/10.1145/3035918.3064029  
[54] Dana Van Aken, Dongsheng Yang, Sebastien Brillard, Ari Fiorino, Bohan Zhang, Christian Bilien, and Andrew Pavlo. 2021. An Inquiry into Machine Learning-Based Automatic Configuration Tuning Services on Real-World Database Management Systems. Proc. VLDB Endow. 14, 7 (mar 2021), 1241–1253. https: //doi.org/10.14778/3450980.3450992  
[55] Cunxiang Wang, Xiaoze Liu, Yuanhao Yue, Xiangru Tang, Tianhang Zhang, Cheng Jiayang, Yunzhi Yao, Wenyang Gao, Xuming Hu, Zehan Qi, Yidong Wang, Linyi Yang, Jindong Wang, Xing Xie, Zheng Zhang, and Yue Zhang. 2023. Survey on Factuality in Large Language Models: Knowledge, Retrieval and Domain-Specificity. arXiv:2310.07521 [cs.CL]  
[56] Jiaqi Wang, Tianyi Li, Anni Wang, Xiaoze Liu, Lu Chen, Jie Chen, Jianye Liu, Junyang Wu, Feifei Li, and Yunjun Gao. 2023. Real-time Workload Pattern Analysis for Large-scale Cloud Databases. arXiv preprint arXiv:2307.02626 (2023).  
[57] Junxiong Wang, Immanuel Trummer, and Debabrota Basu. 2021. UDO: universal database optimization using reinforcement learning. Proceedings of the VLDB Endowment 14, 13 (2021), 3402–3414.  
[58] Yunhu Ye, Binyuan Hui, Min Yang, Binhua Li, Fei Huang, and Yongbin Li. 2023. Large Language Models are Versatile Decomposers: Decompose Evidence and Questions for Table-based Reasoning. arXiv:2301.13808 [cs.CL]  
[59] Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, Zilin Zhang, and Dragomir Radev. 2019. Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task. arXiv:1809.08887 [cs.CL]  
[60] Matei Zaharia, Reynold S. Xin, Patrick Wendell, Tathagata Das, Michael Armbrust, Ankur Dave, Xiangrui Meng, Josh Rosen, Shivaram Venkataraman, Michael J. Franklin, Ali Ghodsi, Joseph Gonzalez, Scott Shenker, and Ion Stoica. 2016. Apache Spark: a unified engine for big data processing. Commun. ACM 59, 11 (oct 2016), 56–65. https://doi.org/10.1145/2934664  
[61] Ji Zhang, Yu Liu, Ke Zhou, Guoliang Li, Zhili Xiao, Bin Cheng, Jiashu Xing, Yangtao Wang, Tianheng Cheng, Li Liu, Minwei Ran, and Zekang Li. 2019. An End-to-End Automatic Cloud Database Tuning System Using Deep Reinforcement Learning. In Proceedings of the 2019 International Conference on Management of Data (Amsterdam, Netherlands) (SIGMOD ’19). Association for Computing Machinery, New York, NY, USA, 415–432. https://doi.org/10.1145/3299869.3300085  
[62] Xinyi Zhang, Zhuo Chang, Yang Li, Hong Wu, Jian Tan, Feifei Li, and Bin Cui. 2022. Facilitating Database Tuning with Hyper-Parameter Optimization: A Comprehensive Experimental Evaluation. Proc. VLDB Endow. 15, 9 (may 2022), 1808–1821. https://doi.org/10.14778/3538598.3538604  
[63] Xinyi Zhang, Hong Wu, Zhuo Chang, Shuowei Jin, Jian Tan, Feifei Li, Tieying Zhang, and Bin Cui. 2021. ResTune: Resource Oriented Tuning Boosted by Meta-Learning for Cloud Databases. In Proceedings of the 2021 International Conference on Management of Data (Virtual Event, China) (SIGMOD ’21). Association for Computing Machinery, New York, NY, USA, 2102–2114. https://doi.org/10.1145/ 3448016.3457291  
[64] Xinyi Zhang, Hong Wu, Yang Li, Jian Tan, Feifei Li, and Bin Cui. 2022. Towards Dynamic and Safe Configuration Tuning for Cloud Databases. In Proceedings of the 2022 International Conference on Management of Data (Philadelphia, PA, USA) (SIGMOD ’22). Association for Computing Machinery, New York, NY, USA, 631–645. https://doi.org/10.1145/3514221.3526176  
[65] Yunjia Zhang, Avrilia Floratou, Joyce Cahoon, Subru Krishnan, Andreas C Müller, Dalitso Banda, Fotis Psallidas, and Jignesh M Patel. 2023. Schema Matching using Pre-Trained Language Models. In 2023 IEEE 39th International Conference on Data Engineering (ICDE). IEEE, 1558–1571.  
[66] Yunjia Zhang, Jordan Henkel, Avrilia Floratou, Joyce Cahoon, Shaleen Deep, and Jignesh M. Patel. 2023. ReAcTable: Enhancing ReAct for Table Question Answering. arXiv:2310.00815 [cs.DB]  
[67] Xinyang Zhao, Xuanhe Zhou, and Guoliang Li. 2023. Automatic Database Knob Tuning: A Survey. IEEE Transactions on Knowledge and Data Engineering (2023), 1–20. https://doi.org/10.1109/TKDE.2023.3266893  
[68] Xuanhe Zhou, Guoliang Li, and Zhiyuan Liu. 2023. LLM As DBA. arXiv:2308.05481 [cs.DB]  
[69] Yuqing Zhu, Jianxun Liu, Mengying Guo, Yungang Bao, Wenlong Ma, Zhuoyue Liu, Kunpeng Song, and Yingchun Yang. 2017. BestConfig: Tapping the Performance Potential of Systems via Automatic Configuration Tuning. In Proceedings of the 2017 Symposium on Cloud Computing (Santa Clara, California) (SoCC ’17). Association for Computing Machinery, New York, NY, USA, 338–350. https://doi.org/10.1145/3127479.3128605