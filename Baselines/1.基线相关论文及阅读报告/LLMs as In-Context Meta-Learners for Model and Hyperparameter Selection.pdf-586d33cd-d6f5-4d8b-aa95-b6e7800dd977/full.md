# LLMS AS IN-CONTEXT META-LEARNERS FOR MODEL AND HYPERPARAMETER SELECTION

Anonymous authors Paper under double-blind review

## ABSTRACT

Model and hyperparameter selection are critical but challenging in machine learning, typically requiring expert intuition or expensive automated search. We investigate whether large language models (LLMs) can act as in-context meta-learners for this task. By converting each dataset into interpretable metadata, we prompt an LLM to recommend both model families and hyperparameters. We study two prompting strategies: (1) a zero-shot mode relying solely on pretrained knowledge, and (2) a meta-informed mode augmented with examples of models and their performance on past tasks. Across synthetic and real-world benchmarks, we show that LLMs can exploit dataset metadata to recommend competitive models and hyperparameters without search, and that improvements from meta-informed prompting demonstrate their capacity for in-context meta-learning. These results highlight a promising new role for LLMs as lightweight, general-purpose assistants for model selection and hyperparameter optimization.

## 1 INTRODUCTION

The performance of machine learning (ML) models hinges on the selection of appropriate algorithms and their hyperparameters. This joint optimization task is commonly referred to as the Combined Algorithm Selection and Hyperparameter optimization (CASH) problem (Thornton et al., 2013; Bergstra & Bengio, 2012; Snoek et al., 2012). Traditionally, practitioners have relied on manual tuning, grid search, or Bayesian optimization techniques (Mockus et al., 1978; Shahriari et al., 2016) to navigate this complex search space. However, these approaches are computationally expensive and demand substantial domain expertise. This creates barriers to entry and limits the scalability of ML applications across diverse domains.

Large language models (LLMs) have recently shown strong capabilities in reasoning, knowledge synthesis, and problem-solving across domains (Wei et al., 2022). As they scale, they exhibit emergent behaviors that enable adaptation to new tasks by reusing prior experience in context (Brown et al., 2020; Dong et al., 2024). These behaviors have been interpreted as a form of in-context meta-learning, with transformers proposed as general-purpose meta-learners (Kirsch et al., 2024) and LLMs studied explicitly in this role (Coda-Forno et al., 2023). Much of this prior work has focused on demonstrating the phenomenon itself, often in synthetic or language-oriented tasks. By contrast, model and hyperparameter selection provides a practical and consequential setting in machine learning where generalization across tasks directly impacts performance and efficiency. If LLMs can transfer knowledge in this context, they may offer a new paradigm for addressing the CASH problem and extend our understanding of their adaptability beyond controlled demonstrations. This research introduces two prompting strategies for leveraging LLMs in model and hyperparameter selection. The Zero-Shot strategy relies solely on high-level task metadata, requiring no prior examples. The Meta-Informed strategy augments this by incorporating pairs of task metadata and well-performing model configurations from previous tasks, enabling more informed recommendations (Figure 1). Unlike prior work (Zheng et al., 2023; Zhang et al., 2024), our approach operates without iterative validation feedback. It also enables cross-task generalization in the meta-informed case. Importantly, we prompt the LLM to propose complete configurations consisting of both model families and associated hyperparameters, which can then be directly evaluated or integrated into downstream pipelines.

![](images/8b287f38d1acb800912d2a7a983c73e3f7fd3f78bc2a31d3c66beae663dcf516.jpg)  
Figure 1: Overview of the method. Each task is represented by metadata, and the LLM outputs model and hyperparameter configurations. The dotted arrow indicates the inclusion of prior-task metadata-configuration pairs in the meta-informed setting.

We evaluate both prompting strategies on tabular regression and classification tasks. Results show that LLMs, when properly prompted, can make surprisingly effective recommendations even in zero-shot settings where conventional methods often require extensive experimentation. The meta-informed strategy further improves performance by leveraging prior knowledge, often approaching or matching the quality of expert-guided selections. Taken together, these findings highlight the potential of LLMs as meta-learners in automated machine learning: they can reason about datasets, models, and hyperparameters with minimal tuning, offering a scalable and accessible alternative to traditional search-based or expert-driven workflows. This also complements concurrent applications of LLMs to other stages of the AutoML pipeline such as feature engineering with CAAFE (Hollmann et al., 2023).

The remainder of this paper is structured as follows. Section 2 reviews related work in hyperparameter optimization, meta-learning, and LLM-based methods. Section 3 introduces our formal problem setup and frames CASH as a meta-learning task. Section 4 presents a controlled synthetic experiment that motivates our approach by showing how LLM prompting can capture useful hyperparameter patterns in a simple setting. Section 5 then describes our methodology and evaluates LLM-based prompting strategies on a diverse suite of benchmark datasets. Section 6 discusses broader implications, limitations, and future directions. Finally, Section 7 summarizes our contributions.

## 2 RELATED WORK

Hyperparameter Optimization. Early work on hyperparameter optimization (HPO) relied on simple search strategies such as grid search and random search (Bergstra & Bengio, 2012). More sophisticated model-based methods, such as Bayesian optimization (BO), iteratively fit surrogate models to past evaluations and propose promising configurations (Bergstra et al., 2011; Snoek et al., 2012). Subsequent advances introduced multi-fidelity and bandit-based approaches, including Successive Halving (Jamieson & Talwalkar, 2016) and Hyperband (Li et al., 2017), which exploit early stopping to allocate resources efficiently. Later extensions sought to transfer knowledge across related tasks or account for computational budgets, for example through multi-task Bayesian optimization and compute-aware methods (Swersky et al., 2013; Golovin et al., 2017). These methods significantly improved efficiency but still treat each optimization task largely in isolation.

Meta-Learning for HPO. To overcome this limitation, meta-learning approaches aim to accelerate HPO by leveraging prior experience across tasks. Transfer Neural Processes (TNP) (Wei et al., 2021), for example, incorporate meta-knowledge such as surrogate models and historical trial data to improve sample efficiency. Meta-Bayesian optimization methods extend this idea by learning priors over surrogate models from related tasks, enabling faster convergence on new optimization problems (Feurer et al., 2015; Perrone et al., 2018). Other approaches, such as ALFA (Baik et al., 2020), adapt hyperparameters dynamically during training using a meta-learner, while SHSR (Borboudakis et al., 2023) prunes unpromising regions of the search space using past AutoML runs. PriorBand (Mallik et al., 2023) further accelerates HPO by combining expert beliefs with low-fidelity proxy tasks to guide search in deep learning pipelines. These methods illustrate the value of meta-knowledge, but they still assume a fixed model class.

The CASH Problem. In practice, algorithms and hyperparameters must be optimized jointly, formalized as the CASH problem (Thornton et al., 2013). A common approach is to treat model choice as a categorical hyperparameter, as in Auto-WEKA (Thornton et al., 2013) and Auto-sklearn (Feurer et al., 2015), but the resulting search space is large and expensive to explore. Bandit-based formulations address this by casting algorithm selection as arms with HPO inside each arm, e.g., MaxUCB (Balef et al., 2025), Rising Bandits (Li et al., 2020), and ER-UCB (Hu et al., 2021). These improve scalability but still depend on extensive search. In contrast, our method tackles CASH directly by generating model and hyperparameter configurations without relying on hierarchical search or bandit-style exploration.

LLM-Based HPO. LLMs have recently been applied to hyperparameter optimization, for example through iterative refinement with feedback or by combining with Bayesian optimization (Zhang et al., 2024; Mahammadli & Ertekin, 2025; Liu et al., 2025). While promising, these approaches treat HPO in isolation and require multiple interaction rounds. By contrast, we address the broader CASH problem, producing complete model–hyperparameter configurations in a single inference. AutoML-GPT (Zhang et al., 2023) explores full pipeline automation, including preprocessing, but depends on explicit task similarity matching. Our method is simpler and more practical: we use prior tasks only as in-context examples, letting the LLM adapt implicitly, and we evaluate directly on real-world tabular datasets under standard CASH protocols.

## 3 PROBLEM SETUP

We frame model and hyperparameter selection as a meta-learning problem. Let P<sub>T</sub> denote a distribution over machine learning tasks. For each task T ∼ P<sub>T</sub>, we are given a dataset D and a metadata representation M, which summarizes task-level properties such as input dimensionality, sample size, or distributional characteristics. Let θ ∈ Θ denote a model configuration, comprising both the model type and its associated hyperparameters. For a task T, let L(θ, T) denote the generalization error of configuration θ. The optimal configuration is defined as

$$
\theta^ {*} = \arg \min _ {\theta \in \Theta} L (\theta , \mathcal {T}).
$$

In practice, θ<sup>∗</sup> is unknown and must be approximated using train/validation/test splits of the dataset D.

Our objective is to learn a recommendation function f that maps task metadata to a high-performing configuration. Given a new task T , the function receives a metadata instance M along with k support examples {(M<sub>1</sub>, θ<sup>∗</sup>), . . . , (M<sub>k</sub>, θ<sup>∗</sup>)} obtained from past tasks. The function must then predict a configuration θ = f(M; M<sub>1:k</sub>, θ<sup>∗</sup> ) that performs well on T .

In our approach, f is implemented implicitly through in-context learning in a large language model: the LLM receives a prompt containing metadata and possibly prior examples, and outputs a predicted configuration θ. This reduces to a zero-shot setting when k = 0, where predictions must rely solely on M and prior knowledge encoded in the model. When k > 0, the model can perform meta-informed prediction by conditioning on past metadata–configuration pairs. To isolate and better understand this behavior, we first study a synthetic classification task where the optimal configuration θ<sup>∗</sup> can be computed analytically. We then proceed to evaluate on a suite of real-world tabular benchmark tasks.

## 4 MOTIVATION: SYNTHETIC RIDGE REGRESSION EXPERIMENT

Before evaluating LLM-based model selection on complex benchmarks, we first study a controlled synthetic task: predicting the optimal Ridge regularization parameter λ<sup>∗</sup> for a binary classifier trained on Gaussian data. This setup isolates the meta-learning objective while avoiding confounding factors such as model choice, hyperparameter interactions, and data splits.

Analytic Test Error. To evaluate hyperparameter predictions, we require the generalization error of Ridge regression as a function of λ ∈ Λ. Instead of using costly cross-validation, we leverage a closed-form expression from Random Matrix Theory (Theorem 1 in Appendix A.1), which provides exact test errors and enables precise computation of regret.

Remark (Applicability in low dimensions). Although Theorem 1 is formally derived for highdimensional settings, we verified that it remains accurate even for low-dimensional tasks (e.g., d = 2).

Synthetic Task Setup. Each task is represented by metadata (class sizes, means, covariances) and the LLM predicts λ<sup>∗</sup> from a fixed logarithmic grid

$$
\Lambda = \{1 0 ^ {- 4}, 1 0 ^ {- 3}, \dots , 1 0 ^ {3} \}.
$$

For meta-learning evaluation, the LLM is provided with k solved support tasks (M<sub>i</sub>, λ<sup>∗</sup>)<sub>1≤i≤k</sub> and a new target task M and must predict the optimal λ. We vary k ∈ {1, 2, 5, 10, 15, 20, 50, 100} to study how performance improves with more contextual examples.

For each trial, we compute the exact optimal λ<sup>∗</sup> for all tasks using Theorem 1, prompt the LLM with the support tasks and target metadata, and obtain a prediction λ<sup>ˆ</sup>. The predicted value is then rounded to the nearest grid point in Λ, and performance is measured by regret:

$$
\operatorname{Regret} = L (\hat {\lambda}) - L \left(\lambda^ {*}\right)
$$

Details on task generation and prompt construction are provided in Appendices A.2 and A.3, respectively.

To interpret LLM performance, we consider two baselines:

• Context-only: predicts the geometric mean of the support tasks’ optimal λ<sup>∗</sup> values, ignoring the target task metadata M. This tests whether the LLM simply regresses toward central values from context.

• Logistic regression; predicts λ<sup>∗</sup> directly from task metada features. This acts as lightweight supervised meta-learner, simulating the case where cross-task training data is available.

Consistent improvements over both baselines indicates that the LLM leverages task-specific for meaningful adaptation without supervised training.

We evaluate the Qwen 2.5 family (7B, 14B, 32B, 72B) (Qwen et al., 2025), across decoding temperatures {0.0, 0.2, 0.4, 0.6, 0.8}. Prompt templates are provided in Appendix A.3. To ensure valid outputs, generations are limited to 5 tokens with invalid predictions resampled.

Results. To assess the effect of model scale, Figure 2 shows regret as a function of k, the number of support tasks. The Qwen2.5 72B model consistently achieves the lowest regret, with its advantage over baselines growing as more context is provided. This indicates that the largest model not only adapts from a few examples, but also continues to benefit from larget support sets.

The baselines exhibit distinct limitations. The log-mean method matches LLMs for very small k but quickly saturates at a suboptimal level. Logistic regression improves more gradually and eventually surpasses the log mean, yet it remains far below the 72B model across all k.

Smaller LLMs (7B–32B) track the baselines closely and show limited or inconsistent gains as k increases, suggesting weaker in-context adaptation. By contrast, the 72B model demonstrates robust meta-learning: it surpasses both baselines even at large k and continues to improve steadily with more support tasks.

Finally, we verified that the decoding temperature (0.0–0.8) has no measurable effect on regret across any model, confirming that our results are robust to this choice (see Appendix A.4 for detailed plots). Overall, these findings suggest that sufficiently large LLMs can learn to generalize hyperparameter selection strategies from sparse supervision, without parameter updates.

![](images/d44b7322a3c13d21970ab32d856ee0da22bf72fa3c06e65c71a6377e496d322a.jpg)  
Figure 2: Regret vs. number of support tasks k, averaged across decoding temperatures. The dashed line represents a static geometric-mean baseline. Shaded regions denote 90% confidence intervals: for model predictions, intervals are computed from the standard error over 5000 trials (1000 per temperature); for the baselines, intervals reflect 1000 trials. The 72B model is the only model to consistently outperform the baselines as k increases, indicating scale-dependent emergence of in-context meta-learning.

## 5 METHODOLOGY AND EXPERIMENTS

We now describe our general evaluation framework and present empirical results on real-world tabular regression and classification benchmarks. The methodology extends the setup from Section 3, and the experiments test whether the in-context meta-learning behaviors observed in the synthetic ridge regression setting also emerge in practical classification and regression tasks.

## 5.1 METHODOLOGY

As formalized in Section 3, each task T is represented by a metadata block M , and the goal is to predict a configuration θ<sub>i</sub> consisting of a set of models and their hyperparameters. In our setting, this set is intended to form an ensemble: the LLM proposes multiple candidate models whose predictions are later combined through the ensembling pipeline. We implement this mapping f : M<sub>i</sub> 7→ θ<sub>i</sub> through in-context learning in a large language model.

```yaml
# Metadata for kaggle_abalone
## prediction_type
regression
## score_name
rmsle
## n_train: 90615 n_test: 60411
## features
total: 9
numeric: 8 categorical: 1
## missing_data
has_missing: False
## target_values min:
1 max: 29 mean: 9.697 std: 3.176
```

Task metadata. We summarize each dataset using a fixed Markdown-style template designed for compactness and interpretability. The metadata captures prediction type, evaluation metric, sample sizes, feature composition (numeric vs. categorical), missingness indicators, and target statistics. Rather than enu merating every feature, which would make prompts impractically long for high-dimensional datasets, the template records only aggregated statistics (e.g., counts of feature types, summary ranges). A simplified example for the abalone challenge is shown on the left, and the full schema is provided in Appendix C.1.

We compared Markdown and JSON encodings, finding that Markdown reduced token length by roughly 30% without degrading recommendation quality. This efficiency allows more support examples to be included in-context while keeping prompts short and interpretable.

Prompting strategies. We evaluate two prompting modes:

• Zero-Shot: the LLM receives only the target metadata M<sub>j</sub>, relying solely on pretrained knowledge.

• Meta-Informed: the LLM additionally observes a set of solved support tasks {(M<sub>i</sub>, θ<sup>∗</sup><sub>i</sub> )}<sup>k</sup><sub>i=1</sub>, all drawn from the same prediction type (classification or regression). In this setting, the model is explicitly asked to identify similarities between tasks before recommending θ<sub>j</sub>.

In practice, the Meta-Informed strategy assumes access to previous tasks along with high-performing configurations. For this study, we obtained such configurations by running extensive hyperparameter search with HEBO (Cowen-Rivers et al., 2022) on a set of tabular regression and classification tasks. To maximize performance, ensembles (or blends) were built from the resulting models. We refer to the models with the highest contributions to these ensembles as Context Blends, and use them as the source of support examples passed to the prompt.

Configuration schema and hyperparameter grids. The LLM is instructed to output a JSON object describing an ensemble of 10 models. For each supported family (CatBoost (Prokhorenkova et al., 2018), LightGBM, XGBoost (Chen & Guestrin, 2016), and scikit-learn MLP (Pedregosa et al., 2011)), we provide the model name, a list of valid hyperparameters, and a discrete grid of admissible values. This grid is included directly in the prompt, ensuring that the model generates configurations from a well-defined search space rather than free-form values. An excerpt of the schema is shown below (see Appendix F for full hyperparamater grids):

```json
{
    "models": {
    "catboost": {
    "columns": ["bootstrap_type", "border_count", "grow_policy", ...],
    "values": []
    },
    "lgbm": {
    "columns": ["boosting_type", "colsample_bynode", "drop_rate", ...],
    "values": []
    },
    ...
    }
}
```

Reasoning and output validation. We use the DeepSeek-R1 reasoning model (DeepSeek-AI et al., 2025), which naturally produces explanations of its choices. The LLM configuration is described in Appendix D. Invalid generations are rare, but we apply lightweight post-processing when they occur. If the LLM outputs a numeric value that falls outside the predefined hyperparameter grid, we project it to the nearest valid grid point. For non-numeric fields (e.g., categorical options) that cannot be matched, we discard the configuration and resample a fresh output. Likewise, if the JSON structure itself is malformed, the entire configuration is rejected and regenerated. Each run uses a different set of support examples, ensuring robustness to contextual variation.

Prompt length and overhead. Prompt lengths remain modest: Zero-Shot prompts contain only one metadata block, while Meta-Informed prompts add up to k support examples. In practice, the LLM forward pass incurs negligible cost compared to training the resulting models, making the overhead essentially free relative to model training.

Ensembling pipeline. Each LLM call outputs 10 configurations, which we treat as candidate base models. We train these with cross-validation bagging and then combine their predictions using feedforward greedy blending (Caruana et al., 2004). This procedure is applied consistently to LLMbased and baseline methods, providing a fair comparison and reflecting common ML ensembling practice.

## 5.2 DATASETS

We evaluate our method on 22 Kaggle tabular challenges spanning both regression and classification. The benchmark covers a mix of “playground” competitions (synthetic or repurposed datasets) and “featured” challenges (industrial or scientific applications), providing a broad spectrum of problem settings. Kaggle tasks are particularly suitable for this study because they provide standardized train/test splits, diverse evaluation metrics, and well-documented leaderboards, which together ensure reproducibility and facilitate comparison with baselines.

Prediction types range from regression to binary and multi-class classification, with metrics including error-based losses (RMSE, MAE, RMSLE), probabilistic measures (AUC, log-loss, NLL), and discrete scores (accuracy, F ). Dataset scales vary widely from fewer than 2,000 training points (horses) to several hundred thousand (media, insurance), while feature dimensionality ranges from fewer than 10 (abalone) to over a thousand (molecules). This diversity ensures coverage of small vs. large data regimes, low- vs. high-dimensional settings, and synthetic vs. real-world tasks. The full dataset list with detailed statistics is provided in Table 2 in the Appendix.

## 5.3 BASELINES

We compare LLM-based recommendations against four baselines representing different strategies for the CASH problem (full details in Appendix G): Context-Random (uniformly samples model–hyperparameter configurations from the same reference pool as the one passed to the LLM), Random-Hyperopt (at each step, uniformly samples a model family and then applies a hyperparam eter optimizer within that family), LGBM-Hyperopt (optimizer restricted to LightGBM, capturing the strength of a single tuned family), and MaxUCB-Hyperopt (treats each family as a bandit arm, selecting the one with the highest upper-confidence bound before a single optimization step (Balef et al., 2025)). Context Blends consist of ensembles obtained from an extensive hyperparameter search. They provide upper-bound baselines: they achieve high performance through extensive search, and thus set the performance we seek to approach under a much more limited budget. All -Hyperopt baselines use HEBO (Cowen-Rivers et al., 2022), chosen for its strong and consistent performance across diverse tasks (Kegl, 2023)<sup>1</sup>.

## 5.4 EVALUATION METRIC

We assess blend quality using the private leaderboard percentile rank (p<sub>rank</sub>), which measures the percentage of submissions beaten by a given configuration on Kaggle’s hidden test set. A value of p<sub>rank</sub> = 100 indicates the top submission on the leaderboard, while p<sub>rank</sub> = 0 corresponds to the lowest. This metric is scale-invariant across datasets with different evaluation metrics and directly reflects the competitive standard of Kaggle challenges. We report mean p across tasks, with uncertainty estimated from the standard error over random seeds.

## 5.5 PERFORMANCE COMPARISON

We compare LLM-generated ensembles against the baselines introduced in Section 5.3, using the private leaderboard percentile rank (p<sub>rank</sub>; higher is better) as our evaluation metric. For fairness, all methods are restricted to training exactly 10 models on each dataset. This provides a comparable runtime budget across methods, since model training is the dominant cost irrespective of how configurations are proposed.

Results. Blend quality is measured using the private leaderboard percentile rank (p-rank; higher is better) after training on the Kaggle datasets. Figure 3 summarizes the average performance across 22 datasets. Meta-Informed achieves the strongest LLM-driven performance (72.7), surpassing both Zero-Shot (70.4) and Context-Random (70.0), while clearly outperforming Hyperopt based baselines including the best one Random-Hyperopt (65.7). Although the AutoML-derived Context Blends remains higher (77.7), this performance is achieved at

![](images/e5d4770885c9872da3d13bbc76fe201ff4c7283c48cc77a66035a3aa1363e952.jpg)  
Figure 3: Comparison of prompting strategies and baselines in terms of p<sub>rank</sub>. The Context Blends produced by AutoML performance for each challenge are shown as a reference. Error bars indicate 90% confidence intervals of the mean across 8 ran dom seeds per dataset.

the cost of a much more expensive procedure, whereas our strategies rely on training only 10 models. Importantly, the significant improvement of Meta-Informed over Context-Random indicates that the LLM is not merely sampling from the metadata, but is leveraging past tasks’ information in a way that reflects genuine adaptation. Finally, across most datasets (Table 1), LLM-based methods exhibit lower uncertainty than Hyperopt baselines, indicating more stable performance. A more detailed analysis of per-dataset patterns is provided in Appendix B.2.

Table 1: Kaggle p-rank results across all challenges. Uncertainty is reported as ± values, representing the 90% confidence interval based on the standard error across 8 random seeds.  
![](images/e811b4c3f415d0fa7d91647a352299d66c4de0db6e133929e4159bac486bed9b.jpg)

## 5.6 PERFORMANCE EFFICIENCY

To complement performance ranking, we also evaluate efficiency relative to standard hyperparameter optimization. For this comparison, we focus on a subset of six datasets: abalone, blueberry, covertype, heat flux fi, horses, and media.

![](images/de451809d740f18add6c5e22e583e5d7937c93b7092b13b7c9ad7ce3b40c2a74.jpg)  
Figure 4: p<sub>rank</sub> over training rounds for Random-Hyperopt, MaxUCB-Hyperopt, Meta-Informed, and Zero-Shot across the six selected datasets. Error bars indicate 90% confidence intervals using standard error across 8 seeds.

We define one round as training a single model configuration followed by its integration into the blending pipeline, ensuring all methods incur the same per-round cost. The LLM based methods (Zero-Shot and Meta-Informed) produce exactly ten configurations in a single forward pass and thus correspond to a budget of 10 rounds. By contrast, Random-Hyperopt and MaxUCB-Hyperopt can continue to propose new configurations sequentially and we evaluate their performance after 5, 10, 20 and 50 rounds.

Results. On five of these six datasets, the LLM based methods match or exceed performance of Hyperopt ones within the same budget of ten training rounds, while Hyperopt methods seems to require substantially more rounds to achieve similar performance (Figure 4). This highlights an efficiency advantage when measured on a per-round basis: LLM-based methods deliver highquality configurations immediately, whereas Hyperopt ones improve only gradually through extended exploration. In practice, this advantage could be even more pronounced since LLMs produce all of their candidates in a single inference step. This means that the full set of configurations is available upfront and can be trained in parallel, while Hyperopt methods must generate candidates one at a time, limiting opportunities for parallelization and slowing down the overall search process.

## 5.7 INTERPRETABILITY

Another advantage of LLM-based methods is interpretability. Unlike conventional hyperparameter optimization, which produces configurations without explanation, the LLM generates structured outputs accompanied by reasoning traces. These traces highlight how the model can relate task metadata to past examples when proposing new model–hyperparameter ensembles. For example, the LLM often explains its choices by linking dataset properties to its choices such as favoring CatBoost on feature sets dominated by categorical variables, or suggesting deeper trees when the regression task involves many numeric features. Appendix E presents selected reasoning traces that illustrate how the model draws on prior tasks and/or its internal knowledge to guide model and hyperparameter recommendations.

## 6 DISCUSSION

While our results establish the competitiveness of LLM-based CASH strategies, they also outline challenges that remain to be addressed. As detailed in Appendix B.2, performance on small datasets or those with extreme feature-to-sample ratios is less consistent, pointing to a dependence on richer metadata for reliable adaptation. This suggests that characterizing the conditions under which LLMs succeed or fail will be an important direction for future work. The methods proved stable to shuffling the order of items within the prompt (Appendix H), suggesting that performance is not strongly tied to positional artifacts. Finally, our study restricted evaluation to four model families for tractability, but extending coverage to a broader set of models and hyperparameters will be essential for assessing generality and exploring the full potential of LLM-based CASH.

## 7 CONCLUSION

Our experiments show that large language models can exploit metadata from support tasks to recommend models and hyperparameters competitively without iterative search. They also provide strong task-dependent defaults, offering practitioners a practical starting point without extensive tuning. These results demonstrate the viability of LLMs as in-context meta-learners for the CASH problem and highlight their potential as an efficient complement to conventional AutoML pipelines.

## REPRODUCIBILITY STATEMENT

Details of the synthetic experiment protocol are given in Appendix A. All datasets used in this work are publicly available Kaggle challenges, with detailed statistics and links provided in Appendix B. For the Kaggle experiments, metadata schemas, prompt templates, base model grids, and LLM configurations are specified in Appendices C, F, and D. Baseline implementations follow published protocols, with hyperparameter search details described in Section 5.3 and Appendix G. To further ensure reproducibility, we will release the code to reproduce the experiments once the paper has been accepted at [Link hidden for review].

## REFERENCES

Sungyong Baik, Myungsub Choi, Janghoon Choi, Heewon Kim, and Kyoung Mu Lee. Meta-learning with adaptive hyperparameters. In Proceedings of the 34th International Conference on Neural Information Processing Systems, NIPS ’20, Red Hook, NY, USA, 2020. Curran Associates Inc. ISBN 9781713829546.

Amir Rezaei Balef, Claire Vernade, and Katharina Eggensperger. Put cash on bandits: A max k-armed problem for automated machine learning, 2025. URL https://arxiv.org/abs/ 2505.05226.

James Bergstra and Y. Bengio. Random search for hyper-parameter optimization. The Journal of Machine Learning Research, 13:281–305, 03 2012.

James Bergstra, Remi Bardenet, Yoshua Bengio, and Bal´ azs K´ egl. Algorithms for hyper-´ parameter optimization. In J. Shawe-Taylor, R. Zemel, P. Bartlett, F. Pereira, and K.Q. Weinberger (eds.), Advances in Neural Information Processing Systems, volume 24. Curran Associates, Inc., 2011. URL https://proceedings.neurips.cc/paper\_files/paper/ 2011/file/86e8f7ab32cfd12577bc2619bc635690-Paper.pdf.

Giorgos Borboudakis, Paulos Charonyktakis, Konstantinos Paraschakis, and Ioannis Tsamardinos. A meta-level learning algorithm for sequential hyper-parameter space reduction in automl. arXiv preprint arXiv:2312.06305, 2023.

Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, Chris Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin (eds.), Advances in Neural Information Processing Systems, volume 33, pp. 1877–1901. Curran Associates, Inc., 2020. URL https://proceedings.neurips.cc/paper\_files/paper/ 2020/file/1457c0d6bfcb4967418bfb8ac142f64a-Paper.pdf.

Rich Caruana, Alexandru Niculescu-Mizil, Geoff Crew, and Alex Ksikes. Ensemble selection from libraries of models. In Proceedings of the Twenty-First International Conference on Machine Learning, ICML ’04, pp. 18, New York, NY, USA, 2004. Association for Computing Machinery. ISBN 1581138385. doi: 10.1145/1015330.1015432. URL https://doi.org/10.1145/ 1015330.1015432.

Tianqi Chen and Carlos Guestrin. XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’16, pp. 785–794, New York, NY, USA, 2016. ACM. ISBN 978-1-4503-4232-2. doi: 10.1145/2939672.2939785. URL http://doi.acm.org/10.1145/2939672.2939785.

Julian Coda-Forno, Marcel Binz, Zeynep Akata, Matthew Botvinick, Jane X Wang, and Eric Schulz. Meta-in-context learning in large language models. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https://openreview.net/forum?id= sx0xpaO0za.

Romain Couillet and Merouane Debbah. Random matrix methods for wireless communications. Cambridge University Press, 2011.

Alexander Cowen-Rivers, Wenlong Lyu, Rasul Tutunov, Zhi Wang, Antoine Grosnit, Ryan-Rhys Griffiths, Alexandre Maravel, Jianye Hao, Jun Wang, Jan Peters, and Haitham Bou Ammar. Hebo: Pushing the limits of sample-efficient hyperparameter optimisation. Journal of Artificial Intelligence Research, 74, 07 2022.

DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F. Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, Aixin Liu, Bing Xue, Bingxuan Wang, Bochao Wu, Bei Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Qu, Hui Li, Jianzhong Guo, Jiashi Li, Jiawei Wang, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, J. L. Cai, Jiaqi Ni, Jian Liang, Jin Chen, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Liang Zhao, Litong Wang, Liyue Zhang, Lei Xu, Leyi Xia, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Meng Li, Miaojun Wang, Mingming Li, Ning Tian, Panpan Huang, Peng Zhang, Qiancheng Wang, Qinyu Chen, Qiushi Du, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, R. J. Chen, R. L. Jin, Ruyi Chen, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shengfeng Ye, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, S. S. Li, Shuang Zhou, Shaoqing Wu, Shengfeng Ye, Tao Yun, Tian Pei, Tianyu Sun, T. Wang, Wangding Zeng, Wanjia Zhao, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, W. L. Xiao, Wei An, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xiaowen Sun, Xiaoxiang Wang, Xinnan Song, Xinyi Zhou, Xianzu Wang, Xinxia Shan, Y. K. Li, Y. Q. Wang, Y. X. Wei, Yang Zhang, Yanhong Xu, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Yu, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yuan Ou, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Y. X. Zhu, Yanhong Xu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Ying Tang, Yukun Zha, Yuting Yan, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhicheng Ma, Zhigang Yan, Zhiyu Wu, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Zizheng Pan, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, and Zhen Zhang. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning, 2025. URL https://arxiv.org/abs/2501.12948.

Qingxiu Dong, Lei Li, Damai Dai, Ce Zheng, Jingyuan Ma, Rui Li, Heming Xia, Jingjing Xu, Zhiyong Wu, Baobao Chang, Xu Sun, Lei Li, and Zhifang Sui. A survey on in-context learning. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pp. 1107–1128, Miami, Florida, USA, November 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.emnlp-main. 64. URL https://aclanthology.org/2024.emnlp-main.64/.

Matthias Feurer, Aaron Klein, Katharina Eggensperger, Jost Springenberg, Manuel Blum, and Frank Hutter. Efficient and robust automated machine learning. In C. Cortes, N. Lawrence, D. Lee, M. Sugiyama, and R. Garnett (eds.), Advances in Neural Information Processing Systems, volume 28. Curran Associates, Inc., 2015. URL https://proceedings.neurips.cc/paper\_files/paper/2015/file/ 11d0e6287202fced83f79975ec59a3a6-Paper.pdf.

Daniel Golovin, Benjamin Solnik, Subhodeep Moitra, Greg Kochanski, John Karro, and D. Sculley. Google vizier: A service for black-box optimization. In Proceedings ofthe 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’17, pp. 1487–1495, New York, NY, USA, 2017. Association for Computing Machinery. ISBN 9781450348874. doi: 10.1145/3097983.3098043. URL https://doi.org/10.1145/3097983.3098043.

Noah Hollmann, Samuel Muller, and Frank Hutter. Large language models for automated data¨ science: Introducing CAAFE for context-aware automated feature engineering. In Thirty-seventh

Conference on Neural Information Processing Systems, 2023. URL https://openreview. net/forum?id=9WSxQZ9mG7.

Yi-Qi Hu, Xu-Hui Liu, Shu-Qiao Li, and Yang Yu. Cascaded algorithm selection with extreme-region ucb bandit. IEEE Transactions on Pattern Analysis and Machine Intelligence, PP:1–1, 07 2021. doi: 10.1109/TPAMI.2021.3094844.

Kevin Jamieson and Ameet Talwalkar. Non-stochastic best arm identification and hyperparameter optimization. In Arthur Gretton and Christian C. Robert (eds.), Proceedings of the 19th International Conference on Artificial Intelligence and Statistics, volume 51 of Proceedings of Machine Learning Research, pp. 240–248, Cadiz, Spain, 09–11 May 2016. PMLR. URL https://proceedings.mlr.press/v51/jamieson16.html.

Balazs Kegl. A systematic study comparing hyperparameter optimization engines on tabular data, 2023. URL https://arxiv.org/abs/2311.15854.

Louis Kirsch, James Harrison, Jascha Sohl-Dickstein, and Luke Metz. General-purpose in-context learning by meta-learning transformers, 2024. URL https://arxiv.org/abs/2212. 04458.

Lisha Li, Kevin Jamieson, Giulia DeSalvo, Afshin Rostamizadeh, and Ameet Talwalkar. Hyperband: a novel bandit-based approach to hyperparameter optimization. J. Mach. Learn. Res., 18(1): 6765–6816, January 2017. ISSN 1532-4435.

Yang Li, Jiang Jiawei, Jinyang Gao, Yingxia Shao, Ce Zhang, and Bin Cui. Efficient automatic cash via rising bandits. Proceedings ofthe AAAI Conference on Artificial Intelligence, 34:4763–4771, 04 2020. doi: 10.1609/aaai.v34i04.5910.

Siyi Liu, Chen Gao, and Yong Li. AgentHPO: Large language model agent for hyper-parameter optimization. In The Second Conference on Parsimony and Learning (Proceedings Track), 2025. URL https://openreview.net/forum?id=HU3yfXcoKU.

Kanan Mahammadli and Seyda Ertekin. Sequential large language model-based hyper-parameter optimization, 2025. URL https://arxiv.org/abs/2410.20302.

Neeratyoy Mallik, Eddie Bergman, Carl Hvarfner, Danny Stoll, Maciej Janowski, Marius Lindauer, Luigi Nardi, and Frank Hutter. Priorband: Practical hyperparameter optimization in the age of deep learning. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https://openreview.net/forum?id=uoiwugtpCH.

Jonas Mockus, Vytautas Tiesis, and Antanas Zilinskas. The application of Bayesian methods for seeking the extremum. Towards Global Optimization, 2(117-129):2, 1978.

Fabian Pedregosa, Gael Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier¨ Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, et al. Scikit-learn: Machine learning in Python. Journal ofmachine learning research, 12(Oct):2825–2830, 2011.

Valerio Perrone, Rodolphe Jenatton, Matthias W. Seeger, and C. Archambeau. Scalable hyperparameter transfer learning. In Neural Information Processing Systems, 2018. URL https: //api.semanticscholar.org/CorpusID:54035096.

Liudmila Ostroumova Prokhorenkova, Gleb Gusev, Aleksandr Vorobev, Anna Veronika Dorogush, and Andrey Gulin. Catboost: unbiased boosting with categorical features. In Samy Bengio, Hanna M. Wallach, Hugo Larochelle, Kristen Grauman, Nicolo Cesa-Bianchi, and Roman Garnett\` (eds.), NeurIPS, pp. 6639–6649, 2018. URL http://dblp.uni-trier.de/db/conf nips/nips2018.html#ProkhorenkovaGV18.

Qwen, :, An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tianyi Tang, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, and Zihan Qiu. Qwen2.5 technical report, 2025. URL https://arxiv.org/abs/2412.15115.

Bobak Shahriari, Kevin Swersky, Ziyun Wang, Ryan P. Adams, and Nando de Freitas. Taking the human out of the loop: A review of bayesian optimization. Proceedings ofthe IEEE, 104:148–175, 2016. URL https://api.semanticscholar.org/CorpusID:14843594.

Jasper Snoek, Hugo Larochelle, and Ryan P Adams. Practical bayesian optimization of machine learning algorithms. In F. Pereira, C.J. Burges, L. Bottou, and K.Q. Weinberger (eds.), Advances in Neural Information Processing Systems, volume 25. Curran Associates, Inc., 2012. URL https://proceedings.neurips.cc/paper\_files/paper/ 2012/file/05311655a15b75fab86956663e1819cd-Paper.pdf.

Kevin Swersky, Jasper Snoek, and Ryan P Adams. Multi-task bayesian optimization. In C.J. Burges, L. Bottou, M. Welling, Z. Ghahramani, and K.Q. Weinberger (eds.), Advances in Neural Information Processing Systems, volume 26. Curran Associates, Inc., 2013. URL https://proceedings.neurips.cc/paper\_files/paper/2013/ file/f33ba15effa5c10e873bf3842afb46a6-Paper.pdf.

Chris Thornton, Frank Hutter, Holger H. Hoos, and Kevin Leyton-Brown. Auto-weka: combined selection and hyperparameter optimization of classification algorithms. In Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’13, pp. 847–855, New York, NY, USA, 2013. Association for Computing Machinery. ISBN 9781450321747. doi: 10.1145/2487575.2487629. URL https://doi.org/10.1145/ 2487575.2487629.

Malik Tiomoko, Romain Couillet, and Hafiz Tiomoko. Large dimensional analysis and improvement of multi task learning. arXiv preprint arXiv:2009.01591, 2020.

Yiwei Wang, Yujun Cai, Muhao Chen, Yuxuan Liang, and Bryan Hooi. Primacy effect of ChatGPT. In Houda Bouamor, Juan Pino, and Kalika Bali (eds.), Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 108–115, Singapore, December 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.emnlp-main.8. URL https://aclanthology.org/2023.emnlp-main.8/.

Ziqi Wang, Hanlin Zhang, Xiner Li, Kuan-Hao Huang, Chi Han, Shuiwang Ji, Sham M. Kakade, Hao Peng, and Heng Ji. Eliminating position bias of language models: A mechanistic approach. In The Thirteenth International Conference on Learning Representations, 2025. URL https: //openreview.net/forum?id=fvkElsJOsN.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H. Chi, Quoc V. Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large language models. In Proceedings ofthe 36th International Conference on Neural Information Processing Systems, NIPS ’22, Red Hook, NY, USA, 2022. Curran Associates Inc. ISBN 9781713871088.

Ying Wei, Peilin Zhao, and Junzhou Huang. Meta-learning hyperparameter performance prediction with neural processes. In Marina Meila and Tong Zhang (eds.), Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pp. 11058–11067. PMLR, 18–24 Jul 2021. URL https://proceedings.mlr. press/v139/wei21c.html.

Michael R. Zhang, Nishkrit Desai, Juhan ae, Jonathan Lorraine, and Jimmy. Using large language models for hyperparameter optimization, 2024. URL https://arxiv.org/abs/2312. 04528.

Shujian Zhang, Chengyue Gong, Lemeng Wu, Xingchao Liu, and Mingyuan Zhou. Automl-gpt: Automatic machine learning with gpt, 2023. URL https://arxiv.org/abs/2305.02499.

Mingkai Zheng, Xiu Su, Shan You, Fei Wang, Chen Qian, Chang Xu, and Samuel Albanie. Can gpt-4 perform neural architecture search?, 04 2023.

## Appendix

A Synthetic Ridge Experiment 15  
A.1 Closed-Form Test Error . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . A.1 Closed-Form Test Error 15  
A.2 Task Generation Procedure 17  
A.3 Prompts 17  
A.4 Effect of Decoding Temperature 19  
B Kaggle Benchmark Details 20  
B.1 Kaggle Challenges 20  
B.2 Per-Challenge Results 20  
C Prompting Schemas 22  
C.1 Current Task Description Format 22  
C.2 Zero-Shot Setting 23  
C.3 Meta-Informed Setting 24  
D Chat API Configuration and Defaults 24  
E Example Reasoning Traces 24  
F Base Model Details 27  
G Baselines description 27  
G.1 Context-Random 27  
G.2 Random-Hyperopt 27  
G.3 LGBM-Hyperopt 27  
G.4 MaxUCB-Hyperopt 28  
H Robustness to Prompt Shuffling 29

## A SYNTHETIC RIDGE EXPERIMENT

## A.1 CLOSED-FORM TEST ERROR

Notation. Throughout the appendix, bold uppercase letters (e.g. A) denote matrices, bold lowercase letters (e.g. x) denote vectors, and plain lowercase letters (e.g. x) denote scalars. We use ∥x∥<sub>2</sub> for the Euclidean norm of a vector, ∥A∥ for the spectral (operator) norm of a matrix, and ∥A∥<sub>F</sub> for its Frobenius norm. For two sequences of real numbers u and v , the notation u = O(v ) indicates that |u /v | remains bounded (as n → ∞), typically with high probability. Expectation is denoted by E[·].

Setup. We consider a binary classification problem in d-dimensional space. Fix a dimension d ∈ N. We observe a labeled training sample

$$
\left\{\left(\mathbf {x} _ {i}, y _ {i}\right) \right\} _ {i = 1} ^ {n},
$$

where for each i = 1, . . . , n:

• x<sub>i</sub> ∈ R<sup>d</sup> is the d-dimensional feature vector,

• y<sub>i</sub> ∈ {+1, −1} is the corresponding class label.

We assume that the data come from a mixture of two Gaussian classes:

$$
\mathbf {x} \left| y = + 1 \sim \mathcal {N} (\mu_ {1}, \boldsymbol {\Sigma} _ {1}), \quad \mathbf {x} \right| y = - 1 \sim \mathcal {N} (\mu_ {2}, \boldsymbol {\Sigma} _ {2}),
$$

Let n<sub>k</sub> be the number of training samples from class k ∈ {1, 2}, n = n<sub>1</sub> + n<sub>2</sub>. Define class proportions c<sub>k</sub> := n<sub>k</sub>/n. Denote

$$
\mathbf {C} _ {k} := \boldsymbol {\Sigma} _ {k} + \mu_ {k} \boldsymbol {\mu} _ {k} ^ {\top} \in \mathbb {R} ^ {d \times d}, \qquad k = 1, 2.
$$

Ridge regression classifier. Given the training set {(x<sub>i</sub>, y<sub>i</sub>)}<sup>n</sup> with x<sub>i</sub> ∈ R<sup>d</sup> and y<sub>i</sub> ∈ {+1, −1}, we train a ridge regression classifier (least-squares with ℓ<sub>2</sub> penalty). Specifically, for a regularization parameter λ > 0 we solve

$$
\widehat {\mathbf {w}} (\lambda) = \arg \min _ {\mathbf {w} \in \mathbb {R} ^ {d}} \frac {1}{n} \sum_ {i = 1} ^ {n} \left(y _ {i} - \mathbf {w} ^ {\top} \mathbf {x} _ {i}\right) ^ {2} + \lambda \| \mathbf {w} \| _ {2} ^ {2}.\tag{1}
$$

This is the standard ridge regression problem. Its closed-form solution is

$$
\widehat {\mathbf {w}} (\lambda) = \left(\mathbf {X} ^ {\top} \mathbf {X} / n + \lambda \mathbf {I} _ {d}\right) ^ {- 1} \mathbf {X} ^ {\top} \mathbf {y} / n,\tag{2}
$$

where X ∈ R<sup>n×d</sup> is the data matrix with rows x<sup>⊤</sup><sub>i</sub> and y = (y<sub>1</sub>, . . . , y<sub>n</sub>)<sup>⊤</sup> the label vector.

Given a new test point x ∈ R<sup>d</sup>, the classifier computes the score

$$
s (\mathbf {x}) = \widehat {\mathbf {w}} (\lambda) ^ {\top} \mathbf {x},\tag{3}
$$

which is then compared to a decision threshold (e.g. zero or an optimally chosen η<sup>⋆</sup>) to produce a predicted label.

All formulas below are deterministic equivalents / asymptotic formulas obtained by the standard Gaussian and random-matrix approximations used to derive fixed point equations.

Assumption 1. (Regularity / high-dimensional regime) The feature dimension d and the sample sizes n<sub>k</sub> grow so that: d, n<sub>1</sub>, n<sub>2</sub> → ∞ with d/n → γ ∈ (0, ∞) and c<sub>k</sub> = n<sub>k</sub>/n → c¯<sub>k</sub> ∈ (0, ∞). The family of pair (Σ<sub>1</sub>, Σ<sub>2</sub>) is uniformly bounded in operator norm and their empirical spectral distributions admit limits.

Auxiliary fixed point definitions. For a given λ > 0 we seek δ = (δ , δ ) ∈ R<sup>2</sup> and a matrix Q<sup>¯</sup> (λ) ∈ R<sup>d×d</sup> defined implicitly by the equations

$$
\bar {\mathbf {Q}} (\lambda) := \left(\sum_ {k = 1} ^ {2} \frac {c _ {k}}{1 + \delta_ {k}} \mathbf {C} _ {k} + \lambda \mathbf {I} _ {d}\right) ^ {- 1},\tag{4}
$$

$$
\delta_ {k} = \frac {1}{n} \mathrm{tr} \big (\mathbf {C} _ {k} \bar {\mathbf {Q}} (\lambda) \big), \qquad k = 1, 2.\tag{5}
$$

The existence and uniqueness of a positive solution follow under the above regularity conditions; numerically δ is found by simple fixed-point iteration.

Define the diagonal scaling matrix and the (scaled) mean matrix

$$
\mathcal {D} _ {\delta} := \mathrm{diag} \bigl (\frac {1}{1 + \delta_ {1}}, \frac {1}{1 + \delta_ {2}} \bigr), \qquad \mathbf {M} _ {\delta} := \mathcal {D} _ {\delta} \left[ \begin{array}{c} \mu_ {1} ^ {\top} \\ \mu_ {2} ^ {\top} \end{array} \right] \in \mathbb {R} ^ {2 \times d}.
$$

We also define two d × d matrices K , K and two 2-vectors d<sup>(1)</sup>, d<sup>(2)</sup> through the linear algebraic operations below:

$$
\mathbf {V} := \frac {1}{n} \left[ \begin{array}{c c} \operatorname{tr} (\mathbf {C} _ {1} \bar {\mathbf {Q}} \mathbf {C} _ {1} \bar {\mathbf {Q}}) & \operatorname{tr} (\mathbf {C} _ {1} \bar {\mathbf {Q}} \mathbf {C} _ {2} \bar {\mathbf {Q}}) \\ \operatorname{tr} (\mathbf {C} _ {2} \bar {\mathbf {Q}} \mathbf {C} _ {1} \bar {\mathbf {Q}}) & \operatorname{tr} (\mathbf {C} _ {2} \bar {\mathbf {Q}} \mathbf {C} _ {2} \bar {\mathbf {Q}}) \end{array} \right], \qquad \mathbf {A} := \mathrm{diag} \Bigl (\frac {c _ {1}}{(1 + \delta_ {1}) ^ {2}}, \frac {c _ {2}}{(1 + \delta_ {2}) ^ {2}} \Bigr),
$$

$$
\mathbf {t} ^ {(j)} := \left[ \begin{array}{c} \frac {1}{n}   \mathrm{tr} (\mathbf {C} _ {1} \bar {\mathbf {Q}} \boldsymbol {\Sigma} _ {j} \bar {\mathbf {Q}}) \\ \frac {1}{n}   \mathrm{tr} (\mathbf {C} _ {2} \bar {\mathbf {Q}} \boldsymbol {\Sigma} _ {j} \bar {\mathbf {Q}}) \end{array} \right], \qquad j = 1, 2,
$$

$$
\mathbf {d} ^ {(j)} := (\mathbf {I} _ {2} - \mathbf {V A}) ^ {- 1} \mathbf {t} ^ {(j)}, \qquad j = 1, 2,
$$

and then

$$
\mathbf {K} _ {j} := \bar {\mathbf {Q}} \boldsymbol {\Sigma} _ {j} \bar {\mathbf {Q}} + \frac {c _ {2} d _ {1} ^ {(j)}}{(1 + \delta_ {1}) ^ {2}} \bar {\mathbf {Q}} \mathbf {C} _ {1} \bar {\mathbf {Q}} + \frac {c _ {1} d _ {2} ^ {(j)}}{(1 + \delta_ {2}) ^ {2}} \bar {\mathbf {Q}} \mathbf {C} _ {2} \bar {\mathbf {Q}}, \quad j = 1, 2.
$$

Define the asymptotic (deterministic) class scores’ means and variances as follows.

Let y be the vector of training labels with entries +1 for class 1 samples and −1 for class 2 samples, and write J ∈ R<sup>n×2</sup> for the class indicator matrix with columns equal to the indicators of class membership. Then the limiting (deterministic) score means are

$$
m _ {k} = \frac {1}{n} \mathbf {y} ^ {\top} \mathbf {J M} _ {\delta} \bar {\mathbf {Q}} \mu_ {k}, \qquad k = 1, 2,
$$

and the limiting score variances are

$$
v _ {k} = \frac {1}{n ^ {2}} \Big (\mathbf {y} ^ {\top} \mathbf {V} ^ {(k)} \mathbf {y} + \mathbf {y} ^ {\top} \mathbf {J M} _ {\delta} \mathbf {K} _ {k} \mathbf {M} _ {\delta} ^ {\top} \mathbf {J} ^ {\top} \mathbf {y} - 2 \mathbf {y} ^ {\top} \mathbf {J M} _ {\delta , \Delta} ^ {(k)} \bar {\mathbf {Q}} \mathbf {M} _ {\delta} ^ {\top} \mathbf {J} ^ {\top} \mathbf {y} \Big),
$$

where V<sup>(k)</sup> is the diagonal matrix whose entries are the per-sample variances built from tr(Σ<sub>i</sub>K<sub>k</sub>)/(1 + δ<sub>i</sub>)<sup>2</sup>, and M<sup>(k)</sup><sub>δ,∆</sub> is the matrix built from the traces tr(Σ<sub>i</sub>K<sub>k</sub>).

Theorem 1 (Asymptotic Gaussianity and deterministic test error). Under the assumptions above,for any fixed regularization λ > 0 the distribution of the ridge score s(x) = wb (λ)<sup>⊤</sup>x conditional on x belonging to class k converges in distribution to a Gaussian with mean m<sub>k</sub> and variance v<sub>k</sub> as d, n → ∞. That is,

$$
s (\mathbf {x}) \mid (\mathbf {x} \sim c l a s s k) \stackrel {d} {\rightarrow} \mathcal {N} (m _ {k}, v _ {k}), \qquad k = 1, 2,
$$

where m<sub>k</sub>, v<sub>k</sub> are given by the deterministic formulas above (they are computed from the unique solution of the fixed point system equation 4–equation 5 together with the algebraic definitions of K<sub>k</sub>).

Consequently, the asymptotic test error (balanced between the two classes) for the optimal threshold η<sup>⋆</sup> that minimizes the misclassification probability equals

$$
\mathcal {E} (\lambda) = \frac {1}{2} \Phi \bigg (\frac {\eta^ {\star} - m _ {\mathrm{max}}}{\sqrt {v _ {\mathrm{max}}}} \bigg) + \frac {1}{2} \bigg (1 - \Phi \bigg (\frac {\eta^ {\star} - m _ {\mathrm{min}}}{\sqrt {v _ {\mathrm{min}}}} \bigg) \bigg),
$$

where m<sub>max</sub> = max{m<sub>1</sub>, m<sub>2</sub>}, m<sub>min</sub> = min{m<sub>1</sub>, m<sub>2</sub>}, and v<sub>max</sub>, v<sub>min</sub> are the variances corresponding to those means. The optimal threshold η<sup>⋆</sup> is the solution of

$$
\frac {1}{\sqrt {v _ {1}}} (\eta - m _ {1}) = \pm \frac {1}{\sqrt {v _ {2}}} (\eta - m _ {2}),
$$

Proofsketch. The proof is a combination of two standard ingredients:

1. Deterministic equivalents / resolventfixed point. Using standard random-matrix techniques (resolvent identities and deterministic equivalents for sample covariance resolvents) (Couillet & Debbah, 2011, Chapter 6), one shows that the random matrix inverse that appears in the ridge formula concentrates around the deterministic matrix Q<sup>¯</sup> (λ) defined in equation 4 and that the scalar traces (1/n) tr(C Q<sup>¯</sup> ) converge to the solution δ of equation 5. This gives the first-order deterministic equivalents used to compute m<sub>k</sub>.

2. Gaussian fluctuation / CLT. After centering by the deterministic mean, the score is a linear or quadratic form of Gaussian vectors; a multivariate CLT (together with secondorder deterministic equivalents captured by K<sub>k</sub> and the d<sup>(j)</sup> corrections) yields asymptotic Gaussianity Tiomoko et al. (2020) with variance given by the deterministic formula v<sub>k</sub>.

□

## A.2 TASK GENERATION PROCEDURE

We generate synthetic tasks T as binary Gaussian classification problems of dimension d = 2.

$$
\mathcal {T} = \big (n _ {1}, n _ {2}, \mu_ {1}, \mu_ {2}, \alpha_ {1}, \alpha_ {2} \big),
$$

with the following components:

• n<sub>1</sub>, n<sub>2</sub>: sample counts for classes 1 and 2, drawn uniformly at random from {10, . . . , 500}.

• µ , µ : mean vectors of the two classes. We fix

$$
\mu_ {1} = (1, 1, \dots , 1) \in \mathbb {R} ^ {d},
$$

and define

$$
\mu_ {2} = - \varepsilon \cdot (1, 1, \dots , 1),
$$

where ε ∈ [0, 2]<sup>2</sup> is sampled i.i.d. from the uniform distribution and rounded to two decimal places.

• α<sub>1</sub>, α<sub>2</sub>: AR(1) Toeplitz correlation coefficients, drawn uniformly from [0, 0.9] (rounded to two decimal places). These define the covariance matrices

$$
\Sigma_ {i j} ^ {(c)} = \alpha_ {c} ^ {| i - j |}, \qquad c \in \{1, 2 \}.
$$

Hence, each task T specifies two Gaussian distributions

$$
X \mid Y = c \sim \mathcal {N} \left(\mu_ {c}, \Sigma^ {(c)}\right), \quad c \in \{1, 2 \},
$$

together with their respective sample sizes n<sub>c</sub>.

Because the class means, covariances, and sample sizes are randomized across tasks, the resulting problems differ in signal-to-noise ratio and feature correlations. Consequently, the optimal ridge regularization parameter λ<sup>⋆</sup> varies substantially.

## A.3 PROMPTS

We query the LLM to select an optimal ridge penalty λ from a fixed grid given JSON task metadata. Two prompt variants are used: (i) a zero-shot prompt with no past tasks, and (ii) a meta-informed prompt with a list of past tasks annotated with their optimal λ<sup>⋆</sup>.

## Zero-Shot Prompt

```txt
You are a statistics assistant. Your task is to inspect a Gaussian classification problem that will be solved with ridge regression and then pick the optimal ridge regularisation constant lambda for this problem (task_id: 0). The task is a two-class Gaussian problem with:
- n1, n2 : sample counts for classes 1 and 2;
- mu1, mu2 : mean vectors of the two classes;
- alpha1, alpha2 : AR(1) Toeplitz correlation coefficients defining each class's covariance Sigma_ij = alpha^|i - j|.
Choose lambda only from the common grid provided below.

# Common lambda grid (shared by every task):
{{LAMBDA_GRID_JSON}}
# Task (predict lambda_star). Pick **exactly one** lambda from the common grid above that minimises test error for this task. Output just that number, no extra text.
{{NEW_TASK_JSON}}
```

## Meta-Informed Prompt

```txt
You are a statistics assistant. Your task is to inspect several past Gaussian classification problems that were solved with ridge regression and then pick the optimal ridge regularisation constant lambda for ONE new problem (task_id: NEW). The task is a two-class Gaussian problem with:
• n1, n2 : sample counts for classes 1 and 2;
• mu1, mu2 : mean vectors of the two classes;
• alpha1, alpha2 : AR(1) Toeplitz correlation coefficients defining each class's covariance Sigma_ij = alpha^|i - j|.
Choose lambda only from the common grid provided below.

# Common lambda grid (shared by every task):
{{LAMBDA_GRID_JSON}}
# Past tasks with known optimal lambda_star:
{{PAST_TASKS_JSON}}
# Task (predict lambda_star). Pick **exactly one** lambda from the common grid above that minimises test error for this task. Output just that number, no extra text.
{{NEW_TASK_JSON}}
```

## A.4 EFFECT OF DECODING TEMPERATURE

We examined the impact of decoding temperature on regret across all LLMs. Temperatures T ∈ {0.0, 0.2, 0.4, 0.6, 0.8} were tested using the same protocol as in the main experiments. Figure 5 reports the results.

Across all models, we observe that decoding temperature has only a marginal effect on regret with the confidence intervals overlapping substantially. This indicates that regret is largely insensitive to sampling temperature, and thus our main results are robust to this choice.

![](images/4b52cfe2761b6bf671a0a247550be8d1df9569554ed5150f71f7b64baf496443.jpg)  
Figure 5: Regret vs. number of support tasks k for Qwen 2.5 models at five decoding temperatures (T=0.0 to 0.8). Shaded regions denote 90% confidence interval based on standard error across 1000 trials. Only the 72B model shows consistent improvement with increasing k, with minimal effect of temperature across all models.

## B KAGGLE BENCHMARK DETAILS

## B.1 KAGGLE CHALLENGES

Table 2 summarizes the statistics of the tabular challenges used in this paper, highlighting a wide range of problem types, metrics, and data sizes.  
![](images/637d85f0621f54d17b3705b9fbe205b51fe312896646a0c44a09ca79e04e1306.jpg)  
Table 2: Metadata of Kaggle challenges. Challenge types include ”playground” (datasets from external sources or synthetically generated) and ”featured” (datasets from real scientific or industrial applications, often with significant monetary prizes for top participants). Prediction tasks are binary classification (bin), regression (reg), or multi-class classification (mult; with the number of classes indicated in the #cls column). Note that in our method, mult and bin are treated the same. Features are categorized as numerical (num) or categorical (cat). The final column reports the number of missing entries in the training data.

## B.2 PER-CHALLENGE RESULTS

![](images/20cdcfe2917c6c31015017fda1b6eea7c45684ec51c2ec02c86dcee7fa95d8aa.jpg)  
Table 3: Kaggle p-rank results across all challenges (the higher, the better). Uncertainty is reported as ± values, representing the 90% confidence interval based on the standard error across 8 random seeds.

![](images/11c845214c099e6d41d7a0968cbf927c9d45d0623939f50b3a8263ff905a7c98.jpg)  
Table 4: Kaggle p-rank results across all challenges (the higher, the better) for Context Blends. Uncertainty is reported as ± values, representing the 90% confidence interval based on the standard error across 8 random seeds.

Looking at the detailed per-challenge results (Tables 3 and 4) alongside the dataset metadata (Table 2), we observe that performance patterns vary across tasks. The Meta-Informed method generally performs best on large datasets, particularly in regression tasks, while showing reduced effectiveness on small or extremely “wide” datasets (i.e., those with a high feature-to-sample ratio). On average, it achieves the highest baseline performance with a mean p-rank of 72.69, outperforming Zero-Shot (70.39) and standard hyperparameter optimization methods such as LGBM-Hyperopt (61.8), though still below the oracle-like Context Blends (77.72). Its strongest results are observed in datasets with tens or hundreds of thousands of samples (e.g., mental health, media, insurance, allstate) and in regression problems such as heat flux fi and housing california, where it consistently outperforms other methods by a large margin. Furthermore, it proves robust in handling datasets with missing values, provided they are sufficiently large. In contrast, its performance is more limited on smaller datasets (e.g., influencers, concrete strength) and it is less competitive on wide datasets with disproportionately many features compared to samples (e.g., mercedes, molecules). In summary, Meta-Informed is particularly well suited for large-scale regression settings with ample training data, while offering more modest gains in low-sample or high-dimensional feature spaces. Notably, while LGBM-Hyperopt is the weakest overall baseline, it still achieves top performance on a few datasets (e.g., influencers, concrete strength), illustrating that in some cases restraining the search space to a single strong predictor can be advantageous.

## C PROMPTING SCHEMAS

## C.1 CURRENT TASK DESCRIPTION FORMAT

For both prompting strategies, the LLM receives the current task description in the following structured format. Below is an example for the Abalone challenge:

```txt
# Metadata for kaggle_abalone
## name
kaggle_abalone
## prediction_type
regression
## score_name
rmsle
## n_train: 90615    n_test: 60411    total_samples: 151026    train_test_ratio: 1.5
## features
total: 9    numeric: 8    numerical_range_avg: 11327.82    categorical: 1
### unique_values_per_categorical
min: 3    max: 3    median: 3    mode: 3
## missing_data
has_missing: False    total_missing_values: 0    data_density: 1.0
## target_values
min: 1    max: 29    mean: 9.697    median: 9.0    std: 3.176    skewness: 1.204    kurtosis: 2.613
```

## C.2 ZERO-SHOT SETTING

The following system prompt is used for the Zero-Shot setting.

## Zero-Shot System Prompt

You are a data science expert specializing in model blending. You will receive a description of a machine learning tasks and dataset. Your task is to propose a new model blend with exactly 10 models by completing a given JSON file that describes a new task, maintaining the same format. You must output the json with 10 different choices of models and “models” as a key following exactly the input format JSON but removing the prank and mean score columns. Select models and hyperparameters considering factors such as dataset characteristics and task type. Don’t forget to give exactly 10 different variations and use the given format for the output adding the needed values lists. A predefined hyperparameter grid will be provided beforehand. Ensure your selections of the 10 models adhere to the available hyperparameter choices and that the number of models given is 10.

In the Zero-Shot setting, the LLM is not provided with in-context examples. To guide its output, it is instead given the expected JSON schema, as shown below.

```json
{
    "models": {
    "catboost": {
    "columns": ["bootstrap_type", "border_count", "grow_policy", "l2_leaf_reg", "learning_rate",
    "max_depth", "min_data_in_leaf", "n_estimators", "random_strength"],
    "values": []
    },
    "lgbm": {
    "columns": ["boosting_type", "colsample_bynode", "colsample_bytree", "drop_rate",
    "learning_rate", "max_bin", "max_depth", "min_child_weight", "min_data_in_leaf",
    "min_split_gain", "n_estimators", "reg_alpha", "reg_lambda", "subsample"],
    "values": []
    },
    "xgboost": {
    "columns": ["colsample_bylevel", "colsample_bynode", "colsample_bytree", "gamma",
    "learning_rate", "max_depth", "min_child_weight", "n_estimators", "reg_alpha", "reg_lambda",
    "subsample"],
    "values": []
    },
    "skmlp": {
    "columns": ["activation", "alpha", "beta_1", "beta_2", "epsilon", "layers",
    "learning_rate_init", "max_iter", "n_iter_no_change", "n_knots"],
    "values": []
    }
}
```

## C.3 META-INFORMED SETTING

The following system prompt is used for the Meta-Informed setting.

## Meta-Informed System Prompt

You are a data science expert specializing in model blending. You will receive multiple descriptions of machine learning tasks, datasets, and the top 10 performing models in an blend in JSON format, including their individual mean scores and percentile ranks. Your task is to propose a new model blend with exactly 10 models by completing a given JSON file that describes a new task, maintaining the same format. You must output the json with 10 different choices of models and ”models” as a key following exactly the input format JSON but removing the prank and mean score columns. Select models and hyperparameters based on the similarity between the new task and previous ones, considering factors such as dataset characteristics, task type, and model performance trends. Don’t forget to give exactly 10 different variations and use the same format as the input. A predefined hyperparameter grid will be provided beforehand. Ensure your selections of the 10 models adhere to the available hyperparameter choices and that the number of models given is 10.

The prompt is enriched with information from other challenges, provided as pairs of task metadata and the top 10 models in the solution blend, formatted as previously described. For each given challenge, we include all other challenges of the same type (classification or regression).

## D CHAT API CONFIGURATION AND DEFAULTS

To invoke the DeepSeek-R1 API, we use the client.chat.completions.create function from the OpenAI SDK with temperature T = 1.0 and default hyperparameters.

For more information, refer to the official documentation:

• OpenAI Platform: https://platform.openai.com/

• DeepSeek API Docs: https://api-docs.deepseek.com/

## E EXAMPLE REASONING TRACES

To illustrate the model’s decision-making process, we show a few selected excerpts from its reasoning traces on different Kaggle tasks.

Okay, I need to create a new model blend for the kaggle abalone task. Let me start by understanding the problem. The task is regression with RMSLE as the score. The dataset has 9 features, 8 numeric and 1 categorical with 3 unique values. The target has a mean around 9.7, with some skewness and kurtosis. The data is clean with no missing values.

## Mercedes Dataset (Zero-Shot)

Okay, so I need to create a new model blend for the Kaggle Mercedes regression task. The dataset has 377 features, mostly categorical (376) and one numeric. The target is continuous with some skewness. The goal is to propose 10 different models across CatBoost, LGBM, XGBoost, and SKMLP, using the given hyperparameters.

First, let’s think about the dataset characteristics. Since there are a lot of categorical features, tree-based models like CatBoost, LGBM, and XGBoost might perform well because they handle categorical variables effectively. skmlp might need more tuning but could add diversity to the blend.

For CatBoost, since it’s good with categorical data, I’ll focus on parameters that handle that. bootstrap type could be Bayesian variants for better handling. border count might be higher (like 512 or 1024) to capture more splits. grow policy could be Lossguide for deeper trees. learning rate should be moderate, maybe 0.05 to 0.1. L2 regularization (l2 leaf reg) around 3.0 to prevent overfitting. n estimators around 500–700 for sufficient depth. random strength maybe 1.0 or 5.0 for some randomness.

For LGBM, boosting type like goss or dart could be efficient. Since there are many features, colsample bytree and subsample around 0.8 to reduce overfitting. learning rate similar to CatBoost. max depth around 7–10. min data in leaf higher (like 50) given the dataset size. n estimators around 300–500. Regularization parameters (reg alpha and reg lambda) around 0.5–2.0.

XGBoost would need similar considerations. colsample bytree and subsample around 0.8. learning rate 0.05–0.1. max depth 6–10. gamma around 0.5 to control splits. reg alpha and reg lambda similar to LGBM. n estimators 300–500.

skmlp might have layers like 512-256 to handle high dimensionality. activation=relu for non-linearity. learning rate init=0.01. alpha (L2 regularization) 0.001 or 0.01. Beta parameters (Adam optimizer) default to 0.9 and 0.999. max iter high (20000) since MLPs need time. n iter no change=10. n knots maybe 10 for spline layers.

I need to ensure 10 models in total. Maybe distribute them as 3 CatBoost, 3 LGBM, 3 XGBoost, and 1 SKMLP for diversity. Each model should have unique hyperparameters within the grid. Check each parameter against the allowed values. For example, CatBoost’s bootstrap type can’t be “No” but has Bayesian options. Ensure all selected values are in the provided grid. Also, no duplicates in the models. Each entry must have distinct hyperparameter combinations.

## Abalone Dataset (Meta-Informed)

Looking at the past tasks, kaggle crab age seems similar. Both have regression, a categorical feature with 3 unique values, and similar target distributions (mean around 9–10, skewness > 1). In kaggle crab age, the top models were CatBoost and LGBM. For example, CatBoost used bootstrap type=Bernoulli, high border count=1024, grow policy=Lossguide, and n estimators around 500–700. LGBM models had boosting type=gbdt 1 or gbdt 5, high n estimators (1000), and specific regularization parameters.

Also, kaggle unknown a had a similar setup with all numeric features and high n estimators. XGBoost models there used colsample bytree around 0.5–0.8 and learning rate 0.01–0.1. SKMLP models used activation=logistic, low alpha=0.0001, and layers such as 256-128.

Considering hyperparameters from the grid: for CatBoost, possible bootstrap type values include Bernoulli or Bayesian, border count=1024, grow policy=Lossguide or Depthwise, l2 leaf reg around 0.2–3.0, learning rate=0.1, max depth around 9–12, and min data in leaf=700. For LGBM, suitable choices are boosting type=gbdt 1 or gbdt 5, colsample bynode 0.8–1.0, learning rate=0.05, max depth around 90, and min data in leaf=50. XGBoost could use colsample bytree 0.5–0.8, gamma 0.0–1.5, learning rate 0.05–0.1, max depth=9, and n estimators=1000. For SKMLP, I will use activation=logistic, alpha=0.0001, layers 256-128, and learning rate init=0.001.

I need to select 10 models across different algorithms. Let’s pick 4 CatBoost, 3 LGBM, 2 XGBoost, and 1 SKMLP, ensuring hyperparameters are drawn from the predefined grid. Check each parameter against the allowed values (e.g., CatBoost bootstrap type, LGBM boosting type), and ensure n estimators is valid. Each model must be unique in its parameter combination. Finally, I will compile the JSON structure without mean score and prank, keeping the same format as the input examples.

## Heat Flux Fi Dataset (Meta-Informed)

Okay, I need to create a new model blend for the kaggle heat flux fi task. Let’s start by understanding the new task’s characteristics. The prediction type is regression, and the score is RMSE. The dataset has 21,229 training samples and 10,415 test samples. There are 9 features: 7 numeric and 2 categorical. The numeric features have an average range of about 6,121, which is similar to some previous tasks like kaggle abalone or kaggle crab age. The categorical features have 4 and 11 unique values, which is a moderate number. There’s missing data with a data density of 0.88, which means some imputation might be needed. The target has a mean close to zero, a negative skewness, and high kurtosis, indicating a peaky distribution with a left tail. Looking at past tasks, models that performed well on datasets with mixed numeric and categorical features, especially those using CatBoost and LGBM, might be relevant. For example, kaggle abalone used CatBoost with grow policy=Lossguide and high border count, which handles categorical features well. Also, tasks with missing data like kaggle media had LGBM models with certain parameters. The hyperparameter grids need to be considered. For CatBoost, handling missing data is inherent, so models with bootstrap type like Bayesian or MVS might be good. LGBM can handle missing values too. XGBoost doesn’t handle categoricals natively, so maybe less emphasis here unless the categoricals are encoded. Since the new task has categorical features, CatBoost and LGBM are probably better choices. Looking at the previous top models, for regression tasks with similar features, CatBoost models with higher border count (like 1024) and LGBM with higher max depth (like 40, 90) and n estimators (1000) performed well. Also, models with lower learning rates (0.1, 0.15) and regularization (l2 leaf reg around 0.5–2.0) were common. Considering the new task’s missing data, models that handle missing values well are crucial. CatBoost’s bootstrap type options like Bayesian or MVS, and LGBM with drop rate and subsample parameters could be beneficial. Also, since the target has a negative skew, maybe models that are robust to such distributions, like those with appropriate loss functions or regularization. Now, selecting 10 models. Let’s check the hyperparameter grids to ensure valid choices. For CatBoost, possible bootstrap type: Bayesian 0, MVS, Bernoulli. border count options: 32, 64, 128, etc. For LGBM, boosting type: gbdt 0, dart 1, goss. Also, subsample and colsample parameters. skmlp might be less prioritized due to the categorical features, but maybe include one if previous tasks with similar data used it. Looking at the previous models, in kaggle unknown a, CatBoost with bootstrap type=No and grow policy=Depthwise was used. For the new task, maybe mix different bootstrap types. For LGBM, models with higher n estimators (1000) and max depth (like 40, 90) from kaggle abalone and kaggle housing california. Also, in the new task, the data has missing values, so models that handle missing data without imputation (like CatBoost and LGBM) are preferred. XGBoost requires handling missing data externally, so maybe less emphasis unless parameters are adjusted, but the hyperparameter grid doesn’t include handling for missing data, so maybe avoid XGBoost unless necessary. Looking at skmlp, in past tasks like kaggle insurance, activation=logistic with certain layers was used. Maybe include one skmlp model for diversity. Now, compiling 10 models.

## F BASE MODEL DETAILS

We use four base models in our experiments: XGBOOST (Chen & Guestrin, 2016), CATBOOST (Prokhorenkova et al., 2018), LGBM, and SKMLP (Pedregosa et al., 2011). The corresponding hyperparameter grids for each model are provided in Figure 6.

![](images/311ce969ff8f6688020f160d8277a3220db9226cadc150513d8d10db82b1d953.jpg)  
Figure 6: Base models hyperparameters.

## G BASELINES DESCRIPTION

## G.1 CONTEXT-RANDOM

For the Context-Random baseline, we uniformly sample n model–hyperparameter configurations from the same pool of prior-task blends that are provided as context in the Meta-Informed setting. This isolates whether improvements come from meaningful adaptation by the LLM or simply from re-using high-quality configurations already present in the context.

We fix n = 10 to match the number of configurations proposed by the LLM in a single run.

## G.2 RANDOM-HYPEROPT

For the Random-Hyperopt baseline, we use HEBO to optimize hyperparameters within a model family, but the model family itself is selected uniformly at random at each round. Concretely, at each iteration one of the base learners is sampled with equal probability, after which HEBO proposes a new configuration for that family. This ensures a simple exploration strategy without bias toward any particular model type.

## G.3 LGBM-HYPEROPT

For the LGBM-Hyperopt baseline, we restrict the search space to the LightGBM model family. At each evaluation round, we apply the HEBO optimizer to propose a new LightGBM configuration, which is then trained and evaluated on the target dataset. This baseline isolates the performance of hyperparameter optimization when applied to a single strong gradient boosting method without model family selection. As with the other baselines, we allocate a fixed budget of 10 evaluations when comparing against the LLM recommendations.

## G.4 MAXUCB-HYPEROPT

For the MaxUCB-Hyperopt baseline, we implement the bandit-based CASH formulation proposed by Balef et al. (2025). In this setting, each candidate model family is treated as an arm in a multiarmed bandit, and hyperparameter optimization is carried out within the selected arm using HEBO. The Max-UCB algorithm balances exploration of new model families with exploitation of those that have already demonstrated promising performance.

At each round t, the utility of arm i is computed as:

$$
U _ {i} = \max (r _ {i, 1}, \ldots , r _ {i, n _ {i}}) + \left(\frac {\alpha \log (t)}{n _ {i}}\right) ^ {2},
$$

where r<sub>i,j</sub> denotes the observed rewards (validation scores) from the j-th configuration of model family i, and n<sub>i</sub> is the number of configurations tried so far for that family. The algorithm selects the arm

$$
I _ {t} = \arg \max _ {i \leq K} U _ {i},
$$

applies HEBO within that model family to propose a new hyperparameter configuration, and observes the resulting reward.

Following recommendations from the original paper, we set the exploration parameter to α = 0.5, which provides a favorable balance between exploration and exploitation across tasks.

## H ROBUSTNESS TO PROMPT SHUFFLING

Large language models can sometimes exhibit position or recency biases (Wang et al., 2023; 2025), raising the question of whether the Meta-Informed strategy is sensitive to the way information is ordered inside the prompt. To test this, we generate two independent shuffled versions of the Meta-Informed prompt for each dataset–seed pair. In each shuffle, we randomly permute (i) the order of support datasets, (ii) the order of model families listed in the schema, and (iii) the order of hyperparameters within each family. The underlying content is unchanged, only the presentation order differs. The experimental setup is otherwise identical on the 22 Kaggle datasets the same contexts, ensembling pipeline, and p<sub>rank</sub> as the evaluation metric.

Results. Across 22 paired comparisons, we observe no statistically significant difference between the two shuffled versions (paired t-test: t = −1.48, p = 0.153, df = 21). The mean difference in p is −1.86 points, indicating that the second shuffle tends to achieve slightly better ranks, though this difference is not significant. The effect size is small (Cohen’s d = −0.32), and a non-parametric Wilcoxon signed-rank test confirms these findings (p = 0.149). Individual challenge results show mixed outcomes, with some favoring each version, consistent with random variation rather than systematic bias.

These results are consistent with the Meta-Informed strategy being robust to prompt ordering, with no evidence that the arrangement of elements within the prompt systematically affects performance.

Table 5: Private leaderboard p-rank for two shuffled prompt versions across 22 Kaggle datasets.  
![](images/f75a616ff55e1d0e213dc48d78886bf0a911718d6ccca4ac57ad9c9f294e48fe.jpg)

## LLM USAGE STATEMENT

Large language models were used exclusively as assistive tools for minor writing support, such as polishing grammar, improving clarity, and suggesting alternative phrasings. They were not involved in research ideation, experimental design, implementation and analysis. All scientific contributions and conclusions are solely the work of the authors.