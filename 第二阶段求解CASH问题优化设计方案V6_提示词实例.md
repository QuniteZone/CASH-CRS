# V6 User 提示词实例（真实拼接）

> 数据集 students-dropout，第 8 轮开始时的真实历史状态（共 85 条评估）。
> 搜索空间与族排行榜取自同一次运行第 36 个生成槽的真实日志；共性/个性知识按 v0.8 规则重新渲染。
> 注 1：该运行只落盘了 loss（=1−accuracy），因此历史里没有 log_loss；V6 若要在历史中同时给出 log_loss，实现时需补采该指标。
> 注 2：搜索空间块取自现有 runner 的真实日志（紧凑渲染，7,275 字符）。V6 §3.5 若保留参数激活条件与禁止组合，完整渲染为 17,480 字符（22 个族）。

```text
我有一个 classification 问题，使用数据集 students-dropout。请推荐 5 个模型及其超参数。
5 条中至少 3 条用于改进历史表现最好的族，最多 2 条用于尝试其他族；不要为了覆盖族数而牺牲质量。

一、实际实验搜索空间

可用族（22）：adaboost、bernoulli_nb、catboost、decision_tree、extra_trees、gaussian_nb、gradient_boosting、hist_gradient_boosting、k_nearest_neighbors、lda、liblinear_svc、libsvm_svc、lightgbm、linear_model、mlp、multinomial_nb、passive_aggressive、qda、random_forest、ridge、sgd、xgboost

- adaboost
    algorithm: fixed SAMME
    learning_rate: float [0.01, 100.0] (log) 默认 0.1
    max_depth: int [1, 10] 默认 1
    n_estimators: int [10, 500] 默认 50
- bernoulli_nb
    alpha: float [0.0, 100.0] 默认 1
    binarize: float [0.0, 1.0] 默认 0
    fit_prior: one of ['True', 'False'] 默认 True
- catboost
    border_count: int [32, 255] 默认 128
    depth: int [1, 10] 默认 6
    iterations: int [10, 2000] 默认 100
    l2_leaf_reg: float [0.01, 100.0] (log) 默认 3
    learning_rate: float [0.001, 1.0] (log) 默认 0.1
- decision_tree
    criterion: one of ['gini', 'entropy', 'log_loss'] 默认 gini
    max_depth: int [1, 50] 默认 10
    max_features: float [1e-06, 1.0] 默认 1
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 128] 默认 2
    min_weight_fraction_leaf: fixed 0
- extra_trees
    bootstrap: one of ['True', 'False'] 默认 False
    criterion: one of ['gini', 'entropy', 'log_loss'] 默认 gini
    max_depth: int [1, 50] 默认 10
    max_features: float [1e-06, 1.0] 默认 0.5
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 128] 默认 2
    min_weight_fraction_leaf: fixed 0
    n_estimators: int [10, 2000] 默认 100
- gaussian_nb
    var_smoothing: float [1e-12, 0.01] (log) 默认 1e-09
- gradient_boosting
    criterion: one of ['friedman_mse', 'squared_error'] 默认 friedman_mse
    learning_rate: float [1e-05, 100.0] (log) 默认 0.1
    loss: one of ['log_loss'] 默认 log_loss
    max_depth: int [1, 20] 默认 3
    max_features: float [1e-06, 1.0] 默认 1
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 100] 默认 2
    n_estimators: int [10, 2000] 默认 100
    n_iter_no_change: int [1, 100] 默认 10
    subsample: float [0.5, 1.0] 默认 1
    validation_fraction: float [0.05, 0.3] 默认 0.1
- hist_gradient_boosting
    early_stopping: one of ['auto', 'True', 'False'] 默认 auto
    l2_regularization: float [0.0, 10.0] 默认 1e-08
    learning_rate: float [0.0001, 2.0] (log) 默认 0.1
    loss: one of ['log_loss'] 默认 log_loss
    max_bins: int [32, 255] 默认 255
    max_depth: int [1, 50] 默认 10
    max_iter: int [10, 2000] 默认 100
    max_leaf_nodes: int [2, 255] 默认 31
    min_samples_leaf: int [1, 200] 默认 20
    n_iter_no_change: int [5, 50] 默认 10
    validation_fraction: float [0.05, 0.3] 默认 0.1
- k_nearest_neighbors
    n_neighbors: int [1, 100] 默认 1
    p: one of ['1', '2'] 默认 2
    weights: one of ['uniform', 'distance'] 默认 uniform
- lda
    shrinkage: one of ['None', 'auto', 'manual'] 默认 None
    shrinkage_factor: float [0.0, 1.0] 默认 0.5
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- liblinear_svc
    C: float [0.03125, 32768.0] (log) 默认 1
    dual: one of ['False', 'True'] 默认 False
    fit_intercept: one of ['True', 'False'] 默认 True
    intercept_scaling: fixed 1
    loss: one of ['hinge', 'squared_hinge'] 默认 squared_hinge
    multi_class: fixed ovr
    penalty: one of ['l1', 'l2'] 默认 l2
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- libsvm_svc
    C: float [0.0078125, 32768.0] (log) 默认 1
    coef0: float [-1.0, 100.0] 默认 0
    degree: int [2, 5] 默认 3
    gamma: float [1e-06, 1024.0] (log) 默认 0.1
    kernel: one of ['rbf', 'poly', 'sigmoid', 'linear'] 默认 rbf
    max_iter: int [1000, 10000] 默认 2000
    shrinking: one of ['True', 'False'] 默认 True
    tol: float [1e-05, 0.1] (log) 默认 0.001
- lightgbm
    colsample_bytree: float [0.3, 1.0] 默认 1
    extra_trees: one of ['True', 'False'] 默认 False
    learning_rate: float [0.001, 1.0] (log) 默认 0.1
    max_depth: int [-1, 15] 默认 -1
    min_child_samples: int [1, 200] 默认 20
    n_estimators: int [10, 2000] 默认 100
    num_leaves: int [2, 255] 默认 31
    reg_alpha: float [0.0, 1.0] 默认 1e-08
    reg_lambda: float [0.0, 1.0] 默认 1
    subsample: float [0.5, 1.0] 默认 1
    subsample_freq: fixed 1
- linear_model
    C: float [0.03125, 32768.0] (log) 默认 1
    fit_intercept: one of ['True', 'False'] 默认 True
    l1_ratio: float [1e-09, 1.0] (log) 默认 0.15
    max_iter: int [100, 10000] 默认 1000
    penalty: one of ['l1', 'l2', 'elasticnet'] 默认 l2
    solver: one of ['lbfgs', 'sag', 'saga', 'newton-cg', 'newton-cholesky'] 默认 lbfgs
- mlp
    activation: one of ['tanh', 'relu'] 默认 relu
    alpha: float [1e-08, 1.0] (log) 默认 0.0001
    batch_size: int [4, 1024] 默认 200
    beta_1: fixed 0.9
    beta_2: fixed 0.999
    early_stopping: one of ['valid', 'train'] 默认 valid
    epsilon: fixed 1e-08
    hidden_layer_depth: int [1, 5] 默认 1
    learning_rate_init: float [1e-06, 1.0] (log) 默认 0.001
    max_iter: int [1, 1000] 默认 200
    n_iter_no_change: fixed 32
    num_nodes_per_layer: int [8, 1024] 默认 32
    shuffle: fixed True
    solver: fixed adam
    tol: fixed 0.0001
    validation_fraction: fixed 0.1
- multinomial_nb
    alpha: float [0.0, 100.0] 默认 1
    fit_prior: one of ['True', 'False'] 默认 True
- passive_aggressive
    C: float [1e-06, 1000.0] (log) 默认 1
    average: one of ['False', 'True'] 默认 False
    fit_intercept: one of ['True', 'False'] 默认 True
    loss: one of ['hinge', 'squared_hinge'] 默认 hinge
    max_iter: int [100, 10000] 默认 1000
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- qda
    reg_param: float [0.0, 1.0] 默认 0
    tol: float [1e-06, 0.1] (log) 默认 0.0001
- random_forest
    bootstrap: one of ['True', 'False'] 默认 True
    criterion: one of ['gini', 'entropy', 'log_loss'] 默认 gini
    max_depth: int [1, 50] 默认 10
    max_features: float [1e-06, 1.0] 默认 0.5
    max_leaf_nodes: int [2, 65536] 默认 31
    min_impurity_decrease: float [0.0, 0.5] 默认 0
    min_samples_leaf: int [1, 200] 默认 1
    min_samples_split: int [2, 128] 默认 2
    min_weight_fraction_leaf: fixed 0
    n_estimators: int [10, 2000] 默认 100
- ridge
    alpha: float [0.01, 100.0] (log) 默认 1
    fit_intercept: one of ['True', 'False'] 默认 True
    solver: one of ['auto', 'svd', 'cholesky', 'lsqr', 'sag', 'saga'] 默认 auto
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- sgd
    alpha: float [1e-07, 1.0] (log) 默认 0.0001
    average: one of ['False', 'True'] 默认 False
    eta0: float [1e-07, 1.0] (log) 默认 0.01
    fit_intercept: fixed True
    l1_ratio: float [1e-09, 1.0] (log) 默认 0.15
    learning_rate: one of ['optimal', 'invscaling', 'constant', 'adaptive'] 默认 invscaling
    loss: one of ['hinge', 'log_loss', 'modified_huber', 'squared_hinge', 'perceptron'] 默认 log_loss
    penalty: one of ['l1', 'l2', 'elasticnet'] 默认 l2
    power_t: float [1e-05, 1.0] 默认 0.5
    tol: float [1e-05, 0.1] (log) 默认 0.0001
- xgboost
    colsample_bytree: float [0.1, 1.0] 默认 1
    gamma: float [0.0, 50.0] 默认 0
    learning_rate: float [1e-05, 100.0] (log) 默认 0.1
    max_depth: int [1, 50] 默认 6
    min_child_weight: float [0.0, 100.0] 默认 1
    n_estimators: int [10, 2000] 默认 100
    reg_alpha: float [0.0, 100.0] 默认 0
    reg_lambda: float [0.0, 1024.0] 默认 1
    subsample: float [0.0, 1.0] 默认 1

未写出的参数取默认值。写一个不属于该族的参数，整条提议会被作废。
不要写以 _mode 结尾的开关，它们由系统自动设置。

保持在搜索空间内：
1. 只使用上面列出的模型、参数和取值；
2. hyperparameters 里的参数名不带模型前缀（写 max_depth，不要写 xgboost__max_depth）；
3. 只给当前激活的参数；
4. 省略的激活参数使用默认值；
5. 遵守所有条件和禁止组合。

二、训练集概况

这是一个高等教育领域的表格分类任务：根据学生入学时的人口统计学信息、社会经济背景和首学期学业记录，预测其最终学业结局（退学、在读、毕业）。数据为 UCI students-dropout，全量 4424 条；本次仅使用训练分区 2654 条（全量按 60/20/20 切分）。共 36 个特征，均已数值化，缺失率 0.00；目标 3 类，最大类占比 0.4992、少数类占比 0.1794，类别分布不均衡；数据不稀疏。

三、已评估的配置

共 85 条 = 队列 50 条 + 前 7 轮 35 条。下面按 loss 从低到高给出最好的 10 条（第一条即当前最优），另给最近的 10 条。
最好的 10 条：
- T60 | extra_trees | loss=0.21130 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 500}
- T62 | extra_trees | loss=0.21130 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.55, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 1000}
- T57 | extra_trees | loss=0.21243 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 150}
- T67 | extra_trees | loss=0.21356 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 2, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 500}
- T35 | extra_trees | loss=0.21469 | {"criterion": "entropy", "max_features": null, "min_impurity_decrease": 0.0, "n_estimators": 50, "random_state": 324089}
- T36 | extra_trees | loss=0.21469 | {"criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "n_estimators": 500, "random_state": 324089}
- T75 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 700}
- T82 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 4, "min_weight_fraction_leaf": 0.0, "n_estimators": 800}
- T29 | extra_trees | loss=0.21695 | {"bootstrap": false, "criterion": "entropy", "imputation": "mean", "max_features": 0.9131877270266852, "min_impurity_decrease": 0.0, "min_samples_leaf": 7.0, "min_samples_split": 16.0, "min_weight_fraction_leaf": 0.0, "rescaling": "quantile_transformer", "rescaling_quantile_transformer_n_quantiles": 275.0, "rescaling_quantile_transformer_output_distribution": "normal"}
- T50 | extra_trees | loss=0.21695 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 400}

最近的 10 条：
- T75 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.6, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 700}
- T76 | xgboost | loss=0.22825 | {"colsample_bytree": 0.5, "gamma": 0.2, "learning_rate": 0.02, "max_depth": 5, "min_child_weight": 5.0, "n_estimators": 1500, "reg_alpha": 0.5, "reg_lambda": 10.0, "subsample": 0.7}
- T77 | extra_trees | loss=0.23277 | {"bootstrap": "False", "criterion": "entropy", "max_depth": 10, "max_features": 0.6, "max_leaf_nodes": 63, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 500}
- T78 | gradient_boosting | loss=0.22938 | {"criterion": "friedman_mse", "learning_rate": 0.03, "loss": "log_loss", "max_depth": 4, "max_features": 0.7, "max_leaf_nodes": 31, "min_impurity_decrease": 0.0, "min_samples_leaf": 8, "min_samples_split": 4, "n_estimators": 1000, "n_iter_no_change": 25, "subsample": 0.85, "validation_fraction": 0.1}
- T79 | lda | loss=0.50057 | {"shrinkage": "manual", "shrinkage_factor": 0.2, "tol": 1e-05}
- T80 | extra_trees | loss=0.21921 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.7, "min_impurity_decrease": 0.0, "min_samples_leaf": 2, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 600}
- T81 | hist_gradient_boosting | loss=0.23955 | {"early_stopping": "True", "l2_regularization": 0.5, "learning_rate": 0.05, "loss": "log_loss", "max_bins": 255, "max_depth": 8, "max_iter": 800, "max_leaf_nodes": 31, "min_samples_leaf": 15, "n_iter_no_change": 30, "validation_fraction": 0.15}
- T82 | extra_trees | loss=0.21469 | {"bootstrap": "False", "criterion": "entropy", "max_features": 0.5, "min_impurity_decrease": 0.0, "min_samples_leaf": 1, "min_samples_split": 4, "min_weight_fraction_leaf": 0.0, "n_estimators": 800}
- T83 | xgboost | loss=0.22373 | {"colsample_bytree": 0.65, "gamma": 0.05, "learning_rate": 0.015, "max_depth": 4, "min_child_weight": 2.0, "n_estimators": 1800, "reg_alpha": 0.2, "reg_lambda": 4.0, "subsample": 0.85}
- T84 | liblinear_svc | loss=0.23503 | {"C": 0.25, "dual": "False", "fit_intercept": "True", "intercept_scaling": 1, "loss": "squared_hinge", "multi_class": "ovr", "penalty": "l1", "tol": 0.001}

四、各算法族已评估情况

本表为本数据集实测；按收缩后的可信度排序，不是按最好分。
- 族 | 已评估 n | 成功 n | 最好损失 | 中位损失 | 最近 3 条
- extra_trees | 20 | 20 | 0.2113 | 0.21808 | 0.23277, 0.21921, 0.21469
- xgboost | 11 | 11 | 0.21921 | 0.22486 | 0.22938, 0.22825, 0.22373
- gradient_boosting | 3 | 3 | 0.22147 | 0.22938 | 0.22938, 0.22147, 0.22938
- lightgbm | 9 | 9 | 0.22599 | 0.22938 | 0.24181, 0.23051, 0.22599
- catboost | 18 | 18 | 0.22712 | 0.24068 | 0.24068, 0.25537, 0.26215
- hist_gradient_boosting | 3 | 3 | 0.22599 | 0.23051 | 0.23051, 0.22599, 0.23955
- adaboost | 2 | 2 | 0.22712 | 0.22938 | 0.22712, 0.23164
- random_forest | 3 | 3 | 0.22938 | 0.23503 | 0.23503, 0.23503, 0.22938
- lda | 2 | 2 | 0.23503 | 0.3678 | 0.23503, 0.50057
- liblinear_svc | 2 | 2 | 0.23503 | 0.23559 | 0.23616, 0.23503
- sgd | 1 | 1 | 0.24633 | 0.24633 | 0.24633
- mlp | 2 | 2 | 0.2565 | 0.27119 | 0.28588, 0.2565
- （未评估）bernoulli_nb, multinomial_nb, passive_aggressive, ridge

五、共性知识（跨数据集规则；正 = 变好）

【解读说明】
- 每条规则描述：某算法族的某个参数从一个区间迁移到另一个区间时，配置质量的变化方向。
- Δz 为正表示迁移到右侧区间更优；为负表示变差。数值为块内标准差单位下的平均变化幅度。
- 支撑表示验证该规则的数据集数量；一致表示同号比例。两者越高，可信度越高。
- 标有 [仅分类] / [仅回归] 的规则只适用于对应任务；未标注者分类与回归均可用。
- 该方向来自 330 个数据集的平均统计，不必然适用于当前数据集；与历史冲突时以历史为准。

以下为全部 51 条规则，按算法族分组。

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
  reg_lambda                   [0,204.8) → [204.8,409.6)         Δz=-0.533  支撑=24   一致=1.00
  subsample                        [0,0.2) → [0.2,0.4)           Δz=+0.163  支撑=93   一致=0.78
  subsample                      [0.2,0.4) → [0.4,0.6)           Δz=+0.111  支撑=110  一致=0.72

六、个性知识（相似数据集上的单参数实测；gain 正 = 变好）

【解读说明】
- 每条地形由若干相似数据集上同一算法族的块聚合而成，只描述该族参数空间中已实测的单参数方向。
- "本族参考配置"是本轮窗口内该族最优的已评估配置；地形不会用其他节点替代它的位置。
- 每条方向只改一个参数、移动一档；gain 为正表示该方向更好，为负表示更差。
- 排名表示本族参考配置所在节点在该族已测节点中的质量名次；记录数表示该节点的样本量。
- 单参数方向只说明"只动这一个参数"的效果；两个参数同时移动可能给出不同结果。
- 样本稀少区域（记录数 ≤2）只作探索提示，不能作为主要依据。
- 只有被该块覆盖的参数才有证据；未被覆盖的参数不要据此推断。

[族级地形 1] lightgbm（来源 2 个数据集 / 2 个块 / 425 条记录）
本族参考配置（本轮窗口内该族最优）：learning_rate=0.075（区间 [0.0631,0.2512)），num_leaves=18（区间 [14,37)），
          colsample_bytree=0.90（区间 [0.86,1]），min_child_samples=42（区间 [24,69)）
  该位置在相似数据集中共 2 条记录，没有可用的单参数实测方向；
  不存在只差一个参数、且只差一档的已测邻居，其余有边节点与它相差至少 2 个参数，参考价值不足。
  结论：该族暂无可用方向，不要据此调整 lightgbm；若要继续用它，请做组合式改动，不要做单参数微调。
样本稀少区域（记录数 ≤2，仅探索用）：
  colsample_bytree∈[0.72,0.86), learning_rate∈[0.003981,0.01585), min_child_samples∈[8,24), num_leaves∈[14,37)   2 条记录
  colsample_bytree∈[0.30,0.44), learning_rate∈[0.003981,0.01585), min_child_samples∈[24,69), num_leaves∈[14,37)   2 条记录

[族级地形 2] catboost（来源 2 个数据集 / 2 个块 / 400 条记录）
本族参考配置（本轮窗口内该族最优）：learning_rate=0.069（区间 [0.0631,0.2512)），l2_leaf_reg=2.15（区间 [0.3981,2.512)）
  depth / border_count / iterations 在该块内固定，不参与地形估计。
  该位置共 18 条记录；在本族 6 个已测节点中排名第 2。
  聚合排名第 1 的节点：learning_rate∈[0.01585,0.0631)、l2_leaf_reg∈[2.512,15.85)。
相似数据集上的单参数实测：
  learning_rate 0.069 → 降到 [0.01585,0.0631)   gain=-0.061   更差
  l2_leaf_reg   2.15  → 升到 [2.512,15.85)       gain=-0.031   更差
结论：两个方向单独看都更差。同时改两档（learning_rate 降档 + l2_leaf_reg 升档）在聚合后排名第 1，
      但两个来源数据集的排序相反（satimage 支持该组合，pendigits 不支持），该交互不够稳定，
      只宜作为一次尝试，不要当作确定结论。
样本稀少区域：无。

[族级地形 3] extra_trees（来源 1 个数据集 / 1 个块 / 56 条记录；single_block=true）
本族参考配置（本轮窗口内该族最优）：n_estimators=50（区间 [29,83)）
  min_impurity_decrease、min_samples_leaf、min_samples_split 在该块内固定，不参与地形估计。
  该位置共 14 条记录；在本族 4 个已测节点中排名第 1。
相似数据集上的单参数实测：
  n_estimators 50 → 降到 [10,29)     gain=-1.106   明显更差
  n_estimators 50 → 升到 [83,240)    gain=-0.032   略差
结论：n_estimators≈50 是该块内的峰值，方向明确；但该块只覆盖这一个参数，其余参数没有证据。
依赖：min_impurity_decrease、min_samples_leaf、min_samples_split 三者间存在 confirmed 交互；
      但本块未覆盖这三个参数，不据此给出方向。

七、输出要求

示例（仅示范格式，数值不参与推荐）：
{
  "analysis": "共性提示树越多越好；个性显示当前深度已接近峰，先加树、不动深度。",
  "configs": [
    {"model": "xgboost",
     "hyperparameters": {"n_estimators": 900, "learning_rate": 0.05, "max_depth": 6},
     "why": "共性：树越多越好；个性：深度已接近峰",
     "source": "共性"}
  ]
}

之前推荐过的模型：adaboost, catboost, decision_tree, extra_trees, gaussian_nb, gradient_boosting, hist_gradient_boosting, k_nearest_neighbors, lda, liblinear_svc, libsvm_svc, lightgbm, linear_model, mlp, qda, random_forest, sgd, xgboost
如果还有没试过的模型族，可以考虑。

只返回 JSON：
{
  "analysis": "本轮基于什么参考信息、打算验证什么（≤120 字）",
  "configs": [
    {"model": "模型名",
     "hyperparameters": {"参数名": 取值},
     "why": "≤40 字",
     "source": "历史|共性|个性|探索"}
  ]
}
```
