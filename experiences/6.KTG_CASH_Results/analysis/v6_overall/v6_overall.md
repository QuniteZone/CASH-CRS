# KTG-CASH v6（两阶段 50/50 + 晋级门）整体对照

数据集 34 个（分类 18 / 回归 16）。主表只对照五个基本基线；CASH-CRS 与 P7' 单列为参考。

## 主表：v6 vs 五个基本基线

### 分类（accuracy）

| 方法 | n | 平均名次 | 严格第一 | 均值 |
|---|---|---|---|---|
| v6@100 | 18 | 2.556 | 8 | 0.86162 |
| LLM-CASH | 18 | 3.333 | 6 | 0.86034 |
| AMG | 18 | 3.361 | 3 | 0.85998 |
| BO | 18 | 3.778 | 2 | 0.85716 |
| RS | 18 | 3.861 | 2 | 0.85218 |
| AC | 18 | 4.111 | 3 | 0.85241 |

### 回归（R²）

| 方法 | n | 平均名次 | 严格第一 | 均值 |
|---|---|---|---|---|
| AMG | 16 | 1.938 | 7 | 0.74319 |
| v6@100 | 16 | 2.000 | 6 | 0.74296 |
| LLM-CASH | 16 | 2.688 | 3 | 0.73729 |
| BO | 16 | 3.750 | 1 | 0.72042 |
| RS | 16 | 4.625 | 0 | 0.71066 |

## 参考：加入 CASH-CRS(新) 与 P7'@100

### 分类（accuracy）

| 方法 | n | 平均名次 | 严格第一 | 均值 |
|---|---|---|---|---|
| v6@100 | 18 | 3.361 | 6 | 0.86162 |
| CASH-CRS(新) | 18 | 3.750 | 8 | 0.86162 |
| P7'@100 | 18 | 4.194 | 4 | 0.85875 |
| LLM-CASH | 18 | 4.444 | 4 | 0.86034 |
| AMG | 18 | 4.472 | 2 | 0.85998 |
| BO | 18 | 5.083 | 2 | 0.85716 |
| RS | 18 | 5.306 | 1 | 0.85218 |
| AC | 18 | 5.389 | 2 | 0.85241 |

### 回归（R²）

| 方法 | n | 平均名次 | 严格第一 | 均值 |
|---|---|---|---|---|
| P7'@100 | 16 | 2.333 | 7 | 0.74999 |
| AMG | 16 | 2.812 | 5 | 0.74319 |
| v6@100 | 16 | 2.906 | 4 | 0.74296 |
| CASH-CRS(新) | 16 | 4.031 | 1 | 0.73927 |
| LLM-CASH | 16 | 4.062 | 2 | 0.73729 |
| BO | 16 | 5.188 | 0 | 0.72042 |
| RS | 16 | 6.375 | 0 | 0.71066 |

## v6 对基线的配对检验（Wilcoxon，任务内 Holm）

| 任务 | 对照 | 胜/平/负 | 均值差 | 中位差 | p_holm |
|---|---|---|---|---|---|
| clas | RS | 12/1/5 | +0.00944 | +0.00350 | 0.07647 |
| clas | BO | 11/3/4 | +0.00447 | +0.00400 | 0.05737 |
| clas | AC | 13/0/5 | +0.00922 | +0.00310 | 0.1155 |
| clas | AMG | 13/1/4 | +0.00164 | +0.00165 | 0.2976 |
| clas | LLM-CASH | 9/3/6 | +0.00128 | +0.00035 | 0.4264 |
| regr | RS | 16/0/0 | +0.03231 | +0.01801 | 0.0001221 |
| regr | BO | 13/0/3 | +0.02255 | +0.00795 | 0.006409 |
| regr | AMG | 8/0/8 | -0.00022 | -0.00052 | 0.6322 |
| regr | LLM-CASH | 11/0/5 | +0.00567 | +0.00269 | 0.08862 |

## 晋级门

- 门控生效（分类）：18 / 18 个分类数据集
- 回退到队列最优：7 / 18
- Stage B 换族：3 / 18
- 回退的数据集：2dplanes-cls、diabetic-retinopathy、dota2、obesity、online-shoppers、raisin、support2

| 数据集 | 队列最优族 | Stage B 最优族 | 回退 | 队列最优损失 | Stage B 损失 |
|---|---|---|---|---|---|
| 2dplanes-cls | catboost | catboost | 是 | 0.08890 | 0.08778 |
| BachChoralHarmony_4552 | xgboost | xgboost | 否 | 0.21006 | 0.20565 |
| cpu_act_761 | catboost | catboost | 否 | 0.05674 | 0.05491 |
| default-of-credit-card-clients_42477 | catboost | catboost | 否 | 0.17633 | 0.17633 |
| delta_ailerons_803 | lightgbm | lightgbm | 否 | 0.05750 | 0.05470 |
| diabetic-retinopathy | linear_model | linear_model | 是 | 0.24891 | 0.24454 |
| dota2 | linear_model | lightgbm | 是 | 0.40065 | 0.39861 |
| dry-bean | mlp | lightgbm | 否 | 0.05980 | 0.05353 |
| in-vehicle-coupon | xgboost | xgboost | 否 | 0.23830 | 0.22522 |
| iranian-churn | lightgbm | lightgbm | 否 | 0.03860 | 0.03333 |
| obesity | extra_trees | extra_trees | 是 | 0.02871 | 0.02871 |
| online-shoppers | extra_trees | extra_trees | 是 | 0.15158 | 0.15076 |
| ova-breast | lda | lda | 否 | 0.00971 | 0.00971 |
| qsar-oral | libsvm_svc | lightgbm | 否 | 0.06283 | 0.05520 |
| raisin | random_forest | random_forest | 是 | 0.10556 | 0.10556 |
| scene_312 | lightgbm | lightgbm | 否 | 0.09336 | 0.08506 |
| students-dropout | extra_trees | extra_trees | 否 | 0.21469 | 0.20452 |
| support2 | lightgbm | lightgbm | 是 | 0.22954 | 0.22625 |

## FREE 通道

| 数据集 | 调用 | 接受 | 接受率 | 换族 | 改动中位 |
|---|---|---|---|---|---|
| 2dplanes-cls | 40 | 40 | 1.000 | 0 | 4.0 |
| BachChoralHarmony_4552 | 40 | 40 | 1.000 | 2 | 6.0 |
| airfoil_self_noise_44957 | 40 | 38 | 0.950 | 0 | 2.0 |
| apartment-rent | 40 | 38 | 0.950 | 3 | 3.0 |
| appliances-energy | 40 | 40 | 1.000 | 4 | 3.0 |
| beijing-pm25 | 40 | 40 | 1.000 | 0 | 7.0 |
| concrete_compressive_strength_44959 | 40 | 40 | 1.000 | 8 | 3.0 |
| cpu_act_761 | 40 | 39 | 0.975 | 0 | 4.0 |
| default-of-credit-card-clients_42477 | 40 | 40 | 1.000 | 0 | 3.0 |
| delays_zurich_transport_42495 | 40 | 40 | 1.000 | 2 | 8.0 |
| delta_ailerons_803 | 40 | 40 | 1.000 | 0 | 7.0 |
| diabetic-retinopathy | 40 | 36 | 0.900 | 5 | 3.0 |
| dota2 | 40 | 40 | 1.000 | 16 | 5.0 |
| dry-bean | 40 | 40 | 1.000 | 4 | 6.0 |
| elevators_216 | 40 | 40 | 1.000 | 18 | 4.5 |
| gas-turbine | 40 | 39 | 0.975 | 3 | 2.0 |
| house_16H_574 | 40 | 40 | 1.000 | 0 | 8.0 |
| houses_537 | 40 | 40 | 1.000 | 1 | 7.0 |
| in-vehicle-coupon | 40 | 40 | 1.000 | 0 | 6.0 |
| iranian-churn | 40 | 39 | 0.975 | 0 | 7.0 |
| obesity | 40 | 34 | 0.850 | 0 | 2.0 |
| online-shoppers | 40 | 39 | 0.975 | 8 | 4.0 |
| ova-breast | 39 | 27 | 0.692 | 8 | 3.0 |
| parkinsons-telemonitoring | 40 | 40 | 1.000 | 0 | 8.0 |
| pol_201 | 40 | 38 | 0.950 | 0 | 2.5 |
| qsar-oral | 40 | 40 | 1.000 | 2 | 5.5 |
| raisin | 40 | 40 | 1.000 | 1 | 3.0 |
| scene_312 | 40 | 40 | 1.000 | 0 | 7.0 |
| seoul-bike | 40 | 40 | 1.000 | 2 | 4.0 |
| socmob_541 | 40 | 40 | 1.000 | 1 | 7.0 |
| students-dropout | 40 | 32 | 0.800 | 0 | 2.0 |
| superconduct_43174 | — | — | — | — | — |
| support2 | 40 | 40 | 1.000 | 0 | 5.0 |
| tetouan-power | 40 | 33 | 0.825 | 6 | 2.0 |
| wine-reviews | 40 | 40 | 1.000 | 4 | 8.0 |
