# 基准对比汇总：cash_crs_similarity_comparison_20x50_codefix

- 类型：`cash-crs`
- 成功运行：260 次
- 数据集：20 个
- 随机种子：[42]
- 主指标：`score`（loss，越小越好）；分类为 `1 - accuracy`，回归为 MSE。
- 跨任务比较只看任务内排名，不直接平均不同量纲的 loss。
- 平均排名按“每个数据集内先对种子取平均”计算；某方法缺失某个数据集时，该数据集不参与它的排名，需结合数据集数列阅读。

## 分类任务

| 方法/配置 | 数据集数 | 平均 loss | CI 下限 | CI 上限 | 平均排名 | 第一名次数 | 第一名比例 | 平均 accuracy |
|---|---|---|---|---|---|---|---|---|
| wls_black_box_optimized_real_eval_2 | 10 | 0.0662 | 0.0246 | 0.1180 | 5.9000 | 1 | 0.1000 | 0.9338 |
| wls_first_Ridge_Struct_38_18th | 10 | 0.0640 | 0.0210 | 0.1120 | 6.0000 | 0 | 0.0000 | 0.9360 |
| wls_first_Ridge_1_18th | 10 | 0.0674 | 0.0259 | 0.1138 | 6.4000 | 0 | 0.0000 | 0.9326 |
| wls_first_Ridge_Pair_18th | 10 | 0.0674 | 0.0260 | 0.1177 | 6.4000 | 0 | 0.0000 | 0.9326 |
| wls_first_OLS_All_Features | 10 | 0.0663 | 0.0260 | 0.1151 | 6.5500 | 0 | 0.0000 | 0.9337 |
| wls_black_box_optimized_real_eval | 10 | 0.0676 | 0.0249 | 0.1152 | 6.5500 | 0 | 0.0000 | 0.9324 |
| wls_first_Ridge_1 | 10 | 0.0690 | 0.0229 | 0.1214 | 6.7500 | 0 | 0.0000 | 0.9310 |
| wls_first_OLS_All_Features_18th | 10 | 0.0691 | 0.0261 | 0.1191 | 6.9000 | 0 | 0.0000 | 0.9309 |
| wls_first_Ridge_150_18th | 10 | 0.0691 | 0.0258 | 0.1168 | 6.9000 | 0 | 0.0000 | 0.9309 |
| wls_first_Stacking_Feature_18th | 10 | 0.0675 | 0.0262 | 0.1183 | 7.2000 | 0 | 0.0000 | 0.9325 |
| wls_first_Stacking_Feature | 10 | 0.0720 | 0.0280 | 0.1264 | 7.9500 | 0 | 0.0000 | 0.9280 |
| multi_view_tuned | 10 | 0.0717 | 0.0287 | 0.1242 | 8.0500 | 0 | 0.0000 | 0.9283 |
| multi_view_untuned | 10 | 0.0771 | 0.0320 | 0.1283 | 9.4500 | 0 | 0.0000 | 0.9229 |

## 回归任务

| 方法/配置 | 数据集数 | 平均 loss | CI 下限 | CI 上限 | 平均排名 | 第一名次数 | 第一名比例 | 平均 MSE | 平均 R² |
|---|---|---|---|---|---|---|---|---|---|
| wls_first_Ridge_1 | 10 | 100576405.4118 | 82.9247 | 301713383.7588 | 4.6000 | 1 | 0.1000 | 100576405.4118 | 0.7416 |
| wls_black_box_optimized_real_eval | 10 | 100576405.7953 | 1186.4754 | 301713381.3997 | 5.9500 | 0 | 0.0000 | 100576405.7953 | 0.7411 |
| wls_first_Stacking_Feature | 10 | 100576411.5698 | 76.7939 | 301702438.5116 | 6.4500 | 0 | 0.0000 | 100576411.5698 | 0.7394 |
| wls_first_OLS_All_Features_18th | 10 | 100576413.7780 | 1154.5889 | 301703540.3477 | 6.5000 | 0 | 0.0000 | 100576413.7780 | 0.7410 |
| wls_first_Ridge_150_18th | 10 | 100576413.7780 | 91.3472 | 301703542.8437 | 6.5000 | 0 | 0.0000 | 100576413.7780 | 0.7410 |
| wls_first_Ridge_1_18th | 10 | 100576413.7780 | 1187.5150 | 301703563.6383 | 6.5000 | 0 | 0.0000 | 100576413.7780 | 0.7410 |
| wls_first_Ridge_Pair_18th | 10 | 100576413.7780 | 82.2988 | 301713397.8527 | 6.5000 | 0 | 0.0000 | 100576413.7780 | 0.7410 |
| multi_view_tuned | 10 | 96160925.0193 | 72.7854 | 288455644.7270 | 7.4000 | 1 | 0.1000 | 96160925.0193 | 0.7397 |
| wls_first_OLS_All_Features | 10 | 100576429.3489 | 95.6902 | 301702407.0491 | 7.5500 | 0 | 0.0000 | 100576429.3489 | 0.7402 |
| wls_first_Ridge_Struct_38_18th | 10 | 100576437.2278 | 69.7907 | 301703852.6136 | 7.7500 | 0 | 0.0000 | 100576437.2278 | 0.7385 |
| wls_first_Stacking_Feature_18th | 10 | 100576410.1368 | 77.2651 | 301713418.2425 | 8.3500 | 0 | 0.0000 | 100576410.1368 | 0.7357 |
| multi_view_untuned | 10 | 96160923.9128 | 78.6720 | 288455651.3372 | 8.4000 | 1 | 0.1000 | 96160923.9128 | 0.7400 |
| wls_black_box_optimized_real_eval_2 | 10 | 100576540.2186 | 87.8304 | 301702507.2324 | 8.5500 | 1 | 0.1000 | 100576540.2186 | 0.7397 |


## CASH-CRS 队列诊断

| 配置 | 相似度 | top_k_sim | top_k_config | n_push | 算法上限 | 队列上限 | 平均入队数 | 平均成功评估数 | 队列利用率 |
|---|---|---|---|---|---|---|---|---|---|
| wls_first_OLS_All_Features | wls:first_OLS_All_Features (r=0.477) | 100 | 50 | 2 | - | 50 | 50.0000 | 50.0000 | 1.0000 |
| wls_first_Ridge_Struct_38_18th | wls:first_Ridge_Struct_38_18th (r=0.322) | 100 | 50 | 2 | - | 50 | 50.0000 | 50.0000 | 1.0000 |
| wls_first_Stacking_Feature | wls:first_Stacking_Feature (r=-0.212) | 100 | 50 | 2 | - | 50 | 50.0000 | 50.0000 | 1.0000 |
| wls_first_Ridge_150_18th | wls:first_Ridge_150_18th (r=0.477) | 100 | 50 | 2 | - | 50 | 50.0000 | 50.0000 | 1.0000 |
| wls_first_Ridge_1 | wls:first_Ridge_1 (r=-0.060) | 100 | 50 | 2 | - | 50 | 50.0000 | 50.0000 | 1.0000 |
| wls_first_Stacking_Feature_18th | wls:first_Stacking_Feature_18th (r=0.412) | 100 | 50 | 2 | - | 50 | 50.0000 | 50.0000 | 1.0000 |
| wls_black_box_optimized_real_eval_2 | wls:black_box_optimized_real_eval_2 (r=0.012) | 100 | 50 | 2 | - | 50 | 50.0000 | 49.9500 | 0.9990 |
| multi_view_untuned | multi_view:custom | 100 | 50 | 2 | - | 50 | 50.0000 | 49.9500 | 0.9990 |
| wls_black_box_optimized_real_eval | wls:black_box_optimized_real_eval (r=0.150) | 100 | 50 | 2 | - | 50 | 50.0000 | 49.9500 | 0.9990 |
| wls_first_Ridge_1_18th | wls:first_Ridge_1_18th (r=0.478) | 100 | 50 | 2 | - | 50 | 50.0000 | 49.9500 | 0.9990 |
| wls_first_OLS_All_Features_18th | wls:first_OLS_All_Features_18th (r=0.477) | 100 | 50 | 2 | - | 50 | 50.0000 | 49.9500 | 0.9990 |
| wls_first_Ridge_Pair_18th | wls:first_Ridge_Pair_18th (r=0.403) | 100 | 50 | 2 | - | 50 | 50.0000 | 49.9500 | 0.9990 |
| multi_view_tuned | multi_view:custom | 100 | 50 | 2 | - | 50 | 50.0000 | 49.9000 | 0.9980 |


## 统计检验

- Wilcoxon signed-rank + Holm，alpha=0.05，min_pairs=5
- 共 148 个配对比较，Holm 校正后显著 0 个。

## 数据质量与敏感性

- 重复率 > 5% 的数据集：`analcatdata_supreme_728`, `seattlecrime6_42496`。主结果保留原数据；下表排除这些数据集后重新汇总。


| 任务 | 方法/配置 | 数据集数 | 平均 loss | 平均排名 |
|---|---|---|---|---|
| classification | wls_black_box_optimized_real_eval_2 | 9 | 0.0727 | 5.7222 |
| classification | wls_first_Ridge_1_18th | 9 | 0.0741 | 6.2778 |
| classification | wls_first_Ridge_Pair_18th | 9 | 0.0741 | 6.2778 |
| classification | wls_first_OLS_All_Features | 9 | 0.0728 | 6.4444 |
| classification | wls_first_Ridge_Struct_38_18th | 9 | 0.0704 | 6.5000 |
| classification | wls_first_Stacking_Feature_18th | 9 | 0.0740 | 6.5556 |
| classification | wls_first_Ridge_1 | 9 | 0.0759 | 6.6667 |
| classification | wls_first_OLS_All_Features_18th | 9 | 0.0759 | 6.8333 |
| classification | wls_first_Ridge_150_18th | 9 | 0.0759 | 6.8333 |
| classification | wls_black_box_optimized_real_eval | 9 | 0.0744 | 7.1111 |
| classification | wls_first_Stacking_Feature | 9 | 0.0792 | 8.0000 |
| classification | multi_view_tuned | 9 | 0.0788 | 8.1111 |
| classification | multi_view_untuned | 9 | 0.0849 | 9.6667 |
| regression | wls_first_Ridge_1 | 9 | 111738000.5351 | 4.7778 |
| regression | wls_black_box_optimized_real_eval | 9 | 111738000.9612 | 6.2778 |
| regression | wls_first_OLS_All_Features_18th | 9 | 111738000.9288 | 6.3333 |
| regression | wls_first_Ridge_150_18th | 9 | 111738000.9288 | 6.3333 |
| regression | wls_first_Ridge_1_18th | 9 | 111738000.9288 | 6.3333 |
| regression | wls_first_Ridge_Pair_18th | 9 | 111738000.9288 | 6.3333 |
| regression | wls_first_Stacking_Feature | 9 | 111738007.3774 | 6.8333 |
| regression | multi_view_tuned | 9 | 106831777.0980 | 6.9444 |
| regression | wls_first_Ridge_Struct_38_18th | 9 | 111738026.9841 | 7.7222 |
| regression | multi_view_untuned | 9 | 106831775.8684 | 8.0556 |
| regression | wls_black_box_optimized_real_eval_2 | 9 | 111738007.8338 | 8.0556 |
| regression | wls_first_OLS_All_Features | 9 | 111738027.1319 | 8.0556 |
| regression | wls_first_Stacking_Feature_18th | 9 | 111738005.7852 | 8.9444 |

