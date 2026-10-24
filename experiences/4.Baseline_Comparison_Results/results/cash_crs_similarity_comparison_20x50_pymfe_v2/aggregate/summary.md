# 基准对比汇总：cash_crs_similarity_comparison_20x50_pymfe_v2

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
| wls_black_box_optimized_real_eval_2 | 10 | 0.0638 | 0.0205 | 0.1171 | 5.1500 | 1 | 0.1000 | 0.9362 |
| wls_first_Ridge_1 | 10 | 0.0673 | 0.0219 | 0.1186 | 5.3500 | 0 | 0.0000 | 0.9327 |
| wls_first_Ridge_Struct_38_18th | 10 | 0.0644 | 0.0206 | 0.1128 | 6.1500 | 0 | 0.0000 | 0.9356 |
| wls_black_box_optimized_real_eval | 10 | 0.0724 | 0.0266 | 0.1193 | 6.5500 | 0 | 0.0000 | 0.9276 |
| wls_first_Stacking_Feature | 10 | 0.0715 | 0.0284 | 0.1247 | 6.8000 | 1 | 0.1000 | 0.9285 |
| wls_first_OLS_All_Features_18th | 10 | 0.0673 | 0.0213 | 0.1237 | 7.0000 | 0 | 0.0000 | 0.9326 |
| wls_first_Ridge_1_18th | 10 | 0.0673 | 0.0209 | 0.1187 | 7.0000 | 0 | 0.0000 | 0.9326 |
| wls_first_Ridge_Pair_18th | 10 | 0.0673 | 0.0215 | 0.1233 | 7.0000 | 0 | 0.0000 | 0.9326 |
| wls_first_Stacking_Feature_18th | 10 | 0.0724 | 0.0283 | 0.1232 | 7.0500 | 0 | 0.0000 | 0.9276 |
| wls_first_Ridge_150_18th | 10 | 0.0718 | 0.0259 | 0.1232 | 7.8500 | 0 | 0.0000 | 0.9282 |
| multi_view_untuned | 10 | 0.0720 | 0.0264 | 0.1247 | 8.0500 | 0 | 0.0000 | 0.9281 |
| multi_view_tuned | 10 | 0.0770 | 0.0323 | 0.1292 | 8.4000 | 0 | 0.0000 | 0.9230 |
| wls_first_OLS_All_Features | 10 | 0.0725 | 0.0311 | 0.1205 | 8.6500 | 1 | 0.1000 | 0.9275 |

## 回归任务

| 方法/配置 | 数据集数 | 平均 loss | CI 下限 | CI 上限 | 平均排名 | 第一名次数 | 第一名比例 | 平均 MSE | 平均 R² |
|---|---|---|---|---|---|---|---|---|---|
| multi_view_tuned | 10 | 88157352.5740 | 70.7092 | 264444975.7694 | 4.0000 | 3 | 0.3000 | 88157352.5740 | 0.7465 |
| wls_black_box_optimized_real_eval | 10 | 97317104.4883 | 1194.5546 | 291935407.3247 | 5.2500 | 1 | 0.1000 | 97317104.4883 | 0.7393 |
| multi_view_untuned | 10 | 95863405.8402 | 79.4566 | 287563102.3644 | 5.6500 | 1 | 0.1000 | 95863405.8402 | 0.7402 |
| wls_first_Ridge_Struct_38_18th | 10 | 98235699.0490 | 70.1421 | 294681414.9892 | 5.7500 | 0 | 0.0000 | 98235699.0490 | 0.7360 |
| wls_first_Ridge_1 | 10 | 97317077.6929 | 87.8266 | 291935322.7124 | 6.2000 | 0 | 0.0000 | 97317077.6929 | 0.7298 |
| wls_first_Stacking_Feature_18th | 10 | 100576437.3928 | 76.0699 | 301713433.4413 | 6.8500 | 1 | 0.1000 | 100576437.3928 | 0.7343 |
| wls_first_OLS_All_Features_18th | 10 | 98235692.0090 | 1178.1186 | 294681138.1248 | 7.1500 | 0 | 0.0000 | 98235692.0090 | 0.7281 |
| wls_first_Stacking_Feature | 10 | 99372957.7527 | 81.4896 | 298092040.7493 | 7.7500 | 0 | 0.0000 | 99372957.7527 | 0.7304 |
| wls_first_Ridge_150_18th | 10 | 98235833.0817 | 94.3197 | 294681282.3361 | 7.9000 | 0 | 0.0000 | 98235833.0817 | 0.7248 |
| wls_first_Ridge_1_18th | 10 | 98235693.7279 | 1213.5179 | 294681169.1850 | 8.3000 | 0 | 0.0000 | 98235693.7279 | 0.7266 |
| wls_first_Ridge_Pair_18th | 10 | 98235693.7279 | 88.2161 | 294691052.1437 | 8.3000 | 0 | 0.0000 | 98235693.7279 | 0.7266 |
| wls_first_OLS_All_Features | 10 | 101035066.0048 | 97.6926 | 303078054.6395 | 8.7500 | 0 | 0.0000 | 101035066.0048 | 0.7319 |
| wls_black_box_optimized_real_eval_2 | 10 | 101035025.0689 | 93.0022 | 303078003.7094 | 9.1500 | 0 | 0.0000 | 101035025.0689 | 0.7338 |


## CASH-CRS 队列诊断

| 配置 | 相似度 | top_k_sim | top_k_config | n_push | 算法上限 | 队列上限 | 平均入队数 | 平均成功评估数 | 队列利用率 |
|---|---|---|---|---|---|---|---|---|---|
| multi_view_tuned | multi_view:custom | 40 | 50 | 2 | 2 | 50 | 24.3000 | 24.3000 | 1.0000 |
| wls_black_box_optimized_real_eval | wls:black_box_optimized_real_eval (r=0.150) | 40 | 50 | 2 | 2 | 50 | 19.1000 | 19.1000 | 1.0000 |
| wls_black_box_optimized_real_eval_2 | wls:black_box_optimized_real_eval_2 (r=0.012) | 40 | 50 | 2 | 2 | 50 | 18.9000 | 18.9000 | 1.0000 |
| wls_first_OLS_All_Features | wls:first_OLS_All_Features (r=0.477) | 40 | 50 | 2 | 2 | 50 | 21.8500 | 21.8500 | 1.0000 |
| wls_first_OLS_All_Features_18th | wls:first_OLS_All_Features_18th (r=0.477) | 40 | 50 | 2 | 2 | 50 | 22.6000 | 22.6000 | 1.0000 |
| wls_first_Ridge_Pair_18th | wls:first_Ridge_Pair_18th (r=0.403) | 40 | 50 | 2 | 2 | 50 | 22.1500 | 22.1500 | 1.0000 |
| wls_first_Ridge_1 | wls:first_Ridge_1 (r=-0.060) | 40 | 50 | 2 | 2 | 50 | 21.4500 | 21.4500 | 1.0000 |
| wls_first_Ridge_150_18th | wls:first_Ridge_150_18th (r=0.477) | 40 | 50 | 2 | 2 | 50 | 22.2500 | 22.2500 | 1.0000 |
| wls_first_Ridge_1_18th | wls:first_Ridge_1_18th (r=0.478) | 40 | 50 | 2 | 2 | 50 | 22.1500 | 22.1500 | 1.0000 |
| wls_first_Stacking_Feature | wls:first_Stacking_Feature (r=-0.212) | 40 | 50 | 2 | 2 | 50 | 22.4000 | 22.4000 | 1.0000 |
| wls_first_Ridge_Struct_38_18th | wls:first_Ridge_Struct_38_18th (r=0.322) | 40 | 50 | 2 | 2 | 50 | 22.0000 | 22.0000 | 1.0000 |
| wls_first_Stacking_Feature_18th | wls:first_Stacking_Feature_18th (r=0.412) | 40 | 50 | 2 | 2 | 50 | 23.4500 | 23.4500 | 1.0000 |
| multi_view_untuned | multi_view:custom | 40 | 50 | 2 | 2 | 50 | 25.6000 | 25.5500 | 0.9983 |


## 统计检验

- Wilcoxon signed-rank + Holm，alpha=0.05，min_pairs=5
- 共 152 个配对比较，Holm 校正后显著 0 个。

## 数据质量与敏感性

- 重复率 > 5% 的数据集：`analcatdata_supreme_728`, `seattlecrime6_42496`。主结果保留原数据；下表排除这些数据集后重新汇总。


| 任务 | 方法/配置 | 数据集数 | 平均 loss | 平均排名 |
|---|---|---|---|---|
| classification | wls_black_box_optimized_real_eval_2 | 9 | 0.0701 | 5.4444 |
| classification | wls_first_Ridge_1 | 9 | 0.0741 | 5.6667 |
| classification | wls_first_Ridge_Struct_38_18th | 9 | 0.0705 | 5.7778 |
| classification | wls_first_OLS_All_Features_18th | 9 | 0.0739 | 6.7222 |
| classification | wls_first_Ridge_1_18th | 9 | 0.0739 | 6.7222 |
| classification | wls_first_Ridge_Pair_18th | 9 | 0.0739 | 6.7222 |
| classification | wls_black_box_optimized_real_eval | 9 | 0.0796 | 6.7222 |
| classification | wls_first_Stacking_Feature | 9 | 0.0788 | 7.2778 |
| classification | wls_first_Stacking_Feature_18th | 9 | 0.0797 | 7.5556 |
| classification | wls_first_Ridge_150_18th | 9 | 0.0789 | 7.6667 |
| classification | multi_view_untuned | 9 | 0.0790 | 7.8889 |
| classification | multi_view_tuned | 9 | 0.0846 | 8.2778 |
| classification | wls_first_OLS_All_Features | 9 | 0.0796 | 8.5556 |
| regression | multi_view_tuned | 9 | 97938929.1902 | 3.5556 |
| regression | wls_first_Ridge_Struct_38_18th | 9 | 109137081.5753 | 5.1667 |
| regression | multi_view_untuned | 9 | 106501210.5970 | 5.3889 |
| regression | wls_black_box_optimized_real_eval | 9 | 108116505.3636 | 5.3889 |
| regression | wls_first_Ridge_1 | 9 | 108116525.2919 | 6.7222 |
| regression | wls_first_OLS_All_Features_18th | 9 | 109137084.1180 | 7.0556 |
| regression | wls_first_Stacking_Feature_18th | 9 | 111738027.1675 | 7.2778 |
| regression | wls_first_Ridge_150_18th | 9 | 109137084.1180 | 7.3333 |
| regression | wls_first_Ridge_1_18th | 9 | 109137086.0278 | 8.3333 |
| regression | wls_first_Ridge_Pair_18th | 9 | 109137086.0278 | 8.3333 |
| regression | wls_first_OLS_All_Features | 9 | 112247480.9296 | 8.3889 |
| regression | wls_first_Stacking_Feature | 9 | 110400836.4694 | 8.4444 |
| regression | wls_black_box_optimized_real_eval_2 | 9 | 112247480.5385 | 9.6111 |

