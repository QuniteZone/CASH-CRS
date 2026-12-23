# paper_30ds_3seeds_b100_qwen4_v11 vs paper_30ds_3seeds_b100_qwen4_v10：配对对比报告

- 基线：`paper_30ds_3seeds_b100_qwen4_v10`；新方法：`paper_30ds_3seeds_b100_qwen4_v11`
- 配对成功 runs：90 / 90 / 90

## 1. 汇总指标（按 run 平均）

| task | n_runs | metric | baseline_metric | new_method_metric | baseline_loss | new_method_loss | rel_loss_mean_pct | rel_loss_median_pct | rel_val_mean_pct | rel_val_median_pct | runs_better_loss | runs_worse_loss | runs_tie_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| classification | 42 | accuracy | 0.881295 | 0.885988 | 0.118708 | 0.114011 | 2.42179 | 0.219166 | 0.908708 | 0.141227 | 22 | 15 | 5 |
| regression | 48 | R² | 0.762372 | 0.782015 | 1.21448e+08 | 1.2072e+08 | 12.4437 | 1.66839 | 13.8159 | 0.982326 | 37 | 11 | 0 |
| all | 90 | - | nan | nan | 6.47724e+07 | 6.43838e+07 | 7.76683 | 1.10744 | 7.79253 | 0.717388 | 59 | 26 | 5 |

## 2. 逐数据集（3 seeds 平均）

| task | dataset | metric | baseline_val | new_method_val | delta | baseline_test_loss | new_method_test_loss | rel_test_loss_pct | baseline_validation_loss | new_method_validation_loss | rel_val_loss_pct | new_better | new_worse | baseline_elapsed_s | new_method_elapsed_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| classification | 2dplanes-cls | accuracy | 0.9083 | 0.910033 | 0.00173333 | 0.0917087 | 0.0899617 | 1.83395 | 0.0882777 | 0.08678 | 1.69136 | True | False | 1569.08 | 1809.83 |
| classification | cpu_act_761 | accuracy | 0.9323 | 0.932267 | -3.33333e-05 | 0.0677243 | 0.0677243 | -0.074009 | 0.0502337 | 0.0473867 | 5.87264 | False | True | 766.807 | 408.285 |
| classification | default-of-credit-card-clients_42477 | accuracy | 0.820167 | 0.8197 | -0.000466667 | 0.179821 | 0.180321 | -0.276208 | 0.176929 | 0.176651 | 0.160069 | False | True | 1872.12 | 1063.84 |
| classification | delta_ailerons_803 | accuracy | 0.9439 | 0.943667 | -0.000233333 | 0.056101 | 0.0563347 | -0.547282 | 0.0539973 | 0.0549323 | -1.86444 | False | True | 606.872 | 341.292 |
| classification | diabetic-retinopathy | accuracy | 0.7435 | 0.744933 | 0.00143333 | 0.256522 | 0.255072 | -1.9747 | 0.262009 | 0.253275 | 3.16965 | True | False | 380.66 | 198.102 |
| classification | dry-bean | accuracy | 0.9268 | 0.927767 | 0.000966667 | 0.0732127 | 0.0722283 | 1.38816 | 0.0641073 | 0.0639843 | 0.263764 | True | False | 2760.64 | 1807.96 |
| classification | in-vehicle-coupon | accuracy | 0.7691 | 0.773167 | 0.00406667 | 0.230901 | 0.226804 | 1.77209 | 0.228654 | 0.228522 | 0.0666115 | True | False | 1932.32 | 1060.63 |
| classification | iranian-churn | accuracy | 0.951467 | 0.949133 | -0.00233333 | 0.048538 | 0.0508773 | -6.06108 | 0.033918 | 0.0362573 | -7.22267 | False | True | 658.825 | 268.407 |
| classification | obesity | accuracy | 0.9689 | 0.9673 | -0.0016 | 0.0311007 | 0.0326953 | -6.7092 | 0.0207337 | 0.0215313 | -8.33449 | False | True | 914.551 | 529.012 |
| classification | online-shoppers | accuracy | 0.845533 | 0.900733 | 0.0552 | 0.154445 | 0.0992763 | 35.7226 | 0.14871 | 0.0961353 | 35.3569 | True | False | 1332.54 | 863.515 |
| classification | ova-breast | accuracy | 0.967633 | 0.9698 | 0.00216667 | 0.0323623 | 0.030205 | 6.66625 | 0.012945 | 0.0151023 | -16.6654 | True | False | 10845.2 | 9483.21 |
| classification | raisin | accuracy | 0.883333 | 0.8852 | 0.00186667 | 0.116667 | 0.114815 | 1.77829 | 0.103704 | 0.101852 | 1.75452 | True | False | 881.97 | 209.48 |
| classification | scene_312 | accuracy | 0.897233 | 0.896533 | -0.0007 | 0.102778 | 0.103472 | -1.22635 | 0.0847223 | 0.086111 | -1.7541 | False | True | 782.478 | 1489.92 |
| classification | support2 | accuracy | 0.779967 | 0.7836 | 0.00363333 | 0.220025 | 0.216365 | 1.6126 | 0.216365 | 0.215816 | 0.227437 | True | False | 948.949 | 759.995 |
| regression | airfoil_self_noise_44957 | r2 | 0.956087 | 0.968614 | 0.0125273 | 2.08117 | 1.48483 | 28.0012 | 2.47266 | 2.07328 | 15.6957 | True | False | 415.707 | 345.316 |
| regression | apartment-rent | r2 | 0.66678 | 0.671143 | 0.00436267 | 318702 | 314489 | 1.20309 | 216598 | 214585 | 1.08369 | True | False | 7805.11 | 7301.42 |
| regression | appliances-energy | r2 | 0.633159 | 0.615762 | -0.0173967 | 3689.79 | 3865.81 | -4.72748 | 4774.04 | 4803.79 | -0.605761 | False | True | 2749.96 | 2144.23 |
| regression | beijing-pm25 | r2 | 0.881072 | 0.882886 | 0.00181367 | 1014.78 | 999.587 | 1.59866 | 1242.21 | 1247.83 | -0.44093 | True | False | 7678.94 | 4718.62 |
| regression | concrete_compressive_strength_44959 | r2 | 0.928408 | 0.927704 | -0.000704667 | 20.8507 | 21.042 | -0.994398 | 15.3179 | 15.3492 | -0.312065 | False | True | 1116.07 | 442.189 |
| regression | delays_zurich_transport_42495 | r2 | 0.19493 | 0.203152 | 0.00822167 | 10780.1 | 10655.8 | 1.00822 | 11463 | 11367.5 | 0.822123 | True | False | 1570.3 | 4736.88 |
| regression | elevators_216 | r2 | 0.885387 | 0.906809 | 0.021422 | 5e-06 | 4e-06 | 20 | 6.33333e-06 | 4e-06 | 36.5079 | True | False | 1151.22 | 775.897 |
| regression | gas-turbine | r2 | 0.910951 | 0.91125 | 0.000299333 | 11.9009 | 11.8599 | 0.34771 | 12.242 | 12.4219 | -1.5532 | True | False | 11558.1 | 8710.75 |
| regression | houses_537 | r2 | 0.856024 | 0.856903 | 0.000879333 | 1.92294e+09 | 1.91139e+09 | 0.592151 | 2.0503e+09 | 2.00712e+09 | 2.02082 | True | False | 1535.21 | 1316.4 |
| regression | parkinsons-telemonitoring | r2 | 0.977954 | 0.979671 | 0.001717 | 2.39658 | 2.2096 | 7.81696 | 3.05451 | 2.9085 | 5.76561 | True | False | 1776.12 | 2280.83 |
| regression | pol_201 | r2 | 0.891023 | 0.990226 | 0.0992037 | 187.948 | 16.9261 | 90.8315 | 233.067 | 18.058 | 92.2553 | True | False | 1523.4 | 1940.3 |
| regression | seoul-bike | r2 | 0.790516 | 0.799074 | 0.008558 | 85618.8 | 82129.7 | 4.12073 | 80434.9 | 74083 | 8.06504 | True | False | 757.374 | 868.044 |
| regression | socmob_541 | r2 | 0.664445 | 0.832268 | 0.167823 | 624.18 | 311.564 | 50.1341 | 469.542 | 169.337 | 61.217 | True | False | 614.417 | 347.313 |
| regression | superconduct_43174 | r2 | 0.931683 | 0.93021 | -0.00147267 | 81.1486 | 82.9024 | -2.2073 | 93.268 | 94.051 | -0.836377 | False | True | 6316.47 | 3373.21 |
| regression | tetouan-power | r2 | 0.610346 | 0.612295 | 0.00194933 | 1.98116e+07 | 1.97121e+07 | 0.499919 | 2.11263e+07 | 2.10188e+07 | 0.508824 | True | False | 10338.1 | 9552.81 |
| regression | wine-reviews | r2 | 0.419189 | 0.424268 | 0.00507867 | 6.36752 | 6.31181 | 0.874671 | 6.36808 | 6.31334 | 0.8603 | True | False | 3343.09 | 1266.76 |

## 3. 数据集级别胜负与统计检验

- **classification**（14 数据集）：按 3-seed 平均主指标，新方法更好 **8** / 更差 **6** / 持平 **0**；Wilcoxon signed-rank p=0.1353；paired t-test p=0.2522；平均 Δ(主指标)=0.00469286，中位 Δ=0.0012；平均相对测试 loss 变化=2.422%，平均相对验证 loss 变化=0.909%
- **regression**（16 数据集）：按 3-seed 平均主指标，新方法更好 **13** / 更差 **3** / 持平 **0**；Wilcoxon signed-rank p=0.009186；paired t-test p=0.1144；平均 Δ(主指标)=0.0196426，中位 Δ=0.003156；平均相对测试 loss 变化=12.444%，平均相对验证 loss 变化=13.816%

## 4. run 级配对检验（相对 loss 改善%）

- **classification**（42 runs）：相对 loss 改善 mean=2.422% median=0.219%；Wilcoxon p=0.1818；one-sample t p=0.2225
- **regression**（48 runs）：相对 loss 改善 mean=12.444% median=1.668%；Wilcoxon p=4.662e-05；one-sample t p=0.001231

