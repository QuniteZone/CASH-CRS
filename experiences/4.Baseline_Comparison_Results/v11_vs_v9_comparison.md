# paper_30ds_3seeds_b100_qwen4_v11 vs paper_30ds_3seeds_b100_qwen4_v9：配对对比报告

- 基线：`paper_30ds_3seeds_b100_qwen4_v9`；新方法：`paper_30ds_3seeds_b100_qwen4_v11`
- 配对成功 runs：90 / 90 / 90

## 1. 汇总指标（按 run 平均）

| task | n_runs | metric | baseline_metric | new_method_metric | baseline_loss | new_method_loss | rel_loss_mean_pct | rel_loss_median_pct | rel_val_mean_pct | rel_val_median_pct | runs_better_loss | runs_worse_loss | runs_tie_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| classification | 42 | accuracy | 0.880519 | 0.885988 | 0.119483 | 0.114011 | -2.12892 | 0.753789 | 3.71856 | 1.15291 | 23 | 16 | 3 |
| regression | 48 | R² | 0.762907 | 0.782015 | 1.20555e+08 | 1.2072e+08 | 13.6782 | 1.411 | 13.4003 | 0.875228 | 37 | 11 | 0 |
| all | 90 | - | nan | nan | 6.42961e+07 | 6.43838e+07 | 6.30154 | 1.25216 | 8.88218 | 0.907441 | 60 | 27 | 3 |

## 2. 逐数据集（3 seeds 平均）

| task | dataset | metric | baseline_val | new_method_val | delta | baseline_test_loss | new_method_test_loss | rel_test_loss_pct | baseline_validation_loss | new_method_validation_loss | rel_val_loss_pct | new_better | new_worse | baseline_elapsed_s | new_method_elapsed_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| classification | 2dplanes-cls | accuracy | 0.907433 | 0.910033 | 0.0026 | 0.092582 | 0.0899617 | 2.84088 | 0.0885273 | 0.08678 | 1.98069 | True | False | 411.172 | 1809.83 |
| classification | cpu_act_761 | accuracy | 0.931267 | 0.932267 | 0.001 | 0.068741 | 0.0677243 | 1.60978 | 0.049827 | 0.0473867 | 5.12978 | True | False | 544.634 | 408.285 |
| classification | default-of-credit-card-clients_42477 | accuracy | 0.819233 | 0.8197 | 0.000466667 | 0.180767 | 0.180321 | 0.245675 | 0.176817 | 0.176651 | 0.0964821 | True | False | 850.873 | 1063.84 |
| classification | delta_ailerons_803 | accuracy | 0.944133 | 0.943667 | -0.000466667 | 0.055867 | 0.0563347 | -0.717093 | 0.0553997 | 0.0549323 | 0.764809 | False | True | 361.266 | 341.292 |
| classification | diabetic-retinopathy | accuracy | 0.7261 | 0.744933 | 0.0188333 | 0.273913 | 0.255072 | 4.35169 | 0.263464 | 0.253275 | 3.74345 | True | False | 439.438 | 198.102 |
| classification | dry-bean | accuracy | 0.926033 | 0.927767 | 0.00173333 | 0.073951 | 0.0722283 | 2.37442 | 0.0647223 | 0.0639843 | 1.1971 | True | False | 1703.56 | 1807.96 |
| classification | in-vehicle-coupon | accuracy | 0.769367 | 0.773167 | 0.0038 | 0.230637 | 0.226804 | 1.65556 | 0.227069 | 0.228522 | -0.663225 | True | False | 459.29 | 1060.63 |
| classification | iranian-churn | accuracy | 0.9544 | 0.949133 | -0.00526667 | 0.045614 | 0.0508773 | -12.6577 | 0.0385963 | 0.0362573 | 6.68285 | False | True | 496.707 | 268.407 |
| classification | obesity | accuracy | 0.975267 | 0.9673 | -0.00796667 | 0.024721 | 0.0326953 | -71.6646 | 0.0223287 | 0.0215313 | 2.77739 | False | True | 451.569 | 529.012 |
| classification | online-shoppers | accuracy | 0.8468 | 0.900733 | 0.0539333 | 0.153216 | 0.0992763 | 35.1984 | 0.148573 | 0.0961353 | 35.2983 | True | False | 728.276 | 863.515 |
| classification | ova-breast | accuracy | 0.9687 | 0.9698 | 0.0011 | 0.0312833 | 0.030205 | 3.3321 | 0.0140237 | 0.0151023 | -11.1101 | True | False | 9391.13 | 9483.21 |
| classification | raisin | accuracy | 0.887033 | 0.8852 | -0.00183333 | 0.112963 | 0.114815 | -2.68592 | 0.107408 | 0.101852 | 5.08782 | False | True | 413.904 | 209.48 |
| classification | scene_312 | accuracy | 0.890967 | 0.896533 | 0.00556667 | 0.109028 | 0.103472 | 4.94789 | 0.0868053 | 0.086111 | 0.647997 | True | False | 734.248 | 1489.92 |
| classification | support2 | accuracy | 0.780533 | 0.7836 | 0.00306667 | 0.219476 | 0.216365 | 1.36402 | 0.216731 | 0.215816 | 0.426526 | True | False | 514.32 | 759.995 |
| regression | airfoil_self_noise_44957 | r2 | 0.956283 | 0.968614 | 0.0123307 | 2.07444 | 1.48483 | 27.6161 | 2.47178 | 2.07328 | 15.7049 | True | False | 1044.4 | 345.316 |
| regression | apartment-rent | r2 | 0.664024 | 0.671143 | 0.00711833 | 322125 | 314489 | 1.59635 | 211732 | 214585 | -0.983479 | True | False | 4093.74 | 7301.42 |
| regression | appliances-energy | r2 | 0.631671 | 0.615762 | -0.015909 | 3704.7 | 3865.81 | -4.30437 | 4778.35 | 4803.79 | -0.51075 | False | True | 2926.12 | 2144.23 |
| regression | beijing-pm25 | r2 | 0.886604 | 0.882886 | -0.00371833 | 968.275 | 999.587 | -3.73012 | 1195.65 | 1247.83 | -4.54551 | False | True | 6634 | 4718.62 |
| regression | concrete_compressive_strength_44959 | r2 | 0.924195 | 0.927704 | 0.003509 | 22.0729 | 21.042 | 4.79889 | 15.0275 | 15.3492 | -2.56809 | True | False | 225.605 | 442.189 |
| regression | delays_zurich_transport_42495 | r2 | 0.201008 | 0.203152 | 0.00214367 | 10694.7 | 10655.8 | 0.26031 | 11458.7 | 11367.5 | 0.799707 | True | False | 1889 | 4736.88 |
| regression | elevators_216 | r2 | 0.88037 | 0.906809 | 0.026439 | 5.66667e-06 | 4e-06 | 28.8889 | 6e-06 | 4e-06 | 32.0635 | True | False | 1168.25 | 775.897 |
| regression | gas-turbine | r2 | 0.911083 | 0.91125 | 0.000166667 | 11.8834 | 11.8599 | 0.197207 | 12.3999 | 12.4219 | -0.186683 | True | False | 5409.73 | 8710.75 |
| regression | houses_537 | r2 | 0.8571 | 0.856903 | -0.000197 | 1.90865e+09 | 1.91139e+09 | -0.148653 | 2.01814e+09 | 2.00712e+09 | 0.422577 | False | True | 3073.63 | 1316.4 |
| regression | parkinsons-telemonitoring | r2 | 0.974946 | 0.979671 | 0.00472467 | 2.71861 | 2.2096 | 18.2507 | 3.26815 | 2.9085 | 11.4453 | True | False | 1691.25 | 2280.83 |
| regression | pol_201 | r2 | 0.890547 | 0.990226 | 0.099679 | 188.774 | 16.9261 | 90.8648 | 231.719 | 18.058 | 92.2109 | True | False | 898.238 | 1940.3 |
| regression | seoul-bike | r2 | 0.787083 | 0.799074 | 0.0119913 | 87037.4 | 82129.7 | 5.70747 | 80220.4 | 74083 | 7.79173 | True | False | 1538.97 | 868.044 |
| regression | socmob_541 | r2 | 0.680227 | 0.832268 | 0.152041 | 593.529 | 311.564 | 48.0405 | 479.535 | 169.337 | 62.3373 | True | False | 584.431 | 347.313 |
| regression | superconduct_43174 | r2 | 0.930433 | 0.93021 | -0.000222667 | 82.6377 | 82.9024 | -0.31893 | 93.0199 | 94.051 | -1.10854 | False | True | 7717.57 | 3373.21 |
| regression | tetouan-power | r2 | 0.610361 | 0.612295 | 0.00193367 | 1.98108e+07 | 1.97121e+07 | 0.495832 | 2.11444e+07 | 2.10188e+07 | 0.595125 | True | False | 10948.1 | 9552.81 |
| regression | wine-reviews | r2 | 0.420576 | 0.424268 | 0.00369167 | 6.35221 | 6.31181 | 0.636089 | 6.37305 | 6.31334 | 0.937519 | True | False | 1039.56 | 1266.76 |

## 3. 数据集级别胜负与统计检验

- **classification**（14 数据集）：按 3-seed 平均主指标，新方法更好 **10** / 更差 **4** / 持平 **0**；Wilcoxon signed-rank p=0.1487；paired t-test p=0.2014；平均 Δ(主指标)=0.00546905，中位 Δ=0.00141667；平均相对测试 loss 变化=-2.129%，平均相对验证 loss 变化=3.719%
- **regression**（16 数据集）：按 3-seed 平均主指标，新方法更好 **12** / 更差 **4** / 持平 **0**；Wilcoxon signed-rank p=0.02899；paired t-test p=0.1004；平均 Δ(主指标)=0.0191076，中位 Δ=0.00360033；平均相对测试 loss 变化=13.678%，平均相对验证 loss 变化=13.400%

## 4. run 级配对检验（相对 loss 改善%）

- **classification**（42 runs）：相对 loss 改善 mean=-2.129% median=0.754%；Wilcoxon p=0.357；one-sample t p=0.6889
- **regression**（48 runs）：相对 loss 改善 mean=13.678% median=1.411%；Wilcoxon p=3.574e-05；one-sample t p=0.000456

