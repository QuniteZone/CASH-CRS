# KT-CASH kt_cash_35ds

预算 50、种子 42；指标列是**测试集**原始指标，`best_trial` 是验证集上首次达到最优的 trial 序号。

| 数据集 | 任务 | KT-CASH 指标 / best_trial |
|---|---|---|
| 2dplanes-cls | classification | 0.0889 / 12 |
| BachChoralHarmony_4552 | classification | 0.2101 / 35 |
| airfoil_self_noise_44957 | regression | 2.9426 / 8 |
| apartment-rent | regression | 192409.6358 / 44 |
| appliances-energy | regression | 4557.4004 / 4 |
| beijing-pm25 | regression | 1249.7730 / 36 |
| concrete_compressive_strength_44959 | regression | 21.7986 / 11 |
| cpu_act_761 | classification | 0.0555 / 20 |
| default-of-credit-card-clients_42477 | classification | 0.1762 / 40 |
| delays_zurich_transport_42495 | regression | 12067.6521 / 48 |
| delta_ailerons_803 | classification | 0.0575 / 47 |
| diabetic-retinopathy | classification | 0.2445 / 41 |
| dota2 | classification | 0.4009 / 6 |
| dry-bean | classification | 0.0587 / 20 |
| elevators_216 | regression | 0.0000 / 2 |
| gas-turbine | regression | 12.8999 / 36 |
| house_16H_574 | regression | 972463653.5332 / 26 |
| houses_537 | regression | 2152864521.9838 / 27 |
| in-vehicle-coupon | classification | 0.2347 / 28 |
| iranian-churn | classification | 0.0386 / 43 |
| obesity | classification | 0.0287 / 50 |
| online-shoppers | classification | 0.1520 / 35 |
| ova-breast | classification | 0.0097 / 7 |
| parkinsons-telemonitoring | regression | 2.4019 / 37 |
| pol_201 | regression | 200.5527 / 7 |
| qsar-oral | classification | 0.0628 / 8 |
| raisin | classification | 0.1056 / 44 |
| scene_312 | classification | 0.0913 / 48 |
| seoul-bike | regression | 78620.9874 / 17 |
| socmob_541 | regression | 850.7267 / 39 |
| students-dropout | classification | 0.2147 / 50 |
| superconduct_43174 | regression | 96.5600 / 47 |
| support2 | classification | 0.2323 / 27 |
| tetouan-power | regression | 21231698.8630 / 27 |
| wine-reviews | regression | 6.4814 / 39 |

## KT-CASH 第二阶段行为

| 数据集 | ADJUST | VERIFY | JUMP | EXPLORE | 唯一配置 | LLM 成功/回退 | 无 ADJUST 轮数 |
|---|---|---|---|---|---|---|---|
| 2dplanes-cls | 1 | 1 | 19 | 19 | 50 | 10/0 | 8 |
| BachChoralHarmony_4552 | 1 | 2 | 19 | 18 | 50 | 10/0 | 7 |
| airfoil_self_noise_44957 | 1 | 0 | 21 | 18 | 50 | 10/0 | 9 |
| apartment-rent | 1 | 1 | 21 | 17 | 50 | 10/0 | 8 |
| appliances-energy | 2 | 0 | 25 | 13 | 50 | 10/0 | 8 |
| beijing-pm25 | 2 | 0 | 19 | 19 | 50 | 10/0 | 8 |
| concrete_compressive_strength_44959 | 4 | 1 | 18 | 17 | 50 | 10/0 | 6 |
| cpu_act_761 | 1 | 1 | 22 | 16 | 50 | 10/0 | 9 |
| default-of-credit-card-clients_42477 | 1 | 1 | 21 | 17 | 50 | 10/0 | 8 |
| delays_zurich_transport_42495 | 1 | 1 | 19 | 19 | 50 | 10/0 | 8 |
| delta_ailerons_803 | 1 | 1 | 20 | 18 | 50 | 10/0 | 8 |
| diabetic-retinopathy | 3 | 2 | 22 | 13 | 50 | 10/0 | 6 |
| dota2 | 4 | 0 | 24 | 12 | 50 | 10/0 | 6 |
| dry-bean | 5 | 0 | 18 | 17 | 50 | 10/0 | 6 |
| elevators_216 | 3 | 1 | 19 | 17 | 50 | 10/0 | 7 |
| gas-turbine | 2 | 0 | 23 | 15 | 50 | 10/0 | 8 |
| house_16H_574 | 2 | 0 | 22 | 16 | 50 | 10/0 | 8 |
| houses_537 | 5 | 0 | 17 | 18 | 50 | 10/0 | 6 |
| in-vehicle-coupon | 1 | 1 | 20 | 18 | 50 | 10/0 | 8 |
| iranian-churn | 0 | 3 | 20 | 17 | 50 | 10/0 | 7 |
| obesity | 3 | 2 | 18 | 17 | 50 | 10/0 | 5 |
| online-shoppers | 5 | 0 | 17 | 18 | 50 | 10/0 | 6 |
| ova-breast | 0 | 1 | 24 | 15 | 50 | 10/0 | 9 |
| parkinsons-telemonitoring | 1 | 2 | 18 | 19 | 50 | 10/0 | 7 |
| pol_201 | 0 | 1 | 22 | 17 | 50 | 10/0 | 9 |
| qsar-oral | 0 | 1 | 22 | 17 | 50 | 10/0 | 9 |
| raisin | 3 | 2 | 16 | 19 | 50 | 10/0 | 5 |
| scene_312 | 0 | 2 | 21 | 17 | 50 | 10/0 | 8 |
| seoul-bike | 5 | 0 | 16 | 19 | 50 | 10/0 | 6 |
| socmob_541 | 1 | 0 | 20 | 19 | 50 | 10/0 | 9 |
| students-dropout | 1 | 2 | 21 | 16 | 50 | 10/0 | 7 |
| superconduct_43174 | 0 | 1 | 22 | 17 | 50 | 10/0 | 9 |
| support2 | 2 | 0 | 22 | 16 | 50 | 10/0 | 8 |
| tetouan-power | 1 | 0 | 23 | 16 | 50 | 10/0 | 9 |
| wine-reviews | 3 | 0 | 19 | 18 | 50 | 10/0 | 8 |

## 问题清单

- 2dplanes-cls：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- BachChoralHarmony_4552：7 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- airfoil_self_noise_44957：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- apartment-rent：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- appliances-energy：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- beijing-pm25：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- concrete_compressive_strength_44959：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- cpu_act_761：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- default-of-credit-card-clients_42477：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- delays_zurich_transport_42495：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- delta_ailerons_803：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- diabetic-retinopathy：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- dota2：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- dry-bean：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- elevators_216：7 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- gas-turbine：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- house_16H_574：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- houses_537：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- in-vehicle-coupon：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- iranian-churn：7 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- iranian-churn：全程没有 ADJUST，规则层实际未参与搜索。
- obesity：5 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- online-shoppers：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- ova-breast：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- ova-breast：全程没有 ADJUST，规则层实际未参与搜索。
- parkinsons-telemonitoring：7 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- pol_201：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- pol_201：全程没有 ADJUST，规则层实际未参与搜索。
- qsar-oral：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- qsar-oral：全程没有 ADJUST，规则层实际未参与搜索。
- raisin：5 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- scene_312：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- scene_312：全程没有 ADJUST，规则层实际未参与搜索。
- seoul-bike：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- socmob_541：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- students-dropout：7 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- superconduct_43174：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- superconduct_43174：全程没有 ADJUST，规则层实际未参与搜索。
- support2：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- tetouan-power：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- wine-reviews：8 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
