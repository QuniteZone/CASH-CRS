# KT-CASH pilot（RS / CASH-CRS / KT-CASH）

预算 50、种子 42；指标列是**测试集**原始指标，`best_trial` 是验证集上首次达到最优的 trial 序号。

| 数据集 | 任务 | RS 指标 / best_trial | CASH-CRS 指标 / best_trial | KT-CASH 指标 / best_trial |
|---|---|---|---|---|
| concrete_compressive_strength_44959 | regression | 34.1908 / 26 | 21.7986 / 16 | 21.7986 / 11 |
| energy_efficiency_44960 | regression | 0.2433 / 28 | 0.1561 / 23 | 0.1519 / 24 |
| ionosphere_59 | classification | 0.0571 / 26 | 0.0429 / 5 | 0.0429 / 5 |
| thoracic-surgery_1506 | classification | 0.1489 / 1 | 0.1489 / 2 | 0.1489 / 2 |
| wholesale-customers_1511 | classification | 0.0568 / 11 | 0.0568 / 9 | 0.0568 / 9 |

## KT-CASH 第二阶段行为

| 数据集 | ADJUST | VERIFY | JUMP | EXPLORE | 唯一配置 | LLM 成功/回退 | 无 ADJUST 轮数 |
|---|---|---|---|---|---|---|---|
| concrete_compressive_strength_44959 | 4 | 1 | 18 | 17 | 50 | 10/0 | 6 |
| energy_efficiency_44960 | 2 | 1 | 20 | 17 | 50 | 10/0 | 7 |
| ionosphere_59 | 2 | 2 | 20 | 16 | 50 | 10/0 | 6 |
| thoracic-surgery_1506 | 2 | 0 | 23 | 15 | 50 | 10/0 | 9 |
| wholesale-customers_1511 | 1 | 0 | 23 | 16 | 50 | 10/0 | 9 |

## 问题清单

- concrete_compressive_strength_44959：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- energy_efficiency_44960：7 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- ionosphere_59：6 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- thoracic-surgery_1506：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
- wholesale-customers_1511：9 轮没有任何 ADJUST/VERIFY 候选，规则表在该族上无可用规则。
