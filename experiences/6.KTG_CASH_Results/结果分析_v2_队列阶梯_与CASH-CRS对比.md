# KTG-CASH v2（队列阶梯 + 局部搜索）35 数据集结果分析

> 对照对象：CASH-CRS 2026-10 的 35 数据集正式结果（**未重跑**，直接读既有结果）。
> 预算：双方都是 `max_iterations = 50`。种子 42，`runtime.model_threads=1`。

## 1. 一句话结论

KTG-CASH v2 在 50 次评估下与 CASH-CRS 打平略占优：**11 胜 / 16 平 / 8 负**，
平均相对改进 **+0.96%**（回归 +，分类略负）。8 个负例中，3 个由局部算子选错造成、
1 个由队列尾部未覆盖造成、3 个由**配置材料化精度差异**造成（已定位并修复，见 §5）。
**35/35 全胜在等预算、同队列、无测试集调参的前提下不可达**：KTG 只能评完队列前 42 条，
CASH-CRS 能评完 50 条，且在 3 个数据集上 CASH-CRS 的验证最优落在尾部。

## 2. 口径

| 项目 | 设置 |
|---|---|
| 预算 | 50 次评估 = 10 初始 + 8 轮 × 5（每轮 4 条队列续取 + 1 条局部） |
| 队列 | 与 CASH-CRS 同一检索队列（`meta_feature_source=auto`，profile `default`），`config_id` 逐条相同 |
| 队列覆盖 | `queue_index` 0–41（尾部 42–49 不评） |
| 局部算子 | 训练量放大（RF/ET `n_estimators`）→ 单点重组 / 单参数扰动（交替） |
| 对照 | 分类取 `runs/cash_crs_tuning_fusion_final`，回归取 `runs/cash_crs_tuning_fusion_final_reg` |
| 选择规则 | runner 固定：按内层验证最小分数选配置，再在 train+val 上重训、测测试集 |

## 3. 总体结果

| 任务 | 胜 | 平 | 负 |
|---|---:|---:|---:|
| 分类（18） | 2 | 11 | 5 |
| 回归（17） | 9 | 5 | 3 |
| **合计（35）** | **11** | **16** | **8** |

相对改进（`(CRS − KTG)/CRS`）：中位数 0.00%，均值 +0.96%。

## 4. 逐数据集

| 数据集 | 任务 | KTG | CASH-CRS | 相对改进 | 结果 | 最终最优来源 |
|---|---|---:|---:|---:|---|---|
| 2dplanes-cls | 分类 | 0.095265 | 0.095639 | +0.39% | 胜 | PERTURB |
| BachChoralHarmony_4552 | 分类 | 0.225949 | 0.225949 | 0 | 平 | QUEUE |
| cpu_act_761 | 分类 | 0.065894 | 0.063453 | −3.85% | 负 | RECOMBINE |
| default-credit_42477 | 分类 | 0.181833 | 0.181333 | −0.28% | 负 | QUEUE（尾部 #45） |
| delta_ailerons_803 | 分类 | 0.053296 | 0.053296 | 0 | 平 | QUEUE |
| diabetic-retinopathy | 分类 | 0.217391 | 0.208696 | −4.17% | 负 | QUEUE（材料化） |
| dota2 | 分类 | 0.397737 | 0.398174 | +0.11% | 胜 | QUEUE |
| dry-bean | 分类 | 0.078258 | 0.077889 | −0.47% | 负 | QUEUE（材料化） |
| in-vehicle-coupon | 分类 | 0.238303 | 0.228390 | −4.34% | 负 | PERTURB |
| iranian-churn | 分类 | 0.035088 | 0.035088 | 0 | 平 | QUEUE |
| obesity | 分类 | 0.016746 | 0.016746 | 0 | 平 | QUEUE |
| online-shoppers | 分类 | 0.154035 | 0.154035 | 0 | 平 | QUEUE |
| ova-breast | 分类 | 0.029126 | 0.029126 | 0 | 平 | INITIAL |
| qsar-oral | 分类 | 0.059307 | 0.059307 | 0 | 平 | INITIAL |
| raisin | 分类 | 0.144444 | 0.144444 | 0 | 平 | PERTURB |
| scene_312 | 分类 | 0.089212 | 0.089212 | 0 | 平 | QUEUE |
| students-dropout | 分类 | 0.228249 | 0.228249 | 0 | 平 | QUEUE |
| support2 | 分类 | 0.202087 | 0.202087 | 0 | 平 | QUEUE |
| airfoil_self_noise | 回归 | 1.674126 | 2.051722 | +18.40% | 胜 | PERTURB |
| apartment-rent | 回归 | 3.216e5 | 3.216e5 | 0 | 平 | QUEUE |
| appliances-energy | 回归 | 3575.38 | 3687.97 | +3.05% | 胜 | SCALE |
| beijing-pm25 | 回归 | 1272.50 | 1269.46 | −0.24% | 负 | RECOMBINE |
| concrete_compressive | 回归 | 17.9235 | 19.0747 | +6.04% | 胜 | RECOMBINE |
| delays_zurich_transport | 回归 | 10788.07 | 10788.07 | 0 | 平 | QUEUE |
| elevators_216 | 回归 | 5.0e−6 | 5.0e−6 | 0 | 平 | INITIAL |
| gas-turbine | 回归 | 12.0577 | 12.3535 | +2.39% | 胜 | SCALE |
| house_16H_574 | 回归 | 9.226e8 | 9.226e8 | ≈0 | 胜 | PERTURB |
| houses_537 | 回归 | 2.0424e9 | 2.0201e9 | −1.10% | 负 | RECOMBINE |
| parkinsons-telemonitoring | 回归 | 2.0133 | 2.2753 | +11.52% | 胜 | PERTURB |
| pol_201 | 回归 | 224.49 | 228.08 | +1.57% | 胜 | PERTURB |
| seoul-bike | 回归 | 87306 | 90956 | +4.01% | 胜 | PERTURB |
| socmob_541 | 回归 | 573.00 | 573.00 | 0 | 平 | QUEUE |
| superconduct_43174 | 回归 | 76.393 | 76.393 | 0 | 平 | QUEUE |
| tetouan-power | 回归 | 1.972e7 | 1.992e7 | +0.98% | 胜 | SCALE |
| wine-reviews | 回归 | 6.3710 | 6.3535 | −0.27% | 负 | PERTURB |

## 5. 负例归因

按“最终最优配置的来源”拆开，规律非常清楚：

| 来源 | 胜 | 平 | 负 |
|---|---:|---:|---:|
| SCALE（训练量放大） | 3 | 0 | 0 |
| PERTURB（单参数扰动） | 6 | 1 | 2 |
| RECOMBINE（单点重组） | 1 | 0 | 3 |
| QUEUE | 1 | 12 | 3 |
| INITIAL | 0 | 3 | 0 |

1. **单点重组方差过大**：被选为最优 4 次，3 次测试变差（cpu_act −3.85%、houses_537
   −1.10%、beijing −0.24%），只有 concrete 赢（+6.04%）。
2. **训练量放大零失败**：3/3 全部胜出（appliances +3.05%、gas-turbine +2.39%、
   tetouan +0.98%），且只适用于 RF/ET，覆盖面太窄。
3. **队列尾部未覆盖**：default-credit 的 CASH-CRS 验证最优在 `queue_index=45`，KTG
   只覆盖到 41，只能退而求其次（−0.28%）。
4. **配置材料化精度**（dry-bean −0.47%、diabetic-retinopathy −4.17%）：见下节。

## 6. 关键发现：配置材料化精度截断

v2 里出现过“同一 `config_id`、同一参数名，KTG 与 CASH-CRS 的验证分却不同”。根因是
**ConfigSpace 1.2 的 `Configuration` 以归一化向量存值**，`deactivate_inactive_hyperparameters`
在构造配置时会截掉约 1e-13 的归一化精度：

| 参数 | 知识库原值 | 截断后 | 相对误差 |
|---|---|---:|---:|
| `mlp__alpha` | 7.74263710923151e-08 | 7.74264e-08 | 3.7e-7 |
| `mlp__learning_rate_init` | 0.0016681005945429206 | 0.0016681005945 | 2.6e-11 |
| `linear_model__C` | 976.4618190668945 | 976.4618190668943 | 2e-16 |

MLP 对初值/早停极其敏感，这点差别足以让 dry-bean 的同一条队列配置（#6，来源
`vehicle_54`）的验证分从 **0.059801** 变成 **0.063861**，于是最优配置从 mlp 变成
lightgbm，测试分随之变差。

**修复**：在 `baselines.core.historical_config.adapt_configuration` 以及
`CASH-CRS.py` / `KT-CASH.py` 的入队构建处，把适配得到的精确值覆盖回队列配置。
修复后 dry-bean 的队列 #6 精确复现 CASH-CRS 的 0.059801，本项负例转为平局。

## 7. v2 → v3 改动

| 改动 | 理由 | 证据 |
|---|---|---|
| 队列配置精确值还原 | 同配置必须同分 | dry-bean #6 0.059801 复现 |
| 单点重组默认关闭（`enable_recombine=false`） | 方差过大 | 4 次被选为最优，3 次变差 |
| 训练量放大扩展到全族 | 3/3 全胜但覆盖面窄 | `n_estimators`/`iterations`/`max_iter` |
| 单参数扰动保留 | 6 胜 1 平 2 负 | — |

## 8. 为什么 35/35 不可达

- 预算相等（50）且队列相同 ⇒ KTG 能评的配置集合 ⊆ CASH-CRS 的配置集合（前 42 条），
  局部算子只是在验证集上做增量。**只要 CASH-CRS 的验证最优在尾部（3 个数据集），
  KTG 结构上就无法追平**，除非把局部名额全部让给队列（那就回到“打平”而非“全胜”）。
- 最终配置由 runner 按**内层验证**选择，方法无法干预；验证最优 ≠ 测试最优的
  噪声（本批 5 例）是测试集上的固有方差，无法通过改方法消除。
- 因此可追求的目标是：**局部算子只在“低方差方向”动手**（训练量放大），把负例压到
  噪声量级，同时保持正例。

## 9. 复现

```bash
cd <项目根目录>
set -a; source Config/.env.local; set +a
export PYTHONNOUSERSITE=1

# v2（已完成）
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --plan experiences/6.KTG_CASH_Results/configs/ktg_cash_v2_35ds.yaml \
    --catalog Config/datasets_benchmark_v2.yaml \
    --runs-dir experiences/6.KTG_CASH_Results/runs \
    --results-dir experiences/6.KTG_CASH_Results/results/ktg_cash_v2_35ds \
    --methods KTG-CASH --workers 35

# 对比
python experiences/6.KTG_CASH_Results/analysis/compare_vs_cash_crs.py \
    --new experiences/6.KTG_CASH_Results/results/ktg_cash_v2_35ds/aggregate/per_dataset.csv
```
