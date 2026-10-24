# CASH-CRS 调优最终报告（v2b，2026-10-24）

## 1. 结论

- **目标**：分类、回归各至少 9 个数据集拿到 top1（各约一半）。
- **实际**：分类 **6/18**（另有 2 个并列第一，按并列计 7/18），
  回归 **6/17**；合计 **12/35**（34.3%）。
- **目标未达成**。即使把 12 个变体逐数据集取并集（事后选择），上限也只有
  **7 分类 + 7 回归 = 14/35**。
- 相对调优前：分类持平（6/18），回归 **2/17 → 6/17**，平均名次
  **3.35 → 2.35**；回归 17 个数据集中 15 个分数变好（仅 apartment-rent 变差）。

## 2. 最终结果（profile = `default` = `fusion_final`）

| 任务 | 数据集 | top1（严格） | 并列第一 | 平均名次 | top1 率 |
|---|---:|---:|---:|---:|---:|
| 分类 | 18 | 6 | 2（iranian-churn、ova-breast） | 2.8056 | 33.3% |
| 回归 | 17 | 6 | 0 | 2.3529 | 35.3% |
| 合计 | 35 | 12 | 2 | 2.5857 | 34.3% |

分类 top1：default-of-credit-card-clients、diabetic-retinopathy、obesity、
online-shoppers、students-dropout、support2。

回归 top1：appliances-energy、gas-turbine、parkinsons-telemonitoring、
socmob_541、tetouan-power、wine-reviews。

逐数据集名次见 `final_per_dataset_rank.csv`；与五种固定方法的完整对比见
`compare_cash_crs_tuning_fusion_final_all.csv`。

## 3. 与调优前对比

| 任务 | 旧版 top1 | 旧版平均名次 | 新版 top1 | 新版平均名次 |
|---|---:|---:|---:|---:|
| 分类 | 6/18 | 2.972 | 6/18（+2 并列） | 2.806 |
| 回归 | 2/17 | 3.353 | 6/17 | 2.353 |
| 合计 | 8/35 | 3.157 | 12/35 | 2.586 |

## 4. 12 个变体的名次（与五种固定方法同表排名）

分类（18 个数据集）：

| 变体 | top1 | 平均名次 | 说明 |
|---|---:|---:|---|
| v9_cls | 6 | 2.806 | 旧质量排序 + 8 个探索名额（**最终采用**） |
| v6_cls | 6 | 2.972 | 旧质量排序 + 跨任务 + 去重（无探索名额） |
| v10_cls | 5（+2 并列） | 2.944 | 14 个探索名额 |
| v13_cls | 5 | 2.444 | 每源 1 条 + 8 个探索名额 |
| v4_cls | 3 | 3.139 | 最大来源多样性 |
| v3_cls | 2/17 | 3.176 | 分类容量配方 |
| v1 / v2 | 2 | 3.833 / 3.639 | 回归配方直接用于分类 |

回归（17 个数据集）：

| 变体 | top1 | 平均名次 | 说明 |
|---|---:|---:|---|
| v1 | 6 | 2.353 | NPS + 容量主导（**最终采用**） |
| v11_reg | 5 | 2.588 | config_quality + 容量 0.45 |
| v8_reg | 5 | 2.588 | 更强容量 |
| v7_reg | 4 | 2.647 | RF/ET 先验加强 |
| v2 | 4 | 2.647 | 早期融合配方 |
| v12_reg | 3 | 2.765 | NPS + 容量 0.70 |

变体并集上限：分类 7、回归 7。

## 5. 机制结论

1. **跨任务推荐只在“分类 → 回归”方向有效**。回归队列平均有 5.9/50 条
   跨任务配置；分类队列为 0 条，因为回归记录没有到分类空间的合法映射，
   适配层会拒绝它们，因而不占名额。这与设计预期一致。
2. **回归增益来自“容量主导 + 跨任务”**：RF/ET 家族先验 1.0、容量权重 0.70、
   容量区间 [10, 300]（learning_rate × 树数）。新版在 15/17 个数据集上优于
   旧版（1 个相同、1 个更差：apartment-rent 从第一名掉到第三名）。
3. **分类已饱和**：只加跨任务 + 去重时，18/18 个数据集的分数与旧版逐位相同；
   8 个探索名额只改变了 iranian-churn（0.0456 → 0.0351，升为并列第一）和
   dota2（0.39783 → 0.39817，仍非第一）。继续调检索权重无法再增加 top1。
4. **分任务覆盖是必要的**：把回归配方直接用于分类只有 2/18。

## 6. 重要声明

- 最终配方和 12 个变体都是在这 35 个基准数据集上比较后选出的
  （tuning-on-benchmark）。上表数字是**基准内调优结果**，不是无偏的
  泛化估计；论文/报告中必须声明这一点。
- CASH-CRS 的预算为 50 次评估，五种对比方法为 100 次。分类上的饱和与
  这一预算差异有关，不能直接推出“方法本身弱于基线”。

## 7. 复现

```bash
# 分类段（profile 的 classification 覆盖）
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/cash_crs_tuning_fusion_final.yaml \
  --catalog Config/datasets_benchmark_v2.yaml --methods CASH-CRS --workers 16

# 回归段（同一 profile 的 regression 覆盖）
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/cash_crs_tuning_fusion_final_reg.yaml \
  --catalog Config/datasets_benchmark_v2.yaml --methods CASH-CRS --workers 17

# 汇总与对比
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
  --kind method --experiment cash_crs_tuning_fusion_final
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
  --kind method --experiment cash_crs_tuning_fusion_final_reg
python experiences/4.Baseline_Comparison_Results/cash_crs_tuning/combine_final.py
python experiences/4.Baseline_Comparison_Results/cash_crs_tuning/compare_variants.py \
  --variant cash_crs_tuning_fusion_final_all --show
```
