# 单配置权重系数文件

本目录由 [`decompose_weight_configs.py`](../../../experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py)
自动生成：把包含多个模型结果/多个配置的原始 JSON 拆成“一个文件一个配置”，
供 CASH-CRS 的 `weighted_linear_diff` 相似度逐项测试。

## 生成

```bash
cd <项目根目录>
python experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py \
    --include-18th --force
```

脚本不会修改原始系数，只做三件事：

1. 顶层 `model_weight_coeff*` 中每个配置各写一个 `<name>.json`；
2. 去掉系数名的 `diff_` 前缀（运行时基名 = 去掉前缀后的特征名）；
3. 把 `view_stacking` 展平为 `linear_weighted_sum`，把 `same_as` 引用解析为
   实际系数。

`index.yaml` 记录每个配置的来源文件、SHA-256、`r`、intercept、系数数量、
非零数量、取值范围，以及原始类型。`path` 字段使用相对项目根目录的路径。

## 配置一览

| 配置 | r | intercept | 非零/总数 | 系数范围 | 来源 |
|---|---:|---:|---:|---|---|
| `first_OLS_All_Features` | 0.4773 | -0.122808 | 161/168 | [-7.4094, 8.2230] | `model_weight_coeff.first_OLS_All_Features.json` |
| `black_box_optimized_real_eval_2` | 0.0120 | 0.031492 | 168/168 | [-4.5731, 8.3012] | `model_weight_coeff.json` |
| `first_Ridge_1` | -0.0600 | 0.031492 | 161/168 | [-5.2316, 6.0188] | `model_weight_coeff.json` |
| `first_Stacking_Feature` | -0.2125 | 0.046253 | 160/168 | [-0.4176, 0.3256] | `model_weight_coeff.json` |
| `black_box_optimized_real_eval` | 0.1500 | 0.031492 | 168/168 | [-6.6992, 7.1194] | `model_weight_coeff.json` |
| `first_OLS_All_Features_18th` | 0.4773 | -0.068434 | 161/168 | [-49.9524, 53.1270] | 第18次 `权重组合_模型系数.json` |
| `first_Ridge_1_18th` | 0.4783 | -0.068538 | 161/168 | [-9.1747, 8.1183] | 同上 |
| `first_Ridge_150_18th` | 0.4766 | -0.068092 | 150/168 | [-2.5224, 2.1683] | 同上 |
| `first_Ridge_Pair_18th` | 0.4031 | -0.068538 | 161/168 | [-9.1747, 8.1183] | 同上，`same_as first_Ridge_1_18th` |
| `first_Ridge_Struct_38_18th` | 0.3216 | -0.069775 | 38/168 | [-0.6118, 0.6032] | 同上 |
| `first_Stacking_Feature_18th` | 0.4117 | -0.071446 | 160/160 | [-1.6626, 0.9876] | 同上，四视图展平 |

## 版本说明

- `model_weight_coeff.first_OLS_All_Features.json` 头部 `r=0.477291` 来自
  第 18 次实验，但 `intercept` 与系数范围对应的是第 20 次拟合。真正第 18 次
  的 OLS 系数单独保存为 `first_OLS_All_Features_18th`；两者都在上表中。
- 历史好结果（`AvgRealPerf@5≈0.6127`）使用的是 `multi_view` 相似度，而不是
  这些线性差分系数。复现该结果请看
  [`experiences/4.Baseline_Comparison_Results/configs/cash_crs_similarity_candidates.yaml`](../../../experiences/4.Baseline_Comparison_Results/configs/cash_crs_similarity_candidates.yaml)
  中的 `multi_view_*` 对照组。
- 缺失特征在运行时按旧版语义以 `0.0` 计算；`task_type`（0.5=分类，
  0.0=回归）不在 KB 索引中，由归一化元特征缓存补齐。

## 使用

在 CASH-CRS 计划中引用：

```yaml
retrieval:
  similarity_mode: weighted_linear_diff
  similarity_coeff_path: Config/assets/weight_configs/first_Ridge_1_18th.json
```

也可以直接传给统一 CLI：

```bash
python Methods/CASH-CRS/run.py \
  --set retrieval.similarity_mode=weighted_linear_diff \
  --set retrieval.similarity_coeff_path=Config/assets/weight_configs/first_Ridge_1_18th.json
```

## 符号约定问题与 `_pipeline_pos` 文件（2026-10-20）

`weighted_linear_diff` 的实现是

```
composite = intercept + Σ coef·|kb − target|
s_sim     = -composite          # 降序排序，s_sim 越大越靠前
```

**第 18 次实验产出的系数被存成了 `composite` 与 `score_gain` 正相关的方向**
（`控制脚本 3.权重组合分析_v2.py` 先对 `-score_gain` 建模，落盘时又整体取反）。
因此把这些文件直接交给 `weighted_linear_diff`，会让“最不相似/最差迁移”的源
数据集排在最前面。

在第 18 次 `phase3_with_meta_features.csv`（97 个目标 × 1699 个 target-source 对）
上按 pipeline 实际使用的 `s_sim = -composite` 计算目标内 Spearman：

| 文件 | pipeline 实际方向 r |
|---|---:|
| `first_Ridge_150_18th` | **-0.3066** |
| `first_Ridge_1_18th` | **-0.3041** |
| `first_OLS_All_Features_18th` | **-0.3009** |
| `first_Stacking_Feature_18th` | -0.2104 |
| `first_Ridge_Struct_38_18th` | -0.1261 |
| `first_Ridge_1`（实验中最优 CASH-CRS 候选） | +0.0358 |
| `first_OLS_All_Features` | +0.0146 |
| `black_box_optimized_real_eval` | -0.0507 |

修正方式是不改代码、只把系数整体取反，生成 `*_18th_pipeline_pos.json`：

| 新文件 | pipeline 方向 r | 说明 |
|---|---:|---|
| `first_Ridge_150_18th_pipeline_pos` | +0.3066 | 150 个非零系数 |
| `first_Ridge_1_18th_pipeline_pos` | +0.3041 | |
| `first_OLS_All_Features_18th_pipeline_pos` | +0.3009 | |
| `first_Stacking_Feature_18th_pipeline_pos` | +0.2104 | 四视图展平 |
| `first_Ridge_Struct_38_18th_pipeline_pos` | +0.1261 | 仅结构视图 |

另外新增 `rank_ridge_18th_a001.json`：以每个目标内部的 `score_gain` 正态秩分位
为训练目标、leave-one-target-out 验证的 Ridge（α=0.01）。LOOCV 目标内
Spearman **+0.322**（全量拟合 +0.479 为乐观值），top-1 检索增益 -0.0380
（随机 -0.0762，oracle +0.0076）。系数同样已按 pipeline 的 `-composite`
约定存储，可直接使用。

复现与生成脚本：
`experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/8.元特征情况分析/新权重优化_20261020/`。
