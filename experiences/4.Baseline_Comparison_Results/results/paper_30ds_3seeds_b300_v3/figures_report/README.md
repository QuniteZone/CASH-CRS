# 论文标准全量运行报告图说明（paper_30ds_3seeds_b300_v3）

数据：30 数据集（14 分类 / 16 回归）× 3 seeds（42/43/44）× 300 次评估；七方法：
RS / BO / AC / AMG / LLM-CASH / LB-MCTS / CASH-CRS-KAMG-V9（AC 仅分类）。
生成脚本：`experiences/4.Baseline_Comparison_Results/make_paper_report_figures.py`
（表格脚本：`make_paper_300_tables.py`；结果表在 `../tables/`）。

## 文件

| 文件 | 内容 |
| --- | --- |
| `fig_paper_style_avg_validation_rank.png` | **论文风格版**：单图平均验证名次（best-so-far 验证 loss，5 点平滑；AC 省略；图例按测试名次排序，括号内为 worst-rank 总体测试名次） |
| `fig_paper_style_avg_validation_performance.png` | **论文风格版**：best-so-far 验证性能，按数据集 min-max 归一化后合并（回归 R² 裁剪 [-1,1]） |
| `fig_paper_style_cd_nemenyi.png` | **论文风格版**：单图测试名次 Nemenyi CD（AC 省略） |
| `fig_avg_validation_rank_vs_budget.png` | 分类 / 回归分开的平均验证名次随评估次数变化（分类含 AC） |
| `fig_avg_validation_rank_vs_budget_combined.png` | 30 数据集合并的平均验证名次曲线（AC 省略） |
| `fig_avg_validation_performance_vs_budget.png` | 平均历史最优验证性能（分类 Accuracy / 回归 R²）随评估次数变化 |
| `fig_cd_nemenyi.png` | 最终测试名次 Nemenyi CD 图（分类 k=7,N=14；回归 k=6,N=16） |
| `fig_final_rank_bars.png` | 最终平均测试名次条形图（worst-rank 论文标准口径） |
| `fig_final_test_performance_bars.png` | 最终测试性能条形图（Accuracy / R²，误差条为跨数据集标准差；标签注明 worst-rank 名次与可用数据集数 n） |
| `fig_anytime_by_dataset_classification.png` | 14 个分类数据集逐数据集 best-so-far 验证 Accuracy 随 300 次评估变化的小多图 |
| `fig_anytime_by_dataset_regression.png` | 16 个回归数据集逐数据集 best-so-far 验证 R²（裁剪 [-1,1]）随 300 次评估变化的小多图 |
| `final_ranks.csv` | 图中使用的最终测试名次（worst-rank 主口径 + success-only 敏感性列） |

规则聚合脚本 `aggregate_results.py` 另外生成了 4 张图，位于 `../aggregate/figures/`：
`mean_score_classification.png`、`rank_box_classification.png`、`mean_score_regression.png`、`rank_box_regression.png`。

## 口径

- **验证曲线（图 1/2/3/4/5 与逐数据集图）**：对每个成功 run，读取 `result/*.csv.gz` 历史（300 行），计算历史最优（best-so-far）验证 loss（分类 1-accuracy、回归 MSE；越低越好）与验证 Accuracy / R²；同一数据集先对可用 seeds 取平均，再在该数据集内对方法排名；跨数据集平均得到平均验证名次。x 轴为已评估配置数 1–300，虚线为 CASH-CRS-KAMG-V9 的 50 条 CASH-CRS 队列热启动分界。
- **测试性能/名次**：测试集只在最终配置上评估一次，因此没有逐迭代 test 曲线；图 6/7/8/9 的测试口径为最终 final.csv.gz。
- **最终测试名次（主口径）**：来自 `paper_worst_rank/paper_report.md`（`paper_aggregate.py --policy worst_rank`）：要求每个 (dataset, method) 的 3 seeds 全部成功才计入该数据集的名次；缺失/失败/超时格按该数据集最差名次处理。分类 k=7, N=14, Nemenyi CD=2.41；回归 k=6, N=16, CD=1.89。总体名次按分类 14 与回归 16 加权。
- **最终测试性能条（图 9）**：使用 `aggregate/per_dataset.csv` 的 success-only 数据集均值（可用 seed 平均，括号里 n 为该方法的可用数据集数）与跨数据集标准差；排序按 worst-rank 名次。因缺失覆盖不同（见下），V9 与部分方法不可仅凭条形高度直接比较。
- **final_ranks.csv** 同时给出 `mean_rank`（worst-rank 主口径）、`n_datasets`（3 seeds 完整的数据集数）、`missing_cells` 与 `mean_rank_success_only`/`n_datasets_success_only`（规则聚合的 success-only 名次，作敏感性参考）。

## 数据完整性（重要）

| 方法 | success | timeout | failed | 说明 |
|---|---:|---:|---:|---|
| RS | 88 | 2 | 0 | 回归 `apartment-rent` 42/44 超时 |
| BO | 90 | 0 | 0 | 完整 |
| AC | 42 | 0 | 0 | 仅分类（14×3），回归不适用 |
| AMG | 85 | 5 | 0 | `apartment-rent`42/43、`tetouan-power`42/43、`gas-turbine`43 超时 |
| LLM-CASH | 90 | 0 | 0 | 完整 |
| LB-MCTS | 84 | 6 | 0 | `apartment-rent`44、`wine-reviews`42、`tetouan-power`42/44、`beijing-pm25`43/44 超时 |
| CASH-CRS-KAMG-V9 | 17 | 0 | 73 | **73/73 failed 均为 `KAMG-CASH LLM call failed in round N: LLM returned empty content (max_tokens may have been exhausted by reasoning)`**；仅 17 runs 成功（12 个数据集；3-seed 齐全只有 `elevators_216` 1 个） |

- **带 `*` 的 CASH-CRS-KAMG-V9 曲线/性能只在它成功的数据集上计算**（分类 4 个数据集：default-of-credit-card-clients_42477、delta_ailerons_803、dry-bean、online-shoppers；回归 8 个数据集：elevators_216、beijing-pm25、pol_201、seoul-bike、parkinsons-telemonitoring、airfoil_self_noise_44957、apartment-rent、delays_zurich_transport_42495）。它与其余方法不是同一数据子集，**不可直接比较**；论文主表/主图以 worst-rank 呈现其 7.00（分类）/5.69（回归）垫底名次，或在修复空响应后重跑。
- 验证名次曲线已按“该方法有数据的数据集数”归一（不是除以全体数据集数），因此 V9 不会因缺失数据集被错算为第 1 名。
- 缺失/不完整的逐格明细见 `../tables/missing_or_incomplete_cells.csv`；论文标准 strict 门禁返回 RC=2（expected 582 cells / observed 496 / missing 86 = 73 V9 failed + 11 本轮 timeout + 2 RS 基线 timeout）。

## 重新生成

```bash
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
  experiences/4.Baseline_Comparison_Results/make_paper_report_figures.py
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
  experiences/4.Baseline_Comparison_Results/make_paper_300_tables.py
```
