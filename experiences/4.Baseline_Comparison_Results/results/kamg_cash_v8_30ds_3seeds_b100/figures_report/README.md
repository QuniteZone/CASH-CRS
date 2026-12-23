# KAMG-CASH-V8 报告图说明

生成脚本：`experiences/4.Baseline_Comparison_Results/make_v8_report_figures.py`

## 文件

| 文件 | 内容 |
| --- | --- |
| `fig_paper_style_avg_validation_rank.png` | **论文风格版**：单图平均验证名次（best-so-far，5 点平滑，图例按测试名次排序） |
| `fig_paper_style_avg_validation_performance.png` | **论文风格版**：best-so-far 验证性能，按数据集 min-max 归一化后合并 |
| `fig_paper_style_cd_nemenyi.png` | **论文风格版**：单图测试名次 Nemenyi CD（AC 省略） |
| `fig_avg_validation_rank_vs_budget_combined.png` | 30 数据集合并的平均验证名次随评估次数变化（AC 省略，因其只支持分类） |
| `fig_avg_validation_rank_vs_budget.png` | 分类 / 回归分开的平均验证名次曲线（分类含 AC） |
| `fig_avg_validation_performance_vs_budget.png` | 平均历史最优验证性能（分类 Accuracy / 回归 R²）随评估次数变化 |
| `fig_cd_nemenyi.png` | 最终测试名次的 Nemenyi CD 图（分类 k=7,N=14；回归 k=6,N=16） |
| `fig_final_rank_bars.png` | 最终平均测试名次条形图 |
| `fig_final_test_performance_bars.png` | 最终测试性能条形图（Accuracy / R²，误差条为跨数据集标准差） |
| `final_ranks.csv` | 图中使用的最终测试名次数据 |

## 口径

- **图 1/2（验证名次）**：每个数据集先对可用 seeds 取“历史最优验证损失”的均值，再在该数据集内对方法排名，最后跨数据集平均。验证损失越低越好，因此名次越低越好。V8 的前 50 次评估为 CASH-CRS 队列热启动（虚线）。**图例按最终测试名次排序，括号内是测试平均名次**；曲线本身是验证名次，二者口径不同。
- **图 5（验证性能）**：分类为历史最优验证 Accuracy，回归为历史最优验证 R²；R² 裁剪到 [-1,1] 仅为可读性，不代表原始极值。
- **图 6（测试性能）**：最终测试 Accuracy / R² 的跨数据集均值与标准差，按测试名次排序。
- **测试集只在最终配置上评估一次**，因此没有“逐迭代 test 曲线”；图 5 是验证性能，图 6 是最终测试性能，不能混读。
- **图 3/4（测试名次）**：使用最终测试指标（分类 Accuracy、回归 R²）的 3-seed 均值；按报告口径的 4 位小数显示值做并列处理。分类有 7 个方法，回归 6 个（AC 不支持回归）。
- **CD 图**：Nemenyi 临界差，α=0.05。分类 CD=2.41，回归 CD=1.89。CD 较大，说明当前 30 数据集下多数方法差异不显著；横向连线表示差异不超过 CD 的方法组。


- **论文风格版**：模仿 LB-MCTS Figure 3a/3b 的单面板、serif、图例置顶样式。rank/performance 曲线用 best-so-far 验证指标并做 5 点滑动平均；性能图按数据集 min-max 归一化。CD 图为 6 方法、N=30、CD=1.38。

## 数据完整性

- V8：87/90 成功；`raisin` 1 个 seed，`ova-breast` 2 个 seed。
- LB-MCTS：82/90 有效；分类 42/42 完整，回归 40/48。
- 五基线：个别单元格 2 seeds（见主报告）。
- AC 只支持分类，因此回归图不含 AC。

因此这些图是**阶段性图**；补跑 V8 的 3 个失败任务后应重新生成。

## 重新生成

```bash
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 \
  /home/qinguozhong/miniconda3/bin/python3 \
  experiences/4.Baseline_Comparison_Results/make_v8_report_figures.py
```
