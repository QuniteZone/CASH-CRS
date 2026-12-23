# LB-MCTS 30 数据集实验结果汇报

> 实验：`lb_mcts_30ds_3seeds_b100`
> 日期：2026-12-08
> 状态：**部分完成（82/90 有效）**。分类 42/42 完整；回归 40/48，缺 8 个组合。

---

## 1. 实验设置

| 项 | 设置 |
|---|---|
| 方法 | LB-MCTS（本项目 `Methods` 统一实现） |
| 数据集 | V7 主表同集：30 个（14 分类 / 16 回归） |
| 搜索空间 | 22 分类 / 18 回归算法 |
| 预算 | 100 次评估/数据集 |
| 种子 | 42 / 43 / 44 |
| 并发 | 30 个 run 同时启动（`--workers 30 --llm-workers 30`） |
| LLM | deepseek-flash，`max_tokens=16384` |
| 运行保护 | 收尾阶段对部分缺失 spec 使用 `max_trial_seconds`（900s/180s） |
| 总 run 数 | 90（期望），有效 82，缺失 8 |

---

## 2. 主结果

| 任务 | LB-MCTS 均值 | 有效 run / 期望 | 说明 |
|---|---|---|---|
| 分类（Accuracy） | **0.8801** | 42 / 42（14 数据集 × 3 seed） | 完整、可直接比较 |
| 回归（R²） | **0.7583** | 40 / 48（16 数据集，部分 seed 缺失） | 部分完成，均值基于 40 个 run |
| 总体等权 | **0.8151** | 82 / 90 | (14×0.8801 + 16×0.7583) / 30 |

### 与 V7 六方法（30 数据集）对比

| 方法 | 分类 Accuracy | 回归 R² | 总体等权 |
|---|---|---|---|
| KAMG-CASH | 0.8813 | 0.7629 | 0.8182 |
| **LB-MCTS** | **0.8801** | **0.7583** | **0.8151** |
| AMG | 0.8787 | 0.7618 | 0.8164 |
| LLM-CASH | 0.8794 | 0.7566 | 0.8139 |
| BO | 0.8789 | 0.7348 | 0.8020 |
| RS | 0.8789 | 0.7288 | 0.7988 |
| AC | 0.8683 | — | — |

- **分类**：LB-MCTS 0.8801，仅次于 KAMG-CASH 0.8813；高于 LLM-CASH、RS、BO、AMG、AC。
- **回归**：LB-MCTS 0.7583，次于 KAMG-CASH 0.7629、AMG 0.7618；高于 LLM-CASH、BO、RS。**注意回归只覆盖 40/48 个 run，结论弱于分类。**
- **总体**：LB-MCTS 0.8151，排第三（KAMG 0.8182、AMG 0.8164 之后），高于 LLM-CASH 0.8139、BO 0.8020、RS 0.7988。

---

## 3. 分类逐数据集（Accuracy，3 seeds 均值）

| 数据集 | Accuracy | n_seeds |
|---|---:|---:|
| obesity | 0.9713 | 3 |
| ova-breast | 0.9687 | 3 |
| iranian-churn | 0.9550 | 3 |
| delta_ailerons_803 | 0.9444 | 3 |
| cpu_act_761 | 0.9329 | 3 |
| dry-bean | 0.9286 | 3 |
| 2dplanes-cls | 0.9071 | 3 |
| scene_312 | 0.8949 | 3 |
| raisin | 0.8796 | 3 |
| online-shoppers | 0.8461 | 3 |
| default-of-credit-card-clients_42477 | 0.8155 | 3 |
| support2 | 0.7790 | 3 |
| in-vehicle-coupon | 0.7720 | 3 |
| diabetic-retinopathy | 0.7261 | 3 |

---

## 4. 回归逐数据集（R²，可用 seeds 均值）

| 数据集 | R² | n_seeds |
|---|---:|---:|
| parkinsons-telemonitoring | 0.9723 | 3 |
| airfoil_self_noise_44957 | 0.9593 | 3 |
| superconduct_43174 | 0.9320 | 2 |
| concrete_compressive_strength_44959 | 0.9256 | 3 |
| gas-turbine | 0.9047 | **1** |
| elevators_216 | 0.8846 | 3 |
| beijing-pm25 | 0.8822 | 2 |
| pol_201 | 0.8777 | 3 |
| houses_537 | 0.8549 | 3 |
| seoul-bike | 0.7941 | 3 |
| socmob_541 | 0.6836 | 3 |
| appliances-energy | 0.6235 | 2 |
| tetouan-power | 0.6096 | **1** |
| apartment-rent | 0.5999 | 2 |
| wine-reviews | 0.4199 | 3 |
| delays_zurich_transport_42495 | 0.2092 | 3 |

---

## 5. 缺失 / 失败组合（全部是回归）

| 数据集 | 缺失 seed | 原因 |
|---|---|---|
| apartment-rent | 43 | 长尾停止 |
| appliances-energy | 42 | 长尾停止 |
| beijing-pm25 | 43 | 长尾停止 |
| gas-turbine | 43, 44 | 长尾停止 |
| superconduct_43174 | 43 | `returncode -2`（停止批次时 SIGTERM，非模型失败） |
| tetouan-power | 43, 44 | 长尾停止 |

---

## 6. 口径与 caveat（写论文必须注明）

1. **覆盖率**：82/90（91.1%）。分类完整；回归 40/48，`tetouan-power`、`gas-turbine` 只有 1 个 seed，不能与 3-seed 完整方法严格等价。
2. **trial 上限**：收尾阶段对部分缺失 spec 使用 `max_trial_seconds`（先 900s、后 180s），超时 trial 记 `CRASHED`；早期 76 个完成 run 没有该上限。该保护会压低部分慢 MLP/RF 配置的结果，需在论文中声明。
3. **预算/空间**：100 次、22/18 算法、warmup=1；与论文的 8 算法/300 次/3 warmup 不同，这是“方法级适配基线”，不是论文数值复现。
4. **LLM**：deepseek-flash，`max_tokens=16384`；172 个 trial 出现空回复重试，未造成 run 失败。
5. **自动 summary 的回归平均 MSE 不可用**：不同数据集量纲不同，`summary.md` 的 1.22e8 没有解释意义；回归请看 R²。
6. **总耗时**：成功 run 的墙钟中位 24.9 分钟，均值 35.1，最大 153.8 分钟；30 并发。

---

## 7. 文件位置

| 内容 | 路径 |
|---|---|
| 本汇报 | `experiences/4.Baseline_Comparison_Results/results/lb_mcts_30ds_3seeds_b100/LB-MCTS_实验结果汇报.md` |
| 自动汇总 | `experiences/4.Baseline_Comparison_Results/results/lb_mcts_30ds_3seeds_b100/aggregate/summary.md` |
| 逐数据集 | `.../aggregate/per_dataset.csv` |
| 逐 run | `.../aggregate/per_run.csv` |
| 失败清单 | `.../aggregate/failures.csv` |
| 原始 run | `experiences/4.Baseline_Comparison_Results/runs/lb_mcts_30ds_3seeds_b100/LB-MCTS/<dataset>/seed_N/attempt_M/result/*.final.csv.gz` |
| 主日志 | `experiences/4.Baseline_Comparison_Results/logs/lb_mcts_30ds_b100_hc2.log` |
| 收尾日志 | `.../logs/lb_mcts_30ds_b100_retry.log`、`.../logs/lb_mcts_30ds_b100_retry2.log` |
