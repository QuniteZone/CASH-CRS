# KTG-CASH v5 设计说明

> 代码：`Methods/_shared/baselines/hpo/KTG-CASH.py`
> 默认配置：`Config/methods/ktg_cash.yaml`
> 全量实验计划：`experiences/6.KTG_CASH_Results/configs/v5/v5_full_34ds_b100.yaml`
> 分析脚本：`experiences/6.KTG_CASH_Results/analysis/v5_full/analyze.py`
> 测试：`Methods/_tests/test_ktg_v5.py`

v5 不是一次重写。它是在 **P7'@100**（当前回归最强配方）上只改三项，
目标是修复诊断出的两个结构性缺陷。

> **实验结论（2026-11-08）：v5 否决。** 30 个数据集的 A/B 显示分类平均名次
> 3.32 vs P7' 3.03、回归 2.39 vs 2.15，两项机制均未兑现收益，且覆盖会
> 改写 FREE 的允许族集合造成结构性退化（详见第 10 节）。
> ``Config/methods/ktg_cash.yaml`` 的默认值仍为 **P7'@100**；v5 只作为
> 可复现的消融臂保留。

## 1. 为什么是这三项

对 16 个回归数据集的族覆盖统计：

| 指标 | AMG（100 次） | P7'@100 |
| --- | --- | --- |
| 平均试到的族数 | 17.7 / 18 | 5.9 / 18 |
| 最大族评估占比 | 29% | 78% |
| 从未试到对手最优族的次数 | — | 3 / 16 |

三个例子（P7' 的实测审计）：

```
parkinsons-telemonitoring   xgboost 83, extra_trees 5, catboost 4, lightgbm 4, random_forest 4
concrete_compressive_...    xgboost 83, extra_trees 5, catboost 4, lightgbm 4, random_forest 4
beijing-pm25                xgboost 81, extra_trees 7, catboost 4, lightgbm 4, random_forest 4
```

这三个数据集上 AMG 的最优族都是 `hist_gradient_boosting`，而 P7' 的检索
队列里根本没有这个族——**不是 LLM 没提，是覆盖阶段从未把它排进候选**。

第二类缺陷在最终选择：`ova-breast` 上 v4.3@50 与 @100 的验证分完全相同
（0.009709），最终配置只是在并列里打破平局，测试 accuracy 却是 0.9709 vs
0.9676，名次 1.5 → 4.0。这是选择方差，不是搜索质量。

## 2. 与 P7'@100 的三处差异

| 参数 | P7'@100 | v5 | 作用 |
| --- | --- | --- | --- |
| `coverage_all_families` | false | **true** | 方案 1：全族覆盖 |
| `selection_rule` | argmin | **support** | 方案 2：选择去偏 |
| `coverage_evals` | 12 | **22** | 分类 22 族、回归 18 族，22 保证两种任务都能排满 |
| `n_free` | 67 | **58** | 覆盖多花 10 次，FREE 相应减少，FREE:确定性 ≈ 6:1 不变 |

其余参数（`n_initial=10`、`n_queue_per_round=4`、`n_perturb_per_round=1`、
`n_candidates_per_round=5`、`free_families=3`、`free_first=true`、
`exploit_families=1`、`enable_joint=true`、`joint_after_scale=true`、
`joint_order=DEPTH,REG,CAPACITY`、`free_temperature=0.8`、
`model=deepseek-flash`）与 P7'@100 完全相同。

## 3. 方案 1：全族覆盖

### 3.1 算法

`_build_coverage_plan()` → `_full_family_plan()`：

1. 先用 v4 的 `_build_coverage_order()` 得到队列内的族轮转顺序（不改动，
   旧口径与测试完全兼容）。
2. 计算**初始 10 条已经覆盖过的族**（`_select_initial` 只会从队列里选）。
3. 对任务全部可用族（`_configspace_families()`，分类 22 / 回归 18）分类：
   - 队列里有未评估配置 → 取该族**检索排名最高**的那条作为入口；
   - 队列里没有 → 用 `instantiate.family_default(family, cs)` 合成 ConfigSpace
     默认配置作为入口；
   - 已被初始 10 条覆盖 → 不占第一圈名额。
4. 第一圈（`head`）之后接队列原有的轮转尾部（`tail`），再按 `coverage_evals`
   截断。

关键性质：`head` 的长度上界是「任务族数 − 初始已覆盖族数」< 任务族数 ≤
`coverage_evals`，所以**每个族一定能拿到一个入口**，不会被截断。

### 3.2 合成族的排序

`_missing_family_order()`：按知识先验的证据广度（`family_prior` 里该族
`n_datasets` 的最大值）降序，同分按族名升序。证据越广的族越可能在本数据集
上可用；族名兜底保证同样输入下可复现。

### 3.3 与 AMG 的区别

AMG 用提示词强制轮换（"Choose a DIFFERENT model"），族枚举是**概率性**的；
v5 的覆盖是**确定性**的，且优先用检索队列里已有的配置，只在队列缺失时才
合成默认配置。合成配置只是「让 LLM 有机会看到这个族」，不占额外预算。

## 4. 方案 2：选择去偏

### 4.1 规则

`selection_hint()`：

```
tol = best + band × (median − best)          band = 0.02
候选 = 所有 cost ≤ tol 的试验
按族分组，取候选数最多的族（同分取族内最优 cost 更小者，再按族名）
```

- 全部并列时 `median == best` → `tol == best`，等价于「在并列配置里选支持度
  最高的族」，正是 `ova-breast` 那种情况的解药。
- 分类的 cost 是误差（0–1），`median − best` 很小 → 容差带极窄，行为接近
  argmin，只改变并列时的选择。
- 回归的 cost 是 MSE，容差带随量纲自动伸缩，避免绝对阈值。

### 4.2 为什么由 runner 执行

优化器只收到主指标（`TrialValue.cost`），看不到 runner 用于打破平局的
`log_loss` / `mae`。所以 v5 不让优化器直接指定配置，而是只输出**族约束**；
runner 在族内继续用原有的 `(loss, secondary)` 口径挑点：

```python
# Methods/_shared/baselines/evaluation/runner.py
selection_hint = optimizer.selection_hint()          # 有则用，无则 None
candidates = [c for c in successful if c[0].get("__choice__") == hint["family"]]
best_config, best_value = min(candidates, key=_selection_key)
```

其它方法没有 `selection_hint` 属性，`getattr(..., None)` 返回 None，行为与
改动前逐位相同。hint 会写进 `*.recommendation.json` 的 `selection_hint`
字段，便于事后审计。

## 5. 预算形状（预算 100）

```
10 初始 + ≤22 覆盖 + ≥68 深挖（58 FREE + 10 确定性）
```

与前代对照：

| 臂 | 初始 | 覆盖 | 深挖 | FREE |
| --- | --- | --- | --- | --- |
| v4.3@50 | 10 | 32（队列） | 8 | 0 |
| v4.3@100 | 10 | 40（队列） | 50 | 0 |
| P7'@100 | 10 | 12 | 78 | 67 |
| **v5** | **10** | **22** | **68** | **58** |

## 6. 审计字段

`*.recommendation.json → diagnostics.second_stage`：

| 字段 | 含义 |
| --- | --- |
| `coverage_plan.families` | 覆盖计划里每个槽位对应的族 |
| `coverage_plan.synthesized` | 哪些族是合成的（不在检索队列里） |
| `coverage_plan.all_families` | 是否开启全族覆盖 |
| `coverage_plan.n_task_families` | 任务可用族总数 |
| `progress.coverage_plan` | 计划总槽数 |
| `progress.coverage_synthesized` | 已排的合成族槽数 |
| `family_attempts` | 每族实际评估次数 |
| `free_status` / `free_log` | FREE 提议的接受率与每次改动参数数 |
| `selection_hint`（顶层） | 本次的去偏结果、容差带、支持度分布 |

## 7. 复现

```bash
set -a; source Config/.env.local; set +a
python3 experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --plan experiences/6.KTG_CASH_Results/configs/v5/v5_full_34ds_b100.yaml \
    --catalog Config/datasets_benchmark_v2.yaml \
    --runs-dir experiences/6.KTG_CASH_Results/runs \
    --results-dir experiences/6.KTG_CASH_Results/results/ktg_v5_full_b100 \
    --methods KTG-CASH --workers 16 --llm-workers 16 \
    --include-llm --confirm-llm-cost

PYTHONPATH=Methods/_shared /home/qinguozhong/miniconda3/bin/python3 \
    experiences/6.KTG_CASH_Results/analysis/v5_full/analyze.py
```

退回 P7'@100 只需要关掉两项并恢复覆盖名额：

```bash
--set second_stage.coverage_all_families=false \
--set second_stage.selection_rule=argmin \
--set second_stage.coverage_evals=12 \
--set second_stage.n_free=67
```

## 8. 验收不变量

1. `coverage_plan.families` 的集合 == 全部任务可用族。
2. 跑满覆盖预算后，`family_attempts` 的键集合 == 全部任务可用族。
3. `coverage_all_families=false` 时 `_coverage_plan` 与原 `_coverage_order`
   逐项一致（旧行为不变）。
4. `selection_rule=argmin` 时 `selection_hint` 返回 None。
5. 其它 5 种基线方法的最终选择逻辑不变（runner 只在存在 hint 时收窄候选）。

以上 1–5 全部由 `Methods/_tests/test_ktg_v5.py` 覆盖；改动前已有的 101 个
KTG/KT-CASH 测试全部通过。

## 9. 已知未决

- `coverage_evals=22` 是按分类族数定的；回归只需 18，多出的 4 条会落回
  队列轮转的尾部（检索排名第 2 条的族）。这是有意的折中——YAML 无法按任务
  切换预算，而尾部仍是检索证据。
- `selection_band=0.02` 未做敏感性扫描。若 v5 在回归上明显变差，第一个要
  怀疑的就是它（放宽到 0.05 / 收紧到 0.005）。
- 方案 2 只影响「选谁」，不改变搜索轨迹；它不会凭空造出更好的验证分。

## 10. 实验结果（2026-11-08，30/34 提前终止）

**结论：v5 否决，默认配置已回退到 P7'@100。**

实验：34 数据集计划，跑到 30 个（分类 17、回归 13）后按用户要求终止；
剩余 4 个（`gas-turbine`、`tetouan-power`、`superconduct_43174`、
`ova-breast`）未完成。逐数据集结果见
`experiences/6.KTG_CASH_Results/analysis/v5_full/partial_30ds.csv`。

### 10.1 对五种基线的名次（六方参排，回归无 AC）

| 任务 | v5 平均名次 | AMG | LLM-CASH | P7' 平均名次 |
| --- | --- | --- | --- | --- |
| 分类 (17) | 3.32 | **3.03** | 3.15 | **3.03** |
| 回归 (13) | 2.39 | **1.77** | 2.69 | **2.15** |

- 分类：第 1 名 0 个，前 2 名 6 个，严格击败最强基线 0/17。
- 回归：第 1 名 4 个（airfoil、appliances-energy、parkinsons、wine-reviews），
  前 2 名 7 个，严格击败最强基线 4/13。
- 剩余 4 个即使全部第 1，「平均名次 < 2」也已不可能达成（分类最好 3.19、
  回归最好 2.19）。

### 10.2 相对 P7'@100

| 任务 | 平均 Δ | 胜/平/负 |
| --- | --- | --- |
| 分类 | −0.00027 | 6 / 1 / 10 |
| 回归 | −0.0032 | 3 / 0 / 10 |

两项机制都没有兑现预期：全族覆盖挤占深挖名额，选择去偏在容差带内频繁
退化为 argmin（`n_in_band=1`），并未改善并列抖动。

### 10.3 用验证分区分「机制收益」与「划分噪声」

测试 Δ 与「v5 最佳验证分 − P7' 最佳验证分」对照（分类为误差、回归为 MSE，
越小越好）：

| 数据集 | 测试 Δ | 验证 Δ | 判断 |
| --- | --- | --- | --- |
| support2 | +0.0071 | −0.0038 | 搜索真的更好（eigh→lightgbm） |
| scene_312 | +0.0062 | −0.0042 | 搜索真的更好（catboost→hgb） |
| raisin | +0.0167 | −0.0111 | 搜索真的更好（族同为 mlp） |
| dry-bean | +0.0037 | −0.0019 | 搜索真的更好（catboost→lightgbm） |
| concrete | +0.0103 | **+0.492（更差）** | 测试噪声 |
| delta_ailerons | +0.0049 | +0.0014（更差） | 测试噪声 |
| iranian-churn | −0.0070 | **+0.0070（更差）** | 搜索真的退化 |
| students-dropout | −0.0067 | −0.0057（更好） | 测试噪声 |
| obesity | −0.0072 | −0.0024（更好） | 测试噪声 |

真实的正向集中在 `support2`、`scene_312`、`raisin`、`dry-bean`——
全部伴随验证分改善且发生族切换；其余多为划分噪声。

### 10.4 根因：覆盖会改写 FREE 的允许族集合

`delays_zurich`（−0.0215，验证 MSE 12218.7 vs 11900.8，差 2.7%）：

| | v5 | P7' |
| --- | --- | --- |
| 最佳族 | catboost ×68 | **lightgbm ×79** |
| FREE 允许族 | `{catboost, hist_gradient_boosting, xgboost}` ×50 | 含 lightgbm |
| `hist_gradient_boosting` | 3 次 | 0 次 |

`free_families=3` 的允许集取自「当前验证分最好的 3 个族」。v5 先跑 22 条
覆盖，早期最好的是 catboost / hgb / xgboost，于是 58 次 FREE 全部被锁在
这三个族里，**真正的最优族 lightgbm 一次也没能进入提议**。这是方案 1 的
结构性副作用，而非随机波动。

### 10.5 「P7' 漏掉 hgb」假设被证伪

三个靶点补入 `hist_gradient_boosting` 后的结果：

| 靶点 | hgb 评估次数 | 测试 Δ | 判断 |
| --- | --- | --- | --- |
| concrete | 1 | +0.0103 | 测试噪声（验证更差） |
| delays_zurich | 3 | −0.0215 | 允许集锁死 lightgbm |
| beijing-pm25 | 1 | −0.0021 | 覆盖成本，无收益 |
| parkinsons | 1 | −0.0004 | 打平，仍是全场第 1 |

没有任何靶点因补入 hgb 而翻盘。**P7' 的族覆盖窄，但不是它落后 AMG 的
主因**——这条诊断假设不成立。

### 10.6 后续方向（未验证）

1. 若再试全族覆盖，必须先解耦「覆盖」与「FREE 允许集」：允许集改为
   覆盖 + 队列候选族按证据取前 3~5，而不是按当前最好配置。
2. 分类与回归可能需要不同覆盖预算，但 YAML 目前不支持按任务切换。
3. 选择去偏只在「验证分高度并列」的数据集上有意义，应当由并列程度
   触发，而不是全程开启。
