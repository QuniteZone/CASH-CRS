# KT-CASH（方案 B）先导实验：RS / CASH-CRS / KT-CASH

**一句话结论**：KT-CASH 在 5 个数据集上都没有输给 CASH-CRS——1 个测试集
指标严格提升（`energy_efficiency_44960`）、1 个指标持平但更早达到最优
（`concrete_compressive_strength_44959`，11 vs 16 次）、其余 3 个持平；
但**规则层实际参与度只有 5%–12%**，第二阶段绝大多数预算花在
JUMP/EXPLORE 上。方法链路已经跑通，规则表覆盖不足是下一步的主要瓶颈。

## 设置

| 项目 | 取值 |
|---|---|
| 数据集 | 分类：`ionosphere_59`、`wholesale-customers_1511`、`thoracic-surgery_1506`；回归：`energy_efficiency_44960`、`concrete_compressive_strength_44959` |
| 目录 | `Config/datasets_benchmark.yaml`（v1 基准集） |
| 预算 | 三者统一 `max_iterations = 50` |
| KT-CASH 预算切分 | 10 条检索初始 + 10 轮 × 4 条（2 规则 + 1 跳转 + 1 探索） |
| 检索配方 | `Config/cash_crs/profiles/default.yaml`（multi_view / top_k_sim=50 / top_k_config=50 / n_push=2） |
| 规则表 | `DATA/Knowledge/kt_cash/v1/rule_table.holdout.json`（652 条 / 23 族） |
| 种子 | 42（单种子） |
| LLM | DeepSeek `deepseek-flash`，temperature 0.2，max_tokens 4096，`require_llm=true` |

复现命令见 `experiences/5.KT_CASH_Results/configs/kt_cash_pilot.yaml` 顶部注释；
结果目录 `runs/kt_cash_pilot/`，聚合目录 `results/kt_cash_pilot/aggregate/`。

## 结果

指标为**测试集**原始指标（分类 accuracy 越高越好，回归 mse 越低越好）；
`best_trial` 是验证集上首次达到最优的 trial 序号（越小越早）。

| 数据集 | 任务 | RS | CASH-CRS | KT-CASH |
|---|---|---|---|---|
| concrete_compressive_strength_44959 | 回归 | 34.1908 / 26 | 21.7986 / 16 | 21.7986 / **11** |
| energy_efficiency_44960 | 回归 | 0.2433 / 28 | 0.1561 / 23 | **0.1519** / 24 |
| ionosphere_59 | 分类 | 0.0571 / 26 | 0.0429 / 5 | 0.0429 / 5 |
| thoracic-surgery_1506 | 分类 | 0.1489 / 1 | 0.1489 / 2 | 0.1489 / 2 |
| wholesale-customers_1511 | 分类 | 0.0568 / 11 | 0.0568 / 9 | 0.0568 / 9 |

整体平均名次（分类 + 回归合并）：KT-CASH 1.38、CASH-CRS 2.29、RS 2.33。
5 个数据集 × 1 个种子，**不足以支撑统计结论**，只用于验证实现与定位问题。

## 第二阶段实际行为

| 数据集 | ADJUST | VERIFY | JUMP | EXPLORE | 唯一配置 | LLM 成功/回退 | 无规则动作轮数 |
|---|---|---|---|---|---|---|---|
| concrete_compressive_strength_44959 | 4 | 1 | 18 | 17 | 50/50 | 10/0 | 6 |
| energy_efficiency_44960 | 2 | 1 | 20 | 17 | 50/50 | 10/0 | 7 |
| ionosphere_59 | 2 | 2 | 20 | 16 | 50/50 | 10/0 | 6 |
| thoracic-surgery_1506 | 2 | 0 | 23 | 15 | 50/50 | 10/0 | 9 |
| wholesale-customers_1511 | 1 | 0 | 23 | 16 | 50/50 | 10/0 | 9 |

- 预算全部跑满 50 次，50 条配置互不重复（`n_unique_configs = 50`）。
- LLM 10 轮全部返回可解析 JSON（`llm_failures = 0`），无贪心回退。
- 规则动作只占第二阶段 40 个名额的 5%–12.5%；JUMP 占 45%–58%。

## 问题清单

### 已修复（本轮 pilot 暴露）

1. **`Configuration.__contains__` 无限递归**：`policy.perturb_config` 判断
   条件超参数是否存在时触发 `RecursionError`，5/5 个 KT-CASH 运行全部
   在第二轮崩溃。改为 `hp.name in proposal.keys()`，并加回归测试
   `test_perturb_membership_does_not_recurse`。
2. **LLM 调用卡在 SYN-SENT**：服务端某个 IP 吞掉 TCP 握手，300 秒读超时
   覆盖不到连接阶段，单次运行从 ~1.5 分钟膨胀到 5.5 分钟。`llm_client`
   增加 15 秒 connect timeout（`httpx2.Timeout`），修复后同样配置只需
   1.6–1.8 分钟。
3. **`max_tokens=1600` 截断推理回复**：`deepseek-flash` 先输出
   `reasoning_content`，偶发思考占满配额、正文没有 JSON，`require_llm=true`
   时整个运行失败。默认值提高到 4096；解析失败时把原始回复（截断）写进
   轮次审计，便于排查。

### 待改进（影响方法效果，不是 bug）

4. **规则层覆盖不足是首要矛盾**：652 条规则里 `confirmed=51`、
   `tentative=16`、条件规则 38 条、`no_rule=547`。对给定配置，能命中的
   “当前桶 = from/to”规则通常只有 0–2 条，因此 6–9/10 轮没有
   ADJUST/VERIFY 候选（`_rule_parent_with_rules` 会在已评估配置里找有规则
   的父配置，仍不足以填满两个规则名额）。
   方向：① 降低离线状态阈值，把更多 `tentative` 纳入；② 允许“相邻桶”
   的单步推进（当前实现只认 from/to 两端）；③ 在规则稀疏族上把规则名额
   显式转成同族内的参数扰动（当前是转换成 JUMP/EXPLORE，容易丢掉族内深挖）。
5. **同族深挖不足**：JUMP 每次换族，`family_attempts` 分布很散
   （单个数据集尝试 9–15 个族），对需要调参的 GBDT 不利。建议在 JUMP
   之外增加“同族不同初值”动作，或对已证明有希望的族给保留名额。
6. **重复候选**：每轮候选池有 5–7 条因与已评估配置重复被丢弃
   （`duplicates`），说明 `apply_rule` 的目标桶经常对应已经评估过的配置；
   可以在 `apply_rule` 内做一步“再推进一档”的替换。
7. **结果上限受检索队列影响**：5 个数据集里 3 个的最优算法族与 CASH-CRS
   相同（`xgboost` / `catboost` / `adaboost`），其中只有 1 个配置完全相同；
   另外 2 个换了族（`thoracic-surgery_1506` 换来 `catboost`、
   `wholesale-customers_1511` 换来 `extra_trees`），但测试指标持平。
   说明第二阶段主要在“确认并微调”第一阶段的结果，尚未体现规则迁移的
   独立增益。需要更多数据集和多种子才能看出规则层的边际贡献。

## 产出文件

| 文件 | 内容 |
|---|---|
| `analysis/pilot_summary.csv` | 每个 (数据集, 方法) 一行：测试指标、best_trial、唯一配置数、算法族 |
| `analysis/kt_cash_diagnostics.csv` | KT-CASH 第二阶段：动作分布、LLM 调用/回退、规则动作缺失轮数、重复率 |
| `analysis/pilot_tables.md` | 上表的 Markdown 版（脚本自动生成） |
| `results/kt_cash_pilot/aggregate/` | 标准聚合：`summary.csv`、`ranking_overall.csv`、`per_run.csv` 等 |
| `logs/pilot_run*.log` | 三轮运行日志（首轮失败 → 修复后重跑） |
