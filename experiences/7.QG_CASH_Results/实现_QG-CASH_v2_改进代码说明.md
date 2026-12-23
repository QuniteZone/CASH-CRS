# QG-CASH v2：改进实现说明（缘由、代码改动、文件路径、待办）

日期：2026-11-09 对应方案：`experiences/7.QG_CASH_Results/方案_QG-CASH_v2_分类第一改进路线.md`状态：**代码与单元测试已完成；未运行任何真实实验（无 LLM 调用、无 35 数据集）**。

---

## 0. 范围与不变式（先说结论）

1. **没有改动** `Config/methods/qg_cash.yaml`，也没有改变 QG-CASH（V5-C）的默认行为。 本轮所有改进都放进新方法 **QG-CASH-V2**；把 v2 的开关全部置回缺省值，它与 V5-C 逐位相同——这一点由单测 `LegacyEquivalenceTest` 直接断言。
2. **没有覆盖上一轮 QG-CASH 的配置与结果**，后续仍可用旧配置复现旧结果。
3. **没有启动任何实验**。测试只用了确定性桩（不联网、不读真实知识库以外的数据）。
4. 本轮测试结果：新增 `test_qg_cash_v2.py` **19 个用例全部通过**；既有 QG / runner / config 相关测试 **100 个全部通过**（命令见 §7）。
5. 最终对比仍只对五个固定基线（RS、BO、AC、AMG、LLM-CASH；AC 只参与分类）。

---

## 1. 修改缘由（为什么动这五处）

上一轮 QG-CASH 的结果：分类 4 个 top-1、回归 8 个 top-1（另一份记录里分类 6 个）。 要把分类从 4–6 提到接近目标，先要解释差距来自哪里。可复现的证据有四条：

| 证据 | 数据 | 指向的假设 |
| --- | --- | --- |
| 验证→测试 gap | QG 分类 gap 中位 **0.0065**，CASH-CRS 只有 **0.0037** | 验证集 argmin 在拟合噪声 → **A 选择去偏** |
| CRS 赢家的出现位置 | 输给 CASH-CRS 的 4 个分类数据集，CRS 最优配置出现在第 **33/33/34/41** 次评估；QG 的 15 条热启动最深只到队列第 **17** 位 | 队列里还有信息没被花掉 → **B 队列补位槽** |
| 族评估极度不均 | obesity 上 lightgbm 评估 **29** 次、extra_trees 只有 **2** 次，而赢家是 extra_trees | 换族槽没有真正覆盖被冷落的族 → **C 换族覆盖** |
| 槽位有效性 | exploit 命中率 **10.8%**、switch **2.7%**、explore **1.0%** | 分类 2:2:1 的 switch/explore 名额偏多 → **D 槽位配比 3:1:1** |
| 精修起点 | 检索证据没有被用作精修锚点（弱证据） | → **E 精修锚点（默认关闭，留作消融）** |

另外补一个**报告口径**问题（F）：实验报告里只看 top-1 个数会把“并列但没赢” 抹掉，因此 v2 的选择口径与审计字段必须显式落盘（`selection_rule`）。

设计上刻意遵守两条：**每个改进都是可独立开关的参数**（消融才有意义）； **缺省值等于 V5-C**（旧实验仍是对照）。

---

## 2. 改动总览

### 2.1 新增文件

| 路径 | 作用 |
| --- | --- |
| `Methods/_shared/baselines/hpo/QG-CASH-v2.py` | **核心实现**：`QGCASHV2` 子类 + 四个纯函数 |
| `Methods/QG-CASH-V2/run.py` | 方法入口（`run_method_cli("QG-CASH-V2")`） |
| `Config/methods/qg_cash_v2.yaml` | v2 的默认配置（含候选配方） |
| `Methods/_tests/test_qg_cash_v2.py` | 19 个契约 / 消融开关单测 |
| `experiences/7.QG_CASH_Results/方案_QG-CASH_v2_分类第一改进路线.md` | 本轮改动的方案文档（已存在） |
| 本文件 | 实现说明与待办 |

### 2.2 修改文件（均向后兼容）

| 路径 | 改动 | 为什么 |
| --- | --- | --- |
| `Methods/_shared/baselines/hpo/QG-CASH.py` | 抽出 `_qg_slot(call_index, task_type)` 钩子；`_qg_free_candidate` 改为调用它 | 让子类能替换槽位周期而**不复制**其余生成逻辑；默认实现与原 `slots.slot_at` 逐位相同 |
| `Methods/_shared/baselines/hpo/__init__.py` | 新增别名 `qg-cash-v2 / qg_cash_v2 / qgcashv2 / qgen-cash-v2`；工厂分支导入 `QGCASHV2` | 方法可由字符串解析 |
| `Methods/_shared/baselines/core/config.py` | 别名表、`_CONFIG_SLUGS`（`QG-CASH-V2 → qg_cash_v2`）、`PROFILE_METHODS`、若干方法白名单、`profile_config["second_stage"]` 合并分支 | 让 `second_stage` 的 v2 键能沿既有配置链路到达优化器 |
| `Methods/_shared/baselines/evaluation/runner.py` | 新增 `selection_policy` 钩子、`_selection_key_for()`、`_apply_selection_band()`；`final_row` 与推荐元数据写入 `selection_rule` | 最终选择口径需要能被优化器声明（A），并留下可审计字段（F） |
| `experiences/4.Baseline_Comparison_Results/common.py` | `METHOD_REGISTRY["QG-CASH-V2"]` | 35 数据集批量实验可以直接点名该方法 |

---

## 3. 核心实现：`Methods/_shared/baselines/hpo/QG-CASH-v2.py`

模块内的公开符号：`QGCASHV2`、`parse_cycle`、`least_evaluated`、`apply_family_cap`（`__all__` 同步声明）。

### 3.1 常量与纯函数

- `_RATIO_CYCLES = {"2:2:1": CYCLE_CLASSIFICATION, "3:1:1": CYCLE_REGRESSION}`只承认**实测过**的两种比例串；其它比例必须显式写符号列表，避免“随便猜一个排布”。
- `_check_choice(name, value, choices)`：构造参数与 YAML 两条入口共用的取值校验。 YAML 写错（如 `least_evaluted`）会在 `_ensure_stage2` 当场报错，**不会悄悄退回 V5-C 行为**——否则消融会得出“开关无效”的错误结论。
- `least_evaluated(allowed, counts)`：只保留评估次数最少的族；并列全保留。
- `apply_family_cap(allowed, counts, names, cap, served)`： `ceiling = max(2, ceil(cap × served))`；全部触顶时退回“最少评估族”。 `cap = 0` 是关闭。
- `parse_cycle(raw, task_type)`：`None`→默认；比例串→实测周期；符号列表→原样； 其它→`ValueError`。

### 3.2 数据类字段（全部可选，`None` = 读 YAML，YAML 缺省 = V5-C）

```
queue_slots, queue_slot_policy, queue_slot_patience,
cycle_classification, cycle_regression,
switch_rule, family_cap, exploit_anchor, selection_mode,
warm_family_cap, warm_source_cap
```

运行期状态：`_qg_queue_slots_used`、`_qg_queue_plan/_set`、`_qg_queue_log`、 `_qg_queue_slot_stale`、`_qg_queue_closed`、`_qg_cycles`、warm caps 的有效值缓存。

`__post_init__` 先调用父类，再校验整数非负、比例/规则取值、`family_cap ∈ [0,1]`， 并**在构造期**解析两个 cycle，避免跑到中途才因拼写错误崩溃。

### 3.3 `_stage2_settings()`：预算与开关落定

先 `super()`（V5-C 的 15/85 预算形状），再把 v2 键写进 settings：

```
qg_queue_slots, qg_queue_slot_policy, qg_queue_slot_patience,
qg_cycle_classification, qg_cycle_regression,
qg_switch_rule, qg_family_cap, qg_exploit_anchor, qg_selection_mode,
qg_warm_family_cap, qg_warm_source_cap
```

两个实现细节：

1. **warm caps 在这里缓存**。父类 `_ensure_stage2` 先调用 `_select_initial`、后赋值 `_stage2_options`，子类如果那时才去读 options 会拿到空值。
2. **YAML 取值在这里二次校验**（`_check_choice`），与构造参数走同一套规则。

### 3.4 `_ensure_stage2()`：队列补位计划

- 计算 `planned = min(queue_slots, n_free)`，用 `_build_queue_plan(count, total, policy)`生成 **1-based 生成槽位置**：`even` 全程均匀，`late` 只铺后半程。
- 审计写入 `slot_policy.cycle`（实际周期）、`slot_policy.source`（`v2 override` / `V5-C default`）、`audit["v2"]`（全部开关的生效值与位置表）。
- 位置集合只用于“到点插入补位槽”，**不改变总生成槽数**。

### 3.5 `_qg_slot()`：周期覆盖

返回与 `slots.slot_at` 同构的字典，但按解析后的 cycle 取类型； `call_index` 仍是**发起过**的生成次数（失败也消耗槽位），保证配比不漂移。

### 3.6 `_select_initial()`：WARM 上限可调

`warm_family_cap=2, warm_source_cap=2` 时直接走父类（逐位相同）；否则用同样的 三级放宽逻辑，只是上限来自参数。默认配置不启用。

### 3.7 `_qg_start_round()`：队列补位槽（B）

```
policy == "qgen" 且 _qg_queue_slot_due(need)
  → 取 _next_queue_candidate(未评估)
  → action="QUEUE", queue_replenish=True, detail.queue_slot=True
  → _qg_queue_slots_used += 1
否则 → super()._qg_start_round(need)   # 原 V5-C 流程
```

- `_qg_queue_slot_due(need)`：`need == 1`、队列未关闭、未用完配额、 且当前位置 `_free_served + _qg_queue_slots_used + 1` 在计划集合里。
- 队列耗尽时**把位置让回 LLM**，不消耗补位配额、不留空槽。
- `_qg_free_candidate()` 增加前置判断：`_free_served + _qg_queue_slots_used >= n_free`时返回 `None`——补位槽从生成预算里划出，总预算仍是 100。

### 3.8 `_qg_context()`：换族覆盖（C）与精修锚点（E）

在父类上下文之上：

- `switch_rule == "least_evaluated"` 且槽位是 `switch` → `allowed = least_evaluated(...)`。
- `family_cap > 0` 且已服务 ≥10 → `apply_family_cap(...)`。
- `exploit_anchor == "queue"` 且槽位是 `exploit` → 用 `_qg_queue_best()`（只统计 `INITIAL`/`QUEUE` 动作的有限损失）替换 `context["best"]` 与允许族。

### 3.9 `tell()`：补位耐心

`_inflight` 带 `queue_replenish` 时，比较 tell 前后的全局最优： 未刷新则 `_qg_queue_slot_stale += 1`；连续 K 次（`queue_slot_patience`）后 `_qg_queue_closed = True`，剩余槽位**全部还回 LLM**。默认 `0` = 永不关闭。

### 3.10 `selection_policy()`：最终选择口径（A / F）

`loss_first`（缺省）返回 `None`（runner 走历史口径）；`logloss_first` / `one_se`返回 `{"rule": ..., "method": "QG-CASH-V2"}`。选择本身仍由 runner 执行。

### 3.11 审计

`_update_stage2_diagnostics()` 在父类审计上追加：

```
queue_slots: {used, planned, positions, closed, stale, entries}
progress.queue_slots_used
```

所有信息同时写进 `diagnostics` 与 `recommendation`，异常中断也能复盘。

---

## 4. runner 的改动（`Methods/_shared/baselines/evaluation/runner.py`）

1. `selection_policy` **钩子**（约 L250）：只有实现了该方法的优化器才生效； 抛异常只记 warning，不影响主流程。其它方法返回 `None`，行为与历史逐位相同。
2. `_selection_key_for(task_type, rule)`（L27）：
   - `loss_first`：主键 `(default, log_loss/mae)` —— 与旧实现一致；
   - 分类 + `logloss_first/one_se`：主键改为 `(log_loss, default)`。
3. `_apply_selection_band(candidates, task_type, rule, n_val)`（L53）： `one_se` 时先取 `default` 最优 `floor`，用二项标准误 `se = sqrt(acc(1-acc)/n_val)` 划出带内候选，再交给 `_selection_key_for`； 带为空时回退全部候选（不制造“无解”）。
4. `final_row["selection_rule"] = selection_rule`（L328），并在 `recommendation.json` 白名单里加入 v2 的别名——报告里能直接看出这次用了哪种口径。

> 注：runner 的 diff 里还包含此前 KTG-CASH v5/v6 的 `selection_hint` / `selection_gate`。QG 不继承 `selection_gate`，`selection_hint` 恒为 `None`， 与本轮改动互不影响。

---

## 5. 配置：`Config/methods/qg_cash_v2.yaml`

结构复用 `qg_cash.yaml`（common + llm，15/85，检索参数同源），差异只在 `second_stage` 的下列键：

| 键 | 值 | 含义 |
| --- | --- | --- |
| `engine` | `qgen_v2` | 标识 |
| `queue_slots` | `20` | 从 85 个生成槽里划出 20 个做队列补位 |
| `queue_slot_policy` | `even` | 全程均匀；`late` 为备选 |
| `queue_slot_patience` | `8` | 连续 8 条补位不刷新最优则永久关闭 |
| `switch_rule` | `least_evaluated` | switch 槽只允许最少评估族 |
| `family_cap` | `0.0` | 关闭（备选规则，消融时再开） |
| `exploit_anchor` | `best` | 与 V5-C 相同（`queue` 留作消融） |
| `selection_mode` | `one_se` | 分类 1-SE 选择；回归不受影响 |
| `cycle_classification` | `3:1:1` | 分类配比 |
| `cycle_regression` | `3:1:1` | 回归保持 V5-C |
| `warm_family_cap` / `warm_source_cap` | `2` / `2` | 与 V5-C 相同 |

预算账：`15 WARM + 20 QUEUE + 65 LLM = 100`；若补位耐心提前关闭， 关闭后未用的补位槽自动变成 LLM 槽，总数仍为 100。

---

## 6. 测试：`Methods/_tests/test_qg_cash_v2.py`（19 个用例）

分组与断言要点：

- **LegacyEquivalenceTest（2）**：全开关缺省时 = V5-C：`INITIAL 15 / FREE 85 / QUEUE 0`、分类周期 `2:2:1`、回归周期 `3:1:1`、`selection_policy() is None`。
- **CycleOverrideTest（3）**：`3:1:1` 覆盖后 51 exploit / 17 switch / 17 explore， 审计 `slot_policy.source == "v2 override"`；符号列表可用；非法比例/符号在构造期报错。
- **QueueSlotTest（4）**：`queue_slots=10` → `15 + 10 + 75 = 100`，`_free_served + queue_slots_used == 85`，100 条配置互不重复；`queue_slots=0` 回到 V5-C 形状； 耐心 3：第一条 FREE 打平成本 0 后，恰好在第 3 条补位关闭，剩余 82 槽还给 LLM； `_build_queue_plan` 的 even/late 位置分布。
- **FamilyRuleTest（4）**：`least_evaluated`、`family_cap` 触顶剔除、全部触顶回退、 `cap=0` 不生效。
- **AnchorTest（1）**：`_qg_queue_best` 只在 INITIAL/QUEUE 里取验证最优。
- **SelectionPolicyTest（4）**：`loss_first` 不声明口径；`one_se/logloss_first`正确上报；非法值在构造期报错；**YAML 路径写错时** `_ensure_stage2` **报错**。
- **RegistrationTest（1）**：`qg-cash-v2 → QG-CASH-V2`、`qg_cash_v2` slug、 子类关系。

测试全部用桩：`StubV2._ensure_ready` 注入 40 条队列（两族交替）、 `generate_free` 用确定性函数替换；不联网、不读取真实知识库。

---

## 7. 已经执行过的检查（供复核）

```bash
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 \
  /home/qinguozhong/miniconda3/bin/python3 -W ignore -m pytest \
  Methods/_tests/test_qg_cash_v2.py -q --no-header -p no:warnings
# 19 passed

CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 \
  /home/qinguozhong/miniconda3/bin/python3 -W ignore -m pytest \
  Methods/_tests/test_qg_cash_contract.py Methods/_tests/test_qg_cash_slots.py \
  Methods/_tests/test_qg_cash_instantiate.py Methods/_tests/test_qg_cash_prompt.py \
  Methods/_tests/test_runner_selection_gate.py Methods/_tests/test_config_loader.py \
  -q --no-header -p no:warnings
# 100 passed
```

说明：`CUDA_VISIBLE_DEVICES=` 是必须的——本机 XGBoost 即使 `device=cpu` 也会探测 CUDA，GPU 被占满时 fit 会永久阻塞。

**本轮没有执行**：`--print-config`、单数据集 LLM 冒烟、任何 35 数据集运行。

---

## 8. 待做事项（按顺序）

### 阶段 0：等待批准（当前阻塞点）

- 用户确认本实现与测试结果后，才允许启动实验；**未获批准不跑 35 数据集**。

### 阶段 1：离线选择回放（不调 LLM，验证 A）

1. 读取上一轮 QG-CASH 在 35 数据集上的 `history.csv` 与 `*.recommendation.json`（每 trial 存有 `score`(=loss)、`accuracy`、`log_loss`）。
2. 对每个分类数据集，分别用 `loss_first` / `logloss_first` / `one_se` 重放最终 选择；只对“新选中的配置”做一次 refit 与测试集评估。
3. 产出：每数据集三种口径的测试指标对比表 + 换手率（有多少数据集改变了选择）。
4. 判据：只有当 1-SE 在**多数换手数据集上更好、在未换手数据集不变差**时才保留 A。

### 阶段 2：消融（每项单独打开，再合并）

建议顺序（先便宜后昂贵）：

1. **D**（纯配置：分类 `3:1:1`）——不涉及新逻辑。
2. **B20**（`queue_slots=20`，耐心 8）——补位槽完全确定性。
3. **C**（`switch_rule=least_evaluated`）。
4. **B20 + C + D** 组合。
5. 备选：`family_cap=0.3`、`exploit_anchor=queue` 各单独一看。

每个消融先只跑“上一轮 QG 输掉/并列”的分类数据集（约 12–14 个），确认方向后再全量。

### 阶段 3：完整验证

1. 单数据集 LLM 冒烟（`iris` 或 `diabetes`，预算 25），检查审计字段、预算账、 token 消耗与失败率。
2. 35 数据集、预算 100 全量跑 `QG-CASH-V2`。
3. 与五个固定基线做同口径对比：top-1 数、平均名次、分类/回归分开； 报告里显式写明 `selection_rule`、`queue_slots`、`switch_rule`、周期。
4. 若结果达到可接受区间：更新 `报告_QG-CASH_35数据集_vs_五基线.md` 与 `项目记忆.md`，并声明 **tuning-on-benchmark**（所有开关都是在同一批 35 数据集 上选出来的，不是折外结论）。

### 阶段 4：收尾决策

- 决定 v2 是作为独立方法保留，还是把胜出的开关合并回 QG-CASH 默认配置； 合并前必须保留旧配置与旧结果的可复现性。

---

## 9. 已知限制与风险（写入文档，避免事后误判）

1. `explore_novelty=0` **当前不可表达**：父类用 `int(value or 3)`，0 会被当成 缺省 3。v2 没有改这行（为了不触碰 V5-C 的任何行为）；消融若需要 0， 应先单独评审该改动。
2. **B 的收益依赖队列深度**：检索队列是 40 条，WARM 15 条后剩 25 条； `queue_slots` 最大有效值受此限制，超出部分会自动退回 LLM（审计里能看出来）。
3. **补位槽改变的是“评估对象”**：若某些 profile 的队列与当前任务差异大， 20 个券可能白烧；因此保留了 `queue_slot_patience` 与 `patience=8`。
4. **A 只作用于分类**：回归路径完全沿用旧口径（回归验证传导更可靠，证据不支持 改口径）。
5. **小预算裁剪**：预算 &lt; `n_initial + n_free` 时，父类先裁剪 `n_free`； `queue_slots` 再由 `planned = min(queue_slots, n_free)` 二次裁剪，账不会超支。
6. **消融的多重比较风险**：五组开关在 35 数据集上比较，存在挑选效应； 阶段 3 的报告必须给出“预注册的主结论”，其余作为探索性结果。
7. **未覆盖的路径**：真实 LLM 的修复提示、`require_llm=true` 的缺键中止、 `on_llm_failure=abort` 与补位槽的交互，目前只有代码审查、没有单测覆盖； 阶段 3 的冒烟必须先验证这些。

---

## 10. 安全约束（继续保持）

- `Config/.env.local` 里有可用的 `DEEPSEEK_API_KEY`，文件已被 gitignore。 **任何日志、文档、命令回显都不得打印密钥值**；运行前只在同一 shell 内 `set -a; source Config/.env.local; set +a`。
- `~/.claude/settings.json` 中的 `ANTHROPIC_AUTH_TOKEN` 同样不得打印或复制。