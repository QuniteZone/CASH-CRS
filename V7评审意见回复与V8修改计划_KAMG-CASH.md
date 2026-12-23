# V7 评审意见回复与 V8 修改计划

日期：2026-12-07 评审对象：`第二阶段求解CASH问题优化设计方案V7_KAMG-CASH.md`核实依据：V7 文档、`Methods/_shared/baselines/hpo/KAMG-CASH.py` 与 `KAMG-CASH/` 实现、`kamg_cash_35ds_3seeds_b100` 的 iranian-churn 三个 seed 实机提示词。 状态：V8 文档、代码与单测已完成；**尚未运行任何新实验**。

---

## 0. 先给结论

五条意见全部有事实基础；其中 C1、C2、C4 是设计层缺口，C3 是设计缺口加少量文档-实现漂移，C5 只存在于飞书旧版。没有一条是“代码数值写错”。V8 的处理原则是：**先把知识注入改成状态相关的、可审计的，再用 pilot 决定哪些开关值得设为默认**；不把工程修复直接当成性能提升。

需要说明的证据边界：V7 只是一份设计稿，没有新运行；所有实机证据来自 **V6** 的 35 数据集 × 3 seeds 运行（2026-11-11）。因此 C3/C4 的具体数字只在部分 seed 成立，回复导师时应带数据集/seed 限定。

---

## 1. 逐条核实与 V8 修改

| \# | 导师意见 | 核实结论 | 关键证据 | V8 修改 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| C1 | 规则应按当前搜索状态注入，而非整表 | **成立，设计层** | 51 条规则每轮整表渲染（约 6,486 字符，占 prompt 20.4%）；分类 prompt 仍含 `gradient_boosting loss [regression only]`，回归 prompt 仍含 3 条 `bernoulli_nb [classification only]`；iranian-churn 第 4 轮 lightgbm lr=0.035 在 b2，而两条 lr 规则停在 b0→b1、b3→b4，当前桶无规则 | 任务过滤（分类 50/回归 48）+ 竞争族过滤 + 当前/相邻区间过滤；空隙时保留两侧规则并标为局部曲线；渲染上限 18 条；规则块写清“这是筛选后的子集” | 单测 `test_task_filter_counts`、`test_interval_filter_keeps_local_and_drops_distant`、`test_reverse_and_spans_are_labelled`；pilot 统计规则块字符数与候选质量 |
| C2 | 被本任务历史证伪的规则应撤回或降权 | **成立，但只能默认标注** | 30/30 份 prompt 的规则块逐字相同；代码无 `rule_id`、无逐规则命中/证伪/撤回；三 seed 合计 300 次评估，51 条规则中仅 3 条达到两个桶各 n≥3；单 seed A 档证据仅 0/6/1 例 | 新增 `rule_evidence.py`：A 档（同族 incumbent 恰好只改该参数、跨规则两桶）才可标 `conflict`；B 档（多参数同改）只注释；默认 `annotate`，`filter` 仅移除 A 档冲突；候选/history/diagnostics 写入 `rule_ids` | 单测 `test_direct_tests_can_mark_a_conflict`、`test_direct_improvement_marks_support`；离线回放 300 个 config 核对标注 |
| C3 | 窗口决定族槽位与参考点，地形答非所问 | **部分成立** | 三 seed 第 4 轮地形都只有 lightgbm/xgboost/catboost；catboost 三 seed 全为空槽；seed43/44 各有 2 个空槽；90 个族槽 43 个无方向（47.8%）；seed42 xgboost 锚点 rank 198/303，而历史 trial65 更好；但“mlp 与 lightgbm 并列”只在 seed42 主指标成立 | 族槽位按竞争力分配 + 1 个探索槽；参考点走“全历史最优且可覆盖 → 最佳可覆盖 → 一参数一档邻居 → 让槽”的降级链；无方向族让槽；窗口只决定强调哪些源块；修正“一档”契约（只查参数名不查桶距离的问题） | 单测 `test_one_bucket_neighbour_is_used`、`test_two_bucket_neighbour_is_rejected`、`test_best_coverable_is_chosen`；离线统计空槽率与一档违例 |
| C4 | 块合并应按相似度×可靠度加权，而非记录数 | **成立** | 节点按 `n_records`、边按 `min(n_src,n_dst)` 加权，无记录数上限；seed42 第 4 轮 xgboost 27,306 条中 27,104 条来自 haberman，节点权重 99.26%、边权重 99.905%，有效数据集数约 1.015，但标题写 “2 dataset(s)”；该数字只在 seed42/44 成立（seed43 为 202） | 数据集内按 `min(records, record_cap=200)` 归一化，数据集间按 `s_sim` 加权；输出 `datasets`、`records (scan density)`、`effective_datasets`；保留 `aggregate_weight=records` 作为 V7 对照 | 单测 `test_similarity_and_cap_prevent_dense_block_domination`、`test_record_mode_reproduces_v7_domination`；pilot 比较 A2/A3 |
| C5 | “z 越小越好”写反了 | **部分成立，仅飞书旧版** | 本地最新 V7 第 118 行已写 `gain=−Δz=z_dst−z_src（z 越大越好）`；代码 `gain=−dz`，30/30 份 prompt 均为 `positive gain = better`；全仓无“z 越小” | 不改代码符号；只同步飞书旧版文本；附录 B 显式区分规则层与地形边的两个 Δz；`direction` 字段只作桶类型，排序/展示用 `effect_z` | 单测/静态检查：`positive=better` 仍为 30/30；合成块 src mean_z&lt;dst ⇒ gain&gt;0；**禁止**把 gain 改成 +dz |

---

## 2. V8 具体改动

### 2.1 文档

- 新文件：`第二阶段求解CASH问题优化设计方案V8_KAMG-CASH.md`
- V7 文档保持原样；V8 在开头增加“V8 版本说明”，并修改 §2.2 规则/地形/提示词、§2.4 步骤四-六、§3 代码结构与冻结参数、§4 版本说明、§9 验证计划、附录 A/B。
- 第四节保留 V7 结果并标明是基线；V8 尚无结果。

### 2.2 代码

| 文件 | 作用 |
| --- | --- |
| `Methods/_shared/baselines/hpo/KAMG-CASH-v8.py` | V8 运行体（V7 复制后修改）：新增 15 个开关、规则证据、地形参数、审计字段 |
| `Methods/_shared/baselines/hpo/KAMG-CASH-v8/rules.py` | 任务/竞争族/区间过滤；`[local]/[reverse]/[spans]` 标记；`rule_id` |
| `Methods/_shared/baselines/hpo/KAMG-CASH-v8/rule_evidence.py` | A/B 档证据回放；默认 annotate；filter 仅 A 档冲突 |
| `Methods/_shared/baselines/hpo/KAMG-CASH-v8/terrain.py` | 竞争力分槽、best-coverable 降级链、一档契约、相似度×数据集数加权、effective_datasets |
| `Methods/_shared/baselines/hpo/KAMG-CASH-v8/prompt.py` | 证据优先级、参考点、可靠性口径说明 |
| `Config/methods/kamg_cash_v8.yaml` | V8 默认配置；`compat_v7=true` 可回退 V7 |
| `Methods/KAMG-CASH-V8/run.py` | 运行入口 |
| `Methods/_tests/test_kamg_v8.py` | 12 个离线单测 |

V7 代码未改动，作为备份与回退；V8 是复制后重命名并修改。`compat_v7=true` 只关闭 V8 的新增选择逻辑（用于消融），不保证与 V7 提示词逐字一致；逐字复现请直接用 V7 方法。

### 2.3 默认开关（V8）

```yaml
compat_v7: false
rule_task_filter: true
rule_family_filter: true
rule_interval_filter: true
rule_max_rendered: 18
rule_evidence_policy: "annotate"
rule_min_direct: 2
family_policy: "competitive"
explore_slots: 1
anchor_policy: "best_coverable"
source_policy: "expanded"
source_top_k: 6
aggregate_weight: "similarity"
record_cap: 200
skip_empty_families: true
```

预算形状不变：50 条队列 WARM + 10 轮 × 5 条 LLM = 100 次评估。

---

## 3. 风险与回退

1. **知识层改动不等于性能提升**：V7 自己的消融显示第二阶段只带来分类 +0.0014（p=0.279）、回归 +0.0033（p=0.011）。V8 修的是这 50 次评估的知识质量，预期是小幅、结构性提升，不能承诺 top-1 大幅跳变。
2. **best-coverable 可能仍空槽**：catboost 的桶组合在全知识库不存在，seed44 lightgbm 锚点无可用出边；V8 会让槽，但不保证每个族都有方向。
3. **相似度权重需要 pilot**：`s_sim` 与记录数的正确混合比例没有实验依据；默认值只是先验，A2/A3 两臂要对照。
4. **规则证据稀疏**：100 次预算下 A 档证据只有 0/6/1 例；默认 annotate 是刻意的，不要直接开 filter。
5. **回退**：`second_stage.compat_v7=true` 逐位复现 V7 知识层；V7 文件未动。

---

## 4. 验证计划（预注册）

1. **离线回放**（不调 LLM）：规则证据分布、锚点覆盖率、一档契约违例数；空槽率目标从 47.8% 降到 &lt;20%。
2. **Pilot**：5–8 个分类数据集 + 4–6 个回归数据集 × 3 seeds；四臂 A0（V7）/A1（规则）/A2（规则+锚点+槽位）/A3（再加权）。
3. **全量**：35 数据集 × 3 seeds；所有 run 标 `stage=kamg_cash_v8`、`arm`、prompt hash；旧结果只作 baseline。
4. **报告**：分类/回归分开的 top-1、平均名次、配对 Wilcoxon + Holm；若 A1–A3 不显著，如实写“知识层修复未转化为测试指标”。

---

## 5. 给导师的逐条回复（可直接发送）

> 确认：五条意见均已在 V8 中落实（C1 规则筛选、C2 逐规则证据、C3 竞争力分槽 + best-coverable、C4 相似度×数据集数加权、C5 文档符号修正），具体见第 1 节对照表。

**评论一、二（规则注入 + 被证伪的规则）**<span style="color: rgb(216, 57, 49);">**现在规则确实是每轮整表放，没有做过滤，也没管本任务实测。新方案里微调为：一是只放当前任务、当前竞争族和当前参数区间相关的规则，当前值落在两条规则中间时就把两边都列出来，当局部曲线看；二是给每条规则加上本任务的实际运行结果，只有“只改这个参数”的对比、而且试了几次都没变好，才标成冲突。默认只标注、不直接删，证据不够就先留着并附上实测结果。**</span>

**评论三（窗口、族槽位与参考点）**<span style="color: rgb(216, 57, 49);">**老师，这个问题确实有。在新版里面，这个算法族修改为按照竞争力选。这个策略我也先尝试一下，看看后续结果情况。**</span>

**评论四（块合并的加权口径）**<span style="color: rgb(216, 57, 49);">**老师，这个我重新调整了一下，在新方案 V8 里面我尝试性按数据集之间相似度加权，我把结果重新跑一下，看看最后结果情况。**</span>

**评论五（z 的方向）**<span style="color: rgb(216, 57, 49);">**老师，这个地方我确实写错了，已经在 V8 文档里改了。实际确实是 z 越大越好。**</span>

---

以上修改都先做了离线单测，还没跑实验；接下来按 5–8 个数据集 × 3 seeds 做 pilot，确认方向后再向您汇报。