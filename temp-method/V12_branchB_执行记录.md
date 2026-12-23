# V12 Branch B 执行记录（用户可能不在场）

## 触发记录

- 触发时间：2026-12-22 05:08:06
- 条件检查：`temp-method/check_v12_trigger.py` 返回 `ready_to_trigger=true`
  - 三 LLM 基线 `paper_30ds_3seeds_b100_qwen4_baselines`：**270/270 已结束**（成功 255 / 失败 3 / 超时 12，完成时间 `20261222_050218`，Runner PID 1350370 已退出）
  - 五思路原型初筛链：已完成（40/40 success）
  - 初筛结论：四个在线原型均未明确优于 V11；SelectionCASH 无 test 指标 → **走情况二 / 分支 B**
- 状态文件：`temp-method/v12_auto_trigger_state.json`（`status=in_progress`, `branch=B`）
- 三 LLM 基线结束后的 qwen 并发已释放，当前允许最多 30 并发。

## 分支 B 目标（硬约束）

1. 保留 V11 不动；在 `temp-method/` 沙盒里实现并测试新思路。
2. 筛选协议：**qwen4-35b-a3b + 10 个筛选数据集 + 100 iterations + temperature=0 + thinking off + smart_clip**，seed=42，对照 V11 同数据集 seed42。
3. 只有找到在 10 数据集上**明确优于 V11** 的方法，才允许正式整理写入 `Methods/` 并命名为 **V12**。
4. 正式 V12 全量评估：30 数据集 × seeds 42/43/44 × 100 iterations，qwen4 + temp0 + thinking off + smart_clip，30 并发（`--workers 30 --llm-workers 30`）。
5. 每 10 分钟表格汇报；完成后聚合、与 V11/V9/V10/基线对比、更新文档与记忆；完成后设置 `state.status=completed`，并 CronDelete 触发任务及不再需要的旧监控任务。

## 当前运行：branchB_batch1

- 批次名：`branchB_batch1_budget_and_family_breadth`
- 启动时间：2026-12-22 05:11:09
- 批处理 PID：**3475521**（`temp-method/prototype_results/branchB/branchB_batch1/batch.pid`）
- Spec：`temp-method/branchB_batch1.json`
- 输出根目录：`temp-method/prototype_results/branchB/branchB_batch1/`
- 进度状态：`temp-method/prototype_results/branchB/branchB_batch1/batch_status.json`
- 启动日志：`temp-method/prototype_results/branchB/branchB_batch1/launcher.log`
- 并发：30（3 个 variant × 10 数据集 = 30 runs，全部已启动）
- 运行入口：`temp-method/run_branchB_screen.py` → `temp-method/run_prototype.py --prototype v11_config`（`temp_method/v11_variant.py`，仅记录 variant 名称，不自带搜索改动）
- 已检查：30 个 job 均进入 running；未修改 `Methods/`、`Config/`、V11；未改变 benchmark 协议。

### batch1 三个假设/variant

| variant | 覆盖参数 | 假设 |
| --- | --- | --- |
| `llm90_warm10` | `second_stage.n_warm=10`, `second_stage.n_rounds=18` | V11 的 best trial 常出现在 90–100（例如多个数据集 best index 91/94/100）；减少队列 warm-up、把 90 个预算给 LLM 迭代回归搜索，可能提升 |
| `llm80_warm20` | `second_stage.n_warm=20`, `second_stage.n_rounds=16` | 中间方案：保留 20 个队列种子，同时把 80 个预算给 LLM，降低过度依赖队列 warm-up 的方差 |
| `familywide` | `second_stage.max_families=5`, `second_stage.explore_slots=2`, `second_stage.rule_max_rendered=24` | V11 默认 active family 仅 3+1 探索槽；扩大 terrain/规则视野可提升跨族发现（此前分析显示部分 loss 来自异族尝试不足） |

其余协议完全沿用 V11：`n_candidates_per_round=5`、`prompt_variant=v9mem`、`repair_variant=full`、`max_tokens=8192`、`tried_scope=llm`、`smart_clip`、`max_trial_seconds=900`、`temperature=0`、`qwen4-35b-a3b`。

## 下一个定时触发应执行的步骤（按顺序）

1. 读状态文件，确认 `status=in_progress`、`branch=B`；不要重复启动正在运行的 batch。
2. 检查 batch1：
   - 读 `temp-method/prototype_results/branchB/branchB_batch1/batch_status.json`；
   - 检查 `batch.pid` 对应进程是否存活 / `phase` 是否 `complete`；
   - 若仍在 running：只读汇报进度（如已完成 N/30），不启动其他 LLM 实验（30 并发已被占用），可继续在 CPU 上实现/自测下一批候选思路，但不要写 `Methods/`。
3. 若 batch1 完成：对每个 variant 用同一 10 数据集 seed42 与 V11 比较：
   - 分类 5 个数据集平均 Accuracy；回归 5 个数据集平均 R²；逐数据集胜/平/负；validation loss (`validation_score`)；失败/超时情况；
   - 输出对比 CSV/JSON（可参考 `analyze_screen10.py`，路径替换为 batch1 目录）；
   - **明确优于 V11 的标准**：分类/回归两类均值均高于 V11（或整体显著更优），逐数据集胜出明显占优（如 ≥6/10）且无明显单数据集坍塌；若仅有噪声级微小提升，不直接命名 V12，可考虑 refine 验证或在同一批结论基础上继续新思路。
4. 如果 batch1 有胜出候选：
   - 先在 `temp-method/` 里做必要的自测/复核（确认实现无 bug、协议一致）；
   - 保留 V11 原代码，不修改 `Methods/_shared/baselines/hpo/CASH-CRS-KAMG-v11.py`；
   - 在 `Methods/` 新建独立 V12 方法/入口/配置/profile 注册（具体按项目现有方法目录约定），命名 V12；
   - 启动正式全量：30 数据集 × seeds 42/43/44 × 100 iterations，qwen4 + temp0 + thinking off + smart_clip，30 并发；建立/使用每 10 分钟表格汇报；
   - 完成后聚合、与 V11/V9/V10/三 LLM 基线对比、更新结果报告/进度日志/记忆，`state.status=completed`，CronDelete 本触发任务及旧监控任务。
5. 如果 batch1 全部不如 V11 / 无胜出：
   - 在 `temp-method/` 实现下一批新思路（**不要只重复同三类配置**），建议方向（可结合 batch1 诊断调整）：
     a) 安全利用 KB/top规则增加候选多样性但不破坏 V11 主干；
     b) 针对 queue warm-up 的多样化/去冗余（不是简单重排队列）；
     c) 针对分类/回归不同任务的 LLM 候选结构或 family slot 策略；
     d) 轻量后处理/选择策略（但必须能在 test 上评测，不要再留 SelectionCASH 的缺口）；
     e) 小规模 ablation 驱动，最多继续使用 30 并发在一批内并行 3 个 variant ×10 数据集；
   - 每批完成后写入 `temp-method/V12_branchB_执行记录.md` 和状态 JSON；重复直到找到明确优于 V11 的方法，再按第 4 步正式化 V12。

## 约束与凭据提醒

- API key 只经 `ANTHROPIC_AUTH_TOKEN` 注入进程；不打印、不写文件、不进日志/prompt。
- 启动新的批次时须确保上一批已释放 qwen 并发；`run_branchB_screen.py` 默认检查三 LLM 基线 worker 是否仍活跃，且 workers 上限 30。
- `CUDA_VISIBLE_DEVICES` 必须 unset（不能空串）。
- 不要停止/重启已有进程；不要改 V11；不要在未验证前命名 V12。


## batch1 结果与 batch2 启动（2026-12-22 07:29）

### batch1 已完成（30/30 success）

- 批次：`branchB_batch1_budget_and_family_breadth`（spec: `temp-method/branchB_batch1.json`）
- 输出：`temp-method/prototype_results/branchB/branchB_batch1/`
- 分析：`analyze_branchB_batch.py` 已生成 `comparison_seed42.csv` / `summary_vs_v11.json`
- seed42 与 V11 对比（10 数据集）：

| variant | 分类均值 Acc | 回归均值 R² | test 胜/平/负 | 结论 |
| --- | ---: | ---: | ---: | --- |
| V11 | 0.828340 | 0.828044 | — | 基线 |
| llm90_warm10 | 0.826740 | 0.793897 | 3/1/6 | 明显退化（socmob R² -0.1635） |
| llm80_warm20 | 0.826960 | 0.792416 | 5/1/4 | 明显退化（socmob R² -0.1780） |
| familywide | **0.830540** | 0.827993 | 4/2/4 | 分类 +0.22pp，但回归 -0.005pp，不算明确优胜 |

- 结论：batch1 无明确优于 V11 的方案，**未命名 V12**。`familywide`（max_families=5, explore_slots=2, rule_max_rendered=24）最接近，说明扩大 KB/terrain 视野对分类有效，下一批围绕它做细化，同时测试新的 prompt 组合思路。

### batch2 已启动（当前运行中）

- 批次：`branchB_batch2_familywide_refine_and_prompt_portfolio`
- 启动：2026-12-22 07:29:17；批处理 PID：**1823404**；workers=30（3 variants × 10 数据集）
- Spec：`temp-method/branchB_batch2.json`
- 输出：`temp-method/prototype_results/branchB/branchB_batch2/`
- 状态：`temp-method/prototype_results/branchB/branchB_batch2/batch_status.json`
- 三个 variant：
  - `familywide_r32`：familywide + `rule_max_rendered=32`
  - `familywide_fastrounds`：familywide + `n_candidates_per_round=4, n_rounds=18`（更多反馈轮次，总 LLM 预算仍约 70）
  - `prompt_portfolio`：新原型 `temp_method/prompt_portfolio.py`，随轮次动态替换 LLM prompt 的组合指令（早期探索更多、中期加入 best 局部变异、后期集中 exploit），不改 V11 代码本身，仅运行期包装 `generate_round`
- 下一步：batch2 完成后用 `analyze_branchB_batch.py --batch-dir temp-method/prototype_results/branchB/branchB_batch2` 对比 V11；若仍无明确优胜者，继续设计 batch3（新思路池见下）；只有在 qwen+10 数据集上明确优于 V11 后才整理正式 V12。


## 分类任务专项策略（2026-12-22，V12 branch B batch3 准备完成，待 batch2 结束后启动）

- 用户观察：分类任务性能偏弱；允许分类/回归采用不同策略。
- 诊断：30 数据集统一 7 方法排名中，V11 分类 Top-1 仅 5/14、平均 rank 2.857，平均 Acc 0.885988（与最强非 V11 均值差距仅约 0.15pp）；回归 Top-1 11/16、平均 rank 1.562。因此分类提升空间更大。
- 方案：保持**回归完全沿用 V11 默认**；仅对**分类**尝试 V11 运行器已有的 `selection_policy` 钩子（只影响最终选哪个配置，不改搜索预算/模型/评估协议）：
  - `cls_logloss`（prototype `cls_logloss`，`temp_method/task_specific.py`）：分类按验证 log_loss 第一、默认 loss 第二选择；回归 `loss_first`。
  - `cls_ones`：分类 1-SE + log_loss band 选择；回归 `loss_first`。
  - `cls_familywide_ones`：分类使用 familywide 渲染（max_families=5, explore_slots=2, rule_max_rendered=24）+ 1-SE/log-loss 选择；回归保持 V11 原设置。
- batch3 spec：`temp-method/branchB_batch3.json`；3 个 variant × 10 数据集 = 30 runs，workers=30。**等 batch2 全部结束并释放 qwen slots 后再启动**，不可与 batch2 同时占用 qwen。
- 若 batch3 在分类上明显优于 V11 且回归保持持平/不退化，则可将“分类/回归按 task_type 分派”作为 V12 核心策略候选；若仍无明确提升，再迭代分类-specific 方案。


## Skip-CASH（灵感二：UNet 跳跃连接）与 batch4 准备（2026-12-22）

- 用户提出两个硬灵感：
  1. 分类/回归可采用不同策略（已落到 batch3 的 task-specific selection/familywide 方案）。
  2. 避免长流程中信息丢失/失真：可借鉴 UNet skip connection，把第一步原始信息直传最后一步，或增设中间信息通路。
- 已实现 `temp-method/temp_method/skip_cash.py`：
  - 启动时捕获一次原始信息：Stage-1 top queue 配置（含 family/source/similarity/hyperparams）、top similar sources；
  - 每轮 LLM 提示词追加 `SKIP-CONNECTION EVIDENCE`：
    - 原始 Stage-1 top queue（未被历史压缩覆盖）；
    - 每个 family 的历史最优配置（绕过 best-10/recent-10 历史截断）；
    - 第一轮 LLM analysis（原始计划文本直接携带，截断 300 字）。
  - 仅包装 `generate_round` 叠加提示词，不改 V11 搜索规则/预算/候选生成，不改 Methods/Config。
  - 组合原型：`skip_cash`（全任务默认）、`skip_familywide`（skip + 仅分类 familywide 搜索）、`skip_cls_ones`（skip + 仅分类 1-SE/log-loss 选择），回归保持 V11 默认。
- batch4 spec 已准备：`temp-method/branchB_batch4.json`（3 variants × 10 数据集 = 30 runs，workers=30）；**待 batch2/batch3 结束释放 qwen 后再启动**。
- 当前 batch2 状态：20/30 success，10 running；`next_batch=batch3`（分类专项），`following_batch=batch4`（Skip-CASH）。


## batch2 结果与 batch3 启动（2026-12-22 09:58）

### batch2 已完成（30/30 success，完成于 09:52:00）

- 批次：`branchB_batch2_familywide_refine_and_prompt_portfolio`
- 输出：`temp-method/prototype_results/branchB/branchB_batch2/`
- 对比 V11（10 数据集 seed42）：

| variant | 分类均值 Acc | 回归均值 R² | test 胜/平/负 | 结论 |
| --- | ---: | ---: | ---: | --- |
| V11 | 0.828340 | 0.828044 | — | 基线 |
| familywide_r32 | 0.826260 | 0.795313 | 5/1/4 | 均低于 V11 |
| familywide_fastrounds | 0.818720 | 0.826894 | 4/0/6 | 分类明显退化 |
| prompt_portfolio | 0.826780 | 0.791074 | 2/2/6 | 均低于 V11 |

- 结论：batch2 仍无明确优于 V11 的方案，**未命名 V12**。

### batch3 已启动（分类专项，当前运行中）

- 批次：`branchB_batch3_classification_specific_selection`
- 启动：2026-12-22 09:58:07；批处理 PID：**162193**；workers=30（3 variants ×10 数据集）
- Spec：`temp-method/branchB_batch3.json`
- 输出：`temp-method/prototype_results/branchB/branchB_batch3/`
- 变体：
  - `cls_logloss`：仅分类按验证 log_loss 选择；
  - `cls_ones`：仅分类 1-SE + log_loss 选择；
  - `cls_familywide_ones`：仅分类 familywide 渲染 + 1-SE/log_loss 选择；
  - 三个 variant 的回归均保持 V11 默认设置。
- 下一步：batch3 完成用 `analyze_branchB_batch.py --batch-dir temp-method/prototype_results/branchB/branchB_batch3` 对比 V11；若无明确胜者，启动 batch4（Skip-CASH，已准备 spec）。


## 动态接续：batch3 → batch4（2026-12-22 10:07）

- 用户要求：batch4 不必等 batch3 全部完成；batch3 一旦有任务完成释放 qwen 槽位，batch4 立即接上，保持总并发 ≤30。
- 已实现 `temp-method/run_branchB_dynamic.py`：读取 batch3 的 `batch_status.json`，每 2s 扫描实际存活的 `run_prototype.py` 进程数，按 `max_total_active=30` 动态启动 batch4 的 queued jobs；batch4 独立写 `branchB_batch4/batch_status.json`、`batch_summary.json`。
- batch4 动态调度器已启动：PID **227685**（`branchB_batch4/pipeline.pid`），spec `branchB_batch4.json`；当前 batch3 仍有30 running，所以 batch4 的30个 job 初始为 queued，将在 batch3 释放槽位时逐个启动。
- 状态文件新增 `active_batches=[batch3,batch4]`，`branch_b_stage=batch3_running_batch4_dynamic_fill`；`monitor_branchB.py` 已升级为同时展示多个 active batch 的完整 variant/逐数据集表格。
- 待 batch3/batch4 完成后：用 `analyze_branchB_batch.py` 分别对比 V11；若胜出再整理 V12。


## batch3 结果（2026-12-22 14:17 确认完成）

- 批次：`branchB_batch3_classification_specific_selection`（30/30 success，无失败）
- 对比 V11（10 数据集 seed42）：

| variant | 分类均值 Acc | 回归均值 R² | test 胜/平/负 | 结论 |
| --- | ---: | ---: | ---: | --- |
| V11 | 0.828340 | 0.828044 | — | 基线 |
| cls_logloss | 0.825140 | 0.818977 | 3/1/6 | 均低于 V11 |
| cls_ones | 0.826540 | 0.794159 | 6/1/3 | 分类均值、回归均值仍低于 V11（socmob 退化） |
| cls_familywide_ones | 0.826840 | 0.824228 | 5/1/4 | 均略低于 V11 |

- 结论：batch3 仍无明确优于 V11 的方案，**不命名 V12**；batch4（Skip-CASH）已在动态接续中，待其完成后统一对比。


## batch4 结果（2026-12-22 14:27 确认完成）

- 批次：`branchB_batch4_skip_connection_evidence`（30/30 success，无失败）
- 对比 V11（10 数据集 seed42）：

| variant | 分类均值 Acc | 回归均值 R² | test 胜/平/负 | 结论 |
| --- | ---: | ---: | ---: | --- |
| V11 | 0.828340 | 0.828044 | — | 基线 |
| skip_cash | 0.827160 | 0.795532 | 4/2/4 | 均低于 V11 |
| skip_familywide | 0.825400 | 0.822421 | 3/2/5 | 均低于 V11 |
| skip_cls_ones | 0.827260 | **0.828102** | 4/2/4 | 回归基本持平，但分类 -0.11pp |

- 结论：batch4 仍无明确优于 V11 的方案；四批全部完成均无明确胜者，尚未命名 V12。
- 下一步：需设计 batch5 新思路（不再重复 familywide/skip 小配置扰动），当前 qwen 空闲 30 槽位。
