# 基线对比实验（Baseline Comparison）

本目录提供三个入口，覆盖“CASH-CRS 检索配置筛选”和“多方法基线对比”两条线：

| 文件 | 作用 |
|---|---|
| [`run_cash_crs_configs.py`](run_cash_crs_configs.py) | 批量运行 CASH-CRS 的不同检索配置 |
| [`run_method_comparison.py`](run_method_comparison.py) | 一键运行 RS / BO / HB / AC / CASH-CRS / AMG / LLM-CASH |
| [`aggregate_results.py`](aggregate_results.py) | 汇总逐次结果、排名、统计检验、图表 |
| [`decompose_weight_configs.py`](decompose_weight_configs.py) | 把多结果权重系数文件拆成一个配置一个 JSON |
| [`build_benchmark_catalog.py`](build_benchmark_catalog.py) | 从 `DATA/Benchmark` 生成/校验 35 数据集目录 |
| [`common.py`](common.py) | 三个入口共用的预检、命令构造、断点续跑逻辑 |
| [`configs/`](configs/) | 候选矩阵与多方法对比计划 |
| [`tests/`](tests/) | 聚合与计划校验的 pytest 测试 |
| [`runs/`](runs/) | 每次子进程运行的原始结果（运行后生成） |
| [`results/`](results/) | 每个实验的审计文件与汇总结果（运行后生成） |

所有实验都调用 `Methods/<Method>/run.py` 的统一 CLI，**不修改任何方法实现**。
数据集目录使用 [`Config/datasets_benchmark.yaml`](../../Config/datasets_benchmark.yaml)，
默认包含 35 个 OpenML 基准数据集（21 分类 + 14 回归）。

---

## 0. 先看这里：推荐工作流

```bash
cd <项目根目录>

# 1) 只打印命令，不产生任何目录或结果
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py --dry-run
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py --dry-run

# 2) pilot：20 个代表性数据集（10 分类 + 10 回归），先打通流程
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py

# 3) 汇总
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
    --kind cash-crs --experiment cash_crs_config_comparison
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
    --kind method --experiment method_comparison

# 4) 看完 pilot 结果后，再跑全量 35 个数据集
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --preset all --workers 4
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --preset all --workers 4
```

pilot 的作用是尽早暴露环境、依赖、路径和显存/内存问题；不要一上来就跑全量。
全量实验的耗时随“方法数 × 数据集数 × 种子数”线性增长，建议先用 `--workers`
控制并发，并定期检查 `results/<experiment>/status.json`。

---

## 1. CASH-CRS 检索配置对比

### 1.1 候选矩阵

编辑 [`configs/cash_crs_candidates.yaml`](configs/cash_crs_candidates.yaml) 增删候选。
每个候选必须给出四个核心参数：

```yaml
candidates:
  - name: base_40_50_2_2
    description: 当前稳定配置（锚点）
    retrieval:
      top_k_sim: 40          # 第一阶段保留的相似数据集数
      top_k_config: 50       # 候选配置总数上限
      n_push: 2              # 每个源数据集最多推入的配置数
      algorithm_n_push: 2    # 同一算法最多推入的配置数；null 表示不限制
```

可选的全局默认值：

```yaml
defaults:
  profile: default
  leave_one_out: true        # 检索时排除目标数据集自身
  similarity_decay: 0.1      # 相似度指数衰减；必须 > 0
  timeout_seconds: 7200
```

查看候选矩阵与队列上限：

```bash
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --list-candidates
```

其中“队列上限”为：

```text
min(top_k_config, top_k_sim × n_push)
```

它只是**上界**：`algorithm_n_push`、知识库中可兼容配置的数量、以及
`--budget` 都可能让它更小。实际入队数见推荐文件中的
`diagnostics.queued_count` 和汇总后的 `queue_diagnostics.csv`。

### 1.2 预算

- `--budget-mode fixed`（默认）：所有候选统一跑 `plan.fixed_budget` 个 trial，
  默认 50。适合公平对比，因为每个候选消耗相同的评估预算。
- `--budget-mode full`：每个候选跑到自己的 `top_k_config`。适合观察
  “配置数量本身”带来的收益，但不同候选的预算不同，比较时要说明。

`--budget` 可临时覆盖统一预算；候选自带的 `budget` 字段优先级最高。

### 1.3 运行

```bash
# pilot：plan 中的 20 个数据集 × 12 个候选 × 1 个种子，固定 50 trial
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py

# 指定候选 / 数据集 / 种子
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --candidates base_40_50_2_2,sim50_50_2_2 \
    --datasets ionosphere_59,pol_201 --seeds 42,43

# 全部 35 个数据集，4 个并发
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --preset all --workers 4

# 额外检查知识库冷启动与同名源文件重叠
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --check-kb --audit-source --dry-run
```

默认断点续跑：已成功且存在 final 结果的运行会跳过；`--force` 会新建
`attempt_N`，不会覆盖旧结果。

**后台运行（nohup）**

长实验建议用 `nohup` 启动，避免关闭终端导致进程退出：

```bash
cd <项目根目录>
mkdir -p experiences/4.Baseline_Comparison_Results/logs

nohup python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --plan experiences/4.Baseline_Comparison_Results/configs/cash_crs_similarity_candidates_codefix.yaml \
    --workers 8 --timeout 10800 \
    > experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_codefix.log 2>&1 &
echo $! > experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_codefix.pid
```

查看日志、查询进程、停止进程：

```bash
# 实时日志
tail -f experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_codefix.log

# 查询主进程（方括号避免 grep 命中自身）
ps aux | grep "[r]un_cash_crs_configs"

# 查看某个 PID 的全部子进程
pgrep -P <PID> -a

# 停止：先普通 kill，必要时再 -9
kill "$(cat experiences/4.Baseline_Comparison_Results/logs/run_cash_crs_codefix.pid)"
kill -9 <PID>
```

`kill` 只会终止入口脚本；它派生的 CASH-CRS 子进程会收到终止信号并退出。
如果确认仍有残留，可用 `pkill -f "[C]ASH-CRS/run.py"` 清理。不要误杀
其他实验的进程。

### 1.4 相似度计算方式对比

如果“检索配置”已经固定，但仍不确定第一阶段应该用哪种**相似度**，使用
[`configs/cash_crs_similarity_candidates_codefix.yaml`](configs/cash_crs_similarity_candidates_codefix.yaml)。
该矩阵把所有候选的队列参数固定为 `top_k_sim=100 / top_k_config=50 / n_push=2 /
algorithm_n_push=null`，只改变相似度计算方式。`top_k_config=50` 现在是
**适配后的可执行推荐数**：无法适配的历史配置会被跳过，并由后续排名回填，
不再需要旧 workaround 里的 `top_k_config=150`。

> 历史结果 `cash_crs_similarity_comparison_20x50_pymfe_v2` 由修复前代码产生，
> `queued_count` 只有 9–38；保留它用于对照，不要覆盖。新实验名为
> `cash_crs_similarity_comparison_20x50_codefix`。

| 模式 | 公式 | 排序方向 |
|---|---|---|
| `multi_view` | 六视图分别计算欧氏距离，`exp(-dist/(decay·Dmax))` 后加权求和 | 越大越相似 |
| `weighted_linear_diff` | `composite = intercept + Σ coef·abs(kb - target)` | composite 越小越相似；内部取 `-composite` 后仍按降序排队 |

旧版权重文件通常包含多组模型结果，不能直接作为一个配置加载。先拆解：

```bash
python experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py \
    --include-18th --force
```

输出到 [`Config/assets/weight_configs/`](../../Config/assets/weight_configs/)，
每个文件只含一个 `model_weight_coeff`，并生成 `index.yaml` 记录来源、SHA-256、
`r`、intercept、系数数量与取值范围。`view_stacking` 类型会在拆分时展平为
`linear_weighted_sum`；`same_as` 引用会解析成相同系数。

运行相似度对比：

```bash
# 先看候选与相似度标签（不写盘）
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --plan experiences/4.Baseline_Comparison_Results/configs/cash_crs_similarity_candidates_codefix.yaml \
    --list-candidates

# pilot：20 个数据集 × 13 个候选 × 1 个种子 × 50 trial
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py \
    --plan experiences/4.Baseline_Comparison_Results/configs/cash_crs_similarity_candidates_codefix.yaml \
    --workers 8 --timeout 10800

# 汇总
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
    --kind cash-crs --experiment cash_crs_similarity_comparison_20x50_codefix
```

`config_effect.csv` 与 `summary.md` 的 `similarity` 列会标出每个候选使用的
模式与系数文件；`queue_diagnostics.csv` 额外记录 intercept、系数覆盖率、
`task_type` 补齐来源等审计字段。

**元特征一致性要求**

1. 运行前必须安装 `pymfe==0.4.3`。缺失时信息论与分类复杂度两组共 34 个
   特征会退化为 0，而知识库与归一化缓存是用 pymfe 构建的；对缓存未命中
   的数据集，这会直接扭曲相似度。CASH-CRS 在实时抽取时会发出
   `RuntimeWarning`，`requirements.txt` 已固定该版本。
2. 归一化缓存的 `task_type` 必须与当前任务一致。早期缓存在缺少权威任务
   记录时会按类别基数推断，可能把多分类数据集判成回归（如
   `BachChoralHarmony_4552`，102 类），或把低基数连续目标判成分类（如
   `pol_201`）。CASH-CRS 检测到不一致时会放弃该缓存条目，用正确的分类/
   回归分支从训练集重新抽取；审计 JSON 中可通过
   `cache_miss.cache_rejected_reason == "task_type_mismatch"` 确认。
3. 历史知识库中的 MLP 配置可能把 `n_iter_no_change`、`max_iter`、
   `batch_size` 序列化为浮点数（如 `32.0`）。sklearn 的参数校验只接受
   int，未转换时会在 `fit` 阶段抛 `InvalidParameterError`。构造估计器前
   已把整数值浮点统一还原为 int；非整数浮点保持原样，由 sklearn 明确报错。

**系数版本注意事项**

1. `model_weight_coeff.first_OLS_All_Features.json` 头部的 `r=0.477291`
   来自第 18 次实验，但文件中的 intercept（`-0.1228076`）和系数范围
   （约 ±8）实际是第 20 次拟合；真正第 18 次的 OLS 系数是
   `first_OLS_All_Features_18th`（intercept `-0.0684342`，范围约 ±53）。
   两个版本都已保留，分别对应 `wls_first_OLS_All_Features` 与
   `wls_first_OLS_All_Features_18th`。
2. 历史报告中的好结果（`AvgRealPerf@5≈0.6127`）使用的是 **multi_view**
   相似度，不是 `weighted_linear_diff`。因此矩阵同时保留
   `multi_view_tuned` 与 `multi_view_untuned` 两个对照组。
3. `first_Ridge_Pair_18th` 在源文件中是 `same_as first_Ridge_1_18th`，
   拆分后系数完全相同，保留两者只用于核对拆解过程。
4. `weighted_linear_diff` 需要 `task_type`（0.5=分类，0.0=回归），而 KB
   索引没有该字段；运行时从归一化元特征缓存补齐。目标数据的 `task_type`
   也必须已归一化，否则会明确报错而不是静默使用错误尺度。
5. 系数特征在 KB 中缺失时按旧版语义以 `0.0` 计算；`index.yaml` 中的
   `n_coefficients` 表示系数总数，`coefficient_features_missing_from_kb`
   表示其中确实无法从 KB/缓存取到的特征。

---

## 2. 多方法基线对比

### 2.1 默认方法与本预算

[`configs/comparison_plan.yaml`](configs/comparison_plan.yaml) 中：

| 方法 | 默认 trial | 任务类型 | 说明 |
|---|---:|---|---|
| RS | 50 | 分类 + 回归 | 随机搜索 |
| BO | 50 | 分类 + 回归 | `n_warmup=30`；预算低于 30 会退化成随机 |
| HB | 50 | 分类 + 回归 | 补充基线，默认不启用 |
| AC | 50 | 仅分类 | 回归数据集自动跳过 |
| CASH-CRS | 50 | 分类 + 回归 | 知识库检索队列；最多评估 50 个推荐配置 |
| AMG | 25 | 分类 + 回归 | LLM，默认不启用 |
| LLM-CASH | 25 | 分类 + 回归 | LLM，默认不启用 |

默认只运行 RS / BO / AC / CASH-CRS；HB 需要 `--methods HB` 显式加入。

### 2.2 运行

```bash
# pilot
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py

# 加入 HB
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --methods RS,BO,HB,AC,CASH-CRS

# 全量
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --preset all --workers 4

# LLM 方法：必须同时显式确认成本
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --include-llm --confirm-llm-cost --datasets ionosphere_59 --seeds 42
```

LLM 方法如果没有同时提供 `--include-llm` 和 `--confirm-llm-cost`，会被直接拒绝，
避免误触发付费调用。LLM 运行使用独立的 `--llm-workers`（默认 1），避免并发
触发限流。

**五方法统一预算（RS / BO / AC / AMG / LLM-CASH）**

[`configs/five_method_comparison.yaml`](configs/five_method_comparison.yaml)
把五个方法统一为「验证集评估 50 个配置」，数据集与 CASH-CRS 相似度实验
完全相同（20 个 pilot、种子 42）。50 是当前 CASH-CRS 检索队列
（`top_k_config=50`）的上限，也是不重新生成检索配置时六个方法可共享的
最大预算。

```bash
# 密钥统一由 Config/llm.yaml 指定变量名，值放在 git 忽略的 Config/.env.local
set -a; source Config/.env.local; set +a

nohup python -u experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --plan experiences/4.Baseline_Comparison_Results/configs/five_method_comparison.yaml \
    --methods RS,BO,AC,AMG,LLM-CASH \
    --include-llm --confirm-llm-cost \
    --workers 4 --llm-workers 1 \
    > experiences/4.Baseline_Comparison_Results/logs/run_five_methods_20x50.log 2>&1 &

tail -f experiences/4.Baseline_Comparison_Results/logs/run_five_methods_20x50.log

# 汇总
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
    --kind method --experiment five_method_comparison_20x50
```

预算口径说明：

- 统一的是**评估配置数**（每个配置一次验证集训练与打分），不是 API 调用数；
- AMG 每评估一个配置调用一次 LLM（50 次/数据集），LLM-CASH 每 10 个配置
  查询一次（约 5 次/数据集），论文中应同时报告两种预算；
- AC 只支持分类，10 个回归数据集会进入 `skipped.csv`，不计为失败；
- BO 在 50 预算下为 30 个随机预热 + 20 个 UCB 迭代；若需要更强的 BO，
  应把 `n_warmup` 调低作为敏感性分析，而不是单独提高 BO 的预算；
- 想增加统计功效时优先增加种子或数据集（如 `--seeds 42,43,44`、
  `--preset all`），保持每次运行的评估预算恒为 50。

### 2.3 公平性约定

- 所有方法共用同一个 runner、搜索空间、数据划分与评价指标；
- HPO 只在 validation 上选配置，best config 在 train+validation 上重训，
  test 只评估一次；
- AC 只支持分类，回归数据集会记录到 `skipped.csv`，不计为失败；
- AC 强制 `method_options.allow_target_overlap=false`，脚本会拒绝把它改成 true；
- 局部方法统一 50 trial；LLM 方法统一 25 trial，并在结果表中单独标注；
- 不同方法的预算差异必须在论文/报告中说明，不能只报最好结果。

---

## 3. API key 与敏感信息

AMG / LLM-CASH 的密钥只从环境变量读取：

| 方法 | 环境变量（按优先级） |
|---|---|
| AMG | `AMG_API_KEY` → `DEEPSEEK_API_KEY` → `OPENAI_API_KEY` |
| LLM-CASH | `LLM_CASH_API_KEY` → `DEEPSEEK_API_KEY` → `OPENAI_API_KEY` |

预检只检查变量是否存在，并在 `preflight.json` 中记录**变量名**，不记录值。
命令行、`command.json`、`manifest.jsonl`、日志都不会写入密钥；即使调用方
误传 `--set llm.api_key=...`，`redact_argv` 也会把它替换成 `***`。

`kb_index.pkl` 是受信任的本地 pickle 快照；pickle 反序列化可以执行代码，
因此只加载自己生成或确认过来源的文件，不要从网络下载后直接加载。

---

## 4. 输出目录与文件

```text
runs/<experiment>/
  <method>/[<candidate>/]<dataset>/seed_<seed>/attempt_<N>/
    command.json          # 完整命令（密钥已脱敏）
    stdout.log
    stderr.log
    result/               # 方法原始输出：history、final、recommendation
    done.json             # 状态、耗时、final 路径

results/<experiment>/
  preflight.json          # 数据集/LLM/知识库审计
  plan.json               # 本次实验的配置快照
  specs.json              # 运行规格（候选 × 数据集 × 种子）
  manifest.jsonl          # 每个 attempt 一行，追加写入
  status.json             # 最近一次入口脚本的汇总状态
  aggregate/
    per_run.csv           # 每个成功运行一行：test 指标 + trial 统计
    per_dataset.csv       # 每个 (任务, 数据集, 实体) 对种子取平均 + 排名
    summary.csv           # 每个 (任务, 实体) 的总体表现 + bootstrap CI
    ranking_overall.csv   # 跨任务等权平均排名
    statistics.csv        # 任务内两两 Wilcoxon + Holm 校正
    queue_diagnostics.csv # CASH-CRS 每次运行的检索参数与队列利用率
    config_effect.csv     # CASH-CRS 配置对比：参数 + 排名 + 队列指标
    method_effect.csv     # 多方法对比：summary + 队列指标（CASH-CRS 行）
    failures.csv          # failed / timeout / no_final / error
    skipped.csv           # 因任务类型不兼容而跳过的组合
    summary_excluding_high_duplicates.csv  # 重复行敏感性分析
    summary.md            # 人类可读汇总
    figures/              # 平均 loss 与排名箱线图
```

### 4.1 主指标口径

`score` 是统一的 loss，**越小越好**：

- 分类：`1 - accuracy`；
- 回归：MSE。

由于分类和回归的 loss 量纲不同，**不直接跨任务平均 loss**。
`ranking_overall.csv` 只对“任务内平均排名”做等权平均；这是跨任务比较的
唯一推荐口径。

### 4.2 统计检验

- 统计单位是**数据集**：先对每个数据集内的多个种子取平均；
- 任务内两两配对 Wilcoxon signed-rank 检验；
- 同一任务内的所有配对比较做 Holm 校正；
- 默认至少需要 5 个配对数据集，少于 5 个不检验（`--min-pairs` 可改）；
- bootstrap 置信区间按数据集重采样，默认 2000 次。

pilot 使用 20 个数据集（10 分类 + 10 回归），统计功效明显好于 6 个，
但仍低于全量 35 个；论文中的显著性结论仍以全量实验为准。
如果没有安装 SciPy，`statistics.csv` 为空，`summary.md` 会说明原因。

### 4.3 重复行敏感性

主结果保留基准数据原样，不自动去重。`per_dataset.csv` 会附带
`n_duplicate_rows` 与 `duplicate_rate`；默认把重复率 > 5% 的数据集
（可用 `--dedup-threshold` 调整）排除后重新汇总，写入
`summary_excluding_high_duplicates.csv`。

这是**留一敏感性分析**，不是“在去重数据上重新训练”。如果论文需要严格的
去重实验，应复制数据集、生成新的 catalog 条目并重新运行，不能直接复用
当前结果。已知高重复数据集包括 `seattlecrime6_42496`、`analcatdata_supreme_728`、
`xd6_40693`、`calendarDOW_40663` 等，具体以 catalog 中的
`n_duplicate_rows` 为准。

### 4.4 缺失数据集

某个方法在某个数据集上运行失败或未运行时，该数据集不参与它的平均排名，
但会降低 `n_datasets`。阅读排名时必须同时看 `n_datasets`，不能把
“只跑了 3 个简单数据集的方法”和“跑满 35 个数据集的方法”直接比较。
失败原因见 `failures.csv`。

---

## 5. 断点续跑与结果保护

- 成功判定：进程返回 0 **且** 存在 final 结果；
- 默认跳过已成功的运行；
- 失败/超时/无 final 会新建 attempt 重跑；
- `--force` 也是新建 attempt，旧 attempt 始终保留；
- 汇总时同一 `(method, label, dataset, seed)` 优先选择成功记录，
  多个成功 attempt 取最新 attempt。

因此可以放心地反复运行入口脚本；不会覆盖已有结果。

---

## 6. 常用排查命令

```bash
# 数据集目录自检
python experiences/4.Baseline_Comparison_Results/build_benchmark_catalog.py --check

# 查看方法列表与预算
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py --list-methods

# 查看候选矩阵
python experiences/4.Baseline_Comparison_Results/run_cash_crs_configs.py --list-candidates

# 只跑一个数据集、一个种子、一个 trial，验证端到端
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
    --datasets ionosphere_59 --methods RS --seeds 42 \
    --experiment smoke_test

# 汇总后重点看
column -s, -t < results/<experiment>/aggregate/summary.csv | less -S
cat results/<experiment>/aggregate/summary.md
```

单个运行失败时，按顺序检查：

1. `runs/.../stderr.log`：Python 异常或依赖缺失；
2. `runs/.../command.json`：参数是否与预期一致；
3. `runs/.../done.json`：状态、返回码、耗时；
4. `results/<experiment>/preflight.json`：数据集路径、目标列、任务类型；
5. `failures.csv`：汇总后的失败清单。

---

## 7. 测试

```bash
# 共享配置加载测试
pytest Methods/_tests/test_config_loader.py -q

# 本目录的聚合与计划测试
pytest experiences/4.Baseline_Comparison_Results/tests -q
```

---

## 8. 注意事项

1. **旧结果不可直接比较**：仓库里 97 个数据集上的旧基线数字使用不同数据集、
   不同划分，不能与当前 35 数据集的 benchmark 混在一张表里。
2. **知识库冷启动**：35 个 benchmark 标签与知识库的 344 个数据集键
   没有精确同名或同系列重叠；CASH-CRS 实际是冷启动检索。可用
   `--check-kb` 复核。
3. **同名源文件不等于标签泄漏**：`DATA/SourceDatasets` 中可能有同名 CSV，
   但 benchmark 数据已经过预处理；`--audit-source` 只比较同名文件的
   大小与 SHA-256，用于排查内容重叠，不是自动判定泄漏。
4. **HB 默认不启用**：它是补充基线，是否纳入主表由论文设计决定。
5. **LLM 成本**：LLM 方法只在显式确认后运行；先用一个小数据集和少量种子
   估算单次成本，再决定全量预算。
6. **不要手工改 `manifest.jsonl`**：它是追加写入的审计日志；需要重新汇总
   时直接重跑 `aggregate_results.py`。
