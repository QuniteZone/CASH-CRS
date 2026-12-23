# 方案 B（KT-CASH）实现规划

> 对应设计文档：[第二阶段求解CASH问题优化设计方案V3-B方案.md](../%E7%AC%AC%E4%BA%8C%E9%98%B6%E6%AE%B5%E6%B1%82%E8%A7%A3CASH%E9%97%AE%E9%A2%98%E4%BC%98%E5%8C%96%E8%AE%BE%E8%AE%A1%E6%96%B9%E6%A1%88V3-B%E6%96%B9%E6%A1%88.md)
>
> 本文只回答一件事：如果现在开始实现方案 B，代码放哪、每个文件干什么、要改哪些既有入口、配置和数据制品怎么组织、哪些细节会出问题。

---

## 0. 结论先行

| 目标 | 工作量 | 说明 |
| --- | --- | --- |
| 接口冒烟版（只支持随机森林、规则表手写 4 条、不接 LLM） | 0.5–1 个工作日 | 只用来验证 `ask/tell`、合法性、账本、审计，不作为规则表构建范围 |
| 可对比的完整实现（全部 23 个规范族、规则表自动构建、LLM 策略、统一接入） | 5–7 个工作日 | 可以开始跑 3–5 个数据集的先导实验 |
| 论文级（35 个数据集 + 4 组消融 + 多 seed + 敏感性分析） | 再 1.5–2 周 | 主要是跑批、排错和结果分析，不是写代码 |

实现顺序建议：**先规则表，再确定性优化器，最后接 LLM**。没有 LLM 时整条链路仍然可以跑（贪心策略），可以先验证规则、预算、合法性和账本；LLM 只是候选排序器，晚接不会阻塞前面。

### 实现状态（2026-11-04）

P0–P5 已完成，P6 进行中（35 个数据集的 KT-CASH 单方法跑批已启动）。实际落地与本文规划的差异：

| 项 | 规划 | 实际 |
| --- | --- | --- |
| 离线脚本 | `build_rule_table.py`、`derive_intervals.py`、`build_dataset_effects.py`、`validate_rule_table.py`、`preview_rules.py` + README | 只有前两个 + `kt_common.py`；后三个脚本与三个 README 未建 |
| 初始选点 | 按覆盖度选 10 条（同族≤2、至少 2 族） | 按推荐队列顺序取前 10 条 |
| 条件规则 | 延后到 v2 | v1 已产出 38 条 `nr_inst` 条件规则 |
| 自由探索槽 | `free_explore` | 未实现（LLM 只能在池内选） |
| LLM 失败处理 | 带错误重试一次，再降级 | 不重试；`require_llm=true` 直接报错，否则当轮贪心 |
| 配置项 | `llm_cache`、`max_consecutive_llm_failures`、`allow_target_overlap`、`queue_mode` | 均未实现 |

设计口径与实现口径的逐条对照见 [`第二阶段求解CASH问题优化设计方案V3-B方案.md`](../%E7%AC%AC%E4%BA%8C%E9%98%B6%E6%AE%B5%E6%B1%82%E8%A7%A3CASH%E9%97%AE%E9%A2%98%E4%BC%98%E5%8C%96%E8%AE%BE%E8%AE%A1%E6%96%B9%E6%A1%88V3-B%E6%96%B9%E6%A1%88.md) 的"三、实现落地与口径校正"。

本版规划按三条硬约束重写：

1. **离线构建代码放在** `DATA/` **里**，不放在 `tools/`。
2. **运行时以** `CASH-CRS.py` **为底本复制成** `KT-CASH.py`，在检索、元特征、队列、配置适配的基础上改造，不另起一套。
3. **规则表覆盖全部算法族**，不设“只做 8 个主流族”的白名单；数据不足的族输出 `no_rule` 并写明原因，而不是直接不出现。

---

## 1. 三条硬约束与落地方式

### 1.1 离线代码放 `DATA/`

项目里已经有把离线处理脚本放在 `DATA/` 的先例：`DATA/raw_sources/pipelines/2.6.FeatureJsonNormalize.py`。KT-CASH 的规则表构建属于同一类工作——读知识库、产出知识制品，不是运行时依赖。

因此：

```text
DATA/Knowledge/kt_cash/
├── build/                  # 离线代码（提交到 git）
│   ├── build_rule_table.py
│   ├── derive_intervals.py
│   ├── build_dataset_effects.py
│   ├── validate_rule_table.py
│   ├── preview_rules.py
│   └── README.md
├── intervals.yaml          # 参数区间定义（构建期与运行期共用）
└── v1/                     # 制品（小文件提交，大中间产物 gitignore）
```

不放在 `tools/` 的原因：`tools/` 现在按数据来源编号（1.AutoSklearn … 7.OnlinePlatformData），是“数据集采集/处理”流水线；规则表构建是方法知识层的离线产物，和 `DATA/` 更贴近，也便于和制品放在一起版本化。

### 1.2 运行时复制 `CASH-CRS.py`

`Methods/_shared/baselines/hpo/CASH-CRS.py` 已经包含 KT-CASH 需要的绝大部分基础设施：

- 目标数据集元特征抽取与归一化（`_extract_meta_features`、`_normalize_meta_features`）；
- 知识库/索引加载、相似度检索、族覆盖控制；
- 第一阶段推荐队列的构建、适配、合法性与去重；
- `recommendation` / `diagnostics` 审计结构；
- `ask()` 的队列消费模式。

复制为 `Methods/_shared/baselines/hpo/KT-CASH.py` 后，保留这些代码不动，只改四块：

1. 类名 `CASHCRS` → `KTCASH`；
2. `__post_init__` 增加规则表、账本、轮次、LLM 等字段；
3. `ask()` 从“只消费队列”改成“初始 10 条 + 10 轮 × 4 条”的两阶段状态机；
4. `tell()` 从空实现改成“更新当前最佳 + 局部 Δz + 账本”。

复制时先记录底本，再动手改：

```bash
cd Methods/_shared/baselines/hpo
cp CASH-CRS.py KT-CASH.py
git log -1 --format=%H -- CASH-CRS.py   # 写进 KT-CASH.py 文件头
```

这样做的代价是代码分叉：以后 CASH-CRS 修复不会自动进入 KT-CASH。应对方式：

- 在 `KT-CASH.py` 文件头记录底本 commit 和复制日期；
- 第一阶段相关代码尽量不改，只加钩子；改动处统一用 `# KT-CASH:` 注释标记；
- 用契约测试锁住第一阶段队列行为，CASH-CRS 变更后跑一遍 diff 和测试。

### 1.3 规则表覆盖全部算法族

统一搜索空间里的规范族共 23 个（分类 22 个、回归 18 个，并集 23 个）：

```text
adaboost, decision_tree, extra_trees, gradient_boosting,
k_nearest_neighbors, liblinear_svc, libsvm_svc, mlp,
random_forest, ridge, sgd, bernoulli_nb, gaussian_nb,
lda, multinomial_nb, qda, xgboost, lightgbm, catboost,
hist_gradient_boosting, linear_model, passive_aggressive,
elastic_net
```

构建时**遍历这 23 个族**，不设白名单。每个族、每个候选参数都产出一行状态，包括：

- `confirmed` / `tentative`：证据足够，给出方向与效应；
- `no_rule`：证据不足，写明 `reason`（`insufficient_datasets`、`insufficient_records`、`categorical_param`、`zero_variance` 等）；
- `conflicted`：方向或最优区间不稳定。

“23 个族都有规则”不等于“23 个族都给出方向”。实际会有不少族落在 `no_rule`，这是如实记录覆盖边界，而不是把族从表里删掉。`coverage.csv` 必须按 23 个族逐族统计，最终报告里写清楚“有方向规则的族数 / 总族数”。

---

## 2. 目录与文件职责

### 2.1 运行时：`Methods/_shared/baselines/hpo/`

主类保持单文件复制，辅助逻辑收进同名文件夹，避免 `KT-CASH.py` 从 1900 行涨到 3000 行。

```text
Methods/_shared/baselines/hpo/
├── KT-CASH.py           # 由 CASH-CRS.py 复制后改造的主类 KTCASH
└── KT-CASH/
    ├── __init__.py      # 只做导出，不放业务逻辑
    ├── rules.py         # 规则表加载/校验、条件匹配、区间定位、状态过滤
    ├── ledger.py        # 本任务账本 R_T、局部 Δz、收缩、locally_conflicted
    ├── policy.py        # ADJUST / JUMP / VERIFY、合法性与去重
    └── llm.py           # 提示词渲染、call_llm、JSON 解析与修复、审计
```

因为目录名带连字符，不能写 `from baselines.hpo.KT-CASH import rules`。`KT-CASH.py` 内部统一用：

```python
from importlib import import_module

rules = import_module("baselines.hpo.KT-CASH.rules")
ledger = import_module("baselines.hpo.KT-CASH.ledger")
policy = import_module("baselines.hpo.KT-CASH.policy")
llm = import_module("baselines.hpo.KT-CASH.llm")
```

这与现有 `importlib.import_module("baselines.hpo.CASH-CRS")` 的加载方式一致。

`KT-CASH.py` 保留的 CASH-CRS 代码：

- `_extract_meta_features`、`_normalize_meta_features`；
- `_ensure_ready` / 队列构建 / 检索打分 / 配置适配；
- `recommendation`、`diagnostics` 的字段与写法；
- `ask()` 里“从队列取一条并递增位置”的基础逻辑。

`KT-CASH.py` 新增/修改的部分：

- 字段：`rule_table_path`、`n_initial`、`n_rounds`、`n_candidates_per_round`、`n0`、`lambda_shrink`、`llm_*`、`audit_dir` 等；
- `_load_rules()`：启动时加载并校验规则表；
- `_select_initial()`：从第一阶段队列按覆盖度选 10 条；
- `_build_round()`：调用 `KT-CASH/policy.py` 生成候选池，调用 `KT-CASH/llm.py` 排序；
- `tell()`：更新 `SearchState` 和 `Ledger`；
- 审计：在 `recommendation` 下增加 `stage2` 键，记录每轮候选、LLM 选择、规则命中、账本快照。

### 2.2 入口：`Methods/KT-CASH/`

```text
Methods/KT-CASH/
├── run.py               # 与 Methods/CASH-CRS/run.py 同构，只调用 run_method_cli("KT-CASH")
└── README.md            # 运行命令、预算口径、规则表版本、常见问题
```

`run.py` 保持在 20 行以内，不写业务逻辑。

### 2.3 离线构建：`DATA/Knowledge/kt_cash/build/`

```text
DATA/Knowledge/kt_cash/build/
├── build_rule_table.py       # 主入口：读 cash_kb.db → 输出规则表 v1
├── derive_intervals.py       # 从搜索空间 + 知识库实际取值生成候选区间
├── build_dataset_effects.py  # 只生成数据集内曲线，便于调试与断点续跑
├── validate_rule_table.py    # schema、区间合法性、23 族覆盖、泄漏检查
├── preview_rules.py          # 人类可读的规则 dump，便于人工抽查
└── README.md                 # 构建命令、输入快照、已知数据问题
```

脚本通过 `sys.path.insert(0, "Methods/_shared")` 复用 `canonical_algorithm`、`adapt_configuration`、`build_search_space`、`get_all_model_names`，**不复制**这些映射表。

### 2.4 配置

```text
Config/methods/kt_cash.yaml             # 方法配置：预算、初始条数、轮次、LLM 参数
DATA/Knowledge/kt_cash/intervals.yaml   # 参数区间定义（构建期与运行期共用）
Config/kt_cash/README.md                # 规则表版本、区间来历、修改注意事项
```

`intervals.yaml` 放在 `DATA/Knowledge/kt_cash/` 下，和规则表一起版本化；它是知识定义的一部分，不是方法运行参数。运行时配置只引用路径和版本。

### 2.5 制品：`DATA/Knowledge/kt_cash/v1/`

```text
DATA/Knowledge/kt_cash/v1/
├── manifest.json            # 构建快照：KB 路径/sha256、行数、时间、代码 commit、阈值、区间版本
├── rule_table.csv           # 人读版，一行一条规则
├── rule_table.json          # 运行时版，含 evidence / buckets / condition
├── rule_table.holdout.json  # 排除 35 个基准数据集后的版本（运行时默认用这个）
├── dataset_effects.csv      # 每个 (dataset, family, param) 的效应量与最优区间
├── coverage.csv             # 23 个族逐族的规则数、状态比例、no_rule 原因
├── build_config.yaml        # 本次构建实际使用的阈值与过滤条件快照
├── README.md                # 版本说明、已知偏差、复现命令
└── intermediate/            # 逐数据集曲线、解析缓存；体积大，gitignore
```

`rule_table.json` 和 `rule_table.holdout.json` 的 schema 完全一致，只有数据集范围不同。运行时默认读 holdout，避免目标数据集自己的历史记录进入规则表。

### 2.6 实验：`experiences/5.KT_CASH_Results/`

```text
experiences/5.KT_CASH_Results/
├── README.md                # 实验目的、预算口径、与 4... 的关系
├── configs/                 # 先导实验与消融的 plan YAML
├── analysis/                # 汇总脚本与结果 CSV
├── runs/                    # 原始运行目录（gitignore）
└── logs/                    # 运行日志（gitignore）
```

先导实验只跑 3–5 个数据集；35 个数据集的正式实验等先导通过后再开。

### 2.7 测试：`Methods/_tests/`

```text
Methods/_tests/
├── test_kt_cash_contract.py   # 与统一 runner 的契约：5 次预算、StopIteration、审计文件
├── test_kt_cash_rules.py      # 加载/校验/条件匹配/区间定位/23 族覆盖
├── test_kt_cash_ledger.py     # 收缩公式、locally_conflicted
└── test_kt_cash_policy.py     # ADJUST/JUMP/VERIFY、合法性、去重、候选不足时的填充
```

沿用现有 `unittest` 风格，不引入 pytest。

---

## 3. 需要改动的既有文件

KT-CASH 不是“新增一个目录就能跑”，统一框架里有 5 个必须改的点。

| 文件 | 改动 | 不改的后果 |
| --- | --- | --- |
| `Methods/_shared/baselines/hpo/__init__.py` | `_ALIASES` 增加 `kt-cash`/`kt_cash`/`ktcash`；`load_hpo_method` 增加 `kt_cash_options` 参数和 `KT-CASH` 分支（`importlib.import_module("baselines.hpo.KT-CASH")`） | 工厂找不到方法 |
| `Methods/_shared/baselines/core/config.py` | `_METHOD_ALIASES`、`_CONFIG_SLUGS` 增加 KT-CASH；`build_constructor_options` 增加分支；`run_method_cli` 增加 `kwargs["kt_cash_options"]`；`configure_llm_module` 增加 KT-CASH 分支 | `--set` 参数丢失、LLM 密钥和模型配置不生效、审计快照缺字段 |
| `Methods/_shared/baselines/core/config.py` | `run_method_cli` 里 `method_name in {"AMG","LLMCASH"}` 改为包含 `KT-CASH` | 不调用 `configure_llm_module`，提示词里没有模型名或直接报缺少 key |
| `Methods/_shared/baselines/evaluation/runner.py` | `StopIteration` 白名单加入 `kt-cash`（约 78–84 行） | 预算用尽或候选耗尽时抛异常，整个 run 失败 |
| `Methods/_shared/baselines/evaluation/runner.py` | 审计文件保存分支加入 KT-CASH（现在只为 CASH-CRS 写 `recommendation.json`） | 无法核对每个候选来自哪条规则、LLM 原始回复是什么 |

因为 KT-CASH 是 CASH-CRS 的复制件，**不需要**再给 `CASH-CRS.py` 加队列访问器；队列构建代码已经在 KT-CASH 内部。

另外两处非代码改动：

- `Config/README.md` 的方法列表增加 KT-CASH，说明预算和规则表版本。
- `.gitignore` 增加 `/DATA/Knowledge/kt_cash/v1/intermediate/`、`/DATA/Knowledge/kt_cash/cache/`、`/experiences/5.KT_CASH_Results/runs/`、`/experiences/5.KT_CASH_Results/logs/`。`DATA/Knowledge/kt_cash/build/` 是代码，要提交。

### 3.1 关于 `METHOD_REGISTRY`

`experiences/4.Baseline_Comparison_Results/common.py` 的 `METHOD_REGISTRY` 决定统一跑批能否调用某个方法。两种做法：

- **推荐**：在 `4.../common.py` 增加一条 `KT-CASH`（`kind: "llm"`），但跑批时用 `--methods KT-CASH` 且显式指定输出目录到 `experiences/5.../runs/`，不改 `4...` 的任何结果文件。
- **备选**：在 `experiences/5.../` 下新建一个 `common.py`，import 并扩展 registry，完全不碰 `4...`。

如果统一 runner 的输出目录不能从命令行改，就先做备选，避免把新结果混进冻结目录。这一点在动手前要确认 `run_method_comparison.py` 的 `--output-root`/`--runs-dir` 参数。

---

## 4. 配置与制品细节

### 4.1 `Config/methods/kt_cash.yaml` 草案

```yaml
extends:
  - common.yaml
  - ../llm.yaml

dataset: scene_312
max_iterations: 50
config_file_name: "kt_cash_{dataset}"

method_options:
  # 规则表：默认使用排除基准数据集后的版本
  rule_table: "DATA/Knowledge/kt_cash/v1/rule_table.holdout.json"
  rule_table_version: "v1"
  intervals: "DATA/Knowledge/kt_cash/intervals.yaml"

  # 预算结构
  n_initial: 10
  n_rounds: 10
  n_candidates_per_round: 4
  n_rule_candidates: 2
  n_jump_candidates: 1
  n_explore_candidates: 1

  # 账本与收缩
  n0: 3                 # 离线先验强度
  min_local_obs: 3      # 少于 3 条只比较原始指标符号
  lambda_shrink: 3      # λ ∈ [3, 5]

  # 第一阶段队列
  queue_mode: "internal"          # internal：复用复制进来的检索队列；json：读预生成队列
  queue_path: null
  queue_profile: "Config/cash_crs/profiles/default.yaml"

  # LLM
  temperature: 0.2
  max_tokens: 1600
  save_prompt: true
  llm_cache: true

  # 安全阀
  require_llm: true
  max_consecutive_llm_failures: 2
  allow_target_overlap: false
```

`max_iterations: 50` 与设计文档一致。`common.yaml` 里的 `seed: 42`、`test_size`、`validation_size`、`runtime.model_threads` 自动继承。

### 4.2 `DATA/Knowledge/kt_cash/intervals.yaml`

规则表覆盖 23 个族，区间定义也必须覆盖 23 个族。手写容易漏，建议用 `derive_intervals.py` 从“搜索空间合法范围 + 知识库实际扫描档位”自动生成候选，再人工冻结。

```yaml
version: "v1"
families:
  random_forest:
    max_depth: [5, 8, 16]          # 区间：<=5, 6-8, 9-16, >16
    min_samples_leaf: [5, 9, 14, 20]
    n_estimators: [18, 56, 170, 512]
  xgboost:
    max_depth: [5, 8, 16]
    learning_rate: [0.03, 0.1, 0.3]
    n_estimators: [100, 300, 800]
  libsvm_svc:
    C: [0.1, 1, 10, 100]
    gamma: [0.001, 0.01, 0.1, 1]
  ...
```

约定：

- 列表是**上边界**，最后一个区间是 `> 最后一个边界`；边界值本身归入左侧区间。
- 边界来自知识库实际扫描档位，不做等距切分；如果某族在知识库里只有少数几个取值，就按实际取值分桶，不强凑 3–5 档。
- 运行时“推进一档”取目标区间的代表值：优先取该区间内知识库出现次数最多的值，其次取区间中点并就近取整，最后用 `ConfigurationSpace` 校验。
- 类别型参数（如 `max_features` 的 `sqrt`/`log2`）不进入方向规则，v1 记为 `no_rule`，`reason: categorical_param`。

### 4.3 规则表 manifest

`manifest.json` 至少包含：

```json
{
  "version": "v1",
  "built_at": "2026-11-XXT...",
  "code_commit": "...",
  "kb_path": "DATA/Storage/cash_kb.db",
  "kb_sha256": "...",
  "kb_records": 3713199,
  "families_total": 23,
  "families_with_direction": 0,
  "families_without_direction": 23,
  "thresholds": {"confirmed_support": 5, "confirmed_consistency": 0.8, "confirmed_effect": 0.2},
  "interval_version": "v1",
  "excluded_datasets": ["scene_312", "..."],
  "counts": {"confirmed": 0, "tentative": 0, "no_rule": 0, "conflicted": 0}
}
```

没有 manifest 的规则表，运行时直接拒绝加载。

---

## 5. 规则表构建的具体做法

### 5.1 读知识库

- `DATA/Storage/cash_kb.db` 只有一个表 `kv_store(key, value)`，`value` 是 JSON。
- 用 `rowid` 分块流式读取，每块 5000–10000 条，避免 371 万条一次性进内存。
- 每条只取：`Knowledge_ID`、`Dataset_Meta_Info.Name`、`Dataset_Meta_Info.Meta_Features.Explicit`、`Algorithm_Configuration.Algorithm`、`Algorithm_Configuration.Hyperparameters`、`Performance_Outcomes.Config_Quality`、`Performance_Outcomes.Original_Metric`、`Source`。
- 磁盘上建一个 `intermediate/records.parquet` 缓存，后续调阈值不用重读 DB。该文件 gitignore。

### 5.2 规范化与过滤

1. `canonical_algorithm(raw_name, source)` 得到规范族；保留全部 23 个规范族，不做族白名单过滤。
2. 用 `adapt_configuration(algorithm, params, source, n_features=None, task_type=...)` 把参数映射到统一搜索空间；只保留目标参数被**显式映射**的记录，`projected` 填充的记录单独计数，不参与效应估计。
3. `Config_Quality` 缺失或非有限的记录丢弃。
4. 同一数据集在多个来源重复出现时，按 `(dataset, family, config_hash)` 去重；`Source` 保留在证据里，用于去来源复算。
5. 未知族（映射不到 23 个规范族）单独计数，写入 `coverage.csv` 的 `unmapped` 行，不静默丢弃。

### 5.3 数据集内效应

对每个 `(dataset, family, param)`：

- 按 `intervals.yaml` 分桶；
- 计算该族在该数据集上的 `μ, σ`（`Config_Quality`）；
- 每个桶取 `z` 均值；
- 效应量 = 高侧桶均值 − 低侧桶均值（按记录数加权），方向由“高侧/低侧”定义决定；
- 记录最优桶、各桶记录数、总记录数。

过滤门槛（先冻结，再做敏感性）：

- 该 `(dataset, family)` 记录数 ≥ 100；
- 参与比较的两个桶各 ≥ 20 条；
- `σ > 0`。

某个族在大多数数据集上达不到门槛时，不影响其他族；该族最终输出 `no_rule`，原因写 `insufficient_records`。

### 5.4 跨数据集汇总

- 方向：各数据集效应符号的多数侧；没有多数（正负接近 50/50）则 `conflicted`。
- 强度：跨数据集效应中位数，不用均值。
- 支持数：可计算数据集数。
- 一致率：与全局方向同号的数据集比例。
- 去来源复算：依次去掉一个 `Source` 重算，方向是否翻转，结果写入 `source_robust`。
- 条件规则：仅当“不同数据集的最优桶确实变化”且可计算数据集 ≥ 20 时拟合；用单层决策树在元特征上找分裂点，要求分裂后两侧各 ≥ 5 个数据集且方向一致。v1 建议**先不生成条件规则**，全部输出无条件规则，把条件作为 v2 的增量；这样能先验证主链路。

### 5.5 状态判定

阈值先按设计文档冻结：

```text
confirmed : support >= 5 且 consistency >= 0.80 且 |effect_z| >= 0.20
tentative : support 3-4，或 consistency 0.60-0.80，或 |effect_z| < 0.20
no_rule   : 可计算数据集不足
conflicted: 无多数方向，或最优桶分散
```

每个族、每个候选参数都要落一行状态；`no_rule` 必须带 `reason`。阈值写进 `build_config.yaml` 和 `manifest.json`，运行时只读 status，不重新判定。

### 5.6 23 族覆盖报告

`coverage.csv` 至少包含：

```text
family, params_considered, params_with_direction, confirmed, tentative,
no_rule, conflicted, datasets_available, records_total, no_rule_reasons
```

报告要能直接回答三个问题：

1. 23 个族里，哪些族有 `confirmed` 方向？
2. 没有方向的族，是因为记录少、取值单一，还是参数是类别型？
3. 有方向的族里，支持数据集数分布如何？

### 5.7 泄漏检查

这是必须做的一步：

- 读 `Config/datasets_benchmark_v2.yaml` 的 35 个数据集；
- 用 `openml_id` / `openml_name` / 名称前缀三种方式匹配知识库里的数据集名；
- 生成 `rule_table.holdout.json`，把匹配到的数据集整体排除；
- `validate_rule_table.py` 断言 holdout 中不包含任何基准数据集；
- 如果匹配不上（命名差异），输出 `unmatched_benchmark_datasets.csv`，人工确认后再决定是否可用。

如果暂时不做 holdout，结果只能作为“上界”汇报，不能声称无泄漏。

---

## 6. 运行时状态机

### 6.1 初始化

`KTCASH.__init__` / `_ensure_ready` 做五件事：

1. 复用复制进来的检索初始化：加载知识库/索引，抽取并归一化目标元特征；
2. 加载规则表，校验 manifest 和 schema；
3. 构建第一阶段队列（`queue_mode=internal` 时直接复用 `_build_queue`；`json` 时读预生成文件）；
4. 从队列里按覆盖度选 `n_initial=10` 条：同一族最多 2 条、至少覆盖 2 个族，优先不同来源；
5. 初始化 `SearchState` 和 `Ledger`。

### 6.2 `ask()` / `tell()`

`ask()` 是一个小型状态机：

```text
if 初始阶段未完成:
    return 下一条初始配置
if 当前轮缓冲为空:
    if 已用预算 >= max_iterations: raise StopIteration
    生成一轮候选（4 条），放入缓冲
if 缓冲为空:
    raise StopIteration
return 缓冲.pop(0)
```

`tell()` 做四件事：

1. 写入 `SearchState`：配置、cost、status、来源 `rule_id`/`queue_index`；
2. 成功且 cost 更优时更新当前最佳；失败不更新；
3. 计算本任务局部 Δz（同族、同指标；不足 3 条只记符号）；
4. 更新 `Ledger`：`n_use`、`mean_local_delta`、`sign_agree`、`last_signs`；连续两次反号标 `locally_conflicted`。

### 6.3 一轮候选的生成

推荐做法：**先由确定性代码生成一个合法候选池，再让 LLM 从中选 4 条并排序**，而不是让 LLM 直接写完整配置。

理由：

- 合法性由 `ConfigurationSpace` 保证，LLM 不会因为写错取值范围浪费一轮；
- 每条候选天然带 `rule_id`/`queue_index`，审计链完整；
- LLM 仍然保留“选哪条、先试哪条”的决策权，符合设计文档中“LLM 做候选决策”的定位；
- 如果 LLM 想给出一条池外的探索配置，单独留一个 `free_explore` 槽位，由代码校验后接受。

候选池构成：

- 规则驱动：对当前族每条 `confirmed` 且未到位的规则，生成“推进一档”的配置；不足 2 条时用 `tentative` 补；
- 跨族跳转：从第一阶段队列里找尚未覆盖的族，取该族最佳入口；
- 探索：当前族内随机一个未试过的参数档位，或池外自由配置；
- 去重：按规范化配置哈希去掉已评估过的。

LLM 返回后，代码再检查一次：动作类型、`rule_id` 是否存在、配置是否合法、是否重复。任何一项失败，记录原因并顺延下一条候选；**不静默替换成随机配置**。

### 6.4 预算与停止

- 总预算 50 = 初始 10 + 10 轮 × 4；
- 失败试次计入预算（与设计文档一致）；
- 预算在一轮中途耗尽时，不启动剩余候选；
- 连续 2 次 LLM 调用失败或解析失败，降级为贪心策略并记录 `fallback_reason`；
- 达到 `max_iterations` 或候选池为空时 `StopIteration`。

---

## 7. LLM 接口

- 复用 `Methods/_shared/baselines/core/llm_client.py` 的 `call_llm()` 和 `extract_json()`，不新写 HTTP 客户端。
- 模型、`api_base`、超时、重试从 `../llm.yaml` 继承；密钥只从 `DEEPSEEK_API_KEY` 读。
- 提示词存 `Methods/_results/prompts/kt_cash/`（已 gitignore），每次调用一个文件，文件名带 `dataset/round/hash`。
- 建议的返回 schema：

```json
{
  "selected": [
    {"candidate_id": "c1", "reason": "...", "question": "..."},
    {"candidate_id": "c2", "reason": "...", "question": "..."},
    {"candidate_id": "c3", "reason": "...", "question": "..."},
    {"candidate_id": "c4", "reason": "...", "question": "..."}
  ]
}
```

`candidate_id` 指向代码生成的候选池；LLM 不需要重复完整配置。若允许自由探索，增加 `free_explore: {"family": "...", "params": {...}, "reason": "..."}`。

- 解析失败处理：剥代码围栏 → `extract_json` → schema 校验 → 带错误信息重试一次 → 仍失败则贪心降级。所有原始回复写入审计文件。

---

## 8. 测试与验收

### 8.1 单元测试

- `KT-CASH/rules.py`：缺字段、版本不匹配、条件不命中、区间边界值、`status` 过滤、23 族覆盖完整性。
- `KT-CASH/ledger.py`：`n=0` 时等于离线效应；`n` 增大时向局部均值收缩；连续两次反号触发 `locally_conflicted`。
- `KT-CASH/policy.py`：已到位的规则不生成移动；所有候选通过 `ConfigurationSpace` 校验；重复配置被剔除；候选不足时用探索补齐。

### 8.2 契约测试

用一个假 LLM（固定返回 JSON）跑 `iris`，`max_iterations=5`：

- `history` 长度 = 5；
- 每次 `ask()` 返回的配置合法；
- `tell()` 后账本有记录；
- 审计文件存在且包含每个候选的 `rule_id`/`queue_index`；
- 与 CASH-CRS 的第一阶段队列契约保持一致（同一 seed、同一 profile 下前 10 条队列项相同）。

### 8.3 集成测试

- 1 个分类 + 1 个回归，`max_iterations=50`，真实 LLM；
- 断言：无非法配置、无重复配置、预算不超、`StopIteration` 被 runner 正确吞掉、最终测试集结果写出。

验收标准：以上三类测试全绿，才算“实现完成”。

---

## 9. 先导实验

- 数据集：2 个分类（如 `scene_312`、`students-dropout`）+ 3 个回归（如 `seoul-bike`、`appliances-energy`、`concrete_compressive_strength_44959`）；
- 方法：KT-CASH、CASH-CRS、RS；同 seed、同 50 次预算；RS 取前 50 次；
- 指标：测试集分数、best-so-far 曲线、达到最优所需评估数、LLM 调用次数/token、非法候选率、重复候选率、规则命中率；
- 产出：`experiences/5.KT_CASH_Results/analysis/pilot_summary.csv` + 一页问题清单。

预计耗时：每数据集 50 次训练 + 10 次 LLM 调用；LLM 单次 5–20 秒，总计约 3–8 分钟/数据集。5 个数据集半天内可完成。

---

## 10. 分阶段排期

| 阶段 | 内容 | 预计 | 产出 | 状态 |
| --- | --- | --- | --- | --- |
| P0 | 复制 `CASH-CRS.py` → `KT-CASH.py`，改类名/注册/配置，契约测试（假 LLM） | 0.5–1 天 | 能跑 5 次预算的空壳 | 完成 |
| P1 | `derive_intervals.py` + 23 族区间冻结 | 0.5–1 天 | `intervals.yaml` + 取值覆盖报告 | 完成 |
| P2 | 规则表构建 v1（23 族、无条件规则、holdout、覆盖报告） | 1.5–2 天 | `rule_table.json` + `coverage.csv` | 完成（含 38 条条件规则） |
| P3 | 确定性优化器（初始队列、ADJUST/JUMP、账本、贪心） | 1–1.5 天 | 无 LLM 也能跑完 50 次 | 完成 |
| P4 | LLM 策略、提示词、解析、审计 | 1 天 | 候选由 LLM 排序 | 完成 |
| P5 | 统一接入、先导 5 数据集、修问题 | 1 天 | 先导结果表 + 问题清单 | 完成（2026-11-03） |
| P6 | 35 数据集 + 4 组消融（可选，论文级） | 3–5 天 | 正式结果 | 进行中：35 数据集单方法跑批已启动；消融与多种子未开始 |

P0–P5 合计 5.5–7.5 天，与前面的 5–7 天估计基本一致。

---

## 11. 动手前需要定的 6 个决策

| \# | 决策 | 选项 | 建议 |
| --- | --- | --- | --- |
| 1 | 方法名 | `KT-CASH` / `KT-CASH-B` | 用 `KT-CASH`，内部 `variant: B`；方法名不带方案字母，后续换方案不用改注册表 |
| 2 | LLM 输出 | 自由生成完整配置 / 从合法候选池选择 | **从候选池选择**，另留一个自由探索槽；合法性由代码保证 |
| 3 | 规则表是否排除基准数据集 | 排除 / 不排除 | **排除**，默认用 `rule_table.holdout.json`；不排除只能当上界 |
| 4 | 条件规则 v1 是否启用 | 启用 / 延后 | **延后到 v2**；v1 先验证无条件规则和主链路 |
| 5 | 稀疏族的处理 | 只输出有方向的族 / 所有族都出现 | **所有族都出现**；稀疏族输出 `no_rule` 并写明原因，覆盖边界如实报告 |
| 6 | 预算口径 | 50 次仅第二阶段 / 含第一阶段检索 | 仅第二阶段评估计入 50 次；检索不算评估，但记录检索耗时 |

另外两个需要确认的细节：

- `nr_inst` **封顶 1 万行**：知识库元特征的行数上限是 10000，大于 1 万的基准数据集在条件规则里无法区分。v1 不做条件规则，所以不阻塞；v2 要么重算原始行数，要么放弃行数条件。
- `Config_Quality` **与在线指标不同尺度**：离线用 `Config_Quality`，在线只有 `1 - cost`。两者都是越高越好，但数值尺度不同；局部 Δz 只用于同任务内排序，不能和离线 `effect_z` 直接相加，收缩公式里只借用其方向与相对大小。这一点要在实现注释和论文里写清楚。

---

## 12. 主要风险

| 风险 | 表现 | 应对 |
| --- | --- | --- |
| 复制代码分叉 | CASH-CRS 后续修复无法自动进入 KT-CASH | 文件头记录底本 commit；第一阶段代码只加钩子；契约测试锁行为 |
| 23 族规则表稀疏 | 多数族是 `no_rule`，看起来“没做出来” | 用 `coverage.csv` 如实报告“有方向族数 / 23”，并把原因分类 |
| 规则表构建慢 | 371 万条 JSON 解析 20 分钟以上 | 分块 + parquet 缓存；构建一次，运行时不碰 DB |
| 数据集名对不上 | holdout 没排除干净，结果有泄漏 | 三种匹配方式 + 未匹配清单人工确认 |
| 参数名/取值不统一 | 构建期分桶和运行期配置对不上 | 构建期统一走 `adapt_configuration`，运行期统一走 `ConfigurationSpace` |
| LLM 返回不合法 JSON | 一轮候选为空 | 严格 schema + 重试一次 + 贪心降级 + 审计 |
| 候选重复 | 50 次预算被浪费 | 规范化配置哈希去重；已评估配置引用结果不重训 |
| 规则方向与实测相反 | 越调越差 | 账本收缩 + `locally_conflicted` + 每轮 1 条探索 |
| 分类任务过拟合验证集 | 验证分高、测试分低 | 分类以族级分配为主，族内只做单档移动 |
| 预算口径不一致 | 与基线不可比 | 同时报告“对齐 50 次”和“全预算”两套结果 |

---

## 13. 接口冒烟版（只用于验证，不是构建范围）

如果只想先看到东西跑起来，可以先用一个更小的版本验证接口：

- 只加载 `random_forest` 的规则；
- 规则表手写 4 条（`max_depth`、`min_samples_leaf`、`n_estimators`、`max_features`）；
- 不做 LLM，固定“取第一条未到位规则”；
- 初始 10 条直接用 CASH-CRS 队列，不按覆盖度重排；
- 跑 `iris`，50 次预算，确认 `ask/tell`、合法性、账本、审计都通。

这一刀大约半天，能把接口风险全部暴露出来；之后再逐块替换成 23 族规则表、覆盖度选点和 LLM 策略。**正式交付的规则表不以这个冒烟版为准。**