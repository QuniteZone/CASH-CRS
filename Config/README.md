# Config 目录说明

`Config/` 是项目所有运行设置的唯一入口。代码里不再散落数据集路径、预算、
LLM 模型名或检索参数；需要改实验设置时，只改这里。

## 目录结构

```
Config/
├── default.yaml                 # 项目级流水线：知识库、元特征、归一化、检索默认值
├── datasets.yaml                # 数据集目录：名称 → CSV / 目标列 / 指标 / 任务类型
├── llm.yaml                     # LLM 统一接入配置：模型 / api_base / 超时 / 重试 / 密钥变量名
├── .env.local                   # 本地密钥（git 忽略、权限 600，不提交）
├── settings.py                  # 早期 Python 设置（保留兼容，不再新增配置）
├── assets/                      # 只读资产（模型权重系数等）
├── methods/
│   ├── common.yaml              # 所有方法共享的 experiment / paths 默认值
│   ├── rs.yaml                  # 各方法自己的实验设置与 method_options
│   ├── bo.yaml
│   ├── hb.yaml
│   ├── ac.yaml
│   ├── amg.yaml
│   ├── llm_cash.yaml
│   ├── cash_crs.yaml
│   ├── kt_cash.yaml             # 方案 B：检索队列 + 规则表/账本/LLM 第二阶段
│   └── run_all.yaml             # 批量运行计划（跑哪些方法、统一数据集/预算）
└── cash_crs/
    ├── README.md
    └── profiles/
        ├── default.yaml         # 最终配方（2026-10-24 起，唯一维护入口）
        ├── fusion_final.yaml    # default 的别名，保留用于复现最终实验
        ├── fast.yaml            # 快速冒烟：小候选池，仍走 fusion
        ├── wide_recall.yaml     # 宽召回：旧版纯质量排序 + 不限制家族
        ├── budget100.yaml       # 100 次评估预算专用
        ├── fusion_v1..v13.yaml  # 本轮调优对照配方，保留复查
        └── _template.yaml       # 新建 profile 的模板（不参与列表）
```

## 快速启动（按方法）

首次使用先安装依赖（在项目根目录执行）：

```bash
pip install -r requirements.txt
```

下面的命令都在**项目根目录**执行；也可以先 `cd Methods`，再去掉命令中的
`Methods/` 前缀。各入口脚本会自己定位 `_shared` 与项目根目录，不依赖当前
工作目录。

### 各方法启动命令

| 方法 | 启动命令 | 默认数据集 / 预算 |
|------|----------|-------------------|
| RS | `python Methods/RS/run.py` | wine / 50 |
| BO | `python Methods/BO/run.py` | wine / 100 |
| HB | `python Methods/HB/run.py` | iris / 50 |
| AC | `python Methods/AC/run.py` | iris / 10 |
| AMG | `python Methods/AMG/run.py` | wine / 25（付费 API） |
| LLM-CASH | `python Methods/LLM-CASH/run.py` | iris / 25（付费 API） |
| CASH-CRS | `python Methods/CASH-CRS/run.py` | iris_61 / 50 |
| KT-CASH | `python Methods/KT-CASH/run.py` | iris_61 / 50（付费 API） |
| LB-MCTS | `python Methods/LB-MCTS/run.py` | wine / 100（付费 API，可退化为 BO） |

默认值来自 `Config/methods/<method>.yaml`。临时改数据集、预算或种子：

```bash
python Methods/RS/run.py --dataset iris --max-iterations 20
python Methods/BO/run.py --dataset diabetes --max-iterations 40 --seed 7
python Methods/CASH-CRS/run.py --dataset iris_61 --profile fast --max-iterations 10
python Methods/KT-CASH/run.py --dataset iris_61 --max-iterations 20 \
  --set second_stage.ablation=no_llm          # 不调 LLM，用贪心选择
```

### LLM 统一配置与密钥

模型、服务地址、超时、重试和密钥变量名统一写在
[`llm.yaml`](llm.yaml)；AMG、LLM-CASH 与 KT-CASH 通过 `extends` 引用，不再各自重复：

```yaml
# Config/llm.yaml
llm:
  api_key_env: [DEEPSEEK_API_KEY]
method_options:
  model: "deepseek-flash"
  api_base: "https://api.deepseek.com"
  timeout: 300
  max_retries: 3
```

密钥只从环境变量读取，不写进 YAML。本地密钥放在 `Config/.env.local`
（已被 `.gitignore` 忽略，权限 600），启动前加载：

```bash
chmod 600 Config/.env.local          # 首次创建后执行一次
set -a; source Config/.env.local; set +a
```

`Config/.env.local` 的内容形如：

```bash
export DEEPSEEK_API_KEY='...'
```

每次 LLM 查询都会产生费用。正式运行前先用 `--print-config` 确认配置，再用
小预算试跑；只跑本地方法时用 `--methods RS,BO,HB,AC` 过滤批量计划。
`--print-config` 只报告 `api_key_set`，不会打印密钥值。

### 运行前先看有效配置

```bash
python Methods/RS/run.py --print-config
python Methods/BO/run.py --print-config --dataset iris --max-iterations 20
python Methods/CASH-CRS/run.py --list-profiles
python Methods/CASH-CRS/run.py --print-config --profile fast
```

`--print-config` 只打印合并后的配置并退出，不训练模型、不调用 LLM。

### 根目录 CRS 流水线

`Config/default.yaml` 同时驱动 `experiences/2.CRSHyperparameterOptimization/`
下的六阶段 CRS 实验流水线（测试集选取 → 推荐 → 实际运行 → 权重评分 →
权重对比 → 结果分析）：

```bash
python experiences/2.CRSHyperparameterOptimization/run_pipeline.py
python experiences/2.CRSHyperparameterOptimization/run_pipeline.py --force
python experiences/2.CRSHyperparameterOptimization/run_pipeline.py \
  --config Config/default.yaml
```

`--force` 会忽略已完成阶段检测并重跑全部阶段；结果目录由 `default.yaml`
中的 `paths.Experimental_HPO_Results_OutPut` 与 `paths.OutPut_Filename` 决定。
`Methods/` 下的七个方法入口是基线/方法实验的规范入口，与这条 CRS 流水线
相互独立。

## 配置分层

```
默认值（代码）
  < extends 继承链（common.yaml → 方法 YAML）
  < CASH-CRS profile（CASH-CRS / KT-CASH，可覆盖 Config/default.yaml 的检索设置）
  < 命令行参数（--dataset / --max-iterations / --seed ...）
  < --set KEY=VALUE（最后应用，优先级最高）
```

- `extends` 可以是单个路径或路径列表；相对路径以**当前 YAML 文件所在目录**为基准。
- 所有普通字符串路径以**项目根目录**为基准。
- `${ENV_VAR}` 在加载时替换；未设置时保留原样。
- 深度合并规则：映射递归合并，标量/列表整体替换。

## 数据集目录：datasets.yaml

每个数据集一条记录：

```yaml
datasets:
  iris:
    path: "Methods/_data/iris.csv"   # 相对项目根目录
    target: "target"                 # 目标列
    drop_columns: ["species"]        # 需要丢弃的原始标签列
    metric: "accuracy"               # accuracy / f1 / roc_auc / mse / mae / r2 ...
    task_type: "classification"      # classification / regression / auto
```

新增数据集只需在这里加一条；所有方法都能立即用 `--dataset <name>` 选择它。

## 方法配置：methods/*.yaml

以 `bo.yaml` 为例：

```yaml
extends: common.yaml

dataset: wine
max_iterations: 100
config_file_name: "bo_{dataset}"     # 可用 {method} / {dataset}

method_options:                      # 方法专属参数
  n_warmup: 30
  kappa: 2.576
  n_candidate_samples: 10000
```

`method_options` 的键会映射到对应方法的构造函数；各方法可用键见其 YAML 注释
和 `Methods/_shared/baselines/core/config.py` 中的 `build_constructor_options`。

### 各方法参数位置

| 方法 | 配置文件 | 主要参数 |
|------|----------|----------|
| RS | `methods/rs.yaml` | 只有 `max_iterations`、`experiment.seed` 等公共项 |
| BO | `methods/bo.yaml` | `n_warmup`、`kappa`、`n_candidate_samples`、GP 核参数 |
| HB | `methods/hb.yaml` | `n_trials`、`min_budget`、`max_budget`、`n_configs`、`max_ratio` |
| AC | `methods/ac.yaml` | `ga.*`、`priority_theta_ratio`、`rf_n_estimators`、`paths.assets_dir` |
| AMG | `methods/amg.yaml` | `model`、`api_base`、`temperature`、`timeout`、`max_retries`、`one_shot` |
| LLM-CASH | `methods/llm_cash.yaml` | `mode`、`n_configs_per_query`、模型参数、历史池上限 |
| CASH-CRS | `methods/cash_crs.yaml` + profile | 检索参数见 `cash_crs/README.md` |
| KT-CASH | `methods/kt_cash.yaml` + profile + `second_stage` | 检索沿用 profile；第二阶段参数在 `second_stage` 下，见下节 |
| LB-MCTS | `methods/lb_mcts.yaml` | `n_warmup_per_algo`、`warmup_policy`、`c_puct`、`n_candidates`、`local_ratio`、`use_stm`、`use_reflection`、`p_bo_*`、`alternative_mode`、模型参数 |

### 搜索空间裁剪

在任意方法 YAML 中：

```yaml
experiment:
  search_space:
    include: ["random_forest", "xgboost"]   # 只搜索这些算法
    # exclude: ["mlp"]                       # 或者排除；include/exclude 二选一
```

## 统一命令行

所有入口共享同一套参数（`Methods/*/run.py` 只是薄封装）：

```bash
cd Methods

python RS/run.py --help
python RS/run.py --print-config                 # 打印合并后的有效配置
python RS/run.py --dataset diabetes             # 换数据集
python RS/run.py --max-iterations 20 --seed 7   # 临时改预算/种子
python RS/run.py --set method_options.kappa=1.96
python RS/run.py --output-dir /tmp/rs-out       # 换输出目录
```

| 参数 | 作用 |
|------|------|
| `--config PATH` | 使用另一个方法配置文件 |
| `--dataset NAME` | 覆盖 `dataset` |
| `--max-iterations N` | 覆盖预算 |
| `--seed N` | 覆盖随机种子 |
| `--fold N` | 覆盖 `experiment.fold_index` |
| `--metric NAME` | 覆盖评估指标 |
| `--test-size F` | 外层测试集比例 |
| `--validation-size F` | 内层验证集比例（相对 dev 集） |
| `--output-dir PATH` | 结果目录 |
| `--set KEY=VALUE` | 覆盖任意嵌套配置；可重复 |
| `--print-config` | 只打印有效配置并退出 |

CASH-CRS 额外支持：

```bash
python CASH-CRS/run.py --list-profiles
python CASH-CRS/run.py --profile wide_recall
python CASH-CRS/run.py --profile fast \
  --set retrieval.top_k_sim=25 --set retrieval.n_push=3
```

`--set retrieval.*`、`--set meta_features.*`、`--set feature_selection.*`、
`--set normalization.*` 会写入 CASH-CRS profile；`--set paths.*` 同时作用于
方法配置和 profile（如 `paths.results_dir` 改输出目录、`paths.kb_index` 改检索
索引）；其他键写入方法配置。

KT-CASH 同样支持 `--profile` / `--list-profiles`（第一阶段完全复用 CASH-CRS
的检索配方），第二阶段参数单独放在 `second_stage` 下：

```yaml
# Config/methods/kt_cash.yaml
method_options:
  profile: default
  profiles_dir: "Config/cash_crs/profiles"

second_stage:
  rule_table_path: "DATA/Knowledge/kt_cash/v1/rule_table.holdout.json"
  intervals_path: "DATA/Knowledge/kt_cash/intervals.yaml"
  n_initial: 10               # 第一阶段直接评估的检索队列条数
  n_candidates_per_round: 4   # 每轮 = 2 规则 + 1 跨族跳转 + 1 探索
  n_rule_per_round: 2
  n_jump_per_round: 1
  rule_policy: llm            # llm | greedy
  require_llm: true           # true：无 key / LLM 失败直接报错，不静默降级
  ablation: none              # none | no_knowledge | no_llm | shuffle_rules | family_only
```

预算换算：`n_rounds = ceil((budget - n_initial) / n_candidates_per_round)`，
默认 50 = 10 + 10×4。修改 `max_iterations` 后总预算仍会被用满。

```bash
python Methods/KT-CASH/run.py --print-config
python Methods/KT-CASH/run.py --set second_stage.ablation=no_knowledge
python Methods/KT-CASH/run.py --set second_stage.rule_policy=greedy
```

每次运行会在 `recommendation.json` 与 effective-config 快照里写出
`second_stage` 审计块：配额、规则表摘要、LLM 调用次数/失败次数、每轮选择
与最终账本。LLM 只记录 `api_key_set`，不记录密钥值。

## 批量运行

`methods/run_all.yaml` 决定批量计划，各方法参数仍来自各自 YAML：

```yaml
methods: ["RS", "BO", "AC", "AMG", "LLM-CASH"]
dataset: "iris"            # null = 各方法用自己的 dataset
max_iterations: null       # null = 各方法用自己的预算
profile: null              # 仅 CASH-CRS：检索 profile
stop_on_error: false
overrides: []              # 对所有方法生效的 --set
method_overrides: {}       # 只对指定方法生效，如 {BO: ["method_options.kappa=1.96"]}
```

```bash
cd Methods
python _shared/tools/run_all_baselines.py
python _shared/tools/run_all_baselines.py --dataset wine --methods RS,BO
python _shared/tools/run_all_baselines.py --methods RS,BO,HB,AC   # 只跑本地方法
python _shared/tools/run_all_baselines.py --methods CASH-CRS --profile fast
python _shared/tools/run_all_baselines.py --dry-run       # 只打印各方法有效配置
```

默认计划包含 AMG 与 LLM-CASH，会实时调用付费 LLM API；只跑本地方法时用
`--methods RS,BO,HB,AC` 过滤。

## 有效配置快照

每次正式运行会在输出目录写一份
`<config_file_name>.effective-config.yaml`，记录本次实际使用的：

- 方法配置路径与组合后的 `ExperimentConfig`
- 数据集条目、方法参数、构造函数参数
- CASH-CRS profile 及检索参数
- LLM 配置（仅记录 key 是否设置、来源环境变量名，不记录密钥）

复现实验时优先保存这份快照，而不是凭记忆修改 YAML。

## 输出目录与自检

默认输出位置（可在 `methods/common.yaml` 的 `paths` 或命令行 `--output-dir`
修改）：

| 内容 | 默认路径 |
|------|----------|
| 实验结果 | `Methods/_results/outputs/` |
| 日志 | `Methods/_results/logs/` |
| LLM prompt（LLM-CASH / KT-CASH） | `Methods/_results/prompts/` |
| SMAC 运行目录（HB） | `Methods/_results/outputs/smac3/` |

自检命令（不训练模型、不调用 API）：

```bash
python -m pytest Methods/_tests -q -p no:warnings
```

小预算冒烟（本地方法，均在项目根目录执行）：

```bash
python Methods/RS/run.py --dataset iris --max-iterations 2 \
  --output-dir /tmp/cash-smoke/rs
python Methods/BO/run.py --dataset iris --max-iterations 2 \
  --set method_options.n_warmup=2 --set method_options.n_candidate_samples=50 \
  --output-dir /tmp/cash-smoke/bo
python Methods/HB/run.py --dataset iris --max-iterations 2 \
  --output-dir /tmp/cash-smoke/hb
python Methods/AC/run.py --dataset iris --max-iterations 2 \
  --output-dir /tmp/cash-smoke/ac
python Methods/CASH-CRS/run.py --dataset iris_61 --profile fast --max-iterations 2 \
  --output-dir /tmp/cash-smoke/cash-crs
# KT-CASH 的第二阶段默认调 LLM；加 rule_policy=greedy 即可零成本冒烟。
python Methods/KT-CASH/run.py --dataset iris_61 --max-iterations 6 \
  --set second_stage.rule_policy=greedy \
  --output-dir /tmp/cash-smoke/kt-cash
```

LLM 方法冒烟会调用付费 API，确认密钥已设置后再执行：

```bash
python Methods/AMG/run.py --dataset iris --max-iterations 1 \
  --output-dir /tmp/cash-smoke/amg
python Methods/LLM-CASH/run.py --dataset iris --max-iterations 2 \
  --set method_options.n_configs_per_query=2 \
  --output-dir /tmp/cash-smoke/llm-cash
```

`Methods/_tests` 覆盖配置加载、继承链、profile 组合、覆盖优先级与快照脱敏；
失败时先修配置，不要绕过测试直接跑大预算实验。

## 凭据

- Methods 的 API key 只从环境变量读取：`AMG_API_KEY`、`LLM_CASH_API_KEY`、
  `KT_CASH_API_KEY`，或回退到 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`；具体
  候选列表见各方法 YAML 的 `llm.api_key_env`。
- 根目录流水线（`Utils/`、`experiences/`）读取 `default.yaml` 的
  `llm.api_key: "${CASH_LLM_API_KEY}"`，因此需要单独设置
  `export CASH_LLM_API_KEY="..."`。
- 不要把 key 写进 YAML、源码或实验记录；快照会自动脱敏 `api_key`、
  `password`、`secret`、`token` 字段。
- 若 key 曾出现在提交历史中，请先轮换再继续使用。

## 数据集划分

`methods/common.yaml` 默认 `test_size: 0.2`、`validation_size: 0.25`：

```
全部数据 ── 外层 80/20 ──> dev (80%) ── 内层 75/25 ──> train 60% / validation 20%
                                     └─> test 20%（只评估最终选出的一个配置）
```

修改这两个值会同时影响所有方法（除非在单个方法 YAML 或命令行覆盖）。
