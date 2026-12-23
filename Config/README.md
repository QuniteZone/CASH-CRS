# Config 目录说明

`Config/` 是项目运行设置的统一入口：数据集路径、预算、LLM 模型、检索参数与预处理策略均在这里配置，不散落在方法代码中。

## 目录结构

```
Config/
├── default.yaml                 # 项目级配置：知识库、元特征、归一化、检索默认值
├── datasets.yaml                # 默认数据集目录（名称 → CSV / 目标列 / 指标 / 任务类型）
├── datasets_benchmark.yaml      # 35 数据集基准目录（历史实验）
├── datasets_benchmark_v3.yaml   # 30 数据集 Benchmark V3 目录（当前论文实验）
├── llm.yaml                     # LLM 统一接入配置：模型 / api_base / 超时 / 重试 / 密钥变量名
├── .env.local                   # 本地密钥（应由 git 忽略，不提交）
├── settings.py                  # 早期兼容设置（不再新增配置项）
├── assets/                      # 只读资产（模型权重系数等）
├── methods/
│   ├── common.yaml              # 所有方法共享的 experiment / paths 默认值
│   ├── krg_cash.yaml            # KRG-CASH（标准 100 次协议 + MFAP）
│   ├── rs.yaml                  # 六基线
│   ├── bo.yaml
│   ├── ac.yaml
│   ├── amg.yaml
│   ├── llm_cash.yaml
│   ├── lb_mcts.yaml
│   ├── hb.yaml                  # 补充基线
│   └── run_all.yaml             # 批量运行计划
└── cash_crs/
    ├── README.md
    └── profiles/
        └── krg_cash.yaml        # KRG-CASH 检索 profile（冻结副本）
```

## 快速启动

首次使用先安装依赖（在项目根目录执行）：

```bash
pip install -r requirements.txt
```

下面的命令都在项目根目录执行；也可以先 `cd Methods`，再去掉 `Methods/` 前缀。各入口脚本会自己定位 `_shared` 与项目根目录。

### 各方法启动命令

| 方法 | 启动命令 | 默认配置 |
|---|---|---|
| KRG-CASH | `python Methods/KRG-CASH/run.py` | `krg_cash.yaml`，预算 100，MFAP |
| RS | `python Methods/RS/run.py` | `rs.yaml` |
| BO | `python Methods/BO/run.py` | `bo.yaml` |
| HB | `python Methods/HB/run.py` | `hb.yaml`（补充基线） |
| AC | `python Methods/AC/run.py` | `ac.yaml`（仅分类） |
| AMG | `python Methods/AMG/run.py` | `amg.yaml`（LLM） |
| LLM-CASH | `python Methods/LLM-CASH/run.py` | `llm_cash.yaml`（LLM） |
| LB-MCTS | `python Methods/LB-MCTS/run.py` | `lb_mcts.yaml`（LLM） |

默认值来自 `Config/methods/<method>.yaml`。临时修改数据集、预算或种子：

```bash
python Methods/KRG-CASH/run.py --dataset iris_61 --profile krg_cash --max-iterations 100
python Methods/RS/run.py --dataset iris --max-iterations 20
python Methods/BO/run.py --dataset diabetes --max-iterations 40 --seed 7
python Methods/KRG-CASH/run.py --print-config
```

完整论文主实验与 MFAP 消融请使用一键脚本（30 数据集 × 3 seeds × 100）：

```bash
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_mfap_ablation.sh
```

## 配置分层

```
默认值（代码）
  < extends 继承链（common.yaml → 方法 YAML）
  < 检索 profile（仅 KRG-CASH，可覆盖 Config/default.yaml 的检索设置）
  < 命令行参数（--dataset / --max-iterations / --seed ...）
  < --set KEY=VALUE（最后应用，优先级最高）
```

- `extends` 可以是单个路径或路径列表；相对路径以当前 YAML 文件所在目录为基准。
- 所有普通字符串路径以项目根目录为基准。
- `${ENV_VAR}` 在加载时替换；未设置时保留原样。
- 深度合并规则：映射递归合并，标量/列表整体替换。

## 数据集目录

`datasets.yaml` / `datasets_benchmark_v3.yaml` 中每个数据集一条记录：

```yaml
datasets:
  iris:
    path: "Methods/_data/iris.csv"   # 相对项目根目录
    target: "target"                 # 目标列
    drop_columns: ["species"]        # 需要丢弃的原始标签列
    metric: "accuracy"               # accuracy / f1 / roc_auc / mse / mae / r2 ...
    task_type: "classification"      # classification / regression / auto
```

新增数据集只需在对应 YAML 中加一条，所有方法均可通过 `--dataset <name>` 使用。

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

`method_options` 的键会映射到对应方法的构造函数。各方法可用键见其 YAML 注释与 `Methods/_shared/baselines/core/config.py` 中的 `build_constructor_options`。

### 各方法参数位置

| 方法 | 配置文件 | 主要参数 |
|---|---|---|
| KRG-CASH | `methods/krg_cash.yaml` + `cash_crs/profiles/krg_cash.yaml` + `second_stage` | 检索 profile、MFAP、30+14×5 预算、知识层渲染、生成与修复参数 |
| RS | `methods/rs.yaml` | `max_iterations`、`experiment.seed` 等公共项 |
| BO | `methods/bo.yaml` | `n_warmup`、`kappa`、`n_candidate_samples`、GP 核参数 |
| HB | `methods/hb.yaml` | `n_trials`、`min_budget`、`max_budget`、`n_configs`、`max_ratio` |
| AC | `methods/ac.yaml` | `ga.*`、`priority_theta_ratio`、`rf_n_estimators`、`paths.assets_dir` |
| AMG | `methods/amg.yaml` | `model`、`api_base`、`temperature`、`timeout`、`max_retries`、`one_shot` |
| LLM-CASH | `methods/llm_cash.yaml` | `mode`、`n_configs_per_query`、模型参数、历史池上限 |
| LB-MCTS | `methods/lb_mcts.yaml` | `n_warmup_per_algo`、`warmup_policy`、`c_puct`、`n_candidates`、`local_ratio`、`use_stm`、`use_reflection`、`p_bo_*`、`alternative_mode`、模型参数 |

### 搜索空间裁剪

在任意方法 YAML 中：

```yaml
experiment:
  search_space:
    include: ["random_forest", "xgboost"]   # 只搜索这些算法
    # exclude: ["mlp"]                       # 或者排除；include/exclude 二选一
```

## 预处理策略（MFAP）

`method_options.preprocess_variant` 控制模型适配阶段的数值特征 IQR 裁剪：

- `default`：所有模型裁剪数值特征列（历史基线统一语义）
- `no_clip`：不裁剪
- `mfap`：树模型族不裁剪，非树模型族仅裁剪数值特征列

共享预处理阶段只做 `SimpleImputer + OrdinalEncoder`；clipper 只在训练数据上拟合，val/test 只做变换，最终 refit 在 train+val 重拟合，test 只评估一次。六基线使用 `default`，KRG-CASH 使用 `mfap`。

## 统一命令行

所有入口共享同一套参数（`Methods/*/run.py` 是薄封装）：

```bash
cd Methods

python KRG-CASH/run.py --help
python KRG-CASH/run.py --print-config
python RS/run.py --dataset diabetes
python RS/run.py --max-iterations 20 --seed 7
python RS/run.py --set experiment.test_size=0.3
python RS/run.py --output-dir /tmp/rs-out
```

| 参数 | 作用 |
|---|---|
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

KRG-CASH 额外支持检索 profile 参数：

```bash
python KRG-CASH/run.py --list-profiles
python KRG-CASH/run.py --profile krg_cash --print-config
python KRG-CASH/run.py --profile krg_cash \
  --set retrieval.top_k_sim=25 --set retrieval.n_push=3 --print-config
```

`--set retrieval.*`、`--set meta_features.*`、`--set feature_selection.*`、`--set normalization.*` 写入检索 profile；`--set paths.*` 同时作用于方法配置和 profile；其他键写入方法配置。

## LLM 统一配置与密钥

模型、服务地址、超时、重试和密钥变量名统一写在 [`llm.yaml`](llm.yaml)；LLM 方法通过 `extends` 引用。密钥只从环境变量读取，不写进 YAML 或快照。本地密钥可放在 `Config/.env.local`（应由 git 忽略、权限 600），启动前加载：

```bash
set -a; source Config/.env.local; set +a
```

当前论文协议在实验计划 YAML 中将模型覆盖为 `qwen4-35b-a3b`、端点 `http://210.40.16.205:36542/v1`、`temperature=0.0`。`--print-config` 只报告 key 是否设置，不打印密钥值。

## 批量运行

`methods/run_all.yaml` 决定批量计划，各方法参数仍来自各自 YAML：

```yaml
methods: ["RS", "BO", "AC", "AMG", "LLM-CASH"]
dataset: "iris"            # null = 各方法用自己的 dataset
max_iterations: null       # null = 各方法用自己的预算
profile: null              # 仅 KRG-CASH：检索 profile
stop_on_error: false
overrides: []
method_overrides: {}
```

```bash
cd Methods
python _shared/tools/run_all_baselines.py
python _shared/tools/run_all_baselines.py --dataset wine --methods RS,BO
python _shared/tools/run_all_baselines.py --methods KRG-CASH --profile krg_cash
python _shared/tools/run_all_baselines.py --dry-run
```

## 有效配置快照

每次正式运行会在输出目录写一份 `<config_file_name>.effective-config.yaml`，记录实际使用的：

- 方法配置路径与组合后的 `ExperimentConfig`
- 数据集条目、方法参数、构造函数参数
- KRG-CASH 检索 profile 及检索参数
- LLM 配置（仅记录 key 是否设置、来源环境变量名，不记录密钥）

复现实验时优先保存这份快照，而不是凭记忆修改 YAML。

## 输出目录与自检

默认输出位置（可在 `methods/common.yaml` 的 `paths` 或命令行 `--output-dir` 修改）：

| 内容 | 默认路径 |
|---|---|
| 实验结果 | `Methods/_results/outputs/` |
| 日志 | `Methods/_results/logs/` |
| LLM prompt | `Methods/_results/prompts/` |
| SMAC 运行目录（HB） | `Methods/_results/outputs/smac3/` |

自检命令（不训练模型、不调用 API）：

```bash
python -m pytest Methods/_tests -q -p no:warnings
```

本地冒烟示例：

```bash
python Methods/RS/run.py --dataset iris --max-iterations 2 \
  --output-dir /tmp/cash-smoke/rs
python Methods/BO/run.py --dataset iris --max-iterations 2 \
  --set method_options.n_warmup=2 --set method_options.n_candidate_samples=50 \
  --output-dir /tmp/cash-smoke/bo
```

## 凭据

- LLM 方法（AMG / LLM-CASH / LB-MCTS / KRG-CASH）的 API key 只从环境变量读取；具体候选列表见 `Config/llm.yaml` 的 `llm.api_key_env` 以及 `core/config.py::llm_env_names`。
- 不要把 key 写进 YAML、源码或实验记录；快照会自动脱敏 `api_key`、`password`、`secret`、`token` 字段。
- 若 key 曾出现在提交历史中，请先轮换再继续使用。

## 数据集划分

`methods/common.yaml` 默认 `test_size: 0.2`、`validation_size: 0.25`：

```
全部数据 ── 外层 80/20 ──> dev (80%) ── 内层 75/25 ──> train 60% / validation 20%
                                     └─> test 20%（只评估最终选出的一个配置）
```

修改这两个值会同时影响所有方法（除非在单个方法 YAML 或命令行覆盖）。
