# Config 目录说明

`Config/` 是项目运行设置的统一入口：数据目录、实验参数、方法配置、LLM 凭据变量名与检索 profile 均在这里维护。

## 目录结构

```text
Config/
├── default.yaml                     # 检索基座：知识库路径、元特征、归一化、检索默认值
├── llm.yaml                         # 所有实验共享的 LLM 凭据环境变量名
├── datasets.yaml                    # 唯一数据集目录：30 个基准数据集（14 分类 / 16 回归）
├── experiments/                     # 按实验组织的完整配置（一个实验一个 YAML）
│   ├── main_7methods_30ds_b100_qwen4.yaml
│   ├── ablation_mfap_default_30ds_b100_qwen4.yaml
│   ├── ablation_mfap_no_clip_30ds_b100_qwen4.yaml
│   └── ablation_mfap_mfap_30ds_b100_qwen4.yaml
├── profiles/                        # KRG-CASH 检索 profile
│   ├── krg_cash.yaml
│   └── README.md
├── assets/                          # 只读资产（相似度系数等历史资产）
├── settings.py                      # 早期兼容设置
└── environment.paper.json           # 复现环境记录
```

所有实验配置都采用**实验级**组织方式：主实验在一个 YAML 中给出全部 7 个方法的完整配置，MFAP 消融按 `default / no_clip / mfap` 三臂分别放在 `Config/experiments/` 中，不再维护 `Config/methods/<method>.yaml`。

## 快速启动

首次使用先安装依赖（项目根目录）：

```bash
pip install -r requirements.txt
```

### 论文主实验（KRG-CASH + 六基线，30 数据集 × 3 seeds × 100）

```bash
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh
```

### MFAP 三臂消融

```bash
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_mfap_ablation.sh
```

### 单方法与预检

默认读取 `Config/experiments/main_7methods_30ds_b100_qwen4.yaml` 中对应方法的配置；也可通过 `--config` 指定另一个实验配置：

```bash
python Methods/KRG-CASH/run.py --print-config
python Methods/KRG-CASH/run.py --profile krg_cash --print-config
python Methods/KRG-CASH/run.py --config Config/experiments/ablation_mfap_mfap_30ds_b100_qwen4.yaml --print-config
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py --methods RS --dry-run --datasets scene_312 --seeds 42
```

## 配置分层与加载

```text
实验级 YAML（method_defaults + methods[method]）
  + 全局 LLM 凭据（extends: ../llm.yaml 的 llm 段）
  + 检索 profile（仅 KRG-CASH：Config/profiles/krg_cash.yaml）
  < 命令行参数（--dataset / --max-iterations / --seed ...）
  < --set KEY=VALUE（优先级最高）
```

- 每个实验 YAML 的 `methods` 块保存方法完整配置（`method_options`、`second_stage`、`timeout_seconds` 等）；`method_defaults` 保存所有方法共享的数据划分、线程、路径与文件名模板。
- `experiment` / `default_preset` / `seeds` / `datasets` / `llm_methods` / `default_methods` 描述实验级运行范围；`datasets.all: []` 表示使用 `Config/datasets.yaml` 全部 30 个数据集，`pilot` 用于小范围验证。
- `extends` 的相对路径以当前 YAML 所在目录为基准；普通路径以项目根目录为基准；`${ENV_VAR}` 在加载时替换。
- KRG-CASH 的检索 profile 位于 `Config/profiles/krg_cash.yaml`，`Config/methods/krg_cash.yaml` 已不再存在。

## 数据集目录：datasets.yaml

唯一数据集目录为 `Config/datasets.yaml`，包含 30 个基准数据集（14 分类 / 16 回归），每条记录包含：

```yaml
datasets:
  scene_312:
    path: DATA/Benchmark/datasets/scene_312/data.csv
    target: Urban
    drop_columns: [Beach, Sunset, FallFoliage, Field, Mountain]
    metric: accuracy
    task_type: classification
```

数据文件位于 `DATA/Benchmark/datasets/`；`DATA/Benchmark/dataset_index.csv|json` 记录索引。

## LLM 凭据与参数

`Config/llm.yaml` 只保存密钥环境变量读取顺序（`ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY`），不保存密钥；各实验 YAML 的方法块中显式给出模型、服务地址、超时、重试与生成参数（当前标准协议为 `qwen4-35b-a3b`、`temperature=0.0`、`max_tokens=8192` 等）。

本地凭据可放在 `Config/.env.local`（应由 git 忽略、权限 600）：

```bash
set -a; source Config/.env.local; set +a
```

`--print-config` 只报告 key 是否设置，不打印密钥值。

## 预处理策略（MFAP）

实验 YAML 中每个方法的 `method_options.preprocess_variant` 控制模型适配阶段的数值特征 IQR 裁剪：

- `default`：所有模型裁剪数值特征列（六基线的统一标准语义）
- `no_clip`：不裁剪
- `mfap`：树模型族不裁剪，非树模型族仅裁剪数值特征列

共享预处理阶段只做 `SimpleImputer + OrdinalEncoder`；clipper 只在训练数据上拟合，val/test 只做变换，最终 refit 在 train+val 重拟合，test 只评估一次。

## 有效配置快照

每次正式运行会在输出目录写 `<config_file_name>.effective-config.yaml`，记录实际使用的：

- 实验配置路径与组合后的 `ExperimentConfig`
- 数据集条目、方法参数、构造函数参数
- KRG-CASH 检索 profile 及检索参数
- LLM 诊断（仅记录 key 是否设置、来源环境变量名，不记录密钥）

## 自检

```bash
python -m pytest Methods/_tests -q -p no:warnings
python -m pytest experiences/4.Baseline_Comparison_Results/tests -q -p no:warnings
```
