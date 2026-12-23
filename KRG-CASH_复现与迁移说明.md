# KRG-CASH 复现与迁移说明

本文档说明 KRG-CASH、六个基线方法、共享框架、MFAP 预处理模块之间的调用关系，以及一键复现与迁移所需文件。

## 1. 方法目录与独立性

### KRG-CASH（本文方法）

```
Methods/KRG-CASH/
├── run.py              # 命令行入口（与六基线一致）；调用 run_method_cli("KRG-CASH")
└── README.md

Methods/_shared/baselines/hpo/
├── KRG-CASH.py         # 共享 HPO 适配/导出
└── krg_cash/
    ├── optimizer.py            # KRGCASH 优化器类（两阶段搜索）
    ├── retrieval_runtime.py    # 第一阶段检索运行时
    ├── rules.py / kt_rules.py  # 规则表与知识规则接口
    ├── terrain.py / landscape.py
    ├── prompt.py / generate.py / ktg_transport.py
    └── ...                     # 其他自有辅助模块
```

- 方法名：`KRG-CASH`；实验配置：`Config/experiments/main_7methods_30ds_b100_qwen4.yaml`（`methods.KRG-CASH`），MFAP 消融见 `Config/experiments/ablation_mfap_{default,no_clip,mfap}_30ds_b100_qwen4.yaml`；
- 检索 profile：`Config/profiles/krg_cash.yaml`；
- KRG-CASH 实现放在共享 `Methods/_shared/baselines/hpo/` 下，由共享 HPO 工厂加载；数据划分、输出、训练、最终 refit 与 test 评估全部走与六基线相同的共享代码；
- `KRG-CASH` 不导入其他注册方法的实现包，也不继承 V8/V9/V10/V11 等旧类；
- 旧版生成式方法（KT-CASH / KTG-CASH / QG-CASH / QG-CASH-V2 / CASH-CRS）及其共享实现已移除；
- 边界与独立性测试：`Methods/_tests/test_krg_cash_independence.py`。

### 六个基线方法

| 方法 | 入口 | 配置 | 实现 |
|---|---|---|---|
| RS | `Methods/RS/run.py` | `Config/experiments/main_7methods_30ds_b100_qwen4.yaml` | 共享框架内有 `baselines.hpo.rs` |
| BO | `Methods/BO/run.py` | `Config/experiments/main_7methods_30ds_b100_qwen4.yaml` | `baselines.hpo.bo` |
| AC | `Methods/AC/run.py` | `Config/experiments/main_7methods_30ds_b100_qwen4.yaml` | `baselines.hpo.ac` + assets |
| AMG | `Methods/AMG/run.py` | `Config/experiments/main_7methods_30ds_b100_qwen4.yaml` | `baselines.hpo.amg` |
| LLM-CASH | `Methods/LLM-CASH/run.py` | `Config/experiments/main_7methods_30ds_b100_qwen4.yaml` | `baselines.hpo.llm_cash` |
| LB-MCTS | `Methods/LB-MCTS/run.py` | `Config/experiments/main_7methods_30ds_b100_qwen4.yaml` | `baselines.hpo.LB-MCTS` |

六个基线的入口只调用共享 `run_method_cli`；各方法的超参数/搜索逻辑彼此独立，只通过共享数据协议和共享运行框架发生关系，不互相导入方法实现。

## 2. 整体调用逻辑（共享函数与 MFAP）

```text
experiences/4.Baseline_Comparison_Results/run_method_comparison.py
  │ 读实验配置（Config/experiments/main_7methods_30ds_b100_qwen4.yaml）
  │ common.py: 生成 (method, dataset, seed) RunSpec
  │ 为每个单元启动子进程:
  ▼
Methods/<Method>/run.py  --->  baselines.core.config.run_method_cli(method)
  │
  ├─ prepare_run(method, argv)
  │    ├─ load_method_config method -> Config/experiments/<experiment>.yaml 的 methods[method] + extends(llm.yaml)
  │    ├─ build_experiment_config: 数据集目录解析 + overrides -> ExperimentConfig
  │    ├─ 若 method in PROFILE_METHODS（含 KRG-CASH）:
  │    │    load_retrieval_profile -> Config/profiles/<profile>.yaml
  │    │    合并 second_stage -> method_options["config"]
  │    ├─ build_constructor_options: method_options -> 构造参数
  │    └─ configure_llm_module: 从环境变量设置 LLM transport（不落盘）
  │
  └─ run_experiment(exp_config, output_dir)      # baselines.evaluation.runner，所有方法共用
       ├─ load_csv_raw_dataset / split_train_test         # baselines.core.data
       ├─ feature_layout(X_train_raw)                     # baselines.core.data
       ├─ preprocess_train_test: SimpleImputer + OrdinalEncoder   # 共享数据准备
       ├─ build_search_space                             # baselines.core.search_space
       ├─ load_hpo_method(hpo_method, ...)               # baselines.hpo 工厂
       │    ├─ RS -> RandomSearch
       │    ├─ BO -> BayesianOptimization
       │    ├─ AC -> AutoCASH
       │    ├─ AMG -> amg.AutoMHSGPT
       │    ├─ LLM-CASH -> llm_cash.LLMCASH
       │    ├─ LB-MCTS -> LB-MCTS.LBMCTS
       │    └─ KRG-CASH -> baselines.hpo.KRG-CASH.KRGCASH
       │
       └─ for iteration in range(max_iterations):
            ├─ info = optimizer.ask()
            ├─ RunJob(X_train, y_train, X_val, y_val,
            │         config=info.config, exp_config=..., numeric_feature_count=...)
            ├─ train_model(RunJob)                       # baselines.core.trainer，所有方法共用
            │    ├─ apply_mfap_clipping(choice, method_options.preprocess_variant,
            │    │                      numeric_feature_count)   # baselines.core.mfap
            │    ├─ preprocess_for_model(choice, ...)   # 模型专属标准化/适配
            │    ├─ build_model_from_config(...)
            │    └─ 计算 accuracy/f1/roc_auc/mse/mae/r2 等
            ├─ history.add(config, RunValue)
            └─ optimizer.tell(info, TrialValue)
```

最终选择：`run_experiment` 在验证集历史中按 `J(c)` 选最优配置（可选 selection_gate），在 `train+val` 上重新 `preprocess_train_test` 并用同一个 `train_model` + MFAP 逻辑重训，最终只在 test 上评估一次，写入 `.final.csv.gz` 与 `.recommendation.json`。

### 共享函数清单

| 层次 | 共享文件/函数 | 作用 |
|---|---|---|
| 配置与入口 | `Methods/_shared/baselines/core/config.py`：`run_method_cli`, `prepare_run`, `build_experiment_config`, `configure_llm_module` | 统一 YAML 加载、overrides、LLM 配置 |
| 数据与布局 | `Methods/_shared/baselines/core/data.py`：`load_csv_raw_dataset`, `split_train_test`, `feature_layout`, `preprocess_train_test` | 划分、缺失值插补、类别编码；输出数值特征边界 |
| 预处理模块 | `Methods/_shared/baselines/core/mfap.py`：`normalize_variant`, `resolve_clip_policy`, `apply_mfap_clipping` | 模型适配阶段的 IQR 裁剪（MFAP/默认/不裁剪） |
| 训练与模型适配 | `Methods/_shared/baselines/core/trainer.py`：`train_model`, `preprocess_for_model`, `predict_with_config` | 单 trial 训练、模型专属预处理、指标计算 |
| 评估主流程 | `Methods/_shared/baselines/evaluation/runner.py`：`run_experiment` | 数据划分、HPO ask/tell、最终选择、refit、test 评估 |
| 搜索空间与历史 | `Methods/_shared/baselines/core/search_space.py`, `history.py`, `types.py` | 共享 ConfigurationSpace、TrialHistory、RunJob/ExperimentConfig |
| HPO 接口/工厂 | `Methods/_shared/baselines/hpo/base.py`, `hpo/__init__.py` | `HPO` 基类（ask/tell）与方法工厂 |
| LLM 基础客户端 | `Methods/_shared/baselines/core/llm_client.py` | HTTP/JSON 调用、重试、解析辅助（各方法自有 transport 包装） |

### MFAP 与其他模块的关系

- **MFAP 是模型适配层的共享模块**：`trainer.train_model` / `predict_with_config` 在候选模型族 `choice` 确定后调用 `baselines.core.mfap.apply_mfap_clipping`；
- 共享数据准备阶段只做 `SimpleImputer + OrdinalEncoder`，不做 IQR 裁剪；
- `data.feature_layout` 给出 `numeric_feature_count`，由 `runner.run_experiment` 传入 `RunJob` 并随最终结果落盘；
- 策略：
  - `default`：所有模型裁剪数值特征列（历史基线统一标准预处理语义）；
  - `no_clip`：不裁剪；
  - `mfap`：树模型族不裁剪、非树模型族裁剪（`smart_clip` 仅作为旧配置兼容别名，代码内部归一为 `mfap`）。

## 3. 复现环境与依赖

- Python 环境：推荐 `Methods/_shared` 依赖的 Python 3.10 虚拟环境；仓库根提供 `requirements.txt`、`requirements.lock`、`pyproject.toml`：
  ```bash
  pip install -r requirements.txt
  ```
- 运行时环境变量：
  - `ANTHROPIC_AUTH_TOKEN`（或配置的 API key 环境变量）用于 qwen4 服务；
  - `CASH_MODEL_THREADS=1`；
  - `CUDA_VISIBLE_DEVICES` **建议不要设置**（XGBoost CUDA 版本在空字符串下会报 `cudaErrorNoDevice`）。
- 共享前置数据/知识资产（本地大文件，不随 Git 源码包分发）：
  - `DATA/Benchmark/datasets/`（约 181 MB）；
  - `DATA/Storage/cash_kb.db`（约 23 GB）与 `DATA/Storage/kb_index.pkl`；
  - `DATA/Knowledge/kt_cash/v1/rule_table.holdout.json`；
  - `DATA/Knowledge/ktg_cash/v1/blocks.holdout.db` 及同目录 `families.yaml`、`intervals.yaml`、`family_prior.json`、`family_dependence.json`；
  - 元特征抽取代码：`MetaFeatures/`；目标元特征缓存见 `Config/default.yaml` 中的 `paths.*`。
- 迁移时最小代码集合：
  - `Methods/KRG-CASH/`、`Methods/RS/`、`Methods/BO/`、`Methods/AC/`、`Methods/AMG/`、`Methods/LLM-CASH/`、`Methods/LB-MCTS/`；
  - `Methods/_shared/`；
  - `Config/default.yaml`、`Config/llm.yaml`、`Config/datasets.yaml`、`Config/experiments/`、`Config/profiles/krg_cash.yaml`；
  - `experiences/4.Baseline_Comparison_Results/{run_method_comparison.py,common.py,aggregate_results.py,run_krg_cash_main_7methods.sh,run_krg_cash_mfap_ablation.sh}`；
  - `MetaFeatures/*.py` 与上节列出的知识/数据资产。

## 4. 一键复现命令

```bash
# 主实验：KRG-CASH + 六基线，30 数据集 × 3 seeds × 100 迭代
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh

# MFAP 消融：default / no_clip / mfap 三臂，30 数据集 × 3 seeds × 100 迭代
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_mfap_ablation.sh

# 命令预检（不实际运行）
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh --dry-run
```

运行前可通过 `PYTHON_BIN=/path/to/python` 指定虚拟环境解释器，通过 `WORKERS` / `LLM_WORKERS` 控制并发；小范围验证可在命令末尾追加 `--datasets scene_312,pol_201 --seeds 42`。
