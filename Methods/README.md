# Methods

CASH 问题方法与基线的统一实现。所有方法共用同一套搜索空间、数据划分、训练器与评估流程，结果可直接对比。

## 目录（当前保留的方法）

```
Methods/
├── KRG-CASH/        # 本文方法入口：知识引导检索与生成（实现位于 _shared/baselines/hpo/krg_cash）
├── RS/              # Random Search
├── BO/              # Bayesian Optimization
├── AC/              # Auto-CASH（仅分类，含运行资产）
├── AMG/             # AutoMHS-GPT
├── LLM-CASH/        # LLM as In-Context Meta-Learner
├── LB-MCTS/         # 树搜索 + 每算法 GP + LLM 提案/反思
├── HB/              # Hyperband（补充基线）
├── aCTR/            # AutoCTR（补充方法，暂无独立入口）
├── _shared/         # 共享内核：core、evaluation、hpo/base 与各基线实现
├── _tests/          # 契约测试与端到端测试
├── _data/           # 示例数据集与下载缓存（可重建）
├── _results/        # 运行结果、日志
├── _docs/           # 复现与适配说明
├── _papers/         # 基线论文与阅读报告
├── conftest.py
└── requirements.txt
```

旧版研究性生成方法（KT-CASH、KTG-CASH、QG-CASH、QG-CASH-V2、CASH-CRS）及其共享实现已从当前代码中移除；旧版本可从 Git 历史找回。

## 运行

在 `Methods/` 目录下执行：

```bash
python KRG-CASH/run.py
python RS/run.py
python BO/run.py
python HB/run.py
python AC/run.py
python AMG/run.py
python LLM-CASH/run.py
python LB-MCTS/run.py

# 批量运行六基线（默认实验配置：Config/experiments/main_7methods_30ds_b100_qwen4.yaml）
python _shared/tools/run_all_baselines.py
```

当前一次性主实验（KRG-CASH + 六基线，30 数据集 × 3 seeds × 100）与 MFAP 消融使用项目根目录脚本：

```bash
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_mfap_ablation.sh
```

所有设置都来自 `Config/`：

- 数据集：`Config/datasets.yaml` 或 `Config/datasets.yaml`，用 `--dataset <name>` 选择
- 方法参数：实验级 `Config/experiments/<experiment>.yaml` 的 `method_defaults` + `methods[<method>]`
- KRG-CASH 检索 profile：`Config/profiles/krg_cash.yaml`，用 `--profile krg_cash` 切换
- 完整说明：`Config/README.md`

常用覆盖：

```bash
python KRG-CASH/run.py --dataset iris_61 --profile krg_cash --max-iterations 100
python BO/run.py --dataset diabetes --max-iterations 60
python RS/run.py --set experiment.test_size=0.3
python RS/run.py --print-config          # 只打印合并后的有效配置
```

结果默认写入 `paths.results_dir` 指定的目录，日志写入 `paths.logs_dir`；每次正式运行还会写出 `*.effective-config.yaml` 快照。

## 预处理（MFAP）

共享预处理阶段只做缺失值插补和类别编码；模型族相关的 IQR 裁剪在模型适配阶段由 [`baselines.core.mfap`](_shared/baselines/core/mfap.py) 执行：

- `default`：所有模型裁剪数值特征列（历史标准预处理语义）
- `no_clip`：不裁剪
- `mfap`：树族不裁剪，非树族仅对数值特征列裁剪

KRG-CASH 默认使用 `mfap`；六基线使用 `default`。

## 测试

```bash
pytest _tests -q
```

`conftest.py` 会把 `_shared/` 加入 `sys.path`，无需设置 `PYTHONPATH`。

## 凭据

LLM 方法需要 API key，脚本只从环境变量读取（具体候选名见方法 YAML 的 `llm.api_key_env`）。`Config/llm.yaml` 默认依次读取 `ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY`。不要将密钥写入 YAML、源码或日志。

## 数据与资产

- `_data/temp_data/` 下的 CSV 是下载缓存，已加入 `.gitignore`，可由 `ac_repro/build_kb.py` / `aCTR/phase1` 重新生成。
- `AC/assets_cash_kb/`、`AC/assets_iris_holdout/` 是 AC 的运行资产，请勿删除；重建方式见 `_shared/baselines/hpo/ac_repro/RUN.md` 与对应的 `build_spec_*.json`。
- KRG-CASH 使用的知识资产位于 `DATA/Knowledge/kt_cash/` 与 `DATA/Knowledge/ktg_cash/`，与已删除的旧方法代码无关，需保留。
