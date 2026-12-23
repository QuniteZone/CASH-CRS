# temp-method：五个候选优化思路的初步原型

> **状态：五思路原型 10 数据集初筛已完成（40/40 success）；四个在线原型均未明确优于 V11，SelectionCASH 仅有离线选择审计/无 test 指标；未命名 V12，V12 自动触发任务仍等待三 LLM 基线结束，未修改运行中的 V11/基线实验代码。最终报告见 `文档资料/2026-12-22 五思路原型_10数据集初筛结果报告.md`。**

## 目录

```text
temp-method/
├── temp_method/
│   ├── common.py          # 路径、配置指纹、family 采样、selection key 等工具
│   ├── knowledge.py       # KB 只读加载 + 经验贝叶斯 MetaPrior
│   ├── metaprior_cash.py  # 思路 1：KB → 可学习先验（V11 子类）
│   ├── policy_cash.py     # 思路 2：过程奖励 LinUCB 搜索控制器（V11 子类）
│   ├── calib_cash.py      # 思路 3：可靠性校准 + 族 bandit + 局部搜索（V11 子类）
│   ├── selection_cash.py  # 思路 4：验证噪声下的稳健选择 + top-k 集成（离线可用）
│   └── opencash.py        # 思路 5：安全可执行预处理算子搜索（V11 子类 + 包装 train_model）
├── run_prototype.py       # 后续单 dataset/seed 原型运行入口（通过 monkeypatch 隔离）
├── run_screen10.py        # 10 数据集筛选驱动（默认 --workers 2，严格保护 2 个剩余 qwen 槽位）
├── run_validation_chain.py # 顺序运行四个在线原型的 10 数据集初筛链
├── monitor_prototypes.py  # 五思路原型初筛只读监控/10 分钟表格日志
├── check_v12_trigger.py   # V12 自动触发只读检查器（仅数 AMG/LLMCASH/LB-MCTS）
├── analyze_screen10.py    # 初筛原型 vs V11 汇总对比（输出 CSV/JSON）
├── V12_自动触发任务说明.md # 用户不在场时的等待条件与两分支任务说明
├── v12_auto_trigger_state.json # 自动触发状态（waiting/in_progress/completed）
├── 运行与验证说明.md      # 换机器/换目录运行指南：目的、路径、环境、启动、对比对象
├── selftest.py            # 纯 CPU 合成自测，不调用 qwen、不跑实验
└── README.md
```

## 五个方法原型与验证方式

| 原型 | 核心机制 | 运行方式 |
| --- | --- | --- |
| **MetaPrior-CASH** `metaprior_cash` | 从 KB nodes/rules 构造经验贝叶斯 family+参数区间先验；重排 queue warm-up；每轮用 `META_PRIOR` 候选替换最弱 pending | V11 子类，通过 `run_prototype.py` 运行 |
| **PolicyCASH** `policy_cash` | 上下文 LinUCB 控制器在 4 个 meta-action（llm_default / local_mutate / explore_family / prior_family）间做过程奖励更新 | V11 子类 |
| **CalibCASH** `calib_cash` | Beta-Bernoulli 可靠性追踪 + 族级 UCB/min-trial bandit + 交替 local mutation | V11 子类 |
| **SelectionCASH** `selection` | LCB/bootstrap 稳健选择、多样性 top-k、Caruana 验证集贪心集成 | 可离线传入 `*.csv.gz` history 或预测 |
| **OpenCASH** `opencash` | 安全算子（variance_filter / select_k_best / quantile_transform）；训练集 fit、验证/测试 transform | V11 子类 + `train_model_with_pipeline` 临时包装 |

## 重要约束

1. **不改 V11 / 共享代码**：原型在 `temp-method/` 独立实现；`run_prototype.py` 只在单进程启动时
   monkeypatch `baselines.evaluation.runner.load_hpo_method`（以及 OpenCASH 的 `train_model`），进程退出即恢复。
2. **不要在未批准前跑 qwen**：当前唯一 qwen4 部署 `max_num_seqs=32`，三 LLM 基线实验占用 30，仅剩 2 个槽位。
   后续运行验证时，必须用独立实验名/结果目录，并严格 `--llm-workers 2` 或外部并发信号量。
3. **只有验证显著优于 V11 且消融成立后才允许命名为 V12**；在此前只叫候选原型。

## 后续验证命令（当前初筛已启动；以下命令仅作单次运行参考）

先跑 CPU-only 自测（可选，不占 qwen）：

```bash
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"
/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python temp-method/selftest.py
```

SelectionCASH 离线 history 检查（不占 qwen）：

```bash
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python temp-method/run_prototype.py \
  --prototype selection \
  --history path/to/history.csv.gz
```

未来经批准后，单个 prototype 的 V11 兼容运行（示例；**严格只占 1–2 个 LLM 并发槽位**）：

```bash
TEMP_METHOD_PROTOTYPE=calib_cash PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python temp-method/run_prototype.py \
  --prototype calib_cash \
  --dataset scene_312 --seed 42 --max-iterations 100 \
  --output-dir /tmp/proto_calib_scene42 \
  --profile cash_crs_kamg_v11 \
  --set paths.logs_dir=/tmp/proto_calib_scene42/logs \
  --set paths.prompts_dir=/tmp/proto_calib_scene42/prompts \
  --set method_options.model=qwen4-35b-a3b \
  --set method_options.api_base=http://210.40.16.205:36542/v1 \
  --set method_options.timeout=600 --set method_options.max_retries=3 \
  --set method_options.temperature=0.0 --set second_stage.temperature=0.0 \
  --set method_options.preprocess_variant=smart_clip \
  --set method_options.max_trial_seconds=900 \
  --set second_stage.n_warm=30 --set second_stage.n_rounds=14 \
  --set second_stage.n_candidates_per_round=5 \
  --set second_stage.prompt_variant=v9mem --set second_stage.repair_variant=full \
  --set second_stage.max_tokens=8192 --set second_stage.tried_scope=llm \
  --set second_stage.save_prompt=true --set runtime.model_threads=1
```

注意：当前脚本只用于单 dataset/seed；10 数据集筛选需由后续运行器按最多 2 并发调度，不要在当前 30 并发基线实验仍在运行时开多 worker。

## 当前实现边界（诚实说明）

- 均为**可行性原型**，不是最终论文算法：
  - MetaPrior 当前用 KB 统计量构造经验贝叶斯先验（未训练大型 meta 模型）；
  - PolicyCASH 当前是轻量 LinUCB + 简单 slot 干预（尚未做离线 RL/PPO）；
  - CalibCASH 当前 Beta-Bernoulli + UCB 族分配 + 局部变异；
  - SelectionCASH 当前提供 LCB/bootstrap 选择接口与验证集贪心集成；需要 caller 提供重复评估或预测才能发挥完整作用；
  - OpenCASH 当前是受限安全算子集合与确定性/规则规划器（保留 LLM 提议接口扩展位），尚未做开放式代码生成。
- 这样可以先以最小成本检验五个思路的方向性信号；有信号后再扩展为完整方法。

## 10 数据集快速筛选协议（已启动，结果写入 `temp-method/prototype_results/`）

沿用之前 V11 screen S 的 10 个数据集（seed=42，100 iterations，qwen4-35b-a3b，
temperature=0，thinking off，`preprocess_variant=smart_clip`）：

- 分类：`online-shoppers`、`diabetic-retinopathy`、`support2`、`scene_312`、`in-vehicle-coupon`
- 回归：`pol_201`、`elevators_216`、`socmob_541`、`airfoil_self_noise_44957`、`wine-reviews`

对照可直接复用 V11 全量同 `(dataset, seed=42)` 的 final 结果（无需重跑 V11）；
每个 prototype 的首轮只跑这 10 个 run，严格限制 `--llm-workers 2`（当前唯一 qwen 部署 30/32 已被基线实验占用），
结果写入独立目录并保留 `recommendation`/`history`/`final` 以便审计。
