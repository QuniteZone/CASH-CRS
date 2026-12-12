# LB-MCTS 复现说明

> 论文：Xu et al., *Tree-Structured Synergy of Large Language Models and Bayesian
> Optimization for Efficient CASH*, NeurIPS 2026, arXiv:2601.12355。
> 官方实现：NeurIPS supplementary `LB-MCTS_codes/` 中的 `LLMMABOptimizer`。
> 本实现：`Methods/_shared/baselines/hpo/LB-MCTS.py`，走本项目统一 ask/tell。

---

## 1. 文件

| 文件 | 作用 |
|---|---|
| `Methods/_shared/baselines/hpo/LB-MCTS.py` | 方法本体：树/PUCT、每算法 GP+EI、LLM 提案/反思、STM、动态 p_BO |
| `Methods/LB-MCTS/run.py` | 入口，等价于 `run_method_cli("LB-MCTS")` |
| `Config/methods/lb_mcts.yaml` | 主配置（adapted；继承 `common.yaml` 与 `llm.yaml`） |
| `Config/methods/lb_mcts_paper.yaml` | 论文忠实模式（**22/18** / 300 次 / 3 warmup / 混合核） |
| `Config/methods/lb_mcts_paper8.yaml` | 可选的论文 8 算法设置（审稿防御） |
| `Methods/_tests/test_lb_mcts_contract.py` | 契约测试（不训练、不调用 LLM） |
| `Methods/_shared/baselines/hpo/__init__.py` | 注册 `lb-mcts` 别名与工厂分支 |
| `Methods/_shared/baselines/core/config.py` | 方法名/配置 slug/LLM 凭据分支 |

---

## 2. 运行

```bash
cd Methods

# 不调用 LLM（纯 BO/随机，适合冒烟/离线机器）
python LB-MCTS/run.py --dataset iris --max-iterations 10 \
  --set method_options.use_llm=false --set method_options.use_reflection=false

# 启用 LLM（先加载密钥文件；不要写进 YAML）
set -a; source ../Config/.env.local; set +a
python LB-MCTS/run.py --dataset wine --max-iterations 100

# 论文忠实模式（**22/18 你的空间** + Matérn×Hamming + GP 核 STM + 先验 + 3 warmup）
python LB-MCTS/run.py --dataset wine --max-iterations 300 \
  --set method_options.fidelity=paper

# 可选的论文 8 算法设置（审稿防御；不是主表）
python LB-MCTS/run.py --dataset wine --max-iterations 300 \
  --set method_options.fidelity=paper \
  --set method_options.paper_algorithm_filter=true

# 消融
python LB-MCTS/run.py ... --set method_options.alternative_mode=pure_bo
python LB-MCTS/run.py ... --set method_options.alternative_mode=pure_llm
python LB-MCTS/run.py ... --set method_options.alternative_mode=fixed_0.5
python LB-MCTS/run.py ... --set method_options.use_stm=false
python LB-MCTS/run.py ... --set method_options.use_reflection=false
```

结果落在 `Methods/_results/outputs/`（`*.csv.gz`、`*.final.csv.gz`、
`*.effective-config.yaml`），日志在 `Methods/_results/logs/`。

### 批量（30 数据集 × 3 seed，与 V7 主表同集）

```bash
cd <项目根目录>
set -a; source Config/.env.local; set +a

# 100 次主表
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/lb_mcts_30ds_3seeds_b100.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --preset all --include-llm --confirm-llm-cost --workers 2 --llm-workers 2

# 300 次预算敏感性
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/lb_mcts_30ds_3seeds_b300.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --preset all --include-llm --confirm-llm-cost --workers 2 --llm-workers 2

# 可选：论文 8 算法设置 × 300 次 × 10 数据集（1 seed，审稿防御）
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/4.Baseline_Comparison_Results/configs/lb_mcts_paper_10ds_300.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --preset pilot --seeds 42 --include-llm --confirm-llm-cost \
  --workers 1 --llm-workers 1

# 汇总
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
  --kind method --experiment lb_mcts_30ds_3seeds_b100
```

`configs/lb_mcts_smoke.yaml` 是 1 数据集 × 5 次的冒烟计划，可用于验证批量链路。

---

## 3. 关键配置

| 键 | 默认 | 说明 |
|---|---|---|
| `n_warmup_per_algo` | 1 | 每算法初始配置数；论文默认 3，但本项目 22/18 算法、100 次预算下必须降低 |
| `warmup_policy` | `coverage` | `coverage`：先保证每个算法至少 1 次；`lazy`：根节点选中才 warmup；`none`：不 warmup |
| `c_puct` | 1.414 | PUCT 探索常数 |
| `n_candidates` | 32 | BO 候选池大小 |
| `local_ratio` | 0.5 | 候选池中局部扰动的比例 |
| `use_llm` | true | 无 key 时自动退化为 BO/随机 |
| `use_reflection` | true | LLM 提案后是否再做一次反思调用 |
| `use_stm` | true | 是否启用 Selective Tuning Memory |
| `stm_top_k` | 5 | Pareto 记忆最多展示条数 |
| `p_bo_eps` | 0.05 | p_BO 下限（论文 ε） |
| `p_bo_update_every` | 5 | 每 5 个观测重算 p_BO |
| `alternative_mode` | `adaptive` | `adaptive` / `fixed_0.5` / `pure_bo` / `pure_llm` |
| `max_tokens` | 16384 | deepseek-flash 的 reasoning 会吃 token；2048 会产生空 content，已放大到 16384（API 实测接受） |
| `fidelity` | `adapted` | `paper` 把 warmup 提到 3，并确保四个实现组件走论文口径；**不改变算法集** |
| `kernel_mode` | `mixed` | Matérn-5/2 × Hamming；两个 length_scale 由 GP 用 L-BFGS 拟合 |
| `stm_similarity` | `gp_kernel` | 用拟合后的 GP 核算相似度；GP 不可用时回退欧氏 |
| `leaf_policy` | `paper` | 停在“未完全扩展”的 HP 节点；可设 `deepest` 复现旧行为 |
| `paper_algorithm_filter` | false | 只有 `paper8` / 显式打开时才按论文 Table 1 过滤 8 算法 |
| `use_algo_prior` | true | 根节点用各算法 surrogate 预测均值的 softmax 做先验 |

---

## 4. 与论文/官方实现的差异（写论文时必须声明）

1. **搜索空间**：本项目统一 ConfigSpace（`__choice__` + `<algo>__<hp>`，
   22 分类 / 18 回归），不是论文的 8 算法 / 45–46 维；也不是官方 mindware 的
   `algorithm` + `<algo>:<hp>`。
2. **每算法 warmup**：论文 3/算法；本实现默认 1/算法 + `coverage`，否则 100 次
   预算会被 warmup 吃掉 60% 以上。
3. **回溯奖励**：按论文 `r = [y_new - y_best]^+ / |y_best|`；官方代码是离散
   1.0/0.1/0.01 奖励，本实现没有照搬。
4. **p_BO**：按论文 `max(eps, (tau+1)/2)` + 5 折 CV Kendall τ；官方代码是
   pairwise concordance、无 eps 下界、初始 0。
5. **GP 核**：默认 Matérn-5/2 × Hamming；类别维是真正的 Hamming，两个
   length_scale 由 GP 用 L-BFGS 拟合（对应论文用 OpenBox 拟合核参数）。
6. **STM 相似度**：默认拟合后的 GP 核；GP 不可用时回退欧氏距离。
7. **根节点先验 / 叶子语义**：默认 surrogate 先验 + 停在“未完全扩展”的 HP
   节点；`adapted` 名字只表示预算/算法集不同，不表示实现组件被削弱。
8. **无 rollout**：与论文一致，playout 就是 runner 的真实评估。
9. **LLM 输出校验**：复用 `llm_cash.build_configuration`，越界/条件/禁止组合会
   被投影或回退默认值；解析失败回退 BO/随机，并计入 `llm_failures`。
10. **8 算法过滤**：只有 `paper8` / `paper_algorithm_filter=true` 才会过滤；
    主表和 22/18 的论文忠实验证都使用你自己的完整搜索空间。

---

## 5. 预算与算法数的现实约束

论文是 8 算法 × 300 次；本项目默认 22 分类 / 18 回归。按每算法观测数：

| 设置 | warmup 占用 | 每算法总评估（均值） | GP 可用性 |
|---|---|---|---|
| 论文 8 / 300 / 3 | 24 | 37.5 | 好 |
| 本项目 22 / 300 / 3（`lb_mcts_30ds_3seeds_b300.yaml`） | 66 | 13.6 | 勉强 |
| 本项目 22 / 300 / 1 | 22 | 13.6 | 勉强 |
| 本项目 22 / 100 / 1（`lb_mcts_30ds_3seeds_b100.yaml`） | 22 | 4.5 | 基本不可用 |

因此：

- **100 次结果**应标注为“budget-constrained LB-MCTS”，不能当作论文方法的
  公平检验；
- **300 次结果**更接近论文，但仍受 22 臂拖累；
- 若要做论文 8 算法对照，用 `paper_algorithm_filter=true`
  （或 `Config/methods/lb_mcts_paper8.yaml`），`n_warmup_per_algo=3`；
  它只是可选的审稿防御实验，不是主表。

---

## 6. 实测记录（2026-12-07）

| 场景 | 命令 | 结果 |
|---|---|---|
| iris / 10 次 / 无 LLM | `--max-iterations 10 --set method_options.use_llm=false` | 10/10 成功，覆盖 10 个算法，最终测试已落盘 |
| wine / 100 次 / 无 LLM | 默认 22 算法 | 100/100 成功，22 算法全部覆盖，p_BO 0.05–0.84 |
| wine / 300 次 / 3 warmup / 无 LLM | `--max-iterations 300 --set method_options.n_warmup_per_algo=3` | 300/300 成功 |
| pol_201 / 8 次 / 回归 | v2 catalog | 8/8 成功，18 个回归算法、MSE 路径正常 |
| iris / 2 算法 / 5 次 / 真 LLM | `alternative_mode=pure_llm` | 5/5 由 LLM 提案，explore/exploit + reflection 正常 |
| wine / 80 次 / `fidelity=paper` / 无 LLM | `--set method_options.fidelity=paper` | **22 算法**、混合核、GP 核 STM、先验、paper 叶子均正常；p_BO 0.05–0.63 |
| wine / 5 次 / `lb_mcts_paper.yaml` | `--config .../lb_mcts_paper.yaml` | 22/18 空间、8 算法过滤关闭、3 warmup |
| wine / 5 次 / `paper_algorithm_filter=true` | 显式过滤 | 8 算法设置正常（可选审稿防御） |
| 批量 scene_312 / 5 次 | `lb_mcts_smoke.yaml` | 子进程 51 秒成功，aggregator 正常识别 |
| 契约测试 | `python _tests/test_lb_mcts_contract.py` | 6/6 通过 |

**已知问题**：`deepseek-flash` 是推理模型，`max_tokens=512` 时 reasoning 会
耗尽输出预算、`content` 为空；已把默认值改为 **16384**（API 实测接受），
空回复时用同一上限 + 严格 JSON 重试；reflection 上限 4096。

---

## 7. 下一步

1. 在 30 个基准数据集（14 分类 / 16 回归，与 V7 主表同集）上跑 100 次（主表）与 300 次（预算敏感性），3 个 seed。
2. 跑 **22/18** / 300 次 / 10 数据集的 `fidelity=paper` 验证（P1-1），
   证明 100 次下的差距不是实现 shortcut 造成的；另可选跑
   `configs/lb_mcts_paper_10ds_300.yaml`（8 算法，P1-1b）做审稿防御。
3. 跑消融：`pure_bo` / `pure_llm` / `fixed_0.5` / `use_stm=false` /
   `use_reflection=false`。
4. 记录每个数据集的 LLM 调用数、失败率、p_BO 轨迹、分配比例；这些是解释
   “为什么输/赢”的关键诊断量。
5. 报告中明确声明：搜索空间、预算、warmup 数、数据、LLM 与论文不同；这是
   “方法级复现”，不是论文数值复现。
