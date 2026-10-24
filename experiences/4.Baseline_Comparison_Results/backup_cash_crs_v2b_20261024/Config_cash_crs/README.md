# CASH-CRS 检索配置档（profiles）

CASH-CRS 的实验设置（数据集、预算、路径）在 `Config/methods/cash_crs.yaml`；
**检索参数**单独放在本目录的 profile 中，便于快速对比不同检索策略，而不改动
其他方法。

## 可用配置档

| Profile | top_k_sim | top_k_config | n_push | algorithm_n_push | 用途 |
|---------|-----------|--------------|--------|------------------|------|
| `default` | 50 | 50 | 2 | null（不限） | 当前稳定配置（= `multi_view__top50`，5×5 矩阵 best@50 排名第一） |
| `fast` | 20 | 25 | 1 | null（不限） | 快速冒烟、调试 |
| `wide_recall` | 80 | 100 | 3 | null（不限） | 宽召回，候选更多 |
| `budget50` | 100 | 50 | 4 | null（不限） | 50 次评估预算专用；队列 = `budget100` 的前 50 条 |
| `budget100` | 100 | 100 | 4 | null（不限） | 100 次评估预算专用 |

> **命名易混提示**：`multi_view__top50` 里的 `top50` 指 **`top_k_sim=50`**，
> 它的 `n_push` 是 **2**；`budget50` / `budget100` 里的 50/100 指**评估预算**，
> 两者的 `n_push` 都是 **4**（`top_k_sim=100`）。不要把 `top50` 和 `budget50` 混为一谈。

`_template.yaml` 是新建 profile 的模板，文件名以下划线开头，不会出现在
`--list-profiles` 中。

## 覆盖关系

```
Config/default.yaml 的 retrieval / meta_features / feature_selection / normalization / paths
        ↓ 被 profile 覆盖
Config/cash_crs/profiles/<profile>.yaml
        ↓ 被命令行覆盖
--set retrieval.top_k_sim=...
```

profile 通过 `extends` 继承 `Config/default.yaml`（相对路径
`../../default.yaml`），因此知识库、元特征权重、归一化设置只维护一份。

## 使用方法

```bash
cd Methods

# 查看可用 profile
python CASH-CRS/run.py --list-profiles

# 用默认 profile
python CASH-CRS/run.py

# 切换到 fast / wide_recall
python CASH-CRS/run.py --profile fast
python CASH-CRS/run.py --profile wide_recall

# 临时覆盖单个参数（不写回文件）
python CASH-CRS/run.py --profile fast \
  --set retrieval.top_k_sim=25 \
  --set retrieval.n_push=3 \
  --set retrieval.algorithm_n_push=null

# 先看组合后的完整配置，再决定是否运行
python CASH-CRS/run.py --profile wide_recall --print-config
```

`cash_crs.yaml` 中的 `method_options.profile` 决定默认使用哪个 profile；
命令行 `--profile` 优先。

## 参数说明

| 参数 | 含义 |
|------|------|
| `top_k_sim` | 第一阶段：按相似度选多少个源数据集进入第二阶段 |
| `top_k_config` | 目标**可执行推荐数**；适配失败会继续检查后续排名回填，直到填满或候选池耗尽 |
| `n_push` | 每个源数据集最多几个**成功入队**的配置（防止单库霸榜）；失败适配不占名额 |
| `algorithm_n_push` | 每个 **canonical 算法家族**最多几个成功入队配置；`null` 表示不限制。`XGBoost`/`XGBClassifier`/`xgboost` 算同一族 |
| `leave_one_out` | 是否排除与目标同系列的数据集（如 `iris_61` 排除 `iris`） |
| `similarity_mode` | `multi_view`（默认）或 `weighted_linear_diff` |
| `similarity_decay` | `multi_view` 的指数衰减系数，原始实现为 `0.1`；加权差分模式必须为 `null`/省略 |
| `similarity_coeff_path` | `weighted_linear_diff` 使用的单配置系数 JSON；`multi_view` 不允许设置 |

## 检索流程与参数关系

```text
目标数据集
  │
  ├─ 元特征 + Phase 1 相似度
  │     └─ 取最相似的 top_k_sim 个源数据集
  │
  ├─ Phase 2 候选池
  │     └─ 每个源数据集按 config_quality 取
  │        max(n_push, min(top_k_config, 20)) 条
  │        （比最终 n_push 更宽，专门给回填留余量）
  │
  ├─ 全局按 config_quality 降序
  │
  └─ 逐条适配到当前 ConfigurationSpace
        ├─ 适配失败 → 跳过，继续下一条（回填）
        ├─ 该来源成功入队数已达 n_push → 跳过
        ├─ 该 canonical 家族成功入队数已达 algorithm_n_push → 跳过
        └─ 成功 → 入队
  │
  └─ 直到 queued_count == top_k_config 或候选池耗尽
        │
        └─ runner 评估：实际 trial 数 = min(max_iterations, queued_count)
```

要点：

1. **`top_k_config` 是适配后的目标**，不是适配前截断数。旧实现先截断再适配，
   适配失败直接留空；现在失败记录会被同一来源或后续来源的候选回填。
2. **`n_push` 和 `algorithm_n_push` 只统计成功入队**。失败适配既不让来源
   提前封顶，也不让算法家族提前封顶。
3. **`algorithm_n_push` 按 canonical 家族计数**。历史 KB 里的 `XGBoost`、
   `XGBClassifier`、`xgboost` 是三个原始字符串，但属于同一家族；按原始
   别名计数时，同一家族会各占一个名额，使“每家族最多 N 个”的语义取决
   于拼写。默认 `null` 不设家族上限；若设置，队列能否填满还受
   “候选池中实际出现的家族数 × cap”约束。
4. **队列能否填满 `top_k_config`** 的硬上界是
   `top_k_sim × n_push`（不考虑 `algorithm_n_push`）；若设置了
   `algorithm_n_push`，还受“家族数 × cap”约束。例如
   `top_k_sim=100, n_push=2` 的上界是 200，填 50 很充裕；
   `top_k_sim=4, n_push=2` 的上界只有 8。
5. **`fixed_budget` / `max_iterations` 是评估上限**，不是队列长度。CASH-CRS
   的队列先按检索结果建好，runner 最多评估 `max_iterations` 个；若队列更短，
   实际评估数等于 `queued_count`。
6. 诊断字段可直接核对行为：
   - `candidate_pool_count`：适配前候选池总大小；
   - `ranked_count` / `examined_count`：真正进入适配检查的排名数，
     满足 `ranked_count = queued_count + skipped_count`；
   - `queued_count`：成功入队、交给 runner 的可执行配置数；
   - `skipped_count`：适配失败、算法家族上限、缺少记录等检查后跳过数；
   - `source_saturated_count`：因来源已达 `n_push` 而直接跳过、未进入
     适配检查的池内记录数（用于解释候选池为何大于 `ranked_count`）；
   - `unexamined_count`：队列已满后尚未检查的尾部；
   - `skip_reasons`、`queue_filled`、`queue_shortfall`：跳过原因与填充状态。

### 两种相似度模式

- `multi_view`：六个视图分别计算欧氏距离，`exp(-dist/(decay·Dmax))`
  后按 `meta_features.weights` 加权求和，**越大越相似**。
- `weighted_linear_diff`：旧版权重组合式
  `composite = intercept + Σ coef·abs(kb - target)`，**composite 越小越相似**；
  内部返回 `-composite` 以适配统一排序。系数文件由
  `experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py`
  从多结果文件拆出，放在 `Config/assets/weight_configs/`。

示例：

```bash
python CASH-CRS/run.py \
  --set retrieval.similarity_mode=weighted_linear_diff \
  --set retrieval.similarity_coeff_path=Config/assets/weight_configs/first_Ridge_1_18th.json
```

此外 profile 还可覆盖：

- `meta_features.weights` / `meta_features.exp_decay_weight`
- `feature_selection.enabled` 与 `kept_features`
- `normalization.clip_min` / `clip_max`
- `paths.*`（知识库、缓存、索引等）

## 新建 profile

```bash
cp Config/cash_crs/profiles/_template.yaml Config/cash_crs/profiles/my_profile.yaml
```

编辑 `my_profile.yaml`：

```yaml
description: "我的检索配置"
extends: "../../default.yaml"

retrieval:
  top_k_sim: 60
  top_k_config: 80
  n_push: 2
  # 若设为 3，约 23 个家族最多凑 ~69 个，可能填不满 top_k_config=80
  algorithm_n_push: null
  leave_one_out: true
  similarity_decay: 0.1
```

然后：

```bash
python CASH-CRS/run.py --list-profiles
python CASH-CRS/run.py --profile my_profile --print-config
```

## 实验记录

正式运行会写出两份审计文件到 `Methods/_results/outputs/`：

- `<name>.effective-config.yaml`：本次使用的 profile、检索参数、数据集与划分
- `<name>.recommendation.json`：每个候选的相似度、来源任务、算法、是否入队/跳过

对比不同 profile 时，直接比较这两份文件即可确认差异，不需要回看命令历史。
