# CASH-CRS 检索配置档（profiles）

CASH-CRS 的实验设置（数据集、预算、路径）在 `Config/methods/cash_crs.yaml`；
**检索参数**单独放在本目录的 profile 中，便于快速对比不同检索策略，而不改动
其他方法。

## 可用配置档

| Profile | top_k_sim | top_k_config | n_push | algorithm_n_push | 用途 |
|---------|-----------|--------------|--------|------------------|------|
| `default` | 50 | 50 | 2 | 15（分类不设） | **最终调优配方**（2026-10-24 起）：回归容量主导、分类质量排序 + 探索名额 |
| `fusion_final` | 50 | 50 | 2 | 15（分类不设） | `default` 的别名（仅 `extends`，不复制参数）；保留该名字用于复现最终实验 |
| `fast` | 20 | 25 | 1 | null（不限） | 快速冒烟；小候选池，仍走 default 的融合逻辑 |
| `wide_recall` | 80 | 100 | 3 | null（不限） | 宽召回；显式回到旧版纯质量排序、不限制算法家族 |
| `budget100` | 100 | 100 | 4 | null（不限） | 100 次评估预算专用；继承根配置的旧版质量排序 |

`default` 是唯一需要维护的最终配方；`fusion_final` 通过
`extends: "default.yaml"` 继承，避免两份参数同步漂移。`fast`、`wide_recall`
和 `_template` 也从 `default` 继承，再显式覆盖各自需要的字段。

`fusion_v1` … `fusion_v13` 是本轮 35 数据集调优过程中的对照配方，保留用于
复查，不建议作为日常默认。调优前的旧 `default` 已备份在
`experiences/4.Baseline_Comparison_Results/backup_cash_crs_v2b_20261024/`。

> **命名易混提示**：`budget100` 里的 100 指**评估预算**（`top_k_sim=100`,
> `n_push=4`），不是 `top_k_config`；50 次预算不需要单独 profile，直接把
> `Config/methods/cash_crs.yaml` 的 `max_iterations` 设为 50 即可。当前
> `default` 的 `top_k_sim=50`、`n_push=2` 是检索参数，与评估预算无关。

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

profile 通过 `extends` 链继承 `Config/default.yaml`：`default.yaml` 直接
`extends: "../../default.yaml"`，`fusion_final` / `fast` / `wide_recall` /
`_template` 再 `extends: "default.yaml"`。因此知识库、元特征权重、归一化设置
只维护一份。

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
| `cross_task` | 是否让分类/回归记录互相推荐；默认 `false`。回归→分类通常无法适配，这类记录不会占名额 |
| `selection_mode` | `quality`（旧版：全局按质量降序）或 `fusion`（质量/排名/相似度/容量融合打分） |
| `quality_field` | `config_quality`（NPS − 源难度）或 `nps`（源内归一化表现） |
| `fusion_weights` | `fusion` 模式的四项权重：`quality` / `rank` / `similarity` / `capacity` |
| `capacity_floor` / `capacity_ceiling` | 训练容量映射到 `[0,1]` 的区间；容量 = `learning_rate × 树数`（仅 GBDT 家族） |
| `family_prior` | 家族先验分（0–1），RF/ET 可设 1.0 表示“容量不受限” |
| `algorithm_bonus` | 家族加减分，可用来压低明显不适合目标任务的家族 |
| `per_source_limit` | 候选池中每个源最多取几条；`null` 时由 `n_push`/`top_k_config` 推导 |
| `per_source_family_limit` | 候选池中每个源对每个家族最多取几条（保家族多样性） |
| `dedup_configurations` | 相同可执行参数只评估一次（不同源可能推荐同一组参数） |
| `diversity_slots` | 探索名额数：从指定家族轮转挑若干条提到队列最前面 |
| `diversity_per_source` | 每个源最多贡献几条探索名额 |
| `diversity_families` | 参与探索名额轮转的家族列表 |
| `task_overrides` | 按 `classification` / `regression` 覆盖上面任意字段；在解析前合并 |

`selection_mode: fusion` 的排序分：

```text
score = w_quality·quality + w_rank·rank_score + w_similarity·normalized_similarity
        + w_capacity·capacity_component + algorithm_bonus[family]
```

其中 `capacity_component` 由 `family_prior[family]` 与容量区间共同决定；
随机森林/极端随机树没有 `learning_rate`，直接用家族先验。`diversity_slots`
在此排序之后执行：按家族轮转把探索候选插到队首，再按常规来源/家族/去重
规则装填队列。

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

> 上图是 `selection_mode: quality` 的旧流程。`selection_mode: fusion` 时，
> Phase 2 的候选池改为按 `per_source_limit` / `per_source_family_limit`
> 取样（通常上千条），排序用上一节的融合分；其余适配、来源/家族上限、
> 去重与回填规则不变。`default` / `fusion_final` 都使用 fusion。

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
