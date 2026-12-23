# 检索配置档（profiles）

本目录保存方法第一阶段的**检索配置档**。目录名 `cash_crs` 为历史命名，当前仅 KRG-CASH 使用；活动配置档为 `profiles/krg_cash.yaml`。

## 当前配置档

| Profile | 说明 |
|---|---|
| `krg_cash.yaml` | KRG-CASH 的冻结检索配方：六视图相似度 + 融合排序 + 分任务覆盖；`extends: "../../default.yaml"` |

KRG-CASH 在 `Config/methods/krg_cash.yaml` 中通过 `method_options.profile: krg_cash` 指定默认配置档；主实验计划和 MFAP 消融计划同样显式指定 `profile: krg_cash`。

## 覆盖关系

```
Config/default.yaml 的 retrieval / meta_features / feature_selection / normalization / paths
        ↓ 被 profile 覆盖
Config/cash_crs/profiles/krg_cash.yaml
        ↓ 被命令行覆盖
--set retrieval.top_k_sim=...
```

知识库、元特征权重、归一化设置只在 `Config/default.yaml` 维护一份，profile 通过 `extends` 继承。

## 使用方法

```bash
cd Methods

# 查看可用 profile
python KRG-CASH/run.py --list-profiles

# 使用默认 profile 打印合并配置
python KRG-CASH/run.py --profile krg_cash --print-config

# 临时覆盖单个检索参数（不写回文件）
python KRG-CASH/run.py --profile krg_cash \
  --set retrieval.top_k_sim=25 \
  --set retrieval.n_push=3 \
  --print-config
```

## 主要检索参数

| 参数 | 含义 |
|---|---|
| `top_k_sim` | 按相似度选择的源数据集数量 |
| `top_k_config` | 目标可执行推荐/队列规模 |
| `n_push` | 每个源数据集最多成功入队配置数 |
| `algorithm_n_push` | 每个 canonical 算法家族最多成功入队配置数 |
| `leave_one_out` | 是否排除与目标同系列的数据集 |
| `similarity_mode` | 相似度计算方式（当前为 `multi_view`） |
| `similarity_decay` | 多视图相似度的指数衰减系数 |
| `cross_task` | 是否允许分类/回归记录跨任务适配 |
| `selection_mode` | `quality` 或 `fusion` |
| `quality_field` | `config_quality` 或 `nps` |
| `fusion_weights` | 融合排序中 quality / rank / similarity / capacity 的权重 |
| `family_prior` / `algorithm_bonus` | 算法家族先验与加减分 |
| `dedup_configurations` | 相同可执行参数只评估一次 |
| `task_overrides` | 按 classification / regression 覆盖检索字段 |

正式运行会写出：

- `<name>.effective-config.yaml`：本次使用的 profile、检索参数、数据集与划分；
- `<name>.recommendation.json`：推荐审计信息（队列、相似度、来源、算法、策略诊断等）。

## 新建 profile

在 `Config/cash_crs/profiles/` 下新建 YAML，并至少写：

```yaml
description: "自定义检索配置"
extends: "../../default.yaml"

retrieval:
  top_k_sim: 60
  top_k_config: 50
  n_push: 2
  leave_one_out: true
  similarity_decay: 0.1
```

然后：

```bash
python KRG-CASH/run.py --list-profiles
python KRG-CASH/run.py --profile my_profile --print-config
```
