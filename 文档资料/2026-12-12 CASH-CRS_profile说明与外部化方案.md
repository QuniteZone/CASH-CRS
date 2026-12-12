# CASH-CRS profile：当前 default 是什么、为什么要外部化、V9 怎么改

- 日期：2026-12-12
- 当前 V9 使用：`method_options.profile: cash_crs_kamg_v9`
- 当前 V9 profile 文件：`Config/cash_crs/profiles/cash_crs_kamg_v9.yaml`
  （2026-12-12 从 `default.yaml` 冻结的副本；删除 CASH-CRS 不影响 V9）
- `default` 原件：`Config/cash_crs/profiles/default.yaml`
- 基座：`Config/default.yaml`（知识库、元特征、归一化等）

---

## 1. 当前 `default` 是哪个文件

```text
Config/cash_crs/profiles/default.yaml
```

文件开头写得很明确：

```yaml
# 2026-10-24 起，default 指向本轮 35 数据集调优得到的最佳配方，与
# fusion_final.yaml 完全一致（两者内容必须同步修改）。
```

关键检索参数：

```yaml
retrieval:
  similarity_mode: multi_view
  top_k_sim: 50
  top_k_config: 50
  n_push: 2
  algorithm_n_push: 15
  leave_one_out: true
  cross_task: true
  selection_mode: fusion
  quality_field: nps
  per_source_limit: null
  per_source_family_limit: 3
  dedup_configurations: true

  fusion_weights:
    quality: 0.20
    rank: 0.05
    similarity: 0.05
    capacity: 0.70

  capacity_floor: 3.0
  capacity_ceiling: 300.0

  family_prior:
    random_forest: 1.0
    extra_trees: 1.0
    hist_gradient_boosting: 0.90
    ...

  task_overrides:
    regression:
      capacity_floor: 10.0
      capacity_ceiling: 300.0
    classification:
      quality_field: config_quality
      per_source_limit: 20
      fusion_weights:
        quality: 0.97
        rank: 0.02
        similarity: 0.01
        capacity: 0.0
      diversity_slots: 8
      ...
```

也就是说，V9 的 50 条队列不是随机来的，而是按这套在旧 35 个 benchmark 上选出的检索配方排序的。

---

## 2. 为什么“重跑一次 V9”不解决

V9 运行时只是：

1. 读取 `Config/cash_crs/profiles/cash_crs_kamg_v9.yaml`（default 的冻结副本）；
2. 按 `retrieval` 参数检索队列；
3. 评估队列 + LLM 生成。

它**不会在 V3 上重新选择** `fusion_weights / capacity / per_source_limit / family_prior`。  
所以重跑 V9 只是用同一套已调好的先验再跑一遍；profile 的 tuning-on-benchmark 仍然存在。

V9 配置没有写错；`profile: cash_crs_kamg_v9` 是刻意冻结的 default 副本。问题在于这个先验是在测试 benchmark 上选的。

---

## 3. 三种可选修法

### 方案 A：外部 profile（推荐）

1. 选一组**与 V3 完全不相交**的数据集（可以来自 `DATA/Storage/cash_kb.db` 的外部 344 个数据集，或另找 held-out）；
2. 在这组外部数据上跑 CASH-CRS profile 选择流程（比较候选 `fusion_weights / capacity / per_source...`）；
3. 把胜出的配方冻结成：

```text
Config/cash_crs/profiles/cash_crs_kamg_v9_external.yaml
```

4. V9 改：

```yaml
method_options:
  profile: cash_crs_kamg_v9_external
```

5. V3 只在冻结后测一次。

`cash_crs_kamg_v9_external.yaml` 可以 `extends: "../../default.yaml"` 继承知识库/元特征基座，但 `retrieval` 段必须是**外部数据选出的值**，不能直接抄 `default.yaml`。

### 方案 B：leave-one-dataset-out profile

对每个目标数据集，用它之外的数据选 profile；V9 每次 run 传不同 `--profile`。  
成本高（30 个目标 × profile 选择），但最严格。

### 方案 C：预注册固定 profile

不调参，直接使用 CASH-CRS 论文的默认检索参数，或一个在 V3 之前就冻结的旧 profile。  
V3 只测一次；论文中说明“未在 V3 上调参”。这比“在 V3 上调过再跑”干净。

---

## 4. 如果暂时接受 tuning-on-benchmark

那就保留 `default`，V9 跑一次即可得到 V9 数字；但论文必须明确写：

> CASH-CRS retrieval profile was selected on the 35-dataset development benchmark; V3 is its 30-dataset subset. Results are not an unbiased generalization estimate.

否则审稿人可以直接否定。

---

## 5. 一句话

**是的，严格做法就是为 V9 新建一个外部 profile 文件（如 `external_v1.yaml`），把 V9 的 `method_options.profile` 指过去；但关键不是“新建文件”，而是“这个文件里的检索参数必须在 V3 之外选出来”。**  
只重跑 V9、不改 profile，等于用同一套在 V3 上调过的先验再跑一遍。
