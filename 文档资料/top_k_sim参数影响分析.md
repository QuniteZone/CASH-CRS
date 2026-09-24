# `top_k_sim` 参数影响分析

## 一、参数定位

`top_k_sim` 是 CRS 两阶段推荐架构中 Phase 1 的核心参数，定义在 `Config/default.yaml` 中：

```yaml
retrieval:
  top_k_sim: 20          # Phase 1: 按相似度检索最相似的多少个数据集
  top_k_config: 25       # Phase 2: 最终推荐多少个配置给下游
  n_push: 2              # Phase 2: 单个源数据集最多入选几个配置
  algorithm_n_push: 2    # 最终推荐的top_k_config中，同算法最多入选几个配置
```

### 当前代码中的读取位置

`experiences/2.CRSHyperparameterOptimization/2_crs_recommend.py` 第 113 行：

```python
top_k_sim = cfg.get("retrieval", {}).get("top_k_sim", 30)          # Phase 1
top_k_config = cfg.get("retrieval", {}).get("top_k_config", 25)    # Phase 2
n_push = cfg.get("retrieval", {}).get("n_push", 2)                 # Phase 2 同源约束
```

---

## 二、`top_k_sim` 在流程中的作用

### 2.1 两阶段架构简述

```
Phase 1: 多视图相似度计算 S_sim → 取 top_k_sim 个最相似数据集
Phase 2: 在检索出的数据集中 → config_score 降序 → 同源约束 → 取 top_k_config 个配置
```

### 2.2 具体流程

```
相似度计算 (compute_sim) → 所有数据集按 S_sim 降序排列
        ↓
Phase 1: 截取前 top_k_sim 个数据集
        ↓
对每个入选数据集：
  ① 算法兼容性过滤
  ② 内部取 score 最高的 n_push 个配置 → 加入 phase2_candidates 池
        ↓
phase2_candidates 按 config_score 全局降序排序
        ↓
Step 3 最终筛选循环：
  - 跳过已达 n_push 的同数据集候选
  - 取满 top_k_config 个
```

### 2.3 关键数据结构

每条候选记录 `cand = (config_score, rid, ds_name, s_sim, algo_idx, config_quality, rank)`

- `cand[0]` = config_score — **主排序键**
- `cand[2]` = ds_name — 源数据集名（数据集级约束用）
- `cand[4]` = algo_idx — 算法类型索引（算法级约束用）

---

## 三、`top_k_sim` 过大的影响分析

### 3.1 计算开销：线性增长

Phase 2 主循环对每个入选数据集都要做过滤、排序操作：

```python
for ds_name, s_sim, _ in selected_datasets:  # 迭代 top_k_sim 次
    compat_mask = np.isin(algos_arr, list(compatible_algos))  # O(records_of_ds)
    cq_gt0_mask = compat_cq > 0                               # O(compatible)
    np.argpartition(-eligible_cq, n_push - 1)[:n_push]        # O(eligible)
```

假设 KB 中每个数据集平均有 ~50 条记录：

| top_k_sim | 遍历数据集数 | 处理记录数（约） |
|-----------|------------|----------------|
| 20 | 20 | 1000 |
| 100 | 100 | 5000 |
| 423（全库） | 423 | ~21000 |

**结论**：计算量线性增长，但和特征提取、模型评估相比是微秒级差异，**计算时间不是主要矛盾**。

### 3.2 候选池膨胀 → 竞争加剧

每个数据集贡献 ≤ `n_push` 个候选，因此候选池上限公式为：

```
max(|phase2_candidates|) = top_k_sim × n_push
```

| top_k_sim | max 候选池 | `top_k_config=25` 的入选率 |
|-----------|-----------|--------------------------|
| 20 | 40 | 62.5%（几乎全进） |
| 50 | 100 | 25% |
| 100 | 200 | 12.5% |
| 423（全库） | 846 | ~3% |

候选池越大，最终 25 个席位的竞争越激烈。但胜出的标准是 **config_score 降序排列**，而非相似度。

### 3.3 核心问题：相似度信号被稀释 ⚠️

这是最重要的分析。看 Step 3 的排序逻辑：

```python
phase2_candidates.sort(key=lambda x: -x[0])  # 按 config_score 降序
```

**config_score 来自源数据集自身的性能评估**，与目标数据集无关。而相似度（s_sim）仅决定该数据集能否进入候选池，**不参与最终排序**。

#### 举例说明

| 候选 | 源数据集 | 与目标相似度 | config_score | 出现条件 |
|------|---------|------------|-------------|---------|
| A | Dataset_1 | **0.95**（非常相似） | 0.82 | 任何 top_k_sim 都出现 |
| B | Dataset_1 | **0.95**（非常相似） | 0.78 | 任何 top_k_sim 都出现 |
| C | Dataset_30 | **0.45**（不太相似） | **0.99** | 仅在 top_k_sim≥30 时 |
| D | Dataset_30 | **0.45**（不太相似） | **0.97** | 仅在 top_k_sim≥30 时 |

#### 排序结果对比

```
top_k_sim=20 时的 top-25:          top_k_sim=100 时的 top-25:
1. A(config_score=0.82, sim=0.95)   1. C(config_score=0.99, sim=0.45)  ← 新挤入
2. B(config_score=0.78, sim=0.95)   2. D(config_score=0.97, sim=0.45)  ← 新挤入
...                                 3. A(config_score=0.82, sim=0.95)  ← 被挤到后面
                                     4. B(config_score=0.78, sim=0.95)
```

**C 和 D 虽然 config_score 高，但因为来自不相似的数据集，其超参数大概率不适用于目标数据集。** 而原本来自高相似度数据集的 A 和 B 被挤到后面甚至挤出 top-25。

#### 本质问题

> 相似度只是"入场券"，config_score 才是"排名分"。

`top_k_sim` 越大，相似度这张入场券越不值钱，整个推荐越趋近于 **"推荐知识库里总体表现最好的配置"** 而非 **"推荐最适配这个数据集的配置"**。

### 3.4 与 `algorithm_n_push` 的关联

| 维度 | 描述 |
|------|------|
| 正面关联 | `top_k_sim` 越大，算法多样性越高（更多数据集→更多不同算法配置），`algorithm_n_push` 发挥作用的空间更大 |
| 负面关联 | 但排序只看 config_score，如果 KB 中某算法（如 XGBoost）普遍高分，算法多样性反而降低 |
| 结论 | `algorithm_n_push` 在 `top_k_sim` 大时更加必要，可以防止高分算法垄断；在 `top_k_sim` 小时可能根本不会触发 |

### 3.5 `top_k_sim` 与 `n_push` 的联合边界效应

`top_k_sim` 过小可能导致候选池填不满 `top_k_config`：

```
top_k_sim=20, n_push=2, top_k_config=25
→ 最多 40 个候选，离 25 很近
→ 其余空缺由 generate_baselines 补充
```

---

## 四、过大 vs 过小的全面权衡

| 维度 | `top_k_sim` 偏小（<30） | `top_k_sim` 偏大（>100） |
|------|----------------------|------------------------|
| **计算速度** | 快 | 慢（但非瓶颈） |
| **候选充足性** | 可能填不满 top_k_config | 充裕 |
| **相似度相关性** | **强**（来源都是高度相似数据集） | **弱**（大量不相似数据集进入） |
| **配置多样性** | 低（数据集少，算法少） | 较高（但高分算法可能垄断） |
| **config_score 作用** | 排序区分度低（大家分数接近） | **实际成为唯一排序标准**（喧宾夺主） |
| **baseline 依赖** | 强（空缺靠基线补） | 弱 |
| **algorithm_n_push 效果** | 可能不触发 | **更有效也更必要** |

---

## 五、建议方向（仅供探讨，不涉及代码修改）

1. **混合排序**：考虑将排序公式改为 `rank_score = α × config_score + β × s_sim`，使相似度参与最终排序
2. **动态阈值**：根据相似度分布的 elbow 点自动确定 top_k_sim（而非固定值），排除相似度急剧下降的数据集
3. **分层截断**：至少保证来自极高相似度（如 sim > 0.9）数据集的配置有保底席位

---

## 附：相关代码位置

| 内容 | 文件 | 行号 |
|------|------|------|
| top_k_sim 读取 | `2_crs_recommend.py` | 113 |
| Phase 1 截取 | `2_crs_recommend.py` | 159-161 |
| 数据集内 top n_push | `2_crs_recommend.py` | 222-226 |
| 全局 config_score 排序 | `2_crs_recommend.py` | 246 |
| 最终筛选循环（数据集级 n_push） | `2_crs_recommend.py` | 249-259 |
| 相似度计算核心 | `retrieval.py` | 36-152 |
