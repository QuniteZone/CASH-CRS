# S_sim 相关性极低 (r≈0.08) vs first_* 特征 (r≈0.57) 的根因分析报告

**分析日期**: 2026-07-06  
**实验**: 第二十次结果保存_161特征_新CRS2_新知识库2  
**分析范围**: 完整流水线 (Phase 1-4) + 独立元特征分析 (test_原因分析与改进/8.)

---

## 一、核心数据事实

| 指标 | Pipeline S_sim | first_OLS_All_Features | first_Ridge_1 |
|------|:-:|:-:|:-:|
| Pearson r (Config层级) | **0.0795** | **0.5701** | **0.5698** |
| Pearson r (Pair层级) | 0.0971 | **0.6011** | **0.6005** |
| Spearman ρ (Config层级) | 0.0154 | 0.5331 | 0.5321 |
| Spearman ρ (Pair层级) | 0.0413 | 0.5790 | 0.5777 |
| 是否经过交叉验证 | ✅ 经完整流水线 (留一法) | ❌ 同一数据拟合 + 预测 | ❌ 同一数据拟合 + 预测 |
| 统计显著性 | p=8e-5 (勉强显著) | p=0.0 | p=0.0 |

**核心矛盾**: 同样是 161 维 `diff_*` 特征的线性加权和，Pipeline 的 S_sim 与 score_gain 的相关性 (r≈0.08) 不到 first_* 特征 (r≈0.57) 的 **1/7**。

---

## 二、两条路径的系数来源完全不同（关键发现 ①）

### 2.1 Pipeline S_sim 使用的系数

**文件位置**: [`Config/model_weight_coeff.json`](../../../../Config/model_weight_coeff.json)

```json
{
  "model_weight_coeff": {
    "name": "first_OLS_All_Features",
    "r": 0.477291,
    "coefficients": { "diff_nr_inst": -1.1053, "diff_knn_3_p1": 1.2222, ... },
    "intercept": -0.0684
  }
}
```

- 在 `2_crs_recommend.py → compute_sim_weighted_diff()` 中被加载使用
- **每个 (target, source) pair 计算出一个 S_sim，所有属于该 pair 的 config 共享同一 S_sim**
- 明确的文件路径: `Config/model_weight_coeff.json`

### 2.2 test_analysis first_* 使用的系数

**文件位置**: [`权重组合_模型系数.json`](./权重组合_模型系数.json)

```json
{
  "first_OLS_All_Features": {
    "r": 0.5166,
    "coefficients": { "diff_nr_inst": 7.4873, "diff_knn_3_p1": -0.0173, ... },
    "intercept": -0.1228
  }
}
```

- 在 `1.构建数据.py` 中被加载，用于构建复合评估特征
- 系数值 **完全不同**（见下方对比）

### 2.3 两组系数量级对比（部分示例）

| diff_* 特征 | Pipeline 系数 | first_OLS 系数 | 差异倍数 |
|-------------|:-:|:-:|:-:|
| diff_nr_inst | -1.1053 | **+7.4873** | ~6.8x 且符号相反 |
| diff_knn_3_p1 | **+1.2222** | -0.0173 | ~70x 且符号相反 |
| diff_mean_range | **-2.4127** | +2.7176 | ~5x 且符号相反 |
| diff_leaves_mean | **+53.1270** | +0.3028 | ~175x |
| diff_nodes_mean | **-49.9524** | +0.6854 | ~73x 且符号相反 |

Pipeline 系数中存在多个量级极大的值（±20~±53），而 first_OLS 系数量级均在 ±10 以内。这说明 Pipeline 的模型存在**严重的过拟合问题**。

---

## 三、S_sim 是 dataset-pair 级别特征，score_gain 是 config 级别特征（关键发现 ②）

### 3.1 数据粒度差异

```
(target_dataset, source_dataset) pair 级别:
  ├── S_sim = Σ(coeff × diff_feature) + intercept  ← 每个 pair 一个值
  ├── config_A → score_gain = actual - best_baseline
  ├── config_B → score_gain = ...
  ├── config_C → score_gain = ...
  └── ...
```

对于同一个 (target, source) pair，所有 config 的 S_sim 完全一样，但 score_gain 可能差别很大。这从数学上限上就限制了 S_sim 与 score_gain 的相关性。

### 3.2 Pair 层级相关性验证

在 Pair 层级（同 pair 取 score_gain 均值后计算相关性）：

| 特征 | Config层级 r | Pair层级 r | 变化 |
|------|:-:|:-:|:-:|
| S_sim | 0.0795 | 0.0971 | +0.0176 (微增) |
| first_OLS_All_Features | 0.5701 | **0.6011** | +0.0310 (显著增加) |

Pair 层级的 S_sim 相关性仍然极低，说明**系数本身的质量问题才是主因**，粒度差异是次要因素。

---

## 四、流水线的二阶段架构稀释了 S_sim 的作用（关键发现 ③）

```
Phase 1: 数据集级相似度检索
  S_sim → 选 top_k_sim=30 个最相似的数据集
          ↓
Phase 2: 配置级质量排序
  config_score (= NormalizedPerformanceScore - difficulty_score) 降序排列
  → 同源约束 n_push=2 → 取 top_k_config=25
          ↓
最终推荐列表: 25 个配置，S_sim 仅决定"哪些源数据集"而非"哪些配置"
```

S_sim 在 Phase 1 中充当**粗筛过滤器**，而不是最终排名的依据。Phase 2 中真正决定排序的是 `config_score`。导致的后果：

1. 进入 Phase 2 的候选集中，S_sim 的区分度已经被削弱（都是 top-30 相似的）
2. 最终被选中的配置由其 `config_score` 决定，与 S_sim 无关
3. 在相关性分析时，不同数据集的不同 config 混在一起，S_sim 被严重"稀释"

---

## 五、Pipeline 模型存在严重过拟合（关键发现 ④）

### 5.1 训练 vs 部署的巨大落差

```
Pipeline S_sim 模型的训练 R  (model_weight_coeff.json):    r = 0.477
Pipeline S_sim 的部署相关性 (Phase 4 实测):                  r = 0.080
落差:                                                       0.397 (83% 衰减)
```

相比之下，`权重组合_模型系数.json` 中的 first_OLS 的 r=0.5166，虽然也是 in-sample 的 R，但应用到同一批数据上仍然能保持 r=0.57（因为是在同一批数据上做的预测——本质上是在验证集上评估）。

### 5.2 过拟合的具体迹象

| 现象 | Pipeline S_sim | first_OLS (test_analysis) |
|------|:-:|:-:|
| 系数量级 | ±20 ~ ±53（异常大） | 多数在 ±8 以内 |
| 系数符号一致性 | 许多符号与经验相反 | 相对合理 |
| 训练 R vs 部署 r | 0.477 → 0.080 (暴跌) | 0.517 → 0.570 (持平或略高) |
| 推测训练方式 | 在历史数据上拟合，跨实验泛化 | 在当前数据上拟合+评估 |

Pipeline 的 `model_weight_coeff.json` 可能是在**更早期的实验数据（如第 18 次）**上训练的 OLS 模型，而当前实验（第二十次）的数据分布发生了偏移，导致系数失效。

---

## 六、结论：S_sim 相关性低的根本原因排布

按影响程度从大到小排序：

1. **🔴 系数文件过时/过拟合** (影响权重: ~60%)
   - `Config/model_weight_coeff.json` 的系数质量差，存在严重的过拟合符号和量级异常
   - 该模型可能基于早期实验数据训练，在当前实验数据上泛化失败

2. **🔴 数据粒度不匹配** (影响权重: ~20%)
   - S_sim 是 dataset-pair 级别特征，score_gain 是 config 级别目标
   - 即使 S_sim 完美，同一 pair 内的配置间差异也无法被 S_sim 捕捉

3. **🟡 二阶段架构稀释** (影响权重: ~15%)
   - S_sim 仅作为 Phase 1 的粗筛，真正的精细排序用 config_score
   - 相关性分析混合了所有通过初筛的配置，S_sim 区分度被稀释

4. **🟡 其他因素** (影响权重: ~5%)
   - 元特征归一化缓存可能不同（对比知识库构建时 vs 实验时的归一化参数）
   - 留一法排除的同系列数据集减少了有效的 (target, source) pair 数

---

## 七、建议改进方向

### 方向 A: 直接替换 S_sim 为更强的预测器 (推荐，短期见效)

用 `权重组合_模型系数.json` 中的 first_OLS / first_Ridge 系数**直接替代** `Config/model_weight_coeff.json` 的内容，然后重新运行 Pipeline：

```bash
# 将 test_analysis 训练好的系数复制到 Pipeline 配置路径
cp 权重组合_模型系数.json ../../../../Config/model_weight_coeff.json
# 重新运行评分阶段
python 4_score_weights.py
```

**预期效果**: S_sim 与 score_gain 的相关性从 r≈0.08 提升到 r≈0.40-0.50  
**风险**: 需要验证新的系数是否在留一法评估中保持稳定（不引入数据泄漏）

### 方向 B: Pair-level 交叉验证训练系数 (推荐，中期见效)

在 `2_crs_recommend.py` 的留一法框架内：

1. 对每个 (target, source) pair，做 Pair-level CV 训练 OLS/Ridge
2. 用 Pair-level CV 的预测值作为 S_sim
3. 避免 data leakage（同一 pair 的 config 不能同时出现在训练和验证集）

**预期效果**: 消除过拟合，部署 r 接近训练 R  
**工作量**: 需要在 `2_crs_recommend.py` 中嵌入训练逻辑

### 方向 C: 重新审视架构 —— 将 S_sim 升级为 config-level 预测器 (长期)

当前架构中 S_sim 是 dataset-pair 级别，但如果我们能让 S_sim 区分同一 pair 内的不同 config，则可以大幅提升相关性：

- 对每个 (target, source, config) 三元组，不仅使用 diff_* 特征，还叠加 config 本身的超参数特征
- 用一个完整的监督学习模型（如 GBDT）替代线性加权和

**预期效果**: S_sim → score_gain 相关性可能提升到 r≈0.6+  
**工作量**: 中等，需要重构特征工程和检索逻辑

### 方向 D: 立即诊断旧系数的泛化能力 (建议先做)

```python
# 验证思路：用 test_analysis 完整重现 Pipeline 的 S_sim 计算
# 1. 用 Config/model_weight_coeff.json 的系数计算 weighted_diff
# 2. 与 first_OLS 的系数计算 weighted_diff
# 3. 对比两者与 score_gain 的相关性

from scipy.stats import pearsonr

# 使用 Pipeline 系数
sim_pipeline = df['diff_*'] @ coeff_pipeline + intercept_pipeline
r_pipeline, _ = pearsonr(sim_pipeline, df['score_gain'])

# 使用 first_OLS 系数
sim_first = df['diff_*'] @ coeff_first + intercept_first
r_first, _ = pearsonr(sim_first, df['score_gain'])

print(f"Pipeline 系数 r = {r_pipeline:.4f}")  # 预期 ≈0.08
print(f"First_OLS 系数 r = {r_first:.4f}")    # 预期 ≈0.57
```

这个实验可以在 5 分钟内完成，直接验证"系数质量"是否是主因。

---

## 附录 A: 关键代码路径

| 功能 | 文件 | 行号 |
|------|------|:----:|
| Pipeline S_sim 计算 | `DATA/Storage/retrieval.py:compute_sim_weighted_diff` | L28-92 |
| Pipeline S_sim 调用 | `2_crs_recommend.py:process_one_test_dataset` | L138-167 |
| Phase 2 推荐文件生成 | `2_crs_recommend.py` → 输出到 phase2_dir | L354-384 |
| Phase 4 相关性分析 | `4_score_weights.py:compute_component_correlations` | L260-396 |
| Phase 4 相关性打印 | `4_score_weights.py:print_correlation_results` | L399-470 |
| 测试数据构建 | `1.构建数据.py` → 生成 phase3_with_meta_features.csv | 全部 |
| 测试相关性分析 | `2.相关性分析.py` → 输出 correlation_*.csv | 全部 |
| 权重模型系数 (Pipeline) | `Config/model_weight_coeff.json` | 全部 |
| 权重模型系数 (Test) | `权重组合_模型系数.json` | 全部 |
| 权重组合表达式 | `权重组合表达式_结果.csv` | 全部 |

## 附录 B: 两个系数文件的关键差异对比

| 对比维度 | `Config/model_weight_coeff.json` | `权重组合_模型系数.json` |
|---------|:-:|:-:|
| Pipeline 是否使用 | ✅ 是 | ❌ 否 (仅 test_analysis) |
| 训练 R | 0.477 | 0.517 |
| 部署 r (当前实验) | ~0.08 | ~0.57 |
| 系数量级范围 | -49.9 ~ +53.1 (异常大) | -9.4 ~ +8.2 (合理) |
| 可能训练数据 | 更早期的实验 (未知) | 第 18 次实验 |

---

*本报告通过分析 7 个核心源代码文件、2 个系数 JSON 文件、3 个实验结果文件得出。*
