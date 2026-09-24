# AutoCASH（AC）复现现状与隐患分析

> 记录日期：2026-09-17
> 分析对象：`baselines/hpo/ac.py`、`baselines/hpo/ac_repro/`、`baselines/core/search_space.py`
> 参考论文：`1.基线相关论文及阅读报告/Auto-CASH：A meta-learning embedding approach for autonomous classification algorithm selection/full.md`
> 性质：**只读代码审查**（未运行任何脚本，未修改任何文件）
> 结论摘要：**AC 目前等于"在 random_forest 上跑 GA，用 `2dplanes_727` 的默认配置做种群种子"。元学习能力 0%，剪枝能力 0%。**

---

## 0. 结论速览

| 维度 | 现状 |
|---|---|
| 是否用了统一搜索空间 | ✅ 用了 `baselines/core/search_space.py`（离线 + 在线），但**名义统一、实际不同**（见 §1） |
| 是否完整复现论文 | ❌ 仅 GA-HPO 一步真正可跑；离线元学习、Potential Priority、Fast-forward 全部失效 |
| 端到端是否跑通过 | ❌ 从未跑通。离线只完成 2/360 个数据集就中断（timeout） |
| 最致命问题 | **H1**（Potential Priority 结构上在线不可达：要么死、要么漏）+ **H2**（唯一能触发时静默清空搜索空间） |

---

## 1. 搜索空间：是否使用了 `baselines/core/search_space.py`

**答案：是。** AC 的离线与在线两处都直接复用统一空间的注册表与构造函数，但存在三处关键偏离。

### 1.1 引用点（可核对）

| 位置 | 引用内容 |
|---|---|
| [ac.py:56](baselines/hpo/ac.py#L56) | `from baselines.core.search_space import _SUBSPACE_BUILDERS, build_search_space` |
| [ac.py:1108-1113](baselines/hpo/ac.py#L1108-L1113) | `_build_full_space()` → `build_search_space(include=[algorithm], seed=...)`，**未传 `task_type`** |
| [ac.py:1051-1065](baselines/hpo/ac.py#L1051-L1065) | `_build_pruned_space()` 用 `self._priority.has_pair(dataset, algorithm)` 决定保留哪些算法 |
| [ac.py:1067-1106](baselines/hpo/ac.py#L1067-L1106) | `_build_narrowed_space()` 用 `CategoricalHyperparameter("__choice__", choices=[algorithm], ...)` 把算法维度**冻结为单值** |
| [ac.py:475-481](baselines/hpo/ac.py#L475-L481) | `_get_all_hp_names()` → `[hp.name for hp in cs.get_hyperparameters()]`（**不带前缀**） |
| [build_meta_database.py:79](baselines/hpo/ac_repro/phase1/build_meta_database.py#L79) | `_SUBSPACE_BUILDERS` 同样被离线库导入 |
| [build_meta_database.py:137-161](baselines/hpo/ac_repro/phase1/build_meta_database.py#L137-L161) | `_make_default_config_and_space` — **每个 (dataset, model) 只产 1 条配置**（默认配置） |
| [search_space.py:775-818](baselines/core/search_space.py#L775-L818) | `_SUBSPACE_BUILDERS` 注册表（23 个模型） |
| [search_space.py:33-97](baselines/core/search_space.py#L33-L97) | `build_search_space(include=..., exclude=..., seed=42, task_type=None)` |

### 1.2 三处"名义统一、实际不同"

1. **不使用 runner 注入的 `cs` 实例**
   真正带 `task_type` 构建空间的唯一位置是 [runner.py:77-79](baselines/evaluation/runner.py#L77-L79)。AC 内部 `_build_full_space()` 自己重新 `build_search_space(...)`，只在异常时才回落到 `self.cs.sample_configuration()`（[ac.py:964](baselines/hpo/ac.py#L964)）。→ 外部传入的空间配置对 AC 基本无效。

2. **`__choice__` 被冻结成单值**
   `_build_narrowed_space()` 把 `__choice__` 写成 `choices=[algorithm]`（[ac.py:1072-1074](baselines/hpo/ac.py#L1072-L1074)），整轮 run 内算法不可再变。这与论文"剪枝后仍在候选集内做 CASH"的语义不同——AC 退化成了 **pure HPO**。

3. **未传 `task_type`**
   [ac.py:1108-1113](baselines/hpo/ac.py#L1108-L1113) 未传 `task_type`，默认 `None`。在回归任务下会命中 `_CLS_REGISTRY` 缺失的模型并 `KeyError`（见 H6）。

---

## 2. 复现完整度：对照论文 Algorithm 1

论文 Algorithm 1（`full.md:145-175`）步骤 → 本地状态：

| 论文步骤 | 论文位置 | 本地实现 | 状态 |
|---|---|---|---|
| L1-4 构建经验库 | Alg.1 L1-4 | `ac_repro/phase1/build_meta_database.py` | ⚠️ 仅完成 2/360 数据集 |
| L5 DQN 选元特征（23→7） | Alg.1 L5 | 硬编码 `META_FEATURE_NAMES`（[ac.py:67-75](baselines/hpo/ac.py#L67-L75)） | ⚠️ 结果被固化，**无 DQN** |
| L6-9 生成 metadata | Alg.1 L6-9 | `meta_features.py`（与 ac.py 重复实现） | ⚠️ 分布与在线不一致（H3） |
| L10-12 训练 RF 元学习器 | Alg.1 L10-12 | `RFMetaLearner`（[ac.py:208-333](baselines/hpo/ac.py#L208-L333)） | ❌ `meta_learner.pkl` 不存在 |
| L13-15 Potential Priority 剪枝 | §3.5.1, Eq.5 | `PotentialPriority`（[ac.py:341-481](baselines/hpo/ac.py#L341-L481)） | ❌ 在线结构不可达（H1）+ 前缀不一致（H2） |
| L16 Fast-forward 初始化 | §3.5.2 | `FastForwardInit`（[ac.py:489-583](baselines/hpo/ac.py#L489-L583)） | ❌ 数据集命名不匹配 → 静默失效 |
| L17-18 GA 超参优化 | Alg.1 L17-18 | `GAHPO`（[ac.py:598-872](baselines/hpo/ac.py#L598-L872)） | ✅ 可跑 |
| Eq.4 评估指标 Fscore = acc × AUC | §3.3 | `evaluate.py:153` `best_run.accuracy * best_run.roc_auc` | ✅ 公式对，但 GA 适应度用的是 `1-roc_auc`（H4） |

**净效果**：AC 现在等于"在 `random_forest` 上跑 GA，用 `2dplanes_727` 的默认配置做种群种子"。元学习能力 0%，剪枝能力 0%。

---

## 3. 缺失产物清单（含时间戳证据）

| 产物 | 期望 | 实际 | 证据 |
|---|---|---|---|
| `baselines/hpo/meta_features.csv` | 360 数据集 × 22 模型 | **仅 2 行**（`2dplanes_727`、`APSFailure_41138`） | mtime `Jul 28 14:11` |
| `baselines/hpo/all_data.pkl` | 360×22 条含 config/metric | **44 keys** = 2 数据集 × 22 模型，**每个仅 1 条配置** | mtime `Jul 28 14:11` |
| `baselines/hpo/meta_learner.pkl` | RF 元学习器 | **不存在** | — |
| `baselines/hpo/select_features.pkl` | DQN 选特征结果 | **不存在** | — |
| `baselines/hpo/loo_results.csv` | LOO 验证结果 | **不存在** | — |
| `baselines/hpo/autocash_evaluation_results.csv` | 在线评测结果 | **不存在** | — |
| `baselines/hpo/meta_datas/` | 离线中间数据 | **目录不存在** | — |
| `ac_repro/backup_20260730_141321/`、`backup2_20260730_150212/` | 备份日志 | 356 行日志，**在 timeout 处戛然而止** | `Jul 30` 日志 |
| 日志中断点 | — | `hist_gradient_boosting timed out (>1800s)` / `random_forest timed out (>1800s)`；`Classification datasets: 360/423` | 备份日志第 82 行 |

→ **AC 从未端到端跑通过。**

---

## 4. 隐患清单 H1–H9（按严重度排序）

### H1 —— Potential Priority 在线结构不可达（致命·设计级）

- [ac.py:1051-1056](baselines/hpo/ac.py#L1051-L1056)：`_build_pruned_space` 以 **目标数据集名** 为 key 去查 `self._priority.has_pair(self.exp_config.dataset, algorithm)`。
- 但离线库的 key 是 `f"{ds_name}:::{model_name}"`（[build_meta_database.py:551](baselines/hpo/ac_repro/phase1/build_meta_database.py#L551)），且 [build_meta_database.py:137-161](baselines/hpo/ac_repro/phase1/build_meta_database.py#L137-L161) **每个 (ds, model) 只存 1 条默认配置**。
- 双重后果：
  1. 若目标数据集**在**经验库中 → 直接泄露（用目标集自身的结果指导剪枝）。
  2. 若目标数据集**不在**库中（正常情况）→ 查不到 → 走 fallback。
- 而 fallback 条件 `if len(configs) < 5: return self._get_all_hp_names(model_name)`（[ac.py:371-376](baselines/hpo/ac.py#L371-L376)）会**因为"每对只有 1 条配置"而永远成立** → 剪枝逻辑永不生效。
- **一句话**：要么死、要么漏。

### H2 —— 两条返回路径前缀不一致，静默清空搜索空间（致命·实现级）

- `PotentialPriority` 有两条返回路径：
  - RF 路径：`compute_for_pair` 经 `pd.get_dummies(X, drop_first=True)` 后返回**带前缀**的列名（[ac.py:386-388](baselines/hpo/ac.py#L386-L388)、[400-406](baselines/hpo/ac.py#L400-L406)）。
  - fallback 路径：`_get_all_hp_names` 返回**不带前缀**的 `hp.name`（[ac.py:475-481](baselines/hpo/ac.py#L475-L481)）。
- 下游 `_build_narrowed_space` 用 `if hp.name in important_set`（[ac.py:1084-1086](baselines/hpo/ac.py#L1084-L1086)）匹配 `hp.name`（不带前缀）。→ RF 路径给出的带前缀名字**永远匹配不上**，`important_set` 视为空 → 空间被清空。
- 附加：`zip(feature_cols, importances[:len(feature_cols)])`（[ac.py:400-406](baselines/hpo/ac.py#L400-L406)）在 `get_dummies` 展开列之后，**重要度与名字已错位**。
- **一句话**：保证它在唯一能触发的情况下静默把空间清空。

### H3 —— 离线/在线元特征分布不一致（高）

- 离线在算元特征**之前**先把特征数裁到 `_MAX_FEATURES = 2000`（[build_meta_database.py:444-453](baselines/hpo/ac_repro/phase1/build_meta_database.py#L444-L453)、[:94](baselines/hpo/ac_repro/phase1/build_meta_database.py#L94)）。
- 在线侧无此裁剪 → 同一数据集在两侧落进**不同的特征子空间**，元特征不可比。

### H4 —— 三套互不一致的指标/流水线约定（高）

- 论文 Eq.4：`Fscore = accuracy × AUC`（§3.3）。
- GA 适应度：`1 - roc_auc`（[evaluate.py:126](baselines/hpo/ac_repro/evaluate.py#L126)）。
- 结果记录：`best_run.accuracy * best_run.roc_auc`（[evaluate.py:153](baselines/hpo/ac_repro/evaluate.py#L153)）。
- 另：离线标签流水线（[build_meta_database.py:490-520](baselines/hpo/ac_repro/phase1/build_meta_database.py#L490-L520)：自有 `get_dummies(drop_first=True)` + `fillna(0.0)` + 分层切分，**无标准化**）与在线训练流水线（[data.py:243-303](baselines/core/data.py#L243-L303)：含**标准化**）不同 → 离线学到的"算法好坏"不迁移到在线。

### H5 —— GA 算子在条件空间上静默失效（中高）

- `_crossover` 裸 `except: return copy.deepcopy(parent1)`（[ac.py:759-766](baselines/hpo/ac.py#L759-L766)）。
- `_mutate` 裸 `except: return config`（[ac.py:819-822](baselines/hpo/ac.py#L819-L822)）。
- 条件/禁止子句一旦触发异常，算子**静默退化为不变**（等同无交叉/无变异），且不报错。

### H6 —— 无 `task_type` 保护 → 回归任务静默全崩（中高）

- `_build_full_space` 未传 `task_type`（[ac.py:1108-1113](baselines/hpo/ac.py#L1108-L1113)）。
- [models.py:22-23](baselines/core/models.py#L22-L23) 的 `_CLS_REGISTRY` / `_REG_REGISTRY` 分离；分类专用模型在 `task_type="regression"` 下 `KeyError`。AC 无守卫。

### H7 —— 无增量 checkpoint + timeout 记为 0 分 + 潜在 KeyError（中高）

- `build_meta_database.py` **只在最后一次**写出 `meta_features.csv` / `all_data.pkl`（[build_meta_database.py:566-574](baselines/hpo/ac_repro/phase1/build_meta_database.py#L566-L574)）→ 中途挂掉就全丢（与 §3 观测到的"只落 2 行"吻合）。
- timeout（`_MODEL_TIMEOUT = 1800`）被记为 `fscore=0.0`，与"真差"不可分。
- 两条提前返回路径产出的 dict **缺 `config_dict` / `accuracy` / `roc_auc`**（[build_meta_database.py:323](baselines/hpo/ac_repro/phase1/build_meta_database.py#L323)、[328-330](baselines/hpo/ac_repro/phase1/build_meta_database.py#L328-L330)）→ 汇总处 [543](baselines/hpo/ac_repro/phase1/build_meta_database.py#L543)/[551](baselines/hpo/ac_repro/phase1/build_meta_database.py#L551) 潜在 `KeyError`。

### H8 —— 内存/IO 风险（中）

- `temp_data/` 约 **22 GB**，单 CSV 达 **7.95 GB** → 三处全量读入会 OOM。
- 行采样到 10000（[build_meta_database.py:304-316](baselines/hpo/ac_repro/phase1/build_meta_database.py#L304-L316)）的分层失败 fallback 之前报告过的 bug **已修复**，但特征采样发生在元特征之前（见 H3）。

### H9 —— 杂项（低，但会叠加）

| 项 | 位置 |
|---|---|
| 全局 RNG 播种 `random.seed` / `np.random.seed` | [ac.py:613-614](baselines/hpo/ac.py#L613-L614) |
| 可变默认参数 `ga_config: GAConfig = GAConfig()` | [ac.py:607](baselines/hpo/ac.py#L607) |
| 模糊 key 匹配 `key.endswith(hp_name) or hp_name.endswith(key)` | [ac.py:837-839](baselines/hpo/ac.py#L837-L839) |
| `tell` 忽略 `info.config` | [ac.py](baselines/hpo/ac.py) 内 |
| `n_generations` off-by-one / "return best" 分支不可达 | [ac.py:916-923](baselines/hpo/ac.py#L916-L923) |
| `__choice__` 未从特征列排除 | [ac.py:378-381](baselines/hpo/ac.py#L378-L381)（pandas 1.5.3 下不报错，但语义错误） |
| 元特征代码在 `ac.py` 与 `meta_features.py` 重复实现 | 漂移风险 |
| `examples/run_ac.py` 传 `dataset="iris"`，而元库用 `iris_61` | 命名不匹配，静默关闭剪枝/快进 |

> 注：`X.fillna(X.mean())`（[ac.py:386-388](baselines/hpo/ac.py#L386-L388)）在字符串列 `__choice__` 上，pandas 1.5.3 **不会**抛 `TypeError`（pandas ≥2.0 才会）。故此项降级为"语义错误"而非"崩溃"。

---

## 5. 已确认修复的共享基建问题

对照 [方法总结与搜索空间统一分析.md](方法总结与搜索空间统一分析.md) §3，两处修复**已实际存在**于代码中：

| 修复 | 位置 | 核验 |
|---|---|---|
| `liblinear_svc` 回归路径 `dual` 参数 | [models.py:330](baselines/core/models.py#L330) `mapped.pop("dual", None)` | ✅ 存在 |
| 二分类 `decision_function` 返回 1-D sigmoid | [trainer.py](baselines/core/trainer.py)（`:360` 一带） | ✅ 存在 |

---

## 6. 待处理方向（供后续）

1. **H1**：把 Potential Priority 的 key 从"目标数据集名"改为"元特征空间近邻"（论文 §3.5.1 的 I(A_λi, D_val) 本就该在验证集上算，而非按数据集名查表），并让离线库**每个 (ds, model) 存多条配置**（当前只有 1 条 → 无方差 → RF 学不出东西）。
2. **H2**：统一前缀约定（要么全部去前缀，要么在比对前剥离前缀），并修 `zip` 的对齐（用 `get_dummies` 后的真实列名重取重要度）。
3. **补齐离线产物**：先解决 1800s timeout（降 `_MAX_FEATURES` / 加增量 checkpoint / 分离 timeout 与 0 分记录），再重跑 phase1 → 产出 `meta_learner.pkl`、`select_features.pkl`。
4. **H4**：统一离线/在线流水线与指标口径（建议以在线 `data.py` 为单一真源）。
5. **H6/H7**：加 `task_type` 守卫；给提前返回路径补齐字段。

---

## 更新日志

- 2026-09-17：首次记录。基于只读代码审查（`ac.py` 1162 行、`ac_repro/` phase1 三件套、`search_space.py`、论文 `full.md` 627 行）与产物时间戳核查，形成 H1–H9。
