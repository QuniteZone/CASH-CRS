# AMLB 数据 `params` 字段分析结论

> **核心问题**: AMLB 数据的 `params` 列包含的是"具体 ML 算法的超参数"还是"AutoML 框架的配置"？
>
> **结论**: 是 **框架级配置**，不是算法级超参数。该数据对"框架选型"层面的 CASH 可用，对"具体 ML 算法+超参数"层面的 CASH 不可用。

---

## 1. 验证方法

从 **5 个独立来源** 交叉验证，避免单一信息源偏差：

| 来源 | 验证内容 |
|------|---------|
| ① 本地 CSV 数据 (`amlb_all.csv`) | 逐框架检查 29,829 行 params 实际内容 |
| ② AMLB 官方文档 | `params` 列定义、results.csv 格式说明 |
| ③ AMLB 源码架构 | `frameworks.yaml` 定义、`exec.py` 参数传递链路 |
| ④ AMLB 论文 (JMLR 2024) | Benchmark 设计哲学：black-box 框架比较 |
| ⑤ OpenML API | Flow/Evaluation 注册粒度为框架级别 |

---

## 2. 逐框架参数分析 (来源① + ③)

| 框架 | params 内容 | 类型 | 说明 |
|------|------------|------|------|
| **RandomForest** | `{n_estimators: 2000}` | ✅ 算法超参 | 基准算法，直接控制 RF |
| **TunedRandomForest** | `{n_estimators: 2000}` | ✅ 算法超参 | RF 调优版 |
| **AutoGluon_benchmark** | `{presets: 'best_quality', _save_artifacts: [...]}` | ❌ 框架配置 | 预设质量等级 |
| **AutoGluon_hq** | `{presets: 'high_quality', _save_artifacts: [...]}` | ❌ 框架配置 | 预设质量等级 |
| **AutoGluon_hq_il001** | `{presets: 'high_quality', infer_limit: 0.01}` | ❌ 框架配置 | 推理速度限制 |
| **autosklearn** | `{_save_artifacts: ['models', 'debug_as_zip']}` | ❌ 框架配置 | 日志/产物保存 |
| **autosklearn2** | `{_askl2: True}` | ❌ 框架配置 | 启用 v2 模式 |
| **H2OAutoML** | `{_save_artifacts: ['leaderboard', 'logs']}` | ❌ 框架配置 | 日志/产物保存 |
| **TPOT** | `{_save_artifacts: ['models']}` | ❌ 框架配置 | 产物保存 |
| **GAMA_benchmark** | `{goal: 'performance'}` | ❌ 框架配置 | 框架优化目标 |
| **MLJAR(B)** | `{mode: 'Compete'}` | ❌ 框架配置 | 竞赛模式 |
| **MLJAR(P)** | `{mode: 'Perform'}` | ❌ 框架配置 | 性能模式 |
| **flaml** | `{}` | N/A | 空（无自定义参数） |
| **lightautoml** | `{}` | N/A | 空（无自定义参数） |
| **constantpredictor** | `{}` | N/A | 基准（无参数） |
| **NaiveAutoML** | `{}` | N/A | 基准（无参数） |

**统计**: 16 个框架中，14 个是框架级配置，仅 2 个基准算法有算法超参。

---

## 3. 官方定义验证 (来源②)

AMLB 官方文档对 `params` 列的明确定义：

> *"if any, a JSON representation of the **params defined in the framework definition**. This allows to see clearly if some tuning was done for example."*

`params` 来源于 YAML 框架定义文件 (`resources/frameworks.yaml`)，是在 benchmark **运行前** 定义的框架配置，**不是** 训练完成后从模型中提取的超参数。

---

## 4. 架构层面验证 (来源③)

AMLB 的框架集成代码 (`exec.py`) 中，参数传递链路为：

```
frameworks.yaml 中的 params 节
  → config.framework_params (TaskConfig 对象)
    → training_params (过滤掉 _ 开头的内部参数)
      → AutoML 框架构造函数 (**training_params)
```

以 MLJAR 为例 (PR #105 源码)：

```python
training_params = {k: v for k, v in config.framework_params.items()
                   if not k.startswith('_')}
automl = AutoML(
    results_path=results_path,
    total_time_limit=config.max_runtime_seconds,
    seed=config.seed,
    **training_params  # 展开为 mode='Compete' 等框架配置
)
```

这些参数直接传给 AutoML 框架的顶层构造函数，**不是** 传给内部某个具体算法模型（如 SVM、XGBoost）的构造函数。

---

## 5. Benchmark 设计哲学验证 (来源④)

AMLB 论文 (Gijsbers et al., JMLR 2024) 明确其设计为 **black-box 框架比较**：

> *"There is nothing uniquely 'AutoML' about the AutoML benchmark. It benchmarks anything for which you write an integration script that takes as input a task and constraint description, and provides predictions as output."*

接口契约仅包含：
- **输入**: 数据集 + 资源约束（时间、内存、CPU）
- **输出**: 预测结果

框架内部"搜索了什么模型、用了什么超参"不在接口契约范围内，也不被记录。

附加证据：`models_count` 列的存在反而证明了这一点——它只记录**训练模型总数**（H2O 平均 483 个，TPOT 平均 2161 个），不记录每个模型的身份和超参。

---

## 6. OpenML API 层面验证 (来源⑤)

AMLB 在 OpenML 上注册的 Flow 为框架级别（uploader=869）：

| Flow ID | 框架 | 粒度 |
|---------|------|------|
| 15509 | autosklearn | 框架级 |
| 16114 | tpot | 框架级 |
| 16115 | h2oautoml | 框架级 |
| 16116 | autoweka | 框架级 |
| 16118 | randomforest | 算法级（单模型） |
| 16119 | tunedrandomforest | 算法级（单模型） |

通过 OpenML Evaluations API 拿到的 evaluation 数据也是关联到这些 **framework-level flow** 的，不是具体模型级别的。

---

## 7. 对 CASH 研究的含义

```
                    params 列包含什么？      AMLB 数据是否适用？
                    ─────────────────      ─────────────────
CASH 层级 1:        AutoML 框架名称        ✅ 可用
(选哪个 AutoML 框架)  (如 AutoGluon)       (dataset, AutoGluon, score)

CASH 层级 2:        具体 ML 算法名称       ❌ 不可用
(框架内选具体算法)     (如 SVM, RF)         (params 无此信息)

CASH 层级 3:        算法的超参数值         ❌ 不可用
(算法+超参联合搜索)    (如 C=1.0, gamma=0.1) (params 无此信息)
```

**AMLB 数据的本质**: 是一个 `(dataset, AutoML_framework, framework_config) → performance` 的数据集，适用于分析不同 AutoML 框架在各类数据集上的相对表现。它**不是** `(dataset, ML_algorithm, hyperparameters) → performance` 的数据集。

---

## 8. 建议

如果 CASH 研究需要"具体 ML 算法 + 超参数"粒度的 benchmark 数据，应考虑：

1. **OpenML 社区提交数据** — 通过 OpenML API 获取社区用户提交的单个算法（SVM、RF、XGBoost 等）在不同数据集上的大量评估结果（含超参数设置）
2. **OpenML Study 14 / 98** — 针对单个算法（如 SVM、随机森林）的超参数调优研究
3. **HPO-Benchmark / NAS-Bench** — 专门用于超参数搜索/神经架构搜索的标准 benchmark 数据集
4. **自行运行实验** — 在选定数据集上运行具体 ML 算法 + 超参数搜索，构建自定义 CASH 数据集

---

*分析日期: 2026-07-17*
*数据来源: AMLB v2023Q2, amlb-results-main, OpenML API, AMLB 源码 (openml/automlbenchmark), AMLB 论文 (JMLR 2024)*
