# CASH-CRS-KAMG-v9：实现与验证记录

- 日期：2026-12-12
- 名称：`CASH-CRS-KAMG-v9`（暂定名）
- 含义：第一阶段 **CASH-CRS** + 第二阶段 **KAMG-CASH-V8** 合并为一个方法入口
- 原则：**不修改共享搜索空间、不修改 V8 的数值行为**；V8 保留为独立方法/消融

---

## 1. 实现结构

### 1.1 文件

| 文件 | 作用 |
| --- | --- |
| `Methods/_shared/baselines/hpo/CASH-CRS-KAMG-v9.py` | 自包含运行时 `CASHCRSKAMGV9`（vendored V8 实现） |
| `Methods/_shared/baselines/hpo/CASH-CRS-KAMG-v9/` | V9 自包含包：KAMG 知识层、KTCASH 队列运行时、KT/KTG/QG 辅助模块、LLM transport |
| `Methods/CASH-CRS-KAMG-v9/run.py` | CLI 入口，`run_method_cli("CASH-CRS-KAMG-V9")` |
| `Methods/CASH-CRS-KAMG-v9/README.md` | 方法说明与运行示例 |
| `Config/methods/cash_crs_kamg_v9.yaml` | 自包含配置，`extends: [common.yaml, ../llm.yaml]` |
| `Methods/_tests/test_cash_crs_kamg_v9.py` | 离线契约测试 |

### 1.2 两阶段

- **Stage 1 — CASH-CRS**：使用 V9 包内 vendored 的 `kt_cash_runtime.KTCASH` 的 `_ensure_ready()`，按同一
  CASH-CRS profile 检索队列；默认前 50 条。
- **Stage 2 — KAMG-CASH-V8**：使用 V9 包内 vendored 的 `_ensure_stage2()` 与 `ask()`：按
  queue_index 评估队列，再进入 LLM 轮次，使用 V8 的状态化规则、地形、
  best-coverable 锚点和相似度加权。

V9 **不 import 任何其他方法**。V8 运行时、CASH-CRS 队列运行时、KAMG 知识层、KT 辅助模块、KTG 地形/实例化、QG 实例化和 LLM transport 全部 vendoring 到 V9 自己的包内；配置也不再 extends V8。
因此删除 V8、KT-CASH、KTG-CASH、QG-CASH、CASH-CRS 后 V9 仍可运行；V9 与 V8 的数值行为一致，差异只在审计字段：

```json
{
  "pipeline": {
    "method": "CASH-CRS-KAMG-v9",
    "stage1": "cash_crs",
    "stage2": "kamg_cash_v8"
  }
}
```

同时在 `recommendation.kamg_cash` 中写入：

- `stage = "cash_crs_kamg_v9"`
- `stage1 = "cash_crs"`
- `stage2 = "kamg_cash_v8"`

---

## 2. 注册与接入点

已接入：

- `Methods/_shared/baselines/core/config.py`
  - alias / config slug / `PROFILE_METHODS`
  - 构造参数、LLM key、profile 合并、诊断与构造分支
- `Methods/_shared/baselines/hpo/__init__.py`
  - alias 与工厂分支
- `Methods/_shared/baselines/evaluation/runner.py`
  - 候选耗尽处理与 recommendation.json 审计白名单
- `experiences/4.Baseline_Comparison_Results/common.py`
  - `METHOD_REGISTRY`、profile 参数、prompt 目录
- `Methods/README.md`
  - 目录说明

别名包括：

`CASH-CRS-KAMG-v9`、`cash-crs-kamg-v9`、`cash_crs_kamg_v9`、`cashcrskamgv9`、
`cash-crs-kamg`、`cash_crs_kamg`。

---

## 3. 配置

`Config/methods/cash_crs_kamg_v9.yaml`：

```yaml
extends:
  - common.yaml
  - ../llm.yaml

dataset: iris_61
max_iterations: 100
config_file_name: "cash_crs_kamg_v9_{dataset}"
```

- 默认预算、知识层开关、失败策略沿用 V8 的默认值，但已复制到 V9 配置。
- 300 预算在实验 plan 中覆盖：
  `max_iterations=300`、`second_stage.n_warm=50`、
  `second_stage.n_rounds=50`、`second_stage.n_candidates_per_round=5`。
- `paper_30ds_3seeds_b300.yaml` 已把主方法从 `KAMG-CASH-V8` 换成
  `CASH-CRS-KAMG-V9`；V8 保留为独立消融。

---

## 4. 验证

### 4.1 离线测试

```bash
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
  -m pytest -q Methods/_tests/test_cash_crs_kamg_v9.py Methods/_tests/test_config_loader.py
```

结果：**29 passed**。

覆盖：

- V9 是自包含类，运行时/模块/配置均不依赖 V8；
- alias / config slug；
- 配置自包含（`common.yaml` + `../llm.yaml`）；
- CLI 入口存在且调用正确的方法名；
- Stage 2 审计标签；
- `pipeline` 审计字段。

### 4.2 端到端 smoke（venv）

```bash
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
  Methods/CASH-CRS-KAMG-v9/run.py \
  --dataset raisin --dataset-catalog Config/datasets_benchmark_v3.yaml \
  --seed 42 --max-iterations 15 \
  --set second_stage.n_warm=10 \
  --set second_stage.n_rounds=1 \
  --set second_stage.n_candidates_per_round=5
```

结果：

- 15 trials、15 unique configs、15 successful；
- final 测试结果落盘；
- recommendation.json 中：
  - `pipeline.stage1 = cash_crs`
  - `pipeline.stage2 = kamg_cash_v8`
  - `kamg_cash.stage = cash_crs_kamg_v9`

### 4.3 对比 runner dry-run

`paper_30ds_3seeds_b300.yaml` + V3 catalog：

- 7 方法 × 30 数据集 × 3 seeds = **582 个有效 run**；
- 方法列表包含 `CASH-CRS-KAMG-v9`；
- 子进程命令包含 `--profile cash_crs_kamg_v9` 和独立 `paths.prompts_dir`；
- 子进程解释器 = `CASH31006_3/bin/python`。

### 4.4 删除所有其他方法模拟（独立性验证）

临时把以下文件/目录移出项目：

- `Methods/_shared/baselines/hpo/KT-CASH.py`、`KT-CASH/`
- `Methods/_shared/baselines/hpo/KTG-CASH/`、`QG-CASH/`
- `Methods/_shared/baselines/hpo/CASH-CRS.py`
- `Methods/_shared/baselines/hpo/KAMG-CASH-v8.py`、`KAMG-CASH-v8/`
- 对应 `Config/methods/*.yaml`
- `Methods/KT-CASH/`、`KTG-CASH/`、`QG-CASH/`、`CASH-CRS/`、`KAMG-CASH-V8/`

然后执行：

```bash
PYTHONNOUSERSITE=1 .../CASH31006_3/bin/python \
  Methods/CASH-CRS-KAMG-v9/run.py --print-config \
  --dataset raisin --dataset-catalog Config/datasets_benchmark_v3.yaml
```

结果：**V9 正常加载、10 次评估成功、final 落盘**；随后已恢复所有文件。
另有单测 `test_imports_with_other_methods_blocked`：在 import hook 中屏蔽
KT-CASH / KTG-CASH / QG-CASH / CASH-CRS / KAMG-CASH-v8 后仍能导入 V9，
且 `sys.modules` 中没有这些方法。

### 4.5 配置自包含

`Config/methods/cash_crs_kamg_v9.yaml` 不再 `extends: kamg_cash_v8.yaml`，
而是 `extends: [common.yaml, ../llm.yaml]`，并复制了完整的 `second_stage`
默认值；删除 V8 配置不会影响 V9。V9 的 `configure_llm_module` 分支也改为
写入 V9 自己的 `ktg_transport`，不再调用 `KTG-CASH.generate`。

---

## 5. 重要边界

1. **V9 与 V8 数值等价**：它不是新搜索空间、不是新知识层；只是把两阶段合并为一个
   方法入口并增加 pipeline 审计。论文中若要声称 V9 更好，需要和 V8 做消融；
   目前没有性能提升证据。
2. **V8 仍保留**：可用于“合并 vs 仅 V8”的消融，也可作为回退。
3. **搜索空间未改**：遵守“不能改搜索空间”的约束；V9 使用与 V8 相同的空间。
4. **失败策略未改**：V9 沿用 V8 的 `on_llm_failure=abort`/`require_llm=true`；
   这是方法原生行为，论文中应单独报告，而不是在评测层静默改掉。
5. **名字可改**：当前是暂定名；如果后续改名，只需改 alias/slug/config 文件，
   方法实现不用动。

---

## 6. 结论

`CASH-CRS-KAMG-v9` 已作为独立方法落在 `Methods/CASH-CRS-KAMG-v9/`，完成注册、
配置、CLI、离线测试和端到端 smoke。数值行为与 V8 一致（vendored），审计上能明确区分
Stage 1（CASH-CRS）与 Stage 2（KAMG-CASH-V8）。V8 保留为消融/回退。
