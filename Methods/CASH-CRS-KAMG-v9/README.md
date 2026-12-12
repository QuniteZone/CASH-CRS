# CASH-CRS-KAMG-v9

把第一阶段 **CASH-CRS** 与第二阶段 **KAMG-CASH-V8** 合并为一个方法入口。

## 结构

- Stage 1：`CASH-CRS` 检索队列（默认 50 条，profile = `default`）。
- Stage 2：`KAMG-CASH-V8` 按队列顺序评估，再进入 10 轮 × 5 条 LLM 生成；
  使用 V8 的状态化规则、地形、best-coverable 锚点和相似度加权。

实现文件：`Methods/_shared/baselines/hpo/CASH-CRS-KAMG-v9.py`，以及同名的
`CASH-CRS-KAMG-v9/` 包。V9 需要的方法级代码已全部 **vendoring 到自己的包**：

- KAMG 知识层：`prompt / space / profile / rules / rule_evidence / terrain / generate`
- CASH-CRS 队列运行时：`kt_cash_runtime.py`
- KT-CASH 辅助模块：`kt_rules / kt_ledger / kt_policy / kt_llm`
- KTG 地形辅助：`landscape.py / ktg_instantiate.py`
- QG 配置实例化：`qg_instantiate.py`
- LLM 传输：`ktg_transport.py`

因此 V9 **不 import 任何其他方法**（KT-CASH / KTG-CASH / QG-CASH / CASH-CRS /
KAMG-CASH-V8）；删除这些方法/配置后 V9 仍可运行。配置也是自包含的，不 extends
`kamg_cash_v8.yaml`。

数值行为与 V8 相同，只多两个审计字段：

- `recommendation.pipeline.stage1 = "cash_crs"`
- `recommendation.pipeline.stage2 = "kamg_cash_v8"`

## 运行

```bash
cd <项目根目录>
PYTHONNOUSERSITE=1 /home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
  Methods/CASH-CRS-KAMG-v9/run.py \
  --dataset raisin --dataset-catalog Config/datasets_benchmark_v3.yaml \
  --seed 42 --max-iterations 15 \
  --set second_stage.n_warm=10 --set second_stage.n_rounds=1 \
  --set second_stage.n_candidates_per_round=5
```

## 与 V8 的关系

- V8 仍可单独运行，用于“合并 vs 仅 V8”的消融。
- V9 是自包含实现：V8 的运行时、CASH-CRS 队列运行时、KT/KTG/QG 辅助模块和
  配置默认值都已复制到 V9 包内；V9 不 import 任何其他方法。删除 V8、KT-CASH、
  KTG-CASH、QG-CASH、CASH-CRS 都不会影响 V9。
- 失败策略、搜索空间、预算形状均沿用 V8；论文中应把 V9 视为“两阶段组合方法”，
  不是新的搜索空间。
- 注意：vendoring 意味着 V8 后续若修 bug，V9 需要同步；建议在 V8 与 V9 之间加
  一个行为一致性测试。
