# 6. KTG-CASH 实验目录

KTG-CASH（方案 A：LLM 生成完整候选 → 确定性实例化 → 地形块引导）在 35 个基准数据集上的运行、分析与八方法对比。

**入口文档**：
- **v4.2（当前最新，50 次评估，35/35 数据集，与八方法对比）**：[结果分析_v4.2_35数据集_与八方法对比.md](结果分析_v4.2_35数据集_与八方法对比.md)
  - 五方法精简版（RS/BO/AC/AMG/LLM-CASH，粗体最佳、下划线次佳）：[结果分析_v4.2_35数据集_与五方法对比.md](结果分析_v4.2_35数据集_与五方法对比.md)
- v3（队列阶梯 + 训练量放大，50 次评估，与七方法逐数据集对比，35/35 数据集）：[结果分析_v3_与七方法对比_35数据集.md](结果分析_v3_与七方法对比_35数据集.md)
- v4 消融（预算重排 vs 联合算子，10 数据集四臂对照）：[结果分析_v4消融_10数据集.md](结果分析_v4消融_10数据集.md)
- v2（队列阶梯，50 次评估，对 CASH-CRS）：[结果分析_v2_队列阶梯_与CASH-CRS对比.md](结果分析_v2_队列阶梯_与CASH-CRS对比.md)
- v1（地形 + LLM 生成，八方法对比）：[结果分析_35数据集_KTG-CASH_八方法对比.md](结果分析_35数据集_KTG-CASH_八方法对比.md)

## 结论摘要

**v4.2（35/35 数据集，50 次评估，0 次 LLM 调用）**

- 回归平均名次 **2.65**，与 100 次的 AMG **精确并列第 1**（2.6471 vs 2.6471），平均 R² 0.7540（AMG 0.7544）。
- 回归对同预算 CASH-CRS(新) 11 胜 5 平 1 负、p=0.0047（Holm 0.052）；Holm 后显著优于 RS / CASH-CRS(旧) / KT-CASH / BO。
- 分类退到平均名次 4.39（v3 是 4.08）：联合算子占用了原本给 SCALE 的局部名额（BachChoralHarmony −1.41pp）。
- top-1 仍是 11/35（九方法并集）/ 12/35（对 RS/BO/AC/AMG/LLM 五方法）；"30/35" 在 50 次预算下不可达（量化边界见该文档 §8）。
- 运行 3.64 h（v3 4.48 h）。

**v3（历史基线，35/35 数据集，50 次评估，0 次 LLM 调用）**

- 分类平均名次 **4.08（9 方法第 1）**、平均准确率 0.8613；回归平均名次 **2.91（8 方法第 2）**、平均 R² 0.7534，仅次于 AMG。
- 相对同预算 CASH-CRS(新)：分类 5 胜 8 平 5 负（打平），回归 9 胜 6 平 2 负（p=0.0099，Holm 后不显著）。
- Holm 校正后站得住的只有“回归显著优于 CASH-CRS(旧) 与 RS”；单种子仍是主要限制。

**v4 试点结论（10 数据集）**

- v4（覆盖 12 条 + 深挖 28 条）否决：obesity 丢掉 top-1（98.33%→96.17%），队列尾部的 extra_trees 赢家看不到。
- v4.1（联合算子优先于 SCALE）否决：6 负 2 平 2 胜，SCALE 不能被挤掉。
- **v4.2（SCALE 优先 + 联合算子兜底）采纳**：3 胜 3 平 4 负、均值 +0.00119；in-vehicle 用 DEPTH 把 depth 6→7，76.33%→77.20%。35 数据集正式结果已出（见上）。
- v4.3（联合算子里把 DEPTH 提到 CAPACITY/REG 之前）已实现并跑批：单变量修正，结果单独记录。

## 目录结构

```
6.KTG_CASH_Results/
├── 结果分析_35数据集_KTG-CASH_八方法对比.md   # 交付文档
├── configs/
│   ├── ktg_cash_35ds.yaml                     # 正式跑批（meta_feature_source=extract_full）
│   └── rerun_full_35ds.yaml                   # 全量口径的补充计划
├── runs/ktg_cash_35ds/                        # 原始 attempt 目录（每数据集 seed_42）
├── results/ktg_cash_35ds/aggregate/           # 聚合结果（per_dataset.csv 等）
├── analysis/
│   ├── build_8method_tables.py                # 八方法合并与名次/检验（只读已有结果）
│   ├── collect_ktg_diagnostics.py             # 过程诊断汇总
│   ├── attribute_stage2.py                    # 逐 trial 复盘第二阶段产出（文档 §8）
│   ├── per_dataset_8methods.csv               # 35×8 长表
│   ├── ranks_8methods.csv / summary_8methods.csv
│   ├── pairwise_wilcoxon_8methods.csv
│   ├── ktg_diagnostics.csv
│   ├── stage2_attribution.csv / stage2_action_stats.csv
│   └── tables_8methods.md                     # 自动生成的 Markdown 表
└── logs/
```

## 复现

> 解释器：本目录结果由 conda base（`/home/qinguozhong/miniconda3/bin/python`，pandas 3.0.2 / scipy 1.17.1）产生。系统 `/usr/bin/python3` 的 scipy OpenBLAS 库当前读取异常，`import scipy.stats` 会失败，不要用它跑分析脚本。

```bash
# 只重建分析表，不重跑实验（已在本机复跑验证：输出逐字节一致）
/home/qinguozhong/miniconda3/bin/python experiences/6.KTG_CASH_Results/analysis/build_8method_tables.py
/home/qinguozhong/miniconda3/bin/python experiences/6.KTG_CASH_Results/analysis/collect_ktg_diagnostics.py
/home/qinguozhong/miniconda3/bin/python experiences/6.KTG_CASH_Results/analysis/attribute_stage2.py

# 重跑 KTG-CASH（密钥仅从环境变量读取）
set -a; source Config/.env.local; set +a
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/6.KTG_CASH_Results/configs/ktg_cash_35ds.yaml \
  --catalog Config/datasets_benchmark_v2.yaml \
  --runs-dir experiences/6.KTG_CASH_Results/runs \
  --results-dir experiences/6.KTG_CASH_Results/results \
  --methods KTG-CASH
```

## 口径声明

- `meta_feature_source=extract_full`：35 个数据集 100% 全量抽取元特征；推荐 JSON 中 `fair_isolation_claim=false`。该口径对 KTG 有利，报告中必须声明。
- 地形知识库 `DATA/Knowledge/ktg_cash/v1/blocks.holdout.db` 只覆盖 343 个**非基准**源数据集（剔除与基准重叠的 `ailerons_734`），基准 35 个数据集本身不在库中。
- CASH-CRS 与 KT-CASH 的数字沿用 v2 文档（`experiences/4.Baseline_Comparison_Results/`），未在本目录重跑；其中 CASH-CRS 新配方为 tuning-on-benchmark。

## 未使用的中间产物

- `results/full_35ds/`：CASH-CRS 全量元特征重跑的**中途终止**产物（34/35，按用户要求不再重启），**未用于任何结论**。
- `results/full_35ds_kt/`、`runs/full_35ds_kt/`：KT-CASH 全量重跑的中止产物（无 attempt 结果），亦未使用。
