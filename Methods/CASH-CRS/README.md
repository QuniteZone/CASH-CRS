# CASH-CRS

本研究提出的方法：基于跨任务知识检索的 CASH 推荐。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/CASH-CRS.py`
- 适配层：`_shared/baselines/core/historical_config.py`
- 两阶段：六视图元特征检索 + 历史配置迁移；第二阶段局部优化目前保留接口。
- 当前默认检索（2026-10 调优结果，profile = `default` / `fusion_final`）：
  - **跨任务推荐**（`cross_task`）：分类记录可适配到回归任务，只有通过
    适配层的记录才占队列名额；回归→分类通常无法适配，会自动不占名额。
  - **融合排序**（`selection_mode=fusion`）：质量、历史排名、相似度、
    训练容量合成一个分数，另可叠加家族先验与家族加减分。
  - **去重**（`dedup_configurations`）：同一组可执行参数只评估一次。
  - **分任务覆盖**（`task_overrides`）：回归用 NPS + 容量主导；
    分类用 `config_quality` 接近旧版排序，并插入 8 个跨家族探索名额。
  - 回归 35 数据集基准上 top1 从 2/17 提升到 6/17，平均名次 3.35 → 2.35；
    分类维持 6/18（另有 2 个并列第一）。
- 输出：除统一的 `*.csv.gz` / `*.final.csv.gz` 外，额外写出
  `*.recommendation.json` 审计文件到 `_results/outputs/`。

```bash
cd Methods

python CASH-CRS/run.py                       # 默认 profile
python CASH-CRS/run.py --list-profiles       # 查看可用检索配置
python CASH-CRS/run.py --profile fast        # 快速冒烟
python CASH-CRS/run.py --print-config        # 查看组合后的有效配置
```

实验设置来自 `Config/methods/cash_crs.yaml`；检索参数来自
`Config/cash_crs/profiles/<profile>.yaml`，profile 通过 `extends` 继承
`Config/default.yaml` 的知识库、元特征与归一化设置。详细参数与新增 profile
的方法见 `Config/cash_crs/README.md`。
