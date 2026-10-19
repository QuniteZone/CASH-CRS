# CASH-CRS

本研究提出的方法：基于跨任务知识检索的 CASH 推荐。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/CASH-CRS.py`
- 适配层：`_shared/baselines/core/historical_config.py`
- 两阶段：六视图元特征检索 + 历史配置迁移；第二阶段局部优化目前保留接口。
- 输出：除统一的 `*.csv.gz` / `*.final.csv.gz` 外，额外写出
  `*.recommendation.json` 审计文件到 `_results/outputs/`。

```bash
cd Methods && python CASH-CRS/run.py
```

默认读取项目根目录的 `Config/default.yaml` 与 `DATA/Storage` 下的只读知识库。
