# CASH-CRS

本研究提出的方法：基于跨任务知识检索的 CASH 推荐。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/CASH-CRS.py`
- 适配层：`_shared/baselines/core/historical_config.py`
- 两阶段：六视图元特征检索 + 历史配置迁移；第二阶段局部优化目前保留接口。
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
