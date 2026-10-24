# HB — Hyperband

补充基线（不属于第二阶段固定的五条基线）。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/hb.py`
- 特点：多保真度随机搜索，按预算逐轮淘汰。

```bash
cd Methods && python HB/run.py
```

SMAC 预算、初始设计配置数与输出目录在 `Config/methods/hb.yaml` 中配置。
