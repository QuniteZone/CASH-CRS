# HB — Hyperband

补充基线（不属于第二阶段固定的五条基线）。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/hb.py`
- 特点：多保真度随机搜索，按预算逐轮淘汰。

```bash
cd Methods && python HB/run.py
```
