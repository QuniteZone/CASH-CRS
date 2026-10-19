# aCTR — AutoCTR

补充方法（不属于第二阶段固定的五条基线），暂无独立入口脚本。

- 实现：`_shared/baselines/hpo/aCTR/`，通过统一工厂调用：

```python
from baselines.hpo import load_hpo_method
optimizer = load_hpo_method("ACTR", history=history, cs=cs, exp_config=cfg)
```

- 元数据库与 `temp_data` 缓存位于 `_data/temp_data/aCTR/`。
- 若需要像其他基线一样独立运行，可参照 `RS/run.py` 新建入口并将
  `HPO_METHOD` 设为 `"ACTR"`。
