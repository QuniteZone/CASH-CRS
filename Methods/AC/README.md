# AC — Auto-CASH

参考：Mu et al., *Auto-CASH: A meta-learning embedding approach for autonomous
classification algorithm selection*, Information Sciences 2022。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/ac.py`；复现与知识库构建在
  `_shared/baselines/hpo/ac_repro/`
- 运行资产：`assets_cash_kb/`（当前默认）与 `assets_iris_holdout/`
- 注意：`assets_cash_kb` 未排除 iris，因此 `run.py` 默认的 iris 只是冒烟测试，
  不能当作留出评估分数。

```bash
cd Methods && python AC/run.py
```

资产重建：

```bash
python _shared/baselines/hpo/ac_repro/build_kb.py --spec \
  _shared/baselines/hpo/ac_repro/build_spec_cash_kb.json
```
