# RS — Random Search

参考：Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization*, JMLR 2012。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/rs.py`
- 特点：在搜索空间内均匀独立采样，不依赖代理模型或历史信息。

```bash
cd Methods && python RS/run.py
```
