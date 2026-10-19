# BO — Bayesian Optimization

参考：Garrido-Merchán & Hernández-Lobato, *Dealing with categorical and
integer-valued variables in Bayesian optimization with Gaussian processes*,
Neurocomputing 2020。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/bo.py`
- 特点：高斯过程代理模型 + UCB 采集函数；`BO_N_WARMUP`、`BO_KAPPA` 可调。

```bash
cd Methods && python BO/run.py
```
