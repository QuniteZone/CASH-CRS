# BO — Bayesian Optimization

参考：Garrido-Merchán & Hernández-Lobato, *Dealing with categorical and
integer-valued variables in Bayesian optimization with Gaussian processes*,
Neurocomputing 2020。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/bo.py`
- 特点：高斯过程代理模型 + UCB 采集函数。

```bash
cd Methods && python BO/run.py
```

`n_warmup`、`kappa`、候选采样数与 GP 核参数都在
`Config/methods/bo.yaml` 中配置；也可用 `--set method_options.kappa=1.96`
临时覆盖。
