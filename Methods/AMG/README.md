# AMG — AutoMHS-GPT

参考：de Souza et al., *AutoMHS-GPT: Automated Model and Hyperparameter
Selection with Generative Pre-Trained Model*, CloudNet 2024。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/amg.py`
- 特点：单点咨询 LLM，由模型直接推荐算法与超参数。

```bash
cd Methods && python AMG/run.py
```

运行前设置 `AMG_API_KEY`（或 `DEEPSEEK_API_KEY`）；base URL 与模型名在
`run.py` 顶部配置。
