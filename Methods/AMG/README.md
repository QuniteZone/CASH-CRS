# AMG — AutoMHS-GPT

参考：de Souza et al., *AutoMHS-GPT: Automated Model and Hyperparameter
Selection with Generative Pre-Trained Model*, CloudNet 2024。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/amg.py`
- 特点：单点咨询 LLM，由模型直接推荐算法与超参数。

```bash
cd Methods && python AMG/run.py
```

运行前设置 `AMG_API_KEY`（或 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`）。
模型、base URL、温度、超时与重试都在 `Config/methods/amg.yaml` 中配置，
密钥只从环境变量读取；可用 `--print-config` 检查当前设置（不会显示密钥）。
