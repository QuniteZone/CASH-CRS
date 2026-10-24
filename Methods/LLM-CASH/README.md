# LLM-CASH

参考：*LLMs as In-Context Meta-Learners for Model and Hyperparameter Selection*
(arXiv:2510.26510)。

- 入口：`run.py`
- 实现：`_shared/baselines/hpo/llm_cash.py`
- 模式：`ZERO_SHOT` / `META_INFORMED`（默认）/ `CONTEXT_RANDOM`
- 特点：单次前向产出完整的“算法 + 超参数”配置，不做迭代搜索；
  meta-informed 模式从只读知识库注入同类历史任务。

```bash
cd Methods && python LLM-CASH/run.py
```

提示词保存目录由 `Config/methods/llm_cash.yaml` 的 `paths.prompts_dir`
指定（默认 `_results/prompts/`），运行时可用 `LLM_CASH_PROMPT_DIR` 覆盖。

运行前设置 `LLM_CASH_API_KEY`（或 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`）。
模式、每轮配置数、模型、温度、历史池上限等都在
`Config/methods/llm_cash.yaml` 中配置。
