# 实验配置

本目录按**实验**组织完整配置：每个 YAML 是一个可独立启动的实验；`method_defaults` 保存所有方法共享的预算、超时、预处理、数据划分、线程、路径与文件名默认值，`methods` 块只写各方法的差异。

- `main_7methods_30ds_b100_qwen4.yaml`：
  - 7 个方法：`RS / BO / AC / AMG / LLM-CASH / LB-MCTS / KRG-CASH`
  - 30 个基准数据集（`Config/datasets.yaml`）× 3 seeds（42/43/44）× 100 次评估
  - 六基线使用 `preprocess_variant: default`；KRG-CASH 使用 `preprocess_variant: mfap`
- `ablation_mfap_default_30ds_b100_qwen4.yaml`：MFAP 消融 - `default` 臂
- `ablation_mfap_no_clip_30ds_b100_qwen4.yaml`：MFAP 消融 - `no_clip` 臂
- `ablation_mfap_mfap_30ds_b100_qwen4.yaml`：MFAP 消融 - `mfap` 臂

所有方法统一运行级超时 `timeout_seconds: 36000`、trial 级超时 `max_trial_seconds: 900`。

LLM 统一协议在实验顶层 `llm` 段设置一次，所有 LLM 方法共享：`model=qwen4-35b-a3b`、`temperature=0.0`、`max_tokens=32768`、`timeout=600`、`max_retries=3`、`save_prompt=true`、`llm_seed=null`；数据集统一使用 `Config/datasets.yaml`（30 个基准数据集）。
