# KRG-CASH 运行与消融配置

- `main_7methods_30ds_b100_qwen4.yaml`：KRG-CASH + 六基线，30 数据集 × 3 seeds × 100 迭代。
  - 六基线：统一标准预处理（`preprocess_variant=default`，即历史统一 IQR 裁剪语义）。
  - KRG-CASH：`preprocess_variant=mfap`（MFAP：树族不裁剪，非树族保留 IQR 裁剪）。
- `ablation_default_30ds_b100_qwen4.yaml`：MFAP 消融 `default` 臂；
- `ablation_no_clip_30ds_b100_qwen4.yaml`：MFAP 消融 `no_clip` 臂；
- `ablation_mfap_30ds_b100_qwen4.yaml`：MFAP 消融 `mfap` 臂。

一键运行：

```bash
# 主实验（7 方法）
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh

# MFAP 三臂消融
bash experiences/4.Baseline_Comparison_Results/run_krg_cash_mfap_ablation.sh
```

可在命令末尾追加 runner 参数，例如 `--dry-run` 先检查命令，或 `--datasets scene_312,pol_201` 做小范围验证。
需要设置 `ANTHROPIC_AUTH_TOKEN`（qwen4 服务）与 Python 环境变量 `PYTHON_BIN`（默认 `python3`）。
