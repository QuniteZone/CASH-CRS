# KT-CASH（方案 B）实验结果

| 目录 | 内容 |
|---|---|
| `configs/kt_cash_pilot.yaml` | 先导实验计划：5 数据集 × 3 方法（RS / CASH-CRS / KT-CASH），seed 42、预算 50 |
| `runs/` | 统一 runner 的子进程产物（每个 run 一个 `attempt_N`，含 result / logs / prompts） |
| `results/` | runner 审计（manifest、status、preflight）与标准聚合 `aggregate/` |
| `logs/` | 启动器日志（`pilot_run*.log`） |
| `analysis/` | `pilot_report.md`（一页结论）、`pilot_summary.csv`、`kt_cash_diagnostics.csv`、汇总脚本 |

## 复现

```bash
cd <项目根目录>
set -a; source Config/.env.local; set +a
export PYTHONNOUSERSITE=1
python experiences/4.Baseline_Comparison_Results/run_method_comparison.py \
  --plan experiences/5.KT_CASH_Results/configs/kt_cash_pilot.yaml \
  --runs-dir experiences/5.KT_CASH_Results/runs \
  --results-dir experiences/5.KT_CASH_Results/results/kt_cash_pilot \
  --include-llm --confirm-llm-cost --workers 5 --llm-workers 2

python experiences/5.KT_CASH_Results/analysis/build_pilot_summary.py
python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
  --kind method --experiment kt_cash_pilot \
  --runs-dir experiences/5.KT_CASH_Results/runs \
  --results-dir experiences/5.KT_CASH_Results/results/kt_cash_pilot \
  --output-dir experiences/5.KT_CASH_Results/results/kt_cash_pilot/aggregate \
  --no-figures
```

已有成功结果的 run 会被跳过，失败的会新建 `attempt_N` 重跑；`--force`
只用于主动重跑。

## 不调用 LLM 的快速验证

```bash
python Methods/KT-CASH/run.py --dataset ionosphere_59 --max-iterations 20 \
  --set second_stage.rule_policy=greedy
```

先导实验的结论与问题清单见 [`analysis/pilot_report.md`](analysis/pilot_report.md)。
