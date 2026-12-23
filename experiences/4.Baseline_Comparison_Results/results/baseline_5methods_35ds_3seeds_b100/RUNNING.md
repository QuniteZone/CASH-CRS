# baseline_5methods_35ds_3seeds_b100 运行记录

- 启动时间：2026-11-09 10:32（Asia/Shanghai）
- 启动方式：`nohup setsid ./run_5baselines_3seeds.sh --run`
- 启动脚本进程 PID：`638961`（`setsid` 新会话，SSH 断开不影响）
- 主日志：`logs/launcher.out`
- 分阶段日志：`logs/RS.log`、`logs/BO.log`、`logs/AC.log`、`logs/AMG.log`、`logs/LLM-CASH.log`
- 计划：`configs/baseline_5methods_35ds_3seeds_b100.yaml`
- 数据集：`Config/datasets_benchmark_v2.yaml`（35 个：18 分类 / 17 回归）
- 方法：RS / BO / AC / AMG / LLM-CASH
- 预算：五种方法统一 100 次评估
- 种子：42 / 43 / 44
- 并发：`--workers 35 --llm-workers 35`，`runtime.model_threads=1`
- 预计有效运行：35×4×3 + 18×3 = 474 次
- 预计墙钟：约 30–40 小时（LLM API 限流可能延长）

## 查看进度

```bash
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"

# 当前阶段与主日志
tail -50 experiences/4.Baseline_Comparison_Results/results/baseline_5methods_35ds_3seeds_b100/logs/launcher.out

# 已完成 / 失败数量
find experiences/4.Baseline_Comparison_Results/runs/baseline_5methods_35ds_3seeds_b100 \
  -name done.json | wc -l

# 是否有进程仍在跑
pgrep -af "run_5baselines_3seeds|run_method_comparison|Methods/(RS|BO|AC|AMG|LLM-CASH)/run.py" | head
```

## 中断后续跑

直接重新执行启动脚本即可；`run_method_comparison.py` 会跳过已成功的
`(method, dataset, seed)`：

```bash
nohup setsid ./experiences/4.Baseline_Comparison_Results/run_5baselines_3seeds.sh --run \
  >> experiences/4.Baseline_Comparison_Results/results/baseline_5methods_35ds_3seeds_b100/logs/launcher.out 2>&1 &
```

只补跑剩余阶段：

```bash
PHASES_OVERRIDE="AMG LLM-CASH" \
nohup setsid ./experiences/4.Baseline_Comparison_Results/run_5baselines_3seeds.sh --run \
  >> experiences/4.Baseline_Comparison_Results/results/baseline_5methods_35ds_3seeds_b100/logs/launcher.out 2>&1 &
```

## 运行结束后的汇总

```bash
/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
  experiences/4.Baseline_Comparison_Results/aggregate_results.py \
  --kind method --experiment baseline_5methods_35ds_3seeds_b100 \
  --catalog Config/datasets_benchmark_v2.yaml --filter-by-catalog

/home/qinguozhong/acmis_qgz/python_env/CASH31006_3/bin/python \
  experiences/4.Baseline_Comparison_Results/report_3seed.py \
  --experiment baseline_5methods_35ds_3seeds_b100
```

汇总表输出到 `aggregate_3seed/`：

- `table_classification.md` / `table_regression.md`：`均值 ± 标准差`
- `summary_mean_pm_std.md` / `.csv`
- `per_dataset_mean_pm_std.csv`
- `per_run_selected.csv`（三个 seed 的逐次原始值）
- `timing_mean_pm_std.csv`
