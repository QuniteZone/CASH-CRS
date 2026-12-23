# 300 轮 pilot 运行记录（run3，2026-12-11）

## 运行设置

- 实验名：`kamg_cash_300_pilot_3ds`
- 计划文件：`configs/kamg_cash_300_pilot_3ds.yaml`
- 数据集目录：`Config/datasets_benchmark_v2.yaml`
- 方法：KAMG-CASH-V8 / AMG / LLM-CASH / LB-MCTS
- 数据集：ova-breast（分类，10935 特征）、scene_312（分类）、pol_201（回归）
- 种子：42；每 run 300 次评估；单 run 超时 24h
- 并发：`--llm-workers 4`（4 个独立子进程），`--workers 1`
- LLM：自建中转站 `http://162.14.108.122:2503/v1`，模型 `deepseek-flash`
- 启动时间：2026-12-11 12:08:06（本机日志时间）
- 启动命令：`bash experiences/4.Baseline_Comparison_Results/run_kamg_cash_300_pilot.sh`

## 记录位置

| 内容 | 路径 |
| --- | --- |
| 总 stdout/stderr | `results/kamg_cash_300_pilot_3ds/run3_nohup.log` |
| 每 run 状态（追加） | `results/kamg_cash_300_pilot_3ds/manifest.jsonl` |
| token 用量（本次 run3） | `results/kamg_cash_300_pilot_3ds/llm_usage_run3.jsonl` |
| 每 run 命令/环境 | `runs/kamg_cash_300_pilot_3ds/<METHOD>/<dataset>/seed_42/attempt_3/command.json` |
| 每 run 日志 | 同目录 `logs/`、`stdout.log`、`stderr.log` |
| 结果 | 同目录 `result/`（`*.final.csv.gz`、`*.recommendation.json`） |

## 备注

- 本次为第三次尝试（前两次因本机 DNS 故障导致 LLM 连接失败），新建 `attempt_3`；历史 attempt 保留不动。
- 统计口径：`llm_usage_run3.jsonl` 只包含本次启动后的调用；历史调用在 `llm_usage.jsonl`。
- `ova-breast` 在 100 轮预算下曾出现 8h 超时；300 轮可能触及 24h 上限，超时会被记为 `timeout` 并保留已完成日志。
- 线程池按队列顺序启动，初期可能同时跑多个 V8 数据集；这不影响各 run 的独立性与公平性。

## 最终结果（2026-12-12 12:08 结束）

运行结束状态：**success=11，timeout=1**；累计子进程耗时 47h38m40s，4 并发墙钟约 24h。

| 方法 | ova-breast（Accuracy） | pol_201（R²） | scene_312（Accuracy） | 单 run 耗时 |
| --- | --- | --- | --- | --- |
| KAMG-CASH-V8 | **timeout（停在 Iter 220/300）** | 0.869601 | 0.9212 | 1h19m / 1h39m / 24h |
| AMG | 0.9612 | 0.869303 | 0.8983 | 3h38m / 50m / 1h24m |
| LLM-CASH | 0.9676（注） | 0.869456 | 0.8983 | 5h53m / 34m / 46m |
| LB-MCTS | 0.9644 | 0.866005 | 0.9066 | 5h28m / 48m / 1h17m |

注：LLM-CASH 的 `ova-breast` 有 144 次随机兜底，`llm_config_rate=0.520`（约 48% 迭代不是 LLM 配置）；该结果不能当作正常 LLM-CASH 成绩。

## 关键发现

1. **中转站稳定**：本次 2,239 次 LLM 调用；无持续连接错误，仅 V8 `scene_312` 出现一次瞬时失败—重试并恢复。
2. **V8** `ova-breast` **是唯一超时项**：24h 只到 220/300；日志显示 catboost/hist_gradient_boosting 单次拟合可达 25–129 分钟，是尾部耗时主因。
3. **LLM-CASH** `ova-breast` **兜底率过高**：300 次评估中 144 次随机兜底，原因为 `llm_rows_insufficient_or_unusable`（API 失败为 0）；该格结果需单独标注或重跑。
4. **token 用量**：2,239 次调用，prompt 10,794,584（缓存命中 9,317,364），completion 3,640,216；总计约 1,443 万 tokens。

## 结论与下一步

- 300 轮 pilot 的目标已达成：确认中转站可用、测得各方法 300 轮的真实耗时与 token 规模、定位了 V8 `ova-breast` 与 LLM-CASH fallback 两个问题。
- 直接上 30 数据集 × 3 seeds × 300 轮不可行：仅 V8 `ova-breast` 一个 run 就会 24h 超时。
- 后续建议：① 对单次模型拟合设置上限或对 ova-breast 采用较低预算/单独处理；② 排查 V8 慢拟合对应的超参数组合；③ 修复 LLM-CASH 的 `llm_rows_insufficient_or_unusable` 兜底逻辑，再考虑 300 轮 LLM-CASH 对照。