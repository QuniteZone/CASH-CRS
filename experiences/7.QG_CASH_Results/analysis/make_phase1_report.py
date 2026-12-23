#!/usr/bin/env python3
"""Generate the phase-1 offline selection replay report from replay outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiences/7.QG_CASH_Results/results/qg_selection_replay"
OUT = ROOT / "experiences/7.QG_CASH_Results/报告_QG-CASH_v2_阶段1_离线选择回放.md"
RULES = ["logloss_first", "one_se"]
EPS = 1e-12


def pct(value: float) -> str:
    return f"{value * 100:+.2f}pp"


def signed(value: float, digits: int = 6) -> str:
    return f"{value:+.{digits}f}"


def rate(series: pd.Series, op) -> int:
    return int(op(series).sum())


def main() -> None:
    frame = pd.read_csv(RESULTS / "per_dataset.csv")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    stats: dict[str, dict] = {}

    for rule in RULES:
        delta_loss = frame[f"{rule}_delta_test_loss"].astype(float)
        delta_acc = frame[f"{rule}_delta_test_accuracy"].astype(float)
        delta_ll = (frame[f"{rule}_test_log_loss"].astype(float)
                    - frame["old_test_log_loss"].astype(float))
        entry = {
            "n_changed": int(frame[f"{rule}_changed"].sum()),
            "loss_better": rate(delta_loss, lambda s: s < -EPS),
            "loss_worse": rate(delta_loss, lambda s: s > EPS),
            "loss_tied": rate(delta_loss, lambda s: s.abs() <= EPS),
            "mean_delta_loss": float(delta_loss.mean()),
            "median_delta_loss": float(delta_loss.median()),
            "ll_better": rate(delta_ll, lambda s: s < -EPS),
            "ll_worse": rate(delta_ll, lambda s: s > EPS),
            "ll_tied": rate(delta_ll, lambda s: s.abs() <= EPS),
            "mean_delta_ll": float(delta_ll.mean()),
            "median_delta_ll": float(delta_ll.median()),
        }
        for scope in ("rank6", "rank7"):
            old = frame[f"old_{scope}"].astype(float)
            new = frame[f"{rule}_{scope}"].astype(float)
            entry[f"{scope}_old_mean"] = float(old.mean())
            entry[f"{scope}_new_mean"] = float(new.mean())
            entry[f"{scope}_old_median"] = float(old.median())
            entry[f"{scope}_new_median"] = float(new.median())
            entry[f"{scope}_better"] = int((new < old - EPS).sum())
            entry[f"{scope}_worse"] = int((new > old + EPS).sum())
            entry[f"{scope}_same"] = int((new - old).abs().le(EPS).sum())
            entry[f"{scope}_old_firsts"] = int(
                frame[f"old_{scope}_strict_first"].sum())
            entry[f"{scope}_new_firsts"] = int(
                frame[f"{rule}_{scope}_strict_first"].sum())
        try:
            entry["p_loss"] = float(wilcoxon(delta_loss.values).pvalue)
        except Exception:  # noqa: BLE001
            entry["p_loss"] = float("nan")
        try:
            entry["p_ll"] = float(wilcoxon(delta_ll.values).pvalue)
        except Exception:  # noqa: BLE001
            entry["p_ll"] = float("nan")
        stats[rule] = entry

    (RESULTS / "summary_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── per-dataset table ──
    lines = []
    header = ("| 数据集 | n_val | 旧 acc | logloss_first acc (Δ) | one_se acc (Δ) "
              "| 旧 logloss | LL logloss | 1SE logloss | 旧 R6 | LL R6 | 1SE R6 "
              "| 旧 R7 | LL R7 | 1SE R7 |")
    lines.append(header)
    lines.append("|" + "---|" * 14)
    for _, row in frame.iterrows():
        def mark(column: str) -> str:
            return "✅" if bool(row[column]) else ""
        lines.append(
            f"| {row['dataset']} | {int(row['n_val'])} "
            f"| {row['old_test_accuracy']:.4f} "
            f"| {row['logloss_first_test_accuracy']:.4f} "
            f"({pct(row['logloss_first_delta_test_accuracy'])}) "
            f"| {row['one_se_test_accuracy']:.4f} "
            f"({pct(row['one_se_delta_test_accuracy'])}) "
            f"| {row['old_test_log_loss']:.4f} "
            f"| {row['logloss_first_test_log_loss']:.4f} "
            f"| {row['one_se_test_log_loss']:.4f} "
            f"| {row['old_rank6']:.2f}{mark('old_rank6_strict_first')} "
            f"| {row['logloss_first_rank6']:.2f}{mark('logloss_first_rank6_strict_first')} "
            f"| {row['one_se_rank6']:.2f}{mark('one_se_rank6_strict_first')} "
            f"| {row['old_rank7']:.2f}{mark('old_rank7_strict_first')} "
            f"| {row['logloss_first_rank7']:.2f}{mark('logloss_first_rank7_strict_first')} "
            f"| {row['one_se_rank7']:.2f}{mark('one_se_rank7_strict_first')} |")
    per_dataset_table = "\n".join(lines)

    # ── firsts fate table ──
    lines = ["| 数据集 | 旧 R6 | LL R6 | 1SE R6 | 旧 R7 | LL R7 | 1SE R7 |",
             "|---|---|---|---|---|---|---|"]
    for _, row in frame.iterrows():
        def flag(scope: str, rule: str | None = None) -> str:
            if rule is None:
                value = bool(row[f"old_{scope}_strict_first"])
            else:
                value = bool(row[f"{rule}_{scope}_strict_first"])
            return "✅" if value else "—"
        lines.append(
            f"| {row['dataset']} | {flag('rank6')} | {flag('rank6', 'logloss_first')} "
            f"| {flag('rank6', 'one_se')} | {flag('rank7')} "
            f"| {flag('rank7', 'logloss_first')} | {flag('rank7', 'one_se')} |")
    firsts_table = "\n".join(lines)

    old_firsts = frame[frame["old_rank6_strict_first"]]
    lost_lines = []
    for _, row in old_firsts.iterrows():
        lost_lines.append(
            f"| {row['dataset']} | {row['old_test_loss']:.6f} "
            f"| {row['logloss_first_test_loss']:.6f} "
            f"({pct(row['logloss_first_delta_test_accuracy'])}) "
            f"| {row['one_se_test_loss']:.6f} "
            f"({pct(row['one_se_delta_test_accuracy'])}) |")
    lost_table = "\n".join(lost_lines)

    def rule_row(rule: str) -> str:
        s = stats[rule]
        return (
            f"| `{rule}` | {s['n_changed']}/18 | "
            f"{s['loss_better']}/{s['loss_worse']}/{s['loss_tied']} | "
            f"{s['mean_delta_loss']:+.6f} | {s['median_delta_loss']:+.6f} | "
            f"{s['ll_better']}/{s['ll_worse']}/{s['ll_tied']} | "
            f"{s['mean_delta_ll']:+.4f} | {s['p_loss']:.3g} | {s['p_ll']:.3g} | "
            f"{s['rank6_old_mean']:.2f}→{s['rank6_new_mean']:.2f} | "
            f"{s['rank7_old_mean']:.2f}→{s['rank7_new_mean']:.2f} | "
            f"{s['rank6_old_firsts']}→{s['rank6_new_firsts']} | "
            f"{s['rank7_old_firsts']}→{s['rank7_new_firsts']} |")

    text = f"""# QG-CASH v2 阶段 1：离线选择回放结果

- 日期：2026-11-09
- 范围：**仅 18 个分类数据集**；不调用 LLM；不运行完整 35 数据集实验
- 输入：`experiences/7.QG_CASH_Results/runs/qg_full_35ds_b100/QG-CASH/<dataset>/seed_42/attempt_*/result/`
  的 100 条逐 trial 验证记录与旧 `final.csv.gz`
- 脚本：`experiences/7.QG_CASH_Results/analysis/replay_selection.py`
- 产物：`experiences/7.QG_CASH_Results/results/qg_selection_replay/`

---

## 一、做了什么

1. 对每个分类数据集，从旧 history 中读取 100 条（个别 99 条）验证记录：`score`
   （= 1 − accuracy）、`log_loss`、`config`。
2. 按三种口径重放最终选择：
   - `loss_first`：`(score, log_loss)` —— 旧 V5-C 口径，作为对照；
   - `logloss_first`：`(log_loss, score)`；
   - `one_se`：先取最优 `score`，在 `best + 1 SE` 带内按 `(log_loss, score)` 选。
3. **只对与旧选择不同的配置**在 train+val 上重训一次，并在 test 上评估；
   与旧选择相同的配置直接复用旧 `final.csv.gz` 的测试指标。
4. 与五种固定基线（RS/BO/AC/AMG/LLM-CASH）以及 CASH-CRS（7 方法）重新排名。

### 复现性检查

- `loss_first` 重放的选择在 **18/18** 个数据集上与旧 `final` 的配置完全一致。
- 抽取 obesity、default-of-credit、ova-breast 三个数据集，用回放管线重训旧配置，
  test loss / accuracy / log_loss **逐位复现**旧 `final`。
- 所有 refit trial 均 `SUCCESS`，无 CRASHED。

---

## 二、总览

| 口径 | 换手 | loss 好/坏/平 | 平均 Δloss | 中位 Δloss | logloss 好/坏/平 | 平均 Δlogloss | Wilcoxon p (loss) | p (logloss) | 平均 R6 旧→新 | 平均 R7 旧→新 | 6 方法严格第一 | 7 方法严格第一 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{rule_row('logloss_first')}
{rule_row('one_se')}

> Δ = 新选择 − 旧选择；loss 越小越好，因此负值是改善。R6 = 5 基线 + QG，R7 = 再加 CASH-CRS。
> p 为双侧 Wilcoxon 符号秩检验，未做多重比较校正。

---

## 三、逐数据集

{per_dataset_table}

> ✅ 表示该数据集上的严格第一（没有基线更小、也没有并列）。R6/R7 为平均名次。

### 3.1 严格第一的存亡

{firsts_table}

### 3.2 旧 4 个分类第一在新口径下的变化

| 数据集 | 旧 test loss | logloss_first test loss (Δacc) | one_se test loss (Δacc) |
|---|---|---|---|
{lost_table}

**关键点**：旧第一的领先只有 1–3 个测试样本；A 造成的第一得失最多也只有约 9 个样本。
例如 `default-of-credit` 旧第一的领先只有 0.000167（约 1 个样本），
`ova-breast` 为 0.003236（约 1 个样本），`iranian-churn` 为 0.001755（约 1 个样本），
`students-dropout` 为 0.003390（约 3 个样本）。第一数在这个量级上不是稳定的方法差异。

---

## 四、结论

1. **A 确实改善了 log_loss 和平均名次，但没有改善 accuracy/第一数。**
   - `logloss_first`：17/18 换手；test loss 9 好 / 4 坏 / 5 平，平均 −0.00081，
     Wilcoxon p={stats['logloss_first']['p_loss']:.3g}（不显著）。
   - 同一批选择把 test log_loss 改善为 13 好 / 4 坏，中位改善 −0.0024；
     平均 −0.129 主要被 `obesity`（1.846→0.076）放大；p={stats['logloss_first']['p_ll']:.3g}
     （未校正，边缘显著）。
   - 平均名次 R6 {stats['logloss_first']['rank6_old_mean']:.2f}→{stats['logloss_first']['rank6_new_mean']:.2f}，
     R7 {stats['logloss_first']['rank7_old_mean']:.2f}→{stats['logloss_first']['rank7_new_mean']:.2f}。
   - 但严格第一 R6 {stats['logloss_first']['rank6_old_firsts']}→{stats['logloss_first']['rank6_new_firsts']}
     （新增 `online-shoppers`，丢掉 `default-of-credit` 与 `ova-breast`），
     R7 {stats['logloss_first']['rank7_old_firsts']}→{stats['logloss_first']['rank7_new_firsts']}
     （丢掉 `ova-breast`）。
2. **`one_se` 更保守，但同样不划算。**
   - 16/18 换手；test loss 7 好 / 4 坏 / 7 平，平均 −0.00074，p={stats['one_se']['p_loss']:.3g}。
   - log_loss 12 好 / 4 坏，中位改善 −0.0009；平均 −0.127 同样受 `obesity` 放大；
     p={stats['one_se']['p_ll']:.3g}。
   - 平均名次 R6 {stats['one_se']['rank6_old_mean']:.2f}→{stats['one_se']['rank6_new_mean']:.2f}，
     R7 {stats['one_se']['rank7_old_mean']:.2f}→{stats['one_se']['rank7_new_mean']:.2f}。
   - 严格第一 R6 {stats['one_se']['rank6_old_firsts']}→{stats['one_se']['rank6_new_firsts']}
     （新增 `online-shoppers`，丢掉 `default-of-credit`、`iranian-churn`、`ova-breast`），
     R7 {stats['one_se']['rank7_old_firsts']}→{stats['one_se']['rank7_new_firsts']}
     （丢掉 `iranian-churn`、`ova-breast`）。
3. **按阶段 1 的判据，A 的结论是"有条件不通过"。**
   - 若把测试 loss 打平视为"没有更好"：`one_se` 只有 7/16 改善，不到一半；
     `logloss_first` 9/17 过半，但在两个口径下都净丢第一。
   - 若只看决出胜负的换手数据集：`one_se` 7 好 vs 4 坏，`logloss_first` 9 好 vs 4 坏，
     方向偏正；但第一数下降说明"更好"主要体现在 log_loss，而不是用户要的 accuracy/top-1。
   - **建议：不要把 A 作为默认开启。** 保留 `selection_mode: loss_first`（= V5-C），
     把 `logloss_first` 作为"平均名次/校准"报告的备选臂，而不是主方法默认。
4. **更重要的结论：分类第一数是噪声主导的。** 18 个数据集里 14 个与最好基线的差距
   ≤0.006；旧 4 个第一的领先都只有 1–9 个测试样本。继续用"第一数"作为唯一目标，
   会把单种子波动当成方法差异。阶段 2/3 应同时报告平均名次、配对胜负与显著性，
   并把"第一数"降为辅助指标。

---

## 五、限制

1. **单种子、单测试切分**：没有方差估计；18 个分类数据集上的 0.1–0.6 个百分点差异
   不应单独当作结论。
2. **history 的 log_loss 只存 4 位小数**：`logloss_first`/`one_se` 的重放依赖这个精度。
   逐数据集检查显示绝大多数数据集的最优 log_loss 唯一；只有 `diabetic-retinopathy`
   （16 个并列，且选择未变）与 `ova-breast`（2 个并列）存在歧义。该限制不影响
   `loss_first` 的 18/18 复现。
3. **只覆盖分类**：回归路径未重放；A 本来就只作用于分类。
4. **未做多重比较校正**：表中 p 值是单次检验，不能直接当作显著证据。
5. **refit 只训练新选中的配置**：旧配置的指标来自原 `final`，已抽样验证逐位一致。

---

## 六、下一步

1. **默认配置**：把 `Config/methods/qg_cash_v2.yaml` 的 `selection_mode` 从 `one_se`
   改回 `loss_first`，或在阶段 2 前先不启用 A。A 保留为 `logloss_first`/`one_se`
   的消融臂。
2. **阶段 2**：按 D → B20 → C → 组合 的顺序做搜索侧消融；预注册主指标为
   **平均名次 + 配对显著性**，第一数作辅助。
3. 若仍想救 A：下一步应做多种子/多切分，或把 1-SE 收窄到 0.5 SE；
   但这会扩大实验量，不建议在进入 B/C/D 之前做。

---

## 七、复现命令

```bash
cd "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作"
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 \\
  /home/qinguozhong/miniconda3/bin/python3 -W ignore \\
  experiences/7.QG_CASH_Results/analysis/replay_selection.py

# 生成报告
CUDA_VISIBLE_DEVICES= /home/qinguozhong/miniconda3/bin/python3 \\
  experiences/7.QG_CASH_Results/analysis/make_phase1_report.py
```
"""
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
