#!/usr/bin/env python
"""汇总 KT-CASH pilot：RS / CASH-CRS / KT-CASH 三方法对照。

输入是 ``experiences/5.KT_CASH_Results/runs/<experiment>/`` 下的统一 runner
产物（每个 run 一个 ``attempt_N`` 目录）。输出：

- ``pilot_summary.csv``：每个 (数据集, 方法) 一行，含最终验证/测试指标、
  唯一配置数、到最优配置的 trial 序号；
- ``kt_cash_diagnostics.csv``：仅 KT-CASH，动作分布、LLM 调用/回退次数、
  无 ADJUST 轮数、规则族覆盖；
- ``pilot_tables.md``：由上面两张表生成的表格与自动问题清单。

用法::

    python experiences/5.KT_CASH_Results/analysis/build_pilot_summary.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIENCE = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = EXPERIENCE / "runs" / "kt_cash_pilot"
DEFAULT_OUT = EXPERIENCE / "analysis"

METHOD_ORDER = ["RS", "CASH-CRS", "KT-CASH"]
ATTEMPT_RE = re.compile(r"^attempt_(\d+)$")


def read_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None


def read_csv_gz(path: Path) -> List[Dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def latest_attempts(run_root: Path) -> Iterable[Path]:
    for path in sorted(run_root.glob("attempt_*")):
        if path.is_dir() and ATTEMPT_RE.match(path.name):
            yield path


def attempt_number(path: Path) -> int:
    return int(ATTEMPT_RE.match(path.name).group(1))


def best_attempt(run_dir: Path) -> Optional[Path]:
    """优先返回最近一次成功的 attempt，否则返回编号最大的 attempt。"""
    attempts = list(latest_attempts(run_dir))
    if not attempts:
        return None
    successful = []
    for attempt in attempts:
        done = read_json(attempt / "done.json") or {}
        if done.get("status") == "success":
            successful.append(attempt)
    pool = successful or attempts
    return max(pool, key=attempt_number)


def _float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _result_files(attempt: Path) -> tuple[Optional[Path], Optional[Path]]:
    result_dir = attempt / "result"
    if not result_dir.is_dir():
        return None, None
    finals = sorted(result_dir.glob("*.final.csv.gz"))
    histories = sorted(result_dir.glob("*.csv.gz"))
    history = [path for path in histories if not path.name.endswith(".final.csv.gz")]
    return (finals[-1] if finals else None), (history[-1] if history else None)


def _task_type(catalog: Dict[str, dict], dataset: str) -> str:
    return str((catalog.get(dataset) or {}).get("task_type") or "")


def collect_run(attempt: Path, catalog: Dict[str, dict]) -> Optional[dict]:
    done = read_json(attempt / "done.json") or {}
    final_path, history_path = _result_files(attempt)
    dataset = str(done.get("dataset") or "")
    method = str(done.get("method") or "")
    row: Dict[str, Any] = {
        "dataset": dataset,
        "task_type": _task_type(catalog, dataset),
        "method": method,
        "seed": done.get("seed"),
        "max_iterations": done.get("max_iterations"),
        "status": done.get("status"),
        "elapsed_seconds": done.get("elapsed_seconds"),
        "attempt": attempt_number(attempt),
    }
    if final_path is not None:
        rows = read_csv_gz(final_path)
        if rows:
            final = rows[-1]
            row.update({
                "test_score": _float(final.get("score")),
                "test_metric": _float(final.get("validation_score")),
                "metric": final.get("metric"),
                "config": final.get("config"),
                "algorithm": final.get("algorithm"),
                "n_evals": final.get("n_evals"),
                "n_unique_configs": final.get("n_unique_configs"),
            })
    if history_path is not None:
        history = read_csv_gz(history_path)
        scores = [_float(item.get("score")) for item in history
                  if (item.get("status") or "").upper() == "SUCCESS"]
        scores = [score for score in scores if score is not None]
        if scores:
            row["best_validation_cost"] = min(scores)
            row["best_trial_index"] = scores.index(min(scores)) + 1
            row["n_successful_trials"] = len(scores)
    return row


def collect_kt_cash(attempt: Path, done: dict) -> Dict[str, Any]:
    recommendation = None
    for path in sorted((attempt / "result").glob("*.recommendation.json")):
        recommendation = read_json(path) or recommendation
    stage2 = (recommendation or {}).get("second_stage") or {}
    if not stage2:
        # runner 写出的 recommendation.json 把第二阶段审计放在 diagnostics 下。
        diagnostics = (recommendation or {}).get("diagnostics") or {}
        stage2 = (diagnostics.get("second_stage")
                  or diagnostics.get("second_stage_config_optimization")
                  or {})
    actions = stage2.get("action_counts") or {}
    rounds = stage2.get("rounds") or []
    trials = stage2.get("trials") or []
    llm_modes = [str(record.get("mode") or "") for record in rounds]
    # 从实际服务过的 trial 反推每轮的动作构成（比 round_stats 更准：
    # 后者记录的是候选池，不是最终被评估的配置）。
    per_round: Dict[int, set] = {}
    for trial in trials:
        round_index = trial.get("round")
        # round=0 是第一阶段（INITIAL）的检索队列，不计入“轮次”。
        if round_index is None or int(round_index) == 0:
            continue
        per_round.setdefault(int(round_index), set()).add(trial.get("action"))
    no_adjust = sum(1 for kinds in per_round.values()
                    if not (kinds & {"ADJUST", "VERIFY"}))
    round_stats = stage2.get("round_stats") or []
    duplicates = sum(int(stat.get("duplicates") or 0) for stat in round_stats)
    materialize_failed = sum(int(stat.get("materialize_failed") or 0)
                             for stat in round_stats)
    audit = stage2.get("rule_summary") or {}
    return {
        "dataset": done.get("dataset"),
        "status": done.get("status"),
        "n_initial": stage2.get("n_initial"),
        "n_rounds": stage2.get("n_rounds"),
        "served": (stage2.get("progress") or {}).get("served"),
        "unique_configs": stage2.get("n_unique_configs"),
        "n_adjust": actions.get("ADJUST", 0),
        "n_verify": actions.get("VERIFY", 0),
        "n_jump": actions.get("JUMP", 0),
        "n_explore": actions.get("EXPLORE", 0),
        "n_initial_served": actions.get("INITIAL", 0),
        "llm_calls": stage2.get("llm_calls"),
        "llm_failures": stage2.get("llm_failures"),
        "llm_rounds": llm_modes.count("llm"),
        "greedy_rounds": llm_modes.count("greedy"),
        "fallback_rounds": llm_modes.count("llm_fallback"),
        "duplicate_candidates": duplicates,
        "materialize_failed": materialize_failed,
        "illegal_candidate_rate": (
            round(materialize_failed / (len(round_stats) * 4), 4)
            if round_stats else None),
        "rounds_observed": len(per_round),
        "rounds_without_adjust": no_adjust,
        "families_tried": len({trial.get("family") for trial in trials
                               if trial.get("family")}),
        "rule_table_rules": audit.get("n_rules"),
        "rule_table_families": audit.get("n_families"),
        "ablation": stage2.get("ablation"),
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def _fmt(value: Any, digits: int = 4) -> str:
    number = _float(value)
    return "" if number is None else f"{number:.{digits}f}"


def build_report(summary: List[dict], diagnostics: List[dict],
                 missing: List[str], tag: str = "pilot") -> str:
    by_dataset: Dict[str, Dict[str, dict]] = {}
    for row in summary:
        by_dataset.setdefault(row["dataset"], {})[row["method"]] = row
    # 只列出实际出现的方法：35 数据集正式跑批只有 KT-CASH 一种。
    methods = [method for method in METHOD_ORDER
               if any(row["method"] == method for row in summary)]
    methods += sorted({row["method"] for row in summary} - set(methods))
    lines = [f"# KT-CASH {tag}", ""]
    lines.append("预算 50、种子 42；指标列是**测试集**原始指标，"
                 "`best_trial` 是验证集上首次达到最优的 trial 序号。")
    lines.append("")
    header = "| 数据集 | 任务 | " + " | ".join(
        f"{method} 指标 / best_trial" for method in methods) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(methods) + 2))
    for dataset, method_rows in by_dataset.items():
        task = next(iter(method_rows.values())).get("task_type", "")
        cells = []
        for method in methods:
            row = method_rows.get(method)
            if row is None or row.get("test_metric") is None:
                cells.append("—")
            else:
                cells.append(f"{_fmt(row.get('test_metric'))} / "
                             f"{row.get('best_trial_index') or '—'}")
        lines.append(f"| {dataset} | {task} | " + " | ".join(cells) + " |")
    lines.append("")

    if diagnostics:
        lines.append("## KT-CASH 第二阶段行为")
        lines.append("")
        lines.append("| 数据集 | ADJUST | VERIFY | JUMP | EXPLORE | 唯一配置 | "
                     "LLM 成功/回退 | 无 ADJUST 轮数 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for row in diagnostics:
            lines.append(
                f"| {row['dataset']} | {row['n_adjust']} | {row['n_verify']} | "
                f"{row['n_jump']} | {row['n_explore']} | {row['unique_configs']} | "
                f"{row['llm_rounds']}/{row['fallback_rounds']} | "
                f"{row['rounds_without_adjust']} |")
        lines.append("")

    issues = []
    for row in diagnostics:
        if row.get("fallback_rounds"):
            issues.append(f"{row['dataset']}：{row['fallback_rounds']} 轮 LLM 选择失败并回退贪心。")
        if row.get("rounds_without_adjust"):
            issues.append(f"{row['dataset']}：{row['rounds_without_adjust']} 轮没有任何 "
                          "ADJUST/VERIFY 候选，规则表在该族上无可用规则。")
        if row.get("n_adjust") == 0:
            issues.append(f"{row['dataset']}：全程没有 ADJUST，规则层实际未参与搜索。")
        served = row.get("served")
        if served is not None and row.get("unique_configs") is not None \
                and int(row["unique_configs"]) < int(served):
            issues.append(f"{row['dataset']}：唯一配置 {row['unique_configs']} < "
                          f"已服务 {served}，存在重复评估。")
    for dataset in missing:
        issues.append(f"{dataset}：缺少成功运行。")
    if issues:
        lines.append("## 问题清单")
        lines.append("")
        lines.extend(f"- {item}" for item in issues)
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--catalog", default="Config/datasets_benchmark.yaml")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--tag", default="pilot",
                        help="输出文件名前缀与报告标题，例如 kt_cash_35ds")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = (PROJECT_ROOT / runs_dir).resolve()
    catalog_path = Path(args.catalog)
    if not catalog_path.is_absolute():
        catalog_path = (PROJECT_ROOT / catalog_path).resolve()
    with catalog_path.open("r", encoding="utf-8") as stream:
        import yaml

        catalog = (yaml.safe_load(stream) or {}).get("datasets") or {}
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()

    summary: List[dict] = []
    diagnostics: List[dict] = []
    failed: List[str] = []
    for method_dir in sorted(runs_dir.iterdir()):
        if not method_dir.is_dir():
            continue
        for dataset_dir in sorted(method_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue
            for seed_dir in sorted(dataset_dir.iterdir()):
                if not seed_dir.is_dir():
                    continue
                attempt = best_attempt(seed_dir)
                if attempt is None:
                    continue
                done = read_json(attempt / "done.json") or {}
                if done.get("status") != "success":
                    failed.append(f"{method_dir.name}/{dataset_dir.name}")
                    continue
                row = collect_run(attempt, catalog)
                if row is None:
                    continue
                summary.append(row)
                if row["method"] == "KT-CASH":
                    entry = collect_kt_cash(attempt, done)
                    entry["test_metric"] = row.get("test_metric")
                    entry["best_trial_index"] = row.get("best_trial_index")
                    diagnostics.append(entry)

    summary.sort(key=lambda row: (row["dataset"],
                                  METHOD_ORDER.index(row["method"])
                                  if row["method"] in METHOD_ORDER else 99))
    diagnostics.sort(key=lambda row: str(row["dataset"]))

    summary_path = output_dir / f"{args.tag}_summary.csv"
    # pilot 的旧文件名是 kt_cash_diagnostics.csv，保留兼容；
    # 其它 tag（如 kt_cash_35ds）用 <tag>_diagnostics.csv。
    diagnostics_path = output_dir / (
        "kt_cash_diagnostics.csv" if args.tag == "pilot"
        else f"{args.tag}_diagnostics.csv")
    tables_path = output_dir / f"{args.tag}_tables.md"
    write_csv(summary_path, summary)
    write_csv(diagnostics_path, diagnostics)
    report = build_report(summary, diagnostics, failed, tag=args.tag)
    tables_path.write_text(report, encoding="utf-8")
    print(f"写出 {summary_path}（{len(summary)} 行）")
    print(f"写出 {diagnostics_path}（{len(diagnostics)} 行）")
    print(f"写出 {tables_path}")
    if failed:
        print("未成功的运行：" + ", ".join(sorted(set(failed))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
