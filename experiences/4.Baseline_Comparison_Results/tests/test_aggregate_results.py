"""聚合脚本的端到端测试：用合成运行目录验证 CSV、排名与失败处理。"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

import aggregate_results

FINAL_COLUMNS = [
    "default", "f1", "precision", "recall", "roc_auc", "log_loss", "accuracy",
    "mse", "rmse", "mae", "r2", "elapsed_seconds", "error_msg", "status",
    "score", "dataset", "fold_index", "seed", "metric", "task_type",
    "hpo_method", "algorithm", "config", "validation_score", "validation", "split",
]
HISTORY_COLUMNS = [
    "dataset", "fold_index", "metric", "hpo_method", "algorithm", "config",
    "score", "status", "error_msg", "validation", "split", "seed",
]


def _write_gz(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _make_run(
    runs: Path,
    experiment: str,
    method: str,
    label: str,
    dataset: str,
    task_type: str,
    seed: int,
    attempt: int,
    score: float,
    *,
    n_trials: int = 10,
) -> Dict[str, Any]:
    base = runs / experiment / method
    if label:
        base = base / label
    run_dir = base / dataset / f"seed_{seed}" / f"attempt_{attempt}"
    result_dir = run_dir / "result"
    final_path = result_dir / f"{method.lower()}.final.csv.gz"

    accuracy = 1.0 - score if task_type == "classification" else 0.0
    mse = score if task_type == "regression" else 0.0
    _write_gz(final_path, FINAL_COLUMNS, [[
        score, 0, 0, 0, 0, 0, accuracy, mse, mse, mse, 0, 1.0, "",
        "SUCCESS", score, dataset, 0, seed,
        "accuracy" if task_type == "classification" else "mse",
        task_type, method, "lda", "{}", score * 2, False, "test",
    ]])
    history_rows = []
    for index in range(n_trials):
        history_rows.append([
            dataset, 0, "accuracy" if task_type == "classification" else "mse",
            method, "lda", "{}", score + index * 0.001,
            "SUCCESS" if index < n_trials - 2 else "FAIL", "",
            True, "validation", seed,
        ])
    _write_gz(result_dir / f"{method.lower()}.csv.gz", HISTORY_COLUMNS, history_rows)

    recommendation_file = None
    if method == "CASH-CRS":
        # base 用新版结构，fast 用旧版平铺结构，覆盖两种推荐文件格式。
        recommendation: Dict[str, Any] = {
            "recommendation": {
                "file_name": dataset,
                "task_type": task_type,
                "status": "completed",
                "top_k_sim": 40,
                "top_k_configs": 50,
                "n_push": 2,
                "selected_configs_count": 40,
                "second_stage_config_optimization": {"status": "not_implemented"},
            },
            "diagnostics": {
                "metadata_source": "normalized_full_dataset_cache",
                "total_kb_records": 3713199,
                "ranked_count": 45,
                "queued_count": 40,
                "skipped_count": 5,
            },
        }
        if label in {"", "base"}:
            recommendation["recommendation"]["retrieval_parameters"] = {
                "top_k_sim": 40, "top_k_config": 50, "n_push": 2,
                "algorithm_n_push": 2, "leave_one_out": True,
                "similarity_decay": 0.1,
            }
        recommendation_file = result_dir / f"{method.lower()}.recommendation.json"
        recommendation_file.write_text(json.dumps(recommendation), encoding="utf-8")

    record = {
        "experiment": experiment,
        "method": method,
        "method_label": label or method,
        "dataset": dataset,
        "seed": seed,
        "attempt": attempt,
        "status": "success",
        "elapsed_seconds": 1.0,
        "returncode": 0,
        "error": "",
        "run_dir": str(run_dir),
        "final_file": str(final_path),
        "recommendation_file": str(recommendation_file) if recommendation_file else "",
        "tags": {"task_type": task_type},
    }
    (run_dir / "done.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def _make_failed(
    runs: Path,
    experiment: str,
    method: str,
    dataset: str,
    seed: int,
    attempt: int = 1,
) -> Dict[str, Any]:
    run_dir = (
        runs / experiment / method / dataset / f"seed_{seed}" / f"attempt_{attempt}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "experiment": experiment,
        "method": method,
        "method_label": method,
        "dataset": dataset,
        "seed": seed,
        "attempt": attempt,
        "status": "failed",
        "elapsed_seconds": 0.5,
        "returncode": 1,
        "error": "synthetic failure",
        "run_dir": str(run_dir),
        "final_file": "",
        "recommendation_file": "",
        "tags": {"task_type": "classification"},
    }
    (run_dir / "done.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def _build_experiment(
    tmp_path: Path,
    *,
    cash_mode: bool = False,
) -> tuple[Path, Path, str]:
    """构造合成运行目录。

    - cash_mode=False：RS / BO / CASH-CRS 三方法，用于测试 method 汇总；
    - cash_mode=True：两个 CASH-CRS 候选 base / fast，用于测试配置汇总。
    """
    experiment = "agg_cash" if cash_mode else "agg_method"
    runs = tmp_path / "runs"
    results = tmp_path / "results" / experiment
    records: List[Dict[str, Any]] = []

    datasets = [
        ("scene_312", "classification"),
        ("pol_201", "regression"),
        ("concrete_compressive_strength_44959", "regression"),
    ]
    if cash_mode:
        entities = [("CASH-CRS", "base", 0.02), ("CASH-CRS", "fast", 0.05)]
    else:
        entities = [
            ("RS", "", 0.00),
            ("BO", "", -0.01),
            ("CASH-CRS", "", 0.02),
        ]
    for method, label, offset in entities:
        for dataset, task_type in datasets:
            for seed in (42, 43):
                score = round(0.10 + offset +
                              (0.01 if task_type == "classification" else 0.02), 6)
                records.append(_make_run(
                    runs, experiment, method, label, dataset, task_type,
                    seed, attempt=2, score=score,
                ))

    if not cash_mode:
        # 1) 一个始终没有成功的失败运行。
        records.append(_make_failed(
            runs, experiment, "RS", "scene_312", seed=99, attempt=1,
        ))
        # 2) 一个先失败、后成功的运行；汇总时不应把旧失败当成当前失败。
        records.append(_make_failed(
            runs, experiment, "CASH-CRS", "pol_201", seed=42, attempt=1,
        ))

    results.mkdir(parents=True, exist_ok=True)
    with (results / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    (results / "plan.json").write_text(json.dumps({
        "skipped": [{
            "method": "AC", "dataset": "pol_201",
            "reason": "仅支持 ['classification']，该数据集为 regression",
        }],
    }), encoding="utf-8")
    return runs, results, experiment


def _run_aggregate(
    tmp_path: Path,
    runs: Path,
    results: Path,
    experiment: str,
    *,
    kind: str = "method",
) -> Path:
    output = tmp_path / f"aggregate_{kind}"
    code = aggregate_results.main([
        "--kind", kind,
        "--experiment", experiment,
        "--runs-dir", str(runs),
        "--results-dir", str(results),
        "--output-dir", str(output),
        "--no-figures",
        "--dedup-threshold", "0.003",
        "--min-pairs", "1",
    ])
    assert code == 0
    return output


def test_aggregate_method_experiment(tmp_path: Path):
    runs, results, experiment = _build_experiment(tmp_path)
    output = _run_aggregate(tmp_path, runs, results, experiment)

    expected = {
        "per_run.csv", "per_dataset.csv", "summary.csv", "ranking_overall.csv",
        "statistics.csv", "queue_diagnostics.csv", "method_effect.csv",
        "failures.csv", "skipped.csv", "summary.md",
        "summary_excluding_high_duplicates.csv",
    }
    assert expected.issubset({path.name for path in output.iterdir()})

    per_run = pd.read_csv(output / "per_run.csv")
    # 3 个方法 × 3 个数据集 × 2 个种子；失败记录不进入 per_run。
    assert len(per_run) == 3 * 3 * 2
    assert set(per_run["entity"]) == {"RS", "BO", "CASH-CRS"}

    summary = pd.read_csv(output / "summary.csv")
    assert set(summary["task_type"]) == {"classification", "regression"}
    assert len(summary) == 3 * 2  # 3 个方法 × 2 个任务

    queue = pd.read_csv(output / "queue_diagnostics.csv")
    assert len(queue) == 1 * 3 * 2  # CASH-CRS × 3 数据集 × 2 种子
    assert queue["algorithm_n_push"].notna().all()

    # effect 表必须包含检索参数，且 merge 后不能出现 _x/_y 重复列。
    effect = pd.read_csv(output / "method_effect.csv")
    assert "queue_bound" in effect.columns
    assert not any(column.endswith(("_x", "_y")) for column in effect.columns)

    failures = pd.read_csv(output / "failures.csv")
    assert len(failures) == 1
    assert failures.iloc[0]["dataset"] == "scene_312"
    skipped = pd.read_csv(output / "skipped.csv")
    assert skipped.iloc[0]["method"] == "AC"

    dedup = pd.read_csv(output / "summary_excluding_high_duplicates.csv")
    # scene_312 与 concrete_compressive_strength_44959 重复率 > 0.3%，
    # 排除后回归任务每个方法只剩 pol_201。
    regression = dedup[dedup["task_type"] == "regression"]
    assert set(regression["n_datasets"]) == {1}

    assert "重复率 >" in (output / "summary.md").read_text(encoding="utf-8")


def test_aggregate_cash_crs_config_experiment(tmp_path: Path):
    runs, results, experiment = _build_experiment(tmp_path, cash_mode=True)
    output = _run_aggregate(tmp_path, runs, results, experiment, kind="cash-crs")

    assert (output / "config_effect.csv").is_file()
    assert not (output / "method_effect.csv").exists()

    per_run = pd.read_csv(output / "per_run.csv")
    assert len(per_run) == 2 * 3 * 2
    assert set(per_run["entity"]) == {"base", "fast"}

    summary = pd.read_csv(output / "summary.csv")
    assert len(summary) == 2 * 2

    queue = pd.read_csv(output / "queue_diagnostics.csv")
    assert len(queue) == 2 * 3 * 2
    base_rows = queue[queue["entity"] == "base"]
    fast_rows = queue[queue["entity"] == "fast"]
    assert base_rows["algorithm_n_push"].notna().all()
    # fast 使用旧版平铺推荐文件，没有 algorithm_n_push。
    assert fast_rows["algorithm_n_push"].isna().all()
    assert fast_rows["top_k_sim"].notna().all()

    config_effect = pd.read_csv(output / "config_effect.csv")
    assert {"top_k_sim", "top_k_config", "n_push", "queue_bound"}.issubset(config_effect.columns)
    assert not any(column.endswith(("_x", "_y")) for column in config_effect.columns)


def test_aggregate_uses_done_files_without_manifest(tmp_path: Path):
    runs, results, experiment = _build_experiment(tmp_path)
    (results / "manifest.jsonl").unlink()
    output = _run_aggregate(tmp_path, runs, results, experiment)
    per_run = pd.read_csv(output / "per_run.csv")
    assert len(per_run) == 3 * 3 * 2


def test_aggregate_uses_manifest_without_done_files(tmp_path: Path):
    runs, results, experiment = _build_experiment(tmp_path)
    for done_path in runs.rglob("done.json"):
        done_path.unlink()
    output = _run_aggregate(tmp_path, runs, results, experiment)
    per_run = pd.read_csv(output / "per_run.csv")
    # 没有 done.json 时只能依赖 manifest；失败记录仍应被识别。
    assert len(per_run) == 3 * 3 * 2
    failures = pd.read_csv(output / "failures.csv")
    assert len(failures) == 1


def test_holm_adjust_is_monotone():
    adjusted = aggregate_results._holm_adjust([0.01, 0.04, 0.03])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[1] == pytest.approx(0.06)
    assert adjusted[2] == pytest.approx(0.06)


def test_non_dict_tags_fall_back_to_unknown_task_type(tmp_path: Path):
    """旧版/损坏的 done.json 中 tags 可能不是 dict，汇总不应中断。"""
    runs, results, experiment = _build_experiment(tmp_path)
    record = _make_run(
        runs, experiment, "RS", "", "not_in_catalog", "classification", 42, 1, 0.10,
    )
    done_path = Path(record["run_dir"]) / "done.json"
    payload = json.loads(done_path.read_text(encoding="utf-8"))
    payload["tags"] = None
    done_path.write_text(json.dumps(payload), encoding="utf-8")
    with (results / "manifest.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload) + "\n")

    output = _run_aggregate(tmp_path, runs, results, experiment)
    per_run = pd.read_csv(output / "per_run.csv")
    row = per_run[(per_run["dataset"] == "not_in_catalog") & (per_run["entity"] == "RS")]
    assert len(row) == 1
    # catalog 中没有该数据集，tags 也损坏，只能落到 unknown。
    assert row.iloc[0]["task_type"] == "unknown"


def test_bootstrap_ci_skips_single_value():
    low, high = aggregate_results._bootstrap_ci(
        [0.1], n_bootstrap=100, rng=__import__("numpy").random.default_rng(0),
    )
    assert pd.isna(low) and pd.isna(high)
