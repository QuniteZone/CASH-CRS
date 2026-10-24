#!/usr/bin/env python
"""汇总基准对比结果：逐次运行、逐数据集、总体排名、统计检验与图表。

输入是 ``run_cash_crs_configs.py`` / ``run_method_comparison.py`` 写出的
``runs/`` 目录与 ``results/<experiment>/manifest.jsonl``；输出统一写到
``results/<experiment>/aggregate/``。

关键口径
--------
- **主指标是 loss，越小越好**：分类为 ``1 - accuracy``，回归为 MSE，
  与方法内部的 ``score`` 完全一致，不跨任务直接平均 loss。
- **跨任务比较只用排名**：分类与回归的 loss 量纲不同，因此各自汇总后，
  再对“任务内平均排名”做等权平均（``ranking_overall.csv``）。
- **统计单位是数据集**：先在每个数据集上对种子取平均，再做配对
  Wilcoxon 检验与 bootstrap 置信区间，避免把同一种子的多个 trial
  当成独立样本。
- **重复行敏感性**：主结果保留基准数据原样；额外输出“排除高重复率
  数据集”的汇总，供论文附录说明泄漏风险。

常用命令::

    cd <项目根目录>

    # CASH-CRS 配置对比
    python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
        --kind cash-crs --experiment cash_crs_config_comparison

    # 多方法对比
    python experiences/4.Baseline_Comparison_Results/aggregate_results.py \
        --kind method --experiment method_comparison
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_RESULTS_DIR,
    DEFAULT_RUNS_DIR,
    METHOD_REGISTRY,
    PROJECT_ROOT,
    load_catalog,
    read_json,
    safe_component,
)


# ══════════════════════════════════════════════════════════════════════════
#  运行记录发现与去重
# ══════════════════════════════════════════════════════════════════════════

def _record_key(record: Mapping[str, Any]) -> Tuple[str, str, str, int]:
    return (
        str(record.get("method") or ""),
        str(record.get("method_label") or ""),
        str(record.get("dataset") or ""),
        int(record.get("seed") or 0),
    )


def _is_better_record(candidate: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """同一 (method, label, dataset, seed) 只保留最优 attempt。

    优先成功记录；同为成功或同为失败时取 attempt 更大的（更新的）。
    """
    cand_success = candidate.get("status") == "success"
    curr_success = current.get("status") == "success"
    if cand_success != curr_success:
        return cand_success
    return int(candidate.get("attempt") or 0) >= int(current.get("attempt") or 0)


def _iter_manifest(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] manifest 第 {line_no} 行不是合法 JSON，已跳过", file=sys.stderr)


def _iter_done_files(runs_dir: Path, experiment: str) -> Iterable[Dict[str, Any]]:
    root = runs_dir / safe_component(experiment)
    if not root.is_dir():
        return
    for done_path in root.rglob("done.json"):
        try:
            record = read_json(done_path)
        except (OSError, json.JSONDecodeError):
            continue
        try:
            record.setdefault("run_dir", str(done_path.parent.relative_to(PROJECT_ROOT)))
        except ValueError:
            # runs 目录被显式指到项目外时，保留绝对路径。
            record.setdefault("run_dir", str(done_path.parent))
        yield record


def load_records(
    *,
    experiment: str,
    runs_dir: Path,
    results_dir: Path,
) -> Dict[Tuple[str, str, str, int], Dict[str, Any]]:
    """合并 manifest、status.json 与 done.json，得到每个运行的最新状态。"""
    records: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}

    sources: List[Iterable[Dict[str, Any]]] = [
        _iter_manifest(results_dir / "manifest.jsonl"),
        _iter_done_files(runs_dir, experiment),
    ]
    status_path = results_dir / "status.json"
    if status_path.is_file():
        try:
            sources.append(read_json(status_path).get("results") or [])
        except (OSError, json.JSONDecodeError):
            pass

    for source in sources:
        for record in source:
            if not record.get("dataset"):
                continue
            key = _record_key(record)
            current = records.get(key)
            if current is None or _is_better_record(record, current):
                records[key] = dict(record)

    # 只保留本次实验的记录（manifest 可能被多个实验共用）。
    return {
        key: record for key, record in records.items()
        if str(record.get("experiment") or experiment) == experiment
    }


def _resolve_project_path(value: Any) -> Optional[Path]:
    if not value:
        return None
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


# ══════════════════════════════════════════════════════════════════════════
#  单次运行结果读取
# ══════════════════════════════════════════════════════════════════════════

def _history_file(result_dir: Path) -> Optional[Path]:
    if not result_dir.is_dir():
        return None
    files = [
        path for path in result_dir.glob("*.csv.gz")
        if not path.name.endswith(".final.csv.gz")
    ]
    return max(files, key=lambda path: path.stat().st_mtime) if files else None


def _final_file(result_dir: Path) -> Optional[Path]:
    if not result_dir.is_dir():
        return None
    files = sorted(result_dir.glob("*.final.csv.gz"))
    return files[-1] if files else None


def _recommendation_file(result_dir: Path) -> Optional[Path]:
    if not result_dir.is_dir():
        return None
    files = sorted(result_dir.glob("*.recommendation.json"))
    return files[-1] if files else None


def _history_stats(result_dir: Path) -> Dict[str, Any]:
    """读取 validation 历史，统计 trial 数与最佳 trial 位置。"""
    path = _history_file(result_dir)
    if path is None:
        return {
            "n_trials": 0, "n_success_trials": 0, "n_failed_trials": 0,
            "first_success_trial": np.nan, "best_trial_index": np.nan,
        }
    try:
        history = pd.read_csv(path)
    except (OSError, EOFError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return {
            "n_trials": 0, "n_success_trials": 0, "n_failed_trials": 0,
            "first_success_trial": np.nan, "best_trial_index": np.nan,
        }

    if history.empty:
        return {
            "n_trials": 0, "n_success_trials": 0, "n_failed_trials": 0,
            "first_success_trial": np.nan, "best_trial_index": np.nan,
        }

    status = history.get("status", pd.Series([""] * len(history))).astype(str).str.upper()
    success_mask = status.eq("SUCCESS")
    scores = pd.to_numeric(history.get("score"), errors="coerce")
    finite = scores.where(np.isfinite(scores))

    first_success = np.nan
    if success_mask.any():
        first_success = int(np.flatnonzero(success_mask.to_numpy())[0]) + 1

    best_index = np.nan
    if finite.notna().any():
        best_index = int(finite.idxmin()) + 1

    return {
        "n_trials": int(len(history)),
        "n_success_trials": int(success_mask.sum()),
        "n_failed_trials": int((~success_mask).sum()),
        "first_success_trial": first_success,
        "best_trial_index": best_index,
    }


def _read_final(result_dir: Path) -> Optional[Dict[str, Any]]:
    path = _final_file(result_dir)
    if path is None:
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, EOFError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None
    if frame.empty:
        return None
    row = frame.iloc[-1].to_dict()
    row["__final_file__"] = str(path)
    return row


def _read_recommendation(result_dir: Path) -> Optional[Dict[str, Any]]:
    path = _recommendation_file(result_dir)
    if path is None:
        return None
    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError):
        return None


def _display_entity(record: Mapping[str, Any], kind: str) -> str:
    method = str(record.get("method") or "")
    label = str(record.get("method_label") or "")
    if kind == "cash-crs" and label and label != method:
        return label
    return METHOD_REGISTRY.get(method, {}).get("display", method)


def build_per_run(
    records: Mapping[Tuple[str, str, str, int], Mapping[str, Any]],
    *,
    kind: str,
    task_types: Mapping[str, str],
) -> pd.DataFrame:
    """把每个成功运行展开为一行，合并 final 指标、历史统计与推荐审计。"""
    rows: List[Dict[str, Any]] = []
    for record in records.values():
        if record.get("status") != "success":
            continue
        run_dir = _resolve_project_path(record.get("run_dir"))
        result_dir = run_dir / "result" if run_dir else None
        if result_dir is None:
            continue

        final = _read_final(result_dir)
        if final is None:
            continue

        dataset = str(record.get("dataset"))
        # done.json 可能来自旧版本或被手工改动，tags 不一定是 dict；
        # 这里做一次防御，避免汇总因单个坏记录整体中断。
        tags = record.get("tags")
        if not isinstance(tags, dict):
            tags = {}
        row: Dict[str, Any] = {
            "experiment": record.get("experiment"),
            "kind": kind,
            "entity": _display_entity(record, kind),
            "method": record.get("method"),
            "method_label": record.get("method_label"),
            "dataset": dataset,
            "task_type": str(task_types.get(dataset) or tags.get("task_type") or "unknown"),
            "seed": int(record.get("seed") or 0),
            "attempt": int(record.get("attempt") or 0),
            "elapsed_seconds": float(record.get("elapsed_seconds") or 0.0),
            "run_dir": record.get("run_dir"),
            "final_file": record.get("final_file"),
            "recommendation_file": record.get("recommendation_file"),
        }

        # final CSV 的列：score/default、原生指标、algorithm、config、validation_score。
        for key in ("score", "accuracy", "f1", "precision", "recall", "roc_auc",
                    "log_loss", "mse", "rmse", "mae", "r2", "validation_score"):
            row[key] = pd.to_numeric(pd.Series([final.get(key)]), errors="coerce").iloc[0]
        row["best_algorithm"] = final.get("algorithm")
        row["best_config"] = final.get("config")

        row.update(_history_stats(result_dir))

        recommendation = _read_recommendation(result_dir)
        if recommendation:
            rec = recommendation.get("recommendation") or {}
            diag = recommendation.get("diagnostics") or {}
            # 新版推荐文件有 retrieval_parameters；旧版只有平铺字段。
            # 两种格式都兼容，避免历史结果无法汇总。
            params = rec.get("retrieval_parameters") or {
                "top_k_sim": rec.get("top_k_sim"),
                "top_k_config": rec.get("top_k_configs"),
                "n_push": rec.get("n_push"),
                "algorithm_n_push": None,
                "leave_one_out": None,
                "similarity_decay": None,
                "similarity_mode": None,
                "similarity_coeff_path": None,
                "similarity_coeff_name": None,
                "view_weights": None,
            }
            coefficient_metadata = diag.get("similarity_coeff_metadata")
            if not isinstance(coefficient_metadata, dict):
                coefficient_metadata = {}
            view_weights = params.get("view_weights")
            missing_from_kb = diag.get("coefficient_features_missing_from_kb")
            row.update({
                "top_k_sim": params.get("top_k_sim"),
                "top_k_config": params.get("top_k_config"),
                "n_push": params.get("n_push"),
                "algorithm_n_push": params.get("algorithm_n_push"),
                "leave_one_out": params.get("leave_one_out"),
                "similarity_decay": params.get("similarity_decay"),
                # 相似度来源：新版推荐文件写入 retrieval_parameters；
                # 旧版没有这些字段，保持 NaN，不臆测其相似度实现。
                "similarity_mode": params.get("similarity_mode"),
                "similarity_coeff_name": params.get("similarity_coeff_name"),
                "similarity_coeff_path": params.get("similarity_coeff_path"),
                "similarity_coeff_r": coefficient_metadata.get("r"),
                "similarity_intercept": diag.get("similarity_intercept"),
                "coefficient_count": diag.get("coefficient_count"),
                "coefficient_nonzero_count": diag.get("coefficient_nonzero_count"),
                "coefficient_features_missing_from_kb": (
                    ",".join(str(item) for item in missing_from_kb)
                    if isinstance(missing_from_kb, (list, tuple)) else None
                ),
                "view_weights": (
                    json.dumps(view_weights, ensure_ascii=False)
                    if isinstance(view_weights, (list, tuple)) else None
                ),
                "ranked_count": diag.get("ranked_count"),
                "candidate_pool_count": diag.get("candidate_pool_count"),
                "examined_count": diag.get("examined_count"),
                "queued_count": diag.get("queued_count"),
                "skipped_count": diag.get("skipped_count"),
                "source_saturated_count": diag.get("source_saturated_count"),
                "unexamined_count": diag.get("unexamined_count"),
                "queue_target": diag.get("queue_target"),
                "queue_filled": diag.get("queue_filled"),
                "skip_reasons": (
                    json.dumps(diag.get("skip_reasons"), ensure_ascii=False)
                    if isinstance(diag.get("skip_reasons"), dict) else None
                ),
                "total_kb_records": diag.get("total_kb_records"),
                "metadata_source": diag.get("metadata_source"),
                "selected_configs_count": rec.get("selected_configs_count"),
            })
            row["queue_utilization"] = (
                row["n_success_trials"] / row["queued_count"]
                if row.get("queued_count") else np.nan
            )

        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(
        ["task_type", "dataset", "entity", "seed"], kind="stable",
    ).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════
#  数据集级与总体汇总
# ══════════════════════════════════════════════════════════════════════════

def build_per_dataset(per_run: pd.DataFrame) -> pd.DataFrame:
    """每个 (task, dataset, entity) 对种子取平均，并计算数据集内排名。"""
    if per_run.empty:
        return per_run.copy()

    group_keys = ["kind", "task_type", "dataset", "entity"]
    metrics = [
        column for column in
        ("score", "accuracy", "mse", "rmse", "mae", "r2",
         "elapsed_seconds", "n_trials", "n_success_trials",
         "first_success_trial", "best_trial_index", "queue_utilization")
        if column in per_run.columns
    ]
    agg = {column: "mean" for column in metrics}
    agg["seed"] = "count"
    per_dataset = per_run.groupby(group_keys, dropna=False).agg(agg).reset_index()
    per_dataset = per_dataset.rename(columns={"seed": "n_seeds"})

    # 标准差单独计算，避免 agg 字典复杂化。
    std = per_run.groupby(group_keys, dropna=False)["score"].std(ddof=0).reset_index()
    std = std.rename(columns={"score": "score_std"})
    median = per_run.groupby(group_keys, dropna=False)["score"].median().reset_index()
    median = median.rename(columns={"score": "score_median"})
    per_dataset = per_dataset.merge(std, on=group_keys, how="left")
    per_dataset = per_dataset.merge(median, on=group_keys, how="left")

    per_dataset["rank"] = (
        per_dataset
        .groupby(["kind", "task_type", "dataset"])["score"]
        .rank(method="average", ascending=True)
    )
    return per_dataset.sort_values(
        ["task_type", "dataset", "rank", "entity"], kind="stable",
    ).reset_index(drop=True)


def _bootstrap_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 2 or n_bootstrap <= 0:
        return (np.nan, np.nan)
    indices = rng.integers(0, len(array), size=(n_bootstrap, len(array)))
    means = array[indices].mean(axis=1)
    return (
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def build_summary(
    per_dataset: pd.DataFrame,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """每个 (task, entity) 的总体表现；置信区间按数据集重采样。"""
    if per_dataset.empty:
        return per_dataset.copy()

    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for (kind, task_type, entity), group in per_dataset.groupby(
        ["kind", "task_type", "entity"], dropna=False,
    ):
        scores = group["score"].to_numpy(dtype=float)
        ci_low, ci_high = _bootstrap_ci(scores, n_bootstrap=n_bootstrap, rng=rng)
        row = {
            "kind": kind,
            "task_type": task_type,
            "entity": entity,
            "n_datasets": int(group["dataset"].nunique()),
            "n_runs": int(group["n_seeds"].sum()),
            "score_mean": float(np.nanmean(scores)),
            "score_median": float(np.nanmedian(scores)),
            "score_std": float(np.nanstd(scores, ddof=0)),
            "score_ci_low": ci_low,
            "score_ci_high": ci_high,
            "rank_mean": float(group["rank"].mean()),
            "rank_median": float(group["rank"].median()),
            "wins": int((group["rank"] == 1).sum()),
            "top1_rate": float((group["rank"] == 1).mean()),
        }
        # 只在对应任务里报告原生指标，避免分类表里出现 MSE=NaN 的噪声。
        if task_type == "classification":
            row["accuracy_mean"] = float(group["accuracy"].mean())
        elif task_type == "regression":
            for column in ("mse", "rmse", "mae", "r2"):
                if column in group:
                    row[f"{column}_mean"] = float(group[column].mean())
        for column in ("elapsed_seconds", "n_trials", "n_success_trials",
                       "first_success_trial", "best_trial_index", "queue_utilization"):
            if column in group:
                row[f"{column}_mean"] = float(group[column].mean())
        rows.append(row)

    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["task_type", "rank_mean", "score_mean", "entity"], kind="stable",
    ).reset_index(drop=True)


def build_overall_ranking(summary: pd.DataFrame) -> pd.DataFrame:
    """跨任务只比较任务内平均排名（等权），不平均 loss。"""
    if summary.empty:
        return pd.DataFrame()
    rows = []
    for entity, group in summary.groupby("entity", dropna=False):
        rows.append({
            "entity": entity,
            "n_tasks": int(group["task_type"].nunique()),
            "rank_mean_over_tasks": float(group["rank_mean"].mean()),
            "rank_median_over_tasks": float(group["rank_mean"].median()),
            "total_datasets": int(group["n_datasets"].sum()),
        })
    return pd.DataFrame(rows).sort_values("rank_mean_over_tasks").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════
#  统计检验
# ══════════════════════════════════════════════════════════════════════════

def _holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        value = (len(values) - rank) * values[index]
        running = max(running, value)
        adjusted[index] = min(1.0, running)
    return adjusted


def build_statistics(
    per_dataset: pd.DataFrame,
    *,
    alpha: float = 0.05,
    min_pairs: int = 5,
) -> Tuple[pd.DataFrame, str]:
    """任务内两两 Wilcoxon 符号秩检验 + Holm 校正。

    返回 ``(统计表, 说明信息)``；SciPy 不可用时返回空表与原因。
    """
    columns = [
        "task_type", "entity_a", "entity_b", "n_pairs",
        "statistic", "p_value", "p_holm", "significant",
        "mean_diff", "median_diff", "direction",
    ]
    if per_dataset.empty:
        return pd.DataFrame(columns=columns), "没有可检验的数据"
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return pd.DataFrame(columns=columns), "未安装 scipy，跳过显著性检验"

    rows: List[Dict[str, Any]] = []
    for task_type, task_group in per_dataset.groupby("task_type", dropna=False):
        pivot = task_group.pivot_table(
            index="dataset", columns="entity", values="score", aggfunc="mean",
        )
        entities = list(pivot.columns)
        for i, entity_a in enumerate(entities):
            for entity_b in entities[i + 1:]:
                pair = pivot[[entity_a, entity_b]].dropna()
                if len(pair) < min_pairs:
                    continue
                diff = pair[entity_a].to_numpy() - pair[entity_b].to_numpy()
                if np.allclose(diff, 0):
                    continue
                try:
                    result = wilcoxon(
                        pair[entity_a].to_numpy(),
                        pair[entity_b].to_numpy(),
                        zero_method="wilcox",
                        alternative="two-sided",
                    )
                    statistic, p_value = float(result.statistic), float(result.pvalue)
                except ValueError:
                    continue
                rows.append({
                    "task_type": task_type,
                    "entity_a": entity_a,
                    "entity_b": entity_b,
                    "n_pairs": int(len(pair)),
                    "statistic": statistic,
                    "p_value": p_value,
                    "mean_diff": float(np.mean(diff)),
                    "median_diff": float(np.median(diff)),
                    # mean_diff < 0 表示 a 的 loss 更低（更好）。
                    "direction": "a_better" if np.mean(diff) < 0 else "b_better",
                })

    if not rows:
        return pd.DataFrame(columns=columns), "没有满足最小配对数的比较"

    stats = pd.DataFrame(rows)
    stats["p_holm"] = np.nan
    for task_type, group in stats.groupby("task_type", dropna=False):
        stats.loc[group.index, "p_holm"] = _holm_adjust(group["p_value"].to_numpy())
    stats["significant"] = stats["p_holm"] < alpha
    return stats[columns], f"Wilcoxon signed-rank + Holm，alpha={alpha}，min_pairs={min_pairs}"


# ══════════════════════════════════════════════════════════════════════════
#  CASH-CRS 队列诊断与重复行敏感性
# ══════════════════════════════════════════════════════════════════════════

def build_queue_diagnostics(per_run: pd.DataFrame) -> pd.DataFrame:
    if per_run.empty or "queued_count" not in per_run.columns:
        return pd.DataFrame()
    columns = [
        "task_type", "dataset", "seed", "entity",
        "top_k_sim", "top_k_config", "n_push", "algorithm_n_push",
        "leave_one_out", "similarity_decay",
        "similarity_mode", "similarity_coeff_name", "similarity_coeff_path",
        "similarity_coeff_r", "similarity_intercept", "view_weights",
        "coefficient_count", "coefficient_nonzero_count",
        "coefficient_features_missing_from_kb",
        "ranked_count", "candidate_pool_count", "examined_count",
        "queued_count", "skipped_count", "source_saturated_count",
        "unexamined_count", "queue_target", "queue_filled", "skip_reasons",
        "total_kb_records", "selected_configs_count", "n_trials", "n_success_trials",
        "queue_utilization", "score", "metadata_source",
    ]
    present = [column for column in columns if column in per_run.columns]
    rows = per_run[per_run["queued_count"].notna()][present].copy()
    return rows.sort_values(["task_type", "entity", "dataset", "seed"]).reset_index(drop=True)


def build_effect_table(
    summary: pd.DataFrame,
    queue: pd.DataFrame,
) -> pd.DataFrame:
    """在 summary 上补充队列指标；CASH-CRS 配置对比用。"""
    if summary.empty:
        return summary.copy()
    effect = summary.copy()
    if queue.empty:
        return effect

    # summary 里已有一份按数据集平均的 queue_utilization_mean；
    # 这里要用按运行平均的版本，先删掉旧列避免 merge 产生 _x/_y。
    effect = effect.drop(columns=["queue_utilization_mean"], errors="ignore")
    aggregations = {
        "evaluated_trials_mean": ("n_trials", "mean"),
        "evaluated_success_mean": ("n_success_trials", "mean"),
        "queue_utilization_mean": ("queue_utilization", "mean"),
        "queued_count_mean": ("queued_count", "mean"),
        "ranked_count_mean": ("ranked_count", "mean"),
        "top_k_sim": ("top_k_sim", "first"),
        "top_k_config": ("top_k_config", "first"),
        "n_push": ("n_push", "first"),
        "algorithm_n_push": ("algorithm_n_push", "first"),
        "leave_one_out": ("leave_one_out", "first"),
        "similarity_decay": ("similarity_decay", "first"),
    }
    # 相似度来源在同一配置内是常量；用 first 避免 merge 后出现 _x/_y。
    # 旧版推荐文件没有这些列，按存在性条件聚合，保持向后兼容。
    for column in (
        "similarity_mode", "similarity_coeff_name", "similarity_coeff_path",
        "similarity_coeff_r", "similarity_intercept", "view_weights",
        "coefficient_count", "coefficient_nonzero_count",
    ):
        if column in queue.columns:
            aggregations[column] = (column, "first")
    agg = queue.groupby(["task_type", "entity"], dropna=False).agg(
        **aggregations,
    ).reset_index()
    agg["queue_bound"] = np.minimum(
        pd.to_numeric(agg["top_k_config"], errors="coerce"),
        pd.to_numeric(agg["top_k_sim"], errors="coerce")
        * pd.to_numeric(agg["n_push"], errors="coerce"),
    )
    return effect.merge(agg, on=["task_type", "entity"], how="left")


def attach_data_quality(
    per_dataset: pd.DataFrame,
    catalog: Mapping[str, Mapping[str, Any]],
) -> Tuple[pd.DataFrame, List[str]]:
    """附加重复行/缺失值信息，并返回高重复率数据集列表。"""
    if per_dataset.empty:
        return per_dataset.copy(), []

    quality = pd.DataFrame([
        {
            "dataset": name,
            "n_rows": entry.get("n_rows"),
            "n_duplicate_rows": int(entry.get("n_duplicate_rows") or 0),
            "n_missing_cells": int(entry.get("n_missing_cells") or 0),
        }
        for name, entry in catalog.items()
    ])
    merged = per_dataset.merge(quality, on="dataset", how="left")
    merged["duplicate_rate"] = (
        merged["n_duplicate_rows"] / merged["n_rows"].where(merged["n_rows"] > 0)
    )
    high = (
        merged.loc[merged["duplicate_rate"] > 0.05, "dataset"]
        .dropna().unique().tolist()
    )
    return merged, sorted(high)


def build_dedup_sensitivity(
    per_run: pd.DataFrame,
    high_duplicate_datasets: Sequence[str],
    *,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """排除高重复率数据集后重新汇总，作为泄漏风险敏感性分析。"""
    if per_run.empty or not high_duplicate_datasets:
        return pd.DataFrame()
    filtered = per_run[~per_run["dataset"].isin(set(high_duplicate_datasets))]
    if filtered.empty:
        return pd.DataFrame()
    per_dataset = build_per_dataset(filtered)
    return build_summary(per_dataset, n_bootstrap=n_bootstrap, seed=seed)


# ══════════════════════════════════════════════════════════════════════════
#  输出
# ══════════════════════════════════════════════════════════════════════════

def build_failures(
    records: Mapping[Tuple[str, str, str, int], Mapping[str, Any]],
    *,
    kind: str,
) -> pd.DataFrame:
    rows = []
    for record in records.values():
        if record.get("status") in {"success", "skipped"}:
            continue
        rows.append({
            "entity": _display_entity(record, kind),
            "method": record.get("method"),
            "dataset": record.get("dataset"),
            "seed": record.get("seed"),
            "attempt": record.get("attempt"),
            "status": record.get("status"),
            "returncode": record.get("returncode"),
            "elapsed_seconds": record.get("elapsed_seconds"),
            "error": record.get("error"),
            "run_dir": record.get("run_dir"),
        })
    return pd.DataFrame(rows)


def _format_float(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str],
                     headers: Sequence[str]) -> str:
    if frame.empty:
        return "_无数据_\n"
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row.get(column)
            if isinstance(value, (float, np.floating)):
                cells.append(_format_float(value))
            else:
                cells.append(str(value) if value is not None else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _is_missing(value: Any) -> bool:
    """判断标量/字符串是否缺失；列表等容器不视为缺失。"""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _similarity_label(row: Mapping[str, Any]) -> str:
    """为 summary.md 生成简短、可读的相似度来源标签。"""
    mode = row.get("similarity_mode")
    if _is_missing(mode) or str(mode).strip() == "":
        return "未记录（旧结果）"
    mode = str(mode)
    if mode == "weighted_linear_diff":
        name = row.get("similarity_coeff_name")
        label = "wls:" + (str(name) if not _is_missing(name) else "?")
        coefficient_r = row.get("similarity_coeff_r")
        if not _is_missing(coefficient_r):
            label += f" (r={float(coefficient_r):.3f})"
        return label
    if not _is_missing(row.get("view_weights")):
        return "multi_view:custom"
    return "multi_view:default"


def write_summary_markdown(
    path: Path,
    *,
    experiment: str,
    kind: str,
    per_run: pd.DataFrame,
    summary: pd.DataFrame,
    stats: pd.DataFrame,
    stats_note: str,
    queue: pd.DataFrame,
    high_duplicate_datasets: Sequence[str],
    dedup_summary: pd.DataFrame,
) -> None:
    lines = [
        f"# 基准对比汇总：{experiment}\n",
        f"- 类型：`{kind}`",
        f"- 成功运行：{len(per_run)} 次",
        f"- 数据集：{per_run['dataset'].nunique() if not per_run.empty else 0} 个",
        f"- 随机种子：{sorted(per_run['seed'].unique().tolist()) if not per_run.empty else []}",
        "- 主指标：`score`（loss，越小越好）；分类为 `1 - accuracy`，回归为 MSE。",
        "- 跨任务比较只看任务内排名，不直接平均不同量纲的 loss。",
        "- 平均排名按“每个数据集内先对种子取平均”计算；某方法缺失某个数据集时，"
        "该数据集不参与它的排名，需结合数据集数列阅读。",
        "",
    ]

    for task_type, title in (("classification", "分类任务"), ("regression", "回归任务")):
        task_summary = summary[summary["task_type"] == task_type] if not summary.empty else pd.DataFrame()
        if task_summary.empty:
            continue
        lines.append(f"## {title}\n")
        columns = ["entity", "n_datasets", "score_mean", "score_ci_low", "score_ci_high",
                   "rank_mean", "wins", "top1_rate"]
        headers = ["方法/配置", "数据集数", "平均 loss", "CI 下限", "CI 上限",
                   "平均排名", "第一名次数", "第一名比例"]
        if task_type == "classification":
            columns.append("accuracy_mean")
            headers.append("平均 accuracy")
        else:
            columns.extend(["mse_mean", "r2_mean"])
            headers.extend(["平均 MSE", "平均 R²"])
        lines.append(_markdown_table(task_summary, columns, headers))

    if not queue.empty:
        lines.append("\n## CASH-CRS 队列诊断\n")
        queue_aggregations = {
            "top_k_sim": ("top_k_sim", "first"),
            "top_k_config": ("top_k_config", "first"),
            "n_push": ("n_push", "first"),
            "algorithm_n_push": ("algorithm_n_push", "first"),
            "queued_mean": ("queued_count", "mean"),
            "evaluated_mean": ("n_success_trials", "mean"),
            "utilization_mean": ("queue_utilization", "mean"),
        }
        for column in ("similarity_mode", "similarity_coeff_name",
                       "similarity_coeff_r", "view_weights"):
            if column in queue.columns:
                queue_aggregations[column] = (column, "first")
        queue_summary = queue.groupby("entity", dropna=False).agg(
            **queue_aggregations,
        ).reset_index()
        queue_summary["queue_bound"] = np.minimum(
            pd.to_numeric(queue_summary["top_k_config"], errors="coerce"),
            pd.to_numeric(queue_summary["top_k_sim"], errors="coerce")
            * pd.to_numeric(queue_summary["n_push"], errors="coerce"),
        )
        queue_summary["similarity"] = [
            _similarity_label(row) for row in queue_summary.to_dict("records")
        ]
        queue_summary = queue_summary.sort_values(
            "utilization_mean", ascending=False, na_position="last",
        )
        lines.append(_markdown_table(
            queue_summary,
            ["entity", "similarity", "top_k_sim", "top_k_config", "n_push",
             "algorithm_n_push", "queue_bound", "queued_mean",
             "evaluated_mean", "utilization_mean"],
            ["配置", "相似度", "top_k_sim", "top_k_config", "n_push", "算法上限",
             "队列上限", "平均入队数", "平均成功评估数", "队列利用率"],
        ))

    lines.append("\n## 统计检验\n")
    lines.append(f"- {stats_note}")
    if stats.empty:
        lines.append("- 没有可报告的显著性或配对数据。\n")
    else:
        significant = stats[stats["significant"]]
        lines.append(
            f"- 共 {len(stats)} 个配对比较，Holm 校正后显著 {len(significant)} 个。"
        )
        if not significant.empty:
            lines.append("\n")
            lines.append(_markdown_table(
                significant.sort_values("p_holm").head(15),
                ["task_type", "entity_a", "entity_b", "n_pairs", "p_holm",
                 "mean_diff", "direction"],
                ["任务", "A", "B", "配对数", "Holm p", "平均 loss 差 (A-B)", "方向"],
            ))

    lines.append("\n## 数据质量与敏感性\n")
    if high_duplicate_datasets:
        lines.append(
            "- 重复率 > 5% 的数据集："
            + ", ".join(f"`{name}`" for name in high_duplicate_datasets)
            + "。主结果保留原数据；下表排除这些数据集后重新汇总。"
        )
        if not dedup_summary.empty:
            columns = ["task_type", "entity", "n_datasets", "score_mean", "rank_mean"]
            lines.append("\n")
            lines.append(_markdown_table(
                dedup_summary, columns,
                ["任务", "方法/配置", "数据集数", "平均 loss", "平均排名"],
            ))
    else:
        lines.append("- 没有重复率超过 5% 的数据集。")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _figure_mean_score(summary: pd.DataFrame, task_type: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = summary[summary["task_type"] == task_type].sort_values("score_mean")
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.35 * len(subset) + 1.5)))
    values = subset["score_mean"].to_numpy(dtype=float)
    lower = values - subset["score_ci_low"].to_numpy(dtype=float)
    upper = subset["score_ci_high"].to_numpy(dtype=float) - values
    lower = np.nan_to_num(lower, nan=0.0)
    upper = np.nan_to_num(upper, nan=0.0)
    ax.barh(subset["entity"], values, xerr=[lower, upper], capsize=3, color="#4C78A8")
    ax.set_xlabel("mean loss (lower is better)")
    ax.set_title(f"{task_type}: mean loss with 95% bootstrap CI")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _figure_rank_box(per_dataset: pd.DataFrame, task_type: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = per_dataset[per_dataset["task_type"] == task_type]
    if subset.empty:
        return
    entities = (
        subset.groupby("entity")["rank"].mean()
        .sort_values().index.tolist()
    )
    data = [subset.loc[subset["entity"] == entity, "rank"].to_numpy() for entity in entities]
    fig, ax = plt.subplots(figsize=(max(7, 0.55 * len(entities) + 2), 4.5))
    try:
        # Matplotlib >= 3.9 使用 tick_labels；旧版本仍叫 labels。
        ax.boxplot(data, tick_labels=entities, vert=True)
    except TypeError:
        ax.boxplot(data, labels=entities, vert=True)
    ax.set_ylabel("rank within dataset (lower is better)")
    ax.set_title(f"{task_type}: per-dataset rank distribution")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_figures(
    summary: pd.DataFrame,
    per_dataset: pd.DataFrame,
    figures_dir: Path,
) -> List[str]:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return ["未安装 matplotlib，跳过图表"]

    figures_dir.mkdir(parents=True, exist_ok=True)
    produced: List[str] = []
    for task_type in ("classification", "regression"):
        if summary.empty or not (summary["task_type"] == task_type).any():
            continue
        mean_path = figures_dir / f"mean_score_{task_type}.png"
        _figure_mean_score(summary, task_type, mean_path)
        produced.append(str(mean_path.name))
        rank_path = figures_dir / f"rank_box_{task_type}.png"
        _figure_rank_box(per_dataset, task_type, rank_path)
        produced.append(str(rank_path.name))
    return produced


# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="汇总基准对比结果（CSV、排名、统计检验、图表）",
    )
    parser.add_argument("--kind", choices=["cash-crs", "method"], required=True,
                        help="cash-crs=检索配置对比；method=多方法对比")
    parser.add_argument("--experiment", required=True,
                        help="实验名，与运行脚本的 --experiment 一致")
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--results-dir", default=None,
                        help="默认 results/<experiment>")
    parser.add_argument("--output-dir", default=None,
                        help="默认 results/<experiment>/aggregate")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG_PATH),
                        help="数据集目录，用于补充任务类型与数据质量信息")
    parser.add_argument("--min-pairs", type=int, default=5,
                        help="Wilcoxon 检验所需的最少配对数据集数")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="bootstrap 重采样次数；0 表示不做置信区间")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--dedup-threshold", type=float, default=0.05,
                        help="重复率超过该阈值的数据集进入敏感性分析")
    parser.add_argument("--filter-by-catalog", action="store_true",
                        help="只聚合目录中的数据集；基准数据集被替换后，"
                             "用它排除 runs 目录里遗留的旧数据集记录")
    parser.add_argument("--no-figures", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    # 相对路径统一相对项目根目录，避免从不同工作目录启动时找不到结果。
    runs_dir = Path(args.runs_dir).expanduser()
    if not runs_dir.is_absolute():
        runs_dir = (PROJECT_ROOT / runs_dir).resolve()
    results_dir = (
        Path(args.results_dir).expanduser()
        if args.results_dir
        else DEFAULT_RESULTS_DIR / safe_component(args.experiment)
    )
    if not results_dir.is_absolute():
        results_dir = (PROJECT_ROOT / results_dir).resolve()
    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else results_dir / "aggregate"
    )
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()

    catalog_path = Path(args.catalog).expanduser()
    if not catalog_path.is_absolute():
        catalog_path = (PROJECT_ROOT / catalog_path).resolve()
    catalog = load_catalog(catalog_path)
    task_types = {name: str(entry.get("task_type") or "unknown") for name, entry in catalog.items()}

    records = load_records(
        experiment=args.experiment,
        runs_dir=runs_dir,
        results_dir=results_dir,
    )
    if not records:
        raise FileNotFoundError(
            f"没有找到实验 {args.experiment!r} 的运行记录："
            f"{results_dir / 'manifest.jsonl'} 或 {runs_dir / safe_component(args.experiment)}"
        )

    if args.filter_by_catalog:
        catalog_keys = {str(name) for name in catalog}
        dropped = sorted(
            {str(record.get("dataset")) for record in records.values()}
            - catalog_keys
        )
        records = {
            key: record for key, record in records.items()
            if str(record.get("dataset")) in catalog_keys
        }
        if dropped:
            print(
                "[INFO] --filter-by-catalog 排除不在当前目录中的数据集："
                + ", ".join(dropped),
                file=sys.stderr,
            )

    per_run = build_per_run(records, kind=args.kind, task_types=task_types)
    failures = build_failures(records, kind=args.kind)

    output_dir.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(output_dir / "per_run.csv", index=False)
    failures.to_csv(output_dir / "failures.csv", index=False)

    if per_run.empty:
        print("[ERROR] 没有成功的运行；已写出 failures.csv，请先检查失败原因。", file=sys.stderr)
        return 1

    per_dataset = build_per_dataset(per_run)
    per_dataset, high_duplicates = attach_data_quality(per_dataset, catalog)
    # attach_data_quality 里的 5% 阈值与 CLI 参数保持一致；这里按参数重算。
    if "duplicate_rate" in per_dataset.columns:
        high_duplicates = sorted(
            per_dataset.loc[
                per_dataset["duplicate_rate"] > float(args.dedup_threshold), "dataset"
            ].dropna().unique().tolist()
        )
    summary = build_summary(per_dataset, n_bootstrap=args.bootstrap)
    overall = build_overall_ranking(summary)
    stats, stats_note = build_statistics(
        per_dataset, alpha=args.alpha, min_pairs=args.min_pairs,
    )
    queue = build_queue_diagnostics(per_run)
    effect = build_effect_table(summary, queue)
    dedup_summary = build_dedup_sensitivity(
        per_run, high_duplicates,
        n_bootstrap=args.bootstrap, seed=42,
    )

    per_dataset.to_csv(output_dir / "per_dataset.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    overall.to_csv(output_dir / "ranking_overall.csv", index=False)
    stats.to_csv(output_dir / "statistics.csv", index=False)
    if not queue.empty:
        queue.to_csv(output_dir / "queue_diagnostics.csv", index=False)
    if not effect.empty:
        effect_name = "config_effect.csv" if args.kind == "cash-crs" else "method_effect.csv"
        effect.to_csv(output_dir / effect_name, index=False)
    if not dedup_summary.empty:
        dedup_summary.to_csv(output_dir / "summary_excluding_high_duplicates.csv", index=False)

    # 计划中记录的“因任务类型跳过”组合，单独落盘便于核对。
    plan_path = results_dir / "plan.json"
    if plan_path.is_file():
        try:
            skipped = read_json(plan_path).get("skipped") or []
        except (OSError, json.JSONDecodeError):
            skipped = []
        if skipped:
            pd.DataFrame(skipped).to_csv(output_dir / "skipped.csv", index=False)

    write_summary_markdown(
        output_dir / "summary.md",
        experiment=args.experiment,
        kind=args.kind,
        per_run=per_run,
        summary=summary,
        stats=stats,
        stats_note=stats_note,
        queue=queue,
        high_duplicate_datasets=high_duplicates,
        dedup_summary=dedup_summary,
    )

    figure_notes: List[str] = []
    if not args.no_figures:
        figure_notes = write_figures(summary, per_dataset, output_dir / "figures")

    print("=" * 72)
    print(f"实验: {args.experiment} | 类型: {args.kind}")
    print(f"成功运行: {len(per_run)} | 数据集: {per_run['dataset'].nunique()} | "
          f"实体: {per_run['entity'].nunique()}")
    print(f"失败/超时: {len(failures)}")
    print(f"输出目录: {output_dir}")
    for task_type in ("classification", "regression"):
        task_summary = summary[summary["task_type"] == task_type]
        if task_summary.empty:
            continue
        best = task_summary.sort_values("rank_mean").iloc[0]
        print(f"  {task_type}: 最佳 = {best['entity']} "
              f"(mean rank={best['rank_mean']:.2f}, mean loss={best['score_mean']:.4f})")
    if high_duplicates:
        print(f"  重复率 > {args.dedup_threshold:.0%} 的数据集: {high_duplicates}")
    if figure_notes:
        print(f"  图表: {', '.join(figure_notes)}")
    elif args.no_figures:
        print("  图表: 已禁用")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
