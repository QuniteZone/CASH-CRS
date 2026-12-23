#!/usr/bin/env python3
"""QG-CASH 阶段 1：离线选择回放（只读旧产物 + 仅对新选中的配置 refit）。

对每个分类数据集：
  1. 读取上一轮 QG-CASH 的 100 条逐 trial 验证记录（非 final 的 *.csv.gz）；
  2. 按 loss_first / logloss_first / one_se 三种口径重放最终选择；
  3. 只对"与旧选择不同"的配置在 train+val 上重训一次，并在 test 上评估；
  4. 与旧 final.csv.gz、五种固定基线（可选加 CASH-CRS）比较名次。

不调用 LLM，不修改任何旧产物。输出写到
``experiences/7.QG_CASH_Results/results/qg_selection_replay/``。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

# XGBoost 即使 device=cpu 也会探测 CUDA；GPU 被占满时会永久阻塞。
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# 与上一轮 QG-CASH 运行保持一致（command.json: runtime.model_threads=1）。
os.environ.setdefault("CASH_MODEL_THREADS", "1")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "Methods" / "_shared"))

from baselines.core.data import (  # noqa: E402
    load_csv_raw_dataset, split_train_test, preprocess_train_test,
)
from baselines.core.search_space import build_search_space  # noqa: E402
from baselines.core.trainer import train_model  # noqa: E402
from baselines.core.types import ExperimentConfig, RunJob  # noqa: E402
from baselines.core.utils import derive_dataset_seed  # noqa: E402

RULES = ("loss_first", "logloss_first", "one_se")
BASELINES_6 = ("RS", "BO", "AC", "AMG", "LLMCASH")
BASELINES_7 = BASELINES_6 + ("CASH-CRS",)
EPS = 1e-12


def _finite(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.inf
    return number if math.isfinite(number) else math.inf


def canonical_config(raw) -> str:
    """把 history/final 里的配置统一成可比较的 JSON 字符串。"""
    obj = json.loads(raw) if isinstance(raw, str) else dict(raw)
    return json.dumps(obj, sort_keys=True, default=str)


def load_catalog(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(payload.get("datasets") or {})


def choose_attempt(run_root: Path, dataset: str) -> Path | None:
    """选该数据集最后一次成功的 attempt。"""
    base = run_root / "QG-CASH" / dataset / "seed_42"
    attempts = sorted(
        base.glob("attempt_*"),
        key=lambda p: int(p.name.rsplit("_", 1)[-1]),
    )
    chosen = None
    for attempt in attempts:
        finals = sorted((attempt / "result").glob("*.final.csv.gz"))
        if not finals:
            continue
        done = attempt / "done.json"
        if done.exists():
            try:
                if json.loads(done.read_text(encoding="utf-8")).get("status") != "success":
                    continue
            except Exception:  # noqa: BLE001 - 坏掉的 done.json 不阻断回放
                pass
        chosen = attempt
    return chosen


def artifacts(attempt: Path):
    finals = sorted((attempt / "result").glob("*.final.csv.gz"))
    if len(finals) != 1:
        raise RuntimeError(f"{attempt}: 期望 1 个 final 文件，实际 {len(finals)}")
    final = finals[0]
    history = final.with_name(final.name.replace(".final.csv.gz", ".csv.gz"))
    if not history.exists():
        raise RuntimeError(f"{attempt}: 找不到 history 文件 {history.name}")
    return history, final


def load_history(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["status"].astype(str).str.upper() == "SUCCESS"].copy()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df[df["score"].notna()].copy()
    if df.empty:
        raise RuntimeError(f"{path}: 没有可用的 SUCCESS trial")
    return df.reset_index(drop=True)


def select(df: pd.DataFrame, rule: str, n_val: int) -> dict:
    """按 runner 的选择口径重放；返回选中的行与候选池大小。"""
    records = []
    for idx, row in df.iterrows():
        records.append({
            "idx": int(idx),
            "score": _finite(row["score"]),
            "log_loss": _finite(row["log_loss"]),
            "config_key": canonical_config(row["config"]),
            "family": str(row.get("algorithm") or ""),
        })
    if rule == "loss_first":
        pool = records
        key = lambda item: (item["score"], item["log_loss"])  # noqa: E731
    elif rule in {"logloss_first", "one_se"}:
        pool = records
        if rule == "one_se":
            floor = min(item["score"] for item in records)
            accuracy = max(0.0, min(1.0, 1.0 - floor))
            se = math.sqrt(max(accuracy * (1.0 - accuracy), 0.0) / n_val)
            band = [item for item in pool if item["score"] <= floor + se]
            pool = band or pool
        key = lambda item: (item["log_loss"], item["score"])  # noqa: E731
    else:
        raise ValueError(f"未知选择口径: {rule}")
    best = min(pool, key=key)
    row = df.iloc[best["idx"]]
    return {
        **best,
        "rule": rule,
        "n_candidates": len(records),
        "n_pool": len(pool),
        "val_score": float(row["score"]),
        "val_accuracy": float(row["accuracy"]),
        "val_log_loss": _finite(row["log_loss"]),
    }


def split_dataset(entry: dict):
    csv_path = PROJECT / str(entry["path"])
    X_dev, X_test_raw, y_dev, y_test_raw, task_type = load_csv_raw_dataset(
        csv_path=str(csv_path), seed=42, test_size=0.2,
        target_col=entry.get("target"),
        drop_cols=list(entry.get("drop_columns") or []),
        task_type=entry.get("task_type"),
    )
    X_train_raw, X_val_raw, y_train_raw, y_val_raw = split_train_test(
        X_dev, y_dev, test_size=0.25, random_state=42, task_type=task_type,
        context="replay inner validation split",
    )
    n_val = len(y_val_raw)
    X_full, y_full, X_test, y_test = preprocess_train_test(
        X_dev, y_dev, X_test_raw, y_test_raw, task_type,
    )
    return n_val, X_full, y_full, X_test, y_test, task_type


def refit(dataset: str, config_key: str, entry: dict, task_type: str,
          X_full, y_full, X_test, y_test, cs) -> dict:
    config = json.loads(config_key)
    exp_config = ExperimentConfig(
        dataset=dataset, fold_index=0, random_state=42,
        metric=str(entry.get("metric") or "accuracy"),
        task_type=task_type, hpo_method="QG-CASH", max_iterations=100,
        csv_path=str(PROJECT / str(entry["path"])),
        csv_drop_cols=list(entry.get("drop_columns") or []),
        csv_target_col=entry.get("target"),
        test_size=0.2, validation_size=0.25,
    )
    value = train_model(RunJob(
        X_train=X_full, y_train=y_full, X_test=X_test, y_test=y_test,
        metric=exp_config.metric, config=config, cs=cs, seed=42,
        exp_config=exp_config, task_type=task_type,
    ))
    return {
        "test_loss": float(value.default),
        "test_accuracy": float(value.accuracy),
        "test_log_loss": _finite(value.log_loss),
        "test_f1": float(value.f1),
        "test_roc_auc": float(value.roc_auc),
        "status": str(value.status),
        "error_msg": str(value.error_msg or ""),
    }


def metrics_from_final(final_path: Path, config_key: str) -> dict:
    row = pd.read_csv(final_path).iloc[0]
    return {
        "test_loss": float(row["default"]),
        "test_accuracy": float(row["accuracy"]),
        "test_log_loss": _finite(row["log_loss"]),
        "test_f1": float(row["f1"]),
        "test_roc_auc": float(row["roc_auc"]),
        "status": str(row["status"]),
        "error_msg": str(row.get("error_msg") or ""),
        "original_config_key": canonical_config(row["config"]),
    }


def rank_of(loss: float, others: list[float]) -> tuple[float, bool, bool]:
    """返回 (平均名次, 并列第一, 严格第一)。"""
    n_less = sum(1 for value in others if value < loss - EPS)
    n_equal = sum(1 for value in others if abs(value - loss) <= EPS)
    return 1.0 + n_less + n_equal / 2.0, n_less == 0, n_less == 0 and n_equal == 0


def load_baselines(path: Path) -> dict[str, dict[str, float]]:
    df = pd.read_csv(path)
    df = df[(df["task_type"] == "classification")
            & (df["method"].isin(BASELINES_7))]
    out: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        out.setdefault(str(row["dataset"]), {})[str(row["method"])] = float(row["score"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="qg_full_35ds_b100")
    parser.add_argument("--catalog", default="Config/datasets_benchmark_v2.yaml")
    parser.add_argument(
        "--baseline-per-run",
        default=("experiences/4.Baseline_Comparison_Results/results/"
                 "cash_comparison_35ds_v2_b100c50/aggregate/per_run.csv"))
    parser.add_argument(
        "--output-dir",
        default="experiences/7.QG_CASH_Results/results/qg_selection_replay")
    parser.add_argument("--rules", default=",".join(RULES))
    parser.add_argument("--datasets", default="")
    parser.add_argument("--dry-run", action="store_true",
                        help="只重放选择，不 refit、不评估测试集")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rules = [item.strip() for item in args.rules.split(",") if item.strip()]
    for rule in rules:
        if rule not in RULES:
            raise SystemExit(f"未知口径 {rule!r}；可选 {RULES}")

    catalog = load_catalog(PROJECT / args.catalog)
    datasets = [name for name, entry in catalog.items()
                if str(entry.get("task_type")) == "classification"]
    if args.datasets:
        wanted = [item.strip() for item in args.datasets.split(",") if item.strip()]
        datasets = [name for name in wanted if name in datasets]
        missing = [name for name in wanted if name not in datasets]
        if missing:
            raise SystemExit(f"不是分类数据集或不在 catalog: {missing}")
    datasets.sort()
    if args.limit:
        datasets = datasets[:args.limit]

    run_root = (PROJECT / "experiences" / "7.QG_CASH_Results" / "runs"
                / args.experiment)
    out_dir = PROJECT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_baselines(PROJECT / args.baseline_per_run)

    rows = []
    details = {}
    refit_cache: dict[tuple[str, str], dict] = {}
    warnings: list[str] = []

    print(f"[replay] experiment={args.experiment} datasets={len(datasets)} "
          f"rules={rules} dry_run={args.dry_run}", flush=True)
    for number, dataset in enumerate(datasets, 1):
        entry = catalog[dataset]
        print(f"\n[{number}/{len(datasets)}] {dataset}", flush=True)
        try:
            attempt = choose_attempt(run_root, dataset)
            if attempt is None:
                warnings.append(f"{dataset}: 没有成功 attempt")
                continue
            history_path, final_path = artifacts(attempt)
            history = load_history(history_path)
            final_metrics = metrics_from_final(final_path, "")
            old_config = final_metrics["original_config_key"]
            old_family = str(json.loads(old_config).get("__choice__", ""))
            n_val, X_full, y_full, X_test, y_test, task_type = split_dataset(entry)
            cs = build_search_space(
                seed=derive_dataset_seed(42, dataset), task_type=task_type)
            print(f"  history trials={len(history)} n_val={n_val} "
                  f"old_family={old_family} attempt={attempt.name}", flush=True)

            record = {
                "dataset": dataset,
                "attempt": str(attempt.relative_to(PROJECT)),
                "n_val": n_val,
                "n_history": int(len(history)),
                "old_config_key": old_config,
                "old_family": old_family,
                "old_val_score": float(history["score"].min()),
                "old_test_loss": final_metrics["test_loss"],
                "old_test_accuracy": final_metrics["test_accuracy"],
                "old_test_log_loss": final_metrics["test_log_loss"],
                "old_test_status": final_metrics["status"],
            }
            selected = {}
            for rule in rules:
                choice = select(history, rule, n_val)
                selected[rule] = choice
                record[f"{rule}_config_key"] = choice["config_key"]
                record[f"{rule}_family"] = choice["family"]
                record[f"{rule}_val_score"] = choice["val_score"]
                record[f"{rule}_val_accuracy"] = choice["val_accuracy"]
                record[f"{rule}_val_log_loss"] = choice["val_log_loss"]
                record[f"{rule}_n_pool"] = choice["n_pool"]
                record[f"{rule}_changed"] = bool(
                    choice["config_key"] != old_config)
                if not args.dry_run:
                    if choice["config_key"] == old_config:
                        metrics = dict(final_metrics)
                        metrics["refit"] = False
                    else:
                        cache_key = (dataset, choice["config_key"])
                        if cache_key not in refit_cache:
                            print(f"  refit {rule}: {choice['family']} "
                                  f"(val_score={choice['val_score']:.6f})",
                                  flush=True)
                            refit_cache[cache_key] = refit(
                                dataset, choice["config_key"], entry, task_type,
                                X_full, y_full, X_test, y_test, cs)
                        metrics = dict(refit_cache[cache_key])
                        metrics["refit"] = True
                    record[f"{rule}_test_loss"] = metrics["test_loss"]
                    record[f"{rule}_test_accuracy"] = metrics["test_accuracy"]
                    record[f"{rule}_test_log_loss"] = metrics["test_log_loss"]
                    record[f"{rule}_test_f1"] = metrics["test_f1"]
                    record[f"{rule}_test_status"] = metrics.get("status", "")
                    record[f"{rule}_refit"] = metrics.get("refit", False)
                    record[f"{rule}_delta_test_loss"] = (
                        metrics["test_loss"] - record["old_test_loss"])
                    record[f"{rule}_delta_test_accuracy"] = (
                        metrics["test_accuracy"] - record["old_test_accuracy"])

            # 名次：6 方法（5 基线 + QG）与 7 方法（再加 CASH-CRS）
            base = baseline.get(dataset, {})
            if not args.dry_run:
                for scope, methods in (("rank6", BASELINES_6),
                                       ("rank7", BASELINES_7)):
                    others = [base[m] for m in methods if m in base]
                    if len(others) < 5:
                        warnings.append(
                            f"{dataset}: 基线缺失（{scope} 只有 {len(others)} 个）")
                        continue
                    old_rank, old_tied, old_strict = rank_of(
                        record["old_test_loss"], others)
                    record[f"old_{scope}"] = old_rank
                    record[f"old_{scope}_tied_first"] = old_tied
                    record[f"old_{scope}_strict_first"] = old_strict
                    for rule in rules:
                        value = record.get(f"{rule}_test_loss")
                        if value is None:
                            continue
                        rank, tied, strict = rank_of(value, others)
                        record[f"{rule}_{scope}"] = rank
                        record[f"{rule}_{scope}_tied_first"] = tied
                        record[f"{rule}_{scope}_strict_first"] = strict

            if not args.dry_run:
                mismatch = selected["loss_first"]["config_key"] != old_config
                if mismatch:
                    warnings.append(
                        f"{dataset}: loss_first 重放与旧 final 选择不一致")
            record["loss_first_matches_old"] = bool(
                selected["loss_first"]["config_key"] == old_config)
            rows.append(record)
            details[dataset] = {
                "attempt": record["attempt"],
                "old_config_key": old_config,
                "selected": {
                    rule: {
                        "config_key": selected[rule]["config_key"],
                        "family": selected[rule]["family"],
                        "val_score": selected[rule]["val_score"],
                        "val_log_loss": selected[rule]["val_log_loss"],
                        "n_pool": selected[rule]["n_pool"],
                        "changed": selected[rule]["config_key"] != old_config,
                    } for rule in rules
                },
            }
        except Exception as exc:  # noqa: BLE001 - 单数据集失败不阻断其余
            warnings.append(f"{dataset}: {type(exc).__name__}: {exc}")
            print(f"  ERROR {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()

        # 每处理完一个数据集就落盘，长任务中断也能看到进度。
        if rows:
            pd.DataFrame(rows).to_csv(
                out_dir / "per_dataset.csv", index=False, encoding="utf-8-sig")
            (out_dir / "selection_details.json").write_text(
                json.dumps(details, ensure_ascii=False, indent=2),
                encoding="utf-8")

    frame = pd.DataFrame(rows)
    summary = {
        "experiment": args.experiment,
        "rules": rules,
        "dry_run": bool(args.dry_run),
        "n_datasets": int(len(frame)),
        "datasets": list(frame["dataset"]) if len(frame) else [],
        "warnings": warnings,
        "loss_first_mismatches": [
            str(row["dataset"]) for _, row in frame.iterrows()
            if not bool(row.get("loss_first_matches_old", True))
        ] if len(frame) else [],
    }
    if not args.dry_run and len(frame):
        for rule in rules:
            changed = frame[frame[f"{rule}_changed"]]
            delta = changed[f"{rule}_delta_test_loss"]
            summary[rule] = {
                "n_changed": int(len(changed)),
                "changed_datasets": list(changed["dataset"]),
                "n_improved": int((delta < -EPS).sum()),
                "n_worse": int((delta > EPS).sum()),
                "n_tied": int(delta.abs().le(EPS).sum()),
                "mean_delta_test_loss_changed": (
                    float(delta.mean()) if len(delta) else 0.0),
                "median_delta_test_loss_changed": (
                    float(delta.median()) if len(delta) else 0.0),
                "n_refit": int(frame[f"{rule}_refit"].sum()),
            }
            for scope in ("rank6", "rank7"):
                old_first = int(frame[f"old_{scope}_strict_first"].sum())
                new_first = int(frame[f"{rule}_{scope}_strict_first"].sum())
                gained = frame[~frame[f"old_{scope}_strict_first"]
                               & frame[f"{rule}_{scope}_strict_first"]]
                lost = frame[frame[f"old_{scope}_strict_first"]
                             & ~frame[f"{rule}_{scope}_strict_first"]]
                summary[rule][f"{scope}_old_strict_first"] = old_first
                summary[rule][f"{scope}_new_strict_first"] = new_first
                summary[rule][f"{scope}_gained_first"] = list(gained["dataset"])
                summary[rule][f"{scope}_lost_first"] = list(lost["dataset"])
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[replay] done. rows={len(frame)} warnings={len(warnings)}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
