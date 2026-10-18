#!/usr/bin/env python3
"""
9_02_RunResult_exchange.py — 将 rs_balancing 运行结果转换为 CASH 知识库源 JSON

【作用】
  读取 DATA/Storage/rs_balancing/<日期>/ 下的全部 validation CSV，
  只保留 status == 'SUCCESS' 的 trial，按 (dataset, configuration) 聚合后，
  为每个数据集选定**唯一一个**指标，输出与 1*_Filtered.json 同构的记录：

      {
        "algorithm":        str,
        "configuration":    dict,
        "performance_score": float,
        "metric":           str,
        "task_type":        str,
        "dataset_id":       str
      }

  输出文件默认为 DATA/raw_sources/data/9RunResult_Filtered.json。
  命名保持 _Filtered.json 后缀，便于 2.1.ProcessRecordData.py 推导
  对应的 _Processed.json。

【为什么一条配置只保留一个指标】
  3.Build_CASH_KB.py 的 MD5 唯一键是
      source_name + dataset_name + algorithm + hyperparameters
  不包含 metric。同一配置若按多指标拆成多行，会在入库时互相覆盖。
  因此这里在源头就为每个数据集固定一个指标。

【指标选择规则（逐数据集，而不是逐记录）】
  分类（优先级）:  roc_auc  >  f1  >  accuracy
  回归（优先级）:  neg_rmse >  r2  >  neg_mae

  · 可用性判定：该列在数据集中至少有 MIN_VALID_SHARE 的记录为有限值。
    - roc_auc 额外要求 > 0：trainer 在概率不可用时把 roc_auc 写成 0.0，
      0 是"缺失哨兵"，不是真实值。
    - r2 额外要求 >= 0：_pipeline_common._normalize_r2 会删除负 R²，
      提前过滤可避免 2.1 阶段静默丢记录。
  · 选定指标后，该数据集内不满足可用性判定的行会被丢弃并计入报告。

  为什么回归不优先 r2：
    实测 3,524 条回归记录中 r2 < 0 占 40.8%（1,439 条），而
    _normalize_r2 会把它们全部删除；neg_rmse 走 IQR fence，
    只剔除极端异常值，保留率高得多。
  为什么禁止 mse：
    _classify_metric('mse') 落到 'other'，极性对齐后 _cs = -mse < 0，
    _normalize_other 会删除全部记录；且 algorithm_evaluator 不支持 mse，
    会静默回退到 1 - MAE/baseline_MAE。

【去重与聚合】
  同一 (dataset, algorithm, configuration) 可能出现多次（随机搜索回访）。
  脚本对这些行取所选指标的均值；若所有重复行取值相同（当前数据的实际情况），
  均值等于原值，不会引入偏差。

【用法】
python 9_02_RunResult_exchange.py

python 9_02_RunResult_exchange.py \
      --input-dir DATA/Storage/rs_balancing/20261010 \
      --output DATA/raw_sources/data/9RunResult_Filtered.json

【后续注册（本脚本不执行，仅提示）】
  1. _pipeline_common.SourceRecordDatasetsPathLists_Filtered 加入输出文件
  2. 3.Build_CASH_KB.py 的 RAW_JSON_LIST 加入 2.1 产出的 _Processed.json
  3. 3.Build_CASH_KB.py 的 source_mapping 增加文件名匹配项
  4. LLM-CASH catalog 的 metric_name 同步为本脚本选出的指标
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
DEFAULT_INPUT_BASE = os.path.join(PROJECT_ROOT, "DATA/Storage/rs_balancing")
DEFAULT_OUTPUT = os.path.join(
    PROJECT_ROOT, "DATA/raw_sources/data/9RunResult_Filtered.json"
)

# 指标可用性阈值：至少 95% 的记录为有限值才采用该指标
MIN_VALID_SHARE = 0.95

# (metric_name, source_column, transform)
# transform 把源列转换为 knowledge-base 中的 performance_score
CLASSIFICATION_PRIORITY = [
    ("roc_auc", "roc_auc", lambda v: v),
    ("f1", "f1", lambda v: v),
    ("accuracy", "accuracy", lambda v: v),
]
REGRESSION_PRIORITY = [
    ("neg_rmse", "rmse", lambda v: -v),
    ("r2", "r2", lambda v: v),
    ("neg_mae", "mae", lambda v: -v),
]

REQUIRED_COLUMNS = ["dataset", "algorithm", "config", "status"]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def log(msg: str = "") -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def resolve_input_dir(arg: str | None) -> str:
    """未指定时自动选择 DATA/Storage/rs_balancing 下最新的日期目录。"""
    if arg:
        return os.path.abspath(arg)
    subs = [
        p for p in glob.glob(os.path.join(DEFAULT_INPUT_BASE, "*"))
        if os.path.isdir(p)
    ]
    if subs:
        return max(subs, key=os.path.basename)
    return DEFAULT_INPUT_BASE


def load_run_frames(input_dir: str):
    """加载 validation 与 final CSV。"""
    all_files = sorted(glob.glob(os.path.join(input_dir, "*.csv.gz")))
    val_files = [f for f in all_files if not f.endswith(".final.csv.gz")]
    final_files = [f for f in all_files if f.endswith(".final.csv.gz")]

    if not val_files:
        raise FileNotFoundError(
            f"未找到 validation CSV（*.csv.gz）: {input_dir}"
        )

    log(f"读取 {len(val_files)} 个 validation 文件 ...")
    frames = [pd.read_csv(f) for f in val_files]
    df = pd.concat(frames, ignore_index=True)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"validation CSV 缺少必需列: {missing}")

    finals = None
    if final_files:
        log(f"读取 {len(final_files)} 个 final 文件 ...")
        finals = pd.concat([pd.read_csv(f) for f in final_files], ignore_index=True)

    return df, finals


def build_task_type_map(df: pd.DataFrame, finals: pd.DataFrame | None) -> dict:
    """
    建立 dataset → task_type。

    优先使用 final CSV 的 task_type 列；缺失时回退到 run 的 metric 列
    （accuracy → classification，其余 → regression）。
    """
    task_map: dict[str, str] = {}

    if finals is not None and "task_type" in finals.columns:
        for ds, tt in zip(finals["dataset"], finals["task_type"]):
            if isinstance(tt, str) and tt in ("classification", "regression"):
                task_map[ds] = tt

    if "metric" in df.columns:
        metric_map = (
            df.drop_duplicates("dataset").set_index("dataset")["metric"].to_dict()
        )
        for ds, metric in metric_map.items():
            if ds in task_map:
                continue
            if str(metric).lower() == "accuracy":
                task_map[ds] = "classification"
            else:
                task_map[ds] = "regression"
            log(f"  [警告] {ds} 缺少 final task_type，按 run metric 推断为 {task_map[ds]}")

    return task_map


def choose_metric(
    scores: pd.DataFrame,
    task_type: str,
) -> tuple[str, str, np.ndarray]:
    """
    为一个数据集选择指标。

    Returns
    -------
    (metric_name, source_column, valid_mask)
    """
    priority = (
        CLASSIFICATION_PRIORITY
        if task_type == "classification"
        else REGRESSION_PRIORITY
    )

    best = None  # (valid_share, metric_name, column, mask)
    for metric_name, col, _ in priority:
        series = scores[col].astype(float)
        mask = np.isfinite(series.to_numpy())

        # 缺失哨兵与负值过滤
        if metric_name == "roc_auc":
            mask &= (series.to_numpy() > 0)
        elif metric_name == "r2":
            mask &= (series.to_numpy() >= 0)

        share = float(mask.mean()) if len(mask) else 0.0

        if share >= MIN_VALID_SHARE:
            return metric_name, col, mask

        if best is None or share > best[0]:
            best = (share, metric_name, col, mask)

    # 所有指标都达不到阈值：退化为可用率最高的一个，并丢弃其无效行
    share, metric_name, col, mask = best
    log(
        f"    [警告] 所有候选指标可用率均 < {MIN_VALID_SHARE:.0%}，"
        f"退化采用 {metric_name}（可用率 {share:.1%}）"
    )
    return metric_name, col, mask


def convert(df: pd.DataFrame, task_map: dict) -> tuple[list[dict], list[dict]]:
    """执行过滤、选指标、聚合与记录构造。"""
    stats: list[dict] = []
    records: list[dict] = []

    # 仅保留 SUCCESS
    n_raw = len(df)
    success_mask = df["status"].astype(str).str.upper() == "SUCCESS"
    ok = df[success_mask].copy()
    log(f"SUCCESS 行: {len(ok):,} / {n_raw:,}（丢弃 {n_raw - len(ok):,}）")

    # 按数据集聚合并发处理
    for ds, group in ok.groupby("dataset", sort=True):
        task_type = task_map.get(ds)
        if task_type is None:
            log(f"  [警告] {ds} 无法确定 task_type，跳过 {len(group)} 行")
            continue

        # 去重前先保留原始行数，供报告使用
        n_before = len(group)

        metric_name, col, mask = choose_metric(group, task_type)
        selected = group.loc[mask, ["algorithm", "config", col]].copy()
        n_invalid = int((~mask).sum())

        if selected.empty:
            log(f"  [警告] {ds} 选定指标 {metric_name} 后无有效记录，跳过")
            continue

        # transform: neg_rmse / neg_mae 取负
        transform = dict(
            (m, fn) for m, _, fn in
            (CLASSIFICATION_PRIORITY + REGRESSION_PRIORITY)
        )[metric_name]
        selected["perf_score"] = transform(selected[col].astype(float))

        # 同一 (algorithm, config) 可能被多次采样：取均值
        # 列名不要以 "_" 开头：itertuples 会把这样的字段重命名为 _N。
        agg = (
            selected.groupby(["algorithm", "config"], sort=False, as_index=False)
            .agg(perf_score=("perf_score", "mean"), n_rows=("perf_score", "size"))
        )
        n_dup_groups = int((agg["n_rows"] > 1).sum())
        n_dup_rows = int((agg["n_rows"] - 1).sum())

        n_written = 0
        for row in agg.itertuples(index=False):
            try:
                configuration = json.loads(row.config)
            except Exception as exc:
                log(f"  [警告] {ds} configuration 解析失败，跳过: {exc}")
                continue

            score = float(row.perf_score)
            if not np.isfinite(score):
                continue

            records.append({
                "algorithm": row.algorithm,
                "configuration": configuration,
                "performance_score": score,
                "metric": metric_name,
                "task_type": task_type,
                "dataset_id": ds,
            })
            n_written += 1

        stats.append({
            "dataset_id": ds,
            "task_type": task_type,
            "metric": metric_name,
            "success_rows": n_before,
            "invalid_metric_rows": n_invalid,
            "duplicate_groups": n_dup_groups,
            "duplicate_rows_collapsed": n_dup_rows,
            "records": n_written,
        })

    return records, stats


def write_json_array(records: list[dict], path: str) -> None:
    """写成一记录一行的 JSON 数组，兼容现有 1*_Filtered.json 格式。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("[\n")
        n = len(records)
        for i, rec in enumerate(records):
            f.write("  ")
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False))
            f.write(",\n" if i < n - 1 else "\n")
        f.write("]\n")
    os.replace(tmp, path)


def print_summary(records: list[dict], stats: list[dict], output: str) -> None:
    log("")
    log("=" * 78)
    log(f"数据集数量: {len(stats)}")
    log(f"知识库记录: {len(records):,}")
    log(f"输出文件:   {output}")
    log("")

    metric_counts = Counter(s["metric"] for s in stats)
    log("指标分布:")
    for m, c in metric_counts.most_common():
        log(f"  {m:12s} {c:3d} 个数据集")

    log("")
    log(f"{'dataset':42s} {'task':15s} {'metric':10s} {'SUCCESS':>8s} "
        f"{'invalid':>8s} {'dup':>5s} {'records':>8s}")
    log("-" * 100)
    for s in sorted(stats, key=lambda x: x["dataset_id"]):
        log(
            f"{s['dataset_id']:42s} {s['task_type']:15s} {s['metric']:10s} "
            f"{s['success_rows']:8d} {s['invalid_metric_rows']:8d} "
            f"{s['duplicate_rows_collapsed']:5d} {s['records']:8d}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将 rs_balancing 运行结果转换为 CASH 知识库源 JSON"
    )
    parser.add_argument(
        "--input-dir", default=None,
        help="包含 *.csv.gz 的目录；默认自动选择 "
             "DATA/Storage/rs_balancing 下最新的日期目录",
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT,
        help=f"输出 JSON 路径（默认 {DEFAULT_OUTPUT}）",
    )
    parser.add_argument(
        "--report", default=None,
        help="可选：逐数据集统计报告路径（JSON）",
    )
    args = parser.parse_args()

    input_dir = resolve_input_dir(args.input_dir)
    output = os.path.abspath(args.output)

    log("=" * 78)
    log("9_02 运行结果 → 知识库源 JSON")
    log(f"输入目录: {input_dir}")
    log(f"输出文件: {output}")

    df, finals = load_run_frames(input_dir)
    log(f"总 trial 行: {len(df):,}")

    task_map = build_task_type_map(df, finals)
    log(f"task_type 覆盖: {len(task_map)} 个数据集")

    records, stats = convert(df, task_map)
    if not records:
        log("[!] 没有生成任何记录，终止。")
        return 1

    write_json_array(records, output)
    print_summary(records, stats, output)

    if args.report:
        report_path = os.path.abspath(args.report)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "input_dir": input_dir,
                    "output": output,
                    "total_records": len(records),
                    "datasets": stats,
                },
                f, ensure_ascii=False, indent=2,
            )
        log(f"报告已写入: {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
