#!/usr/bin/env python
"""把 DATA/Benchmark 的 35 个数据集登记为统一的 YAML 目录。

统一 CLI 默认只认 ``Config/datasets.yaml``（5 个示例数据集）。基准实验使用
本脚本生成的 ``Config/datasets_benchmark.yaml``，再通过
``--dataset-catalog`` 传给各方法，因此不需要把 35 个数据集硬编码进
``Config/datasets.yaml``，也不会影响日常冒烟实验。

数据来源与优先级：

- 数据文件：``DATA/Benchmark/dataset_index.csv`` 的 ``folder`` 字段
  → ``DATA/Benchmark/<folder>/data.csv``；
- 目标列：``metadata.json`` 的 ``target_column``，缺失时回退到索引表；
- 辅助标签：``metadata.json`` 的 ``auxiliary_label_columns``，全部放入
  ``drop_columns``，避免多标签数据集把其他标签当成特征造成泄漏；
- 任务类型：``metadata.json`` 的 ``task_type``，并与索引表交叉校验；
- 评价指标：分类用 ``accuracy``，回归用 ``mse``（统一 runner 中均为
  “越小越好”的 loss 口径）。

常用命令::

    cd <项目根目录>
    python experiences/4.Baseline_Comparison_Results/build_benchmark_catalog.py
    python experiences/4.Baseline_Comparison_Results/build_benchmark_catalog.py --check
    python experiences/4.Baseline_Comparison_Results/build_benchmark_catalog.py --print
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

# 脚本位于 experiences/4.Baseline_Comparison_Results/，上两级即项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_ROOT = PROJECT_ROOT / "DATA" / "Benchmark"
DEFAULT_OUTPUT = PROJECT_ROOT / "Config" / "datasets_benchmark.yaml"

# 统一 runner 的 loss 口径：分类正确率越高越好，但内部会转换成 1-accuracy；
# 回归直接最小化 MSE。这里写进目录，方法入口无需再判断任务类型。
METRIC_BY_TASK = {
    "classification": "accuracy",
    "regression": "mse",
}


def _read_csv_header(path: Path) -> List[str]:
    """只读取 CSV 表头，避免为了校验列名把大文件完整载入内存。"""
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV 为空: {path}") from exc


def _load_index(index_path: Path) -> List[Dict[str, str]]:
    if not index_path.is_file():
        raise FileNotFoundError(f"找不到数据集索引: {index_path}")
    with index_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"数据集索引为空: {index_path}")
    return rows


def _build_entry(
    row: Dict[str, str],
    *,
    benchmark_root: Path,
) -> tuple[str, Dict[str, Any]]:
    label = (row.get("label") or "").strip()
    if not label:
        raise ValueError(f"索引行缺少 label: {row}")

    folder = (row.get("folder") or "").strip()
    if not folder:
        raise ValueError(f"{label}: 索引行缺少 folder")

    dataset_dir = benchmark_root / folder
    data_path = dataset_dir / "data.csv"
    metadata_path = dataset_dir / "metadata.json"
    if not data_path.is_file():
        raise FileNotFoundError(f"{label}: 找不到数据文件 {data_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"{label}: 找不到元数据 {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    # 目标列以逐数据集 metadata 为准；索引表只做一致性校验与兜底。
    target = metadata.get("target_column") or row.get("target_column")
    if not target:
        raise ValueError(f"{label}: metadata.json 与索引表都没有 target_column")

    index_target = (row.get("target_column") or "").strip()
    if index_target and index_target != str(target):
        raise ValueError(
            f"{label}: 目标列不一致，索引表={index_target!r}，metadata={target!r}"
        )

    task_type = (metadata.get("task_type") or row.get("task_type") or "").strip().lower()
    index_task = (row.get("task_type") or "").strip().lower()
    if index_task and task_type and index_task != task_type:
        raise ValueError(
            f"{label}: 任务类型不一致，索引表={index_task!r}，metadata={task_type!r}"
        )
    if task_type not in METRIC_BY_TASK:
        raise ValueError(f"{label}: 不支持的任务类型 {task_type!r}")

    aux_columns = metadata.get("auxiliary_label_columns") or []
    if not isinstance(aux_columns, list):
        raise ValueError(f"{label}: auxiliary_label_columns 必须是列表")

    header = _read_csv_header(data_path)
    header_set = set(header)
    if str(target) not in header_set:
        raise ValueError(f"{label}: 目标列 {target!r} 不在 CSV 表头中")
    missing_aux = [column for column in aux_columns if column not in header_set]
    if missing_aux:
        raise ValueError(f"{label}: 辅助标签列不在 CSV 表头中: {missing_aux}")

    declared_aux = row.get("n_auxiliary_labels")
    if declared_aux not in (None, "") and int(declared_aux) != len(aux_columns):
        raise ValueError(
            f"{label}: 索引表声明 {declared_aux} 个辅助标签，"
            f"metadata 实际 {len(aux_columns)} 个"
        )

    # 优先使用相对项目根目录的路径，便于整个仓库迁移；
    # 自定义的仓库外 benchmark-root 则保留绝对路径。
    try:
        stored_path = data_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        stored_path = str(data_path)

    entry: Dict[str, Any] = {
        "path": stored_path,
        "target": str(target),
        "drop_columns": [str(column) for column in aux_columns],
        "metric": METRIC_BY_TASK[task_type],
        "task_type": task_type,
        # 以下字段不参与训练，只用于实验前审计与结果分组。
        "openml_id": int(row["openml_id"]) if row.get("openml_id") else None,
        "openml_name": row.get("name") or None,
        "n_rows": int(row["n_rows"]) if row.get("n_rows") else None,
        "n_features": int(row["n_features"]) if row.get("n_features") else None,
        "n_auxiliary_labels": len(aux_columns),
        "n_missing_cells": int(row["n_missing_cells"]) if row.get("n_missing_cells") else 0,
        "n_duplicate_rows": int(row["n_duplicate_rows"]) if row.get("n_duplicate_rows") else 0,
    }
    return label, entry


def build_catalog(
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
) -> Dict[str, Dict[str, Any]]:
    """读取索引与 metadata，返回 ``{label: entry}``（保持索引表顺序）。"""
    index_path = benchmark_root / "dataset_index.csv"
    rows = _load_index(index_path)

    catalog: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        label, entry = _build_entry(row, benchmark_root=benchmark_root)
        if label in catalog:
            raise ValueError(f"数据集标签重复: {label}")
        catalog[label] = entry
    return catalog


def _counts(catalog: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    counts = {"classification": 0, "regression": 0}
    for entry in catalog.values():
        counts[entry["task_type"]] = counts.get(entry["task_type"], 0) + 1
    return counts


def render_catalog(
    catalog: Dict[str, Dict[str, Any]],
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    output: Path = DEFAULT_OUTPUT,
) -> str:
    """生成带说明头的 YAML 文本（确定性输出，方便 --check 比对）。"""
    counts = _counts(catalog)
    try:
        root_label = benchmark_root.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        root_label = str(benchmark_root)
    try:
        output_label = output.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        output_label = str(output)
    header = (
        "# 自动生成，请勿手工编辑。\n"
        "# 生成命令: python experiences/4.Baseline_Comparison_Results/build_benchmark_catalog.py "
        f"--benchmark-root {root_label} --output {output_label}\n"
        f"# 数据来源: {root_label}/dataset_index.csv + 各数据集 metadata.json\n"
        f"# 数据集数量: {len(catalog)}"
        f"（分类 {counts.get('classification', 0)} / 回归 {counts.get('regression', 0)}）\n"
        f"# 使用方式: python Methods/<Method>/run.py "
        f"--dataset <label> --dataset-catalog {output_label}\n"
    )
    body = yaml.safe_dump(
        {"datasets": catalog},
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=120,
    )
    return header + body


def _diff_summary(expected: str, actual: str) -> str:
    """给出足够定位问题、但不会刷屏的差异摘要。"""
    expected_lines = expected.splitlines()
    actual_lines = actual.splitlines()
    if expected_lines == actual_lines:
        return "内容一致"
    for index, (left, right) in enumerate(zip(expected_lines, actual_lines), start=1):
        if left != right:
            return (
                f"第 {index} 行起不同：\n"
                f"  期望: {left}\n"
                f"  实际: {right}"
            )
    return f"行数不同：期望 {len(expected_lines)} 行，实际 {len(actual_lines)} 行"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="生成 Config/datasets_benchmark.yaml（35 个基准数据集）",
    )
    parser.add_argument(
        "--benchmark-root", default=str(DEFAULT_BENCHMARK_ROOT),
        help="DATA/Benchmark 目录；默认取仓库内的 DATA/Benchmark",
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT),
        help="输出 YAML；默认 Config/datasets_benchmark.yaml",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="只校验现有文件是否与重新生成的内容一致，不写盘",
    )
    parser.add_argument(
        "--print", dest="print_only", action="store_true",
        help="把生成内容打印到标准输出，不写盘",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    benchmark_root = Path(args.benchmark_root).expanduser().resolve()
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()

    catalog = build_catalog(benchmark_root)
    text = render_catalog(catalog, benchmark_root=benchmark_root, output=output_path)
    counts = _counts(catalog)

    if args.print_only:
        print(text, end="")
        return 0

    if args.check:
        if not output_path.is_file():
            print(f"[MISSING] {output_path}", file=sys.stderr)
            return 1
        actual = output_path.read_text(encoding="utf-8")
        if actual == text:
            print(f"[OK] {output_path}（{len(catalog)} 个数据集）")
            return 0
        print(f"[DIFF] {output_path}: {_diff_summary(text, actual)}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(
        f"已写入 {output_path}：{len(catalog)} 个数据集"
        f"（分类 {counts.get('classification', 0)}，回归 {counts.get('regression', 0)}）"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
