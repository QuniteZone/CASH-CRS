#!/usr/bin/env python
"""基准对比实验的公共工具：数据集审计、运行编排、结果定位。

本模块被同目录下的三个入口复用：

- ``run_cash_crs_configs.py``：对比 CASH-CRS 的不同检索参数；
- ``run_method_comparison.py``：一键运行多方法、多数据集基线对比；
- ``aggregate_results.py``：汇总 CSV、统计检验与图表。

设计原则
--------
1. **不改动方法实现**：每次运行都是独立的 ``Methods/<Method>/run.py``
   子进程，通过统一 CLI 传参，避免进程内全局状态（随机种子、模型缓存、
   LLM 模块级变量）互相污染。
2. **结果目录一次写入、不覆盖**：失败重跑会新建 ``attempt_N``；``--force``
   也只是新建 attempt，旧结果始终保留。
3. **凭据只读取、不落盘**：API key 只从环境变量读取；``command.json``
   只记录我们主动设置的线程/随机种子变量，不转储整个环境。
4. **断点续跑**：``done.json`` 记录状态；只有“进程成功且存在 final 结果”
   才视为完成，resume 时跳过。
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ── 路径与共享内核 ────────────────────────────────────────────────────────
# 本文件位于 experiences/4.Baseline_Comparison_Results/，上两级为项目根目录。
EXPERIENCE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIENCE_ROOT.parents[1]
SHARED_DIR = PROJECT_ROOT / "Methods" / "_shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

from baselines.core.config import (  # noqa: E402
    canonical_method_name,
    first_env,
    llm_env_names,
    load_config_file,
    load_dataset_catalog,
    load_method_config,
)

DEFAULT_CATALOG_PATH = PROJECT_ROOT / "Config" / "datasets_benchmark.yaml"
DEFAULT_RUNS_DIR = EXPERIENCE_ROOT / "runs"
DEFAULT_RESULTS_DIR = EXPERIENCE_ROOT / "results"
DEFAULT_TIMEOUT_SECONDS = 7200

# 方法注册表：canonical name → 入口脚本、类别、支持的任务类型。
# 注意 canonical_method_name 会把 LLM-CASH 统一成 LLMCASH。
METHOD_REGISTRY: Dict[str, Dict[str, Any]] = {
    "RS": {
        "display": "RS",
        "run_py": PROJECT_ROOT / "Methods" / "RS" / "run.py",
        "kind": "local",
        "task_types": {"classification", "regression"},
    },
    "BO": {
        "display": "BO",
        "run_py": PROJECT_ROOT / "Methods" / "BO" / "run.py",
        "kind": "local",
        "task_types": {"classification", "regression"},
    },
    "HB": {
        "display": "HB",
        "run_py": PROJECT_ROOT / "Methods" / "HB" / "run.py",
        "kind": "local",
        "task_types": {"classification", "regression"},
    },
    "AC": {
        "display": "AC",
        "run_py": PROJECT_ROOT / "Methods" / "AC" / "run.py",
        "kind": "local",
        "task_types": {"classification"},  # AC 实现只支持分类
    },
    "AMG": {
        "display": "AMG",
        "run_py": PROJECT_ROOT / "Methods" / "AMG" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    "LLMCASH": {
        "display": "LLM-CASH",
        "run_py": PROJECT_ROOT / "Methods" / "LLM-CASH" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    "CASH-CRS": {
        "display": "CASH-CRS",
        "run_py": PROJECT_ROOT / "Methods" / "CASH-CRS" / "run.py",
        "kind": "knowledge",
        "task_types": {"classification", "regression"},
    },
    # 方案 B：第一阶段与 CASH-CRS 相同，第二阶段用规则表 + 账本 + LLM 选择。
    # kind 记为 llm：每轮一次 API 调用，必须与其它 LLM 方法一样显式确认费用。
    "KT-CASH": {
        "display": "KT-CASH",
        "run_py": PROJECT_ROOT / "Methods" / "KT-CASH" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    # 方案 A：第一阶段与 CASH-CRS 相同，第二阶段用地形块（节点/邻域边/
    # 参数依赖/族先验）+ LLM 生成完整候选，确定性代码实例化与校验。
    "KTG-CASH": {
        "display": "KTG-CASH",
        "run_py": PROJECT_ROOT / "Methods" / "KTG-CASH" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    # QGen-CASH：第一阶段与 CASH-CRS 相同（WARM 15 条），第二阶段没有
    # 知识地形层，全部预算交给槽位化的 LLM 自由生成。
    "QG-CASH": {
        "display": "QG-CASH",
        "run_py": PROJECT_ROOT / "Methods" / "QG-CASH" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    # QG-CASH v2：V5-C + 选择去偏 / 队列补位 / 族覆盖 / 精修锚点。
    # 默认配置与 V5-C 等价，只有显式打开 second_stage 的 v2 开关才改变行为。
    "QG-CASH-V2": {
        "display": "QG-CASH-v2",
        "run_py": PROJECT_ROOT / "Methods" / "QG-CASH-V2" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    # KAMG-CASH v6：前 50 条 CASH-CRS 队列按序评估 + 10 轮 × 5 条 LLM 生成。
    # 与 QG-CASH-V2 共用 CASH-CRS 检索 profile 与 LLM API（deepseek-flash）。
    "KAMG-CASH": {
        "display": "KAMG-CASH",
        "run_py": PROJECT_ROOT / "Methods" / "KAMG-CASH" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    # KAMG-CASH V8：V7 + 状态化知识注入（规则按任务/竞争族/区间筛选，
    # 地形 best-coverable 锚点、竞争力分槽、相似度×数据集数加权）。
    "KAMG-CASH-V8": {
        "display": "KAMG-CASH-v8",
        "run_py": PROJECT_ROOT / "Methods" / "KAMG-CASH-V8" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    # CASH-CRS-KAMG-v9：第一阶段 CASH-CRS 队列 + 第二阶段 KAMG-CASH V8。
    # 数值行为与 V8 相同；单独入口，便于论文中把它作为合并方法。
    "CASH-CRS-KAMG-V9": {
        "display": "CASH-CRS-KAMG-v9",
        "run_py": PROJECT_ROOT / "Methods" / "CASH-CRS-KAMG-v9" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    # LB-MCTS：树结构 + 每算法 GP + LLM 提案/反思（NeurIPS 2026）。
    # 无 key 时会自动退化为纯 BO/随机，但仍按 LLM 方法计费口径需要显式确认。
    "CASH-CRS-KAMG-V10": {
        "display": "CASH-CRS-KAMG-v10",
        "run_py": PROJECT_ROOT / "Methods" / "CASH-CRS-KAMG-v10" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    "CASH-CRS-KAMG-V11": {
        "display": "CASH-CRS-KAMG-v11",
        "run_py": PROJECT_ROOT / "Methods" / "CASH-CRS-KAMG-v11" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    "KRG-CASH": {
        "display": "KRG-CASH",
        "run_py": PROJECT_ROOT / "Methods" / "KRG-CASH" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
    "LB-MCTS": {
        "display": "LB-MCTS",
        "run_py": PROJECT_ROOT / "Methods" / "LB-MCTS" / "run.py",
        "kind": "llm",
        "task_types": {"classification", "regression"},
    },
}

_PRINT_LOCK = threading.Lock()


# ══════════════════════════════════════════════════════════════════════════
#  通用小工具
# ══════════════════════════════════════════════════════════════════════════

def now_iso() -> str:
    """本地时区的 ISO 时间戳，便于人工阅读实验目录。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_component(value: str) -> str:
    """把方法名/数据集名变成安全的单层目录名。

    只保留字母、数字、点、下划线和连字符；其他字符替换为 ``_``。
    数据集标签中的点（如 ``meta_stream_intervals.arff_279``）需要保留。
    """
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = text.strip("._") or "unnamed"
    return text


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """原子写 JSON：先写临时文件再替换，避免中断留下半个 done.json。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(temp, path)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def parse_csv_list(value: Optional[str]) -> List[str]:
    """解析 ``a,b,c`` 或分号分隔的列表，去空、去重并保持顺序。"""
    if value is None:
        return []
    rows = re.split(r"[,;]", str(value))
    seen = set()
    result = []
    for row in rows:
        item = row.strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def format_yaml_scalar(value: Any) -> str:
    """把 Python 值格式化成 ``--set`` 可解析的 YAML 标量。

    例如 ``True -> "true"``、``None -> "null"``、``0.1 -> "0.1"``。

    注意：
    - ``width`` 必须足够大，否则 PyYAML 会把长路径折成多行；
    - ``allow_unicode=True`` 避免中文路径被转义成 ``\\uXXXX`` 并与换行混淆；
    - safe_dump 对标量会附加 ``"\\n...\\n"`` 文档结束标记，需要去掉。
    """
    import yaml

    text = yaml.safe_dump(
        value, default_flow_style=True, allow_unicode=True, width=10**9,
    ).strip()
    if text.endswith("\n..."):
        text = text[:-4].strip()
    return text


# ══════════════════════════════════════════════════════════════════════════
#  数据集目录与预检
# ══════════════════════════════════════════════════════════════════════════

def load_catalog(path: str | os.PathLike | None = None) -> Dict[str, Dict[str, Any]]:
    """加载数据集目录；默认使用基准目录 ``Config/datasets_benchmark.yaml``。"""
    catalog_path = Path(path).expanduser() if path else DEFAULT_CATALOG_PATH
    if not catalog_path.is_absolute():
        catalog_path = (PROJECT_ROOT / catalog_path).resolve()
    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"找不到数据集目录: {catalog_path}\n"
            "请先运行 experiences/4.Baseline_Comparison_Results/"
            "build_benchmark_catalog.py 生成 Config/datasets_benchmark.yaml"
        )
    return load_dataset_catalog(catalog_path)


def select_datasets(
    catalog: Mapping[str, Mapping[str, Any]],
    requested: Optional[Sequence[str]],
) -> List[str]:
    """确定要运行的数据集；未指定时按目录顺序返回全部。"""
    if not requested:
        return list(catalog)
    missing = [name for name in requested if name not in catalog]
    if missing:
        available = ", ".join(sorted(catalog))
        raise KeyError(f"数据集目录中不存在: {missing}；可用: {available}")
    return list(dict.fromkeys(str(name) for name in requested))


def _csv_header(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV 为空: {path}") from exc


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def audit_kb_overlap(
    dataset_names: Iterable[str],
    kb_index_path: str | os.PathLike | None = None,
) -> Dict[str, Any]:
    """检查目标数据集是否出现在知识库索引中（cold-start 审计）。

    只加载本地可信的 ``kb_index.pkl``。pickle 反序列化可以执行任意代码，
    因此这里不会接受网络下载或来源不明的索引文件。
    """
    import pickle

    index_path = Path(kb_index_path or (PROJECT_ROOT / "DATA" / "Storage" / "kb_index.pkl"))
    if not index_path.is_file():
        return {"index_path": str(index_path), "available": False, "exact": [], "series": []}

    with index_path.open("rb") as stream:
        payload = pickle.load(stream)
    # 兼容旧格式：dict 或 (dataset_meta, config_map, algorithms, n_records)。
    if isinstance(payload, tuple) and payload:
        dataset_meta = payload[0]
    elif isinstance(payload, Mapping):
        dataset_meta = payload
    else:
        return {"index_path": str(index_path), "available": False,
                "error": f"未知索引结构: {type(payload).__name__}"}

    kb_names = {str(name) for name in dataset_meta}

    def series(name: str) -> str:
        match = re.match(r"^(.*)_(\d+)$", name)
        return match.group(1) if match else name

    kb_series = {series(name) for name in kb_names}
    names = list(dataset_names)
    exact = sorted(set(names) & kb_names)
    same_series = sorted(
        f"{name} ~ {hit}"
        for name in names
        for hit in kb_names
        if series(name) == series(hit) and name != hit
    )
    return {
        "index_path": str(index_path),
        "available": True,
        "kb_datasets": len(kb_names),
        "exact": exact,
        "series": same_series,
    }


def audit_source_overlap(
    catalog: Mapping[str, Mapping[str, Any]],
    dataset_names: Iterable[str],
    source_dir: str | os.PathLike | None = None,
) -> List[Dict[str, Any]]:
    """检查 ``DATA/SourceDatasets`` 中是否存在同名且内容相同的数据文件。

    只在文件名匹配时才计算哈希，避免扫描 22 GB 源数据目录。
    内容相同意味着该基准数据集可能已经参与过知识库构建，需要在论文中
    明确说明冷启动/泄漏边界。
    """
    source_root = Path(source_dir or (PROJECT_ROOT / "DATA" / "SourceDatasets"))
    if not source_root.is_dir():
        return []

    rows: List[Dict[str, Any]] = []
    for name in dataset_names:
        entry = catalog[name]
        benchmark_path = Path(entry["path"])
        candidates = []
        for stem in (name, entry.get("openml_name")):
            if stem:
                candidate = source_root / f"{stem}.csv"
                if candidate.is_file() and candidate not in candidates:
                    candidates.append(candidate)
        for candidate in candidates:
            same_size = candidate.stat().st_size == benchmark_path.stat().st_size
            identical = same_size and _sha256(candidate) == _sha256(benchmark_path)
            rows.append({
                "dataset": name,
                "benchmark_file": str(benchmark_path.relative_to(PROJECT_ROOT)),
                "source_file": str(candidate.relative_to(PROJECT_ROOT)),
                "same_size": same_size,
                "identical": identical,
            })
    return rows


def audit_llm_keys(methods: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """检查 LLM 方法的 API key 是否就绪；只返回变量名，不返回值。"""
    report: Dict[str, Dict[str, Any]] = {}
    for method in methods:
        method_name = canonical_method_name(method)
        if METHOD_REGISTRY.get(method_name, {}).get("kind") != "llm":
            continue
        config, _ = load_method_config(method_name)
        candidates = llm_env_names(config, method_name)
        _, source = first_env(candidates)
        report[METHOD_REGISTRY[method_name]["display"]] = {
            "ok": bool(source),
            "key_source": source,          # 环境变量名，不含密钥值
            "candidates": candidates,
        }
    return report


def preflight(
    catalog: Mapping[str, Mapping[str, Any]],
    dataset_names: Sequence[str],
    methods: Sequence[str],
    *,
    check_kb: bool = False,
    check_source: bool = False,
    kb_index_path: str | os.PathLike | None = None,
    source_dir: str | os.PathLike | None = None,
) -> Dict[str, Any]:
    """运行前的轻量审计：文件、目标列、任务类型、重复行与 API key。

    返回结构化报告；``errors`` 非空时调用方应终止，``warnings`` 只提示。
    数据质量警告不会阻止运行——主结果保持基准数据原样，去重等敏感性
    分析由 aggregate_results.py 单独报告。
    """
    errors: List[str] = []
    warnings: List[str] = []
    dataset_report: Dict[str, Dict[str, Any]] = {}

    for name in dataset_names:
        entry = catalog.get(name)
        if entry is None:
            errors.append(f"数据集 {name!r} 不在目录中")
            continue
        path = Path(entry["path"])
        if not path.is_file():
            errors.append(f"{name}: 数据文件不存在 {path}")
            continue

        header = _csv_header(path)
        target = entry.get("target")
        if not target:
            errors.append(f"{name}: 目录未配置 target")
        elif str(target) not in header:
            errors.append(f"{name}: 目标列 {target!r} 不在 CSV 表头中")

        drop_columns = list(entry.get("drop_columns") or [])
        missing_drop = [column for column in drop_columns if column not in header]
        if missing_drop:
            errors.append(f"{name}: drop_columns 不在 CSV 表头中: {missing_drop}")

        task_type = str(entry.get("task_type") or "auto").lower()
        if task_type not in {"classification", "regression"}:
            errors.append(f"{name}: 不支持的任务类型 {task_type!r}")

        duplicates = int(entry.get("n_duplicate_rows") or 0)
        missing_cells = int(entry.get("n_missing_cells") or 0)
        if duplicates:
            warnings.append(
                f"{name}: 含 {duplicates} 行完全重复；主结果保持原样，"
                "汇总脚本会单独做去重敏感性分析"
            )
        if missing_cells:
            warnings.append(f"{name}: 含 {missing_cells} 个缺失单元格")

        dataset_report[name] = {
            "path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
            "task_type": task_type,
            "target": target,
            "drop_columns": drop_columns,
            "n_rows": entry.get("n_rows"),
            "n_features": entry.get("n_features"),
            "n_duplicate_rows": duplicates,
            "n_missing_cells": missing_cells,
        }

    # 方法任务类型兼容性：AC 只支持分类。
    for method in methods:
        method_name = canonical_method_name(method)
        spec = METHOD_REGISTRY.get(method_name)
        if spec is None:
            errors.append(f"未知方法 {method!r}；支持: {', '.join(METHOD_REGISTRY)}")
            continue
        if not spec["run_py"].is_file():
            errors.append(f"{method_name}: 入口脚本不存在 {spec['run_py']}")
        supported = spec["task_types"]
        for name in dataset_names:
            entry = catalog.get(name) or {}
            task_type = str(entry.get("task_type") or "auto").lower()
            if task_type not in supported:
                errors.append(
                    f"{method_name} 不支持 {name} 的任务类型 {task_type!r}"
                    f"（仅支持 {sorted(supported)}）"
                )

    llm_report = audit_llm_keys(methods)
    for display, row in llm_report.items():
        if not row["ok"]:
            errors.append(
                f"{display}: 未检测到 API key；请设置以下任一环境变量: "
                f"{', '.join(row['candidates'])}"
            )

    kb_report = audit_kb_overlap(dataset_names, kb_index_path) if check_kb else None
    if kb_report and kb_report.get("available"):
        if kb_report["exact"]:
            warnings.append(
                "以下目标数据集与知识库同名（CASH-CRS leave_one_out 会排除）: "
                f"{kb_report['exact']}"
            )
        if kb_report["series"]:
            warnings.append(f"以下目标数据集与知识库同系列: {kb_report['series'][:20]}")

    source_report = audit_source_overlap(catalog, dataset_names, source_dir) if check_source else None
    if source_report:
        identical = [row for row in source_report if row["identical"]]
        if identical:
            warnings.append(
                f"{len(identical)} 个基准数据集与 DATA/SourceDatasets 同名文件内容完全一致: "
                + ", ".join(row["dataset"] for row in identical)
            )

    return {
        "datasets": dataset_report,
        "llm": llm_report,
        "kb_overlap": kb_report,
        "source_overlap": source_report,
        "errors": errors,
        "warnings": warnings,
    }


def print_preflight(report: Mapping[str, Any]) -> None:
    """把预检报告打印成人可读的摘要。"""
    datasets = report.get("datasets") or {}
    counts: Dict[str, int] = {}
    for row in datasets.values():
        counts[row["task_type"]] = counts.get(row["task_type"], 0) + 1
    print(
        f"数据集预检: {len(datasets)} 个"
        + (f"（分类 {counts.get('classification', 0)}，"
           f"回归 {counts.get('regression', 0)}）" if counts else "")
    )
    for display, row in (report.get("llm") or {}).items():
        state = f"已设置 ({row['key_source']})" if row["ok"] else "缺失"
        print(f"  LLM key {display}: {state}")
    for message in report.get("warnings") or []:
        print(f"  [WARN] {message}")
    for message in report.get("errors") or []:
        print(f"  [ERROR] {message}")


def ensure_preflight(report: Mapping[str, Any]) -> None:
    errors = list(report.get("errors") or [])
    if errors:
        raise RuntimeError(
            "预检失败:\n" + "\n".join(f"  - {message}" for message in errors)
        )


# ══════════════════════════════════════════════════════════════════════════
#  运行规格与命令构造
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class RunSpec:
    """一次独立子进程运行所需的全部信息。"""

    experiment: str
    method: str                       # canonical method name
    dataset: str
    seed: int = 42
    max_iterations: int = 50
    label: str = ""                   # 方法内部变体名，例如 CASH-CRS 配置名
    profile: Optional[str] = None     # 仅 CASH-CRS
    overrides: List[str] = field(default_factory=list)
    timeout: int = DEFAULT_TIMEOUT_SECONDS
    tags: Dict[str, Any] = field(default_factory=dict)

    @property
    def method_name(self) -> str:
        return canonical_method_name(self.method)

    @property
    def method_label(self) -> str:
        return self.label or self.method_name

    @property
    def display_method(self) -> str:
        display = METHOD_REGISTRY.get(self.method_name, {}).get(
            "display", self.method_name,
        )
        return f"{display}/{self.label}" if self.label else display

    def run_dir(self, runs_dir: Path) -> Path:
        """``runs/<experiment>/<method>/[<label>/]<dataset>/seed_<seed>``。"""
        base = (
            runs_dir
            / safe_component(self.experiment)
            / safe_component(self.method_name)
        )
        if self.label:
            base = base / safe_component(self.label)
        return base / safe_component(self.dataset) / f"seed_{int(self.seed)}"


@dataclass
class RunResult:
    """子进程运行结果（也用于 manifest 与 aggregate）。"""

    run_id: str
    experiment: str
    method: str
    method_label: str
    dataset: str
    seed: int
    max_iterations: int
    status: str                       # success / failed / timeout / no_final / error / skipped
    run_dir: str = ""
    attempt: int = 0
    returncode: Optional[int] = None
    elapsed_seconds: float = 0.0
    final_file: str = ""
    recommendation_file: str = ""
    started_at: str = ""
    finished_at: str = ""
    error: str = ""
    tags: Dict[str, Any] = field(default_factory=dict)
    argv: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "method": self.method,
            "method_label": self.method_label,
            "dataset": self.dataset,
            "seed": self.seed,
            "max_iterations": self.max_iterations,
            "status": self.status,
            "run_dir": self.run_dir,
            "attempt": self.attempt,
            "returncode": self.returncode,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "final_file": self.final_file,
            "recommendation_file": self.recommendation_file,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "tags": self.tags,
            "argv": self.argv,
        }


def _redact_value(key: str, value: str) -> str:
    lowered = key.lower()
    if any(token in lowered for token in ("api_key", "apikey", "token", "secret", "password")):
        return "***"
    return value


def redact_argv(argv: Sequence[str]) -> List[str]:
    """把 ``--set llm.api_key=...`` 一类的值替换为 ``***``。

    正常流程不会把密钥写进命令行；这里是防御性处理，保证即使调用方
    误传，``command.json`` 与 manifest 也不会泄漏。
    """
    result: List[str] = []
    for item in argv:
        text = str(item)
        if "=" in text and not text.startswith("-"):
            key, value = text.split("=", 1)
            result.append(f"{key}={_redact_value(key, value)}")
        else:
            result.append(text)
    return result


def build_argv(
    spec: RunSpec,
    *,
    attempt_dir: Path,
    catalog_path: Path,
) -> List[str]:
    """构造 ``python -u Methods/<Method>/run.py ...`` 命令。

    所有运行期产物都落在本次 attempt 目录中：

    - ``result/``：trial 历史、final 结果、recommendation 审计文件；
    - ``logs/``：方法日志；
    - HB 的 SMAC 输出、LLM-CASH 的 prompt 也分别隔离。
    """
    method_name = spec.method_name
    registry = METHOD_REGISTRY.get(method_name)
    if registry is None:
        raise KeyError(f"未知方法 {method_name!r}")
    run_py = Path(registry["run_py"])
    if not run_py.is_file():
        raise FileNotFoundError(f"{method_name}: 入口脚本不存在 {run_py}")

    result_dir = attempt_dir / "result"
    log_dir = attempt_dir / "logs"
    argv = [
        sys.executable, "-u", str(run_py),
        "--dataset", spec.dataset,
        "--dataset-catalog", str(catalog_path),
        "--seed", str(int(spec.seed)),
        "--max-iterations", str(int(spec.max_iterations)),
        "--output-dir", str(result_dir),
        # 统一 CLI 的 paths.* 以项目根目录为基准；这里传绝对路径。
        "--set", f"paths.logs_dir={log_dir}",
    ]

    if method_name == "HB":
        argv.extend(["--set", f"paths.smac_dir={attempt_dir / 'smac3'}"])
    if method_name == "LLMCASH":
        argv.extend(["--set", f"paths.prompts_dir={attempt_dir / 'prompts'}"])
    # QG-CASH-V2 与 QG-CASH 共用同一套 profile 与提示词目录；v2 的 run.py
    # 同样需要 --profile，否则只会读到 YAML 里的默认值，且提示词会落到共享
    # 目录，无法按 attempt 审计（2026-11-09 阶段 2 消融前补上）。
    if method_name in {"CASH-CRS", "KT-CASH", "KTG-CASH", "QG-CASH",
                       "QG-CASH-V2", "KAMG-CASH", "KAMG-CASH-V8",
                       "CASH-CRS-KAMG-V9", "CASH-CRS-KAMG-V10", "CASH-CRS-KAMG-V11",
                       "KRG-CASH"}:
        argv.extend(["--profile", spec.profile or "default"])
    if method_name in {"KT-CASH", "KTG-CASH", "QG-CASH", "QG-CASH-V2",
                       "KAMG-CASH", "KAMG-CASH-V8", "CASH-CRS-KAMG-V9",
                       "CASH-CRS-KAMG-V10", "CASH-CRS-KAMG-V11", "KRG-CASH"}:
        # 每个 attempt 独立保存提示词，便于事后审计 LLM 输入。
        argv.extend(["--set", f"paths.prompts_dir={attempt_dir / 'prompts'}"])

    for assignment in spec.overrides:
        argv.extend(["--set", str(assignment)])
    return argv


def _environment(seed: int) -> Dict[str, str]:
    """构造子进程环境：固定 BLAS/OMP 线程数与哈希种子，保证对比公平、可复现。

    模型级的并行不在这里控制：``n_jobs`` / GBDT 线程参数由
    ``baselines.core.models.get_model_threads`` 依据 ``runtime.model_threads``
    统一注入，六种方法共用同一预算。
    """
    env = os.environ.copy()
    # XGBoost 3.2.0 是 CUDA 构建版：把 CUDA_VISIBLE_DEVICES 设为空字符串会让
    # 它的 fit() 直接报 cudaErrorNoDevice（device="cpu" / tree_method="hist"
    # 都无法阻止），所有 xgboost trial 都会 CRASH。正确做法是保持该变量
    # **未设置**，并由 models.build_model_from_config 强制 device="cpu"。
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "BLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        # 论文标准环境必须隔离 ~/.local/lib/python3.10/site-packages；
        # 否则用户级 sklearn/ConfigSpace 会覆盖 venv，导致同一命令在不同
        # shell 下跑出不同结果。
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": str(int(seed)),
    })
    return env


def _pinned_environment(seed: int) -> Dict[str, str]:
    """只返回我们主动设置的变量，供 command.json 记录（不转储完整环境）。

    ``CUDA_VISIBLE_DEVICES`` 故意不写入：XGBoost 3.2.0 在空字符串下会
    cudaErrorNoDevice，正确状态是“未设置”；模型层另行强制 device="cpu"。
    """
    return {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "BLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": str(int(seed)),
    }


def _attempt_dirs(run_root: Path) -> List[Path]:
    if not run_root.is_dir():
        return []
    rows = []
    for path in run_root.iterdir():
        match = re.match(r"^attempt_(\d+)$", path.name)
        if match and path.is_dir():
            rows.append((int(match.group(1)), path))
    return [path for _, path in sorted(rows)]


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


def _is_successful(attempt_dir: Path) -> bool:
    done_path = attempt_dir / "done.json"
    if not done_path.is_file():
        return False
    try:
        done = read_json(done_path)
    except (OSError, json.JSONDecodeError):
        return False
    return done.get("status") == "success" and bool(done.get("final_file"))


def _kill_process_group(proc: subprocess.Popen, grace_seconds: int = 30) -> None:
    """先 SIGTERM，宽限后再 SIGKILL；子进程以独立进程组启动。"""
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        return


def _relative_to_project(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def execute_run(
    spec: RunSpec,
    *,
    runs_dir: Path,
    catalog_path: Path,
    force: bool = False,
    dry_run: bool = False,
) -> RunResult:
    """执行一次运行；成功、失败、超时都写 ``done.json``。"""
    run_root = spec.run_dir(runs_dir)
    attempts = _attempt_dirs(run_root)

    if not force:
        for attempt_dir in attempts:
            if _is_successful(attempt_dir):
                done = read_json(attempt_dir / "done.json")
                return RunResult(
                    run_id=done.get("run_id", ""),
                    experiment=spec.experiment,
                    method=spec.method_name,
                    method_label=spec.method_label,
                    dataset=spec.dataset,
                    seed=int(spec.seed),
                    max_iterations=int(spec.max_iterations),
                    status="skipped",
                    run_dir=_relative_to_project(attempt_dir),
                    attempt=int(done.get("attempt") or 0),
                    returncode=done.get("returncode"),
                    elapsed_seconds=float(done.get("elapsed_seconds") or 0.0),
                    final_file=done.get("final_file", ""),
                    recommendation_file=done.get("recommendation_file", ""),
                    started_at=done.get("started_at", ""),
                    finished_at=done.get("finished_at", ""),
                    tags=dict(spec.tags),
                    argv=list(done.get("argv") or []),
                )

    next_index = (max((int(path.name.split("_")[1]) for path in attempts), default=0) + 1)
    attempt_dir = run_root / f"attempt_{next_index}"
    spec_for_run = spec

    # dry-run 只打印命令，不创建目录，避免污染 runs/。
    argv = build_argv(spec_for_run, attempt_dir=attempt_dir, catalog_path=catalog_path)
    redacted_argv = redact_argv(argv)
    run_id = (
        f"{safe_component(spec.experiment)}/{safe_component(spec.method_name)}"
        f"{'/' + safe_component(spec.label) if spec.label else ''}"
        f"/{safe_component(spec.dataset)}/seed_{int(spec.seed)}/attempt_{next_index}"
    )

    if dry_run:
        with _PRINT_LOCK:
            print(f"[DRY-RUN] {spec.display_method} | {spec.dataset} | seed={spec.seed}")
            print(f"  cd {PROJECT_ROOT}")
            print(f"  {shlex.join(redacted_argv)}")
            print(f"  -> {attempt_dir}")
        return RunResult(
            run_id=run_id,
            experiment=spec.experiment,
            method=spec.method_name,
            method_label=spec.method_label,
            dataset=spec.dataset,
            seed=int(spec.seed),
            max_iterations=int(spec.max_iterations),
            status="dry_run",
            run_dir=_relative_to_project(attempt_dir),
            attempt=next_index,
            tags=dict(spec.tags),
            argv=redacted_argv,
        )

    attempt_dir.mkdir(parents=True, exist_ok=True)
    result_dir = attempt_dir / "result"
    log_dir = attempt_dir / "logs"
    result_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    pinned_env = _pinned_environment(spec.seed)
    pinned_env["CASH_RUN_ID"] = run_id
    write_json(attempt_dir / "command.json", {
        "run_id": run_id,
        "method": spec.method_name,
        "display_method": spec.display_method,
        "dataset": spec.dataset,
        "seed": int(spec.seed),
        "max_iterations": int(spec.max_iterations),
        "profile": spec.profile,
        "overrides": list(spec.overrides),
        "tags": dict(spec.tags),
        "cwd": str(PROJECT_ROOT),
        "argv": redacted_argv,
        "environment": pinned_env,
        "timeout_seconds": int(spec.timeout),
        "created_at": now_iso(),
    })

    started = time.time()
    started_at = now_iso()
    status = "failed"
    error = ""
    returncode: Optional[int] = None

    with (attempt_dir / "stdout.log").open("w", encoding="utf-8") as stdout, \
            (attempt_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
        try:
            proc_env = _environment(spec.seed)
            proc_env["CASH_RUN_ID"] = run_id
            # AMG / LB-MCTS 自己不保存 prompt；在通用 LLM 客户端里做
            # best-effort 快照，目录仍按 attempt 隔离。
            if spec.method_name in {"AMG", "LB-MCTS"}:
                proc_env["CASH_LLM_PROMPT_DIR"] = str(attempt_dir / "prompts")
            proc = subprocess.Popen(
                argv,
                cwd=str(PROJECT_ROOT),
                env=proc_env,
                stdout=stdout,
                stderr=stderr,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            proc = None

        if proc is not None:
            try:
                returncode = proc.wait(timeout=int(spec.timeout))
            except subprocess.TimeoutExpired:
                status = "timeout"
                error = f"超过 {format_seconds(spec.timeout)} 未完成，已终止进程组"
                _kill_process_group(proc)
                returncode = proc.poll()
            except KeyboardInterrupt:
                _kill_process_group(proc)
                raise

    elapsed = time.time() - started
    final = _final_file(result_dir)
    recommendation = _recommendation_file(result_dir)

    # 启动失败（OSError）已经记成 error，不要被下面的返回码判断覆盖。
    if status not in {"timeout", "error"}:
        if returncode == 0 and final is not None:
            status = "success"
        elif returncode == 0:
            status = "no_final"
            error = "进程正常退出，但没有生成 *.final.csv.gz（可能所有 trial 都失败）"
        else:
            status = "failed"
            error = error or f"进程返回码 {returncode}；详见 stderr.log"

    result = RunResult(
        run_id=run_id,
        experiment=spec.experiment,
        method=spec.method_name,
        method_label=spec.method_label,
        dataset=spec.dataset,
        seed=int(spec.seed),
        max_iterations=int(spec.max_iterations),
        status=status,
        run_dir=_relative_to_project(attempt_dir),
        attempt=next_index,
        returncode=returncode,
        elapsed_seconds=elapsed,
        final_file=_relative_to_project(final),
        recommendation_file=_relative_to_project(recommendation),
        started_at=started_at,
        finished_at=now_iso(),
        error=error,
        tags=dict(spec.tags),
        argv=redacted_argv,
    )
    write_json(attempt_dir / "done.json", result.to_dict())

    with _PRINT_LOCK:
        print(
            f"[{status.upper()}] {spec.display_method} | {spec.dataset} | "
            f"seed={spec.seed} | {format_seconds(elapsed)} | {result.run_dir}"
        )
    return result


def execute_runs(
    specs: Sequence[RunSpec],
    *,
    runs_dir: Path,
    catalog_path: Path,
    workers: int = 1,
    force: bool = False,
    dry_run: bool = False,
    manifest_path: Optional[Path] = None,
) -> List[RunResult]:
    """按 ``workers`` 并发执行；返回顺序与输入 specs 一致。

    并发模型是“多个子进程 + 线程等待”，因此不会受 Python GIL 影响；
    LLM 方法通常受服务端限流影响，调用方可以单独把 workers 设为 1。
    """
    if workers < 1:
        raise ValueError(f"workers 必须 >= 1，得到 {workers}")

    results: List[Optional[RunResult]] = [None] * len(specs)
    if not specs:
        return []

    if dry_run:
        for index, spec in enumerate(specs):
            results[index] = execute_run(
                spec, runs_dir=runs_dir, catalog_path=catalog_path, dry_run=True,
            )
        return [row for row in results if row is not None]

    def _task(index: int, spec: RunSpec) -> Tuple[int, RunResult]:
        return index, execute_run(
            spec, runs_dir=runs_dir, catalog_path=catalog_path, force=force,
        )

    if workers == 1:
        for index, spec in enumerate(specs):
            _, result = _task(index, spec)
            results[index] = result
            _append_manifest(manifest_path, result)
        return [row for row in results if row is not None]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_task, index, spec): index
            for index, spec in enumerate(specs)
        }
        for future in as_completed(futures):
            index, result = future.result()
            results[index] = result
            _append_manifest(manifest_path, result)

    return [row for row in results if row is not None]


def _append_manifest(path: Optional[Path], result: RunResult) -> None:
    """追加一条 manifest 记录；aggregate 会按 run_id 取最新一条。"""
    if path is None:
        return
    with _PRINT_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")


# ══════════════════════════════════════════════════════════════════════════
#  结果读取
# ══════════════════════════════════════════════════════════════════════════

def read_final_row(result_dir: str | os.PathLike) -> Optional[Dict[str, Any]]:
    """读取 ``*.final.csv.gz`` 的单行测试结果；没有则返回 None。"""
    final = _final_file(Path(result_dir))
    if final is None:
        return None
    with gzip.open(final, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows[-1] if rows else None


def read_recommendation(result_dir: str | os.PathLike) -> Optional[Dict[str, Any]]:
    """读取 CASH-CRS 的 ``*.recommendation.json``；其他方法返回 None。"""
    path = _recommendation_file(Path(result_dir))
    if path is None:
        return None
    return read_json(path)


def summarize_statuses(results: Sequence[RunResult]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for result in results:
        summary[result.status] = summary.get(result.status, 0) + 1
    return summary
