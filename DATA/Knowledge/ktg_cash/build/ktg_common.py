"""KTG-CASH 离线地形层公共工具。

本模块负责**把知识库记录变成地形块可以消费的规范化记录**：

1. 解析 ``cash_kb.db`` 的 ``kv_store``（复用 KT-CASH 的 ``_extract_params``，
   保证参数名映射只有一份）；
2. 把参数值落到 ``intervals.yaml`` 的区间键（复用 ``kt_common.bucket_key``）；
3. 推断每个源数据集的任务类型（知识库记录本身不带 task_type）；
4. 选活跃参数、编码控制变量、提供 SQLite schema。

不训练模型、不调用 LLM。所有统计在 ``build_blocks.py``。

目录层级：本文件位于 ``DATA/Knowledge/ktg_cash/build/``，
``parents[4]`` 才是项目根目录。
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

ROOT = Path(__file__).resolve().parents[4]
SHARED = ROOT / "Methods" / "_shared"
KT_BUILD = ROOT / "DATA" / "Knowledge" / "kt_cash" / "build"
for entry in (str(SHARED), str(KT_BUILD)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import kt_common  # noqa: E402  (KT-CASH 的区间/分桶纯函数)

KB_PATH = ROOT / "DATA" / "Storage" / "cash_kb.db"
KT_INTERVALS = ROOT / "DATA" / "Knowledge" / "kt_cash" / "intervals.yaml"
OUT_DIR = ROOT / "DATA" / "Knowledge" / "ktg_cash"
INTERVALS_PATH = OUT_DIR / "intervals.yaml"
FAMILIES_PATH = OUT_DIR / "families.yaml"
V1_DIR = OUT_DIR / "v1"
INTERMEDIATE_DIR = OUT_DIR / "intermediate"
BENCHMARK_CATALOG = ROOT / "Config" / "datasets_benchmark_v2.yaml"
NORM_STATS = ROOT / "DATA" / "raw_sources" / "data" / "Normalization_Stats_iqr.json"

# 指标 → 任务类型。知识库记录没有 task_type 字段，只能从评估指标反推；
# 无法判定时再用“算法族是否只属于某个任务”的排他性投票兜底。
CLASSIFICATION_METRICS = {
    "macrof1", "f1_macro", "f1", "microf1", "accuracy", "balanced_accuracy",
    "neg_log_loss", "log_loss", "roc_auc", "auc", "precision", "recall",
    "precision_macro", "recall_macro",
}
REGRESSION_METRICS = {
    "r2", "neg_rmse", "rmse", "neg_mse", "mse", "neg_mae", "mae",
    "neg_mean_squared_error", "neg_root_mean_squared_error", "mape",
}
# 同时出现在两边或含义不明确的指标不做判断。
AMBIGUOUS_METRICS = {"log"}

# 建块阈值（冻结进 manifest，运行时只读不重算）。
MIN_NODE_RECORDS = 3
SPARSE_RECORDS = 200
SPARSE_USABLE_EDGES = 3
SPARSE_ESTIMABLE_PARAMS = 2
BALANCE_SMD_MAX = 0.2
DEPENDENCE_MIN_STRATA = 2
DEPENDENCE_MIN_RECORDS = 30
DEPENDENCE_MIN_RANGE = 0.2
DEPENDENCE_MIN_CONSISTENCY = 0.7
ACTIVE_PARAMS_MIN = 3
ACTIVE_PARAMS_MAX = 4


# ══════════════════════════════════════════════════════════════════════════
#  区间与活跃参数
# ══════════════════════════════════════════════════════════════════════════

def load_intervals(path: Path = INTERVALS_PATH) -> dict:
    """运行期与构建期共用 ``intervals.yaml``；缺失时从 KT-CASH 复制一份。"""
    path = Path(path)
    if not path.is_file() and KT_INTERVALS.is_file():
        import shutil

        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(KT_INTERVALS, path)
    return kt_common.load_yaml(path)


def eligible_active_params(family: str, intervals: Mapping[str, Any],
                           task_types: Iterable[str]) -> list[str]:
    """可作为节点坐标的参数：数值型、≥2 档、不是 ``*_mode`` 辅助参数。"""
    specs = (intervals["families"].get(family) or {}).get("params") or {}
    wanted = set(task_types)
    result = []
    for name, spec in specs.items():
        if str(spec.get("kind")) != "numeric":
            continue
        numeric = spec.get("numeric") or {}
        buckets = len(numeric.get("representative") or [])
        if buckets < 2:
            continue
        scope = set(spec.get("task_scope") or wanted)
        if wanted and not (scope & wanted):
            continue
        result.append(name)
    return sorted(result)


def control_params(family: str, intervals: Mapping[str, Any],
                   active: Iterable[str], task_types: Iterable[str],
                   limit: int = 2) -> list[str]:
    """平衡度检验用的控制变量：非节点坐标、任务相关、按覆盖排序。"""
    active = set(active)
    specs = (intervals["families"].get(family) or {}).get("params") or {}
    wanted = set(task_types)
    result = []
    for name, spec in specs.items():
        if name in active:
            continue
        scope = set(spec.get("task_scope") or wanted)
        if wanted and not (scope & wanted):
            continue
        result.append(name)
    return sorted(result)[:limit]


def bucket_key(spec: Mapping[str, Any], value: Any) -> Optional[str]:
    """参数值 → 区间键（``b0`` / ``c:value``）；无法落桶返回 None。"""
    return kt_common.bucket_key(spec, value)


def bucket_index(key: str) -> Optional[int]:
    if isinstance(key, str) and key.startswith("b") and key[1:].isdigit():
        return int(key[1:])
    return None


def default_bucket(spec: Mapping[str, Any]) -> Optional[str]:
    """缺省参数按“未写入 = 使用默认值”处理。"""
    default = spec.get("default")
    if default is None:
        numeric = spec.get("numeric") or {}
        representatives = numeric.get("representative") or []
        return "b0" if representatives else None
    return bucket_key(spec, default)


def numeric_representative(spec: Mapping[str, Any], key: str) -> Optional[float]:
    index = bucket_index(key)
    if index is None:
        return None
    numeric = spec.get("numeric") or {}
    representatives = numeric.get("representative") or []
    if 0 <= index < len(representatives):
        return float(representatives[index])
    return None


# ══════════════════════════════════════════════════════════════════════════
#  单条记录的参数映射
# ══════════════════════════════════════════════════════════════════════════

def _param_specs(family: str, intervals: Mapping[str, Any]) -> dict:
    return (intervals["families"].get(family) or {}).get("params") or {}


def map_record_params(family: str, hyperparameters: Mapping[str, Any],
                      intervals: Mapping[str, Any], source: str,
                      n_features: Optional[float]) -> dict[str, Any]:
    """知识库超参数 → ``{目标参数名: 原始值}``（复用 KT-CASH 的别名映射）。"""
    from build_rule_table import _extract_params

    return _extract_params(family, dict(hyperparameters or {}),
                           set(_param_specs(family, intervals)),
                           str(source or "").lower(), n_features)


def encode_control(spec: Mapping[str, Any], value: Any) -> Optional[float]:
    """控制变量编码：数值直接取值，类别型编码为“是否第一档”的 0/1。"""
    if value is None:
        return None
    kind = spec.get("kind")
    if kind == "numeric":
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None
    key = bucket_key(spec, value)
    if key is None:
        return None
    categories = list(spec.get("categories") or [])
    if not categories:
        return None
    reference = kt_common.bucket_key(spec, categories[0])
    return 1.0 if key == reference else 0.0


# ══════════════════════════════════════════════════════════════════════════
#  任务类型推断
# ══════════════════════════════════════════════════════════════════════════

def metric_task(metric: Any) -> Optional[str]:
    text = str(metric or "").strip().lower()
    if not text or text in AMBIGUOUS_METRICS:
        return None
    if text in CLASSIFICATION_METRICS:
        return "classification"
    if text in REGRESSION_METRICS:
        return "regression"
    return None


def exclusive_family_task(family: str) -> Optional[str]:
    """只存在于一个任务注册表中的族可以给出确定投票。"""
    from baselines.core.models import get_all_model_names

    in_cls = family in set(get_all_model_names("classification"))
    in_reg = family in set(get_all_model_names("regression"))
    if in_cls and not in_reg:
        return "classification"
    if in_reg and not in_cls:
        return "regression"
    return None


# ══════════════════════════════════════════════════════════════════════════
#  扫描
# ══════════════════════════════════════════════════════════════════════════

def dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def loads(value: Any) -> Any:
    if value is None:
        return None
    return json.loads(value)


def scan_kb(db_path: Path = KB_PATH, intervals: Mapping[str, Any] | None = None,
            limit: Optional[int] = None, progress_every: int = 250_000,
            verbose: bool = True) -> tuple[list[dict], dict]:
    """单遍扫描知识库，返回规范化记录与统计。

    记录字段：``dataset`` / ``family`` / ``task`` / ``source`` / ``quality`` /
    ``params``（原始值，仅保留区间表里存在的参数）/ ``combo``（活跃参数
    区间键）/ ``controls``（已编码）/ ``z``（块内标准化后填）。
    """
    import time

    from baselines.core.historical_config import canonical_algorithm
    from build_rule_table import benchmark_identifiers, is_benchmark

    intervals = intervals or load_intervals()
    stats = json.loads(NORM_STATS.read_text(encoding="utf-8"))
    benchmark = benchmark_identifiers(BENCHMARK_CATALOG)
    families = intervals["families"]
    family_specs = {name: entry.get("params") or {} for name, entry in families.items()}
    family_tasks = {
        name: list(entry.get("task_types") or ["classification", "regression"])
        for name, entry in families.items()
    }

    # 第一遍：任务类型投票（指标 + 排他族），只解析必要字段。
    dataset_votes: dict[str, Counter] = defaultdict(Counter)
    dataset_meta: dict[str, dict] = {}

    connection = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    started = time.time()
    rows = 0
    try:
        for (value,) in connection.execute("SELECT value FROM kv_store"):
            rows += 1
            if limit is not None and rows > limit:
                break
            if verbose and progress_every and rows % progress_every == 0:
                elapsed = max(time.time() - started, 1e-9)
                print(f"  ... 任务投票 {rows:,} 行  {rows / elapsed:,.0f} 行/秒", flush=True)
            try:
                record = json.loads(value)
            except (TypeError, ValueError):
                continue
            info = record.get("Dataset_Meta_Info") or {}
            dataset = info.get("Name")
            if not dataset:
                continue
            dataset = str(dataset)
            outcomes = record.get("Performance_Outcomes") or {}
            quality = outcomes.get("Config_Quality")
            if not isinstance(quality, (int, float)) or isinstance(quality, bool) \
                    or not math.isfinite(float(quality)):
                continue
            configuration = record.get("Algorithm_Configuration") or {}
            source = str(record.get("Source") or "")
            family = canonical_algorithm(
                str(configuration.get("Algorithm")), source)
            if family not in families:
                continue
            task = metric_task(outcomes.get("Original_Metric"))
            if task:
                dataset_votes[dataset][task] += 1
            exclusive = exclusive_family_task(family)
            if exclusive:
                dataset_votes[dataset][f"exclusive:{exclusive}"] += 1
            if dataset not in dataset_meta:
                explicit = ((info.get("Meta_Features") or {}).get("Explicit") or {})
                dataset_meta[dataset] = {
                    "nr_inst": kt_common.invert_normalization(
                        explicit.get("nr_inst"), stats.get("nr_inst")),
                    "nr_attr": kt_common.invert_normalization(
                        explicit.get("nr_attr"), stats.get("nr_attr")),
                }

        dataset_task: dict[str, str] = {}
        for dataset, votes in dataset_votes.items():
            cls = votes["classification"] + votes["exclusive:classification"]
            reg = votes["regression"] + votes["exclusive:regression"]
            if cls == reg == 0:
                dataset_task[dataset] = "unknown"
            else:
                dataset_task[dataset] = "classification" if cls >= reg else "regression"

        # 第二遍：真正解析参数。
        records: list[dict] = []
        family_task: dict[str, Counter] = defaultdict(Counter)
        skipped = Counter()
        rows = 0
        for (value,) in connection.execute("SELECT value FROM kv_store"):
            rows += 1
            if limit is not None and rows > limit:
                break
            if verbose and progress_every and rows % progress_every == 0:
                elapsed = max(time.time() - started, 1e-9)
                print(f"  ... 参数解析 {rows:,} 行  {rows / elapsed:,.0f} 行/秒", flush=True)
            try:
                record = json.loads(value)
            except (TypeError, ValueError):
                skipped["bad_json"] += 1
                continue
            info = record.get("Dataset_Meta_Info") or {}
            dataset = info.get("Name")
            if not dataset:
                skipped["missing_dataset"] += 1
                continue
            dataset = str(dataset)
            outcomes = record.get("Performance_Outcomes") or {}
            quality = outcomes.get("Config_Quality")
            if not isinstance(quality, (int, float)) or isinstance(quality, bool) \
                    or not math.isfinite(float(quality)):
                skipped["missing_quality"] += 1
                continue
            configuration = record.get("Algorithm_Configuration") or {}
            source = str(record.get("Source") or "")
            family = canonical_algorithm(
                str(configuration.get("Algorithm")), source)
            if family not in families:
                skipped["unknown_family"] += 1
                continue
            task = dataset_task.get(dataset, "unknown")
            if task == "unknown":
                task = exclusive_family_task(family) or "unknown"
            if task == "unknown":
                skipped["unknown_task"] += 1
                continue
            if task not in family_tasks[family]:
                skipped["task_family_mismatch"] += 1
                continue
            family_task[family][task] += 1
            params = map_record_params(
                family, configuration.get("Hyperparameters") or {},
                intervals, source, dataset_meta.get(dataset, {}).get("nr_attr"))
            if not params:
                skipped["no_mappable_param"] += 1
                continue
            records.append({
                "dataset": dataset,
                "family": family,
                "task": task,
                "source": source,
                "quality": float(quality),
                "params": params,
                "excluded_benchmark": bool(is_benchmark(dataset, benchmark)),
            })
            if verbose and progress_every and len(records) % progress_every == 0:
                print(f"  ... 保留 {len(records):,} 条", flush=True)
    finally:
        connection.close()

    elapsed = time.time() - started
    summary = {
        "rows": rows,
        "kept": len(records),
        "elapsed_s": round(elapsed, 2),
        "datasets": len({item["dataset"] for item in records}),
        "skipped": dict(skipped),
        "dataset_task_counts": dict(Counter(dataset_task.values())),
        "family_task_counts": {key: dict(value) for key, value in family_task.items()},
        "benchmark_datasets_in_kb": sorted(
            {item["dataset"] for item in records if item["excluded_benchmark"]}),
    }
    return records, summary


# ══════════════════════════════════════════════════════════════════════════
#  中间层 SQLite
# ══════════════════════════════════════════════════════════════════════════

INTERMEDIATE_SCHEMA = """
CREATE TABLE records(
  dataset TEXT, family TEXT, task TEXT, source TEXT,
  quality REAL, z REAL, combo TEXT, controls TEXT,
  excluded_benchmark INTEGER
);
CREATE INDEX idx_records_block ON records(dataset, family);
"""


def write_intermediate(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    try:
        connection.executescript(INTERMEDIATE_SCHEMA)
        connection.executemany(
            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)",
            [(item["dataset"], item["family"], item["task"], item["source"],
              float(item["quality"]), float(item.get("z", 0.0)),
              dumps(item.get("combo") or {}), dumps(item.get("controls") or {}),
              int(bool(item.get("excluded_benchmark"))))
             for item in records],
        )
        connection.commit()
    finally:
        connection.close()


def read_intermediate(path: Path) -> list[dict]:
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute(
            "SELECT dataset, family, task, source, quality, z, combo, controls,"
            " excluded_benchmark FROM records").fetchall()
    finally:
        connection.close()
    return [{
        "dataset": row[0], "family": row[1], "task": row[2], "source": row[3],
        "quality": row[4], "z": row[5], "combo": loads(row[6]),
        "controls": loads(row[7]), "excluded_benchmark": bool(row[8]),
    } for row in rows]


# ══════════════════════════════════════════════════════════════════════════
#  运行期 SQLite schema
# ══════════════════════════════════════════════════════════════════════════

BLOCKS_SCHEMA = """
CREATE TABLE build_meta(key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE blocks(
  dataset TEXT, family TEXT, task TEXT,
  n_records INTEGER, n_failed INTEGER,
  mu REAL, sigma REAL,
  n_nodes INTEGER, n_usable_edges INTEGER, n_estimable_params INTEGER,
  best_node TEXT, z_min REAL, z_max REAL,
  sparse INTEGER, zero_variance INTEGER,
  PRIMARY KEY(dataset, family)
);

CREATE TABLE nodes(
  node_id TEXT PRIMARY KEY,
  dataset TEXT, family TEXT, task TEXT,
  combo TEXT,
  n_records INTEGER, mean_z REAL,
  representative_config TEXT,
  percentile REAL, sparse INTEGER
);

CREATE TABLE edges(
  edge_id TEXT PRIMARY KEY,
  dataset TEXT, family TEXT, task TEXT, param TEXT,
  src_node TEXT, dst_node TEXT,
  dz REAL, n_src INTEGER, n_dst INTEGER,
  balance_smd REAL, balance_status TEXT,
  sign_agreement REAL, n_sources INTEGER, single_source INTEGER,
  usable INTEGER
);

CREATE TABLE dependence(
  pair_id TEXT, family TEXT, task TEXT,
  param_i TEXT, param_j TEXT,
  effect TEXT,
  n_strata INTEGER, n_records INTEGER,
  consistency REAL, delta2 REAL,
  status TEXT, level TEXT
);

CREATE TABLE family_prior(
  family TEXT, task TEXT, param TEXT,
  src_interval TEXT, dst_interval TEXT,
  dz REAL, weight REAL, n_datasets INTEGER, consistency REAL
);

CREATE INDEX idx_nodes_block ON nodes(dataset, family);
CREATE INDEX idx_edges_block ON edges(dataset, family, param);
CREATE INDEX idx_edges_src ON edges(src_node);
CREATE INDEX idx_edges_dst ON edges(dst_node);
CREATE INDEX idx_dependence_family ON dependence(family, task);
CREATE INDEX idx_prior_family ON family_prior(family, task);
"""
