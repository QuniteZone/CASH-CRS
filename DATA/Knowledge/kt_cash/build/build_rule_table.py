"""从 ``cash_kb.db`` 构建 KT-CASH 规则表 v1。

流程（单遍流式扫描，纯统计，无 LLM）::

    3,713,199 条历史配置
        │  流式读取 kv_store，只用 json 解析需要的字段
        ▼
    按 (数据集, 算法族, 参数, 区间) 累积 count / Σcq / Σcq²
        │  数据集内 z = (cq − μ_d) / σ_d（μ_d, σ_d 用该数据集全部配置）
        ▼
    每个数据集上每个区间对的方向效应 Δz = mean_z(to) − mean_z(from)
        │  跨数据集取中位数、符号一致比例、支持数据集数
        ▼
    规则表（confirmed / tentative / conflicted / no_rule）
        │  可选：按 nr_inst 分层的条件规则
        ▼
    DATA/Knowledge/kt_cash/v1/{rule_table,rule_table.holdout,...}

关键点
------
* **单遍**：z 是 cq 的仿射变换，因此桶内 ``Σcq`` 的均值可以直接换算成
  ``mean_z``，不需要先算完 μ/σ 再扫描第二遍。
* **留出**：``rule_table.holdout.json`` 排除 35 个基准数据集，是运行期默认
  加载的文件；``rule_table.json`` 保留全量，仅用于对照与诊断。
* **规则表冻结**：本脚本只写文件，不在线上更新任何规则。

用法::

    cd DATA/Knowledge/kt_cash/build
    python build_rule_table.py                    # 全量构建
    python build_rule_table.py --limit 100000     # 快速试跑
    python build_rule_table.py --conditions nr_inst
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import kt_common

ROOT = kt_common.ROOT
DEFAULT_DB = ROOT / "DATA" / "Storage" / "cash_kb.db"
DEFAULT_OUT = ROOT / "DATA" / "Knowledge" / "kt_cash" / "v1"
BENCHMARK_CATALOG = ROOT / "Config" / "datasets_benchmark.yaml"
NORM_STATS = ROOT / "DATA" / "raw_sources" / "data" / "Normalization_Stats_iqr.json"

# 知识库里的历史参数名 → 共享搜索空间参数名。只做**重命名**，不做语义猜测：
# 无法对应到目标空间的参数直接丢弃（不计入任何桶）。
_PARAM_ALIASES = {
    "iter": "max_iter",
    "n_iter": "max_iter",
    "max_epochs": "max_iter",
    "n_rounds": "n_estimators",
    "num_iterations": "n_estimators",
    "num_boost_round": "n_estimators",
    "n_estimators_": "n_estimators",
    "eta": "learning_rate",
    "feature_fraction": "colsample_bytree",
    "min_data_in_leaf": "min_child_samples",
    "reg_lambda_l1": "reg_lambda",
    "l2_leaf_reg_": "l2_leaf_reg",
    "depth": "max_depth",
    "num_leaves_": "num_leaves",
    "hidden_depth": "hidden_layer_depth",
    "hidden_width": "num_nodes_per_layer",
    "nodes": "num_nodes_per_layer",
    "k": "n_neighbors",
    "n_neighbors_": "n_neighbors",
    "C_": "C",
    "reg_param_": "reg_param",
    "shrinkage_factor_": "shrinkage_factor",
}

# 只影响 MLP 的别名：避免把别的族的 depth/width 误映射。
_MLP_ALIASES = {"depth": "hidden_layer_depth", "width": "num_nodes_per_layer",
                "lr": "learning_rate_init", "nodes": "num_nodes_per_layer"}

_HPO_BENCH_SOURCES = {"hpobench", "hpo_bench"}


# ══════════════════════════════════════════════════════════════════════════
#  基准数据集排除
# ══════════════════════════════════════════════════════════════════════════

def _name_key(value: str) -> str:
    text = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value))
    text = "_".join(part for part in text.split("_") if part)
    return text


def _name_keys(value: str) -> set[str]:
    """一个数据集名字的全部归一化形式（含去掉末尾 OpenML id 的版本）。"""
    key = _name_key(value)
    keys = {key} if key else set()
    stripped = key
    while True:
        head, _, tail = stripped.rpartition("_")
        if head and tail.isdigit():
            stripped = head
            keys.add(head)
        else:
            break
    keys.add(stripped.replace("_", ""))
    for item in list(keys):
        keys.add(item.replace("_", ""))
    return {item for item in keys if item}


def benchmark_identifiers(path: Path = BENCHMARK_CATALOG,
                          directories: tuple[Path, ...] | None = None) -> dict[str, set[str]]:
    """返回 ``{"keys": 归一化名字集合, "labels": 原始标签列表}``。

    除目录清单外，还把 ``DATA/Benchmark*/datasets/`` 下的目录名并入排除集：
    基准数据集有两套（v1 目录清单、v2 重新筛选），任一套都应视为留出集，
    避免规则表里混入评估目标的成绩。
    """
    catalog = kt_common.load_yaml(path).get("datasets") or {}
    directories = directories or (
        ROOT / "DATA" / "Benchmark" / "datasets",
        ROOT / "DATA" / "Benchmark_v2" / "datasets",
    )
    keys: set[str] = set()
    labels: list[str] = []
    for directory in directories:
        if not Path(directory).is_dir():
            continue
        for entry in sorted(Path(directory).iterdir()):
            if not entry.is_dir():
                continue
            for candidate in (entry.name, entry.name.split("_", 1)[-1]):
                keys |= _name_keys(candidate)
    for label, entry in catalog.items():
        labels.append(str(label))
        candidates = [str(label)]
        for field in ("openml_name",):
            if entry.get(field):
                candidates.append(str(entry[field]))
        if entry.get("path"):
            file_path = Path(str(entry["path"]))
            candidates.append(file_path.stem)
            candidates.append(file_path.parent.name)
            # 目录名形如 00312_scene，去掉数字前缀
            parts = file_path.parent.name.split("_", 1)
            if len(parts) == 2 and parts[0].isdigit():
                candidates.append(parts[1])
            candidates.append(file_path.parent.name.split("_", 1)[-1])
        for candidate in candidates:
            keys |= _name_keys(candidate)
    return {"keys": keys, "labels": sorted(labels)}


def is_benchmark(name: str, index: dict[str, set[str]]) -> bool:
    return bool(_name_keys(name) & index["keys"])


# ══════════════════════════════════════════════════════════════════════════
#  记录解析
# ══════════════════════════════════════════════════════════════════════════

def _param_name(family: str, raw_key: str) -> str:
    base = str(raw_key).split("__")[-1]
    if family == "mlp" and base in _MLP_ALIASES:
        return _MLP_ALIASES[base]
    return _PARAM_ALIASES.get(base, base)


def _extract_params(family: str, params, spec_params, source: str,
                    n_features: float | None) -> dict[str, object]:
    """把一条历史记录的超参数映射到 ``{目标参数名: 原始值}``。"""
    if not isinstance(params, dict):
        return {}
    found: dict[str, object] = {}
    for raw_key, raw_value in params.items():
        name = _param_name(family, raw_key)
        if name not in spec_params:
            continue
        value = raw_value
        if (family in {"random_forest", "extra_trees"} and name == "max_features"
                and source in _HPO_BENCH_SOURCES
                and isinstance(value, (int, float)) and not isinstance(value, bool)):
            # HPOBench 把 max_features 存成指数：n_features ** exponent / n_features
            if not n_features or n_features <= 0 or not 0 <= float(value) <= 1:
                continue
            value = float(n_features) ** float(value) / float(n_features)
        found[name] = value
    if family == "mlp" and "hidden_layer_sizes" in params:
        sizes = params["hidden_layer_sizes"]
        if isinstance(sizes, int):
            sizes = [sizes]
        if isinstance(sizes, (list, tuple)) and sizes and len(set(sizes)) == 1:
            found["hidden_layer_depth"] = len(sizes)
            found["num_nodes_per_layer"] = sizes[0]
    return found


def _raw_meta(dataset: str, meta_cache: dict, explicit: dict,
              stats: dict) -> None:
    """记录数据集原始行数/特征数（用于条件规则与指数换算）。"""
    if dataset in meta_cache:
        return
    entry = {}
    for name in ("nr_inst", "nr_attr"):
        entry[name] = kt_common.invert_normalization(
            explicit.get(name), stats.get(name))
    meta_cache[dataset] = entry


# ══════════════════════════════════════════════════════════════════════════
#  扫描
# ══════════════════════════════════════════════════════════════════════════

def scan(db_path: Path, intervals: dict, stats: dict, families: dict,
         limit: int | None = None, min_dataset_configs: int = 0,
         progress_every: int = 250_000) -> dict:
    from baselines.core.historical_config import canonical_algorithm

    family_params = {
        family: set(entry["params"]) for family, entry in intervals["families"].items()
    }
    dataset_totals: dict[str, list[float]] = {}
    bucket_stats: dict[tuple, dict[str, list[float]]] = {}
    dataset_meta: dict[str, dict] = {}
    dataset_records: Counter = Counter()
    family_records: Counter = Counter()
    source_records: Counter = Counter()
    unknown_family: Counter = Counter()
    skipped: Counter = Counter()

    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    started = time.time()
    rows = 0
    kept = 0
    try:
        cursor = connection.execute("SELECT value FROM kv_store")
        for (value,) in cursor:
            rows += 1
            if limit is not None and rows > limit:
                break
            if progress_every and rows % progress_every == 0:
                elapsed = time.time() - started
                rate = rows / elapsed if elapsed else 0.0
                print(f"  ... {rows:,} 行  {rate:,.0f} 行/秒  "
                      f"已用时 {elapsed:,.0f}s", flush=True)
            try:
                record = json.loads(value)
            except (TypeError, ValueError):
                skipped["bad_json"] += 1
                continue
            outcomes = record.get("Performance_Outcomes") or {}
            quality = outcomes.get("Config_Quality")
            if not isinstance(quality, (int, float)) or isinstance(quality, bool) \
                    or not math.isfinite(float(quality)):
                skipped["missing_quality"] += 1
                continue
            configuration = record.get("Algorithm_Configuration") or {}
            algorithm = configuration.get("Algorithm")
            hyperparameters = configuration.get("Hyperparameters") or {}
            source = record.get("Source") or ""
            if not isinstance(source, str):
                skipped["bad_source"] += 1
                continue
            family = canonical_algorithm(str(algorithm), source)
            if family not in family_params:
                unknown_family[str(algorithm)] += 1
                continue
            info = record.get("Dataset_Meta_Info") or {}
            dataset = info.get("Name")
            if not dataset:
                skipped["missing_dataset"] += 1
                continue
            dataset = str(dataset)
            explicit = ((info.get("Meta_Features") or {}).get("Explicit") or {})
            _raw_meta(dataset, dataset_meta, explicit, stats)

            quality = float(quality)
            total = dataset_totals.get(dataset)
            if total is None:
                total = dataset_totals[dataset] = [0, 0.0, 0.0]
            total[0] += 1
            total[1] += quality
            total[2] += quality * quality
            dataset_records[dataset] += 1
            family_records[family] += 1
            source_records[source] += 1
            kept += 1

            n_features = dataset_meta[dataset].get("nr_attr")
            params = _extract_params(family, hyperparameters, family_params[family],
                                     source, n_features)
            if not params:
                skipped["no_mappable_param"] += 1
                continue
            family_specs = intervals["families"][family]["params"]
            for name, value in params.items():
                spec = family_specs.get(name)
                if spec is None:
                    continue
                key = kt_common.bucket_key(spec, value)
                if key is None:
                    skipped["unrepresentable_value"] += 1
                    continue
                cell = bucket_stats.get((dataset, family, name))
                if cell is None:
                    cell = bucket_stats[(dataset, family, name)] = {}
                bucket = cell.get(key)
                if bucket is None:
                    bucket = cell[key] = [0, 0.0, 0.0]
                bucket[0] += 1
                bucket[1] += quality
                bucket[2] += quality * quality
    finally:
        connection.close()
        if stats is not None:
            pass

    elapsed = time.time() - started
    return {
        "rows": rows,
        "kept": kept,
        "elapsed_s": round(elapsed, 2),
        "dataset_totals": dataset_totals,
        "bucket_stats": bucket_stats,
        "dataset_meta": dataset_meta,
        "dataset_records": dataset_records,
        "family_records": family_records,
        "source_records": source_records,
        "unknown_family": unknown_family,
        "skipped": skipped,
    }


# ══════════════════════════════════════════════════════════════════════════
#  聚合
# ══════════════════════════════════════════════════════════════════════════

def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _condition_bucket(value: float | None, cuts: list[float],
                      labels: list[str]) -> str | None:
    if value is None or not cuts:
        return None
    for index, cut in enumerate(cuts):
        if value <= cut:
            return labels[index]
    return labels[-1]


def compute_conditions(scan_result: dict, dimension: str,
                       labels=("low", "mid", "high")) -> dict:
    """按元特征三分位给数据集分层，返回 ``{cuts, labels, assignments}``。"""
    values = []
    for dataset, meta in scan_result["dataset_meta"].items():
        value = meta.get(dimension)
        if value and value > 0:
            values.append(math.log10(float(value)))
    if len(values) < 12:
        return {"cuts": [], "labels": list(labels), "assignments": {}}
    cuts = [_quantile(values, 1 / 3), _quantile(values, 2 / 3)]
    assignments = {}
    for dataset, meta in scan_result["dataset_meta"].items():
        value = meta.get(dimension)
        if value and value > 0:
            assignments[dataset] = _condition_bucket(
                math.log10(float(value)), cuts, list(labels))
    return {"cuts": [round(cut, 6) for cut in cuts],
            "labels": list(labels), "assignments": assignments}


def _status(effect: float, support: int, consistency: float,
            min_effect: float, min_datasets: int, confirm_datasets: int,
            confirm_consistency: float, tentative_consistency: float) -> tuple[str, str]:
    if support == 0:
        return "no_rule", "没有同时覆盖两个区间的数据集"
    if abs(effect) < min_effect:
        return "no_rule", f"跨数据集效应绝对值 {abs(effect):.3f} 低于阈值 {min_effect}"
    if support >= confirm_datasets and consistency >= confirm_consistency:
        return "confirmed", ""
    if support >= min_datasets and consistency < tentative_consistency:
        return "conflicted", (f"{support} 个数据集里只有 {consistency:.0%} 方向一致，"
                              f"规则不稳定")
    if support >= min_datasets:
        return "tentative", f"方向一致但支持数据集仅 {support} 个"
    return "no_rule", f"支持数据集 {support} 个，低于最低要求 {min_datasets}"


def aggregate(scan_result: dict, intervals: dict, include: set[str],
              config: dict, conditions: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """按给定数据集子集聚合规则表，返回 ``(rules, dataset_effects)``。"""
    min_configs = config["min_configs"]
    effects: dict[tuple, list[tuple[str, float, int, int]]] = defaultdict(list)
    dataset_totals = scan_result["dataset_totals"]

    for (dataset, family, param), cells in scan_result["bucket_stats"].items():
        if dataset not in include:
            continue
        total = dataset_totals.get(dataset)
        if not total or total[0] < config["min_dataset_configs"]:
            continue
        mean = total[1] / total[0]
        variance = total[2] / total[0] - mean * mean
        if variance <= 1e-12:
            continue
        sigma = math.sqrt(variance)
        spec = intervals["families"][family]["params"].get(param)
        if spec is None:
            continue
        means = {}
        for key, cell in cells.items():
            if cell[0] >= min_configs:
                means[key] = (cell[1] / cell[0] - mean) / sigma
        if len(means) < 2:
            continue
        for pair in kt_common.iter_bucket_pairs(spec):
            left, right = pair
            if left not in means or right not in means:
                continue
            delta = means[right] - means[left]
            effects[(family, param, left, right)].append(
                (dataset, delta, cells[left][0], cells[right][0]))

    rules: list[dict] = []
    dataset_rows: list[dict] = []
    for family, entry in intervals["families"].items():
        for param, spec in entry["params"].items():
            for pair in kt_common.iter_bucket_pairs(spec):
                observations = effects.get((family, param, pair[0], pair[1]), [])
                deltas = [item[1] for item in observations]
                effect = statistics.median(deltas) if deltas else 0.0
                support = len(deltas)
                positives = sum(1 for value in deltas if value > 0)
                consistency = (max(positives, support - positives) / support
                               if support else 0.0)
                status, reason = _status(
                    effect, support, consistency, config["min_effect"],
                    config["min_datasets"], config["confirm_datasets"],
                    config["confirm_consistency"], config["tentative_consistency"])
                base = {
                    "rule_id": kt_common.rule_id(family, param, pair),
                    "family": family,
                    "param": param,
                    "task_scope": spec["task_scope"],
                    "from_bucket": pair[0],
                    "to_bucket": pair[1],
                    "from_label": kt_common.bucket_label(spec, pair[0]),
                    "to_label": kt_common.bucket_label(spec, pair[1]),
                    "direction": ("increase" if pair[0].startswith("b")
                                  else "switch"),
                    "effect_z": round(effect, 6),
                    "effect_iqr": round(_quantile(deltas, 0.75) - _quantile(deltas, 0.25), 6),
                    "support_datasets": support,
                    "sign_consistency": round(consistency, 6),
                    "n_observations": int(sum(item[2] + item[3] for item in observations)),
                    "condition": "",
                    "status": status,
                    "reason": reason,
                }
                rules.append(base)
                for dataset, delta, n_left, n_right in observations:
                    dataset_rows.append({
                        "dataset": dataset, "family": family, "param": param,
                        "from_bucket": pair[0], "to_bucket": pair[1],
                        "delta_z": round(delta, 6), "n_from": n_left, "n_to": n_right,
                    })

                for dimension, spec_cond in conditions.items():
                    rule = _conditional_rule(
                        base, observations, dimension, spec_cond, config)
                    if rule is not None:
                        rules.append(rule)
    return rules, dataset_rows


def _conditional_rule(base: dict, observations, dimension: str,
                      spec_cond: dict, config: dict) -> dict | None:
    """为一条基础规则生成条件规则；证据不足时返回 None（退回无条件规则）。"""
    assignments = spec_cond.get("assignments") or {}
    if not assignments or base["support_datasets"] < config["min_datasets"] * 2:
        return None
    groups: dict[str, list[float]] = defaultdict(list)
    for dataset, delta, _, _ in observations:
        bucket = assignments.get(dataset)
        if bucket:
            groups[bucket].append(delta)
    if not groups:
        return None
    best_label, best_delta = None, None
    for label, deltas in groups.items():
        if len(deltas) < config["condition_min_datasets"]:
            continue
        positives = sum(1 for value in deltas if value > 0)
        consistency = max(positives, len(deltas) - positives) / len(deltas)
        median = statistics.median(deltas)
        if (abs(median) < config["min_effect"]
                or consistency < config["confirm_consistency"]):
            continue
        if abs(median - base["effect_z"]) < config["condition_min_gap"]:
            continue
        if best_delta is None or abs(median) > abs(best_delta):
            best_label, best_delta = label, median
    if best_label is None:
        return None
    deltas = groups[best_label]
    positives = sum(1 for value in deltas if value > 0)
    rule = dict(base)
    rule.update(
        rule_id=f"{base['rule_id']}@{dimension}:{best_label}",
        condition=f"{dimension}:{best_label}",
        effect_z=round(best_delta, 6),
        effect_iqr=round(_quantile(deltas, 0.75) - _quantile(deltas, 0.25), 6),
        support_datasets=len(deltas),
        sign_consistency=round(max(positives, len(deltas) - positives) / len(deltas), 6),
        n_observations=int(sum(item[2] + item[3] for item in observations
                               if assignments.get(item[0]) == best_label)),
        status="confirmed" if len(deltas) >= config["condition_confirm_datasets"]
        else "tentative",
        reason=f"{dimension}={best_label} 分层效应与全局中位数相差 "
               f"{abs(best_delta - base['effect_z']):.2f}",
    )
    return rule


# ══════════════════════════════════════════════════════════════════════════
#  输出
# ══════════════════════════════════════════════════════════════════════════

RULE_COLUMNS = ["rule_id", "family", "param", "from_bucket", "to_bucket",
                "from_label", "to_label", "direction", "condition", "effect_z",
                "effect_iqr", "support_datasets", "sign_consistency",
                "n_observations", "status", "reason"]


def write_rules_csv(rules: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RULE_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        for rule in sorted(rules, key=lambda row: row["rule_id"]):
            writer.writerow(rule)


def write_rules_json(rules: list[dict], path: Path, payload_extra: dict) -> None:
    payload = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **payload_extra,
        "rules": sorted(rules, key=lambda row: row["rule_id"]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=1)


def write_coverage(rules: list[dict], scan_result: dict, intervals: dict,
                   path: Path) -> list[dict]:
    per_family: dict[str, Counter] = defaultdict(Counter)
    for rule in rules:
        if rule["condition"]:
            continue
        per_family[rule["family"]][rule["status"]] += 1
        per_family[rule["family"]]["pairs"] += 1
    rows = []
    for family in sorted(intervals["families"]):
        entry = intervals["families"][family]
        counts = per_family[family]
        datasets = {dataset for (dataset, fam, _p) in scan_result["bucket_stats"]
                    if fam == family}
        rows.append({
            "family": family,
            "params": len(entry["params"]),
            "possible_pairs": sum(len(kt_common.iter_bucket_pairs(spec))
                                  for spec in entry["params"].values()),
            "evaluated_pairs": counts.get("pairs", 0),
            "confirmed": counts.get("confirmed", 0),
            "tentative": counts.get("tentative", 0),
            "conflicted": counts.get("conflicted", 0),
            "no_rule": counts.get("no_rule", 0),
            "records": scan_result["family_records"].get(family, 0),
            "datasets": len(datasets),
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_effects_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "family", "param", "from_bucket", "to_bucket",
              "delta_z", "n_from", "n_to"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["family"], item["param"],
                                                  item["from_bucket"],
                                                  item["dataset"])):
            writer.writerow(row)


def _file_fingerprint(path: Path) -> dict:
    """文件指纹：大小 + 修改时间 + 头部 1 MiB 的摘要。

    知识库有 23 GB，不能整文件哈希；这个指纹足以确认“规则表来自哪个库”。
    """
    path = Path(path)
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        digest.update(stream.read(1 << 20))
    return {"size_bytes": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc)
            .isoformat(timespec="seconds"),
            "head_sha256_1mib": digest.hexdigest()[:16]}


# ══════════════════════════════════════════════════════════════════════════
#  入口
# ══════════════════════════════════════════════════════════════════════════

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="构建 KT-CASH 规则表 v1")
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--intervals", default=str(kt_common.INTERVALS_PATH))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, default=None, help="只扫描前 N 行（调试）")
    parser.add_argument("--min-configs", type=int, default=3,
                        help="单个数据集单个区间的最小配置数")
    parser.add_argument("--min-dataset-configs", type=int, default=20,
                        help="数据集至少有这么多配置才参与规则估计")
    parser.add_argument("--min-effect", type=float, default=0.10,
                        help="跨数据集效应绝对值下限（z 单位）")
    parser.add_argument("--min-datasets", type=int, default=3,
                        help="tentative / conflicted 的最少支持数据集数")
    parser.add_argument("--confirm-datasets", type=int, default=5)
    parser.add_argument("--confirm-consistency", type=float, default=0.70)
    parser.add_argument("--tentative-consistency", type=float, default=0.55)
    parser.add_argument("--conditions", default="",
                        help="逗号分隔的条件维度（如 nr_inst），留空表示不建条件规则")
    parser.add_argument("--condition-min-datasets", type=int, default=4)
    parser.add_argument("--condition-confirm-datasets", type=int, default=6)
    parser.add_argument("--condition-min-gap", type=float, default=0.20,
                        help="条件分层效应与全局效应之差的下限")
    parser.add_argument("--include-benchmark", action="store_true",
                        help="留出文件里也保留基准数据集（默认排除）")
    args = parser.parse_args(argv)

    config = {
        "min_configs": args.min_configs,
        "min_dataset_configs": args.min_dataset_configs,
        "min_effect": args.min_effect,
        "min_datasets": args.min_datasets,
        "confirm_datasets": args.confirm_datasets,
        "confirm_consistency": args.confirm_consistency,
        "tentative_consistency": args.tentative_consistency,
        "condition_min_datasets": args.condition_min_datasets,
        "condition_confirm_datasets": args.condition_confirm_datasets,
        "condition_min_gap": args.condition_min_gap,
    }

    intervals_path = Path(args.intervals)
    intervals = kt_common.load_intervals(intervals_path)
    norm_stats = json.loads(Path(NORM_STATS).read_text(encoding="utf-8"))
    benchmark = benchmark_identifiers()

    print(f"知识库: {args.db}")
    print(f"参数区间: {intervals_path}")
    print(f"算法族: {len(intervals['families'])}")
    print(f"基准数据集: {len(benchmark['labels'])} 个（构建留出规则表时排除）")

    scan_result = scan(Path(args.db), intervals, norm_stats,
                       intervals["families"], limit=args.limit,
                       min_dataset_configs=args.min_dataset_configs)
    print(f"扫描完成: {scan_result['rows']:,} 行，保留 {scan_result['kept']:,} 条，"
          f"用时 {scan_result['elapsed_s']}s")
    if scan_result["skipped"]:
        print("跳过原因:", dict(scan_result["skipped"]))

    all_datasets = {dataset for dataset, total in scan_result["dataset_totals"].items()
                    if total[0] >= config["min_dataset_configs"]}
    excluded = {dataset for dataset in all_datasets if is_benchmark(dataset, benchmark)}
    holdout_datasets = all_datasets - excluded
    print(f"可用数据集: {len(all_datasets)}；命中基准数据集 {len(excluded)} 个，"
          f"留出后 {len(holdout_datasets)} 个")
    if excluded:
        print("  排除示例:", ", ".join(sorted(excluded)[:10]))

    condition_specs: dict[str, dict] = {}
    for dimension in [item.strip() for item in args.conditions.split(",") if item.strip()]:
        spec = compute_conditions(scan_result, dimension)
        if not spec["cuts"]:
            print(f"  警告: 条件维度 {dimension} 可用数据集不足，忽略", file=sys.stderr)
            continue
        condition_specs[dimension] = spec
        print(f"  条件维度 {dimension}: log10 切点 {spec['cuts']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    holdout_rules: list[dict] = []
    for tag, include in (("full", all_datasets), ("holdout", holdout_datasets)):
        if tag == "holdout" and args.include_benchmark:
            continue
        rules, dataset_rows = aggregate(scan_result, intervals, include, config,
                                        condition_specs)
        counts = Counter(rule["status"] for rule in rules if not rule["condition"])
        conditions = [rule for rule in rules if rule["condition"]]
        payload_extra = {
            "schema": RULE_COLUMNS,
            "dataset_scope": ("all_datasets" if tag == "full"
                              else "benchmark_holdout"),
            "n_datasets": len(include),
            "n_excluded_benchmark": len(excluded) if tag == "holdout" else 0,
            "config": config,
            "conditions": {name: {"cuts": spec["cuts"], "labels": spec["labels"]}
                           for name, spec in condition_specs.items()},
            "status_counts": dict(sorted(counts.items())),
            "conditional_rules": len(conditions),
        }
        suffix = "" if tag == "full" else ".holdout"
        write_rules_json(rules, out_dir / f"rule_table{suffix}.json", payload_extra)
        write_rules_csv(rules, out_dir / f"rule_table{suffix}.csv")
        if tag == "full":
            write_effects_csv(dataset_rows, out_dir / "dataset_effects.csv")
        else:
            holdout_rules = rules
        summary[tag] = {
            "rules": len(rules),
            "conditional": len(conditions),
            "status_counts": dict(sorted(counts.items())),
            "datasets": len(include),
        }
        print(f"[{tag}] 规则 {len(rules)} 条（条件规则 {len(conditions)} 条），"
              f"状态分布 {dict(sorted(counts.items()))}")

    coverage = write_coverage(holdout_rules, scan_result, intervals,
                              out_dir / "coverage.csv")
    weak = [row for row in coverage if row["confirmed"] == 0]
    print(f"覆盖报告: {out_dir / 'coverage.csv'}")
    if weak:
        print("  没有任何 confirmed 规则的族:",
              ", ".join(row["family"] for row in weak))

    manifest = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "DATA/Knowledge/kt_cash/build/build_rule_table.py",
        "db": str(Path(args.db).resolve()),
        "db_fingerprint": _file_fingerprint(Path(args.db)),
        "intervals": str(intervals_path),
        "intervals_sha256": hashlib.sha256(intervals_path.read_bytes()).hexdigest()[:16],
        "rows_scanned": scan_result["rows"],
        "records_kept": scan_result["kept"],
        "families": sorted(intervals["families"]),
        "family_records": dict(scan_result["family_records"].most_common()),
        "source_records": dict(scan_result["source_records"].most_common()),
        "skipped": dict(scan_result["skipped"]),
        "datasets_total": len(scan_result["dataset_totals"]),
        "datasets_used": len(all_datasets),
        "datasets_excluded_benchmark": len(excluded),
        "excluded_examples": sorted(excluded)[:40],
        "config": config,
        "conditions": {name: {"cuts": spec["cuts"], "labels": spec["labels"]}
                       for name, spec in condition_specs.items()},
        "summary": summary,
        "runtime_default": "rule_table.holdout.json",
        "elapsed_s": scan_result["elapsed_s"],
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    kt_common.dump_yaml(
        {"argv": ["build_rule_table.py"] + list(argv if argv is not None else sys.argv[1:]),
         "config": config, "conditions": args.conditions},
        out_dir / "build_config.yaml",
        header="本次规则表构建的实际参数（由 build_rule_table.py 写出）")
    print(f"清单: {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
