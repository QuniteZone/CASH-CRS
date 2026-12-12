"""从 ``cash_kb.db`` 构建 KTG-CASH 地形块 v1。

流程::

    cash_kb.db（3.7M 条历史配置）
        │  scan_kb：任务推断 + 参数名映射 + 区间落桶
        ▼
    规范化记录（dataset, family, task, source, quality, combo, controls）
        │  块内 z = (cq − μ_L) / σ_L
        ▼
    节点 V（活跃参数区间组合）/ 边 E（相邻节点、双向、Δz）
        │  边统计：端点记录数、控制变量平衡度、按 Source 的方向一致率
        ▼
    blocks.db（全量）+ blocks.holdout.db（排除 35 个基准数据集）
    family_dependence.json / family_prior.json / coverage.csv / manifest.json

用法::

    cd DATA/Knowledge/ktg_cash/build
    python build_blocks.py                 # 全量构建（约 15–30 分钟）
    python build_blocks.py --limit 300000  # 试跑
    python build_blocks.py --skip-holdout  # 只建全量库
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import ktg_common
from ktg_common import (ACTIVE_PARAMS_MAX, BALANCE_SMD_MAX, DEPENDENCE_MIN_CONSISTENCY,
                        DEPENDENCE_MIN_RANGE, DEPENDENCE_MIN_RECORDS,
                        DEPENDENCE_MIN_STRATA, MIN_NODE_RECORDS, SPARSE_ESTIMABLE_PARAMS,
                        SPARSE_RECORDS, SPARSE_USABLE_EDGES)

from select_active_params import select_active


# ══════════════════════════════════════════════════════════════════════════
#  记录 → 节点坐标
# ══════════════════════════════════════════════════════════════════════════

def attach_combos(records: list[dict], families: Mapping[str, Any],
                  intervals: Mapping[str, Any]) -> None:
    """给每条记录补 ``combo`` 与 ``controls``。

    缺省参数按“未写入 = 用默认值”落桶——知识库很多来源只保存非默认值，
    直接丢弃会让这些记录全部无法归位。
    """
    missing = Counter()
    for item in records:
        family = item["family"]
        entry = families[family]
        specs = intervals["families"][family]["params"]
        combo = {}
        for name in entry["active_params"]:
            spec = specs.get(name)
            if spec is None:
                combo[name] = None
                continue
            value = item["params"].get(name)
            key = (ktg_common.bucket_key(spec, value) if value is not None
                   else ktg_common.default_bucket(spec))
            if key is None:
                missing[(family, name)] += 1
                key = "b0"
            combo[name] = key
        item["combo"] = combo
        controls = {}
        for name in entry.get("control_params") or []:
            spec = specs.get(name)
            if spec is None:
                continue
            value = item["params"].get(name)
            if value is None:
                continue
            coded = ktg_common.encode_control(spec, value)
            if coded is not None:
                controls[name] = coded
        item["controls"] = controls
    if missing:
        print(f"  警告：无法落桶的活跃参数 {len(missing)} 个组合，按 b0 处理", flush=True)


def combo_key(combo: Mapping[str, Any]) -> str:
    return ",".join(str(combo[name]) for name in sorted(combo))


# ══════════════════════════════════════════════════════════════════════════
#  块内标准化
# ══════════════════════════════════════════════════════════════════════════

def standardize(records: list[dict]) -> dict[tuple[str, str], dict]:
    """按 ``(dataset, family)`` 计算 μ/σ 并给每条记录写 ``z``。"""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in records:
        groups[(item["dataset"], item["family"])].append(item)
    stats = {}
    for key, items in groups.items():
        values = [item["quality"] for item in items]
        mu = sum(values) / len(values)
        if len(values) > 1:
            sigma = statistics.pstdev(values)
        else:
            sigma = 0.0
        zero_variance = sigma < 1e-12
        for item in items:
            item["z"] = 0.0 if zero_variance else (item["quality"] - mu) / sigma
        stats[key] = {
            "n": len(items), "mu": mu, "sigma": sigma,
            "zero_variance": zero_variance,
        }
    return stats


# ══════════════════════════════════════════════════════════════════════════
#  节点与边
# ══════════════════════════════════════════════════════════════════════════

def _smd(a: Mapping[str, float], b: Mapping[str, float]) -> Optional[float]:
    """a/b = {control: (count, sum, sumsq)}；返回最大 |SMD|。"""
    worst = None
    for name in set(a) | set(b):
        left, right = a.get(name), b.get(name)
        if not left or not right or left[0] < 2 or right[0] < 2:
            continue
        n1, s1, q1 = left
        n2, s2, q2 = right
        m1, m2 = s1 / n1, s2 / n2
        v1 = max(q1 / n1 - m1 * m1, 0.0)
        v2 = max(q2 / n2 - m2 * m2, 0.0)
        pooled = math.sqrt((v1 + v2) / 2.0)
        if pooled < 1e-12:
            continue
        value = abs(m1 - m2) / pooled
        worst = value if worst is None else max(worst, value)
    return worst


def build_block(block_records: list[dict], active: list[str],
                stats: Mapping[str, Any]) -> dict:
    """一个 (dataset, family) 块的节点、边与质量分布。"""
    nodes: dict[str, dict] = {}
    for item in block_records:
        key = combo_key(item["combo"])
        node = nodes.get(key)
        if node is None:
            node = nodes[key] = {
                "combo": item["combo"], "items": [], "zs": [],
                "controls": {}, "sources": Counter(),
            }
        node["items"].append(item)
        node["zs"].append(item["z"])
        node["sources"][item["source"]] += 1
        for name, value in item["controls"].items():
            cell = node["controls"].setdefault(name, [0, 0.0, 0.0])
            cell[0] += 1
            cell[1] += value
            cell[2] += value * value

    for key, node in nodes.items():
        values = node["zs"]
        node["n"] = len(values)
        node["mean_z"] = sum(values) / len(values)
        node["sources"] = dict(node["sources"])

    # 百分位：只在 ≥3 条记录的节点之间比较，节点等权，并列取中位秩。
    eligible = sorted((node["mean_z"] for node in nodes.values()
                       if node["n"] >= MIN_NODE_RECORDS))
    for node in nodes.values():
        if node["n"] < MIN_NODE_RECORDS or not eligible:
            node["percentile"] = None
            continue
        value = node["mean_z"]
        less = sum(1 for item in eligible if item < value - 1e-12)
        equal = sum(1 for item in eligible if abs(item - value) <= 1e-12)
        node["percentile"] = (less + 0.5 * equal) / len(eligible)

    # 边：每个节点沿每个活跃参数取 ±1 档的相邻节点；每对两条有向边。
    edges: list[dict] = []
    for key, node in nodes.items():
        for param in active:
            current = ktg_common.bucket_index(str(node["combo"].get(param)))
            if current is None:
                continue
            for step in (-1, 1):
                target_bucket = current + step
                neighbor_combo = dict(node["combo"])
                neighbor_combo[param] = f"b{target_bucket}"
                neighbor_key = combo_key(neighbor_combo)
                neighbor = nodes.get(neighbor_key)
                if neighbor is None:
                    continue
                edges.append({
                    "param": param,
                    "src": key, "dst": neighbor_key,
                    "dz": node["mean_z"] - neighbor["mean_z"],
                    "n_src": node["n"], "n_dst": neighbor["n"],
                    "balance_smd": _smd(node["controls"], neighbor["controls"]),
                    "src_sources": node["sources"],
                    "dst_sources": neighbor["sources"],
                    "src_z": node["mean_z"], "dst_z": neighbor["mean_z"],
                    "src_items": node["items"], "dst_items": neighbor["items"],
                })

    for edge in edges:
        smd = edge["balance_smd"]
        edge["balance_status"] = (
            "adjusted" if smd is None or smd < BALANCE_SMD_MAX else "unadjusted")
        shared = set(edge["src_sources"]) & set(edge["dst_sources"])
        signs = []
        for source in sorted(shared):
            left = [item["z"] for item in edge["src_items"]
                    if item["source"] == source]
            right = [item["z"] for item in edge["dst_items"]
                     if item["source"] == source]
            if left and right:
                signs.append((sum(left) / len(left)) - (sum(right) / len(right)))
        if not signs:
            edge["sign_agreement"] = 1.0
            edge["n_sources"] = 0
            edge["single_source"] = 1
        else:
            pooled_sign = edge["dz"] >= 0
            matches = sum(1 for value in signs
                          if (value >= 0) == pooled_sign and abs(value) > 1e-12)
            edge["sign_agreement"] = matches / len(signs)
            edge["n_sources"] = len(signs)
            edge["single_source"] = int(len(signs) <= 1)
        edge.pop("src_items", None)
        edge.pop("dst_items", None)
        edge.pop("src_sources", None)
        edge.pop("dst_sources", None)
        edge.pop("src_z", None)
        edge.pop("dst_z", None)
        edge["usable"] = int(
            edge["n_src"] >= MIN_NODE_RECORDS
            and edge["n_dst"] >= MIN_NODE_RECORDS
            and edge["balance_status"] == "adjusted")

    best = max((node for node in nodes.values() if node["n"] >= MIN_NODE_RECORDS),
               key=lambda node: (node["mean_z"], node["n"]), default=None)
    usable_edges = sum(1 for edge in edges if edge["usable"])
    estimable = {edge["param"] for edge in edges if edge["usable"]}
    z_values = [node["mean_z"] for node in nodes.values()]
    return {
        "nodes": nodes,
        "edges": edges,
        "stats": stats,
        "n_nodes": len(nodes),
        "n_usable_edges": usable_edges,
        "n_estimable_params": len(estimable),
        "best_node": (combo_key(best["combo"]) if best else None),
        "z_min": min(z_values) if z_values else None,
        "z_max": max(z_values) if z_values else None,
        "sparse": int(
            stats["n"] < SPARSE_RECORDS
            or usable_edges < SPARSE_USABLE_EDGES
            or len(estimable) < SPARSE_ESTIMABLE_PARAMS),
        "zero_variance": int(stats["zero_variance"]),
    }


# ══════════════════════════════════════════════════════════════════════════
#  族级依赖
# ══════════════════════════════════════════════════════════════════════════

def _record_key(item: Mapping[str, Any]) -> tuple[str, str]:
    return item["dataset"], item["family"]


def build_dependence(records: list[dict], families: Mapping[str, Any]) -> list[dict]:
    """族级参数依赖：按 j 的区间分层，看 i 移动一档的 Δz 是否随层变化。"""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in records:
        grouped[(item["family"], item["task"])].append(item)

    rows = []
    for (family, task), items in sorted(grouped.items()):
        active = list(families[family]["active_params"])
        if len(active) < 2:
            continue
        for i in active:
            for j in active:
                if i == j:
                    continue
                # (dataset, j_bucket) → {(i_bucket): [count, sum_z]}
                cells: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(dict)
                for item in items:
                    i_key = item["combo"].get(i)
                    j_key = item["combo"].get(j)
                    if i_key is None or j_key is None:
                        continue
                    cell = cells[(item["dataset"], str(j_key))]
                    bucket = cell.get(str(i_key))
                    if bucket is None:
                        bucket = cell[str(i_key)] = [0, 0.0]
                    bucket[0] += 1
                    bucket[1] += item["z"]

                strata: dict[str, dict] = {}
                dataset_effects: list[tuple[float, int]] = []
                used_records = 0
                for (dataset, j_key), cell in sorted(cells.items()):
                    total = sum(value[0] for value in cell.values())
                    if total < DEPENDENCE_MIN_RECORDS:
                        continue
                    diffs = []
                    indices = sorted(
                        int(str(index)[1:]) for index in cell
                        if str(index).startswith("b") and str(index)[1:].isdigit())
                    for left, right in zip(indices, indices[1:]):
                        if right != left + 1:
                            continue
                        n1, s1 = cell[f"b{left}"]
                        n2, s2 = cell[f"b{right}"]
                        if n1 < MIN_NODE_RECORDS or n2 < MIN_NODE_RECORDS:
                            continue
                        diffs.append((s2 / n2) - (s1 / n1))
                    if not diffs:
                        continue
                    effect = sum(diffs) / len(diffs)
                    dataset_effects.append((effect, total))
                    used_records += total
                    entry = strata.setdefault(j_key, {"values": [], "weights": []})
                    entry["values"].append(effect)
                    entry["weights"].append(total)

                if len(strata) < DEPENDENCE_MIN_STRATA or not dataset_effects:
                    continue
                stratum_effects = {}
                for j_key, entry in strata.items():
                    weight = sum(entry["weights"]) or 1.0
                    stratum_effects[j_key] = sum(
                        value * w for value, w in zip(entry["values"], entry["weights"])) / weight
                effects = list(stratum_effects.values())
                value_range = max(effects) - min(effects)
                positives = sum(1 for value, _ in dataset_effects if value > 0)
                negatives = sum(1 for value, _ in dataset_effects if value < 0)
                base = positives + negatives
                consistency = (max(positives, negatives) / base) if base else 0.0
                ordered = sorted(stratum_effects, key=lambda key: str(key))
                delta2 = None
                if len(ordered) >= 2:
                    delta2 = stratum_effects[ordered[-1]] - stratum_effects[ordered[0]]
                confirmed = (
                    len(strata) >= DEPENDENCE_MIN_STRATA
                    and used_records >= DEPENDENCE_MIN_RECORDS * len(strata)
                    and value_range >= DEPENDENCE_MIN_RANGE
                    and consistency >= DEPENDENCE_MIN_CONSISTENCY)
                rows.append({
                    "pair_id": f"{task}|{family}|{i}|{j}",
                    "family": family, "task": task,
                    "param_i": i, "param_j": j,
                    "effect": json.dumps(stratum_effects, sort_keys=True),
                    "n_strata": len(strata),
                    "n_records": used_records,
                    "consistency": consistency,
                    "delta2": delta2,
                    "status": "confirmed_dependence" if confirmed else "no_dependence",
                    "level": "family",
                })
    return rows


# ══════════════════════════════════════════════════════════════════════════
#  族级先验
# ══════════════════════════════════════════════════════════════════════════

def build_prior(blocks: Mapping[tuple[str, str], dict]) -> list[dict]:
    cells: dict[tuple, list] = defaultdict(list)
    for (dataset, family), block in blocks.items():
        task = block["task"]
        for edge in block["edges"]:
            if not edge["usable"]:
                continue
            src = block["nodes"][edge["src"]]["combo"].get(edge["param"])
            dst = block["nodes"][edge["dst"]]["combo"].get(edge["param"])
            if src is None or dst is None:
                continue
            weight = float(min(edge["n_src"], edge["n_dst"]))
            cells[(family, task, edge["param"], str(src), str(dst))].append(
                (edge["dz"], weight, dataset))

    rows = []
    for (family, task, param, src, dst), values in sorted(cells.items()):
        total_weight = sum(weight for _, weight, _ in values)
        if total_weight <= 0:
            continue
        dz = sum(value * weight for value, weight, _ in values) / total_weight
        positives = sum(1 for value, _, _ in values if value > 0)
        negatives = sum(1 for value, _, _ in values if value < 0)
        base = positives + negatives
        rows.append({
            "family": family, "task": task, "param": param,
            "src_interval": src, "dst_interval": dst,
            "dz": dz, "weight": total_weight,
            "n_datasets": len({dataset for _, _, dataset in values}),
            "consistency": (max(positives, negatives) / base) if base else 0.0,
        })
    return rows


# ══════════════════════════════════════════════════════════════════════════
#  写出
# ══════════════════════════════════════════════════════════════════════════

def write_database(path: Path, blocks: Mapping[tuple[str, str], dict],
                   dependence: list[dict], prior: list[dict],
                   build_meta: Mapping[str, Any]) -> None:
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    try:
        connection.executescript(ktg_common.BLOCKS_SCHEMA)
        connection.executemany(
            "INSERT INTO build_meta VALUES (?,?)",
            [(str(key), json.dumps(value, ensure_ascii=False, default=str))
             for key, value in build_meta.items()])
        block_rows = []
        node_rows = []
        edge_rows = []
        for (dataset, family), block in sorted(blocks.items()):
            stats = block["stats"]
            block_rows.append((
                dataset, family, block["task"], stats["n"], 0,
                stats["mu"], stats["sigma"],
                block["n_nodes"], block["n_usable_edges"],
                block["n_estimable_params"], block["best_node"],
                block["z_min"], block["z_max"],
                block["sparse"], block["zero_variance"]))
            for key, node in block["nodes"].items():
                items = node["items"]
                ordered = sorted(items, key=lambda item: item["quality"])
                representative = ordered[len(ordered) // 2]["params"]
                node_rows.append((
                    f"{dataset}|{family}|{key}", dataset, family, block["task"],
                    json.dumps(node["combo"], sort_keys=True, ensure_ascii=False),
                    node["n"], node["mean_z"],
                    json.dumps(representative, sort_keys=True, ensure_ascii=False,
                               default=str),
                    node["percentile"], int(node["n"] < MIN_NODE_RECORDS)))
            for edge in block["edges"]:
                edge_rows.append((
                    f"{dataset}|{family}|{edge['param']}|{edge['src']}|{edge['dst']}",
                    dataset, family, block["task"], edge["param"],
                    f"{dataset}|{family}|{edge['src']}",
                    f"{dataset}|{family}|{edge['dst']}",
                    edge["dz"], edge["n_src"], edge["n_dst"],
                    edge["balance_smd"], edge["balance_status"],
                    edge["sign_agreement"], edge["n_sources"],
                    edge["single_source"], edge["usable"]))
        connection.executemany(
            "INSERT INTO blocks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", block_rows)
        connection.executemany(
            "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?)", node_rows)
        connection.executemany(
            "INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", edge_rows)
        connection.executemany(
            "INSERT INTO dependence VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(row["pair_id"], row["family"], row["task"], row["param_i"],
              row["param_j"], row["effect"], row["n_strata"], row["n_records"],
              row["consistency"], row["delta2"], row["status"], row["level"])
             for row in dependence])
        connection.executemany(
            "INSERT INTO family_prior VALUES (?,?,?,?,?,?,?,?,?)",
            [(row["family"], row["task"], row["param"], row["src_interval"],
              row["dst_interval"], row["dz"], row["weight"],
              row["n_datasets"], row["consistency"]) for row in prior])
        connection.commit()
    finally:
        connection.close()


def write_coverage(path: Path, blocks: Mapping[tuple[str, str], dict],
                   families: Mapping[str, Any]) -> None:
    per_family: dict[str, list[dict]] = defaultdict(list)
    for (dataset, family), block in blocks.items():
        per_family[family].append(block)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "n_blocks", "n_sparse", "n_records",
                         "n_nodes", "n_usable_edges", "n_estimable_params",
                         "active_params", "notes"])
        for family in sorted(families):
            entries = per_family.get(family, [])
            notes = []
            if not entries:
                notes.append("no_block")
            if families[family].get("shortfall"):
                notes.append("active_params_shortfall")
            writer.writerow([
                family, len(entries),
                sum(1 for block in entries if block["sparse"]),
                sum(block["stats"]["n"] for block in entries),
                sum(block["n_nodes"] for block in entries),
                sum(block["n_usable_edges"] for block in entries),
                sum(block["n_estimable_params"] for block in entries),
                "|".join(families[family]["active_params"]),
                ";".join(notes)])


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str),
                    encoding="utf-8")


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            data = stream.read(chunk)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ktg_common.ROOT))
    except ValueError:
        return str(path)


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ktg_common.ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ══════════════════════════════════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════════════════════════════════

def build_variant(records: list[dict], families: Mapping[str, Any],
                  out_dir: Path, name: str, *, holdout: bool,
                  build_meta: Mapping[str, Any], db_name: str,
                  json_suffix: str) -> dict:
    """构建一个版本（全量或 holdout），写 DB + 两个 JSON + coverage。"""
    selected = [item for item in records
                if (not holdout) or (not item["excluded_benchmark"])]
    started = time.time()
    stats = standardize(selected)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in selected:
        grouped[(item["dataset"], item["family"])].append(item)

    blocks: dict[tuple[str, str], dict] = {}
    for (dataset, family), items in grouped.items():
        block = build_block(items, families[family]["active_params"], stats[(dataset, family)])
        block["task"] = items[0]["task"]
        blocks[(dataset, family)] = block
    dependence = build_dependence(selected, families)
    prior = build_prior(blocks)

    db_path = out_dir / db_name
    write_database(db_path, blocks, dependence, prior,
                   dict(build_meta, variant=name,
                        n_datasets=len({item['dataset'] for item in selected}),
                        n_records=len(selected)))
    write_json(out_dir / f"family_dependence{json_suffix}.json", {
        "version": 1, "variant": name, "rows": dependence})
    write_json(out_dir / f"family_prior{json_suffix}.json", {
        "version": 1, "variant": name, "rows": prior})
    write_coverage(out_dir / f"coverage{json_suffix}.csv", blocks, families)
    elapsed = round(time.time() - started, 2)
    return {
        "variant": name,
        "n_records": len(selected),
        "n_datasets": len({item["dataset"] for item in selected}),
        "n_blocks": len(blocks),
        "blocks_sparse": sum(1 for block in blocks.values() if block["sparse"]),
        "blocks_zero_variance": sum(1 for block in blocks.values()
                                    if block["zero_variance"]),
        "n_nodes": sum(block["n_nodes"] for block in blocks.values()),
        "n_edges": sum(len(block["edges"]) for block in blocks.values()),
        "n_usable_edges": sum(block["n_usable_edges"] for block in blocks.values()),
        "n_dependence_confirmed": sum(1 for row in dependence
                                      if row["status"] == "confirmed_dependence"),
        "n_prior_rows": len(prior),
        "elapsed_s": elapsed,
        "db": _rel(db_path),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None,
                        help="只扫描前 N 行，用于试跑")
    parser.add_argument("--db", type=Path, default=ktg_common.KB_PATH)
    parser.add_argument("--out", type=Path, default=ktg_common.V1_DIR)
    parser.add_argument("--families", type=Path, default=ktg_common.FAMILIES_PATH)
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--skip-intermediate", action="store_true")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    intervals = ktg_common.load_intervals()
    started = time.time()

    print("[1/5] 扫描知识库 ...", flush=True)
    records, scan_summary = ktg_common.scan_kb(
        args.db, intervals=intervals, limit=args.limit, verbose=True)
    print(f"  保留 {scan_summary['kept']:,} 条；数据集 "
          f"{scan_summary['datasets']}；任务分布 "
          f"{scan_summary['dataset_task_counts']}", flush=True)

    print("[2/5] 活跃参数 ...", flush=True)
    if args.families.is_file() and args.limit is None:
        families_payload = ktg_common.kt_common.load_yaml(args.families)
        print(f"  复用已冻结的 {args.families}", flush=True)
    else:
        families_payload = select_active(records, intervals)
        ktg_common.kt_common.dump_yaml(families_payload, args.families)
        print(f"  写出 {args.families}", flush=True)
    families = families_payload["families"]

    print("[3/5] 区间落桶 ...", flush=True)
    attach_combos(records, families, intervals)
    if not args.skip_intermediate:
        intermediate = args.out / "intermediate_records.sqlite"
        # 先标准化，中间层才能保存 z。
        standardize(records)
        ktg_common.write_intermediate(records, intermediate)
        print(f"  中间层 {intermediate}", flush=True)

    build_meta = {
        "version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "kb_path": str(args.db),
        "kb_sha256": file_sha256(args.db) if args.limit is None else "partial",
        "git_commit": git_commit(),
        "intervals": _rel(ktg_common.INTERVALS_PATH),
        "families": _rel(args.families),
        "active_params_max": ACTIVE_PARAMS_MAX,
        "min_node_records": MIN_NODE_RECORDS,
        "sparse_records": SPARSE_RECORDS,
        "sparse_usable_edges": SPARSE_USABLE_EDGES,
        "sparse_estimable_params": SPARSE_ESTIMABLE_PARAMS,
        "balance_smd_max": BALANCE_SMD_MAX,
        "dependence": {
            "min_strata": DEPENDENCE_MIN_STRATA,
            "min_records": DEPENDENCE_MIN_RECORDS,
            "min_range": DEPENDENCE_MIN_RANGE,
            "min_consistency": DEPENDENCE_MIN_CONSISTENCY,
        },
        "holdout_catalog": str(ktg_common.BENCHMARK_CATALOG.relative_to(ktg_common.ROOT)),
        "holdout_datasets": scan_summary["benchmark_datasets_in_kb"],
        "scan": scan_summary,
    }

    print("[4/5] 构建全量库 ...", flush=True)
    full = build_variant(records, families, args.out, "full", holdout=False,
                         build_meta=build_meta, db_name="blocks.db",
                         json_suffix=".full")
    print(f"  {full}", flush=True)

    holdout = None
    if not args.skip_holdout:
        print("[5/5] 构建 holdout 库 ...", flush=True)
        holdout = build_variant(records, families, args.out, "holdout",
                                holdout=True, build_meta=build_meta,
                                db_name="blocks.holdout.db",
                                json_suffix=".holdout")
        print(f"  {holdout}", flush=True)
        # 运行期默认读不带后缀的文件名；内容始终来自 holdout。
        for stem in ("family_dependence", "family_prior"):
            (args.out / f"{stem}.json").write_text(
                (args.out / f"{stem}.holdout.json").read_text(encoding="utf-8"),
                encoding="utf-8")

    manifest = dict(build_meta, variants={"full": full, "holdout": holdout},
                    total_elapsed_s=round(time.time() - started, 2))
    write_json(args.out / "manifest.json", manifest)
    print(f"完成：{args.out / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
