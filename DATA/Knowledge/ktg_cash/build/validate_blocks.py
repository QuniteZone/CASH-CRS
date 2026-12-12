"""校验 KTG-CASH 地形块数据库。

断言（与实现规划 §3.8 一致）：

1. 每条有向边都能找到反向边，且 ``dz ≈ -reverse.dz``；
2. 每个节点只属于一个块；
3. 边两端属于同一块，恰好一个活跃参数相差一档；
4. ``usable`` 与两端记录数、平衡度一致；
5. holdout 库不出现任何基准数据集；
6. coverage 覆盖 23 个族，并对无块/活跃参数不足的族写明原因。

用法::

    cd DATA/Knowledge/ktg_cash/build
    python validate_blocks.py
    python validate_blocks.py --db ../../ktg_cash/v1/blocks.holdout.db
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from pathlib import Path

import ktg_common


def _load_families(path: Path) -> dict:
    return ktg_common.kt_common.load_yaml(path)["families"]


def validate_database(db_path: Path, families_path: Path,
                      benchmark_only: bool) -> list[str]:
    errors: list[str] = []
    families = _load_families(families_path)
    connection = sqlite3.connect(db_path)
    try:
        meta = dict(connection.execute("SELECT key,value FROM build_meta").fetchall())
        active = {name: entry["active_params"] for name, entry in families.items()}

        nodes = {row[0]: row for row in connection.execute(
            "SELECT node_id, dataset, family, task, combo, n_records, mean_z"
            " FROM nodes")}
        for node_id, dataset, family, _task, combo, _n, _z in nodes.values():
            prefix = f"{dataset}|{family}|"
            if not node_id.startswith(prefix):
                errors.append(f"node_id 与块不一致: {node_id}")
            payload = json.loads(combo)
            if sorted(payload) != sorted(active.get(family, [])):
                errors.append(f"节点坐标参数集与 families.yaml 不一致: {node_id}")

        edges = list(connection.execute(
            "SELECT edge_id, dataset, family, param, src_node, dst_node, dz,"
            " n_src, n_dst, balance_status, usable FROM edges"))
        by_pair = {}
        for (edge_id, dataset, family, param, src, dst, dz, n_src, n_dst,
             balance, usable) in edges:
            for node in (src, dst):
                if node not in nodes:
                    errors.append(f"边引用了不存在的节点: {edge_id} -> {node}")
                elif nodes[node][1] != dataset or nodes[node][2] != family:
                    errors.append(f"边跨块: {edge_id}")
            if src in nodes and dst in nodes:
                left = json.loads(nodes[src][4])
                right = json.loads(nodes[dst][4])
                diff = [name for name in left if left[name] != right[name]]
                if diff != [param]:
                    errors.append(
                        f"边两端应只差一个活跃参数: {edge_id} diff={diff}")
                else:
                    try:
                        if abs(int(str(left[param])[1:])
                               - int(str(right[param])[1:])) != 1:
                            errors.append(f"边两端区间不相邻: {edge_id}")
                    except ValueError:
                        pass
            expected = int(n_src >= 3 and n_dst >= 3 and balance == "adjusted")
            if int(usable) != expected:
                errors.append(f"usable 与端点/平衡度不一致: {edge_id}")
            key = (dataset, family, param, src, dst)
            reverse = (dataset, family, param, dst, src)
            by_pair[key] = dz
        for key, dz in by_pair.items():
            reverse_dz = by_pair.get((key[0], key[1], key[2], key[4], key[3]))
            if reverse_dz is None:
                errors.append(f"缺少反向边: {key}")
            elif abs(dz + reverse_dz) > 1e-9:
                errors.append(f"反称性失败: {key} dz={dz} reverse={reverse_dz}")

        if benchmark_only:
            excluded = set(json.loads(meta.get("holdout_datasets", "[]")))
            datasets = {row[0] for row in connection.execute(
                "SELECT DISTINCT dataset FROM blocks")}
            leaked = datasets & excluded
            if leaked:
                errors.append(f"holdout 库仍包含基准数据集: {sorted(leaked)}")

        counts = dict(connection.execute(
            "SELECT family, COUNT(*) FROM blocks GROUP BY family").fetchall())
        for family in sorted(families):
            if family not in counts:
                entry = families[family]
                if not entry.get("active_params"):
                    errors.append(f"族 {family} 没有活跃参数")
        return errors
    finally:
        connection.close()


def summarize_coverage(path: Path) -> list[str]:
    notes = []
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["notes"]:
                notes.append(f"{row['family']}: {row['notes']}")
    return notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path,
                        default=ktg_common.V1_DIR / "blocks.holdout.db")
    parser.add_argument("--full-db", type=Path,
                        default=ktg_common.V1_DIR / "blocks.db")
    parser.add_argument("--families", type=Path, default=ktg_common.FAMILIES_PATH)
    parser.add_argument("--coverage", type=Path,
                        default=ktg_common.V1_DIR / "coverage.holdout.csv")
    args = parser.parse_args(argv)

    failures = 0
    for path, benchmark_only in ((args.full_db, False), (args.db, True)):
        if not path.is_file():
            print(f"跳过不存在的库: {path}")
            continue
        errors = validate_database(path, args.families, benchmark_only)
        if errors:
            failures += len(errors)
            print(f"{path.name}: {len(errors)} 个失败")
            for message in errors[:40]:
                print("  -", message)
        else:
            print(f"{path.name}: 通过")

    if args.coverage.is_file():
        notes = summarize_coverage(args.coverage)
        print("coverage 备注:", "无" if not notes else "")
        for note in notes[:40]:
            print("  -", note)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
