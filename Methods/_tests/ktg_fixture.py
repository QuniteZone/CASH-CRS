"""KTG-CASH 测试夹具：临时地形库（不依赖 DATA/Knowledge/ktg_cash/v1）。

只复制 ``intervals.yaml`` 里用到的两个族（random_forest / xgboost），
其余地形数据在这里手工构造，保证测试与真实构建进度解耦。
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REAL_INTERVALS = ROOT / "DATA" / "Knowledge" / "ktg_cash" / "intervals.yaml"

ACTIVE = {
    "random_forest": ["max_depth", "n_estimators"],
    "xgboost": ["max_depth", "learning_rate"],
}

_EXPLICIT = {
    "source_a|random_forest": {
        "b0,b0": (10, -0.4), "b1,b0": (10, 0.5), "b2,b0": (10, 0.2),
        "b1,b1": (8, -0.1), "b3,b0": (5, 1.0),
    },
    "source_b|random_forest": {"b0,b0": (20, -0.2), "b1,b0": (20, 0.1)},
}
# 留出若干未测组合，覆盖 untested_nodes 分支。
_EXCLUDED = {("b4,b4"), ("b4,b3"), ("b3,b4"), ("b4,b2"), ("b2,b4"),
             ("b0,b4"), ("b4,b0")}


def _grid(block_key: str) -> list[tuple[str, int, float]]:
    explicit = _EXPLICIT.get(block_key, {})
    rows = []
    for i in range(5):
        for j in range(5):
            key = f"b{i},b{j}"
            if block_key.endswith("|random_forest") and key in _EXCLUDED:
                continue
            if key in explicit:
                count, mean_z = explicit[key]
            else:
                count, mean_z = 3 + (i + j) % 4, round(-0.5 + 0.07 * (i + j), 3)
            rows.append((key, count, mean_z))
    return rows


def _edges(rows, params) -> list[tuple]:
    z = {key: mean_z for key, _, mean_z in rows}
    existing = set(z)
    result = []
    for key in existing:
        combo = dict(zip(params, key.split(",")))
        for index, param in enumerate(params):
            bucket = int(combo[param][1:])
            if bucket >= 4:
                continue
            target = dict(combo, **{param: f"b{bucket + 1}"})
            target_key = ",".join(target[name] for name in params)
            if target_key not in existing:
                continue
            dz = z[key] - z[target_key]
            result.append((param, key, target_key, round(dz, 6),
                           abs(dz) >= 0.05))
    return result


NODES = {
    ("source_a", "random_forest"): _grid("source_a|random_forest"),
    ("source_b", "random_forest"): [("b0,b0", 20, -0.2), ("b1,b0", 20, 0.1)],
    ("source_a", "xgboost"): _grid("source_a|xgboost"),
}

EDGES = {
    key: _edges(rows, ACTIVE[key[1]]) for key, rows in NODES.items()
}

BLOCKS = {
    ("source_a", "random_forest"): dict(n_records=43, sparse=0),
    ("source_b", "random_forest"): dict(n_records=50, sparse=1),
    ("source_a", "xgboost"): dict(n_records=12, sparse=0),
}


def _node_id(dataset: str, family: str, combo: str) -> str:
    return f"{dataset}|{family}|{combo}"


def write_fixture(tmpdir: Path) -> dict:
    tmpdir = Path(tmpdir)
    real = yaml.safe_load(REAL_INTERVALS.read_text(encoding="utf-8"))
    families = {}
    intervals = {"families": {}}
    for family, params in ACTIVE.items():
        entry = real["families"][family]
        intervals["families"][family] = {
            "params": {name: entry["params"][name] for name in params}}
        families[family] = {
            "task_types": ["classification", "regression"],
            "active_params": list(params),
        }
    intervals_path = tmpdir / "intervals.yaml"
    intervals_path.write_text(yaml.safe_dump(intervals, allow_unicode=True),
                              encoding="utf-8")
    families_path = tmpdir / "families.yaml"
    families_path.write_text(yaml.safe_dump({"families": families}, allow_unicode=True),
                             encoding="utf-8")

    db_path = tmpdir / "blocks.holdout.db"
    connection = sqlite3.connect(db_path)
    connection.executescript("""
CREATE TABLE build_meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE blocks(dataset TEXT, family TEXT, task TEXT, n_records INTEGER,
  n_failed INTEGER, mu REAL, sigma REAL, n_nodes INTEGER,
  n_usable_edges INTEGER, n_estimable_params INTEGER, best_node TEXT,
  z_min REAL, z_max REAL, sparse INTEGER, zero_variance INTEGER,
  PRIMARY KEY(dataset, family));
CREATE TABLE nodes(node_id TEXT PRIMARY KEY, dataset TEXT, family TEXT,
  task TEXT, combo TEXT, n_records INTEGER, mean_z REAL,
  representative_config TEXT, percentile REAL, sparse INTEGER);
CREATE TABLE edges(edge_id TEXT PRIMARY KEY, dataset TEXT, family TEXT,
  task TEXT, param TEXT, src_node TEXT, dst_node TEXT, dz REAL,
  n_src INTEGER, n_dst INTEGER, balance_smd REAL, balance_status TEXT,
  sign_agreement REAL, n_sources INTEGER, single_source INTEGER, usable INTEGER);
CREATE TABLE dependence(pair_id TEXT, family TEXT, task TEXT, param_i TEXT,
  param_j TEXT, effect TEXT, n_strata INTEGER, n_records INTEGER,
  consistency REAL, delta2 REAL, status TEXT, level TEXT);
CREATE TABLE family_prior(family TEXT, task TEXT, param TEXT, src_interval TEXT,
  dst_interval TEXT, dz REAL, weight REAL, n_datasets INTEGER, consistency REAL);
""")
    connection.execute("INSERT INTO build_meta VALUES (?,?)",
                       ("built_at", "fixture"))
    for (dataset, family), info in BLOCKS.items():
        connection.execute(
            "INSERT INTO blocks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (dataset, family, "classification", info["n_records"], 0, 0.0, 1.0,
             len(NODES[(dataset, family)]),
             sum(1 for edge in EDGES[(dataset, family)] if edge[4]),
             len(ACTIVE[family]), None, -1.0, 1.0, info["sparse"], 0))
        for combo, count, mean_z in NODES[(dataset, family)]:
            connection.execute(
                "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?)",
                (_node_id(dataset, family, combo), dataset, family,
                 "classification", json.dumps(dict(
                     zip(ACTIVE[family], combo.split(",")))), count, mean_z,
                 "{}", 0.5, 0))
        for param, src, dst, dz, usable in EDGES[(dataset, family)]:
            for a, b, value in ((src, dst, dz), (dst, src, -dz)):
                edge_id = f"{dataset}|{family}|{param}|{a}|{b}"
                connection.execute(
                    "INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (edge_id, dataset, family, "classification", param,
                     _node_id(dataset, family, a), _node_id(dataset, family, b),
                     value, 10, 10, 0.05, "adjusted", 1.0, 1, 0,
                     int(usable)))
    connection.execute(
        "INSERT INTO dependence VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("p1", "random_forest", "classification", "max_depth", "n_estimators",
         "pooled", 3, 120, 0.8, 0.25, "confirmed_dependence", "family"))
    connection.commit()
    connection.close()

    dependence_path = tmpdir / "family_dependence.json"
    dependence_path.write_text(json.dumps({"rows": [{
        "pair_id": "rf|max_depth|n_estimators", "family": "random_forest",
        "task": "classification", "param_i": "max_depth",
        "param_j": "n_estimators", "effect": "pooled", "n_strata": 3,
        "n_records": 120, "consistency": 0.8, "delta2": 0.25,
        "status": "confirmed_dependence", "level": "family",
    }]}), encoding="utf-8")
    return {"db": db_path, "families": families_path,
            "intervals": intervals_path, "dependence": dependence_path}


def make_landscape(task_type: str = "classification", tmpdir: Path | None = None):
    """构造真实 ``Landscape``（读临时库），返回 ``(landscape, tmpdir)``。"""
    import importlib

    from pathlib import Path as _Path

    landscape_module = importlib.import_module("baselines.hpo.KTG-CASH.landscape")
    directory = _Path(tmpdir or tempfile.mkdtemp(prefix="ktg_fixture_"))
    paths = write_fixture(directory)
    landscape = landscape_module.Landscape.load(
        task_type, db_path=paths["db"], families_path=paths["families"],
        intervals_path=paths["intervals"],
        prior_path=directory / "missing_prior.json",
        dependence_path=paths["dependence"])
    return landscape, directory
