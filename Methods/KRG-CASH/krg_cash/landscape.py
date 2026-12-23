"""KRG-CASH 地形层运行期接口。

只读 ``blocks.holdout.db``、``families.yaml``、``intervals.yaml`` 与两份
族级 JSON。所有查询按需加载并缓存；任务层（在线更新）不写回数据库，
由 ``taskledger`` 单独维护。

关键概念：

* **块** ``(dataset, family)``：一个源数据集上一个算法族的历史配置地形；
* **激活块**：当前族实际使用的地形，可能是主块，也可能是主块与 k=3 个
  最近来源合并出的复合块；
* **入口节点**：复合块/族级先验下，跨族候选的底座组合。
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = ROOT / "DATA" / "Knowledge" / "ktg_cash" / "v1" / "blocks.holdout.db"
DEFAULT_FAMILIES = ROOT / "DATA" / "Knowledge" / "ktg_cash" / "families.yaml"
DEFAULT_INTERVALS = ROOT / "DATA" / "Knowledge" / "ktg_cash" / "intervals.yaml"
DEFAULT_PRIOR = ROOT / "DATA" / "Knowledge" / "ktg_cash" / "v1" / "family_prior.json"
DEFAULT_DEPENDENCE = (ROOT / "DATA" / "Knowledge" / "ktg_cash" / "v1"
                      / "family_dependence.json")

COMPOSITE_K = 3
PRIOR_WEIGHT = 0.5


def _combo_key(combo: Mapping[str, Any]) -> str:
    return ",".join(str(combo[name]) for name in sorted(combo))


def _hamming(left: Mapping[str, Any], right: Mapping[str, Any]) -> int:
    return sum(1 for name in left
               if name in right and str(left[name]) != str(right[name]))


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class Landscape:
    """冻结地形块的只读视图。"""

    def __init__(self, db_path: Path, families: Mapping[str, Any],
                 intervals: Mapping[str, Any], family_prior: list[dict],
                 dependence: list[dict], task_type: str,
                 meta: Optional[Mapping[str, Any]] = None):
        self.db_path = Path(db_path)
        self.families = dict(families)
        self.intervals = dict(intervals)
        self.task_type = str(task_type)
        self.family_prior = list(family_prior)
        self.dependence = list(dependence)
        self.meta = dict(meta or {})
        # 复合块合并的近邻数（运行期可被 method_options 覆盖）。
        self.composite_k = COMPOSITE_K
        self._cache_blocks: dict[tuple[str, str], Optional[dict]] = {}
        self._cache_nodes: dict[tuple[str, str], dict[str, dict]] = {}
        self._cache_edges: dict[tuple[str, str], list[dict]] = {}
        self._cache_family_blocks: dict[str, list[dict]] = {}
        self._connection: Optional[sqlite3.Connection] = None

    # ── 加载 ──────────────────────────────────────────────────────────
    @classmethod
    def load(cls, task_type: str, db_path: Path = DEFAULT_DB,
             families_path: Path = DEFAULT_FAMILIES,
             intervals_path: Path = DEFAULT_INTERVALS,
             prior_path: Path = DEFAULT_PRIOR,
             dependence_path: Path = DEFAULT_DEPENDENCE) -> "Landscape":
        for path, label in ((db_path, "地形库"), (families_path, "families.yaml"),
                            (intervals_path, "intervals.yaml")):
            if not Path(path).is_file():
                raise FileNotFoundError(
                    f"KRG-CASH {label}不存在: {path}；请先运行 "
                    "DATA/Knowledge/ktg_cash/build/build_blocks.py")
        with Path(families_path).open(encoding="utf-8") as stream:
            families = (yaml.safe_load(stream) or {}).get("families") or {}
        with Path(intervals_path).open(encoding="utf-8") as stream:
            intervals = yaml.safe_load(stream) or {}
        prior = []
        if Path(prior_path).is_file():
            payload = json.loads(Path(prior_path).read_text(encoding="utf-8"))
            prior = list(payload.get("rows") or payload.get("family_prior") or [])
        dependence = []
        if Path(dependence_path).is_file():
            payload = json.loads(Path(dependence_path).read_text(encoding="utf-8"))
            dependence = list(payload.get("rows") or payload.get("dependence") or [])
        meta = {}
        connection = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
        try:
            meta = dict(connection.execute("SELECT key,value FROM build_meta").fetchall())
        finally:
            connection.close()
        return cls(db_path, families, intervals, prior, dependence, task_type, meta)

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(
                f"file:{self.db_path.resolve()}?mode=ro", uri=True)
            self._connection.row_factory = sqlite3.Row
        return self._connection

    # ── 基本信息 ──────────────────────────────────────────────────────
    def families_for_task(self) -> list[str]:
        return sorted(name for name, entry in self.families.items()
                      if self.task_type in (entry.get("task_types") or []))

    def task_ok(self, family: str) -> bool:
        entry = self.families.get(family)
        return bool(entry) and self.task_type in (entry.get("task_types") or [])

    def active_params(self, family: str) -> list[str]:
        return list((self.families.get(family) or {}).get("active_params") or [])

    def family_default_combo(self, family: str) -> dict[str, str]:
        specs = (self.intervals.get("families", {}).get(family) or {}).get("params") or {}
        combo = {}
        for name in self.active_params(family):
            spec = specs.get(name) or {}
            combo[name] = self._default_bucket(spec)
        return combo

    def _default_bucket(self, spec: Mapping[str, Any]) -> str:
        default = spec.get("default")
        if default is not None:
            key = self.bucket_key(spec, default)
            if key:
                return key
        return "b0"

    def spec(self, family: str, param: str) -> Optional[dict]:
        return ((self.intervals.get("families", {}).get(family) or {})
                .get("params", {}).get(param))

    def bucket_key(self, spec: Mapping[str, Any], value: Any) -> Optional[str]:
        kind = str(spec.get("kind"))
        if kind in {"categorical", "mixed"}:
            categories = list(spec.get("categories") or [])
            if value in categories:
                return f"c:{value}"
            for choice in categories:
                if str(choice) == str(value):
                    return f"c:{choice}"
            if kind == "mixed":
                numeric = _as_float(value)
                if numeric is not None:
                    return self._numeric_bucket(spec, numeric)
            return None
        numeric = _as_float(value)
        if numeric is None:
            return None
        return self._numeric_bucket(spec, numeric)

    def _numeric_bucket(self, spec: Mapping[str, Any], value: float) -> Optional[str]:
        edges = ((spec.get("numeric") or {}).get("edges") or [])
        if len(edges) < 2:
            return None
        if value < edges[0]:
            return "b0"
        if value > edges[-1]:
            return f"b{len(edges) - 2}"
        for index in range(len(edges) - 1):
            if edges[index] <= value < edges[index + 1]:
                return f"b{index}"
        return f"b{len(edges) - 2}"

    def bucket_label(self, family: str, param: str, key: str) -> str:
        spec = self.spec(family, param) or {}
        if key.startswith("c:"):
            return key[2:]
        labels = (spec.get("numeric") or {}).get("labels") or []
        try:
            index = int(key[1:])
        except (ValueError, IndexError):
            return key
        return labels[index] if 0 <= index < len(labels) else key

    def bucket_count(self, family: str) -> list[int]:
        counts = []
        for name in sorted(self.active_params(family)):
            spec = self.spec(family, name) or {}
            counts.append(len((spec.get("numeric") or {}).get("representative") or []))
        return counts

    # ── 块查询 ────────────────────────────────────────────────────────
    def block(self, dataset: str, family: str) -> Optional[dict]:
        key = (str(dataset), str(family))
        if key in self._cache_blocks:
            return self._cache_blocks[key]
        row = self.connection.execute(
            "SELECT dataset, family, task, n_records, n_failed, mu, sigma,"
            " n_nodes, n_usable_edges, n_estimable_params, best_node,"
            " z_min, z_max, sparse, zero_variance FROM blocks"
            " WHERE dataset=? AND family=? AND task=?",
            (dataset, family, self.task_type)).fetchone()
        value = dict(row) if row else None
        self._cache_blocks[key] = value
        return value

    def has_block(self, dataset: str, family: str) -> bool:
        block = self.block(dataset, family)
        return bool(block and block["n_records"] > 0)

    def nodes(self, dataset: str, family: str) -> dict[str, dict]:
        key = (str(dataset), str(family))
        if key in self._cache_nodes:
            return self._cache_nodes[key]
        result = {}
        for row in self.connection.execute(
                "SELECT node_id, combo, n_records, mean_z, representative_config,"
                " percentile, sparse FROM nodes"
                " WHERE dataset=? AND family=? AND task=?",
                (dataset, family, self.task_type)):
            combo = json.loads(row["combo"])
            result[_combo_key(combo)] = {
                "node_id": row["node_id"], "combo": combo,
                "n_records": row["n_records"], "mean_z": row["mean_z"],
                "representative_config": json.loads(row["representative_config"] or "{}"),
                "percentile": row["percentile"], "sparse": bool(row["sparse"]),
                "dataset": dataset, "family": family,
            }
        self._cache_nodes[key] = result
        return result

    def edges(self, dataset: str, family: str) -> list[dict]:
        key = (str(dataset), str(family))
        if key in self._cache_edges:
            return self._cache_edges[key]
        rows = []
        for row in self.connection.execute(
                "SELECT edge_id, param, src_node, dst_node, dz, n_src, n_dst,"
                " balance_smd, balance_status, sign_agreement, n_sources,"
                " single_source, usable FROM edges"
                " WHERE dataset=? AND family=? AND task=?",
                (dataset, family, self.task_type)):
            item = dict(row)
            item["src"] = str(row["src_node"]).rsplit("|", 1)[-1]
            item["dst"] = str(row["dst_node"]).rsplit("|", 1)[-1]
            rows.append(item)
        self._cache_edges[key] = rows
        return rows

    def blocks_of_family(self, family: str) -> list[dict]:
        if family in self._cache_family_blocks:
            return self._cache_family_blocks[family]
        rows = [dict(row) for row in self.connection.execute(
            "SELECT dataset, family, task, n_records, n_nodes, n_usable_edges,"
            " n_estimable_params, best_node, sparse, zero_variance FROM blocks"
            " WHERE family=? AND task=? AND n_records>0",
            (family, self.task_type))]
        rows.sort(key=lambda row: (-row["n_records"], row["dataset"]))
        self._cache_family_blocks[family] = rows
        return rows

    # ── 激活 ──────────────────────────────────────────────────────────
    def activate(self, family: str,
                 candidate_datasets: Iterable[tuple[str, int, float]] = (),
                 main_dataset: Optional[str] = None) -> dict:
        """激活某族的地形块。

        ``candidate_datasets``：``(dataset, similarity_rank, similarity)``，
        来自初始推荐队列的来源；按相似度排名用于并列与近邻选择。
        ``main_dataset``：实测后由当前最佳的 lineage_block 指定，优先使用。
        """
        candidates = list(candidate_datasets)
        ranked = {dataset: (rank, sim) for dataset, rank, sim in candidates}
        available = [(dataset, rank, sim) for dataset, rank, sim in candidates
                     if self.has_block(dataset, family)]
        if main_dataset:
            block = self.block(main_dataset, family)
            if block and block["n_records"] > 0:
                available = [(main_dataset, ranked.get(main_dataset, (10_000, 0.0))[0],
                              ranked.get(main_dataset, (10_000, 0.0))[1])]
        if not available:
            # 队列来源都没有该族块：退到族内记录最多的来源（相似度排名仅作并列）。
            fallback = self.blocks_of_family(family)
            if fallback:
                dataset = fallback[0]["dataset"]
                return self._single_block(dataset, family,
                                          {"dataset": dataset, "n_records": fallback[0]["n_records"]})
            return self.prior_only(family)

        main_dataset, rank, similarity = min(
            available,
            key=lambda item: (-(self.block(item[0], family) or {}).get("n_records", 0),
                              item[1]))
        block = self.block(main_dataset, family)
        if not block["sparse"]:
            return self._single_block(main_dataset, family, {
                "dataset": main_dataset, "n_records": block["n_records"],
                "sparse": 0, "similarity_rank": rank, "similarity": similarity})

        # 复合块：同族、相似度排名最靠前的 k 个有块来源（不含主块）。
        extras = []
        limit_k = max(1, int(getattr(self, "composite_k", COMPOSITE_K)))
        for dataset, rank_value, sim in sorted(candidates, key=lambda item: item[1]):
            if dataset == main_dataset:
                continue
            extra = self.block(dataset, family)
            if extra and extra["n_records"] > 0:
                extras.append((dataset, rank_value, sim, extra))
            if len(extras) >= limit_k:
                break
        if not extras:
            return self._single_block(main_dataset, family, {
                "dataset": main_dataset, "n_records": block["n_records"],
                "sparse": 1, "similarity_rank": rank, "similarity": similarity})
        return self._composite(main_dataset, family, block, rank, similarity, extras)

    def _single_block(self, dataset: str, family: str, source: dict) -> dict:
        nodes = self.nodes(dataset, family)
        edges = self.edges(dataset, family)
        return {
            "landscape_id": f"{dataset}|{family}", "family": family,
            "task": self.task_type, "nodes": nodes, "edges": edges,
            "sources": [dict(source, weight=1.0)], "composite": False,
            "prior_only": False, "main_dataset": dataset,
        }

    def _composite(self, main_dataset: str, family: str, main_block: dict,
                   rank: int, similarity: float, extras: list) -> dict:
        members = [(main_dataset, {"dataset": main_dataset,
                                   "n_records": main_block["n_records"],
                                   "sparse": main_block["sparse"],
                                   "similarity_rank": rank,
                                   "similarity": similarity})]
        members += [(dataset, {"dataset": dataset, "n_records": block["n_records"],
                               "sparse": block["sparse"],
                               "similarity_rank": rank_value,
                               "similarity": sim})
                    for dataset, rank_value, sim, block in extras]
        total = sum(entry["n_records"] for _, entry in members) or 1

        node_acc: dict[str, dict] = {}
        edge_acc: dict[tuple, dict] = {}
        sources = []
        for dataset, entry in members:
            weight = entry["n_records"] / total
            sources.append({
                "dataset": dataset, "n_records": entry["n_records"],
                "similarity_rank": entry.get("similarity_rank"),
                "similarity": round(float(entry.get("similarity") or 0.0), 5),
                "weight": round(weight, 4), "sparse": bool(entry.get("sparse")),
            })
            for key, node in self.nodes(dataset, family).items():
                cell = node_acc.setdefault(key, {
                    "combo": node["combo"], "n_records": 0.0, "z_sum": 0.0,
                    "members": 0, "percentile_sum": 0.0, "percentile_n": 0,
                })
                cell["n_records"] += node["n_records"]
                cell["z_sum"] += node["mean_z"] * node["n_records"]
                cell["members"] += 1
                if node["percentile"] is not None:
                    cell["percentile_sum"] += node["percentile"]
                    cell["percentile_n"] += 1
            for edge in self.edges(dataset, family):
                key = (edge["param"], edge["src"], edge["dst"])
                cell = edge_acc.setdefault(key, {
                    "param": edge["param"], "src": edge["src"], "dst": edge["dst"],
                    "weight": 0.0, "dz_sum": 0.0, "n_src": 0, "n_dst": 0,
                    "usable_members": 0, "agreement_sum": 0.0, "members": 0,
                    "unadjusted": 0,
                })
                weight = max(float(min(edge["n_src"], edge["n_dst"])), 1.0)
                cell["weight"] += weight
                cell["dz_sum"] += edge["dz"] * weight
                cell["n_src"] += edge["n_src"]
                cell["n_dst"] += edge["n_dst"]
                cell["usable_members"] += int(bool(edge["usable"]))
                cell["agreement_sum"] += float(edge["sign_agreement"]) * weight
                cell["members"] += 1
                cell["unadjusted"] += int(edge["balance_status"] != "adjusted")

        nodes = {}
        for key, cell in node_acc.items():
            count = max(cell["n_records"], 1.0)
            nodes[key] = {
                "combo": cell["combo"], "n_records": int(round(cell["n_records"])),
                "mean_z": cell["z_sum"] / count,
                "percentile": (cell["percentile_sum"] / cell["percentile_n"]
                               if cell["percentile_n"] else None),
                "representative_config": {}, "sparse": cell["members"] == 0,
                "dataset": "composite", "family": family,
            }
        edges = []
        for key, cell in edge_acc.items():
            if cell["src"] not in nodes or cell["dst"] not in nodes:
                continue
            weight = max(cell["weight"], 1.0)
            edges.append({
                "edge_id": f"composite|{family}|{cell['param']}|{cell['src']}|{cell['dst']}",
                "param": cell["param"], "src": cell["src"], "dst": cell["dst"],
                "dz": cell["dz_sum"] / weight,
                "n_src": cell["n_src"], "n_dst": cell["n_dst"],
                "balance_smd": None,
                "balance_status": ("unadjusted" if cell["unadjusted"] else "adjusted"),
                "sign_agreement": cell["agreement_sum"] / weight,
                "n_sources": cell["members"], "single_source": int(cell["members"] <= 1),
                "usable": int(cell["usable_members"] > 0),
            })
        return {
            "landscape_id": "composite|" + ",".join(
                entry["dataset"] for _, entry in members),
            "family": family, "task": self.task_type,
            "nodes": nodes, "edges": edges, "sources": sources,
            "composite": True, "prior_only": False, "main_dataset": main_dataset,
        }

    def prior_only(self, family: str) -> dict:
        combo = self.entry_combo(family)
        key = _combo_key(combo)
        node = {
            "combo": combo, "n_records": 0, "mean_z": 0.0, "percentile": None,
            "representative_config": {}, "sparse": True,
            "dataset": "prior", "family": family,
        }
        return {
            "landscape_id": f"prior|{family}", "family": family,
            "task": self.task_type, "nodes": {key: node}, "edges": [],
            "sources": [], "composite": False, "prior_only": True,
            "main_dataset": None,
        }

    # ── 族级先验 ──────────────────────────────────────────────────────
    def prior_rows(self, family: str) -> list[dict]:
        return [row for row in self.family_prior
                if row.get("family") == family
                and row.get("task") in (None, self.task_type)]

    def entry_combo(self, family: str) -> dict[str, str]:
        """族级先验给出的入口组合：每个活跃参数取累计证据最好的目标档。"""
        combo = self.family_default_combo(family)
        rows = self.prior_rows(family)
        scores: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for row in rows:
            weight = max(float(row.get("weight") or 0.0), 1.0)
            dz = float(row.get("dz") or 0.0)
            target = str(row.get("dst_interval") or "")
            param = str(row.get("param") or "")
            if param in combo and target:
                scores[param][target] += dz * weight
        for param, buckets in scores.items():
            best = max(buckets.items(), key=lambda item: (item[1], item[0]))
            if best[0].startswith("b"):
                combo[param] = best[0]
        return combo

    def prior_hint(self, family: str, param: str, current: str,
                   limit: int = 2) -> list[dict]:
        rows = [row for row in self.prior_rows(family)
                if row.get("param") == param
                and str(row.get("src_interval")) == current]
        rows.sort(key=lambda row: -abs(float(row.get("dz") or 0.0)))
        return rows[:limit]

    # ── 节点定位 ──────────────────────────────────────────────────────
    def combo_from_config(self, activated: Mapping[str, Any],
                          config: Mapping[str, Any]) -> Optional[str]:
        """可执行配置 → 激活块的节点键（按活跃参数落桶）。"""
        family = activated["family"]
        combo = {}
        for name in self.active_params(family):
            value = config.get(f"{family}__{name}")
            if value is None:
                return None
            spec = self.spec(family, name) or {}
            key = self.bucket_key(spec, value)
            if key is None:
                return None
            combo[name] = key
        return _combo_key(combo)

    def nearest_node(self, activated: Mapping[str, Any],
                     key: Optional[str]) -> tuple[Optional[str], int]:
        nodes = activated["nodes"]
        if not nodes:
            return None, 99
        if key and key in nodes:
            return key, 0
        if not key:
            best = max(nodes.values(), key=lambda node: node["n_records"])
            return _combo_key(best["combo"]), 99
        target = dict(zip(sorted(self.active_params(activated["family"])),
                          key.split(",")))
        best_key = min(nodes, key=lambda candidate: (
            _hamming(nodes[candidate]["combo"], target),
            -nodes[candidate]["n_records"]))
        return best_key, _hamming(nodes[best_key]["combo"], target)

    def neighborhood(self, activated: Mapping[str, Any], key: str,
                     limit: int = 8, unadjusted: int = 2) -> list[dict]:
        """当前节点的邻域边：可用边按 |Δz| 降序，最多再列 2 条不可用边。"""
        edges = [edge for edge in activated["edges"]
                 if edge["src"] == key]
        used = [edge for edge in edges if edge.get("usable")]
        unused = [edge for edge in edges if not edge.get("usable")][:unadjusted]
        used.sort(key=lambda edge: -abs(float(edge["dz"])))
        result = []
        for edge in (used[:limit] + unused):
            src = activated["nodes"].get(edge["src"], {})
            dst = activated["nodes"].get(edge["dst"], {})
            result.append(dict(edge, **{
                "src_label": self.bucket_label(
                    activated["family"], edge["param"],
                    str(src.get("combo", {}).get(edge["param"], ""))),
                "dst_label": self.bucket_label(
                    activated["family"], edge["param"],
                    str(dst.get("combo", {}).get(edge["param"], ""))),
            }))
        return result

    def untested_nodes(self, activated: Mapping[str, Any], key: str,
                       limit: int = 3) -> list[dict]:
        """运行期枚举的、块内没有记录的网格组合（按汉明距离升序）。"""
        family = activated["family"]
        # 节点键按参数名排序编码，遍历顺序必须一致。
        params = sorted(self.active_params(family))
        counts = self.bucket_count(family)
        if not params or any(count <= 0 for count in counts):
            return []
        current = dict(zip(params, key.split(","))) if key else self.family_default_combo(family)
        existing = activated["nodes"]
        candidates = []

        def walk(index: int, combo: dict) -> None:
            if len(candidates) >= 200:
                return
            if index == len(params):
                candidate_key = _combo_key(combo)
                if candidate_key not in existing:
                    distance = _hamming(combo, current)
                    if distance:
                        candidates.append({"combo": candidate_key,
                                           "distance": distance,
                                           "changed": [name for name in params
                                                       if combo[name] != current.get(name)]})
                return
            name = params[index]
            for bucket in range(counts[index]):
                walk(index + 1, dict(combo, **{name: f"b{bucket}"}))

        walk(0, {})
        candidates.sort(key=lambda item: (item["distance"], item["combo"]))
        return candidates[:limit]

    def dependence_for(self, family: str, params: Iterable[str],
                       limit: int = 3) -> list[dict]:
        wanted = set(params)
        rows = [row for row in self.dependence
                if row.get("family") == family
                and row.get("task") in (None, self.task_type)
                and row.get("status") == "confirmed_dependence"
                and row.get("param_i") in wanted]
        rows.sort(key=lambda row: -(abs(float(row.get("delta2") or 0.0))
                                    + float(row.get("consistency") or 0.0)))
        return rows[:limit]
