"""KTG-CASH 在线任务层。

离线地形块 ``z_off`` 冻结；本次运行只维护一层**任务残差**：

    q = 1 − cost
    z_task = (q − μ_T) / σ_T           （同一块内、本任务已评估配置）
    ẑ_node = z_off + n/(n+λ)·(z_task,node − z_off),  λ = 3

块内不足 3 条或 σ_T = 0 时，用“相对该块当前最佳”的符号替代数值，并标
``sign_only``——方向仍可用，幅度不可信。任务层只存在于本次运行，运行结束
写入审计，不写回 ``blocks.db``。
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Optional

SHRINKAGE_LAMBDA = 3.0
MIN_LOCAL_OBS = 3


class TaskLedger:
    def __init__(self, shrinkage: float = SHRINKAGE_LAMBDA):
        self.shrinkage = float(shrinkage)
        self.qualities: dict[str, list[float]] = defaultdict(list)
        self.node_values: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list))
        self.sign_only_blocks: set[str] = set()
        self.records: list[dict] = []

    # ── 记录 ──────────────────────────────────────────────────────────
    def add(self, cost: Any, *, block_id: Optional[str], node: Optional[str],
            family: str, slot: str = "", config: Optional[Mapping[str, Any]] = None,
            status: str = "SUCCESS") -> bool:
        if not isinstance(cost, (int, float)) or isinstance(cost, bool):
            return False
        cost = float(cost)
        if not math.isfinite(cost) or status != "SUCCESS":
            return False
        quality = 1.0 - cost
        self.records.append({
            "slot": slot, "block_id": block_id, "node": node, "family": family,
            "cost": cost, "quality": quality,
        })
        if block_id is None:
            return True
        self.qualities[block_id].append(quality)
        if node is not None:
            self.node_values[block_id][node].append(quality)
        return True

    # ── 标准化 ────────────────────────────────────────────────────────
    def stats(self, block_id: str) -> tuple[float, float]:
        values = self.qualities.get(block_id) or []
        if len(values) < 2:
            return (values[0] if values else 0.0, 0.0)
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return mean, math.sqrt(max(variance, 0.0))

    def z_task(self, block_id: str, quality: float) -> Optional[float]:
        mean, sigma = self.stats(block_id)
        if sigma <= 1e-9:
            return None
        return (quality - mean) / sigma

    def best_quality(self, block_id: str) -> Optional[float]:
        values = self.qualities.get(block_id)
        return max(values) if values else None

    def node_score(self, block_id: str, node: str,
                   z_off: float) -> tuple[float, int, str]:
        """返回 ``(ẑ, 本地样本数, 模式)``。"""
        values = (self.node_values.get(block_id) or {}).get(node) or []
        if not values:
            return z_off, 0, "prior"
        best = self.best_quality(block_id)
        raw = []
        sign_only = False
        for quality in values:
            z = self.z_task(block_id, quality)
            if z is None:
                sign_only = True
                if best is None or abs(best) < 1e-12:
                    z = 0.0
                else:
                    z = 1.0 if quality >= best else -1.0
            raw.append(z)
        n = len(raw)
        local = sum(raw) / n
        score = z_off + (n / (n + self.shrinkage)) * (local - z_off)
        return score, n, ("sign_only" if sign_only else "z")

    def annotate(self, activated: Mapping[str, Any]) -> dict:
        """返回带在线残差的地形视图（不改写原块缓存）。"""
        block_id = activated["landscape_id"]
        nodes = {}
        node_modes: dict[str, str] = {}
        for key, node in activated["nodes"].items():
            score, n, mode = self.node_score(block_id, key, float(node["mean_z"]))
            nodes[key] = dict(node, mean_z=score, online_n=n, online_mode=mode)
            node_modes[key] = mode
        edges = []
        for edge in activated["edges"]:
            src, dst = nodes.get(edge["src"]), nodes.get(edge["dst"])
            if src is None or dst is None:
                continue
            edges.append(dict(edge, dz=src["mean_z"] - dst["mean_z"],
                              online=bool(src["online_n"] or dst["online_n"])))
        # 百分位只在“有记录且 ≥3”的节点之间重算。
        eligible = sorted(node["mean_z"] for node in nodes.values()
                          if node["n_records"] >= 3)
        for node in nodes.values():
            if node["n_records"] < 3 or not eligible:
                continue
            value = node["mean_z"]
            less = sum(1 for item in eligible if item < value - 1e-12)
            equal = sum(1 for item in eligible if abs(item - value) <= 1e-12)
            node["percentile"] = (less + 0.5 * equal) / len(eligible)
        return {
            "landscape_id": block_id, "family": activated["family"],
            "task": activated["task"], "nodes": nodes, "edges": edges,
            "sources": activated.get("sources") or [],
            "composite": activated.get("composite", False),
            "prior_only": activated.get("prior_only", False),
            "main_dataset": activated.get("main_dataset"),
            "online_updated": any(node["online_n"] for node in nodes.values()),
            "node_modes": node_modes,
        }

    def tested_nodes(self, block_id: Optional[str]) -> list[str]:
        """本任务在该块内已评估过的节点（按首次出现顺序）。"""
        if not block_id:
            return []
        return list(self.node_values.get(block_id) or {})

    def summary(self) -> dict:
        blocks = {}
        for block_id, values in self.qualities.items():
            mean, sigma = self.stats(block_id)
            blocks[block_id] = {
                "n_evaluations": len(values),
                "task_mean_quality": round(mean, 6),
                "task_sigma": round(sigma, 6),
                "n_nodes_updated": len(self.node_values.get(block_id) or {}),
            }
        return {
            "n_evaluations": len(self.records),
            "n_blocks": len(self.qualities),
            "shrinkage_lambda": self.shrinkage,
            "blocks": blocks,
        }
