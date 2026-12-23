"""Read-only access to the offline knowledge base + an empirical-Bayes prior.

This is the data layer for MetaPrior-CASH (and an optional prior for
CalibCASH/PolicyCASH).  It only reads existing KB files; it does not modify
the KB or benchmark data.  The prior is deliberately lightweight so it can
serve as a first feasibility prototype and be replaced by a learned model
later without changing the search integration contract.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import yaml

from .common import PROJECT_ROOT, config_family, value_in_interval

DEFAULT_RULE_PATH = PROJECT_ROOT / "DATA/Knowledge/kt_cash/v1/rule_table.holdout.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "DATA/Knowledge/ktg_cash/v1/blocks.holdout.db"
DEFAULT_META_PATH = PROJECT_ROOT / "DATA/Knowledge/kamg_cash/dataset_meta.yaml"
DEFAULT_FAMILIES_PATH = PROJECT_ROOT / "DATA/Knowledge/ktg_cash/families.yaml"


class KnowledgePrior:
    """Lightweight empirical-Bayes family + parameter-interval prior.

    Construction reads:
      * ``nodes`` in ``blocks.holdout.db``: per-dataset/family best normalized
        landscape coordinate (``mean_z``), converted to within-dataset family
        percentile ranks;
      * ``rule_table.holdout.json``: confirmed/tentative parametric rules;
      * ``dataset_meta.yaml``: optional row-count metadata.

    The benchmark V3 datasets are never used to fit this prior; the KB is the
    existing offline holdout knowledge base.
    """

    _CACHE: Dict[Tuple[str, str], "KnowledgePrior"] = {}

    def __init__(self, task_type: str = "classification",
                 root: Path = PROJECT_ROOT,
                 db_path: Optional[Path] = None,
                 rule_path: Optional[Path] = None):
        self.task_type = str(task_type)
        self.root = Path(root)
        self.db_path = Path(db_path) if db_path else root / DEFAULT_DB_PATH.relative_to(PROJECT_ROOT)
        self.rule_path = Path(rule_path) if rule_path else root / DEFAULT_RULE_PATH.relative_to(PROJECT_ROOT)
        self.meta_path = root / DEFAULT_META_PATH.relative_to(PROJECT_ROOT)
        self.family_scores: Dict[str, float] = {}
        self.family_support: Dict[str, int] = {}
        self.family_raw_rank: Dict[str, float] = {}
        self.rules: Dict[str, List[dict]] = defaultdict(list)
        self.dataset_rows: Dict[str, int] = {}
        self._load()

    @classmethod
    def get(cls, task_type: str) -> "KnowledgePrior":
        key = (str(task_type), str(PROJECT_ROOT))
        if key not in cls._CACHE:
            cls._CACHE[key] = cls(task_type=task_type)
        return cls._CACHE[key]

    def _load(self) -> None:
        self._load_family_scores()
        self._load_rules()
        self._load_metadata()

    def _load_family_scores(self) -> None:
        # per-dataset best normalized z for each family
        if self.db_path.is_file():
            try:
                con = sqlite3.connect(str(self.db_path))
                rows = con.execute(
                    "SELECT dataset, family, task, MAX(mean_z) "
                    "FROM nodes GROUP BY dataset, family, task"
                ).fetchall()
                con.close()
            except Exception:  # noqa: BLE001
                rows = []
        else:
            rows = []
        by_task_dataset: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
        for dataset, family, task, max_z in rows:
            if str(task) != self.task_type:
                continue
            try:
                val = float(max_z)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                by_task_dataset[str(task)][str(dataset)][str(family)] = val
        values: Dict[str, List[float]] = defaultdict(list)
        for _task, by_ds in by_task_dataset.items():
            for _ds, fam_scores in by_ds.items():
                if len(fam_scores) < 2:
                    continue
                ordered = sorted(fam_scores.items(), key=lambda kv: (-kv[1], kv[0]))
                n = len(ordered)
                for rank, (fam, _v) in enumerate(ordered):
                    # 1 = best family on this dataset; 0 = worst
                    percentile = 1.0 - (rank / max(1, n - 1))
                    values[fam].append(percentile)
        alpha = 4.0  # empirical-Bayes shrinkage toward neutral 0.5
        for fam, vals in values.items():
            arr = np.asarray(vals, dtype=float)
            shrunk = (arr.sum() + alpha * 0.5) / (len(arr) + alpha)
            self.family_scores[fam] = float(shrunk)
            self.family_raw_rank[fam] = float(arr.mean())
            self.family_support[fam] = int(len(arr))

    def _load_rules(self) -> None:
        if not self.rule_path.is_file():
            return
        try:
            payload = json.loads(self.rule_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        for rule in payload.get("rules") or []:
            if str(rule.get("status") or "").lower() not in {"confirmed", "tentative"}:
                continue
            scope = rule.get("task_scope") or []
            if isinstance(scope, str):
                scope = [scope]
            if self.task_type not in scope and "both" not in scope:
                continue
            fam = str(rule.get("family") or "")
            if not fam:
                continue
            weight = 1.0 if str(rule.get("status")).lower() == "confirmed" else 0.5
            self.rules[fam].append({
                "rule_id": rule.get("rule_id"),
                "param": rule.get("param"),
                "from_label": rule.get("from_label"),
                "to_label": rule.get("to_label"),
                "direction": rule.get("direction"),
                "effect_z": float(rule.get("effect_z") or 0.0),
                "sign_consistency": float(rule.get("sign_consistency") or 0.0),
                "support_datasets": int(rule.get("support_datasets") or 0),
                "status": rule.get("status"),
                "weight": weight,
            })

    def _load_metadata(self) -> None:
        if not self.meta_path.is_file():
            return
        try:
            data = yaml.safe_load(self.meta_path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            return
        for name, info in (data.get("datasets") or {}).items():
            try:
                self.dataset_rows[str(name)] = int(info.get("full_rows") or 0)
            except Exception:  # noqa: BLE001
                pass

    # ── public API ─────────────────────────────────────────────────────
    def available_families(self) -> List[str]:
        return sorted(set(self.family_scores) | set(self.rules))

    def family_score(self, family: str) -> float:
        """Prior family quality in [0,1], higher is better (neutral 0.5)."""
        return float(self.family_scores.get(str(family), 0.5))

    def family_ranking(self) -> List[Tuple[str, float]]:
        return sorted(self.family_scores.items(), key=lambda kv: (-kv[1], kv[0]))

    def parameter_rules(self, family: str) -> List[dict]:
        return list(self.rules.get(str(family), []))

    def parameter_prior_bonus(self, config: Mapping[str, Any]) -> float:
        """Rough signed evidence score from parameter-interval rules."""
        family = config_family(config)
        bonus = 0.0
        for rule in self.rules.get(family, []):
            param = str(rule.get("param") or "")
            full_name = f"{family}__{param}"
            if full_name not in config:
                continue
            value = config.get(full_name)
            in_to = value_in_interval(value, rule.get("to_label"))
            in_from = value_in_interval(value, rule.get("from_label"))
            if in_to is True:
                direction = 1.0 if rule.get("effect_z", 0.0) >= 0 else -1.0
                bonus += direction * abs(rule.get("effect_z", 0.0)) * rule.get("sign_consistency", 0.0)
            elif in_from is True:
                direction = 1.0 if rule.get("effect_z", 0.0) >= 0 else -1.0
                bonus -= direction * abs(rule.get("effect_z", 0.0)) * rule.get("sign_consistency", 0.0)
        return float(bonus)

    def score_config(self, config: Mapping[str, Any]) -> Dict[str, float]:
        fam = config_family(config)
        prior = self.family_score(fam)
        param_bonus = self.parameter_prior_bonus(config)
        # Squash the rule evidence; family prior is the dominant term.
        total = 0.7 * prior + 0.3 * math.tanh(param_bonus / 2.0) * 0.5 + 0.15
        return {
            "family_prior": float(prior),
            "parameter_bonus": float(param_bonus),
            "total": float(total),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "task_type": self.task_type,
            "n_families_with_prior": len(self.family_scores),
            "n_rules": sum(len(v) for v in self.rules.values()),
            "n_meta_datasets": len(self.dataset_rows),
            "top_families": self.family_ranking()[:8],
        }
