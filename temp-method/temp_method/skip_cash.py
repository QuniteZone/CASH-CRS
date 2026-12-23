"""Skip-CASH prototype: UNet-style skip connections for V11's LLM workflow.

Idea
----
V11 rebuilds each round's prompt from a compressed history (best 10 + recent
10), filtered KB evidence, and active families.  Early evidence (Stage-1
retrieval queue / similar sources, the best configuration of each family, and
the first round's LLM analysis) can be pushed out of the prompt or distorted
by repeated summaries.

This prototype adds a read-only "skip connection" block to every LLM round
without changing V11's search rules or adding candidates:

  * original Stage-1 top queue configurations and top similar sources,
    captured once before search and re-injected directly;
  * best-so-far configuration per family (up to 8 families), bypassing the
    global best-10/recent-10 history compression;
  * the first round's LLM analysis, preserved verbatim (truncated) so later
    rounds can still see the original plan.

Only an installed wrapper around ``generate_round`` is active during
``_start_round``; V11/Methods/Config sources are untouched.
"""
from __future__ import annotations

import importlib
import json
from typing import Any, Dict, List, Optional

from .common import v11_base

Base = v11_base()


def _short_config(family: str, config: Dict[str, Any], max_len: int = 260) -> str:
    prefix = f"{family}__"
    vals = {
        k[len(prefix):]: v for k, v in (config or {}).items()
        if str(k).startswith(prefix) and not str(k).endswith("_mode")
    }
    text = json.dumps(vals, ensure_ascii=False, sort_keys=True, default=str)
    return text if len(text) <= max_len else text[:max_len] + "…"


def _metric_text(row: Dict[str, Any], task_type: str) -> str:
    if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
        return f"FAILED({row.get('status')})"
    if str(task_type) == "classification":
        parts = []
        if row.get("accuracy") is not None:
            parts.append(f"acc={row.get('accuracy'):.4f}")
        if row.get("log_loss") is not None:
            parts.append(f"logloss={row.get('log_loss'):.4f}")
        if not parts and row.get("cost") is not None:
            parts.append(f"loss={row.get('cost'):.4g}")
        return ",".join(parts)
    parts = []
    if row.get("mse") is not None:
        parts.append(f"mse={row.get('mse'):.4g}")
    if row.get("mae") is not None:
        parts.append(f"mae={row.get('mae'):.4g}")
    if not parts and row.get("cost") is not None:
        parts.append(f"loss={row.get('cost'):.4g}")
    return ",".join(parts)


class SkipCASHV11(Base):
    """V11 + UNet-style persistent skip-connection evidence in every prompt."""

    PROTOTYPE_NAME = "skip_cash"

    def __post_init__(self):
        super().__post_init__()
        self._skip_ready = False
        self._skip_queue_top: List[Dict[str, Any]] = []
        self._skip_sources: List[Dict[str, Any]] = []
        self._skip_prompts: List[str] = []

    def _ensure_stage2(self) -> None:
        super()._ensure_stage2()
        if self._skip_ready:
            return
        try:
            sources = getattr(self, "_queue_sources", []) or []
            for idx, cfg in enumerate((getattr(self, "_queue", []) or [])[:8]):
                family = self._lookup(cfg)
                source = sources[idx] if idx < len(sources) else None
                sim = None
                if source is not None:
                    sim = (getattr(self, "_source_sim", {}) or {}).get(str(source))
                self._skip_queue_top.append({
                    "index": idx,
                    "family": family,
                    "source": source,
                    "similarity": float(sim) if sim is not None else None,
                    "config": _short_config(family, dict(cfg)),
                })
            ranked = getattr(self, "_ranked_sources", {}) or {}
            ordered = sorted(ranked.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
            for name, (rank, sim) in ordered[:5]:
                self._skip_sources.append({
                    "name": str(name), "rank": int(rank), "similarity": float(sim)
                })
        except Exception:  # noqa: BLE001
            self._skip_queue_top = []
            self._skip_sources = []
        self._skip_ready = True

    def _family_best_blocks(self, limit: int = 8) -> List[Dict[str, Any]]:
        best: Dict[str, Dict[str, Any]] = {}
        for row in getattr(self, "_history_rows", []) or []:
            if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
                continue
            if row.get("cost") is None:
                continue
            fam = str(row.get("family") or "")
            if not fam:
                continue
            prev = best.get(fam)
            try:
                if prev is None or self._selection_key(row) < self._selection_key(prev):
                    best[fam] = row
            except Exception:  # noqa: BLE001
                continue
        try:
            ordered = sorted(best.items(), key=lambda kv: self._selection_key(kv[1]))
        except Exception:  # noqa: BLE001
            ordered = sorted(best.items(), key=lambda kv: float(kv[1].get("cost") or 0))
        out = []
        for fam, row in ordered[:limit]:
            out.append({
                "family": fam,
                "trial": row.get("trial"),
                "metrics": _metric_text(row, str(getattr(self.exp_config, "task_type", "classification"))),
                "config": _short_config(fam, dict(row.get("config") or {})),
            })
        return out

    def _skip_block(self) -> str:
        lines = ["## SKIP-CONNECTION EVIDENCE (preserved from the start; do not ignore)"]
        if self._skip_queue_top:
            lines.append("Original Stage-1 top queue configurations (unchanged from step 1):")
            for item in self._skip_queue_top:
                sim = "?" if item["similarity"] is None else f"{item['similarity']:.4f}"
                lines.append(
                    f"- Q{item['index'] + 1} | model={item['family']} | source={item['source']} | sim={sim} | {item['config']}"
                )
        if self._skip_sources:
            lines.append("Original Stage-1 top similar sources: " + "; ".join(
                f"{s['name']} (rank={s['rank']}, s_sim={s['similarity']:.4f})"
                for s in self._skip_sources
            ))
        fam_rows = self._family_best_blocks()
        if fam_rows:
            lines.append("Best configuration preserved per family (bypasses global best-10 truncation):")
            for item in fam_rows:
                lines.append(
                    f"- family={item['family']} | trial={item['trial']} | {item['metrics']} | {item['config']}"
                )
        round_log = getattr(self, "_round_log", []) or []
        if round_log:
            first_analysis = str((round_log[0] or {}).get("analysis") or "").strip()
            if first_analysis:
                lines.append("First-round LLM analysis (original plan, truncated): " + first_analysis[:300])
        return "\n".join(lines)

    def _start_round(self) -> None:
        v11mod = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v11")
        generate_module = getattr(v11mod, "generate_module", None)
        if generate_module is None:
            super()._start_round()
            return
        original_generate_round = generate_module.generate_round

        def wrapped_generate_round(*pargs, **kwargs):
            block = self._skip_block()
            self._skip_prompts.append(block)
            if "user" in kwargs and isinstance(kwargs["user"], str):
                kwargs["user"] = kwargs["user"] + "\n\n" + block
            elif len(pargs) >= 2 and isinstance(pargs[1], str):
                pargs = list(pargs)
                pargs[1] = pargs[1] + "\n\n" + block
                pargs = tuple(pargs)
            return original_generate_round(*pargs, **kwargs)

        generate_module.generate_round = wrapped_generate_round
        try:
            super()._start_round()
        finally:
            generate_module.generate_round = original_generate_round
            self._publish_skip_audit()

    def _publish_skip_audit(self) -> None:
        try:
            payload = {
                "queue_top": self._skip_queue_top,
                "similar_sources": self._skip_sources,
                "n_skipped_prompts": len(self._skip_prompts),
                "last_block_chars": len(self._skip_prompts[-1]) if self._skip_prompts else 0,
            }
            diagnostics = getattr(self, "diagnostics", None)
            if isinstance(diagnostics, dict):
                diagnostics["skip_cash"] = payload
            recommendation = getattr(self, "recommendation", None)
            if isinstance(recommendation, dict):
                recommendation["skip_cash"] = payload
        except Exception:  # noqa: BLE001
            pass

    def _update_stage2_diagnostics(self) -> None:
        super()._update_stage2_diagnostics()
        self._publish_skip_audit()


class SkipFamilywideCASHV11(SkipCASHV11):
    """Skip-CASH; classification uses wider family/rule view, regression stays V11."""

    PROTOTYPE_NAME = "skip_familywide"

    def _stage2_settings(self):
        settings = super()._stage2_settings()
        try:
            task = str(getattr(self.exp_config, "task_type", "classification"))
        except Exception:  # noqa: BLE001
            task = "classification"
        if task == "classification":
            settings = dict(settings)
            settings.update({
                "max_families": 5,
                "explore_slots": 2,
                "rule_max_rendered": 24,
            })
        return settings


class SkipClsOnesCASHV11(SkipCASHV11):
    """Skip-CASH; classification uses 1-SE+log-loss selection, regression V11."""

    PROTOTYPE_NAME = "skip_cls_ones"

    def selection_policy(self):
        try:
            task = str(getattr(self.exp_config, "task_type", "classification"))
        except Exception:  # noqa: BLE001
            task = "classification"
        if task == "classification":
            return {"rule": "one_se", "note": "skip_cash + classification one-SE"}
        return {"rule": "loss_first"}
