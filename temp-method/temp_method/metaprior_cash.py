"""MetaPrior-CASH prototype: compiled KB prior inside the V11 search loop.

Prototype scope
---------------
1. Re-rank the Stage-1 queue warm-up using the offline empirical-Bayes family
   prior (``KnowledgePrior``) instead of using queue order alone.
2. On each LLM round, generate one prior-guided executable candidate from the
   top prior family and replace the worst pending slot if the prior score is
   better; the candidate is explicitly audited as ``META_PRIOR``.
3. Record the prior ranking and usage in diagnostics for later ablation vs V11.

No qwen calls or benchmark runs are performed by importing this module.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .common import (
    family_counts,
    sample_family_config,
    v11_base,
)
from .knowledge import KnowledgePrior

Base = v11_base()


class MetaPriorCASHV11(Base):
    """V11 subclass with a compiled KB family/parameter prior."""

    PROTOTYPE_NAME = "metaprior_cash"

    def __post_init__(self):
        super().__post_init__()
        self._meta_prior: Optional[KnowledgePrior] = None
        self._meta_queue_order: Optional[List[int]] = None
        self._meta_prior_used = 0
        self._meta_ready = False

    def _space_families(self) -> List[str]:
        try:
            return [str(c) for c in self.cs["__choice__"].choices]
        except Exception:  # noqa: BLE001
            return []

    def _ensure_stage2(self) -> None:
        super()._ensure_stage2()
        if self._meta_ready:
            return
        self._meta_prior = KnowledgePrior.get(self.exp_config.task_type)
        n = min(len(self._queue), int(self._warm_limit or len(self._queue)))
        if n > 0:
            scored = []
            for idx in range(n):
                cfg = dict(self._queue[idx])
                fam = self._lookup(cfg)
                prior_score = self._meta_prior.score_config(cfg)["total"]
                # Queue rank is still useful; prior adds a transferable signal.
                queue_position = 1.0 - idx / max(1, n)
                combined = 0.55 * queue_position + 0.45 * prior_score
                scored.append((combined, idx))
            scored.sort(key=lambda item: (-item[0], item[1]))
            self._meta_queue_order = [idx for _score, idx in scored]
        self._meta_ready = True
        self._publish_meta_audit()

    def _queue_candidate(self, index: int) -> dict:
        if self._meta_queue_order and index < len(self._meta_queue_order):
            original_index = int(self._meta_queue_order[index])
            cand = super()._queue_candidate(original_index)
            cfg = dict(cand.get("config") or {})
            prior = self._meta_prior.score_config(cfg) if self._meta_prior else {}
            cand["slot"] = f"MQ{index + 1}"
            cand.setdefault("detail", {}).update({
                "meta_queue_position": index,
                "original_queue_index": original_index,
                "meta_prior_score": float(prior.get("total", 0.0)),
                "meta_prior_family": float(prior.get("family_prior", 0.5)),
                "proposal": "meta_prior_queue",
            })
            return cand
        return super()._queue_candidate(index)

    def _propose_prior_candidate(self, seen: set[str]) -> Optional[dict]:
        if self._meta_prior is None:
            return None
        families = self._space_families()
        if not families:
            return None
        counts = family_counts(self._history_rows)
        total = max(1, sum(counts.values()))
        ranked = sorted(
            families,
            key=lambda f: -(
                self._meta_prior.family_score(f)
                - 0.08 * counts.get(f, 0) / total
            ),
        )
        for family in ranked[:4]:
            cfg = sample_family_config(self.cs, family)
            if cfg is None:
                continue
            fp = self._fingerprint(cfg)
            if fp in seen:
                continue
            seen.add(fp)
            score = self._meta_prior.score_config(cfg)
            return {
                "slot": f"MP{self._round_index}-1",
                "action": "META_PRIOR",
                "family": family,
                "round": self._round_index,
                "queue_index": None,
                "source_dataset": None,
                "config": dict(cfg),
                "fingerprint": fp,
                "detail": {
                    "proposal": "meta_prior",
                    "meta_prior_score": float(score["total"]),
                    "meta_prior_family": float(score["family_prior"]),
                    "meta_prior_parameter_bonus": float(score["parameter_bonus"]),
                },
            }
        return None

    def _start_round(self) -> None:
        super()._start_round()
        if not self._pending or self._meta_prior is None:
            return
        pending = self._pending
        seen = set(self._evaluated) | {
            str(p.get("fingerprint")) for p in pending
        }
        prior_candidate = self._propose_prior_candidate(seen)
        if prior_candidate is not None:
            # Replace the pending candidate with the lowest prior score, but
            # only when the KB proposal has a stronger prior score.
            scored = []
            for pos, item in enumerate(pending):
                cfg = dict(item.get("config") or {})
                s = self._meta_prior.score_config(cfg)["total"]
                scored.append((s, pos))
            scored.sort(key=lambda item: item[0])
            worst_score, worst_pos = scored[0]
            new_score = float(prior_candidate["detail"]["meta_prior_score"])
            if new_score >= worst_score - 1e-12:
                pending.pop(worst_pos)
                pending.insert(0, prior_candidate)
                self._meta_prior_used += 1
        for item in pending:
            cfg = dict(item.get("config") or {})
            score = self._meta_prior.score_config(cfg)["total"]
            item.setdefault("detail", {})["meta_prior_score"] = float(score)
        self._publish_meta_audit()

    def _update_stage2_diagnostics(self) -> None:
        super()._update_stage2_diagnostics()
        self._publish_meta_audit()

    def _publish_meta_audit(self) -> None:
        if self._meta_prior is None:
            return
        payload = {
            "prior": self._meta_prior.summary(),
            "queue_order": list(self._meta_queue_order or []),
            "meta_prior_used": int(self._meta_prior_used),
            "top_families": [
                {"family": fam, "score": float(score)}
                for fam, score in self._meta_prior.family_ranking()[:10]
            ],
        }
        try:
            self.diagnostics["meta_prior"] = payload
            if isinstance(self.recommendation, dict):
                self.recommendation["meta_prior"] = payload
        except Exception:  # noqa: BLE001
            pass
