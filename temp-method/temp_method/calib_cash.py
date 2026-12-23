"""CalibCASH prototype: reliability-calibrated family bandit + local refinement.

This V11 subclass adds three executable mechanisms without touching V11 core:
  1. a Beta-Bernoulli reliability tracker for (family, action) proposals,
     estimated from whether a trial produced a new best validation loss;
  2. a family-level UCB/min-trial allocator that forces exploration of
     under-tried families (e.g. adaboost, libsvm_svc, mlp);
  3. a local mutation slot around the best configuration on alternating rounds.

The prototype is intentionally small and deterministic.  It can be evaluated
by running a copied V11 CLI through ``temp-method/run_prototype.py``.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .common import (
    family_counts,
    relative_improvement,
    sample_family_config,
    v11_base,
)
from .knowledge import KnowledgePrior

ACTIONS = ("LLM", "LLM_REPAIR", "QUEUE", "CALIB_FAMILY_BANDIT", "CALIB_LOCAL")


class ReliabilityTracker:
    """Discounted Beta-Bernoulli reliability per (family, action)."""

    def __init__(self, decay: float = 0.985, prior_strength: float = 2.0):
        self.decay = float(decay)
        self.prior_strength = float(prior_strength)
        self._stats: Dict[Tuple[str, str], List[float]] = {}

    def update(self, family: str, action: str, improved: bool, weight: float = 1.0) -> None:
        key = (str(family or "unknown"), str(action or "unknown"))
        alpha, beta = self._stats.get(key, [self.prior_strength * 0.5, self.prior_strength * 0.5])
        alpha *= self.decay
        beta *= self.decay
        if improved:
            alpha += float(weight)
        else:
            beta += float(weight)
        self._stats[key] = [alpha, beta]

    def reliability(self, family: str, action: str) -> float:
        key = (str(family or "unknown"), str(action or "unknown"))
        alpha, beta = self._stats.get(key, [self.prior_strength * 0.5, self.prior_strength * 0.5])
        return float(alpha / max(1e-12, alpha + beta))

    def family_reliability(self, family: str) -> float:
        vals = [alpha / max(1e-12, alpha + beta)
                for (fam, _act), (alpha, beta) in self._stats.items()
                if fam == str(family)]
        return float(np.mean(vals)) if vals else 0.5

    def snapshot(self) -> Dict[str, Any]:
        rows = []
        for (fam, act), (alpha, beta) in sorted(self._stats.items()):
            rows.append({
                "family": fam, "action": act,
                "reliability": float(alpha / max(1e-12, alpha + beta)),
                "alpha": float(alpha), "beta": float(beta),
            })
        return {"pairs": rows}


class FamilyBandit:
    """UCB family allocator with a minimum-trial exploration floor."""

    def __init__(self, families: Sequence[str], prior: Optional[KnowledgePrior] = None,
                 min_trials: int = 3, ucb_c: float = 0.7):
        self.families = sorted({str(f) for f in families})
        self.prior = prior
        self.min_trials = int(min_trials)
        self.ucb_c = float(ucb_c)
        self.counts: Dict[str, int] = {f: 0 for f in self.families}
        self.rewards: Dict[str, float] = {f: 0.0 for f in self.families}

    def record(self, family: str, reward: float) -> None:
        fam = str(family or "unknown")
        if fam not in self.counts:
            self.counts[fam] = 0
            self.rewards[fam] = 0.0
        self.counts[fam] += 1
        self.rewards[fam] += float(max(0.0, reward))

    def choose(self, preferred_exploration: int = 2) -> Optional[str]:
        if not self.families:
            return None
        # 1) Exploration floor for under-tried families.
        under = [(self.counts.get(f, 0), f) for f in self.families
                 if self.counts.get(f, 0) < self.min_trials]
        if under:
            under.sort(key=lambda item: (item[0], -(
                self.prior.family_score(item[1]) if self.prior is not None else 0.5
            ), item[1]))
            return under[0][1]
        total = max(1, sum(self.counts.values()))
        best_family = None
        best_score = -float("inf")
        for fam in self.families:
            n = max(1, self.counts.get(fam, 0))
            mean = self.rewards.get(fam, 0.0) / n
            bonus = self.ucb_c * np.sqrt(np.log(total + 2.0) / n)
            prior_bonus = 0.25 * (self.prior.family_score(fam) if self.prior is not None else 0.5)
            score = mean + bonus + prior_bonus
            if score > best_score:
                best_score = score
                best_family = fam
        return best_family

    def snapshot(self) -> Dict[str, Any]:
        return {"counts": dict(self.counts), "rewards": dict(self.rewards)}


Base = v11_base()


class CalibCASHV11(Base):
    """V11 prototype with reliability calibration + family bandit + local slot."""

    PROTOTYPE_NAME = "calib_cash"

    def __post_init__(self):
        super().__post_init__()
        self._calib_tracker: Optional[ReliabilityTracker] = None
        self._calib_bandit: Optional[FamilyBandit] = None
        self._calib_prior: Optional[KnowledgePrior] = None
        self._calib_ready = False
        self._calib_log: List[Dict[str, Any]] = []

    def _space_families(self) -> List[str]:
        try:
            return [str(c) for c in self.cs["__choice__"].choices]
        except Exception:  # noqa: BLE001
            return []

    def _ensure_stage2(self) -> None:
        super()._ensure_stage2()
        if self._calib_ready:
            return
        self._calib_prior = KnowledgePrior.get(self.exp_config.task_type)
        self._calib_tracker = ReliabilityTracker()
        self._calib_bandit = FamilyBandit(
            self._space_families(), prior=self._calib_prior,
            min_trials=3, ucb_c=0.7,
        )
        self._calib_ready = True
        self._publish_calib_audit()

    def _make_candidate(self, config: Mapping[str, Any], action: str,
                        detail: Optional[Dict[str, Any]] = None) -> Optional[dict]:
        config = dict(config)
        fp = self._fingerprint(config)
        if fp in self._evaluated:
            return None
        if fp in {str(p.get("fingerprint")) for p in self._pending}:
            return None
        payload = {"proposal": action}
        if detail:
            payload.update(detail)
        return {
            "slot": f"CAL{self._round_index}-{len(self._pending) + 1}",
            "action": action,
            "family": self._lookup(config),
            "round": self._round_index,
            "queue_index": None,
            "source_dataset": None,
            "config": config,
            "fingerprint": fp,
            "detail": payload,
        }

    def _start_round(self) -> None:
        super()._start_round()
        if not self._pending or self._calib_bandit is None:
            return
        pending = self._pending
        round_idx = int(self._round_index)

        # (a) Local refinement around the incumbent on alternating rounds.
        if round_idx % 2 == 0:
            seen = set(self._evaluated) | {
                str(p.get("fingerprint")) for p in pending
            }
            local = self._local_candidate(seen, round_idx)
            if local is not None:
                local["action"] = "CALIB_LOCAL"
                local["slot"] = f"CAL{round_idx}-L"
                local.setdefault("detail", {})["proposal"] = "local_mutate"
                pending.pop()
                pending.insert(0, local)

        # (b) Family-bandit candidate (always keeps slot count unchanged).
        family = self._calib_bandit.choose()
        if family:
            seen = set(self._evaluated) | {
                str(p.get("fingerprint")) for p in pending
            }
            # Try a few samples to avoid an immediate duplicate.
            candidate = None
            for _ in range(8):
                cfg = sample_family_config(self.cs, family)
                if cfg is None:
                    break
                candidate = self._make_candidate(
                    cfg, "CALIB_FAMILY_BANDIT",
                    {"calib_family": family,
                     "prior_score": self._calib_prior.family_score(family)
                     if self._calib_prior else 0.5},
                )
                if candidate is not None:
                    break
            if candidate is not None:
                pending.pop()
                pending.insert(0, candidate)

        for item in pending:
            item.setdefault("detail", {})["calib_round"] = round_idx
        self._calib_log.append({
            "round": round_idx,
            "bandit_family": family,
            "bandit_counts": dict(self._calib_bandit.counts),
        })
        self._publish_calib_audit()

    def tell(self, info, value, save: bool = True) -> None:
        candidate = self._inflight
        old_best = self._best.get("cost") if getattr(self, "_best", None) else None
        super().tell(info, value, save=save)
        if candidate is None or self._calib_tracker is None:
            return
        new_best = self._best.get("cost") if getattr(self, "_best", None) else None
        improved = bool(
            old_best is not None and new_best is not None
            and np.isfinite(float(old_best)) and np.isfinite(float(new_best))
            and float(new_best) < float(old_best) - 1e-12
        )
        reward = relative_improvement(old_best, new_best) if new_best is not None else 0.0
        family = str(candidate.get("family") or "unknown")
        action = str(candidate.get("action") or "unknown")
        self._calib_tracker.update(family, action, improved)
        if self._calib_bandit is not None:
            self._calib_bandit.record(family, reward)
        try:
            detail = candidate.setdefault("detail", {})
            detail["calib_improved"] = improved
            detail["calib_reward"] = float(reward)
        except Exception:  # noqa: BLE001
            pass
        self._publish_calib_audit()

    def _publish_calib_audit(self) -> None:
        if self._calib_tracker is None or self._calib_bandit is None:
            return
        payload = {
            "tracker": self._calib_tracker.snapshot(),
            "bandit": self._calib_bandit.snapshot(),
            "rounds": list(self._calib_log[-30:]),
        }
        try:
            self.diagnostics["calib_cash"] = payload
            if isinstance(self.recommendation, dict):
                self.recommendation["calib_cash"] = payload
        except Exception:  # noqa: BLE001
            pass
