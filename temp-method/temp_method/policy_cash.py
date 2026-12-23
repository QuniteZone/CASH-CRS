"""PolicyCASH prototype: a lightweight online process-reward search controller.

The controller observes compact search-state features and selects one of four
meta-actions each round:
    0. llm_default       keep the V11 LLM batch unchanged
    1. local_mutate      replace one slot with a local mutation of the best config
    2. explore_family    replace one slot with a sample from an under-tried family
    3. prior_family      replace one slot with a sample from the KB prior family

A contextual LinUCB policy learns online from per-step validation-loss
improvements (process reward).  This is a feasibility prototype, not a final
RL implementation: it keeps Qwen frozen, needs no extra LLM calls, and is
strictly contained in a V11 subclass used only by temp-method/run_prototype.py.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .common import (
    config_fingerprint,
    family_counts,
    relative_improvement,
    sample_family_config,
    selection_key,
    v11_base,
)
from .knowledge import KnowledgePrior

ACTIONS = ("llm_default", "local_mutate", "explore_family", "prior_family")


def make_state_features(
    rows: Sequence[Mapping[str, Any]],
    *,
    budget: int,
    task_type: str,
    round_index: int,
) -> np.ndarray:
    """Compact state vector (d=6) for the online controller."""
    budget = max(1, int(budget))
    valid = [float(r["cost"]) for r in rows
             if r.get("cost") is not None and np.isfinite(float(r.get("cost", np.inf)))]
    first_cost = None
    for r in rows:
        c = r.get("cost")
        if c is not None and np.isfinite(float(c)):
            first_cost = float(c)
            break
    best_cost = min(valid) if valid else float("inf")
    progress = len(rows) / budget
    if first_cost is not None and np.isfinite(best_cost) and abs(first_cost) > 1e-15:
        gain = float(np.clip((first_cost - best_cost) / abs(first_cost), -2.0, 2.0))
    else:
        gain = 0.0
    recent = rows[-10:]
    recent_costs = [float(r["cost"]) for r in recent
                    if r.get("cost") is not None and np.isfinite(float(r.get("cost", np.inf)))]
    if len(recent_costs) >= 2:
        recent_gain = float(np.clip((recent_costs[0] - recent_costs[-1]) /
                                    max(1e-12, abs(recent_costs[0])), -1.0, 1.0))
    else:
        recent_gain = 0.0
    counts = family_counts(rows)
    coverage = len(counts) / 8.0
    # effective sample concentration: 1 - Herfindahl (higher = more diverse)
    total = max(1, sum(counts.values()))
    diversity = 1.0 - sum((v / total) ** 2 for v in counts.values())
    round_frac = min(1.0, max(0.0, float(round_index) / 14.0))
    return np.asarray([
        progress, gain, recent_gain, float(np.clip(coverage, 0.0, 1.0)),
        float(np.clip(diversity, 0.0, 1.0)), round_frac,
    ], dtype=float)


class PolicyController:
    """Small contextual LinUCB controller with process-level rewards."""

    def __init__(self, actions: Sequence[str] = ACTIONS, dim: int = 6,
                 alpha: float = 0.6, seed: int = 42):
        self.actions = list(actions)
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.rng = np.random.default_rng(int(seed))
        self.A = {a: np.eye(self.dim) for a in self.actions}
        self.b = {a: np.zeros(self.dim, dtype=float) for a in self.actions}
        self.counts = {a: 0 for a in self.actions}
        self.rewards = {a: 0.0 for a in self.actions}
        # Warm-start the default LLM action with a mild optimistic prior.
        self.rewards["llm_default"] = 0.05
        self.counts["llm_default"] = 0

    def choose(self, state: np.ndarray) -> Tuple[str, np.ndarray]:
        x = np.asarray(state, dtype=float).reshape(-1)
        if x.size < self.dim:
            x = np.pad(x, (0, self.dim - x.size))
        best_action = self.actions[0]
        best_score = -float("inf")
        for action in self.actions:
            a_inv = np.linalg.inv(self.A[action])
            theta = a_inv @ self.b[action]
            mean = float(theta @ x)
            bonus = self.alpha * float(np.sqrt(max(0.0, x @ a_inv @ x)))
            score = mean + bonus
            # Tiny optimistic bonus for actions with very few observations.
            if self.counts[action] == 0:
                score += 0.03
            if score > best_score:
                best_score = score
                best_action = action
        return best_action, x

    def update(self, action: str, state: np.ndarray, reward: float) -> None:
        if action not in self.A:
            return
        x = np.asarray(state, dtype=float).reshape(-1)
        if x.size < self.dim:
            x = np.pad(x, (0, self.dim - x.size))
        x = x[:self.dim]
        r = float(np.clip(reward, -1.0, 2.0))
        self.A[action] += np.outer(x, x)
        self.b[action] += r * x
        self.counts[action] += 1
        self.rewards[action] += r

    def snapshot(self) -> Dict[str, Any]:
        return {
            "actions": list(self.actions),
            "counts": dict(self.counts),
            "mean_rewards": {
                a: float(self.rewards[a] / self.counts[a]) if self.counts[a] else 0.0
                for a in self.actions
            },
            "alpha": self.alpha,
        }


Base = v11_base()


class PolicyCASHV11(Base):
    """V11 subclass with a lightweight process-reward policy over slots."""

    PROTOTYPE_NAME = "policy_cash"

    def __post_init__(self):
        super().__post_init__()
        self._policy_controller: Optional[PolicyController] = None
        self._policy_pending_meta: Dict[str, Tuple[str, np.ndarray]] = {}
        self._policy_decision_log: List[Dict[str, Any]] = []
        self._policy_ready = False

    def _ensure_stage2(self) -> None:
        super()._ensure_stage2()
        if self._policy_ready:
            return
        self._policy_controller = PolicyController(actions=ACTIONS, dim=6, alpha=0.6)
        self._policy_ready = True
        self._publish_policy_audit()

    def _space_families(self) -> List[str]:
        try:
            return [str(c) for c in self.cs["__choice__"].choices]
        except Exception:  # noqa: BLE001
            return []

    def _make_policy_candidate(self, config: Mapping[str, Any], action: str,
                               detail: Optional[Dict[str, Any]] = None) -> Optional[dict]:
        config = dict(config)
        fp = self._fingerprint(config)
        if fp in self._evaluated:
            return None
        existing = {str(p.get("fingerprint")) for p in self._pending}
        if fp in existing:
            return None
        detail_payload = {"policy_action": action, "proposal": action}
        if detail:
            detail_payload.update(detail)
        return {
            "slot": f"POL{self._round_index}-{len(self._pending) + 1}",
            "action": action.upper(),
            "family": self._lookup(config),
            "round": self._round_index,
            "queue_index": None,
            "source_dataset": None,
            "config": config,
            "fingerprint": fp,
            "detail": detail_payload,
        }

    def _choose_under_tried_family(self) -> Optional[str]:
        families = self._space_families()
        if not families:
            return None
        counts = family_counts(self._history_rows)
        prior = KnowledgePrior.get(self.exp_config.task_type)
        # Prefer families with the lowest trial count; break ties by KB prior.
        families.sort(key=lambda f: (counts.get(f, 0), -prior.family_score(f), f))
        return families[0]

    def _choose_prior_family(self) -> Optional[str]:
        families = self._space_families()
        if not families:
            return None
        counts = family_counts(self._history_rows)
        prior = KnowledgePrior.get(self.exp_config.task_type)
        # Prior score minus a mild novelty penalty for already heavily tried families.
        total = max(1, sum(counts.values()))
        ranked = sorted(
            families,
            key=lambda f: -(prior.family_score(f) - 0.15 * counts.get(f, 0) / total),
        )
        return ranked[0] if ranked else None

    def _start_round(self) -> None:
        # Parent appends this round's candidates to self._pending (which was empty).
        super()._start_round()
        if not self._pending or self._policy_controller is None:
            return
        state = make_state_features(
            self._history_rows,
            budget=int(self.exp_config.max_iterations),
            task_type=self.exp_config.task_type,
            round_index=self._round_index,
        )
        action, feat = self._policy_controller.choose(state)
        selected_action = "llm_default"
        candidate: Optional[dict] = None
        seen = set(self._evaluated) | {
            str(p.get("fingerprint")) for p in self._pending
        }
        if action == "local_mutate":
            local = self._local_candidate(seen, self._round_index)
            if local is not None:
                candidate = local
                candidate["action"] = "POLICY_LOCAL"
                candidate["slot"] = f"POL{self._round_index}-L"
                candidate.setdefault("detail", {})["proposal"] = "local_mutate"
                selected_action = "local_mutate"
        elif action == "explore_family":
            family = self._choose_under_tried_family()
            if family:
                cfg = sample_family_config(self.cs, family)
                if cfg is not None:
                    candidate = self._make_policy_candidate(
                        cfg, "POLICY_EXPLORE",
                        {"policy_target_family": family, "proposal": "explore_family"},
                    )
                    if candidate is not None:
                        selected_action = "explore_family"
        elif action == "prior_family":
            family = self._choose_prior_family()
            if family:
                cfg = sample_family_config(self.cs, family)
                if cfg is not None:
                    prior = KnowledgePrior.get(self.exp_config.task_type)
                    candidate = self._make_policy_candidate(
                        cfg, "POLICY_PRIOR",
                        {"policy_target_family": family,
                         "meta_prior_score": prior.score_config(cfg)["total"],
                         "proposal": "prior_family"},
                    )
                    if candidate is not None:
                        selected_action = "prior_family"
        if candidate is not None:
            # Keep exactly the same number of slots: replace the last candidate
            # and evaluate the policy intervention first in this round.
            self._pending.pop()
            self._pending.insert(0, candidate)

        # Tag the first pending candidate (the policy intervention or the first
        # LLM candidate) for a single process-reward update.
        first = self._pending[0]
        first_fp = str(first.get("fingerprint") or "")
        if first_fp:
            self._policy_pending_meta[first_fp] = (selected_action, feat)
        for item in self._pending:
            detail = item.setdefault("detail", {})
            detail["policy_action"] = selected_action
        self._policy_decision_log.append({
            "round": self._round_index,
            "action": selected_action,
            "features": [float(x) for x in feat],
        })
        self._publish_policy_audit()

    def tell(self, info, value, save: bool = True) -> None:
        candidate = self._inflight
        old_best = None
        if getattr(self, "_best", None):
            old_best = self._best.get("cost")
        super().tell(info, value, save=save)
        if candidate is not None and self._policy_controller is not None:
            fp = str(candidate.get("fingerprint") or "")
            meta = self._policy_pending_meta.pop(fp, None)
            if meta is not None:
                action, feat = meta
                new_best = (self._best or {}).get("cost")
                reward = relative_improvement(old_best, new_best) if new_best is not None else 0.0
                self._policy_controller.update(action, feat, reward)
                self._publish_policy_audit()

    def _publish_policy_audit(self) -> None:
        if self._policy_controller is None:
            return
        payload = self._policy_controller.snapshot()
        payload["decisions"] = list(self._policy_decision_log[-30:])
        try:
            self.diagnostics["policy_cash"] = payload
            if isinstance(self.recommendation, dict):
                self.recommendation["policy_cash"] = payload
        except Exception:  # noqa: BLE001
            pass
