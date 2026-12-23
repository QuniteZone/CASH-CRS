"""PromptPortfolio-CASH: phase-aware portfolio instructions inside V11's LLM prompt.

No candidate is replaced post hoc.  Instead, before each V11 LLM round, the
fixed portfolio paragraph of the user prompt is adapted to the current phase
and tried-family state:
  * early rounds: slightly more exploration (2 exploit / 3 explore, include an
    untried family if one exists);
  * middle rounds: 3 exploit / 2 explore with at least one local variation of
    the current best family;
  * late rounds: 4 exploit / 1 explore to concentrate on improving validation
    loss near the end of the budget.

The hook only wraps ``generate_round`` during one ``_start_round`` call and
restores it in ``finally``.
"""
from __future__ import annotations

import importlib
import re
from typing import Any, List, Optional

from .common import v11_base

Base = v11_base()
_ORIGINAL_PARAGRAPH = (
    "At least 3 of the 5 should be used to improve the family with the best "
    "historical performance; at most 2 may try other families. Do not "
    "sacrifice quality just to cover more families."
)


class PromptPortfolioCASHV11(Base):
    PROTOTYPE_NAME = "prompt_portfolio"

    def __post_init__(self):
        super().__post_init__()
        self._portfolio_directives: List[str] = []

    def _all_families(self) -> List[str]:
        try:
            return [str(c) for c in self.cs["__choice__"].choices]
        except Exception:  # noqa: BLE001
            return []

    def _best_row(self) -> Optional[dict]:
        rows = [r for r in getattr(self, "_history_rows", [])
                if str(r.get("status") or "SUCCESS").upper() == "SUCCESS"
                and r.get("cost") is not None]
        if not rows:
            return None
        try:
            return min(rows, key=self._selection_key)
        except Exception:  # noqa: BLE001
            return None

    def _directive(self, round_no: int) -> str:
        settings = getattr(self, "_stage2_options", {}) or {}
        n_rounds = max(1, int(settings.get("n_rounds", 14) or 14))
        rows = getattr(self, "_history_rows", []) or []
        tried = {str(r.get("family") or "") for r in rows if r.get("family")}
        all_f = self._all_families()
        untried = [f for f in all_f if f not in tried]
        best = self._best_row()
        best_family = str(best.get("family")) if best else "(unknown)"
        base_sentence = ""
        if round_no <= max(1, n_rounds // 3):
            base_sentence = (
                "Among the 5 proposals, use about 2 to improve the best historical "
                "family and about 3 to try other families; if an untried family "
                "exists, include at least one proposal from an untried family."
            )
        elif round_no >= n_rounds - max(1, n_rounds // 3) + 1:
            base_sentence = (
                "Among the 5 proposals, use about 4 to improve the best historical "
                "family and at most 1 from another family; prioritize beating the "
                "current best validation loss."
            )
        else:
            base_sentence = (
                "Among the 5 proposals, use about 3 to improve the best historical "
                "family and about 2 to try other families; include at least one "
                "local variation of the current best family configuration."
            )
        extra = f" Current best family: {best_family}."
        if untried:
            extra += " Untried families: " + ", ".join(untried[:8]) + "."
        return base_sentence + extra

    def _adapt_user_prompt(self, user: str, round_no: int) -> str:
        directive = self._directive(round_no)
        self._portfolio_directives.append(f"round {round_no}: {directive}")
        if _ORIGINAL_PARAGRAPH in user:
            return user.replace(_ORIGINAL_PARAGRAPH, directive, 1)
        # Fallback: prepend a clearly delimited directive if V11 prompt changed.
        return ("PORTFOLIO DIRECTIVE: " + directive + "\n\n" + user)

    def _start_round(self) -> None:
        v11mod = importlib.import_module("baselines.hpo.CASH-CRS-KAMG-v11")
        generate_module = getattr(v11mod, "generate_module", None)
        if generate_module is None:
            super()._start_round()
            return
        original_generate_round = generate_module.generate_round
        round_no = int(getattr(self, "_round_index", 0)) + 1

        def wrapped_generate_round(*pargs, **kwargs):
            if "user" in kwargs and isinstance(kwargs["user"], str):
                kwargs["user"] = self._adapt_user_prompt(kwargs["user"], round_no)
            elif len(pargs) >= 2 and isinstance(pargs[1], str):
                pargs = list(pargs)
                pargs[1] = self._adapt_user_prompt(pargs[1], round_no)
                pargs = tuple(pargs)
            return original_generate_round(*pargs, **kwargs)

        generate_module.generate_round = wrapped_generate_round
        try:
            super()._start_round()
        finally:
            generate_module.generate_round = original_generate_round
            self._publish_portfolio_audit()

    def _publish_portfolio_audit(self) -> None:
        try:
            payload = {"directives": list(self._portfolio_directives)}
            diagnostics = getattr(self, "diagnostics", None)
            if isinstance(diagnostics, dict):
                diagnostics["prompt_portfolio"] = payload
            recommendation = getattr(self, "recommendation", None)
            if isinstance(recommendation, dict):
                recommendation["prompt_portfolio"] = payload
        except Exception:  # noqa: BLE001
            pass

    def _update_stage2_diagnostics(self) -> None:
        super()._update_stage2_diagnostics()
        self._publish_portfolio_audit()
