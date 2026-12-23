"""Plain V11 entry point used by config-only branch-B variants.

The actual variant differences are supplied through the existing V11 CLI
``--set`` overrides (budget shape / knowledge-layer switches).  This class
does not change search behaviour itself; it only records the variant name in
diagnostics so audit files identify the configuration.
"""
from __future__ import annotations

import os

from .common import v11_base

Base = v11_base()


class V11ConfigV11(Base):
    """V11 with external configuration variations; no hard-coded search change."""

    PROTOTYPE_NAME = "v11_config"

    def _update_stage2_diagnostics(self) -> None:
        super()._update_stage2_diagnostics()
        try:
            payload = {
                "variant": os.environ.get("V12_VARIANT_NAME", "v11_config"),
                "note": "plain V11 class; variant differences come from --set overrides",
            }
            diagnostics = getattr(self, "diagnostics", None)
            if isinstance(diagnostics, dict):
                diagnostics["v11_variant"] = payload
            recommendation = getattr(self, "recommendation", None)
            if isinstance(recommendation, dict):
                recommendation["v11_variant"] = payload
        except Exception:  # noqa: BLE001
            pass
