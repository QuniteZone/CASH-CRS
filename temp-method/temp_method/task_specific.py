"""Classification/regression task-specific V11 variants.

These prototypes keep the V11 search loop untouched for regression and test
classification-only decision/selection policies, using the runner's existing
``selection_policy`` hook (the same hook QG-CASH v2 uses for 1-SE/log-loss
selection).  No V11/Methods/Config source is modified.
"""
from __future__ import annotations

from .common import v11_base

Base = v11_base()


class ClsLoglossCASHV11(Base):
    """Classification: pick validation argmin by log-loss (proper scoring rule).

    Regression: identical to V11 (runner ignores the classification-only rule).
    """

    PROTOTYPE_NAME = "cls_logloss"

    def selection_policy(self):
        return {
            "rule": "logloss_first",
            "note": "classification-only; regression keeps V11 loss_first",
        }


class ClsOnesCASHV11(Base):
    """Classification: 1-SE + log-loss tie-break; regression: V11 default."""

    PROTOTYPE_NAME = "cls_ones"

    def selection_policy(self):
        return {
            "rule": "one_se",
            "note": "classification-only one-SE band with log-loss tie-break",
        }


class ClsFamilywideOnesCASHV11(Base):
    """Classification: familywide terrain/rule view + 1-SE selection; regression V11.

    For classification only, expand the KB/terrain rendering breadth
    (max_families=5, explore_slots=2, rule_max_rendered=24) and select with
    1-SE + log-loss tie-break.  Regression returns the exact V11 settings and
    default loss_first selection.
    """

    PROTOTYPE_NAME = "cls_familywide_ones"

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

    def selection_policy(self):
        try:
            task = str(getattr(self.exp_config, "task_type", "classification"))
        except Exception:  # noqa: BLE001
            task = "classification"
        if task == "classification":
            return {
                "rule": "one_se",
                "note": "classification familywide + one-SE/log-loss selection",
            }
        return {"rule": "loss_first"}


class ClsFamilywideCASHV11(Base):
    """Classification-only wider family/rule rendering; regression is exact V11.

    Unlike the batch-1 global override (which also changed regression prompts),
    this class changes only classification ``_stage2_settings`` and leaves
    regression settings and selection identical to V11.
    """

    PROTOTYPE_NAME = "cls_familywide"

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


class ClsSlotsCASHV11(Base):
    """Classification-only V11 built-in ``slots`` prompt variant; regression V11.

    The slots prompt uses the explicit E1/E2/X1/S1/R1 slot plan plus
    programmatic reflection and disables KB/terrain blocks (V11's built-in
    ``prompt_variant=slots`` path).  Regression keeps the exact V11 defaults.
    """

    PROTOTYPE_NAME = "cls_slots"

    def _stage2_settings(self):
        settings = super()._stage2_settings()
        try:
            task = str(getattr(self.exp_config, "task_type", "classification"))
        except Exception:  # noqa: BLE001
            task = "classification"
        if task == "classification":
            settings = dict(settings)
            settings["prompt_variant"] = "slots"
        return settings


class ClsFamilywideThreshCASHV11(Base):
    """Classification-only familywide search (+ optional threshold posthoc).

    Inherits the threshold selection_policy hook from ClsThresholdCASHV11.
    """

    PROTOTYPE_NAME = "cls_familywide_thresh"
    POSTHOC_HOOK = "classification_threshold"

    def selection_policy(self):
        from .posthoc_cash import request_final_posthoc
        if str(getattr(self.exp_config, "task_type", "classification")) == "classification":
            request_final_posthoc({"hook": "classification_threshold", "folds": 5})
        return None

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
