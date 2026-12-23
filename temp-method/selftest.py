#!/usr/bin/env python
"""CPU-only synthetic self-test for the five prototypes (no qwen, no runs)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from temp_method.common import (  # noqa: E402
    config_fingerprint, ensure_shared_path, sample_family_config, v11_base,
)
from temp_method.knowledge import KnowledgePrior  # noqa: E402
from temp_method.selection_cash import (  # noqa: E402
    SelectionCASH, TrialRecord,
)
from temp_method.policy_cash import PolicyController, make_state_features  # noqa: E402
from temp_method.calib_cash import FamilyBandit, ReliabilityTracker  # noqa: E402
from temp_method.opencash import (  # noqa: E402
    OpenCASHPlanner, PipelineSpec, apply_pipeline,
)


def test_knowledge():
    prior = KnowledgePrior.get("classification")
    summary = prior.summary()
    assert summary["n_families_with_prior"] > 0
    assert summary["n_rules"] > 0
    top = prior.family_ranking()[:3]
    assert top and all(0 <= score <= 1 for _f, score in top)
    print("PASS knowledge", summary["n_families_with_prior"], "families;",
          summary["n_rules"], "rules; top:", top[:3])


def test_selection():
    rng = np.random.default_rng(7)
    records = [
        TrialRecord(1, "catboost", {"__choice__": "catboost"}, 0.10),
        TrialRecord(2, "lightgbm", {"__choice__": "lightgbm"}, 0.101),
        TrialRecord(3, "mlp", {"__choice__": "mlp"}, 0.12),
        TrialRecord(4, "catboost", {"__choice__": "catboost"}, 0.2),
    ]
    selector = SelectionCASH(top_k=2, n_bootstrap=5, seed=1)
    decision = selector.select(records)
    assert decision.primary.trial in {1, 2}
    assert len(decision.selected) == 2
    # synthetic predictions: model 1 is best on validation
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    preds = {
        1: np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.3, 0.85, 0.25]),
        2: np.array([0.4, 0.6, 0.9, 0.5, 0.8, 0.4, 0.7, 0.5]),
        3: np.array([0.5, 0.4, 0.6, 0.5, 0.5, 0.6, 0.5, 0.4]),
    }
    ens = selector.greedy_ensemble(preds, y, metric="accuracy", max_models=2)
    assert ens["weights"]
    combined = selector.combine_predictions(preds, ens["weights"], task_type="classification")
    assert combined.shape == preds[1].shape
    print("PASS selection", decision.to_dict(), ens)


def test_policy():
    rows = [{"cost": 0.2, "family": "catboost", "status": "SUCCESS"},
            {"cost": 0.15, "family": "lightgbm", "status": "SUCCESS"},
            {"cost": None, "family": "mlp", "status": "CRASHED"}]
    feat = make_state_features(rows, budget=100, task_type="classification", round_index=2)
    assert feat.shape == (6,)
    ctl = PolicyController(seed=3)
    action, x = ctl.choose(feat)
    assert action in ctl.actions
    ctl.update(action, x, 0.1)
    assert ctl.counts[action] == 1
    print("PASS policy", action, feat.round(3).tolist())


def test_calib():
    families = ["catboost", "lightgbm", "adaboost", "mlp"]
    bandit = FamilyBandit(families, min_trials=2)
    picked = []
    for _ in range(4):
        fam = bandit.choose()
        picked.append(fam)
        bandit.record(fam, 0.0)
    assert set(picked) == set(families)
    bandit.record("adaboost", 0.1)
    tracker = ReliabilityTracker()
    tracker.update("adaboost", "LLM", True)
    assert tracker.reliability("adaboost", "LLM") > 0.5
    print("PASS calib", picked, tracker.reliability("adaboost", "LLM"))


def test_opencash():
    rng = np.random.default_rng(11)
    Xtr = rng.normal(size=(180, 24))
    Xva = rng.normal(size=(60, 24))
    ytr = (Xtr[:, 0] + 0.5 * Xtr[:, 1] > 0).astype(int)
    yva = (Xva[:, 0] + 0.5 * Xva[:, 1] > 0).astype(int)
    specs = [
        PipelineSpec(("identity",)),
        PipelineSpec(("variance_filter",)),
        PipelineSpec(("select_k_best",), ratio=0.5),
        PipelineSpec(("quantile_transform",)),
    ]
    for spec in specs:
        Xt, Xv, audit = apply_pipeline(spec, Xtr, ytr, Xva, yva,
                                       task_type="classification", seed=42)
        assert Xt.shape[0] == 180 and Xv.shape[0] == 60
        assert Xt.shape[1] == Xv.shape[1] and Xt.shape[1] >= 1
        assert np.isfinite(Xt).all() and np.isfinite(Xv).all()
    planner = OpenCASHPlanner.choose(task_type="classification", n_rows=180,
                                     n_features=24, skew=0.1)
    assert isinstance(planner, PipelineSpec)
    print("PASS opencash", planner.to_dict())


def test_import_prototypes():
    classes = []
    from temp_method.metaprior_cash import MetaPriorCASHV11
    from temp_method.policy_cash import PolicyCASHV11
    from temp_method.calib_cash import CalibCASHV11
    from temp_method.opencash import OpenCASHV11
    base = v11_base()
    for cls in (MetaPriorCASHV11, PolicyCASHV11, CalibCASHV11, OpenCASHV11):
        assert issubclass(cls, base), cls.__name__
        classes.append(cls.__name__)
    print("PASS imports/subclasses", classes)


if __name__ == "__main__":
    test_knowledge()
    test_selection()
    test_policy()
    test_calib()
    test_opencash()
    test_import_prototypes()
    print("\nALL SELFTESTS PASSED (no qwen calls, no benchmark experiment run)")
