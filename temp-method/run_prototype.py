#!/usr/bin/env python
"""Run ONE dataset/seed of a candidate prototype through the existing V11 runner.

This is an opt-in, copy-free hook: it monkey-patches ``load_hpo_method`` inside
``baselines.evaluation.runner`` so that the existing V11 CLI/config/runner is
used, but the optimizer class is one of the five temp-method prototypes.
Nothing under ``Methods/`` or ``Config/`` is modified.

Usage (do NOT run full screens until approved):
  python temp-method/run_prototype.py --prototype policy_cash \
      --dataset scene_312 --seed 42 --max-iterations 100 \
      --output-dir /tmp/proto_out --profile cash_crs_kamg_v11 \
      --set paths.logs_dir=/tmp/proto_out/logs --set paths.prompts_dir=/tmp/proto_out/prompts

For SelectionCASH (post-hoc / offline):
  python temp-method/run_prototype.py --prototype selection \
      --history path/to/history.csv.gz
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from temp_method.common import PROJECT_ROOT, ensure_shared_path  # noqa: E402
ensure_shared_path()


def _prototype_classes():
    from temp_method.metaprior_cash import MetaPriorCASHV11
    from temp_method.policy_cash import PolicyCASHV11
    from temp_method.calib_cash import CalibCASHV11
    from temp_method.opencash import OpenCASHV11
    from temp_method.v11_variant import V11ConfigV11
    from temp_method.prompt_portfolio import PromptPortfolioCASHV11
    from temp_method.task_specific import (
        ClsLoglossCASHV11, ClsOnesCASHV11, ClsFamilywideOnesCASHV11,
        ClsFamilywideCASHV11, ClsSlotsCASHV11, ClsFamilywideThreshCASHV11,
    )
    from temp_method.posthoc_cash import ClsThresholdCASHV11
    from temp_method.skip_cash import (
        SkipCASHV11, SkipFamilywideCASHV11, SkipClsOnesCASHV11,
    )
    return {
        "metaprior_cash": MetaPriorCASHV11,
        "policy_cash": PolicyCASHV11,
        "calib_cash": CalibCASHV11,
        "opencash": OpenCASHV11,
        "v11_config": V11ConfigV11,
        "prompt_portfolio": PromptPortfolioCASHV11,
        "cls_logloss": ClsLoglossCASHV11,
        "cls_ones": ClsOnesCASHV11,
        "cls_familywide_ones": ClsFamilywideOnesCASHV11,
        "cls_familywide": ClsFamilywideCASHV11,
        "cls_slots": ClsSlotsCASHV11,
        "cls_thresh": ClsThresholdCASHV11,
        "cls_familywide_thresh": ClsFamilywideThreshCASHV11,
        "skip_cash": SkipCASHV11,
        "skip_familywide": SkipFamilywideCASHV11,
        "skip_cls_ones": SkipClsOnesCASHV11,
    }


def run_selection_offline(args: argparse.Namespace) -> int:
    from temp_method.selection_cash import SelectionCASH, load_history_records
    records = load_history_records(args.history)
    selector = SelectionCASH(top_k=args.top_k, n_bootstrap=args.n_bootstrap,
                             lcb_beta=args.lcb_beta, seed=args.seed)
    decision = selector.select(records)
    print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
    return 0


def run_search_prototype(args: argparse.Namespace) -> int:
    from baselines.core.config import run_method_cli, canonical_method_name
    import baselines.evaluation.runner as runner_mod
    classes = _prototype_classes()
    proto = args.prototype
    cls = classes[proto]
    original_loader = runner_mod.load_hpo_method
    original_train_model = getattr(runner_mod, "train_model", None)

    def patched_loader(method_name, *pargs, **kwargs):
        canonical = canonical_method_name(method_name)
        if canonical == "CASH-CRS-KAMG-V11":
            history = kwargs.get("history")
            cs = kwargs.get("cs")
            exp_config = kwargs.get("exp_config")
            raw_training_data = kwargs.get("raw_training_data")
            options = dict(getattr(exp_config, "method_options", None) or {})
            allowed = {f.name for f in dataclasses.fields(cls) if f.init}
            ctor_opts = {k: v for k, v in options.items() if k in allowed}
            return cls(
                history=history, cs=cs, exp_config=exp_config,
                raw_training_data=raw_training_data,
                **ctor_opts,
            )
        return original_loader(method_name, *pargs, **kwargs)

    runner_mod.load_hpo_method = patched_loader
    if proto == "opencash":
        from temp_method.opencash import train_model_with_pipeline
        runner_mod.train_model = train_model_with_pipeline
    elif getattr(cls, "POSTHOC_HOOK", None) and original_train_model is not None:
        from temp_method.posthoc_cash import pop_pending_posthoc, train_with_threshold
        pop_pending_posthoc()
        original_train = original_train_model

        def patched_train_model(run_job, *pargs, **kwargs):
            spec = pop_pending_posthoc()
            if spec and spec.get("hook") == "classification_threshold":
                value = train_with_threshold(run_job, folds=int(spec.get("folds", 5)))
                if value is not None:
                    return value
            return original_train(run_job, *pargs, **kwargs)

        runner_mod.train_model = patched_train_model

    argv: List[str] = [
        "--dataset", str(args.dataset),
        "--dataset-catalog", str(args.dataset_catalog),
        "--seed", str(int(args.seed)),
        "--max-iterations", str(int(args.max_iterations)),
        "--output-dir", str(args.output_dir),
        "--profile", str(args.profile),
    ]
    for item in args.set or []:
        argv.extend(["--set", str(item)])
    try:
        run_method_cli("CASH-CRS-KAMG-V11", argv)
    finally:
        runner_mod.load_hpo_method = original_loader
        if original_train_model is not None:
            runner_mod.train_model = original_train_model
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prototype", required=True,
                    choices=["metaprior_cash", "policy_cash", "calib_cash",
                             "opencash", "selection", "v11_config",
                             "prompt_portfolio", "cls_logloss", "cls_ones",
                             "cls_familywide_ones", "cls_familywide", "cls_slots",
                             "cls_thresh", "cls_familywide_thresh", "skip_cash",
                             "skip_familywide", "skip_cls_ones"])
    # SelectionCASH offline mode
    ap.add_argument("--history", default=None)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--n-bootstrap", type=int, default=30)
    ap.add_argument("--lcb-beta", type=float, default=0.5)
    # Search prototype mode (same meaning as V11 run.py)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--dataset-catalog",
                    default=str(PROJECT_ROOT / "Config" / "datasets_benchmark_v3.yaml"))
    ap.add_argument("--profile", default="cash_crs_kamg_v11")
    ap.add_argument("--set", action="append", default=[],
                    help="V11 --set key=value override; repeatable")
    args = ap.parse_args()

    if args.prototype == "selection":
        if not args.history:
            ap.error("--prototype selection requires --history PATH")
        return run_selection_offline(args)
    if not args.dataset or not args.output_dir:
        ap.error("search prototypes require --dataset and --output-dir")
    return run_search_prototype(args)


if __name__ == "__main__":
    raise SystemExit(main())
