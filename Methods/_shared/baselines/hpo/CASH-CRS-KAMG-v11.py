"""KRG-CASH V11 optimizer: self-contained two-stage search implementation.

Stage 1 builds the historical-configuration retrieval queue (multi-view
similarity + fusion ranking + deduplication/backfill).  Stage 2 runs the
knowledge-guided LLM neighbourhood search loop using the KT rule table, KTG
family-level terrain, tried-memory and full repair.  The implementation is
self-contained inside the ``CASH-CRS-KAMG-v11`` runtime package and does not
import or inherit any other registered HPO method (KAMG-CASH, V8, V9, V10,
KT-CASH, KTG-CASH, QG-CASH, etc.).

Budget is ``max_iterations`` (default 100 = 50 queue warm-up + 10 LLM rounds
x 5 candidates).  The runner selects the validation argmin and evaluates the
selected configuration on the held-out test split exactly once.
"""
from __future__ import annotations

import math
import random
import re

import numpy as np
from collections import Counter
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Optional

from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    NormalFloatHyperparameter,
    NormalIntegerHyperparameter,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

KTCASH = import_module("baselines.hpo.CASH-CRS-KAMG-v11.kt_cash_runtime").KTCASH
_LANDSCAPE = import_module("baselines.hpo.CASH-CRS-KAMG-v11.landscape")
_QG_INSTANTIATE = import_module("baselines.hpo.CASH-CRS-KAMG-v11.qg_instantiate")
_KB_MCTS = import_module("baselines.hpo.CASH-CRS-KAMG-v11.kb_mcts")

from . import prompt as prompt_module  # noqa: E402  (package, not module file)
from . import space as space_module
from . import profile as profile_module
from . import rules as rules_module
from . import rule_evidence as evidence_module
from . import terrain as terrain_module
from . import generate as generate_module

ROOT = Path(__file__).resolve().parents[4]

_DEFAULT_RULES = "DATA/Knowledge/kt_cash/v1/rule_table.holdout.json"
_DEFAULT_META = "DATA/Knowledge/kamg_cash/dataset_meta.yaml"
_DEFAULT_LANDSCAPE = "DATA/Knowledge/ktg_cash/v1/blocks.holdout.db"
_DEFAULT_FAMILIES = "DATA/Knowledge/ktg_cash/families.yaml"
_DEFAULT_INTERVALS = "DATA/Knowledge/ktg_cash/intervals.yaml"
_DEFAULT_PRIOR = "DATA/Knowledge/ktg_cash/v1/family_prior.json"
_DEFAULT_DEPENDENCE = "DATA/Knowledge/ktg_cash/v1/family_dependence.json"

# ``compat_v7=true`` preserves the legacy compatibility defaults used by
# early ablation configs; the default values below are KRG-CASH defaults.
_COMPAT_DEFAULTS = {
    "rule_task_filter": False,
    "rule_family_filter": False,
    "rule_interval_filter": False,
    "rule_max_rendered": 10 ** 6,
    "rule_evidence_policy": "off",
    "rule_min_direct": 0,
    "family_policy": "window",
    "explore_slots": 0,
    "anchor_policy": "window",
    "source_policy": "window",
    "source_top_k": 0,
    "aggregate_weight": "records",
    "record_cap": 0,
    "skip_empty_families": False,
}


def _path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _positive_int(name: str, value: Any, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}")
    return value


def _finite_float(name: str, value: Any, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}")
    return number


def _bool_value(value: Any, default: bool = False) -> bool:
    """YAML/CLI bool parser (``"false"`` must not become ``True``)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _has_hyperparameter(cs, name: str) -> bool:
    """ConfigSpace 0.6.1 的 ``in`` 会走 ``__getitem__`` 并抛异常，不能直接用。"""
    try:
        cs[name]
    except Exception:  # noqa: BLE001 - 未知参数按“不存在”处理
        return False
    return True


def _strict_hyperparameter_errors(cs, family: str,
                                  hyperparameters: Mapping[str, Any]) -> list[str]:
    """Reject out-of-range values instead of silently clipping them.

    ``QG-CASH.instantiate.build_config`` clips numeric values to the
    hyperparameter bounds.  The V6 contract says an out-of-range item is
    discarded entirely, so name/range/choice errors must be reported before
    that shared helper runs.  Conditional combinations are still checked by
    ``build_config`` afterwards.
    """
    prefix = f"{family}__"
    errors: list[str] = []
    for raw_name, raw_value in hyperparameters.items():
        short = str(raw_name).strip()
        if short.endswith("_mode"):
            errors.append(f"{short}: activation switches are set by the system "
                          f"and must not be written")
            continue
        name = prefix + short
        if not _has_hyperparameter(cs, name):
            errors.append(f"{short} is not a parameter of family {family}")
            continue
        hp = cs[name]
        if isinstance(hp, Constant):
            if not (raw_value == hp.value or str(raw_value) == str(hp.value)):
                errors.append(f"{short}: fixed at {hp.value!r}, got {raw_value!r}")
            continue
        if isinstance(hp, (UniformFloatHyperparameter, NormalFloatHyperparameter,
                           UniformIntegerHyperparameter, NormalIntegerHyperparameter)):
            if isinstance(raw_value, bool) or raw_value is None:
                errors.append(f"{short}: expected a number, got {raw_value!r}")
                continue
            try:
                number = float(raw_value)
            except (TypeError, ValueError):
                errors.append(f"{short}: expected a number, got {raw_value!r}")
                continue
            if not math.isfinite(number):
                errors.append(f"{short}: expected a finite number, got {raw_value!r}")
                continue
            if getattr(hp, "log", False) and number <= 0:
                errors.append(f"{short}: a log-scaled parameter must be > 0, "
                              f"got {number}")
                continue
            if number < float(hp.lower) or number > float(hp.upper):
                errors.append(f"{short}: {number} is outside "
                              f"[{hp.lower}, {hp.upper}]")
            continue
        if isinstance(hp, (CategoricalHyperparameter, OrdinalHyperparameter)):
            choices = (hp.choices if isinstance(hp, CategoricalHyperparameter)
                       else hp.sequence)
            if not any(choice == raw_value or str(choice) == str(raw_value)
                       for choice in choices):
                errors.append(f"{short}: {raw_value!r} is not one of "
                              f"{[str(choice) for choice in choices]}")
            continue
    return errors


def _has_cjk(text: str) -> bool:
    return any("一" <= char <= "鿿" for char in str(text))


def _english_instantiate_errors(family: str, errors: list[str]) -> list[str]:
    """Translate the remaining QG-CASH instantiation errors to English.

    ``build_config`` is shared with QG-CASH and reports in Chinese.  Strict
    range/name checks already catch most problems in English; this only
    handles activation-condition failures that remain after those checks.
    """
    result: list[str] = []
    for error in errors or []:
        text = str(error)
        if not _has_cjk(text):
            result.append(text)
            continue
        if "条件开关关闭" in text:
            names = re.findall(r"\[([^\]]*)\]", text)
            detail = f"parsed as {names[0]}" if names else "given values"
            result.append(
                f"parameter(s) {detail} are inactive under the written "
                f"combination; adjust or remove them")
        elif "条件开关无法自动设置" in text:
            result.append(
                f"an activation condition of family {family} cannot be set "
                f"automatically; adjust the written parameters")
        elif "无法通过校验" in text:
            result.append(
                f"the configuration for family {family} does not pass "
                f"ConfigSpace validation")
        elif "族被解析成了" in text:
            result.append(
                f"the configuration resolved to a different family than "
                f"{family}")
        else:
            result.append(
                f"the configuration for family {family} could not be "
                f"instantiated; check parameter names, ranges, and activation "
                f"conditions")
    return result


def _english_family_error(name: Any, available: list[str]) -> str:
    return (f"model {name!r} is not available for this task; available "
            f"families: {', '.join(sorted(available))}")


@dataclass
class CASHCRSKAMGV11(KTCASH):
    """KRG-CASH V11: retrieval queue + knowledge-guided LLM search (self-contained)."""

    _STAGE1 = "cash_crs"
    _STAGE2 = "krg_cash_stage2"

    # ── paths (None = defaults under DATA/Knowledge) ──
    landscape_db_path: object = None
    families_path: object = None
    family_prior_path: object = None
    family_dependence_path: object = None
    rules_path: object = None
    dataset_meta_path: object = None
    # ── budget shape / rendering ──
    n_warm: Optional[int] = None
    candidate_window: Optional[int] = None
    candidate_step: Optional[int] = None
    max_families: Optional[int] = None
    max_directions: Optional[int] = None
    max_sparse_regions: Optional[int] = None
    shrinkage_lambda: Optional[float] = None
    composite_k: Optional[int] = None
    random_fill: Optional[bool] = None
    on_llm_failure: Optional[str] = None
    repair_attempts: Optional[int] = None
    # ── knowledge-injection switches ──
    rule_task_filter: Optional[bool] = None
    rule_family_filter: Optional[bool] = None
    rule_interval_filter: Optional[bool] = None
    rule_max_rendered: Optional[int] = None
    rule_evidence_policy: Optional[str] = None
    rule_min_direct: Optional[int] = None
    family_policy: Optional[str] = None
    explore_slots: Optional[int] = None
    anchor_policy: Optional[str] = None
    source_policy: Optional[str] = None
    source_top_k: Optional[int] = None
    aggregate_weight: Optional[str] = None
    record_cap: Optional[int] = None
    skip_empty_families: Optional[bool] = None
    compat_v7: Optional[bool] = None
    # ── runtime state (not constructor fields) ──
    _landscape: object = field(default=None, init=False, repr=False)
    _rules: object = field(default=None, init=False, repr=False)
    _rules_audit: dict = field(default_factory=dict, init=False, repr=False)
    _rule_evidence: dict = field(default_factory=dict, init=False, repr=False)
    _current_buckets: dict = field(default_factory=dict, init=False, repr=False)
    _active_families: list = field(default_factory=list, init=False, repr=False)
    _metadata: dict = field(default_factory=dict, init=False, repr=False)
    _search_space_block: str = field(default="", init=False, repr=False)
    _dataset_profile: str = field(default="", init=False, repr=False)
    _queue_sources: list = field(default_factory=list, init=False, repr=False)
    _ranked_sources: dict = field(default_factory=dict, init=False, repr=False)
    _source_sim: dict = field(default_factory=dict, init=False, repr=False)
    _warm_budget: int = field(default=0, init=False, repr=False)
    _warm_limit: int = field(default=0, init=False, repr=False)
    _history_rows: list = field(default_factory=list, init=False, repr=False)
    _round_log: list = field(default_factory=list, init=False, repr=False)
    _round_failures: int = field(default=0, init=False, repr=False)
    _random_fills: int = field(default=0, init=False, repr=False)
    _phase: str = field(default="queue", init=False, repr=False)
    _selection_key_cache: tuple = field(default=(float("inf"), float("inf")),
                                        init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        for name in ("n_warm", "candidate_window", "candidate_step",
                     "max_families", "max_directions", "composite_k"):
            value = getattr(self, name)
            if value is not None:
                _positive_int(name, value)
        if self.repair_attempts is not None:
            _positive_int("repair_attempts", self.repair_attempts, allow_zero=True)
        if self.max_sparse_regions is not None:
            _positive_int("max_sparse_regions", self.max_sparse_regions,
                          allow_zero=True)
        if self.shrinkage_lambda is not None:
            _finite_float("shrinkage_lambda", self.shrinkage_lambda,
                          allow_zero=True)
        if self.random_fill is not None and not isinstance(self.random_fill, bool):
            raise ValueError("random_fill must be boolean")
        if self.on_llm_failure is not None:
            value = str(self.on_llm_failure).strip().lower()
            if value not in {"abort", "degrade"}:
                raise ValueError("on_llm_failure must be 'abort' or 'degrade'")
        choices = {
            "rule_evidence_policy": {"off", "annotate", "filter"},
            "family_policy": {"window", "competitive"},
            "anchor_policy": {"window", "best_coverable"},
            "source_policy": {"window", "expanded"},
            "aggregate_weight": {"records", "similarity"},
        }
        for name, allowed in choices.items():
            value = getattr(self, name, None)
            if value is not None and str(value).strip().lower() not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}")
        for name in ("rule_max_rendered", "rule_min_direct", "explore_slots",
                     "source_top_k", "record_cap"):
            value = getattr(self, name, None)
            if value is not None:
                _positive_int(name, value, allow_zero=True)
        for name in ("rule_task_filter", "rule_family_filter",
                     "rule_interval_filter", "skip_empty_families", "compat_v7"):
            value = getattr(self, name, None)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be boolean")
        for name in ("landscape_db_path", "families_path", "family_prior_path",
                     "family_dependence_path", "rules_path", "dataset_meta_path"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (str, Path)) or not str(value)):
                raise ValueError(f"{name} must be a nonempty path")

    # ── settings ──────────────────────────────────────────────────────
    def _stage2_settings(self) -> dict:
        self._ensure_ready()
        raw = dict((self._resolved_config or {}).get("second_stage") or {})
        if not isinstance(raw, Mapping):
            raise ValueError("second_stage must be a mapping")

        def pick(attr, key, default):
            value = getattr(self, attr, None)
            return raw.get(key, default) if value is None else value

        budget = int(getattr(self.exp_config, "max_iterations", 100) or 100)
        if budget <= 0:
            raise ValueError("max_iterations must be positive")
        search_variant = str(pick("search_variant", "search_variant", "legacy")).strip().lower()
        if search_variant not in {"legacy", "kb_mcts"}:
            raise ValueError("search_variant must be 'legacy' or 'kb_mcts'")
        n_warm = min(_positive_int("n_warm", int(pick("n_warm", "n_warm", 50)),
                                   allow_zero=True), budget)
        n_candidates = _positive_int(
            "n_candidates_per_round",
            int(pick("n_candidates_per_round", "n_candidates_per_round", 5)))
        polish_trials = _positive_int(
            "polish_trials", int(pick("polish_trials", "polish_trials",
                                     10 if search_variant == "kb_mcts" else 0)),
            allow_zero=True)
        polish_trials = min(polish_trials, max(0, budget - n_warm))
        n_rounds = _positive_int(
            "n_rounds",
            int(pick("n_rounds", "n_rounds",
                     int(math.ceil(max(0, budget - n_warm - polish_trials) /
                                   n_candidates)) or 1)))
        window = _positive_int(
            "candidate_window",
            int(pick("candidate_window", "candidate_window", 10)))
        step = _positive_int(
            "candidate_step", int(pick("candidate_step", "candidate_step", 5)))
        max_families = _positive_int(
            "max_families", int(pick("max_families", "max_families", 3)))
        max_directions = _positive_int(
            "max_directions", int(pick("max_directions", "max_directions", 8)),
            allow_zero=True)
        max_sparse = _positive_int(
            "max_sparse_regions",
            int(pick("max_sparse_regions", "max_sparse_regions", 2)),
            allow_zero=True)
        shrinkage = _finite_float(
            "shrinkage_lambda",
            float(pick("shrinkage_lambda", "shrinkage_lambda", 3.0)))
        composite_k = _positive_int(
            "composite_k", int(pick("composite_k", "composite_k", 3)))
        on_failure = str(pick("on_llm_failure", "on_llm_failure", "abort")).strip().lower()
        if on_failure not in {"abort", "degrade"}:
            raise ValueError("on_llm_failure must be 'abort' or 'degrade'")
        repair_attempts = _positive_int(
            "repair_attempts",
            int(pick("repair_attempts", "repair_attempts", 1)), allow_zero=True)
        random_fill = bool(pick("random_fill", "random_fill", True))
        require_llm = bool(pick("require_llm", "require_llm", True))
        save_prompt = bool(pick("save_prompt", "save_prompt", True))
        model = pick("llm_model", "llm_model", None)
        temperature = float(pick("temperature", "temperature", 0.8))
        max_tokens = _positive_int(
            "max_tokens", int(pick("max_tokens", "max_tokens", 8192)))
        llm_seed = self.llm_seed if self.llm_seed is not None else raw.get("llm_seed")
        prompt_dir = pick("prompt_dir", "prompt_dir", None) or self.prompt_dir

        compat_v7 = _bool_value(pick("compat_v7", "compat_v7", False), False)
        prompt_variant = str(pick("prompt_variant", "prompt_variant", "v9")).strip().lower()
        if prompt_variant not in {"v9", "v9mem", "lean", "slots"}:
            raise ValueError("prompt_variant must be 'v9', 'v9mem', 'lean' or 'slots'")
        repair_variant = str(pick("repair_variant", "repair_variant", "v9")).strip().lower()
        if repair_variant not in {"v9", "full"}:
            raise ValueError("repair_variant must be 'v9' or 'full'")
        fallback_variant = str(pick("fallback_variant", "fallback_variant", "uniform")).strip().lower()
        if fallback_variant not in {"uniform", "local"}:
            raise ValueError("fallback_variant must be 'uniform' or 'local'")
        validation_variant = str(pick("validation_variant", "validation_variant", "strict")).strip().lower()
        if validation_variant not in {"strict", "lenient"}:
            raise ValueError("validation_variant must be 'strict' or 'lenient'")
        tried_scope = str(pick("tried_scope", "tried_scope", "all")).strip().lower()
        if tried_scope not in {"all", "llm"}:
            raise ValueError("tried_scope must be 'all' or 'llm'")

        def _pick_knowledge_option(attr, key, default):
            value = pick(attr, key, default)
            return default if not compat_v7 else _COMPAT_DEFAULTS[key]

        rule_task_filter = _bool_value(_pick_knowledge_option("rule_task_filter",
                                             "rule_task_filter", True), True)
        rule_family_filter = _bool_value(_pick_knowledge_option("rule_family_filter",
                                               "rule_family_filter", True), True)
        rule_interval_filter = _bool_value(_pick_knowledge_option("rule_interval_filter",
                                                 "rule_interval_filter", True), True)
        rule_max_rendered = _positive_int(
            "rule_max_rendered",
            int(_pick_knowledge_option("rule_max_rendered", "rule_max_rendered", 18)),
            allow_zero=True)
        rule_evidence_policy = str(_pick_knowledge_option(
            "rule_evidence_policy", "rule_evidence_policy", "annotate")).lower()
        if rule_evidence_policy not in {"off", "annotate", "filter"}:
            raise ValueError("rule_evidence_policy must be off/annotate/filter")
        rule_min_direct = _positive_int(
            "rule_min_direct",
            int(_pick_knowledge_option("rule_min_direct", "rule_min_direct", 2)),
            allow_zero=True)
        family_policy = str(_pick_knowledge_option(
            "family_policy", "family_policy", "competitive")).lower()
        explore_slots = _positive_int(
            "explore_slots", int(_pick_knowledge_option("explore_slots", "explore_slots", 1)),
            allow_zero=True)
        anchor_policy = str(_pick_knowledge_option(
            "anchor_policy", "anchor_policy", "best_coverable")).lower()
        source_policy = str(_pick_knowledge_option(
            "source_policy", "source_policy", "expanded")).lower()
        source_top_k = _positive_int(
            "source_top_k", int(_pick_knowledge_option("source_top_k", "source_top_k", 6)),
            allow_zero=True)
        aggregate_weight = str(_pick_knowledge_option(
            "aggregate_weight", "aggregate_weight", "similarity")).lower()
        record_cap = _positive_int(
            "record_cap", int(_pick_knowledge_option("record_cap", "record_cap", 200)),
            allow_zero=True)
        skip_empty_families = _bool_value(_pick_knowledge_option(
            "skip_empty_families", "skip_empty_families", True), True)
        for name, value, allowed in (
                ("family_policy", family_policy, {"window", "competitive"}),
                ("anchor_policy", anchor_policy, {"window", "best_coverable"}),
                ("source_policy", source_policy, {"window", "expanded"}),
                ("aggregate_weight", aggregate_weight, {"records", "similarity"})):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}")

        rules_path = _path(pick("rules_path", "rule_table_path", _DEFAULT_RULES))
        meta_path = _path(pick("dataset_meta_path", "dataset_meta_path", _DEFAULT_META))
        landscape_db = _path(pick("landscape_db_path", "landscape_db_path",
                                  _DEFAULT_LANDSCAPE))
        families = _path(pick("families_path", "families_path", _DEFAULT_FAMILIES))
        intervals = _path(pick("intervals_path", "intervals_path", _DEFAULT_INTERVALS))
        prior = _path(pick("family_prior_path", "family_prior_path", _DEFAULT_PRIOR))
        dependence = _path(pick("family_dependence_path", "family_dependence_path",
                                _DEFAULT_DEPENDENCE))
        return {
            "budget": budget,
            "n_warm": n_warm,
            "n_rounds": n_rounds,
            "n_candidates_per_round": n_candidates,
            "candidate_window": window,
            "candidate_step": step,
            "max_families": max_families,
            "max_directions": max_directions,
            "max_sparse_regions": max_sparse,
            "shrinkage_lambda": shrinkage,
            "composite_k": composite_k,
            "random_fill": random_fill,
            "on_llm_failure": on_failure,
            "repair_attempts": repair_attempts,
            "require_llm": require_llm,
            "save_prompt": save_prompt,
            "llm_model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "llm_seed": llm_seed,
            "prompt_dir": prompt_dir,
            "rules_path": rules_path,
            "dataset_meta_path": meta_path,
            "landscape_db_path": landscape_db,
            "families_path": families,
            "intervals_path": intervals,
            "family_prior_path": prior,
            "family_dependence_path": dependence,
            # ── knowledge-injection settings ──
            "compat_v7": compat_v7,
            "rule_task_filter": rule_task_filter,
            "rule_family_filter": rule_family_filter,
            "rule_interval_filter": rule_interval_filter,
            "rule_max_rendered": rule_max_rendered,
            "rule_evidence_policy": rule_evidence_policy,
            "rule_min_direct": rule_min_direct,
            "family_policy": family_policy,
            "explore_slots": explore_slots,
            "anchor_policy": anchor_policy,
            "source_policy": source_policy,
            "source_top_k": source_top_k,
            "aggregate_weight": aggregate_weight,
            "record_cap": record_cap,
            "skip_empty_families": skip_empty_families,
            # ── V10 experimental switches ──
            "prompt_variant": prompt_variant,
            "repair_variant": repair_variant,
            "fallback_variant": fallback_variant,
            "validation_variant": validation_variant,
            "tried_scope": tried_scope,
            "search_variant": search_variant,
            "polish_trials": polish_trials,
        }

    # ── stage initialization ──────────────────────────────────────────
    def _ensure_stage2(self) -> None:
        if self._stage2_ready:
            return
        self._ensure_ready()
        settings = self._stage2_settings()

        self._landscape = _LANDSCAPE.Landscape.load(
            self.exp_config.task_type,
            db_path=settings["landscape_db_path"],
            families_path=settings["families_path"],
            intervals_path=settings["intervals_path"],
            prior_path=settings["family_prior_path"],
            dependence_path=settings["family_dependence_path"],
        )
        self._landscape.composite_k = settings["composite_k"]
        self._rules = rules_module.load_rules(
            settings["rules_path"],
            task_type=(self.exp_config.task_type
                       if settings["rule_task_filter"] else None))
        self._metadata = profile_module.load_metadata(settings["dataset_meta_path"])
        self._search_space_block = space_module.render_search_space(self.cs)
        X, y = self.raw_training_data if self.raw_training_data else (None, None)
        if X is not None:
            self._dataset_profile = profile_module.build_profile(
                X, y, self.exp_config.task_type, self.exp_config.dataset,
                metadata=self._metadata,
                openml_name=self._openml_name(),
                meta_path=settings["dataset_meta_path"])
        else:
            self._dataset_profile = (
                f"This is a tabular {self.exp_config.task_type} task. "
                "The training-set statistics are unavailable.")

        llm_diagnostics = generate_module.configure(
            model=settings["llm_model"],
            temperature=settings["temperature"],
            max_tokens=settings["max_tokens"],
            repair_attempts=settings["repair_attempts"],
            save_prompt=settings["save_prompt"],
            prompt_dir=settings["prompt_dir"],
        )
        if settings["require_llm"] and not llm_diagnostics.get("api_key_set"):
            raise RuntimeError(
                "KAMG-CASH is configured with require_llm=true, but no LLM API "
                "key was found. Available environment variables: "
                + ", ".join(llm_diagnostics.get("candidates") or []))

        entries = (self.recommendation or {}).get("recommended_configs") or []
        source_by_index = {}
        for entry in entries:
            try:
                source_by_index[int(entry.get("queue_index"))] = entry.get("dataset_name")
            except (TypeError, ValueError):
                continue
        self._queue_sources = [source_by_index.get(index)
                               for index in range(len(self._queue))]
        self._ranked_sources = {}
        for rank, entry in enumerate(
                (self.recommendation or {}).get("selected_datasets") or []):
            name = entry.get("name")
            if name:
                self._ranked_sources[str(name)] = (rank, float(entry.get("s_sim") or 0.0))
        # Per-source similarity is available on every recommended queue
        # entry (``s_sim``); merge it with the selected-dataset fallback so
        # terrain aggregation uses the actual source similarity, not only the
        # top-k selected list.
        self._source_sim = {}
        for entry in (self.recommendation or {}).get("recommended_configs") or []:
            name = entry.get("dataset_name")
            value = entry.get("s_sim")
            if not name or value is None:
                continue
            try:
                similarity = float(value)
            except (TypeError, ValueError):
                continue
            name = str(name)
            self._source_sim[name] = max(
                similarity, self._source_sim.get(name, float("-inf")))
        for name, (rank, similarity) in self._ranked_sources.items():
            self._source_sim.setdefault(str(name), float(similarity))

        self._warm_limit = min(settings["n_warm"], len(self._queue),
                               settings["budget"])
        # Design step 2.3: a repeated configuration is evaluated only once.
        # The queue is normally already deduplicated upstream; counting here
        # also covers retrieval settings that leave duplicates in place.
        unique_warm = len({
            self._fingerprint(dict(self._queue[index]))
            for index in range(self._warm_limit)})
        self._warm_budget = min(unique_warm, settings["budget"])
        # If the retrieval queue is shorter than 50, or duplicates reduce the
        # usable warm-up, give the unused budget to additional LLM rounds
        # instead of leaving a budget hole.
        polish_budget = min(int(settings.get("polish_trials") or 0),
                            max(0, settings["budget"] - self._warm_budget))
        settings["polish_trials"] = polish_budget
        needed_rounds = int(math.ceil(
            max(0, settings["budget"] - self._warm_budget - polish_budget)
            / settings["n_candidates_per_round"]))
        settings["n_rounds"] = max(settings["n_rounds"], needed_rounds)
        self._polish_used = 0
        self._phase = "queue"
        self._round_index = 0
        self._pending = []
        self._history_rows = []
        self._round_log = []
        self._round_failures = 0
        self._random_fills = 0
        self._evaluated = set()
        self._stage2_options = settings
        self._stage2_audit = {
            "stage": "cash_crs_kamg_v11",
            "stage1": self._STAGE1,
            "stage2": self._STAGE2,
            "status": "active",
            "budget": settings["budget"],
            "budget_shape": {
                "queue_warmup": self._warm_budget,
                "queue_positions": self._warm_limit,
                "llm_rounds": settings["n_rounds"],
                "polish_trials": settings["polish_trials"],
                "per_round": settings["n_candidates_per_round"],
                "queue_target": int((self._resolved_config.get("retrieval") or {})
                                    .get("top_k_config", 50)),
            },
            "queue": {
                "available": len(self._queue),
                "warm_budget": self._warm_budget,
                "shortfall": max(0, int((self._resolved_config.get("retrieval") or {})
                                        .get("top_k_config", 50)) - len(self._queue)),
            },
            "rules": {
                "path": str(settings["rules_path"]),
                "n_rules": self._rules["n_rules"],
                "n_all_confirmed_unconditional": self._rules.get("n_all"),
                "n_datasets": self._rules["n_datasets"],
                "n_excluded_benchmark": self._rules.get("n_excluded"),
                "task_filter": bool(settings["rule_task_filter"]),
                "family_filter": bool(settings["rule_family_filter"]),
                "interval_filter": bool(settings["rule_interval_filter"]),
                "max_rendered": int(settings["rule_max_rendered"]),
                "evidence_policy": settings["rule_evidence_policy"],
                "min_direct_evidence": int(settings["rule_min_direct"]),
            },
            "metadata": {
                "path": str(settings["dataset_meta_path"]),
                "n_entries": len(self._metadata),
            },
            "landscape": {
                "db": str(settings["landscape_db_path"]),
                "families": str(settings["families_path"]),
                "intervals": str(settings["intervals_path"]),
                "manifest": getattr(self._landscape, "meta", {}),
            },
            "render_shape": {
                "candidate_window": settings["candidate_window"],
                "candidate_step": settings["candidate_step"],
                "max_families": settings["max_families"],
                "max_directions": settings["max_directions"],
                "max_sparse_regions": settings["max_sparse_regions"],
                "family_policy": settings["family_policy"],
                "explore_slots": settings["explore_slots"],
                "anchor_policy": settings["anchor_policy"],
                "source_policy": settings["source_policy"],
                "source_top_k": settings["source_top_k"],
                "aggregate_weight": settings["aggregate_weight"],
                "record_cap": settings["record_cap"],
                "skip_empty_families": settings["skip_empty_families"],
                "compat_v7": settings["compat_v7"],
            },
            "search_space_chars": len(self._search_space_block),
            "dataset_profile_chars": len(self._dataset_profile),
            "llm": llm_diagnostics,
            "repair_attempts": settings["repair_attempts"],
            "random_fill": settings["random_fill"],
            "on_llm_failure": settings["on_llm_failure"],
            "rounds": [],
        }
        self._stage2_ready = True

    def _openml_name(self) -> Optional[str]:
        """Best-effort OpenML name from the benchmark catalog."""
        dataset = str(self.exp_config.dataset or "")
        if "_" not in dataset:
            return None
        try:
            return dataset.rsplit("_", 1)[0]
        except ValueError:
            return None

    # ── knowledge-state helpers ────────────────────────────────────
    def _family_best_rows(self) -> dict[str, dict]:
        """Best successful row per family, by the runner's selection key."""
        grouped: dict[str, list[dict]] = {}
        for row in self._history_rows:
            if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
                continue
            if row.get("cost") is None:
                continue
            family = str(row.get("family") or "")
            if family:
                grouped.setdefault(family, []).append(row)
        best: dict[str, dict] = {}
        for family, rows in grouped.items():
            best[family] = min(rows, key=lambda row: self._selection_key(row))
        return best

    def _knowledge_active_families(self) -> list[str]:
        """Families that may speak this round: top by best loss + exploration."""
        settings = self._stage2_options or {}
        best = self._family_best_rows()
        if not best:
            return []
        ranked = sorted(best, key=lambda family: (
            self._selection_key(best[family]), -len([
                row for row in self._history_rows
                if str(row.get("family") or "") == family]), family))
        limit = max(0, int(settings.get("max_families") or 3))
        explore = max(0, int(settings.get("explore_slots") or 0))
        core = ranked[:limit]
        if explore <= 0:
            return core
        remaining = [family for family in ranked if family not in core]
        counts = Counter(str(row.get("family") or "") for row in self._history_rows)
        remaining.sort(key=lambda family: (counts.get(family, 0), family))
        return core + remaining[:explore]

    def _knowledge_current_buckets(self) -> dict[str, dict[str, str]]:
        """Current interval of each parameter, from the best row per family."""
        result: dict[str, dict[str, str]] = {}
        for family, row in self._family_best_rows().items():
            config = dict(row.get("config") or {})
            family_map: dict[str, str] = {}
            for param in self._landscape.active_params(family):
                value = config.get(f"{family}__{param}")
                if value is None:
                    continue
                spec = self._landscape.spec(family, param) or {}
                try:
                    key = self._landscape.bucket_key(spec, value)
                except Exception:  # noqa: BLE001 - no bucket, no rule match
                    key = None
                if key:
                    family_map[param] = str(key)
            if family_map:
                result[family] = family_map
        return result

    def _knowledge_rule_evidence(self) -> dict:
        settings = self._stage2_options or {}
        if str(settings.get("rule_evidence_policy")) == "off":
            return {}
        return evidence_module.assess_rules(
            self._rules.get("rules") or [], self._history_rows,
            self._landscape,
            min_direct=int(settings.get("rule_min_direct") or 2))

    def _knowledge_rule_context(self) -> dict:
        settings = self._stage2_options or {}
        return {
            "task_type": self.exp_config.task_type,
            "family_filter": bool(settings.get("rule_family_filter")),
            "interval_filter": bool(settings.get("rule_interval_filter")),
            "max_rules": int(settings.get("rule_max_rendered") or 18),
            "active_families": self._active_families,
            "current_buckets": self._current_buckets,
        }

    # ── candidate construction ────────────────────────────────────────
    def _fingerprint(self, config) -> str:
        return KTCASH._fingerprint(config)

    def _lookup(self, config) -> str:
        return KTCASH._family(config)

    def _queue_candidate(self, index: int) -> dict:
        config = dict(self._queue[index])
        return {
            "slot": f"Q{index + 1}",
            "action": "QUEUE",
            "family": self._lookup(config),
            "round": 0,
            "queue_index": index,
            "source_dataset": self._queue_sources[index]
            if index < len(self._queue_sources) else None,
            "config": config,
            "fingerprint": self._fingerprint(config),
            "detail": {"queue_index": index},
        }

    def _lenient_project(self, family: str,
                         hyperparameters: Mapping[str, Any]) -> dict[str, Any]:
        """Drop unknown/constant/bad params and clip numerics (V10 lenient mode)."""
        prefix = f"{family}__"
        cleaned: dict[str, Any] = {}
        for raw_name, raw_value in hyperparameters.items():
            short = str(raw_name).strip()
            if short.endswith("_mode"):
                continue
            name = prefix + short
            if not _has_hyperparameter(self.cs, name):
                continue
            hp = self.cs[name]
            if isinstance(hp, Constant):
                continue
            try:
                coerced, err = _QG_INSTANTIATE.coerce_value(hp, raw_value)
            except Exception:  # noqa: BLE001 - projection must never crash
                continue
            if err is not None:
                continue
            cleaned[short] = coerced
        return cleaned

    def _validate_item(self, item: Mapping[str, Any], seen: set[str]):
        families = space_module.family_names(self.cs)
        family, error = _QG_INSTANTIATE.resolve_family(
            item.get("model"), families)
        if error:
            return None, [_english_family_error(item.get("model"), families)]
        hyperparameters = item.get("hyperparameters") or {}
        if not isinstance(hyperparameters, Mapping):
            return None, ["hyperparameters must be an object"]
        validation_variant = str(
            (self._stage2_options or {}).get("validation_variant") or "strict")
        if validation_variant == "lenient":
            current = self._lenient_project(family, hyperparameters)
            config, errors = None, []
            for _ in range(4):
                if not current:
                    break
                config, errors = _QG_INSTANTIATE.build_config(
                    self.cs, family, current)
                if config is not None and not errors:
                    break
                text = " ".join(errors or [])
                bad = {key for key in current
                       if re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])",
                                    text)}
                if not bad:
                    break
                current = {key: value for key, value in current.items()
                           if key not in bad}
            if errors or config is None:
                fallback = _QG_INSTANTIATE.family_default(family, self.cs)
                if fallback is None:
                    return None, _english_instantiate_errors(family, errors)
                config = fallback
        else:
            strict_errors = _strict_hyperparameter_errors(
                self.cs, family, hyperparameters)
            if strict_errors:
                return None, strict_errors
            config, errors = _QG_INSTANTIATE.build_config(
                self.cs, family, hyperparameters)
            if errors:
                return None, _english_instantiate_errors(family, errors)
            if config is None:
                return None, ["configuration could not be constructed"]
        fingerprint = self._fingerprint(config)
        if fingerprint in seen:
            return None, ["duplicate of an evaluated or pending configuration"]
        short = {}
        prefix = f"{family}__"
        for name, value in config.items():
            if name.startswith(prefix) and not name.endswith("_mode"):
                short[name[len(prefix):]] = value
        return {
            "config": config,
            "family": family,
            "model": family,
            "hyperparameters": short,
            "fingerprint": fingerprint,
        }, []

    def _local_candidate(self, seen: set[str], round_index: int) -> Optional[dict]:
        """Mutate 1-2 parameters of a recent best configuration (V10 fallback)."""
        good = [dict(row) for row in self._history_rows
                if str(row.get("status") or "SUCCESS").upper() == "SUCCESS"
                and row.get("cost") is not None]
        if not good:
            return None
        good.sort(key=self._selection_key)
        rng = random.Random(
            int(getattr(self.exp_config, "random_state", 0) or 0) * 100003
            + int(round_index) * 911 + 17)
        base_pool = good[:min(3, len(good))]
        for _ in range(120):
            base = rng.choice(base_pool)
            family = str(base.get("family") or "")
            base_cfg = dict(base.get("config") or {})
            prefix = f"{family}__"
            short: dict[str, Any] = {}
            candidates = []
            for hp in self.cs.values():
                if not str(hp.name).startswith(prefix) or str(hp.name).endswith("_mode"):
                    continue
                short_name = hp.name[len(prefix):]
                if hp.name not in base_cfg:
                    continue
                short[short_name] = base_cfg.get(hp.name)
                if not isinstance(hp, Constant):
                    candidates.append((hp, short_name))
            if not candidates:
                continue
            k = 1 if len(candidates) == 1 else rng.choice((1, 2))
            chosen = rng.sample(candidates, k=min(k, len(candidates)))
            for hp, short_name in chosen:
                value = short.get(short_name)
                if isinstance(hp, (UniformFloatHyperparameter,
                                   NormalFloatHyperparameter)):
                    lower, upper = float(hp.lower), float(hp.upper)
                    try:
                        cur = float(value)
                    except (TypeError, ValueError):
                        cur = float(getattr(hp, "default_value", lower))
                    if getattr(hp, "log", False) and cur > 0 and lower > 0:
                        new = cur * math.exp(rng.uniform(-0.6, 0.6))
                    else:
                        new = cur + rng.uniform(-0.25, 0.25) * (upper - lower)
                    new = min(upper, max(lower, float(new)))
                    if abs(new - cur) <= 1e-12:
                        new = min(upper, max(lower, cur + (upper - lower) * 0.05))
                    short[short_name] = new
                elif isinstance(hp, (UniformIntegerHyperparameter,
                                     NormalIntegerHyperparameter)):
                    lower, upper = int(hp.lower), int(hp.upper)
                    try:
                        cur = int(round(float(value)))
                    except (TypeError, ValueError):
                        cur = int(getattr(hp, "default_value", lower))
                    span = max(1, upper - lower)
                    delta = int(round(rng.uniform(-0.25, 0.25) * span))
                    if delta == 0:
                        delta = 1 if cur < upper else -1
                    short[short_name] = int(min(upper, max(lower, cur + delta)))
                elif isinstance(hp, CategoricalHyperparameter):
                    choices = [c for c in hp.choices if str(c) != str(value)]
                    if choices:
                        short[short_name] = rng.choice(choices)
                elif isinstance(hp, OrdinalHyperparameter):
                    choices = [c for c in hp.sequence if str(c) != str(value)]
                    if choices:
                        short[short_name] = rng.choice(choices)
            config, errors = _QG_INSTANTIATE.build_config(self.cs, family, short)
            if errors or config is None:
                continue
            fingerprint = self._fingerprint(config)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            return {
                "slot": f"L{round_index}-{self._random_fills + 1}",
                "action": "RANDOM_FILL",
                "family": family,
                "round": round_index,
                "queue_index": None,
                "source_dataset": None,
                "config": dict(config),
                "fingerprint": fingerprint,
                "detail": {"fallback": "local", "base_trial": base.get("trial")},
            }
        return None

    def _random_candidate(self, seen: set[str], round_index: int) -> Optional[dict]:
        settings = self._stage2_options or {}
        if str(settings.get("fallback_variant") or "uniform") == "local":
            local = self._local_candidate(seen, round_index)
            if local is not None:
                return local
        for _ in range(200):
            try:
                config = dict(self.cs.sample_configuration())
            except Exception:  # noqa: BLE001 - malformed space is a hard error elsewhere
                return None
            fingerprint = self._fingerprint(config)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            return {
                "slot": f"R{round_index}-{self._random_fills + 1}",
                "action": "RANDOM_FILL",
                "family": self._lookup(config),
                "round": round_index,
                "queue_index": None,
                "source_dataset": None,
                "config": config,
                "fingerprint": fingerprint,
                "detail": {"fallback": "uniform"},
            }
        return None

    def _start_round(self) -> None:
        settings = self._stage2_options
        if self._round_index >= settings["n_rounds"]:
            return
        slots = min(settings["n_candidates_per_round"],
                    settings["budget"] - self._served)
        if slots <= 0:
            return
        self._round_index += 1
        round_index = self._round_index
        rows = list(self._history_rows)

        prompt_variant = str(settings.get("prompt_variant") or "v9")
        knowledge_off = prompt_variant in {"lean", "slots"}
        if knowledge_off:
            # V10: no knowledge-base blocks and no family quota; the model
            # receives the raw search space plus measured history only.
            self._active_families = []
            self._current_buckets = {}
            self._rule_evidence = {}
            rules_text, rules_audit = "", {}
            terrain_text, terrain_audit = "", {}
            self._rules_audit = {}
        else:
            # Rules and terrain are conditioned on the current search state.
            self._active_families = self._knowledge_active_families()
            self._current_buckets = self._knowledge_current_buckets()
            self._rule_evidence = self._knowledge_rule_evidence()
            book = self._rules
            if settings["rule_evidence_policy"] == "filter":
                dropped = evidence_module.filter_ids(
                    self._rule_evidence, "filter",
                    int(settings["rule_min_direct"] or 2))
                if dropped:
                    book = dict(self._rules)
                    book["rules"] = [rule for rule in self._rules.get("rules") or []
                                     if str(rule.get("rule_id")) not in dropped]
            rules_text, rules_audit = rules_module.render_rules(
                book, self._knowledge_rule_context(), self._rule_evidence)
            self._rules_audit = rules_audit

            terrain_text, terrain_audit = terrain_module.summarize(
                landscape=self._landscape,
                rows=rows,
                all_rows=rows,
                queue=self._queue,
                round_index=round_index,
                task_type=self.exp_config.task_type,
                window=settings["candidate_window"],
                step=settings["candidate_step"],
                max_families=settings["max_families"],
                max_directions=settings["max_directions"],
                max_sparse_regions=settings["max_sparse_regions"],
                source_rank=self._ranked_sources,
                source_sim=self._source_sim,
                family_policy=settings["family_policy"],
                anchor_policy=settings["anchor_policy"],
                explore_slots=settings["explore_slots"],
                aggregate_weight=settings["aggregate_weight"],
                record_cap=settings["record_cap"],
                source_policy=settings["source_policy"],
                source_top_k=settings["source_top_k"],
                skip_empty_families=settings["skip_empty_families"],
            )
        tried = sorted({str(row.get("family") or "") for row in rows
                        if row.get("family")})
        context = {
            "task_type": self.exp_config.task_type,
            "dataset": self.exp_config.dataset,
            "n_eval": len(rows),
            "n_candidates": slots,
            "search_space_block": self._search_space_block,
            "dataset_profile": self._dataset_profile,
            "history_block": prompt_module.build_history_block(
                rows, self.exp_config.task_type),
            "family_block": prompt_module.build_family_block(
                rows, settings["shrinkage_lambda"],
                available_families=space_module.family_names(self.cs)),
            "rules_block": rules_text,
            "terrain_block": terrain_text,
            "tried_block": ("" if prompt_variant == "v9"
                            else prompt_module.build_tried_block(
                                rows, scope=settings.get("tried_scope") or "all")),
            "reflection_block": (prompt_module.build_reflection_block(rows)
                                 if prompt_variant == "slots" else ""),
            "slot_block": (prompt_module.build_slot_block(
                rows, self.exp_config.task_type,
                space_module.family_names(self.cs))
                if prompt_variant == "slots" else ""),
            "tried_models": ", ".join(tried) if tried else "(none)",
        }
        if prompt_variant == "slots":
            system_prompt = prompt_module.SLOTS_SYSTEM_PROMPT
            user = prompt_module.build_slots_user_prompt(context)
        elif prompt_variant == "lean":
            system_prompt = prompt_module.LEAN_SYSTEM_PROMPT
            user = prompt_module.build_lean_user_prompt(context)
        else:
            system_prompt = prompt_module.SYSTEM_PROMPT
            user = prompt_module.build_user_prompt(context)
        seen = {str(row.get("fingerprint")) for row in rows if row.get("fingerprint")}
        record = generate_module.generate_round(
            system=system_prompt,
            user=user,
            name=f"kamg_cash_v11_round_{round_index:02d}",
            validate=self._validate_item,
            seen=seen,
            seed=settings["llm_seed"],
            temperature=settings["temperature"],
            expected=slots,
            repair_attempts=settings["repair_attempts"],
            repair_variant=settings.get("repair_variant") or "v9",
        )
        accepted = list(record.get("accepted") or [])[:slots]
        if record.get("error"):
            self._round_failures += 1
            if settings["on_llm_failure"] == "abort" or settings["require_llm"]:
                self._log_round(round_index, slots, accepted, record, terrain_audit,
                                rules_audit=rules_audit,
                                random_filled=0, aborted=True)
                raise RuntimeError(
                    f"KAMG-CASH LLM call failed in round {round_index}: "
                    f"{record.get('error')}")
        for item in accepted:
            family = str(item.get("family") or "")
            rule_ids = (
                [] if knowledge_off else
                rules_module.rule_ids_for_config(
                    self._rules, family, dict(item.get("config") or {}),
                    self._current_buckets))
            self._pending.append({
                "slot": f"G{round_index}-{len(self._pending) + 1}",
                "action": ("LLM_REPAIR" if item.get("origin") == "repair"
                           else "LLM"),
                "family": item.get("family"),
                "round": round_index,
                "queue_index": None,
                "source_dataset": None,
                "config": dict(item.get("config") or {}),
                "fingerprint": str(item.get("fingerprint") or ""),
                "detail": {
                    "why": item.get("why") or "",
                    "source": item.get("source") or "",
                    "slot_directive": item.get("slot") or "",
                    "analysis": record.get("analysis") or "",
                    "rule_ids": rule_ids,
                },
            })
        for item in accepted:
            if item.get("fingerprint"):
                seen.add(str(item["fingerprint"]))
        filled = 0
        while len(self._pending) < slots and settings["random_fill"]:
            candidate = self._random_candidate(seen, round_index)
            if candidate is None:
                break
            self._pending.append(candidate)
            filled += 1
            self._random_fills += 1
        self._log_round(round_index, slots, accepted, record, terrain_audit,
                        rules_audit=rules_audit,
                        random_filled=filled, aborted=False)
        self._update_stage2_diagnostics()

    def _family_priority_list(self) -> list[tuple[str, dict]]:
        best: dict[str, dict] = {}
        counts: dict[str, int] = {}
        for row in self._history_rows:
            fam = str(row.get("family") or "")
            if not fam:
                continue
            counts[fam] = counts.get(fam, 0) + 1
            if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
                continue
            if row.get("cost") is None:
                continue
            try:
                cost = float(row["cost"])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(cost):
                continue
            prev = best.get(fam)
            if prev is None or self._selection_key(row) < self._selection_key(prev):
                best[fam] = row
        if not best:
            return []
        costs = [float(row["cost"]) for row in best.values()]
        lo, hi = min(costs), max(costs)
        total = max(1, len(self._history_rows))
        ranked = []
        for fam, row in best.items():
            cost = float(row["cost"])
            quality = 1.0 if hi <= lo else 1.0 - (cost - lo) / (hi - lo)
            n = max(1, counts.get(fam, 1))
            score = quality + 0.7 * math.sqrt(math.log(total + 2.0) / (n + 1.0))
            ranked.append((score, fam, row))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [(fam, row) for _score, fam, row in ranked]

    def _fill_polish_slot(self) -> None:
        settings = self._stage2_options
        if self._polish_used >= int(settings.get("polish_trials") or 0):
            return
        seen = set(self._evaluated) | {str(item.get("fingerprint") or "")
                                       for item in self._pending}
        candidate = self._propose_polish_candidate(seen)
        if candidate is None:
            candidate = self._random_candidate(seen, self._round_index or 1)
        if candidate is None:
            return
        self._polish_used += 1
        candidate["slot"] = candidate.get("slot") or f"P{self._polish_used}"
        candidate["round"] = self._round_index
        self._pending.append(candidate)

    def _propose_polish_candidate(self, seen: set[str]) -> Optional[dict]:
        settings = self._stage2_options
        ranked = self._family_priority_list()
        if not ranked:
            return None
        # Cycle across top families to balance local exploitation and diversity.
        limit = min(3, len(ranked))
        family, base_row = ranked[self._polish_used % limit]
        base_cfg = dict(base_row.get("config") or {})
        rng = np.random.default_rng(
            int(getattr(self.exp_config, "random_state", 0) or 0) * 100003
            + int(self._round_index) * 991 + int(self._polish_used) * 37 + 11)
        family_rows = [row for row in self._history_rows
                       if str(row.get("family") or "") == family]
        # 1) GP-EI guided local candidates on the target family.
        if len(family_rows) >= 4:
            gp, y, encoder = _KB_MCTS.fit_family_gp(
                self.cs, family, self._history_rows,
                alpha=1e-3, seed=int(getattr(self.exp_config, "random_state", 42) or 42))
            if gp is not None and encoder is not None:
                pool = _KB_MCTS.local_configs(self.cs, family, base_cfg, rng,
                                              count=24, radius=0.20)
                pool = [cfg for cfg in pool
                        if self._fingerprint(cfg) not in seen]
                idx = _KB_MCTS.ei_pick(gp, y, encoder, pool) if pool else None
                if idx is not None and 0 <= idx < len(pool):
                    cfg = dict(pool[idx])
                    fp = self._fingerprint(cfg)
                    if fp not in seen:
                        seen.add(fp)
                        return {
                            "slot": f"P{self._polish_used + 1}",
                            "action": "KB_MCTS_GP",
                            "family": family,
                            "round": self._round_index,
                            "queue_index": None,
                            "source_dataset": None,
                            "config": cfg,
                            "fingerprint": fp,
                            "detail": {"proposal": "gp_ei", "base_trial": base_row.get("trial")},
                        }
        # 2) Knowledge-base terrain edge action.
        try:
            cand_sources = [
                (str(name), int(rank), float(sim))
                for name, (rank, sim) in sorted(
                    (self._ranked_sources or {}).items(),
                    key=lambda item: item[1][0])
            ]
            activated = self._landscape.activate(family, cand_sources)
            key = self._landscape.combo_from_config(activated, base_cfg)
            node_key, _dist = self._landscape.nearest_node(activated, key)
            if node_key:
                for edge in self._landscape.neighborhood(activated, node_key, limit=8):
                    if not edge.get("usable"):
                        continue
                    try:
                        dz = float(edge.get("dz") or 0.0)
                    except (TypeError, ValueError):
                        continue
                    if dz <= 0:
                        continue
                    dst = activated["nodes"].get(edge.get("dst"))
                    if not dst:
                        continue
                    cfg, _notes = _QG_INSTANTIATE.apply_combo(
                        family, dst["combo"], dict(base_cfg),
                        self._landscape, self.cs)
                    if cfg is None:
                        continue
                    fp = self._fingerprint(cfg)
                    if fp in seen:
                        continue
                    seen.add(fp)
                    return {
                        "slot": f"P{self._polish_used + 1}",
                        "action": "KB_MCTS_EDGE",
                        "family": family,
                        "round": self._round_index,
                        "queue_index": None,
                        "source_dataset": None,
                        "config": dict(cfg),
                        "fingerprint": fp,
                        "detail": {"proposal": "kb_edge", "param": edge.get("param"),
                                   "dz": dz, "base_trial": base_row.get("trial")},
                    }
        except Exception:
            pass
        # 3) Deterministic local perturbation fallback.
        local = _KB_MCTS.local_configs(self.cs, family, base_cfg, rng,
                                       count=16, radius=0.25)
        for cfg in local:
            fp = self._fingerprint(cfg)
            if fp in seen:
                continue
            seen.add(fp)
            return {
                "slot": f"P{self._polish_used + 1}",
                "action": "KB_MCTS_LOCAL",
                "family": family,
                "round": self._round_index,
                "queue_index": None,
                "source_dataset": None,
                "config": dict(cfg),
                "fingerprint": fp,
                "detail": {"proposal": "local", "base_trial": base_row.get("trial")},
            }
        return None

    def _log_round(self, round_index: int, slots: int, accepted: list,
                   record: Mapping[str, Any], terrain_audit: Mapping[str, Any],
                   *, rules_audit: Optional[Mapping[str, Any]] = None,
                   random_filled: int, aborted: bool) -> None:
        self._round_log.append({
            "round": round_index,
            "slots": slots,
            "accepted": len(accepted),
            "random_filled": random_filled,
            "issues": list(record.get("issues") or []),
            "error": record.get("error"),
            "aborted": aborted,
            "repair_used": bool(record.get("repair_used")),
            "analysis": record.get("analysis") or "",
            "response_file": record.get("response_file"),
            "terrain": _json_safe(terrain_audit),
            "rules": _json_safe(rules_audit or {}),
            "active_families": list(self._active_families),
            "current_buckets": _json_safe(self._current_buckets),
            "sources": Counter(str(item.get("source") or "") for item in accepted),
        })

    # ── HPO interface ─────────────────────────────────────────────────
    def _selection_key(self, row: Mapping[str, Any]) -> tuple:
        cost = row.get("cost")
        if cost is None:
            return (float("inf"), float("inf"))
        if self.exp_config.task_type == "classification":
            secondary = row.get("log_loss")
        else:
            secondary = row.get("mae")
        try:
            secondary = float(secondary) if secondary is not None else float("inf")
        except (TypeError, ValueError):
            secondary = float("inf")
        if not math.isfinite(secondary):
            secondary = float("inf")
        return (float(cost), secondary)

    def ask(self):
        self._ensure_ready()
        budget = int(self.exp_config.max_iterations)
        if self._served >= budget:
            raise StopIteration("KAMG-CASH budget exhausted")
        self._ensure_stage2()

        # Queue warm-up: queue order, no family/source caps.
        while self._queue_cursor < self._warm_limit:
            index = self._queue_cursor
            self._queue_cursor += 1
            candidate = self._queue_candidate(index)
            if candidate["fingerprint"] in self._evaluated:
                continue
            self._served += 1
            self._inflight = candidate
            return self._trial(candidate)

        self._phase = "llm"
        if not self._pending:
            self._start_round()
        if not self._pending and self._served < budget:
            settings = self._stage2_options
            if (str(settings.get("search_variant") or "legacy") == "kb_mcts"
                    and self._polish_used < int(settings.get("polish_trials") or 0)):
                self._fill_polish_slot()
        if not self._pending:
            raise StopIteration("KAMG-CASH candidate exhaustion")
        candidate = self._pending.pop(0)
        if candidate["fingerprint"] in self._evaluated:
            # Pending duplicates are prevented at construction time; skip
            # defensively without spending budget.
            return self.ask()
        self._served += 1
        self._inflight = candidate
        return self._trial(candidate)

    def _trial(self, candidate: Mapping[str, Any]):
        from baselines.core.types import TrialInfo
        return TrialInfo(config=candidate["config"],
                         seed=self.exp_config.random_state)

    def tell(self, info, value, save: bool = True) -> None:
        candidate = self._inflight
        self._inflight = None
        if candidate is None:
            return
        raw_cost = getattr(value, "cost", None)
        status = str(getattr(value, "status", "SUCCESS") or "SUCCESS").upper()
        valid = (isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool)
                 and math.isfinite(float(raw_cost)) and status == "SUCCESS")
        cost = float(raw_cost) if valid else None

        metrics: dict[str, Any] = {}
        fingerprint = str(candidate.get("fingerprint") or "")
        try:
            if self.history.targets and self.history.configs:
                last_config = dict(self.history.configs[-1])
                if self._fingerprint(last_config) == fingerprint:
                    run_value = self.history.targets[-1]
                    for name in ("accuracy", "log_loss", "mse", "rmse", "mae",
                                 "r2", "f1", "precision", "recall"):
                        metrics[name] = getattr(run_value, name, None)
        except Exception:  # noqa: BLE001 - tell must not crash on bookkeeping
            metrics = {}

        row = {
            "trial": self._served,
            "slot": candidate["slot"],
            "action": candidate["action"],
            "family": candidate["family"],
            "round": candidate["round"],
            "queue_index": candidate.get("queue_index"),
            "source_dataset": candidate.get("source_dataset"),
            "cost": cost,
            "status": status,
            "config": dict(candidate["config"]),
            "fingerprint": fingerprint,
            "accuracy": metrics.get("accuracy"),
            "log_loss": metrics.get("log_loss"),
            "mse": metrics.get("mse"),
            "mae": metrics.get("mae"),
            "detail": dict(candidate.get("detail") or {}),
        }
        self._history_rows.append(row)
        self._evaluated.add(fingerprint)
        family = str(candidate.get("family") or "")
        self._family_attempts[family] = self._family_attempts.get(family, 0) + 1
        self._family_tried.add(family)
        self._served_candidates.append({
            "slot": candidate["slot"], "action": candidate["action"],
            "family": family, "cost": cost, "status": status,
            "round": candidate["round"], "config": dict(candidate["config"]),
            "detail": dict(candidate.get("detail") or {}),
        })
        if valid:
            key = self._selection_key(row)
            if not self._best or key < self._selection_key_cache:
                self._selection_key_cache = key
                self._best = {
                    "slot": candidate["slot"], "cost": cost, "family": family,
                    "config": dict(candidate["config"]),
                    "log_loss": row.get("log_loss"), "mae": row.get("mae"),
                }
        self._update_stage2_diagnostics()

    # ── audit ─────────────────────────────────────────────────────────
    def _update_stage2_diagnostics(self) -> None:
        if not self._stage2_ready:
            return
        actions = Counter(entry["action"] for entry in self._served_candidates)
        sources = Counter()
        for row in self._history_rows:
            if row.get("action") in {"LLM", "LLM_REPAIR"}:
                sources[str((row.get("detail") or {}).get("source") or "")] += 1
        audit = dict(self._stage2_audit)
        audit.update({
            "progress": {
                "served": self._served,
                "budget": int(self.exp_config.max_iterations),
                "phase": self._phase,
                "queue_cursor": self._queue_cursor,
                "warm_budget": self._warm_budget,
                "warm_limit": self._warm_limit,
                "round_index": self._round_index,
                "pending": len(self._pending),
                "random_fills": self._random_fills,
                "polish_used": getattr(self, "_polish_used", 0),
                "round_failures": self._round_failures,
            },
            "action_counts": dict(actions),
            "source_counts": dict(sources),
            "n_unique_configs": len(self._evaluated),
            "best": ({key: self._best.get(key) for key in
                      ("slot", "cost", "family", "config", "log_loss", "mae")}
                     if self._best else None),
            "llm_calls": len(self._round_log),
            "llm_failures": sum(1 for entry in self._round_log
                                if entry.get("error")),
            "rounds": list(self._round_log),
            "trials": [{
                key: row.get(key) for key in
                ("trial", "slot", "action", "family", "round", "queue_index",
                 "source_dataset", "cost", "status", "accuracy", "log_loss",
                 "mse", "mae")
            } | {"rule_ids": (row.get("detail") or {}).get("rule_ids")}
                for row in self._history_rows],
            "v8": {
                "active_families": list(self._active_families),
                "current_buckets": _json_safe(self._current_buckets),
                "rule_evidence": evidence_module.summary(self._rule_evidence),
                "rule_evidence_detail": _json_safe(self._rule_evidence),
                "rules_audit": _json_safe(self._rules_audit),
                "switches": {
                    key: self._stage2_options.get(key) for key in (
                        "compat_v7", "rule_task_filter", "rule_family_filter",
                        "rule_interval_filter", "rule_max_rendered",
                        "rule_evidence_policy", "rule_min_direct",
                        "family_policy", "explore_slots", "anchor_policy",
                        "source_policy", "source_top_k", "aggregate_weight",
                        "record_cap", "skip_empty_families",
                        "prompt_variant", "repair_variant", "fallback_variant",
                        "validation_variant", "tried_scope", "search_variant",
                        "polish_trials")
                },
            },
        })
        safe = _json_safe(audit)
        self.diagnostics["krg_cash"] = safe
        # Backward-compatible alias for earlier analysis scripts; new code
        # should read ``krg_cash``.
        self.diagnostics["kamg_cash"] = safe
        pipeline = {
            "method": "KRG-CASH",
            "stage1": self._STAGE1,
            "stage2": self._STAGE2,
            "stage1_description": "historical-configuration retrieval queue",
            "stage2_description": "knowledge-guided LLM neighbourhood search",
        }
        if isinstance(self.diagnostics, dict):
            self.diagnostics["pipeline"] = pipeline
        if isinstance(self.recommendation, dict):
            self.recommendation["krg_cash"] = safe
            self.recommendation["kamg_cash"] = safe
            self.recommendation["pipeline"] = pipeline

