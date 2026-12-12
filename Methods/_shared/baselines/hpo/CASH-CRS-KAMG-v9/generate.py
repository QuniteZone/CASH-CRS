"""LLM transport and one-shot repair for KAMG-CASH.

Transport and credential handling are shared with KTG-CASH (same environment
variables and prompt snapshots).  This module only adds the multi-config
contract: one call returns up to five ``{model, hyperparameters, why, source}``
items, each validated by a caller-supplied callback.
"""
from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from baselines.core.llm_client import extract_json, strip_thinking

from . import prompt as prompt_module

_BASE = import_module("baselines.hpo.CASH-CRS-KAMG-v9.ktg_transport")

ALLOWED_SOURCES = frozenset({"history", "common", "local", "explore"})


def configure(**kwargs) -> dict:
    """Configure the shared KTG transport layer."""
    return _BASE.configure(**kwargs)


def diagnostics() -> dict:
    return _BASE.diagnostics()


def _save_response(name: str, content: str) -> Optional[str]:
    """Save the raw response next to the prompt snapshot, if enabled."""
    if not getattr(_BASE, "SAVE_PROMPT", False):
        return None
    directory = getattr(_BASE, "PROMPT_DIR", None)
    if not directory:
        return None
    try:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        target = path / f"{name}.response.txt"
        target.write_text(content, encoding="utf-8")
        return str(target)
    except OSError:
        return None


def _call(system: str, user: str, name: str, seed: Optional[int],
          temperature: Optional[float]) -> tuple[str, Optional[str]]:
    return _BASE._call(system, user, name, seed, temperature)


def _issues_text(issues: Sequence[Any]) -> list[str]:
    return [str(issue) for issue in issues if str(issue).strip()]


def _validate_payload(payload: Any, validate: Callable, seen: set[str],
                      expected: int) -> tuple[list[dict], list[str], str]:
    """Structural checks, then delegate item validation to ``validate``."""
    if not isinstance(payload, Mapping):
        return [], ["the response must be a JSON object with `analysis` and `configs`"], ""
    analysis = payload.get("analysis")
    analysis = analysis if isinstance(analysis, str) else ""
    items = payload.get("configs")
    if not isinstance(items, list) or not items:
        return [], ["`configs` must be a non-empty list of configuration objects"], analysis

    records: list[dict] = []
    issues: list[str] = []
    local_seen = set(seen)
    for index, item in enumerate(items[:max(1, int(expected))], start=1):
        if not isinstance(item, Mapping):
            issues.append(f"config {index}: must be an object")
            continue
        model = item.get("model")
        hyperparameters = item.get("hyperparameters")
        if not isinstance(model, str) or not model.strip():
            issues.append(f"config {index}: `model` must be a non-empty string")
            continue
        if not isinstance(hyperparameters, Mapping) or not hyperparameters:
            issues.append(f"config {index}: `hyperparameters` must be a non-empty object")
            continue
        source = str(item.get("source") or "explore").strip().lower()
        if source not in ALLOWED_SOURCES:
            issues.append(
                f"config {index}: `source` must be one of "
                f"{sorted(ALLOWED_SOURCES)}, got {item.get('source')!r}")
            continue
        try:
            record, errors = validate(dict(item), local_seen)
        except Exception as exc:  # noqa: BLE001 - validation must never crash a run
            issues.append(f"config {index}: validation failed: {type(exc).__name__}: {exc}")
            continue
        if errors or record is None:
            issues.extend(f"config {index}: {error}" for error in (errors or ["invalid configuration"]))
            continue
        fingerprint = str(record.get("fingerprint") or "")
        if fingerprint and fingerprint in local_seen:
            issues.append(f"config {index}: duplicate of an evaluated or pending configuration")
            continue
        if fingerprint:
            local_seen.add(fingerprint)
        record["model"] = str(record.get("model") or model)
        record["source"] = source
        record["why"] = str(item.get("why") or "")
        records.append(record)
    return records, issues, analysis


def generate_round(*, system: str, user: str, name: str,
                   validate: Callable[[Mapping[str, Any], set[str]],
                                      tuple[Optional[dict], list[str]]],
                   seen: Optional[set[str]] = None,
                   seed: Optional[int] = None,
                   temperature: Optional[float] = None,
                   expected: int = 5,
                   repair_attempts: int = 1) -> dict:
    """Call the LLM once, validate, and repair invalid items once.

    ``validate(item, seen)`` returns ``(record, errors)``.  ``record`` must
    contain ``config`` and ``fingerprint``.  ``seen`` is not mutated by this
    function; callers should union the returned fingerprints themselves.
    """
    seen = set(seen or set())
    record: dict[str, Any] = {
        "call": name,
        "error": None,
        "attempts": [],
        "analysis": "",
        "accepted": [],
        "issues": [],
        "repair_used": False,
        "response_file": None,
    }
    raw, error = _call(system, user, name, seed, temperature)
    response_file = _save_response(name, raw or "")
    if response_file:
        record["response_file"] = response_file
    record["attempts"].append({
        "kind": "initial", "error": error, "raw": str(raw or "")[:2000],
    })
    if error:
        record["error"] = error
        return record
    if not str(raw or "").strip():
        record["error"] = ("LLM returned empty content (max_tokens may have been "
                           "exhausted by reasoning)")
        return record

    try:
        payload = extract_json(raw)
    except Exception as exc:  # noqa: BLE001 - malformed JSON is a repairable issue
        payload = None
        issues = [f"the response is not valid JSON: {type(exc).__name__}: {exc}"]
        analysis = ""
        record["issues"] = _issues_text(issues)
    else:
        accepted, issues, analysis = _validate_payload(
            payload, validate, seen, expected)
        record["analysis"] = analysis
        record["accepted"] = accepted
        record["issues"] = _issues_text(issues)
        if not record["issues"]:
            return record
        seen.update(str(item.get("fingerprint")) for item in accepted
                    if item.get("fingerprint"))

    record["attempts"][-1]["validation"] = list(record["issues"])
    for attempt in range(max(0, int(repair_attempts))):
        repair = prompt_module.build_repair_prompt(record["issues"])
        repair_name = f"{name}_repair{attempt + 1}"
        raw, error = _call(system, repair, repair_name, seed, temperature)
        saved = _save_response(repair_name, raw or "")
        if saved:
            record["response_file"] = saved
        record["attempts"].append({
            "kind": "repair", "error": error, "raw": str(raw or "")[:2000],
        })
        record["repair_used"] = True
        if error:
            record["error"] = error
            return record
        if not str(raw or "").strip():
            record["error"] = ("LLM returned empty content during repair "
                               "(max_tokens may have been exhausted)")
            return record
        try:
            payload = extract_json(raw)
        except Exception as exc:  # noqa: BLE001
            record["issues"] = [
                f"the repair response is not valid JSON: {type(exc).__name__}: {exc}"
            ]
            record["attempts"][-1]["validation"] = list(record["issues"])
            continue
        accepted, issues, analysis = _validate_payload(
            payload, validate, seen, expected)
        record["issues"] = _issues_text(issues)
        if accepted:
            record["accepted"] = list(record.get("accepted") or []) + accepted
            seen.update(str(item.get("fingerprint")) for item in accepted
                        if item.get("fingerprint"))
        if not record["issues"]:
            return record
        record["attempts"][-1]["validation"] = list(record["issues"])
    # Remaining invalid items are filled by the caller with random valid
    # configurations; the round itself is not aborted.
    return record
