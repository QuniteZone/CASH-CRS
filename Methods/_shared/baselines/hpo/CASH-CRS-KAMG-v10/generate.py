"""LLM transport and one-shot repair for KAMG-CASH.

Transport and credential handling are shared with KTG-CASH (same environment
variables and prompt snapshots).  This module only adds the multi-config
contract: one call returns up to five ``{model, hyperparameters, why, source}``
items, each validated by a caller-supplied callback.
"""
from __future__ import annotations

import json
import re
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from baselines.core.llm_client import extract_json, strip_thinking

from . import prompt as prompt_module

_BASE = import_module("baselines.hpo.CASH-CRS-KAMG-v10.ktg_transport")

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


def _balanced_from(text: str, start: int):
    """Return (substring, end_index_exclusive) for the balanced JSON value."""
    if start >= len(text) or text[start] not in "{[":
        return None, start
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1], i + 1
    return None, start


def _has_config_items(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for key in ("configs", "proposals", "configurations", "recommendations"):
            value = obj.get(key)
            if isinstance(value, list) and value:
                return True
    return False


def _extract_payload(raw: str) -> Any:
    """Extract the most plausible JSON payload, preferring one with configs."""
    text = strip_thinking(raw or "")
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text,
                             flags=re.DOTALL | re.IGNORECASE):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    i = 0
    while i < len(text):
        if text[i] in "{[":
            sub, end = _balanced_from(text, i)
            if sub:
                candidates.append(sub)
                i = end
                continue
        i += 1
    candidates.append(text)
    first = None
    seen_candidates = set()
    for candidate in candidates:
        if candidate in seen_candidates:
            continue
        seen_candidates.add(candidate)
        fixed = re.sub(r"(?<![\d])\.(\d)", r"0.\1", candidate)
        try:
            parsed = json.loads(fixed)
        except Exception:
            continue
        if not isinstance(parsed, (dict, list)):
            continue
        if _has_config_items(parsed):
            return parsed
        if first is None:
            first = parsed
    return first


def _normalize_item(item: Mapping[str, Any]) -> dict:
    """Accept common schema aliases emitted by the LLM."""
    data = dict(item)
    if not isinstance(data.get("model"), str) or not str(data.get("model")).strip():
        for key in ("family", "algorithm", "name"):
            if isinstance(data.get(key), str) and data[key].strip():
                data["model"] = data[key]
                break
    nested = data.get("config")
    if isinstance(nested, Mapping):
        if not isinstance(data.get("model"), str):
            for key in ("model", "family", "algorithm", "name"):
                if isinstance(nested.get(key), str) and nested[key].strip():
                    data["model"] = nested[key]
                    break
        if not isinstance(data.get("hyperparameters"), Mapping):
            for key in ("hyperparameters", "parameters", "params", "hyperparams"):
                if isinstance(nested.get(key), Mapping):
                    data["hyperparameters"] = nested[key]
                    break
            else:
                meta = {"model", "family", "algorithm", "name", "why", "source",
                        "slot", "reason"}
                values = {k: v for k, v in nested.items()
                          if k not in meta and not isinstance(v, (dict, list))}
                if values:
                    data["hyperparameters"] = values
    if not isinstance(data.get("hyperparameters"), Mapping):
        for key in ("parameters", "params", "hyperparams", "hyper_parameters"):
            if isinstance(data.get(key), Mapping):
                data["hyperparameters"] = data[key]
                break
    if not isinstance(data.get("hyperparameters"), Mapping):
        meta = {"model", "family", "algorithm", "name", "why", "source", "slot",
                "reason", "config", "analysis", "configs"}
        flat = {k: v for k, v in data.items()
                if k not in meta and not isinstance(v, (dict, list))}
        if flat:
            data["hyperparameters"] = flat
    return data


def _validate_payload(payload: Any, validate: Callable, seen: set[str],
                      expected: int, origin: str = "initial") -> tuple[list[dict], list[str], str]:
    """Structural checks, then delegate item validation to ``validate``."""
    if isinstance(payload, list):
        payload = {"configs": payload}
    if not isinstance(payload, Mapping):
        return [], ["the response must be a JSON object with `analysis` and `configs`"], ""
    analysis = payload.get("analysis")
    analysis = analysis if isinstance(analysis, str) else ""
    items = payload.get("configs")
    if not isinstance(items, list) or not items:
        for key in ("proposals", "configurations", "recommendations"):
            candidate = payload.get(key)
            if isinstance(candidate, list) and candidate:
                items = candidate
                break
    if not isinstance(items, list) or not items:
        if any(isinstance(payload.get(key), str)
               for key in ("model", "family", "algorithm")):
            items = [payload]
    if not isinstance(items, list) or not items:
        return [], ["`configs` must be a non-empty list of configuration objects"], analysis

    records: list[dict] = []
    issues: list[str] = []
    local_seen = set(seen)
    for index, raw_item in enumerate(items[:max(1, int(expected))], start=1):
        if not isinstance(raw_item, Mapping):
            issues.append(f"config {index}: must be an object")
            continue
        item = _normalize_item(raw_item)
        model = item.get("model")
        hyperparameters = item.get("hyperparameters")
        if not isinstance(model, str) or not model.strip():
            issues.append(f"config {index}: `model` must be a non-empty string")
            continue
        if not isinstance(hyperparameters, Mapping):
            issues.append(f"config {index}: `hyperparameters` must be an object")
            continue
        source = str(item.get("source") or "explore").strip().lower()
        if source not in ALLOWED_SOURCES:
            aliases = {"rule": "common", "rules": "common", "knowledge": "common",
                       "terrain": "local", "prior": "history", "random": "explore",
                       "new": "explore", "intuition": "explore", "model": "explore"}
            source = aliases.get(source, "explore")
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
        record["slot"] = str(item.get("slot") or "")
        record["origin"] = origin
        records.append(record)
    return records, issues, analysis


def generate_round(*, system: str, user: str, name: str,
                   validate: Callable[[Mapping[str, Any], set[str]],
                                      tuple[Optional[dict], list[str]]],
                   seen: Optional[set[str]] = None,
                   seed: Optional[int] = None,
                   temperature: Optional[float] = None,
                   expected: int = 5,
                   repair_attempts: int = 1,
                   repair_variant: str = "v9") -> dict:
    """Call the LLM once, validate, and repair invalid items once.

    ``validate(item, seen)`` returns ``(record, errors)``.  ``record`` must
    contain ``config`` and ``fingerprint``.  ``seen`` is not mutated by this
    function; the repair validator unions newly accepted fingerprints itself.

    ``repair_variant="full"`` (V10) re-sends the original user prompt plus
    the issue list, and allows the repaired response to repeat configurations
    accepted from the initial response without treating them as duplicates.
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
        payload = _extract_payload(raw)
        if payload is None:
            raise ValueError("no JSON object found")
    except Exception as exc:  # noqa: BLE001 - malformed JSON is a repairable issue
        payload = None
        issues = [f"the response is not valid JSON: {type(exc).__name__}: {exc}"]
        analysis = ""
        record["issues"] = _issues_text(issues)
    else:
        accepted, issues, analysis = _validate_payload(
            payload, validate, seen, expected, origin="initial")
        record["analysis"] = analysis
        record["accepted"] = accepted
        record["issues"] = _issues_text(issues)
        if not record["issues"]:
            return record

    initial_accepted = list(record.get("accepted") or [])
    initial_fps = {str(item.get("fingerprint")) for item in initial_accepted
                   if item.get("fingerprint")}
    full_repair = str(repair_variant or "v9") == "full"
    if full_repair:
        # Validate repairs against the pre-round evaluated set.  Repeating a
        # configuration that was already accepted in this round is allowed
        # and filtered below rather than reported as a fresh issue.
        seen_repair = set(seen)
    else:
        seen_repair = set(seen)
        seen_repair.update(initial_fps)

    record["attempts"][-1]["validation"] = list(record["issues"])
    for attempt in range(max(0, int(repair_attempts))):
        if full_repair:
            repair = prompt_module.build_full_repair_prompt(
                user, record["issues"], expected=expected)
        else:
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
            payload = _extract_payload(raw)
            if payload is None:
                raise ValueError("no JSON object found")
        except Exception as exc:  # noqa: BLE001
            record["issues"] = [
                f"the repair response is not valid JSON: {type(exc).__name__}: {exc}"
            ]
            record["attempts"][-1]["validation"] = list(record["issues"])
            continue
        accepted, issues, analysis = _validate_payload(
            payload, validate, seen_repair, expected, origin="repair")
        if full_repair:
            fresh = [item for item in accepted
                     if str(item.get("fingerprint")) not in initial_fps]
            accepted = fresh
        record["issues"] = _issues_text(issues)
        if accepted:
            record["accepted"] = list(record.get("accepted") or []) + accepted
            seen_repair.update(str(item.get("fingerprint")) for item in accepted
                               if item.get("fingerprint"))
        if not record["issues"]:
            return record
        record["attempts"][-1]["validation"] = list(record["issues"])
    # Remaining invalid items are filled by the caller with random valid
    # configurations; the round itself is not aborted.
    return record
