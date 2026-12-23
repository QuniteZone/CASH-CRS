"""Compact, English rendering of the actual ``ConfigurationSpace``.

The layout follows the real prompt instance in design document section 3.6:
one block per model, one line per parameter, with type / domain / default.
Condition switches (``*_mode``) are omitted: they are set by code and must not
be written by the LLM.  Activation conditions and forbidden clauses are not
expanded here; the compact form keeps the prompt near 7k characters and the
hard constraints in the prompt already tell the LLM not to invent values.
"""
from __future__ import annotations

from typing import Any, Iterable

from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    NormalFloatHyperparameter,
    NormalIntegerHyperparameter,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)


def _num(value: Any) -> str:
    """Readable number without trailing ``.0`` and without precision noise."""
    if isinstance(value, bool):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return str(value)
    if number.is_integer() and abs(number) < 1e16:
        return str(int(number))
    return f"{number:g}"


def _hyperparameter_line(hp: Any) -> str:
    name = hp.name
    if isinstance(hp, Constant):
        return f"{name}: fixed {_num(hp.value)}"

    default = getattr(hp, "default_value", None)
    if isinstance(hp, (UniformFloatHyperparameter, NormalFloatHyperparameter)):
        log = " (log)" if bool(getattr(hp, "log", False)) else ""
        return (f"{name}: float [{_num(hp.lower)}, {_num(hp.upper)}]{log} "
                f"default {_num(default)}")
    if isinstance(hp, (UniformIntegerHyperparameter, NormalIntegerHyperparameter)):
        return (f"{name}: int [{_num(hp.lower)}, {_num(hp.upper)}] "
                f"default {_num(default)}")
    if isinstance(hp, CategoricalHyperparameter):
        choices = [str(choice) for choice in hp.choices]
        return f"{name}: one of {choices} default {_num(default)}"
    if isinstance(hp, OrdinalHyperparameter):
        choices = [str(choice) for choice in hp.sequence]
        return f"{name}: one of {choices} default {_num(default)}"
    # Unknown ConfigSpace type: describe what is known instead of crashing.
    lower = getattr(hp, "lower", None)
    upper = getattr(hp, "upper", None)
    if lower is not None and upper is not None:
        return (f"{name}: [{_num(lower)}, {_num(upper)}] "
                f"default {_num(default)}")
    return f"{name}: default {_num(default)}"


def family_names(cs) -> list[str]:
    """Available model families, in search-space order."""
    try:
        return [str(choice) for choice in cs["__choice__"].choices]
    except Exception:  # noqa: BLE001 - malformed space is reported upstream
        return []


def render_search_space(cs) -> str:
    """Render models, parameters, domains and defaults.

    Parameters whose name ends in ``_mode`` are condition switches managed by
    ``deactivate_inactive_hyperparameters``; they are excluded from the prompt
    so the LLM cannot set them directly.
    """
    families = family_names(cs)
    lines = [f"Available families ({len(families)}): " + ", ".join(families), ""]
    for family in families:
        prefix = f"{family}__"
        members: Iterable[Any] = [
            hp for hp in cs.values()
            if hp.name.startswith(prefix) and not hp.name.endswith("_mode")
        ]
        lines.append(f"- {family}")
        for hp in sorted(members, key=lambda item: item.name):
            short = hp.name[len(prefix):]
            lines.append(f"    {short}: {_hyperparameter_line(hp).split(': ', 1)[1]}")
    return "\n".join(lines)
