"""LLM transport for KRG-CASH V11 (self-contained).

This is the small transport subset used by the vendored ``generate.py``:
``configure``, ``diagnostics``, ``_call``, ``SAVE_PROMPT`` and ``PROMPT_DIR``.
It intentionally has no dependency on the KTG-CASH method package.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

from baselines.core.llm_client import LLMClientError, call_llm
from baselines.core.utils import get_logger

log = get_logger()

KEY_ENV: tuple[str, ...] = ("DEEPSEEK_API_KEY", "KTG_CASH_API_KEY", "OPENAI_API_KEY")
URL_ENV: tuple[str, ...] = ("KTG_CASH_BASE_URL", "OPENAI_BASE_URL")

LLM_API_KEY: str = os.environ.get("KTG_CASH_API_KEY", "")
LLM_BASE_URL: str = os.environ.get("KTG_CASH_BASE_URL", "")
LLM_MODEL_NAME: str = os.environ.get("KTG_CASH_MODEL", "deepseek-flash")
LLM_TEMPERATURE: float = 0.2
LLM_MAX_TOKENS: int = 4096
LLM_TIMEOUT: int = 300
LLM_MAX_RETRIES: int = 3
REPAIR_ATTEMPTS: int = 1
SAVE_PROMPT: bool = False
PROMPT_DIR: Optional[str] = None


def _first_env(names: Sequence[str]) -> tuple[str, Optional[str]]:
    for name in names:
        value = os.environ.get(name, "")
        if value:
            return value, name
    return "", None


def configure(*, api_key: Optional[str] = None, base_url: Optional[str] = None,
              model: Optional[str] = None, temperature: Optional[float] = None,
              max_tokens: Optional[int] = None, timeout: Optional[int] = None,
              max_retries: Optional[int] = None,
              repair_attempts: Optional[int] = None,
              save_prompt: Optional[bool] = None,
              prompt_dir: Optional[str] = None) -> dict:
    global LLM_API_KEY, LLM_BASE_URL, LLM_MODEL_NAME, LLM_TEMPERATURE
    global LLM_MAX_TOKENS, LLM_TIMEOUT, LLM_MAX_RETRIES, REPAIR_ATTEMPTS
    global SAVE_PROMPT, PROMPT_DIR
    if api_key is not None:
        LLM_API_KEY = str(api_key)
    if base_url:
        LLM_BASE_URL = str(base_url)
    if model:
        LLM_MODEL_NAME = str(model)
    if temperature is not None:
        LLM_TEMPERATURE = float(temperature)
    if max_tokens is not None:
        LLM_MAX_TOKENS = int(max_tokens)
    if timeout is not None:
        LLM_TIMEOUT = int(timeout)
    if max_retries is not None:
        LLM_MAX_RETRIES = int(max_retries)
    if repair_attempts is not None:
        REPAIR_ATTEMPTS = int(repair_attempts)
    if save_prompt is not None:
        SAVE_PROMPT = bool(save_prompt)
    if prompt_dir:
        PROMPT_DIR = str(prompt_dir)
    return diagnostics()


def diagnostics() -> dict:
    _, source = _first_env(KEY_ENV)
    return {
        "api_key_set": bool(LLM_API_KEY or source),
        "api_key_env": source if not LLM_API_KEY else "explicit",
        "candidates": list(KEY_ENV),
        "model": LLM_MODEL_NAME,
        "base_url": LLM_BASE_URL or None,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "repair_attempts": REPAIR_ATTEMPTS,
    }


def _write(name: str, content: str) -> None:
    if not SAVE_PROMPT or not PROMPT_DIR:
        return
    try:
        path = Path(PROMPT_DIR)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{name}.txt").write_text(content, encoding="utf-8")
    except OSError as exc:  # pragma: no cover
        log.warning("CASH-CRS-KAMG-v11: 无法写入提示词快照: %s", exc)


def _call(system: str, user: str, name: str, seed: Optional[int],
          temperature: Optional[float] = None) -> tuple[str, Optional[str]]:
    _write(name, system + "\n\n---\n\n" + user)
    try:
        raw = call_llm(
            user, model=LLM_MODEL_NAME, system_prompt=system,
            api_key=LLM_API_KEY, base_url=LLM_BASE_URL,
            temperature=(LLM_TEMPERATURE if temperature is None
                         else float(temperature)),
            max_tokens=LLM_MAX_TOKENS,
            seed=seed, timeout=LLM_TIMEOUT, max_retries=LLM_MAX_RETRIES,
            key_env=KEY_ENV, url_env=URL_ENV,
        )
    except LLMClientError as exc:
        return "", str(exc)
    except Exception as exc:  # noqa: BLE001
        return "", f"{type(exc).__name__}: {exc}"
    return raw, None
