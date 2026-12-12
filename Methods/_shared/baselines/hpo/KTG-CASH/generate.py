"""LLM 生成层：调用、解析、结构校验、一次修复重试。

凭据只从环境变量读取；诊断只记录“是否设置”，不记录密钥值。原始回复
（截断）与提示词写入运行目录，便于复核。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from baselines.core.llm_client import (
    LLMClientError,
    call_llm,
    extract_json,
    strip_thinking,
)
from baselines.core.utils import get_logger

from . import prompt as prompt_module
from .schema import next_family_of, validate_round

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
    except OSError as exc:  # pragma: no cover - 磁盘问题不中断实验
        log.warning("KTG-CASH: 无法写入提示词快照: %s", exc)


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
    except Exception as exc:  # noqa: BLE001 - 网络/SDK 异常统一上报
        return "", f"{type(exc).__name__}: {exc}"
    return raw, None


def generate_round(context: Mapping[str, Any], round_index: int,
                   expected_modes: Mapping[str, int], *,
                   classification: bool, seed: Optional[int] = None,
                   prompt_name: Optional[str] = None) -> dict:
    """生成并校验一轮；失败时按 ``REPAIR_ATTEMPTS`` 带错误修复一次。"""
    system = prompt_module.build_system_prompt(
        expected_modes, classification,
        family_choice=bool(context.get("family_choice_enabled")))
    user = prompt_module.build_user_prompt(context, round_index, expected_modes)
    name = prompt_name or f"ktg_cash_round_{round_index:02d}"
    record: dict[str, Any] = {
        "round": round_index, "mode": "llm", "error": None,
        "attempts": [], "raw": "", "payload": None, "next_family": None,
    }
    raw, error = _call(system, user, name, seed)
    record["attempts"].append({"kind": "initial", "error": error,
                               "raw": str(raw)[:2000]})
    if error:
        record["error"] = error
        return record

    payload = extract_json(raw)
    candidates, message = validate_round(payload, expected_modes, round_index)
    if not str(raw).strip():
        # call_llm 成功但正文为空：推理模型把 max_tokens 全花在 reasoning
        # 上时就是这个表现（finish_reason=length）。给审计一个明确的说法。
        message = "LLM 返回空内容（可能 max_tokens 被推理过程耗尽）"
    if message is None:
        record.update(payload=payload, raw=strip_thinking(raw),
                      next_family=next_family_of(payload), candidates=candidates)
        return record

    record["attempts"][-1]["validation"] = message
    for attempt in range(max(REPAIR_ATTEMPTS, 0)):
        repair = prompt_module.build_repair_prompt(user, raw, [message])
        raw, error = _call(system, repair, f"{name}_repair{attempt + 1}", seed)
        record["attempts"].append({"kind": "repair", "error": error,
                                   "raw": str(raw)[:2000]})
        if error:
            record["error"] = error
            return record
        payload = extract_json(raw)
        candidates, message = validate_round(payload, expected_modes, round_index)
        if message is None:
            record.update(payload=payload, raw=strip_thinking(raw),
                          next_family=next_family_of(payload),
                          candidates=candidates, mode="llm_repair")
            return record
    record["error"] = message
    record["raw"] = str(raw)[:3000]
    return record


# ── v6：自由配置提议（AMG 式）────────────────────────────────────────
# 与 ``generate_round`` 的区别：不要求候选落在某个激活块/节点上，也不要求
# 按 mode 配额。LLM 直接写一个完整配置，结构校验只查“族 + hyperparameters
# 是不是对象”；能不能执行由调用方用 ConfigSpace 判定，失败就当这条提议
# 不存在，绝不随机顶替。
def _validate_free(payload: Any) -> Optional[str]:
    if not isinstance(payload, Mapping):
        return "回复必须是 JSON 对象"
    family = payload.get("family")
    if not isinstance(family, str) or not family.strip():
        return "family 必须是字符串"
    hps = payload.get("hyperparameters")
    if not isinstance(hps, Mapping):
        return "hyperparameters 必须是对象"
    if not hps:
        return "hyperparameters 不能为空"
    if any(not isinstance(key, str) for key in hps):
        return "hyperparameters 的键必须是参数名字符串"
    return None


def generate_free(context: Mapping[str, Any], call_index: int, *,
                  temperature: Optional[float] = None,
                  seed: Optional[int] = None) -> dict:
    """让 LLM 直接给出完整配置；失败返回带 ``error`` 的记录。"""
    system = prompt_module.build_free_system_prompt()
    user = prompt_module.build_free_prompt(context)
    name = f"ktg_cash_free_{call_index:02d}"
    record: dict[str, Any] = {
        "call": call_index, "mode": "free", "error": None,
        "attempts": [], "raw": "", "payload": None,
    }
    raw, error = _call(system, user, name, seed, temperature)
    record["attempts"].append({"kind": "initial", "error": error,
                               "raw": str(raw)[:2000]})
    if error:
        record["error"] = error
        return record

    payload = extract_json(raw)
    message = _validate_free(payload)
    if not str(raw).strip():
        # 与 generate_round 同因：推理模型把 max_tokens 花在 reasoning 上。
        message = "LLM 返回空内容（可能 max_tokens 被推理过程耗尽）"
    if message is None:
        record.update(payload=payload, raw=strip_thinking(raw))
        return record

    record["attempts"][-1]["validation"] = message
    for attempt in range(max(REPAIR_ATTEMPTS, 0)):
        repair = prompt_module.build_repair_prompt(user, raw, [message])
        raw, error = _call(system, repair, f"{name}_repair{attempt + 1}",
                           seed, temperature)
        record["attempts"].append({"kind": "repair", "error": error,
                                   "raw": str(raw)[:2000]})
        if error:
            record["error"] = error
            return record
        payload = extract_json(raw)
        message = _validate_free(payload)
        if message is None:
            record.update(payload=payload, raw=strip_thinking(raw),
                          mode="free_repair")
            return record
    record["error"] = message
    record["raw"] = str(raw)[:3000]
    return record
