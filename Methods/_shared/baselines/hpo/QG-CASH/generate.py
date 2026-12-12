"""QG-CASH 的 LLM 调用层：结构校验 → 实例化校验 → 一次带原因的修复。

调用、凭据与提示词落盘全部复用 ``KTG-CASH.generate``（模块级的
``configure`` / ``diagnostics`` / ``_call`` / ``REPAIR_ATTEMPTS``），本模块
只替换提示词与校验顺序。

与 KTG 的 ``generate_free`` 的区别：实例化（族别名、参数存在性、数值裁剪、
条件开关、去重、槽位新颖度）由调用方以 ``validate`` 回调传入，因此修复
提示词里写的是**具体**失败原因，而不是笼统的“格式不对”。
"""
from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, Mapping, Optional

from baselines.core.llm_client import extract_json, strip_thinking

from . import prompt as prompt_module

# 模块名含连字符，只能按名字动态导入。
base = import_module("baselines.hpo.KTG-CASH.generate")


def configure(**kwargs):
    """与 KTG-CASH 共用同一套客户端模块级设置。"""
    return base.configure(**kwargs)


def diagnostics() -> dict:
    return base.diagnostics()


def _structural_errors(payload: Any) -> list[str]:
    if not isinstance(payload, Mapping):
        return ["回复必须是 JSON 对象"]
    family = payload.get("family")
    if not isinstance(family, str) or not family.strip():
        return ["family 必须是字符串"]
    hps = payload.get("hyperparameters")
    if not isinstance(hps, Mapping):
        return ["hyperparameters 必须是对象"]
    if not hps:
        return ["hyperparameters 不能为空"]
    if any(not isinstance(key, str) for key in hps):
        return ["hyperparameters 的键必须是参数名字符串"]
    return []


def generate_free(context: Mapping[str, Any], call_index: int, *,
                  temperature: Optional[float] = None,
                  seed: Optional[int] = None,
                  validate: Optional[Callable[[Mapping[str, Any]],
                                              tuple[Optional[dict], list[str]]]] = None,
                  ) -> dict:
    """让 LLM 写一条完整配置；失败返回带 ``error`` / ``errors`` 的记录。"""
    system = prompt_module.build_system_prompt()
    user = prompt_module.build_free_prompt(context)
    name = f"qg_cash_free_{int(call_index):03d}"
    record: dict[str, Any] = {
        "call": int(call_index), "mode": "free", "error": None,
        "errors": [], "attempts": [], "raw": "", "payload": None,
        "config": None,
        # 传输层失败（超时/鉴权/网络）与“内容不可执行”必须分开：前者按
        # ``on_llm_failure`` 处理（中止或降级），后者只回退到队列补位。
        "transport_error": False,
    }

    def attempt(system_prompt: str, user_prompt: str, label: str):
        raw_text, error = base._call(system_prompt, user_prompt, label,
                                     seed, temperature)
        record["attempts"].append({"kind": label, "error": error,
                                   "raw": str(raw_text)[:2000]})
        if error:
            return raw_text, error, None, None, ["LLM 调用失败: " + str(error)]
        payload = extract_json(raw_text)
        errors = _structural_errors(payload)
        config = None
        if not errors:
            if not str(raw_text).strip():
                # 推理模型把 max_tokens 全花在 reasoning 上时就是这个表现。
                errors = ["LLM 返回空内容（可能 max_tokens 被推理过程耗尽）"]
            elif validate is not None:
                config, errors = validate(payload)
        return raw_text, None, payload, config, list(errors or [])

    raw, error, payload, config, errors = attempt(system, user, name)
    if error is None and not errors:
        record.update(payload=payload, raw=strip_thinking(raw), config=config)
        return record
    if error is not None:
        record["error"] = error
        record["errors"] = errors
        record["transport_error"] = True
        return record

    record["attempts"][-1]["validation"] = "; ".join(errors)
    for index in range(max(int(getattr(base, "REPAIR_ATTEMPTS", 1) or 0), 0)):
        repair = prompt_module.build_repair_prompt(user, raw, errors)
        raw, error, payload, config, errors = attempt(
            system, repair, f"{name}_repair{index + 1}")
        if error is not None:
            record["error"] = error
            record["errors"] = errors
            record["transport_error"] = True
            return record
        if not errors:
            record.update(payload=payload, raw=strip_thinking(raw),
                          config=config, mode="free_repair")
            return record

    record["error"] = "; ".join(errors)
    record["errors"] = errors
    record["raw"] = str(raw)[:3000]
    return record
