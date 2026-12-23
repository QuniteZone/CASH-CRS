"""KRG-CASH 的 LLM 决策层：只负责“这一轮从候选里选哪三条”。

设计约束（与设计文档一致）：

* LLM **不**生成配置，只从给定的候选表里挑 ``candidate_id``。配置是否合法
  由共享搜索空间决定，因此 LLM 不会把非法参数写进评估队列。
* 输出必须是 JSON：``{"selected": [{"candidate_id": ..., "reason": ...,
  "question": ...}], "notes": "..."}``。解析失败、ID 非法、数量不足都按
  “LLM 不可用”处理，由策略层用贪心顺序补位。
* 凭据只从环境变量读取（``DEEPSEEK_API_KEY`` 等），调用日志与审计只记录
  “是否设置了密钥”，不记录密钥值。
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

log = get_logger()

LLM_API_KEY: str = os.environ.get("KT_CASH_API_KEY", "")
LLM_BASE_URL: str = os.environ.get("KT_CASH_BASE_URL", "")
LLM_MODEL_NAME: str = os.environ.get("KT_CASH_MODEL", "deepseek-flash")
LLM_TEMPERATURE: float = 0.2
LLM_MAX_TOKENS: int = 1600
LLM_TIMEOUT: int = 300
LLM_MAX_RETRIES: int = 3
KEY_ENV: tuple[str, ...] = ("DEEPSEEK_API_KEY", "KT_CASH_API_KEY", "OPENAI_API_KEY")
URL_ENV: tuple[str, ...] = ("KT_CASH_BASE_URL", "OPENAI_BASE_URL")
SAVE_PROMPT: bool = False
PROMPT_DIR: Optional[str] = None

SYSTEM_PROMPT = """你是 CASH（组合算法选择与超参数优化）实验的决策器。

你每一轮会收到：
1. 当前任务信息（数据集元特征、指标、预算进度）；
2. 历史评估摘要（已尝试的算法族、当前最优损失、最近几轮的局部差值）；
3. 一张候选表。每行是一个**可执行动作**，由离线规则表 + 当前任务账本生成：
   - ADJUST：把当前最优配置在某个参数上推进一档（规则已给出方向和区间）；
   - VERIFY：在本地实测一条证据不足（tentative/conflicted）的规则；
   - JUMP：换到另一个算法族（该族在推荐队列里还有未评估的配置）。

你的任务：从候选表里挑 **{n_rule} 条 ADJUST/VERIFY + {n_jump} 条 JUMP**。

硬性要求：
- 只能使用候选表里出现过的 candidate_id，不要发明新的 id；
- ADJUST/VERIFY 必须来自 action 为 ADJUST 或 VERIFY 的行，JUMP 必须来自 action 为 JUMP 的行；
- 不要重复选同一个 candidate_id；
- 优先选 effect_z 绝对值大、support_datasets 多、status 为 confirmed 的动作；
  status 为 tentative 或 locally_conflicted 的动作只有在你判断“需要本地验证”时才选；
- 同一个参数在同一轮不要选两条相反方向的规则。

只输出 JSON，不要输出任何解释性文字：
{{"selected": [{{"candidate_id": "C1", "reason": "一句话理由", "question": "这条动作验证什么假设"}}], "notes": "本轮策略的一句话总结"}}"""


# ══════════════════════════════════════════════════════════════════════════
#  配置
# ══════════════════════════════════════════════════════════════════════════

def configure(*, api_key: Optional[str] = None, base_url: Optional[str] = None,
              model: Optional[str] = None, temperature: Optional[float] = None,
              max_tokens: Optional[int] = None, timeout: Optional[int] = None,
              max_retries: Optional[int] = None,
              save_prompt: Optional[bool] = None,
              prompt_dir: Optional[str] = None) -> dict:
    """写入模块级 LLM 设置，返回不含密钥的诊断信息。"""
    global LLM_API_KEY, LLM_BASE_URL, LLM_MODEL_NAME, LLM_TEMPERATURE
    global LLM_MAX_TOKENS, LLM_TIMEOUT, LLM_MAX_RETRIES, SAVE_PROMPT, PROMPT_DIR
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
    if save_prompt is not None:
        SAVE_PROMPT = bool(save_prompt)
    if prompt_dir:
        PROMPT_DIR = str(prompt_dir)
    return diagnostics()


def _first_env(names: Sequence[str]) -> tuple[str, Optional[str]]:
    for name in names:
        value = os.environ.get(name, "")
        if value:
            return value, name
    return "", None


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
    }


# ══════════════════════════════════════════════════════════════════════════
#  提示词
# ══════════════════════════════════════════════════════════════════════════

def format_candidates(pool: Sequence[Mapping[str, Any]]) -> list[dict]:
    """把候选池压成 LLM 可读的小表（一轮最多十几行）。"""
    rows = []
    for item in pool:
        row = {
            "candidate_id": item["candidate_id"],
            "action": item["action"],
            "family": item["family"],
        }
        if item.get("param"):
            row.update(param=item["param"], current=item.get("current_label"),
                       target=item.get("target_label"))
        if item.get("rule_id"):
            row.update(effect_z=round(float(item.get("effect", 0.0)), 3),
                       support_datasets=item.get("support", 0),
                       sign_consistency=round(float(item.get("consistency", 0.0)), 2),
                       status=item.get("status", ""),
                       position=item.get("position", ""))
        if item.get("note"):
            row["note"] = item["note"]
        rows.append(row)
    return rows


def build_user_prompt(context: Mapping[str, Any],
                      pool: Sequence[Mapping[str, Any]]) -> str:
    payload = {
        "task": context.get("task", {}),
        "budget": context.get("budget", {}),
        "history": context.get("history", {}),
        "candidates": format_candidates(pool),
    }
    return (
        "以下是本轮决策上下文（JSON）：\n"
        + json.dumps(payload, ensure_ascii=False, indent=1, default=str)
        + "\n\n请按要求只输出 JSON。"
    )


def _write_prompt(directory: Optional[str], name: str, text: str) -> None:
    if not directory:
        return
    try:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{name}.txt").write_text(text, encoding="utf-8")
    except OSError as exc:  # pragma: no cover - 磁盘问题不应中断实验
        log.warning("KRG-CASH: 无法写入提示词快照 %s: %s", directory, exc)


# ══════════════════════════════════════════════════════════════════════════
#  调用
# ══════════════════════════════════════════════════════════════════════════

def decide(context: Mapping[str, Any], pool: Sequence[Mapping[str, Any]],
           n_rule: int, n_jump: int, prompt_name: str = "kt_cash_round",
           seed: Optional[int] = None) -> dict:
    """调用 LLM 并返回 ``{"selected": [...], "raw": str, "error": str|None}``。"""
    system = SYSTEM_PROMPT.format(n_rule=n_rule, n_jump=n_jump)
    user = build_user_prompt(context, pool)
    if SAVE_PROMPT:
        _write_prompt(PROMPT_DIR, prompt_name, system + "\n\n---\n\n" + user)
    try:
        raw = call_llm(
            user,
            model=LLM_MODEL_NAME,
            system_prompt=system,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            seed=seed,
            timeout=LLM_TIMEOUT,
            max_retries=LLM_MAX_RETRIES,
            key_env=KEY_ENV,
            url_env=URL_ENV,
        )
    except LLMClientError as exc:
        return {"selected": [], "raw": "", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - 任何网络/SDK 异常都降级为贪心
        return {"selected": [], "raw": "", "error": f"{type(exc).__name__}: {exc}"}

    parsed = extract_json(raw)
    if not isinstance(parsed, dict):
        return {"selected": [], "raw": raw,
                "error": "LLM 回复中没有可解析的 JSON 对象"}
    selected = parsed.get("selected")
    if not isinstance(selected, list):
        return {"selected": [], "raw": raw, "error": "JSON 缺少 selected 列表"}
    cleaned = []
    known = {item["candidate_id"] for item in pool}
    for entry in selected:
        if isinstance(entry, str):
            entry = {"candidate_id": entry}
        if not isinstance(entry, Mapping):
            continue
        candidate_id = str(entry.get("candidate_id", "")).strip()
        if candidate_id not in known:
            continue
        cleaned.append({
            "candidate_id": candidate_id,
            "reason": str(entry.get("reason", ""))[:300],
            "question": str(entry.get("question", ""))[:300],
        })
    if not cleaned:
        return {"selected": [], "raw": raw,
                "error": "selected 里没有合法的 candidate_id"}
    return {"selected": cleaned, "raw": strip_thinking(raw), "error": None,
            "notes": str(parsed.get("notes", ""))[:300]}
