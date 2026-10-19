"""
通用 LLM 客户端 —— OpenAI 兼容接口调用 + 回复 JSON 抽取。

本模块是**方法无关的通用层**：只负责"怎么把提示词发出去、怎么把回复里的 JSON
抠出来"，不含任何 CASH / 搜索空间 / 提示词内容的知识。所有调用 LLM 的基线方法
都可以复用它，不必各自复制一份调用、重试与解析逻辑。

约定
----
- 凭据只从**参数或环境变量**取，源码中不硬编码任何密钥；
- ``openai`` 包**延迟导入**（只在真正发请求时 import），因此没装 ``openai``
  或不跑 LLM 的环境（如只跑 RS/BO）仍能正常 import 本模块；
- 失败重试使用指数退避，最终抛 :class:`LLMClientError`。
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Optional, Sequence

from baselines.core.utils import get_logger

log = get_logger()

#: 默认超时（秒）与重试次数。
DEFAULT_TIMEOUT = 300
DEFAULT_MAX_RETRIES = 3

#: 凭据兜底用的环境变量名（调用方可传自己的名字覆盖）。
DEFAULT_KEY_ENV = ("OPENAI_API_KEY",)
DEFAULT_URL_ENV = ("OPENAI_BASE_URL",)


class LLMClientError(RuntimeError):
    """缺少凭据或所有重试均失败时抛出。"""


def resolve_credential(
    explicit: str, env_names: Sequence[str], what: str,
) -> str:
    """按"显式值 → 环境变量"的顺序解析凭据（都没有则返回空串）。"""
    if explicit:
        return explicit
    for name in env_names:
        value = os.environ.get(name, "")
        if value:
            return value
    if what == "api_key":
        raise LLMClientError(
            f"缺少 API 凭据：请设置环境变量 {' 或 '.join(env_names)}"
            f"（或在 examples 脚本中给对应模块常量赋值）。"
            f"本模块刻意不在源码里硬编码密钥。"
        )
    return ""


def call_llm(
    user_prompt: str,
    *,
    model: str,
    system_prompt: Optional[str] = None,
    api_key: str = "",
    base_url: str = "",
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    seed: Optional[int] = None,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    key_env: Sequence[str] = DEFAULT_KEY_ENV,
    url_env: Sequence[str] = DEFAULT_URL_ENV,
) -> str:
    """调用 OpenAI 兼容接口，返回回复正文。

    参数
    ----------
    user_prompt : str
        用户提示词。
    model : str
        模型名（如 ``deepseek-reasoner`` / ``gpt-4o-mini``）。
    system_prompt : str 或 None
        系统提示词；None 表示不发送 system 消息。
    api_key, base_url : str
        显式凭据；为空时依次回退到 ``key_env`` / ``url_env`` 中的环境变量。
        ``base_url`` 最终仍为空则不传该参数（走 SDK 默认端点，此时 api_key
        必须是官方 key）。
    temperature : float
        生成温度。
    max_tokens : int 或 None
        单次回复上限；None 表示用服务端默认值。
    seed : int 或 None
        传给服务端的随机种子；None 表示不传（需要靠 temperature 制造多样性时
        不应固定种子）。
    timeout, max_retries : int
        请求超时与重试次数（指数退避）。

    返回
    -------
    str
        LLM 回复正文（未解析）。

    异常
    ------
    LLMClientError
        缺少 api_key，或所有重试均失败。
    """
    from openai import OpenAI  # 延迟导入：不跑 LLM 的环境无需安装 openai

    api_key = resolve_credential(api_key, key_env, "api_key")
    base_url = resolve_credential(base_url, url_env, "base_url")

    client_kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens is not None:
        request_kwargs["max_tokens"] = max_tokens
    if seed is not None:
        request_kwargs["seed"] = seed

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            completion = client.chat.completions.create(**request_kwargs)
            return completion.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001 - 网络/超时/额度/参数各类错误
            last_error = exc
            if attempt < max_retries:
                backoff = 2 ** attempt
                log.warning(
                    "call_llm: 调用失败（第 %d/%d 次）：%s —— %d 秒后重试",
                    attempt, max_retries, exc, backoff,
                )
                time.sleep(backoff)

    raise LLMClientError(
        f"调用失败：已重试 {max_retries} 次。model={model} "
        f"base_url={base_url or '(SDK 默认)'} error={last_error}"
    )


# ──────────────────────────────────────────────
#  回复解析：从自然语言里抽取 JSON
# ──────────────────────────────────────────────

#: 推理模型的思维链结束标记（``deepseek-reasoner`` 会先输出思考段）。
_THINKING_END = "<｜end▁of▁thinking｜>"


def strip_thinking(text: str) -> str:
    """剥掉推理模型的思维链，只留最终答复（无标记则原样返回）。"""
    if _THINKING_END in text:
        return text.rsplit(_THINKING_END, 1)[-1]
    return text


def extract_json(text: str) -> Optional[Any]:
    """从 LLM 回复中抽取第一个能解析成功的 JSON（失败返回 ``None``）。

    解析策略（按顺序尝试，全部失败返回 ``None``）：
      1. 剥离思维链（见 :func:`strip_thinking`）
      2. ```` ```json ... ``` ```` 围栏
      3. 括号计数匹配最外层 ``{...}``（比贪婪正则稳健，能应对长 JSON 后的
         说明文字）
      4. 贪婪 ``{...}`` 正则兜底

    解析前会把 ``.5`` 修成 ``0.5``（LLM 常给出 ``"alpha": .001`` 这类非法
    JSON）。返回的是 ``dict`` 或 ``list``；**结构校验由调用方负责**（不同方法
    的输出格式不同）。
    """
    if not text:
        return None
    text = strip_thinking(text)

    candidates: list[str] = []
    fenced = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1))
    outer = _balanced_braces(text)
    if outer:
        candidates.append(outer)
    greedy = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if greedy:
        candidates.append(greedy.group(1))

    for raw in candidates:
        fixed = re.sub(r"(?<![\d])\.(\d)", r"0.\1", raw)
        try:
            parsed = json.loads(fixed)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, (dict, list)):
            return parsed
    return None


def _balanced_braces(text: str) -> Optional[str]:
    """用括号计数取出最外层的 ``{...}``（字符串内的括号做简单跳过）。"""
    start = text.find("{")
    if start == -1:
        return None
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
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None
