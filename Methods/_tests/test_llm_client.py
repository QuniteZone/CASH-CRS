"""Shared OpenAI-compatible client contract tests (no network access).

锁定两类传输层必需项：
- ``Accept-Encoding: identity``：避免 openai>=3 / httpx2 解压部分中转站响应失败；
- SDK ``max_retries=0``：重试只由 ``call_llm`` 的外层 ``max_retries`` 循环控制，
  防止 SDK 默认 2 次内层重试把总请求数放大到 3 倍。
"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
from baselines.core import llm_client


class _FakeOpenAI:
    captured = {}
    calls = 0
    fail = False
    content = '{"model": "toy"}'

    def __init__(self, **kwargs):
        type(self).captured = dict(kwargs)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create))

    @classmethod
    def _create(cls, **kwargs):
        cls.calls += 1
        if cls.fail:
            raise RuntimeError("boom")
        message = SimpleNamespace(content=cls.content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)], usage=None)


class LLMClientContractTests(unittest.TestCase):
    def test_client_sets_identity_encoding_and_disables_sdk_retries(self):
        _FakeOpenAI.captured = {}
        _FakeOpenAI.calls = 0
        _FakeOpenAI.fail = False
        env = {"CASH_LLM_USAGE_LOG": "", "CASH_LLM_PROMPT_DIR": ""}
        with patch("openai.OpenAI", _FakeOpenAI), \
                patch.dict(os.environ, env, clear=False):
            raw = llm_client.call_llm(
                "hello", model="deepseek-flash", api_key="test-key",
                base_url="http://relay.example/v1")
        self.assertEqual(raw, '{"model": "toy"}')
        self.assertEqual(_FakeOpenAI.captured.get("default_headers"),
                         {"Accept-Encoding": "identity"})
        self.assertEqual(_FakeOpenAI.captured.get("max_retries"), 0)
        self.assertEqual(_FakeOpenAI.captured.get("base_url"),
                         "http://relay.example/v1")

    def test_outer_retry_loop_is_the_only_retry_controller(self):
        _FakeOpenAI.captured = {}
        _FakeOpenAI.calls = 0
        _FakeOpenAI.fail = True
        env = {"CASH_LLM_USAGE_LOG": "", "CASH_LLM_PROMPT_DIR": ""}
        with patch("openai.OpenAI", _FakeOpenAI), \
                patch.dict(os.environ, env, clear=False), \
                patch.object(llm_client.time, "sleep") as sleep:
            with self.assertRaises(llm_client.LLMClientError):
                llm_client.call_llm(
                    "hello", model="deepseek-flash", api_key="test-key",
                    base_url="http://relay.example/v1", max_retries=3)
        self.assertEqual(_FakeOpenAI.calls, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(_FakeOpenAI.captured.get("max_retries"), 0)

    def test_missing_base_url_not_passed_to_client(self):
        _FakeOpenAI.captured = {}
        _FakeOpenAI.calls = 0
        _FakeOpenAI.fail = False
        env = {"CASH_LLM_USAGE_LOG": "", "CASH_LLM_PROMPT_DIR": "",
               "OPENAI_BASE_URL": ""}
        with patch("openai.OpenAI", _FakeOpenAI), \
                patch.dict(os.environ, env, clear=False):
            llm_client.call_llm("hello", model="deepseek-flash",
                                api_key="test-key")
        self.assertNotIn("base_url", _FakeOpenAI.captured)


if __name__ == "__main__":
    unittest.main()
