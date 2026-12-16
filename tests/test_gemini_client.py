from types import SimpleNamespace

import pytest

from app.llm.base import LLMError
from app.llm.gemini import GeminiClient


class ApiError(Exception):
    def __init__(self, code):
        super().__init__("message that may contain the prompt")
        self.code = code


class FakeSDK:
    """`script` items are exceptions (raised) or strings (returned as reply text)."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)


def client(script, **kw):
    sleeps = []
    sdk = FakeSDK(script)
    return GeminiClient("key", "m", client=sdk, sleep=sleeps.append, **kw), sdk, sleeps


def test_returns_text():
    c, sdk, _ = client(['{"ok": true}'])
    assert c.complete("sys", "user") == '{"ok": true}' and sdk.calls == 1


def test_rate_limit_and_overload_are_retried_with_waits():
    c, sdk, sleeps = client([ApiError(429), ApiError(503), "done"])
    assert c.complete("s", "u") == "done" and sdk.calls == 3 and sleeps == [2.0, 4.0]


def test_gives_up_after_max_retries_and_reports_the_code_only():
    c, sdk, _ = client([ApiError(429)] * 5, max_retries=2)
    with pytest.raises(LLMError) as err:
        c.complete("s", "u")
    assert sdk.calls == 3 and "429" in str(err.value) and "prompt" not in str(err.value)


def test_other_errors_are_not_retried():
    c, sdk, sleeps = client([ApiError(403), "never reached"])
    with pytest.raises(LLMError, match="403"):
        c.complete("s", "u")
    assert sdk.calls == 1 and sleeps == []


def test_errors_without_a_code_report_the_class_name():
    c, _, _ = client([ValueError("secret text")])
    with pytest.raises(LLMError) as err:
        c.complete("s", "u")
    assert str(err.value) == "ValueError"


def test_empty_reply_is_an_error():
    c, _, _ = client([""])
    with pytest.raises(LLMError, match="empty"):
        c.complete("s", "u")