"""School AIGC client tests use a stubbed HTTP response and never contact the API."""
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from superagent.llm.client import AIGCClient


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self.body


def test_aigc_client_sends_v2_request_and_reads_actual_usage(monkeypatch) -> None:
    monkeypatch.setenv("AIGC_API_KEY", "unit-test-key-not-real")
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["authorization"] = request.get_header("Authorization")
        seen["timeout"] = timeout
        seen["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse({
            "model": "DeepSeek-V4-Pro",
            "choices": [{"message": {"content": json.dumps({"ok": True})}}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 7},
        })

    monkeypatch.setattr("superagent.llm.client.urllib.request.urlopen", fake_urlopen)
    client = AIGCClient("https://aigc-api.hkust-gz.edu.cn/api/v2", timeout_seconds=45, max_output_tokens=123)
    response = client.complete({"system": "system prompt", "user": "user prompt"}, "DeepSeek-V4-Pro")

    assert seen["url"] == "https://aigc-api.hkust-gz.edu.cn/api/v2/chat/completions"
    assert seen["authorization"] == "Bearer unit-test-key-not-real"
    assert seen["timeout"] == 45
    assert seen["body"]["model"] == "DeepSeek-V4-Pro"
    assert seen["body"]["max_tokens"] == 123
    assert json.loads(response.content) == {"ok": True}
    assert (response.usage.input_tokens, response.usage.output_tokens) == (31, 7)
    assert response.provider == "HKUST-GZ AIGC" and response.status == "success"


def test_aigc_client_requires_key_without_echoing_it(monkeypatch) -> None:
    monkeypatch.delenv("AIGC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="AIGC_API_KEY"):
        AIGCClient("https://aigc-api.hkust-gz.edu.cn/api/v2")


def test_aigc_client_reads_text_blocks(monkeypatch) -> None:
    monkeypatch.setenv("AIGC_API_KEY", "unit-test-key-not-real")
    monkeypatch.setattr(
        "superagent.llm.client.urllib.request.urlopen",
        lambda request, timeout: FakeResponse({
            "model": "DeepSeek-V4-Pro",
            "choices": [{"message": {"content": [
                {"type": "text", "text": '{"action":"draft",'},
                {"type": "text", "text": '"code":"pass"}'},
            ]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 12},
        }),
    )

    response = AIGCClient("https://aigc-api.hkust-gz.edu.cn/api/v2").complete(
        {"system": "system prompt", "user": "user prompt"}, "DeepSeek-V4-Pro"
    )

    assert response.status == "success"
    assert json.loads(response.content) == {"action": "draft", "code": "pass"}


def test_aigc_client_reports_nontext_content_shape_safely(monkeypatch) -> None:
    monkeypatch.setenv("AIGC_API_KEY", "unit-test-key-not-real")
    monkeypatch.setattr(
        "superagent.llm.client.urllib.request.urlopen",
        lambda request, timeout: FakeResponse({
            "model": "DeepSeek-V4-Pro",
            "choices": [{"message": {"content": None}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8192},
        }),
    )

    response = AIGCClient("https://aigc-api.hkust-gz.edu.cn/api/v2").complete(
        {"system": "system prompt", "user": "user prompt"}, "DeepSeek-V4-Pro"
    )

    assert response.status == "error"
    assert response.error == "AIGC API output was truncated (finish_reason=length)."
    assert response.finish_reason == "length"
    assert response.usage.output_tokens == 8192


def test_aigc_client_default_uses_provider_output_limit(monkeypatch) -> None:
    monkeypatch.setenv("AIGC_API_KEY", "unit-test-key-not-real")
    assert AIGCClient("https://aigc-api.hkust-gz.edu.cn/api/v2").max_output_tokens is None


def test_aigc_timeout_reports_category_without_key(monkeypatch) -> None:
    monkeypatch.setenv("AIGC_API_KEY", "unit-test-key-not-real")

    def fake_urlopen(request, timeout):
        raise urllib.error.URLError(TimeoutError("simulated timeout"))

    monkeypatch.setattr("superagent.llm.client.urllib.request.urlopen", fake_urlopen)
    response = AIGCClient("https://aigc-api.hkust-gz.edu.cn/api/v2").complete(
        {"system": "system prompt", "user": "user prompt"}, "DeepSeek-V4-Pro"
    )

    assert response.status == "error"
    assert response.error == "AIGC API timed out (socket timeout 360s) after 5 attempts."
    assert "unit-test-key-not-real" not in response.error
