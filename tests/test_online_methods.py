"""Public reference reading, pretrained assets, and recoverable model output truncation."""
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from superagent.contracts import LLMResponse, ModelUsage
from superagent.controller.orchestrator import run_search_loop, run_single_round
from superagent.execution.dependencies import load_optional_dependencies
from superagent.execution.runner import _candidate_environment, candidate_time_limit
from superagent.llm.client import AIGCClient, MockLLMClient
from superagent.llm.prompts import parse_proposal
from superagent.tools.online_resources import OnlineResourceTools
from test_adaptive_search import config, task_data


def test_read_reference_returns_method_text_without_running_it(tmp_path, monkeypatch):
    class TextResponse:
        headers = {"Content-Type": "text/html"}
        def __init__(self):
            self.stream = io.BytesIO(b'<h1>Established method</h1><script>untrusted()</script><pre>fit(X, y)</pre>')
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read1(self, size):
            return self.stream.read(size)

    monkeypatch.setattr("superagent.tools.online_resources.urlopen", lambda req, timeout: TextResponse())
    tools = OnlineResourceTools(tmp_path, config())
    request = {"kind": "reference_read", "url": "https://example.org/method", "max_chars": 4000}
    proposal = parse_proposal(json.dumps({"action": "research", "resource_requests": [request]}), allow_research=True)
    events = tools.execute_requests(proposal.resource_requests, "candidate")
    assert events[0]["status"] == "success"
    history, _ = tools.llm_context()
    assert "Established method" in history[-1]["text"] and "fit(X, y)" in history[-1]["text"]
    assert "untrusted()" not in history[-1]["text"]


@pytest.mark.parametrize("safetensors", [False, True])
def test_download_supports_deberta_style_bin_and_prefers_safetensors(tmp_path, monkeypatch, safetensors):
    siblings = [{"rfilename": name, "size": 8} for name in (
        "config.json", "pytorch_model.bin", "spm.model", "tokenizer_config.json", "remote_code.py", "pytorch_model.generator.bin")]
    if safetensors:
        siblings.append({"rfilename": "model.safetensors", "size": 8})
    monkeypatch.setattr(OnlineResourceTools, "_json", lambda self, url, timeout: {"sha": "a" * 40, "siblings": siblings})
    def save(self, url, partial, expected_size, deadline, downloaded_before):
        partial.write_bytes(b"fixture!")
        self.downloaded_this_request += 8
    monkeypatch.setattr(OnlineResourceTools, "_download_file", save)
    tools = OnlineResourceTools(tmp_path, config())
    event = tools.execute_requests([{"kind": "model_download", "repo_id": "fixture/encoder", "alias": "encoder"}], "candidate")[0]
    assert event["status"] == "success", event
    files = set(event["files"])
    assert {"config.json", "spm.model", "tokenizer_config.json"} <= files
    assert ("model.safetensors" in files) == safetensors
    assert ("pytorch_model.bin" in files) == (not safetensors)
    assert "remote_code.py" not in files and "pytorch_model.generator.bin" not in files


def test_pretrained_runtime_catalog_and_worker_environment(tmp_path):
    modules = load_optional_dependencies()
    assert {"torch", "transformers", "sentencepiece", "accelerate", "safetensors", "xgboost"} <= modules.keys()
    env = _candidate_environment(tmp_path / "packages", [])
    assert env["HF_HUB_OFFLINE"] == "1" and env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1"
    assert Path(env["HF_HOME"]).is_relative_to(tmp_path)
    assert candidate_time_limit(config(), {"encoder": "path"}) == 1800
    assert candidate_time_limit({**config(), "search_strategy": "legacy"}, {"encoder": "path"}) == 300


def test_uncapped_request_omits_both_output_limit_fields(tmp_path, monkeypatch):
    from test_aigc_client import FakeResponse
    monkeypatch.setenv("AIGC_API_KEY", "unit-test-key-not-real")
    seen = []
    code = MockLLMClient().complete({"user": json.dumps({"workspace_contract": {}})}, "mock").content
    def reply(request, timeout):
        payload = json.loads(request.data)
        seen.append(payload)
        return FakeResponse({"model": "DeepSeek-V4.1-Flash", "choices": [{"message": {"content": code}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 100, "completion_tokens": 50}})
    monkeypatch.setattr("superagent.llm.client.urllib.request.urlopen", reply)
    task, data = task_data()
    result = run_single_round(task, data, AIGCClient("https://example.org/v1"), tmp_path, config(),
                              ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["status"] == "success", result
    assert "max_tokens" not in seen[0] and "max_completion_tokens" not in seen[0]


@pytest.mark.parametrize("unknown_usage", [False, True])
def test_output_truncation_recovery_accounts_for_failed_call(tmp_path, unknown_usage):
    class TruncatedOnce(MockLLMClient):
        billable = True
        provider = "HKUST-GZ AIGC"
        def __init__(self):
            super().__init__()
            self.turns = 0
        def complete(self, request, model):
            self.turns += 1
            if self.turns == 1:
                return LLMResponse("", self.provider, model, status="error",
                                   usage=None if unknown_usage else ModelUsage(100, 50), error="truncated", finish_reason="length")
            assert "concise complete JSON" in json.loads(request["user"])["workspace_contract"]["model_feedback"]
            reply = super().complete(request, model)
            return LLMResponse(reply.content, self.provider, model, usage=ModelUsage(100, 50))
    task, data = task_data()
    client = TruncatedOnce()
    result = run_single_round(task, data, client, tmp_path, config(), ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["status"] == ("model_call_error" if unknown_usage else "success")
    assert client.turns == (1 if unknown_usage else 2)
    records = [json.loads(line) for line in (tmp_path / "logs/model_calls.jsonl").read_text().splitlines()]
    latest = {r["call_id"]: r for r in records}
    if unknown_usage:
        assert next(iter(latest.values()))["cost_rmb"] is None
    else:
        assert len(latest) == 2 and sum(r["cost_rmb"] for r in latest.values()) == pytest.approx(.0003)


def test_exhausted_truncation_recovery_does_not_end_whole_search(tmp_path):
    class TruncatedCandidate(MockLLMClient):
        billable = True
        provider = "HKUST-GZ AIGC"
        def __init__(self):
            super().__init__()
            self.turns = 0
        def complete(self, request, model):
            self.turns += 1
            if self.turns <= 3:
                return LLMResponse("", self.provider, model, status="error", usage=ModelUsage(100, 50),
                                   error="truncated", finish_reason="length")
            reply = super().complete(request, model)
            return LLMResponse(reply.content, self.provider, model, usage=ModelUsage(100, 50))
    task, data = task_data()
    client = TruncatedCandidate()
    result = run_search_loop(task, data, client, tmp_path, {**config(), "max_steps": 2},
                             ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["steps_completed"] == 2 and result["stop_reason"] == "max_steps_reached"
    assert result["selected_candidate_id"] and client.turns == 4
    assert result["spent_rmb"] == pytest.approx(.0006)


def test_first_model_download_reserves_pretrained_finalization_before_network(tmp_path, monkeypatch):
    import time
    def unexpected_download(*args):
        raise AssertionError("The download must not start without finalization time.")
    monkeypatch.setattr(OnlineResourceTools, "execute_requests", unexpected_download)
    content = json.dumps({"action": "research", "resource_requests": [
        {"kind": "model_download", "repo_id": "fixture/encoder", "alias": "encoder"}]})
    settings = {**config(), "_search_deadline_monotonic": time.monotonic() + 1000,
                "_run_deadline_monotonic": time.monotonic() + 1900}
    task, data = task_data()
    result = run_single_round(task, data, MockLLMClient(content), tmp_path, settings,
                              ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["status"] == "time_exhausted"
    assert settings["_search_deadline_monotonic"] < time.monotonic() + 101
