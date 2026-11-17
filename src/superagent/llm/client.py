"""Model client interface and a deterministic, non-billable test client."""
import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Protocol

from superagent.contracts import LLMResponse


class ModelClient(Protocol):
    billable: bool

    def complete(self, request: dict[str, str], model: str) -> LLMResponse:
        """Return one structured proposal response."""


class MockLLMClient:
    """Return a deterministic baseline proposal without contacting a model API."""

    billable = False

    def __init__(self, response_content: str | None = None) -> None:
        self.response_content = response_content
        self.calls = 0

    def complete(self, request: dict[str, str], model: str) -> LLMResponse:
        self.calls += 1
        context = json.loads(request["user"])
        parent = context["workspace_contract"].get("parent_candidate")
        if parent and parent.get("solution_code"):
            code = parent["solution_code"]
            action = "debug" if parent["execution_status"] in {"error", "timeout"} else "improve"
            parent_id = parent["candidate_id"]
            hypothesis = "Use the parent solution as a controlled starting point for the next experiment."
            change = "Retain the selected parent implementation in this mock proposal."
        else:
            code = (
                "from superagent.contracts import PredictionOutput\n"
                "from collections import Counter\n\n"
                "def fit_predict(train_features, train_labels, predict_features, task_spec):\n"
                "    values = train_labels.tolist() if hasattr(train_labels, 'tolist') else list(train_labels)\n"
                "    majority = Counter(values).most_common(1)[0][0]\n"
                "    return PredictionOutput([majority] * len(predict_features))\n"
            )
            action, parent_id = "draft", None
            hypothesis = "A majority-class baseline provides a deterministic reference for validation."
            change = "Create a simple baseline using only the supplied training labels."
        content = self.response_content or json.dumps(
            {"action": action, "parent_candidate_id": parent_id, "hypothesis": hypothesis,
             "change_summary": change, "code": code}, ensure_ascii=False,
        )
        return LLMResponse(content, "mock", "deterministic-mock", status="mock")


class AIGCClient:
    """Call the HKUST(GZ) OpenAI-compatible chat completion endpoint once."""

    billable = True
    provider = "HKUST-GZ AIGC"

    def __init__(self, base_url: str, api_key_env: str = "AIGC_API_KEY",
                 timeout_seconds: int = 360, max_output_tokens: int = 8192) -> None:
        if timeout_seconds <= 0 or max_output_tokens <= 0:
            raise ValueError("API timeout and max_output_tokens must be positive.")
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        if not os.environ.get(self.api_key_env):
            raise ValueError(f"Set {self.api_key_env} in this PowerShell process before selecting --client aigc.")

    @staticmethod
    def _usage(payload: dict[str, Any]) -> Any:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
        output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
        if type(input_tokens) is not int or type(output_tokens) is not int:
            return None
        from superagent.contracts import ModelUsage
        return ModelUsage(input_tokens, output_tokens)

    @staticmethod
    def _safe_error_code(payload: dict[str, Any]) -> str | None:
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", code):
            return code
        return None

    def complete(self, request: dict[str, str], model: str) -> LLMResponse:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"Environment variable {self.api_key_env} is no longer set.")
        body = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": request["system"]},
                {"role": "user", "content": request["user"]},
            ],
            "max_tokens": self.max_output_tokens,
            "temperature": 0.2,
        }, ensure_ascii=False).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                error_payload = json.loads(exc.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                error_payload = {}
            code = self._safe_error_code(error_payload)
            detail = f" ({code})" if code else ""
            return LLMResponse("", self.provider, model, status="error",
                               usage=self._usage(error_payload), error=f"AIGC API returned HTTP {exc.code}{detail}.")
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                detail = f"timed out (socket timeout {self.timeout_seconds}s)"
            else:
                detail = f"connection failed ({type(exc.reason).__name__})"
            return LLMResponse("", self.provider, model, status="error",
                               error=f"AIGC API {detail}.")
        except TimeoutError:
            return LLMResponse("", self.provider, model, status="error",
                               error=f"AIGC API timed out (socket timeout {self.timeout_seconds}s).")
        except OSError as exc:
            return LLMResponse("", self.provider, model, status="error",
                               error=f"AIGC API transport failed ({type(exc).__name__}).")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return LLMResponse("", self.provider, model, status="error",
                               error="AIGC API returned an invalid JSON response.")

        usage = self._usage(payload)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return LLMResponse("", self.provider, str(payload.get("model", model)), status="error",
                               usage=usage, error="AIGC API response contained no choices.")
        choice = choices[0]
        message = choice.get("message", {})
        raw_content = message.get("content") if isinstance(message, dict) else None
        if isinstance(raw_content, str):
            content = raw_content
        elif isinstance(raw_content, list):
            text_blocks = [item["text"] for item in raw_content
                           if isinstance(item, dict) and item.get("type") == "text"
                           and isinstance(item.get("text"), str)]
            content = "".join(text_blocks) if text_blocks else None
        else:
            content = None
        if content is None:
            finish_reason = choice.get("finish_reason")
            details = f"content_type={type(raw_content).__name__}"
            if isinstance(finish_reason, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", finish_reason):
                details += f", finish_reason={finish_reason}"
            return LLMResponse("", self.provider, str(payload.get("model", model)), status="error",
                               usage=usage, error=f"AIGC API response contained no text content ({details}).")
        return LLMResponse(content, self.provider, str(payload.get("model", model)),
                           status="success", usage=usage)
