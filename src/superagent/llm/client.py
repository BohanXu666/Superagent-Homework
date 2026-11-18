"""Auditable OpenAI-format requests. No hidden retries and no credentials in artifacts."""
import json
import os
from pathlib import Path
import uuid
import time

import httpx

from superagent.util import dump, now


DEFAULT_URL = "https://aigc-api.hkust-gz.edu.cn/api/v2/chat/completions"


class BudgetExhausted(RuntimeError):
    pass


class UsageUnresolved(RuntimeError):
    pass


class ModelClient:
    def __init__(self, config, price, run_dir, logger, transport=None):
        self.config, self.price = config, price
        self.run_dir, self.logger = Path(run_dir), logger
        self.spent = 0.0
        self.calls = 0
        self.transport = transport
        if not price.get("canonical_version", "").lower().startswith(("qwen", "deepseek")):
            raise ValueError("Only Qwen and DeepSeek models are eligible")
        if str(price["release_date"]) > "2026-10-21":
            raise ValueError("Model release is after the course cutoff")

    def cost(self, inputs, outputs):
        return (inputs * self.price["input_price_per_million"] + outputs * self.price["output_price_per_million"]) / 1e6

    def _request(self, request, key, folder):
        started = time.monotonic()
        content, reasoning, usage, finish, response_model = [], [], None, None, None
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(self.config.get("api_timeout_seconds", 120), connect=20)) as client:
            with client.stream("POST", os.environ.get("HKUST_API_URL", DEFAULT_URL), json=request,
                               headers={"Authorization": f"Bearer {key}"}) as response:
                if response.status_code >= 400:
                    response.read()
                    response.raise_for_status()
                with (folder / "stream.jsonl").open("w", encoding="utf-8") as wire:
                    for line in response.iter_lines():
                        if time.monotonic() - started > self.config.get("call_deadline_seconds", 600):
                            raise TimeoutError("Model call exceeded wall-clock deadline")
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        chunk = json.loads(payload)
                        wire.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                        wire.flush()
                        if chunk.get("error"):
                            raise RuntimeError("Provider reported an error in stream")
                        usage = chunk.get("usage") or usage
                        response_model = chunk.get("model") or response_model
                        for choice in chunk.get("choices", []):
                            delta = choice.get("delta") or {}
                            content.append(delta.get("content") or "")
                            reasoning.append(delta.get("reasoning_content") or "")
                            finish = choice.get("finish_reason") or finish
        return {"model": response_model, "usage": usage, "elapsed_seconds": time.monotonic() - started,
                "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": "".join(content),
                                                                     "reasoning_content": "".join(reasoning)}}]}

    def generate(self, messages, candidate_id, output_limit=None):
        key = os.environ.get("HKUST_API_KEY")
        if not key and self.transport is None:
            raise RuntimeError("HKUST_API_KEY is missing; configure .env")
        request = {"model": self.config["model"], "messages": messages,
                   "max_tokens": output_limit or self.config["max_output_tokens"], "stream": True,
                   "stream_options": {"include_usage": True},
                   "reasoning_effort": self.config.get("reasoning_effort", "low")}
        if "thinking" in self.config:
            request["thinking"] = {"type": self.config["thinking"]}
        # Conservative byte bound, not a falsely reported exact token count.
        input_bound = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 1024
        reserve = self.cost(input_bound, request["max_tokens"])
        if self.spent + reserve > self.config["budget_rmb"]:
            raise BudgetExhausted("Insufficient budget for the request's conservative upper bound")
        call_id = uuid.uuid4().hex
        folder = self.run_dir / "calls" / call_id
        dump(folder / "request.json", request)
        record = {"call_id": call_id, "candidate_id": candidate_id, "timestamp": now(),
                  "requested_model": request["model"], "canonical_version": self.price["canonical_version"],
                  "pricing_date": "2026-10-21", "price_basis": self.price["price_basis"],
                  "input_price_per_million": self.price["input_price_per_million"],
                  "output_price_per_million": self.price["output_price_per_million"],
                  "reserved_rmb": reserve, "request_path": str(folder.relative_to(self.run_dir) / "request.json")}
        self.calls += 1
        try:
            if self.transport:
                response = self.transport(request)
            else:
                response = self._request(request, key, folder)
            dump(folder / "response.json", response)
            usage = response.get("usage") or {}
            inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if not isinstance(inputs, int) or not isinstance(outputs, int) or min(inputs, outputs) < 0:
                raise UsageUnresolved("Provider omitted exact usage; stop rather than fabricate token counts")
            amount = self.cost(inputs, outputs)
            self.spent += amount
            record.update({"status": "success", "input_tokens": inputs, "output_tokens": outputs,
                           "cost_rmb": amount, "usage": usage, "response_model": response.get("model"),
                           "finish_reason": response.get("choices", [{}])[0].get("finish_reason")})
            if self.spent > self.config["budget_rmb"] or inputs > input_bound or outputs > request["max_tokens"]:
                raise UsageUnresolved("Provider exceeded reserved bounds; stop and inspect billing")
            content = response["choices"][0]["message"].get("content")
            if not content:
                raise ValueError("Empty model content, possibly reasoning exhausted the output cap")
            if response["choices"][0].get("finish_reason") == "length":
                raise ValueError("Model response truncated; charged usage preserved")
            return content
        except Exception as exc:
            record["error_type"] = type(exc).__name__
            if isinstance(exc, httpx.HTTPStatusError):
                record["http_status"] = exc.response.status_code
                record["provider_error"] = exc.response.text[:2000].replace(key or "__NO_KEY__", "[REDACTED]")
            if "cost_rmb" not in record:
                self.spent += reserve
                record.update({"status": "usage_unresolved", "cost_rmb": None,
                               "conservative_charge_rmb": reserve, "input_tokens": None, "output_tokens": None})
                raise UsageUnresolved(f"Request failed ({type(exc).__name__}) without trustworthy usage; no automatic retry") from exc
            record["status"] = "response_error"
            record["error_type"] = type(exc).__name__
            raise
        finally:
            record["cumulative_rmb"] = self.spent
            self.logger.record_model_call(record)

