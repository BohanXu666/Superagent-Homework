"""Mock-only integration tests for one proposal and validation pass."""
import json
import sys
import uuid
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import yaml
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from superagent.contracts import LLMResponse, ModelCallRecord, TaskBundle
from superagent.controller.budget import BudgetTracker, load_model_price
from superagent.controller.orchestrator import run_search_loop, run_single_round
from superagent.data.loader import load_development_data, load_final_data
from superagent.finalization.predictor import finalize_candidate
from superagent.llm.client import AIGCClient, MockLLMClient
from superagent.llm.prompts import parse_proposal
from superagent.cli import _infer_modality, _read_description, _task_splits, _validate_resume
from superagent.data.inspector import summarize_development_data


def _task(task_dir: Path, data) -> TaskBundle:
    description = _read_description(task_dir, None)
    labels = tuple(sorted((value.item() if hasattr(value, "item") else value
                           for value in data.train.labels.drop_duplicates()), key=str))
    return TaskBundle(task_dir.name, description, "classification", _infer_modality(summarize_development_data(data)), labels,
                      {"name": "accuracy", "direction": "maximize", "prediction_input": "labels", "parameters": {}},
                      _task_splits(task_dir, "label_pairwise"))


def test_mock_single_round_for_both_released_tasks() -> None:
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    price_config = ROOT / "configs" / "model_prices.yaml"
    for task_name in ("in_vehicle_coupon_recommendation", "headlines_ctr"):
        task_dir = ROOT / "data" / "tasks" / "released" / task_name
        data = load_development_data(task_dir)
        run_dir = ROOT / "runs" / "tmp" / f"step3-mock-{uuid.uuid4().hex}"
        client = MockLLMClient()
        task = replace(_task(task_dir, data),
                       task_description="Predict the task outcome. Test path is C_test.npy and test labels stay sealed.")
        result = run_single_round(task, data, client, run_dir, config,
                                  price_config, project_root=ROOT)
        assert client.calls == 1
        assert result["status"] == "success", result
        assert result["action"] == "draft"
        assert result["validation_metric_name"] == "accuracy"
        assert (run_dir / "candidates" / result["candidate_id"] / "solution.py").is_file()
        request_path = run_dir / "logs" / "model_calls" / result["call_id"] / "request.json"
        request = json.loads(request_path.read_text(encoding="utf-8"))
        context = json.loads(request["user"])
        assert context["history_summary"] == [] and context["best_candidate"] is None
        assert "task_id" not in context["task"]
        assert "splits" not in context and "C_test.npy" not in context["task"].values()
        serialized = request_path.read_text(encoding="utf-8")
        assert "C_test.npy" not in serialized and "y_test.npy" not in serialized and "test.csv" not in serialized
        description = context["task"]["task_description"].lower()
        assert "test path" not in description and "test labels" not in description
        call_record = json.loads((run_dir / "logs" / "model_calls.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert call_record["usage_status"] == "mock"
        assert call_record["input_tokens"] is None and call_record["output_tokens"] is None
        assert call_record["cost_rmb"] is None
        assert call_record["request_path"].startswith("logs/")
        assert not Path(call_record["request_path"]).is_absolute()


def test_mock_search_loop_finalizes_after_selection() -> None:
    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    task = _task(task_dir, data)
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    config.update({"max_steps": 4, "max_runtime_seconds": 900, "finalization_reserve_seconds": 60})
    run_dir = ROOT / "runs" / "tmp" / f"step4-search-{uuid.uuid4().hex}"
    search = run_search_loop(task, data, MockLLMClient(), run_dir, config,
                             ROOT / "configs" / "model_prices.yaml", project_root=ROOT)
    assert search["status"] == "search_complete"
    assert search["selected_solution_path"] is not None
    manifest = json.loads((run_dir / "task_manifest.json").read_text(encoding="utf-8"))
    assert "test" not in manifest["splits"]
    final_data = load_final_data(task_dir)
    final = finalize_candidate(
        run_dir / search["selected_solution_path"], run_dir, final_data,
        {"task_description": task.task_description, "problem_type": task.problem_type,
         "modality": task.modality, "class_labels": list(task.class_labels), "metric": task.metric},
        "prediction", config["candidate_timeout_seconds"],
    )
    assert final["status"] == "success"
    assert final["prediction_check"]["valid"]
    assert final["test_evaluation"]["split"] == "test"


def test_resume_rejects_a_run_that_has_entered_finalization() -> None:
    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    task = _task(task_dir, data)
    run_dir = ROOT / "runs" / "tmp" / f"step4-finalized-{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True)
    (run_dir / "task_manifest.json").write_text(json.dumps({
        "task_id": task.task_id, "problem_type": task.problem_type, "metric": task.metric,
        "splits": task.splits, "class_labels": list(task.class_labels),
    }), encoding="utf-8")
    (run_dir / "final").mkdir()
    (run_dir / "final" / "predictions.csv").write_text("prediction\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finalization has begun"):
        _validate_resume(run_dir, task)


def test_invalid_proposal_stops_without_candidate_execution() -> None:
    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    task = _task(task_dir, data)
    bad = json.dumps({"action": "draft", "parent_candidate_id": None, "hypothesis": "bad",
                      "change_summary": "bad", "code": "def fit_predict(:", "resource_requests": []})
    client = MockLLMClient(bad)
    run_dir = ROOT / "runs" / "tmp" / f"step3-invalid-{uuid.uuid4().hex}"
    result = run_single_round(task, data, client, run_dir,
                              yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")),
                              ROOT / "configs" / "model_prices.yaml", project_root=ROOT)
    assert client.calls == 1
    assert result["status"] == "invalid_proposal"
    assert not (run_dir / "candidates" / result["candidate_id"]).exists()


def test_parse_proposal_uses_last_valid_json_object() -> None:
    first = {"action": "draft", "parent_candidate_id": None, "hypothesis": "incomplete",
             "change_summary": "first attempt", "code": "def fit_predict(*args):\n    return None",
             "resource_requests": []}
    second = {"action": "draft", "parent_candidate_id": None, "hypothesis": "corrected",
              "change_summary": "second attempt", "code": "def fit_predict(*args):\n    return None",
              "resource_requests": []}
    proposal = parse_proposal(
        json.dumps(first) + "\nI need to correct that.\n" + json.dumps(second)
    )
    assert proposal.hypothesis == "corrected"


def test_search_continues_after_invalid_proposal() -> None:
    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    task = _task(task_dir, data)
    code = (
        "import numpy as np\nfrom superagent.contracts import PredictionOutput\n"
        "def fit_predict(train_features, train_labels, predict_features, task_spec):\n"
        "    return PredictionOutput(np.repeat(train_labels[0], len(predict_features)))\n"
    )
    valid_content = json.dumps({
        "action": "draft", "parent_candidate_id": None, "hypothesis": "baseline",
        "change_summary": "majority class", "code": code, "resource_requests": [],
        "direction": {"family": "constant_label", "representation": "training_labels"},
    })

    class SequenceClient:
        billable = False

        def __init__(self):
            self.contents = ["not JSON", valid_content]

        def complete(self, request, model):
            content = self.contents.pop(0)
            return LLMResponse(content, "mock", model, status="success")

    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    config.update({"max_steps": 2, "initial_drafts": 1, "max_runtime_seconds": 900,
                   "finalization_reserve_seconds": 60})
    run_dir = ROOT / "runs" / "tmp" / f"step4-invalid-continue-{uuid.uuid4().hex}"
    result = run_search_loop(task, data, SequenceClient(), run_dir, config,
                             ROOT / "configs" / "model_prices.yaml", project_root=ROOT)
    assert result["steps_completed"] == 2
    assert result["selected_candidate_id"] is not None


def test_failed_candidate_can_be_selected_as_debug_parent() -> None:
    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    task = _task(task_dir, data)
    failing_code = (
        "def fit_predict(train_features, train_labels, predict_features, task_spec):\n"
        "    raise RuntimeError('mock candidate failure')\n"
    )
    first_content = json.dumps({"action": "draft", "parent_candidate_id": None, "hypothesis": "baseline",
                                "change_summary": "initial attempt", "code": failing_code,
                                "resource_requests": [],
                                "direction": {"family": "fixture", "representation": "raw"}})
    first_dir = ROOT / "runs" / "tmp" / f"step3-parent-fail-{uuid.uuid4().hex}"
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    first = run_single_round(task, data, MockLLMClient(first_content), first_dir, config,
                             ROOT / "configs" / "model_prices.yaml", project_root=ROOT)
    assert first["status"] == "error" and first["execution_status"] == "error"

    second_dir = ROOT / "runs" / "tmp" / f"step3-parent-debug-{uuid.uuid4().hex}"
    second = run_single_round(task, data, MockLLMClient(), second_dir, config,
                              ROOT / "configs" / "model_prices.yaml", history=[first], project_root=ROOT)
    assert second["action"] == "debug"
    assert second["parent_candidate_id"] == first["candidate_id"]
    request = json.loads((second_dir / "logs" / "model_calls" / second["call_id"] / "request.json").read_text(encoding="utf-8"))
    context = json.loads(request["user"])
    parent = context["workspace_contract"]["parent_candidate"]
    assert parent["candidate_id"] == first["candidate_id"]
    assert parent["solution_code"] == failing_code


def test_unknown_usage_never_becomes_zero_cost_or_allows_next_call(tmp_path: Path) -> None:
    record = ModelCallRecord("call", "run", None, "proposal", "provider", "model",
                             "2026-11-17T00:00:00+00:00", "error", None, None,
                             None, None, "2026-10-21", usage_status="unavailable")
    assert record.cost_rmb is None
    tracker = BudgetTracker(20)
    tracker.record_call(record)
    assert tracker.remaining_rmb is None
    assert not tracker.can_afford(1, 1, "1", "1")
    prices = load_model_price(ROOT / "configs" / "model_prices.yaml", "qwen3.7-flash-2026-07-15", 32768)
    assert prices["input_price_per_million"] == Decimal("0.2")
    assert prices["output_price_per_million"] == Decimal("0.8")
    assert prices["pricing_date"] == "2026-11-17"


def test_model_price_provider_must_match_api_provider() -> None:
    with pytest.raises(ValueError, match="belongs to 'Alibaba Cloud Model Studio'"):
        load_model_price(
            ROOT / "configs" / "model_prices.yaml",
            "qwen3.7-flash-2026-07-15",
            100,
            expected_provider="HKUST-GZ AIGC",
        )


def test_provider_price_mismatch_stops_before_billable_request() -> None:
    class WrongProviderClient:
        billable = True
        provider = "HKUST-GZ AIGC"

        def __init__(self):
            self.calls = 0

        def complete(self, request, model):
            self.calls += 1
            raise AssertionError("A mismatched provider must be rejected before the API call.")

    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    client = WrongProviderClient()
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    config["model"] = "qwen3.7-flash-2026-07-15"
    run_dir = ROOT / "runs" / "tmp" / f"step3-provider-mismatch-{uuid.uuid4().hex}"

    with pytest.raises(ValueError, match="belongs to 'Alibaba Cloud Model Studio'"):
        run_single_round(_task(task_dir, data), data, client, run_dir, config,
                         ROOT / "configs" / "model_prices.yaml", project_root=ROOT)

    assert client.calls == 0


def test_budget_preflight_uses_clients_actual_output_limit() -> None:
    class HighOutputLimitClient:
        billable = True
        provider = "HKUST-GZ AIGC"
        max_output_tokens = 8192

        def __init__(self):
            self.calls = 0

        def complete(self, request, model):
            self.calls += 1
            raise AssertionError("The output-limit budget check should stop this request.")

    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    client = HighOutputLimitClient()
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    config.update({"model": "DeepSeek-V4-Pro", "budget_rmb": 0.11,
                   "max_input_tokens": 32768, "max_output_tokens": 4096})
    run_dir = ROOT / "runs" / "tmp" / f"step3-output-budget-{uuid.uuid4().hex}"

    result = run_single_round(_task(task_dir, data), data, client, run_dir, config,
                              ROOT / "configs" / "model_prices.yaml", project_root=ROOT)

    assert result["status"] == "budget_exhausted"
    assert client.calls == 0


def test_billable_call_without_usage_stops_before_candidate_execution() -> None:
    class MissingUsageClient:
        billable = True

        def complete(self, request, model):
            return LLMResponse("{}", "aliyun", model, status="success", usage=None)

    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    run_dir = ROOT / "runs" / "tmp" / f"step3-no-usage-{uuid.uuid4().hex}"
    result = run_single_round(
        _task(task_dir, data), data, MissingUsageClient(), run_dir,
        yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")),
        ROOT / "configs" / "model_prices.yaml", project_root=ROOT,
    )
    assert result["status"] == "usage_unavailable"
    assert not (run_dir / "candidates" / result["candidate_id"]).exists()
    call_record = json.loads((run_dir / "logs" / "model_calls.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert call_record["usage_status"] == "unavailable"
    assert call_record["cost_rmb"] is None and call_record["input_tokens"] is None


def test_school_aigc_api_stub_completes_one_candidate_round(monkeypatch) -> None:
    from superagent.llm.client import urllib

    task_dir = ROOT / "data" / "tasks" / "released" / "in_vehicle_coupon_recommendation"
    data = load_development_data(task_dir)
    task = _task(task_dir, data)
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    proposal = MockLLMClient().complete(
        {"user": json.dumps({"workspace_contract": {"parent_candidate": None}})}, config["model"]
    ).content

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "model": "DeepSeek-V4-Pro",
                "choices": [{"message": {"content": proposal}}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 350},
            }).encode("utf-8")

    seen = {"count": 0}

    def fake_urlopen(request, timeout):
        seen["count"] += 1
        seen["request"] = request
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("AIGC_API_KEY", "unit-test-key-not-real")
    monkeypatch.setattr("superagent.llm.client.urllib.request.urlopen", fake_urlopen)
    client = AIGCClient("https://aigc-api.hkust-gz.edu.cn/api/v2", timeout_seconds=30)
    run_dir = ROOT / "runs" / "tmp" / f"step3-aigc-stub-{uuid.uuid4().hex}"
    result = run_single_round(task, data, client, run_dir, config,
                              ROOT / "configs" / "model_prices.yaml", project_root=ROOT)

    assert seen["count"] == 1
    assert seen["request"].full_url.endswith("/api/v2/chat/completions")
    assert "max_tokens" not in json.loads(seen["request"].data)
    assert seen["timeout"] == 30
    assert result["status"] == "success" and result["action"] == "draft"
    record = json.loads((run_dir / "logs" / "model_calls.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["provider"] == "HKUST-GZ AIGC"
    assert record["usage_status"] == "reported"
    assert record["input_tokens"] == 1200 and record["output_tokens"] == 350
    assert record["cost_rmb"] == 0.0050625
    request_file = run_dir / record["request_path"]
    response_file = run_dir / record["response_path"]
    assert "unit-test-key-not-real" not in request_file.read_text(encoding="utf-8")
    assert "unit-test-key-not-real" not in response_file.read_text(encoding="utf-8")
