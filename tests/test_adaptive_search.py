"""Adaptive scheduling, validation feedback, research accounting, and released-task smoke runs."""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from superagent.cli import _infer_modality, _read_description, _task_splits
from superagent.contracts import LLMResponse, ModelUsage, SearchDecision, TaskBundle
from superagent.controller.adaptive_policy import choose_adaptive_action
from superagent.controller.orchestrator import run_search_loop, run_single_round
from superagent.data.inspector import summarize_development_data
from superagent.data.loader import load_development_data
from superagent.evaluation.diagnostics import validation_diagnostics
from superagent.llm.client import MockLLMClient
from superagent.search.experiment_memory import summarize_directions
from superagent.tools.online_resources import OnlineResourceTools


def config():
    return yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))


def task_data(name="in_vehicle_coupon_recommendation"):
    directory = ROOT / "data/tasks/released" / name
    data = load_development_data(directory)
    classes = tuple(sorted(data.train.labels.unique().tolist(), key=str))
    task = TaskBundle(name, _read_description(directory, None), "classification",
                      _infer_modality(summarize_development_data(data)), classes,
                      {"name": "accuracy", "direction": "maximize", "prediction_input": "labels"},
                      _task_splits(directory, None))
    return task, data


def record(identifier, direction="a", action="draft", score=0.8, parent=None, status="success"):
    return {"candidate_id": identifier, "direction_id": direction,
            "direction": {"family": direction, "representation": "raw"},
            "action": action, "parent_candidate_id": parent, "status": status,
            "execution_status": status, "validation_metric_value": score,
            "solution_path": f"candidates/{identifier}/solution.py"}


def test_stagnation_uses_direction_best_and_resets_on_draft():
    settings = {**config(), "initial_drafts": 1, "direction_patience": 2, "diversification_cooldown": 2}
    records = [record("a"), record("b", action="improve", score=.7, parent="a"),
               record("c", action="improve", score=.71, parent="a")]
    assert choose_adaptive_action(records, {}, settings).action == "draft"
    records.append(record("d", direction="new", score=.75))
    assert choose_adaptive_action(records, {}, settings).action == "improve"
    memory = summarize_directions(records, {})
    assert memory[0]["no_gain_count"] == 0 and memory[0]["best_metric"] == .8


def test_top_three_contains_different_directions():
    records = [record("a", score=.9), record("a2", action="improve", score=.89, parent="a"),
               record("a3", action="improve", score=.88, parent="a"),
               record("b", direction="b", score=.8), record("c", direction="c", score=.7)]
    decision = choose_adaptive_action(records, {}, {**config(), "initial_drafts": 3})
    assert decision.parent_candidate_id == "b"


def test_debug_is_bounded_and_successful_repair_closes_failed_branch():
    records = [record("valid"), record("bad", direction="b", score=None, status="error"),
               record("fix1", direction="b", action="debug", parent="bad", score=None, status="error"),
               record("fix2", direction="b", action="debug", parent="fix1", score=None, status="error")]
    settings = {**config(), "initial_drafts": 2}
    assert choose_adaptive_action(records, {}, settings).action == "improve"
    records.append(record("good", direction="b", action="debug", parent="fix2", score=.85))
    assert choose_adaptive_action(records, {}, settings).action == "improve"


def test_rejected_debug_counts_without_removing_repairable_leaf():
    records = [record("valid"), record("bad", direction="b", score=None, status="error"),
               {"candidate_id": "rejected", "status": "invalid_proposal",
                "attempted_action": "debug", "attempted_parent_candidate_id": "bad"}]
    settings = {**config(), "initial_drafts": 2, "max_consecutive_debug": 3}
    assert choose_adaptive_action(records, {}, settings).parent_candidate_id == "bad"
    assert choose_adaptive_action(records, {}, {**settings, "max_debug_attempts": 1}).action == "improve"


def test_validation_feedback_counts_fixed_and_regressed_predictions():
    result = validation_diagnostics([0, 0, 1, 1], [0, 1, 1, 0], [0, 1], [1, 0, 1, 0])
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["parent_comparison"] == {"fixed_count": 1, "regressed_count": 1,
                                            "prediction_disagreement_count": 2}


@pytest.mark.parametrize("labels", [("001", "002"), ("NA", "OK"), (0, 1)])
def test_prediction_csv_preserves_label_values(tmp_path, labels):
    from superagent.contracts import OutputSpec
    from superagent.tools.prediction_validator import write_predictions_csv
    assert write_predictions_csv(tmp_path / "predictions.csv", list(labels), OutputSpec("prediction", labels))["valid"]
    assert not write_predictions_csv(tmp_path / "missing.csv", [""], OutputSpec("prediction", labels))["valid"]


class ResearchClient(MockLLMClient):
    def __init__(self, missing_usage=False, always_research=False):
        super().__init__()
        self.requests = []
        self.missing_usage = missing_usage
        self.always_research = always_research

    def complete(self, request, model):
        self.requests.append(json.loads(request["user"]))
        if len(self.requests) <= 2 or self.always_research:
            kinds = ["paper_search", "model_search", "paper_search"]
            content = json.dumps({"action": "research", "resource_requests": [
                {"kind": kinds[min(len(self.requests)-1, 2)], "query": f"general method {len(self.requests)}", "limit": 1}]})
            return LLMResponse(content, "mock", model, status="mock")
        return super().complete(request, model)


def stub_resources(monkeypatch):
    monkeypatch.setattr(OnlineResourceTools, "_paper_search", lambda self, req: {
        "query": req["query"], "results": [{"title": "General research fixture"}]})
    monkeypatch.setattr(OnlineResourceTools, "_model_search", lambda self, req: {
        "query": req["query"], "results": [{"repo_id": "fixture/model"}]})


def test_research_results_are_read_before_code_and_all_calls_are_logged(tmp_path, monkeypatch):
    stub_resources(monkeypatch)
    task, data = task_data()
    client = ResearchClient()
    result = run_single_round(task, data, client, tmp_path, config(), ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["status"] == "success", result
    assert len(result["model_call_ids"]) == 3
    assert "General research fixture" in json.dumps(client.requests[1])
    assert "fixture/model" in json.dumps(client.requests[2])
    calls = [json.loads(line) for line in (tmp_path / "logs/model_calls.jsonl").read_text().splitlines()]
    assert len(calls) == 3 and all(r["usage_status"] == "mock" and r["cost_rmb"] is None for r in calls)
    assert all(token not in json.dumps(client.requests) for token in ("C_test.npy", "y_test.npy", "test.csv"))


def test_research_cannot_exceed_candidate_limits(tmp_path, monkeypatch):
    stub_resources(monkeypatch)
    task, data = task_data()
    client = ResearchClient(always_research=True)
    result = run_single_round(task, data, client, tmp_path, config(), ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["status"] == "invalid_proposal" and len(client.requests) == 3
    assert not (tmp_path / "candidates").exists()
    assert len((tmp_path / "logs/resource_events.jsonl").read_text().splitlines()) == 2


def test_string_labels_remain_exact_in_parent_diagnostics(tmp_path):
    from dataclasses import replace
    task, data = task_data()
    data.train.labels = data.train.labels.map({0: "001", 1: "002"})
    data.validation.labels = data.validation.labels.map({0: "001", 1: "002"})
    task = replace(task, class_labels=("001", "002"))
    first = run_single_round(task, data, MockLLMClient(), tmp_path, config(),
                             ROOT / "configs/model_prices.yaml", project_root=ROOT)
    second = run_single_round(task, data, MockLLMClient(), tmp_path, config(),
                              ROOT / "configs/model_prices.yaml", history=[first], project_root=ROOT)
    assert second["status"] == "success", second
    assert second["diagnostics"]["parent_comparison"] == {
        "fixed_count": 0, "regressed_count": 0, "prediction_disagreement_count": 0}


def test_duplicate_draft_is_rejected_without_execution(tmp_path):
    task, data = task_data()
    content = MockLLMClient().complete({"user": json.dumps({"workspace_contract": {}})}, "mock").content
    client = MockLLMClient(content)
    first = run_single_round(task, data, client, tmp_path, config(), ROOT / "configs/model_prices.yaml", project_root=ROOT)
    second = run_single_round(task, data, client, tmp_path, config(), ROOT / "configs/model_prices.yaml",
                              history=[first], project_root=ROOT, decision=SearchDecision("draft", None, "new_direction"))
    assert second["status"] == "invalid_proposal"
    assert not (tmp_path / "candidates" / second["candidate_id"]).exists()


def test_legacy_frontier_and_prompt_keep_original_fields(tmp_path):
    from superagent.controller.search_policy import choose_next_action
    records = [record("a", score=.9), record("a2", action="improve", score=.89, parent="a"),
               record("a3", action="improve", score=.88, parent="a"), record("b", direction="b", score=.8)]
    settings = {**config(), "search_strategy": "legacy", "initial_drafts": 2}
    assert choose_next_action(records, {}, settings).parent_candidate_id == "a2"
    task, data = task_data()
    run_single_round(task, data, MockLLMClient(), tmp_path, settings, ROOT / "configs/model_prices.yaml", project_root=ROOT)
    request = json.loads(next((tmp_path / "logs/model_calls").glob("*/request.json")).read_text(encoding="utf-8"))
    assert "Adaptive experiment protocol" not in request["system"]
    assert "direction_memory" not in json.loads(request["user"])["workspace_contract"]
    assert "max_output_tokens" not in request


def test_budget_blocks_second_research_request_before_network(tmp_path, monkeypatch):
    stub_resources(monkeypatch)
    class PaidStub(ResearchClient):
        billable = True
        provider = "HKUST-GZ AIGC"

        def complete(self, request, model):
            reply = super().complete(request, model)
            return LLMResponse(reply.content, self.provider, model, usage=ModelUsage(100, 50))

    task, data = task_data()
    client = PaidStub()
    result = run_single_round(task, data, client, tmp_path, {**config(), "budget_rmb": 2.1136},
                              ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["status"] == "budget_exhausted" and len(client.requests) == 1
    assert len(result["model_call_ids"]) == 1
    assert len((tmp_path / "logs/resource_events.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("missing_usage", [False, True])
def test_research_calls_share_budget_and_unknown_usage_stops(tmp_path, monkeypatch, missing_usage):
    stub_resources(monkeypatch)
    class PaidStub(ResearchClient):
        billable = True
        provider = "HKUST-GZ AIGC"

        def complete(self, request, model):
            reply = super().complete(request, model)
            usage = None if missing_usage and len(self.requests) == 2 else ModelUsage(100, 50)
            return LLMResponse(reply.content, self.provider, model, usage=usage)

    task, data = task_data()
    client = PaidStub()
    result = run_single_round(task, data, client, tmp_path, config(), ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["status"] == ("usage_unavailable" if missing_usage else "success")
    records = [json.loads(line) for line in (tmp_path / "logs/model_calls.jsonl").read_text().splitlines()]
    latest = {r["call_id"]: r for r in records}
    assert len(latest) == (2 if missing_usage else 3)
    if missing_usage:
        assert list(latest.values())[-1]["cost_rmb"] is None
        assert len((tmp_path / "logs/resource_events.jsonl").read_text().splitlines()) == 1
    else:
        assert all(r["cost_rmb"] > 0 for r in latest.values())


@pytest.mark.parametrize("name", ["in_vehicle_coupon_recommendation", "headlines_ctr"])
def test_twenty_step_released_task_search(name, tmp_path):
    task, data = task_data(name)
    settings = {**config(), "max_steps": 20}
    result = run_search_loop(task, data, MockLLMClient(), tmp_path, settings,
                             ROOT / "configs/model_prices.yaml", project_root=ROOT)
    assert result["steps_completed"] == 20 and result["selected_candidate_id"], result
    candidates = [json.loads(line) for line in (tmp_path / "logs/candidate_results.jsonl").read_text().splitlines()]
    assert all(r["status"] == "success" for r in candidates)
    actions = [r["action"] for r in candidates]
    assert actions[:8] == ["draft"] * 8
    assert actions.count("improve") >= 10
    assert all("diagnostics" in r for r in candidates)
    assert "parent_comparison" in next(r for r in candidates if r["action"] == "improve")["diagnostics"]
    assert (tmp_path / "direction_memory.json").is_file()
