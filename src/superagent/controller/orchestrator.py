"""Coordinate exactly one proposal, candidate execution, and validation pass."""
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

import yaml

from superagent.contracts import (
    DevelopmentData,
    LLMContext,
    ModelCallRecord,
    OutputSpec,
    PredictionOutput,
    SearchDecision,
    TaskBundle,
)
from superagent.controller.budget import BudgetTracker, load_model_price
from superagent.controller.search_policy import choose_next_action
from superagent.data.inspector import summarize_development_data
from superagent.execution.dependencies import load_optional_dependencies
from superagent.evaluation.scorer import score_predictions
from superagent.execution.runner import CandidateRunner
from superagent.llm.prompts import build_request, parse_proposal
from superagent.search.journal import best_candidate, load_candidates
from superagent.tools.prediction_validator import write_predictions_csv
from superagent.tools.online_resources import OnlineResourceTools
from superagent.tracking.run_logger import RunLogger


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _restore_budget(run_root: Path, budget: BudgetTracker) -> None:
    path = run_root / "logs" / "model_calls.jsonl"
    if not path.is_file():
        return
    latest: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        latest[str(record.get("call_id"))] = record
    spent = Decimal("0")
    unknown = False
    for record in latest.values():
        if record.get("usage_status") == "unavailable":
            unknown = True
        elif record.get("usage_status") == "reported":
            value = record.get("cost_rmb")
            if value is None:
                unknown = True
            else:
                spent += Decimal(str(value))
    budget.restore(spent, unknown)


def _history_parent(history: Sequence[dict[str, Any]], metric: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    successful = [entry for entry in history if entry.get("execution_status") == "success"
                  and entry.get("validation_metric_value") is not None and entry.get("solution_code")]
    direction = metric.get("direction", "maximize")
    if successful:
        key = lambda entry: (
            entry["validation_metric_value"] if direction == "maximize" else -entry["validation_metric_value"],
            -float(entry.get("runtime_seconds", 0)),
            -int(entry.get("sequence", 0)),
        )
        best = max(successful, key=key)
        return best, best
    failed = [entry for entry in history if entry.get("execution_status") in {"error", "timeout"}
              and entry.get("solution_code")]
    return (failed[-1] if failed else None), None


def _normalize_history(history: Sequence[dict[str, Any]], project_root: str | Path | None) -> list[dict[str, Any]]:
    root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    normalized = []
    for index, entry in enumerate(history):
        status = entry.get("execution_status", entry.get("status"))
        code = entry.get("solution_code")
        solution_path = entry.get("solution_path")
        if not code and solution_path:
            run_directory = Path(entry.get("run_directory", ""))
            path = Path(solution_path)
            if not path.is_absolute():
                path = root / run_directory / path
            if path.is_file():
                code = path.read_text(encoding="utf-8")
        normalized.append({**entry, "sequence": entry.get("sequence", index),
                           "execution_status": status, "solution_code": code})
    return normalized


def _history_summary(history: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = ("candidate_id", "action", "execution_status", "validation_metric_value", "error_summary")
    return [
        {key: (_prompt_safe_text(entry.get(key)) if key == "error_summary" else entry.get(key))
         for key in fields}
        for entry in history[-10:]
    ]


def _prompt_safe_text(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    value = re.sub(r"(?i)(?<!\w)(?:[a-z]:[\\/]|\\\\)[^,\r\n;)\"]+", "<local path>", value)
    return re.sub(r"(?<![:/\w])/(?:[^/\s\"']+/)*[^/\s\"']+", "<local path>", value)


def _prompt_safe_description(description: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", description.strip())
    safe = [sentence.strip() for sentence in sentences if sentence.strip()
            and not re.search(r"\btest\b|test\.csv|y_test|c_test", sentence, re.I)]
    return _prompt_safe_text(" ".join(safe))


def _call_record(call_id: str, run_id: str, candidate_id: str, response: Any,
                 billable: bool, price_config: str | Path, request_path: str,
                 response_path: str, expected_provider: str | None = None) -> ModelCallRecord:
    usage = getattr(response, "usage", None)
    status = getattr(response, "status", "error")
    if not billable:
        usage_status = "mock"
        input_tokens = output_tokens = None
        prices = {"input_price_per_million": None, "output_price_per_million": None, "pricing_date": None}
    elif usage is None:
        usage_status = "unavailable"
        input_tokens = output_tokens = None
        raw = yaml.safe_load(Path(price_config).read_text(encoding="utf-8")) or {}
        model_price = raw.get("models", {}).get(response.model, {})
        prices = {"input_price_per_million": None, "output_price_per_million": None,
                  "pricing_date": str(model_price.get("pricing_date", raw["pricing_date"]))}
    else:
        input_tokens, output_tokens = usage.input_tokens, usage.output_tokens
        prices = load_model_price(price_config, response.model, input_tokens, expected_provider)
        usage_status = "reported"
    return ModelCallRecord(
        call_id, run_id, candidate_id, "experiment_proposal", response.provider, response.model,
        datetime.now(timezone.utc).isoformat(), status, input_tokens, output_tokens,
        prices["input_price_per_million"], prices["output_price_per_million"], prices["pricing_date"],
        request_path, response_path, usage_status,
    )


def run_single_round(
    task: TaskBundle,
    data: DevelopmentData,
    client: Any,
    run_directory: str | Path,
    config: dict[str, Any],
    price_config: str | Path,
    history: Sequence[dict[str, Any]] = (),
    project_root: str | Path | None = None,
    decision: SearchDecision | None = None,
    budget: BudgetTracker | None = None,
    step_index: int = 1,
    max_steps: int = 1,
) -> dict[str, Any]:
    """Run one model proposal and one deterministic validation attempt."""
    run_root = Path(run_directory).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name
    logger = RunLogger(run_root)
    summary = summarize_development_data(data)
    _write_json(run_root / "data_summary.json", summary)
    _write_json(run_root / "task_manifest.json", {
        "run_id": run_id, "task_id": task.task_id,
        "run_started_at_unix": config.get("_run_started_at_unix", time.time()),
        "max_runtime_seconds": config.get("max_runtime_seconds"),
        "task_description": _prompt_safe_description(task.task_description),
        "problem_type": task.problem_type, "modality": task.modality,
        "class_labels": list(task.class_labels), "metric": task.metric,
        "splits": {name: split for name, split in task.splits.items()
                   if name in {"train", "validation"}},
    })
    history = _normalize_history(history, project_root)
    default_parent, best = _history_parent(history, task.metric)
    parent = default_parent
    expected_action = "draft" if parent is None else (
        "debug" if parent["execution_status"] in {"error", "timeout"} else "improve"
    )
    if decision is not None:
        expected_action = decision.action
        if decision.parent_candidate_id is None:
            parent = None
        else:
            parent = next(
                (record for record in history if record.get("candidate_id") == decision.parent_candidate_id),
                None,
            )
            if parent is None:
                raise ValueError("Search decision references an unknown parent candidate.")
    parent_summary = None
    if parent:
        parent_summary = {
            "candidate_id": parent["candidate_id"],
            "execution_status": parent["execution_status"],
            "validation_metric_value": parent.get("validation_metric_value"),
            "error_summary": _prompt_safe_text(parent.get("error_summary")),
            "solution_code": parent["solution_code"],
        }
    task_context = {
        "task_description": _prompt_safe_description(task.task_description),
        "problem_type": task.problem_type,
        "modality": task.modality,
        "class_labels": list(task.class_labels),
        "metric": task.metric,
    }
    configured_output_tokens = getattr(client, "max_output_tokens", config.get("max_output_tokens"))
    max_output_tokens = int(configured_output_tokens) if configured_output_tokens is not None else None
    budget_output_tokens = max_output_tokens or int(config.get("budget_output_token_reserve", 8192))
    budget = budget or BudgetTracker(config.get("budget_rmb", 20.0), logger)
    optional_dependencies = load_optional_dependencies()
    resource_tools = OnlineResourceTools(run_root, config)
    resource_history, available_resources = resource_tools.llm_context()
    context = LLMContext(
        task=task_context,
        data_summary=summary,
        workspace_contract={
            "function": "fit_predict(train_features, train_labels, predict_features, task_spec)",
            "return_value": "A mapping with labels and optional probabilities.",
            "data_access": "The process receives train_features, train_labels, and validation features only.",
            "task_spec_fields": ["task_description", "problem_type", "modality", "class_labels", "metric", "resources"],
            "resources_available": available_resources,
            "resource_history": resource_history,
            "resource_request_limits": resource_tools.limits_context(),
            "parent_candidate": parent_summary,
            "requested_action": expected_action,
            "python_dependencies": {
                "base_packages": ["numpy", "pandas", "scikit-learn", "Pillow", "PyYAML"],
                "optional_packages_installed_on_demand": {
                    module: f"{item['distribution']}=={item['version']}"
                    for module, item in optional_dependencies.items()
                },
                "rule": (
                    "If an allowlisted optional import is missing, the controller installs its pinned "
                    "version in this run and retries the same candidate once. Do not run pip, subprocesses, or network code."
                ),
            },
        },
        available_tools=[
            {"name": "CandidateRunner", "description": "Run one candidate on train data and predict validation rows."},
            {"name": "prediction_validator", "description": "Check validation prediction rows and class labels."},
            {"name": "validation_scorer", "description": "Compute the task metric locally using validation labels."},
            {"name": "paper_search", "description": "Search general research references through Crossref."},
            {"name": "pretrained_model_search_download", "description": "Search public Hugging Face models and download safe model assets."},
        ],
        history_summary=_history_summary(history),
        best_candidate=({key: best.get(key) for key in ("candidate_id", "validation_metric_value", "runtime_seconds")}
                        if best else None),
        budget={"limit_rmb": float(budget.limit_rmb), "spent_rmb": float(budget.spent_rmb),
                "remaining_rmb": budget.remaining_rmb, "steps_used": step_index - 1,
                "max_steps": max_steps, "max_output_tokens": max_output_tokens},
    )
    request = build_request(context)
    call_id, candidate_id = f"call_{uuid.uuid4().hex[:12]}", f"cand_{uuid.uuid4().hex[:12]}"
    billable = bool(getattr(client, "billable", False))
    configured_model = config.get("model", "deterministic-mock")
    if billable:
        expected_provider = getattr(client, "provider", None)
        worst_case_prices = load_model_price(price_config, configured_model, expected_provider=expected_provider)
        can_afford = budget.can_afford(
            int(config.get("max_input_tokens", 32768)), budget_output_tokens,
            worst_case_prices["input_price_per_million"], worst_case_prices["output_price_per_million"],
        )
        if not can_afford:
            result = {"run_id": run_id, "candidate_id": candidate_id, "status": "budget_exhausted",
                      "error_summary": "The configured token limit cannot be covered by the remaining budget."}
            logger.record_candidate_result(result)
            logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                                    "action": "stop", "reason": "budget_exhausted"})
            return result
    pending_response = {"content": "", "provider": getattr(client, "provider", "unknown"),
                        "model": configured_model, "status": "pending", "usage": None, "error": None}
    request_path, response_path = logger.save_model_exchange(call_id, request, pending_response)
    if billable:
        logger.record_model_call({
            "call_id": call_id, "run_id": run_id, "candidate_id": candidate_id,
            "purpose": "experiment_proposal", "provider": getattr(client, "provider", "unknown"),
            "model": configured_model, "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "pending", "input_tokens": None, "output_tokens": None,
            "input_price_per_million": None, "output_price_per_million": None,
            "pricing_date": None, "cost_rmb": None, "request_path": request_path,
            "response_path": response_path, "usage_status": "unavailable",
        })
    response: Any
    try:
        response = client.complete(request, configured_model)
    except Exception as exc:
        response = type("ClientFailure", (), {
            "content": "", "provider": getattr(client, "provider", "unknown"),
            "model": configured_model, "status": "error",
            "usage": getattr(exc, "usage", None), "error": str(exc),
        })()
    response_payload = {
        "content": getattr(response, "content", ""), "provider": response.provider,
        "model": response.model, "status": response.status,
        "usage": (vars(response.usage) if getattr(response, "usage", None) else None),
        "error": getattr(response, "error", None),
    }
    request_path, response_path = logger.save_model_exchange(call_id, request, response_payload)
    call_record = _call_record(call_id, run_id, candidate_id, response, billable,
                               price_config, request_path, response_path,
                               getattr(client, "provider", None))
    budget.record_call(call_record)
    root_for_relative_paths = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    try:
        relative_run_directory = run_root.relative_to(root_for_relative_paths).as_posix()
    except ValueError:
        relative_run_directory = Path(os.path.relpath(run_root, root_for_relative_paths)).as_posix()
    base_result = {"run_id": run_id, "candidate_id": candidate_id, "call_id": call_id,
                   "run_directory": relative_run_directory, "proposal": None,
                   "attempted_action": expected_action,
                   "attempted_parent_candidate_id": parent["candidate_id"] if parent else None}
    if response.status not in {"success", "mock"}:
        result = {**base_result, "status": "model_call_error", "error_summary": getattr(response, "error", None)}
        logger.record_candidate_result(result)
        logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                                "action": "stop", "reason": "model_call_failed", "usage_status": call_record.usage_status})
        return result
    if billable and call_record.usage_status != "reported":
        result = {**base_result, "status": "usage_unavailable",
                  "error_summary": "The model call did not report actual token usage; no candidate was executed."}
        logger.record_candidate_result(result)
        logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                                "action": "stop", "reason": "usage_unavailable"})
        return result
    try:
        proposal = parse_proposal(response.content)
        if proposal.action != expected_action:
            raise ValueError(f"Expected action {expected_action!r} for the selected parent.")
        expected_parent = parent["candidate_id"] if parent else None
        if proposal.parent_candidate_id != expected_parent:
            raise ValueError("Proposal parent_candidate_id does not match the selected parent.")
    except ValueError as exc:
        result = {**base_result, "status": "invalid_proposal", "error_summary": str(exc)}
        logger.record_candidate_result(result)
        logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                                "action": "proposal_rejected", "reason": "invalid_proposal"})
        return result

    resource_events = resource_tools.execute_requests(proposal.resource_requests, candidate_id)
    _, available_resources = resource_tools.llm_context()
    candidate_resources = {alias: item["path"] for alias, item in available_resources.items()}
    candidate_dir = run_root / "candidates" / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    solution_path = candidate_dir / "solution.py"
    solution_path.write_text(proposal.code, encoding="utf-8")
    task_spec = {**task_context, "class_labels": list(task.class_labels), "resources": candidate_resources}
    execution = CandidateRunner(int(config.get("candidate_timeout_seconds", 300))).run(
        candidate_id, solution_path, run_root, data, task_spec,
    )
    result = {**base_result, "status": execution.status, "action": proposal.action,
              "execution_status": execution.status,
              "parent_candidate_id": proposal.parent_candidate_id,
              "hypothesis": proposal.hypothesis, "change_summary": proposal.change_summary,
              "runtime_seconds": execution.runtime_seconds, "error_summary": execution.error_summary,
              "resource_event_ids": [event["event_id"] for event in resource_events],
              "resources": candidate_resources,
              "execution_path": f"candidates/{candidate_id}/execution.json",
              "solution_path": f"candidates/{candidate_id}/solution.py",
              "validation_result_path": None, "validation_metric_value": None}
    if execution.status == "success" and execution.prediction_path:
        prediction_path = run_root / execution.prediction_path
        output_data = json.loads(prediction_path.read_text(encoding="utf-8"))
        output = PredictionOutput(output_data["labels"], output_data.get("probabilities"))
        prediction_check = write_predictions_csv(
            candidate_dir / "validation_predictions.csv", output.labels,
            OutputSpec("prediction", tuple(task.class_labels)),
        )
        if not prediction_check["valid"]:
            result.update(status="prediction_invalid", error_summary="; ".join(prediction_check["errors"]))
        else:
            try:
                validation = score_predictions(data.validation.labels, output, task.metric, task.class_labels)
                validation_dict = {**validation.__dict__, "sample_count": int(validation.sample_count)}
                _write_json(candidate_dir / "validation_result.json", validation_dict)
                result.update(validation_result_path=f"candidates/{candidate_id}/validation_result.json",
                              validation_metric_name=validation.metric_name,
                              validation_metric_value=validation.metric_value,
                              prediction_check=prediction_check)
            except Exception as exc:
                result.update(status="evaluation_error", error_summary=str(exc))
    result["proposal"] = {"action": proposal.action, "parent_candidate_id": proposal.parent_candidate_id,
                          "hypothesis": proposal.hypothesis, "change_summary": proposal.change_summary,
                          "resource_requests": proposal.resource_requests}
    logger.record_candidate_result(result)
    logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                            "action": "candidate_complete", "reason": "single_round_complete",
                            "candidate_status": result["status"], "usage_status": call_record.usage_status})
    return result


def run_search_loop(
    task: TaskBundle,
    data: DevelopmentData,
    client: Any,
    run_directory: str | Path,
    config: dict[str, Any],
    price_config: str | Path,
    project_root: str | Path | None = None,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Run the AIDE-style solution-tree search until a deterministic stop condition."""
    run_root = Path(run_directory).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_root)
    run_id = run_root.name
    budget = BudgetTracker(config.get("budget_rmb", 20.0), logger)
    _restore_budget(run_root, budget)
    started = started_at if started_at is not None else time.monotonic()
    total_seconds = int(config.get("max_runtime_seconds", 7200))
    reserve_seconds = max(
        int(config.get("finalization_reserve_seconds", 900)),
        int(config.get("candidate_timeout_seconds", 300)),
    )
    search_deadline = started + max(0, total_seconds - reserve_seconds)
    max_resource_requests = max(0, int(config.get("max_resource_requests_per_candidate", 2)))
    max_candidate_downloads = min(max_resource_requests, max(0, int(config.get("max_model_downloads", 2))))
    resource_time_reserve = (
        max_resource_requests * int(config.get("resource_timeout_seconds", 20))
        + max_candidate_downloads * int(config.get("model_download_timeout_seconds", 300))
    )
    worst_round_seconds = (
        int(getattr(client, "timeout_seconds", 0))
        + int(config.get("candidate_timeout_seconds", 300))
        + resource_time_reserve
    )
    max_steps = int(config.get("max_steps", 18))
    stop_reason = "unknown"
    while True:
        records = load_candidates(run_root)
        if time.monotonic() >= search_deadline:
            stop_reason = "time_reserve_reached"
            break
        if time.monotonic() + worst_round_seconds > search_deadline:
            stop_reason = "time_reserve_reached"
            break
        if budget.usage_unknown:
            stop_reason = "usage_unavailable"
            break
        decision = choose_next_action(records, task.metric, {**config, "max_steps": max_steps})
        if decision.action == "stop":
            stop_reason = decision.reason
            break
        logger.record_decision({
            "run_id": run_id,
            "step": len(records) + 1,
            "action": decision.action,
            "parent_candidate_id": decision.parent_candidate_id,
            "reason": decision.reason,
            "spent_rmb": float(budget.spent_rmb),
            "remaining_rmb": budget.remaining_rmb,
        })
        result = run_single_round(
            task, data, client, run_root, config, price_config, records, project_root,
            decision, budget, len(records) + 1, max_steps,
        )
        if result["status"] in {
            "budget_exhausted", "model_call_error", "usage_unavailable",
        }:
            stop_reason = result["status"]
            break
    records = load_candidates(run_root)
    selected = best_candidate(records, task.metric)
    summary = {
        "run_id": run_id,
        "status": "search_complete" if selected else "search_incomplete",
        "stop_reason": stop_reason,
        "elapsed_seconds": round(time.monotonic() - started, 4),
        "steps_completed": len(records),
        "spent_rmb": float(budget.spent_rmb) if not budget.usage_unknown else None,
        "usage_status": "unavailable" if budget.usage_unknown else "reported",
        "selected_candidate_id": selected.get("candidate_id") if selected else None,
        "selected_solution_path": selected.get("solution_path") if selected else None,
        "selected_validation_metric": selected.get("validation_metric_value") if selected else None,
        "selected_resources": selected.get("resources", {}) if selected else {},
    }
    _write_json(run_root / "search_summary.json", summary)
    logger.record_decision({
        "run_id": run_id,
        "action": "stop",
        "reason": stop_reason,
        "selected_candidate_id": summary["selected_candidate_id"],
        "spent_rmb": summary["spent_rmb"],
    })
    return summary

