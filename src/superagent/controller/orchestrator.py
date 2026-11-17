"""Coordinate exactly one proposal, candidate execution, and validation pass."""
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

from superagent.contracts import (
    DevelopmentData,
    LLMContext,
    ModelCallRecord,
    OutputSpec,
    PredictionOutput,
    TaskBundle,
)
from superagent.controller.budget import BudgetTracker, load_model_price
from superagent.data.inspector import summarize_development_data
from superagent.evaluation.scorer import score_predictions
from superagent.execution.runner import CandidateRunner
from superagent.llm.prompts import build_request, parse_proposal
from superagent.tools.prediction_validator import write_predictions_csv
from superagent.tracking.run_logger import RunLogger


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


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
        "task_description": _prompt_safe_description(task.task_description),
        "problem_type": task.problem_type, "modality": task.modality,
        "class_labels": list(task.class_labels), "metric": task.metric,
        "splits": {name: split for name, split in task.splits.items()
                   if name in {"train", "validation"}},
    })
    history = _normalize_history(history, project_root)
    parent, best = _history_parent(history, task.metric)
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
    max_output_tokens = int(getattr(client, "max_output_tokens", config.get("max_output_tokens", 8192)))
    budget = BudgetTracker(config.get("budget_rmb", 20.0), logger)
    context = LLMContext(
        task=task_context,
        data_summary=summary,
        workspace_contract={
            "function": "fit_predict(train_features, train_labels, predict_features, task_spec)",
            "return_value": "A mapping with labels and optional probabilities.",
            "data_access": "The process receives train_features, train_labels, and validation features only.",
            "task_spec_fields": ["task_description", "problem_type", "modality", "class_labels", "metric"],
            "parent_candidate": parent_summary,
        },
        available_tools=[
            {"name": "CandidateRunner", "description": "Run one candidate on train data and predict validation rows."},
            {"name": "prediction_validator", "description": "Check validation prediction rows and class labels."},
            {"name": "validation_scorer", "description": "Compute the task metric locally using validation labels."},
        ],
        history_summary=_history_summary(history),
        best_candidate=({key: best.get(key) for key in ("candidate_id", "validation_metric_value", "runtime_seconds")}
                        if best else None),
        budget={"limit_rmb": float(budget.limit_rmb), "spent_rmb": 0.0,
                "remaining_rmb": float(budget.limit_rmb), "steps_used": 0,
                "max_steps": 1, "max_output_tokens": max_output_tokens},
    )
    request = build_request(context)
    call_id, candidate_id = f"call_{uuid.uuid4().hex[:12]}", f"cand_{uuid.uuid4().hex[:12]}"
    billable = bool(getattr(client, "billable", False))
    configured_model = config.get("model", "deterministic-mock")
    if billable:
        expected_provider = getattr(client, "provider", None)
        worst_case_prices = load_model_price(price_config, configured_model, expected_provider=expected_provider)
        can_afford = budget.can_afford(
            int(config.get("max_input_tokens", 32768)), max_output_tokens,
            worst_case_prices["input_price_per_million"], worst_case_prices["output_price_per_million"],
        )
        if not can_afford:
            result = {"run_id": run_id, "candidate_id": candidate_id, "status": "budget_exhausted",
                      "error_summary": "The configured token limit cannot be covered by the remaining budget."}
            logger.record_candidate_result(result)
            logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                                    "action": "stop", "reason": "budget_exhausted"})
            return result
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
                   "run_directory": relative_run_directory, "proposal": None}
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
        expected_action = "draft" if parent is None else (
            "debug" if parent["execution_status"] in {"error", "timeout"} else "improve"
        )
        if proposal.action != expected_action:
            raise ValueError(f"Expected action {expected_action!r} for the selected parent.")
        expected_parent = parent["candidate_id"] if parent else None
        if proposal.parent_candidate_id != expected_parent:
            raise ValueError("Proposal parent_candidate_id does not match the selected parent.")
    except ValueError as exc:
        result = {**base_result, "status": "invalid_proposal", "error_summary": str(exc)}
        logger.record_candidate_result(result)
        logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                                "action": "stop", "reason": "invalid_proposal"})
        return result

    candidate_dir = run_root / "candidates" / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    solution_path = candidate_dir / "solution.py"
    solution_path.write_text(proposal.code, encoding="utf-8")
    task_spec = {**task_context, "class_labels": list(task.class_labels)}
    execution = CandidateRunner(int(config.get("candidate_timeout_seconds", 300))).run(
        candidate_id, solution_path, run_root, data, task_spec,
    )
    result = {**base_result, "status": execution.status, "action": proposal.action,
              "execution_status": execution.status,
              "parent_candidate_id": proposal.parent_candidate_id,
              "hypothesis": proposal.hypothesis, "change_summary": proposal.change_summary,
              "runtime_seconds": execution.runtime_seconds, "error_summary": execution.error_summary,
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
                          "hypothesis": proposal.hypothesis, "change_summary": proposal.change_summary}
    logger.record_candidate_result(result)
    logger.record_decision({"run_id": run_id, "candidate_id": candidate_id,
                            "action": "stop", "reason": "single_round_complete",
                            "candidate_status": result["status"], "usage_status": call_record.usage_status})
    return result

