"""Command-line entry point for one proposal and validation experiment."""
import argparse
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from superagent.contracts import TaskBundle
from superagent.controller.orchestrator import run_search_loop, run_single_round
from superagent.data.inspector import summarize_development_data
from superagent.data.loader import (
    _image_split_dirs,
    _npy_paths,
    _read_table,
    _resolve_target_column,
    _table_path,
    load_final_data,
    load_development_data,
)
from superagent.finalization.predictor import finalize_candidate
from superagent.llm.client import AIGCClient, MockLLMClient
from superagent.execution.runner import candidate_time_limit


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_description(task_dir: Path, override: str | None) -> str:
    if override:
        source = override
    else:
        readme = next((task_dir / name for name in ("README.md", "Readme.md") if (task_dir / name).is_file()), None)
        if readme is None:
            raise FileNotFoundError("Task README.md or Readme.md is required, or pass --task-description.")
        source = readme.read_text(encoding="utf-8")
    sentences = re.split(r"(?<=[.!?])\s+", source.strip())
    allowed = [re.sub(r"\s+", " ", item.strip()) for item in sentences
               if item.strip() and not re.search(r"\btest\b|test\.csv|y_test|c_test", item, re.I)]
    if not allowed:
        raise ValueError("No task-description text remains after removing test-specific instructions.")
    return " ".join(allowed)


def _infer_modality(summary: dict) -> str:
    modality = summary["train"].get("modality", "tabular")
    if modality in {"image", "mixed"}:
        return modality
    text_columns = summary["train"].get("text_length", {})
    cardinality = summary["train"].get("category_cardinality", {})
    for column, item in text_columns.items():
        count = item.get("non_missing_count", 0)
        unique_values = cardinality.get(column, 0)
        if item.get("mean_chars", 0) >= 20 and unique_values >= 20 and unique_values / max(count, 1) >= 0.01:
            return "text"
    return "tabular"


def _labels_from_train(data) -> tuple:
    labels = data.train.labels.drop_duplicates().tolist()
    labels = [value.item() if hasattr(value, "item") else value for value in labels]
    return tuple(sorted(labels, key=str))


def _task_splits(task_dir: Path, target_column: str | None) -> dict:
    relative = Path(os.path.relpath(task_dir.resolve(), PROJECT_ROOT.resolve())).as_posix()
    train_npy, val_npy, test_npy = (
        _npy_paths(task_dir, "train"), _npy_paths(task_dir, "val"), _npy_paths(task_dir, "test")
    )
    if train_npy and val_npy:
        result = {
            "train": {"features_path": f"{relative}/{train_npy[0].name}",
                      "labels_path": f"{relative}/{train_npy[1].name}"},
            "validation": {"features_path": f"{relative}/{val_npy[0].name}",
                           "labels_path": f"{relative}/{val_npy[1].name}"},
        }
        if test_npy:
            result["test"] = {"features_path": f"{relative}/{test_npy[0].name}",
                              "labels_path": f"{relative}/{test_npy[1].name}"}
        return result
    image_dirs = _image_split_dirs(task_dir)
    if image_dirs:
        result = {
            "train": {"layout": "class_subdirectories", "data_path": f"{relative}/train"},
            "validation": {"layout": "class_subdirectories",
                           "data_path": f"{relative}/{image_dirs[1].name}"},
        }
        test_dir = task_dir / "test"
        if test_dir.is_dir():
            result["test"] = {"layout": "class_subdirectories", "data_path": f"{relative}/test"}
        return result
    train_table, val_table = _table_path(task_dir, "train"), _table_path(task_dir, "val")
    if train_table and val_table:
        target = _resolve_target_column(_read_table(train_table), target_column)
        result = {
            "train": {"table_path": f"{relative}/{train_table.name}", "target_column": target},
            "validation": {"table_path": f"{relative}/{val_table.name}", "target_column": target},
        }
        test_table = _table_path(task_dir, "test")
        if test_table:
            result["test"] = {"table_path": f"{relative}/{test_table.name}", "target_column": target}
        return result
    raise FileNotFoundError(f"Could not describe supported task inputs under {task_dir}.")


def _validate_resume(run_directory: Path, task: TaskBundle,
                     max_runtime_seconds: int | None = None) -> float:
    final_directory = run_directory / "final"
    if final_directory.is_dir() and any(final_directory.iterdir()):
        raise ValueError(
            "Cannot resume: finalization has begun, so the test split may already have been accessed. "
            "Start a new run directory instead."
        )
    summary_path = run_directory / "search_summary.json"
    if summary_path.is_file() and json.loads(summary_path.read_text(encoding="utf-8")).get("selected_solution_path"):
        raise ValueError("Search already selected a final candidate; use finalize instead of resuming search.")
    manifest_path = run_directory / "task_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Cannot resume: task_manifest.json is missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    started_at = manifest.get("run_started_at_unix")
    if not isinstance(started_at, (int, float)):
        raise ValueError("Cannot resume: the original run start time is missing.")
    expected_splits = {name: split for name, split in task.splits.items() if name in {"train", "validation"}}
    if (
        manifest.get("task_id") != task.task_id
        or manifest.get("task_description") != task.task_description
        or manifest.get("problem_type") != task.problem_type
        or manifest.get("modality") != task.modality
        or manifest.get("metric") != task.metric
        or manifest.get("splits") != expected_splits
        or [str(value) for value in manifest.get("class_labels", [])] != [str(value) for value in task.class_labels]
        or (max_runtime_seconds is not None and manifest.get("max_runtime_seconds") != max_runtime_seconds)
    ):
        raise ValueError("Cannot resume: the task does not match the existing run directory.")
    return float(started_at)


def _selected_resource_paths(search: dict) -> dict[str, str]:
    resources = search.get("selected_resources", {})
    if not isinstance(resources, dict):
        raise ValueError("Saved selected_resources must map aliases to model paths.")
    paths = {}
    for alias, item in resources.items():
        path = item.get("path") if isinstance(item, dict) else item
        if not isinstance(path, str) or not path:
            raise ValueError(f"Saved model resource {alias!r} has no valid path.")
        paths[alias] = path
    return paths


def _finalize_selection(run_directory: Path, task_dir: Path, metadata: dict, search: dict,
                        prediction_column: str, target_column: str | None,
                        timeout_seconds: int, mode: str) -> dict:
    final_dir = run_directory / "final"
    marker_path = final_dir / "finalization.json"
    candidate_id = search.get("selected_candidate_id")
    solution = search.get("selected_solution_path")
    if not candidate_id or not solution:
        raise ValueError("No saved selected candidate is available for finalization.")
    if marker_path.is_file():
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("selected_candidate_id") != candidate_id or marker.get("selected_solution_path") != solution:
            raise ValueError("Cannot change the selected candidate after finalization has begun.")
    evaluation_path = final_dir / "final_evaluation.json"
    if evaluation_path.is_file():
        existing = json.loads(evaluation_path.read_text(encoding="utf-8"))
        if existing.get("status") == "success":
            if not (final_dir / "predictions.csv").is_file():
                raise FileNotFoundError("Finalization already succeeded; restore the saved final/predictions.csv.")
            return existing
    source = run_directory / solution
    if not source.is_file():
        raise FileNotFoundError(f"Saved candidate code is missing: {source}")
    resources = _selected_resource_paths(search)
    model_root = (run_directory / "resources" / "models").resolve()
    for alias, value in resources.items():
        path = (run_directory / value).resolve()
        if not path.is_relative_to(model_root) or not path.is_dir():
            raise FileNotFoundError(f"Restore the saved model directory for resource {alias!r}: {path}")
    expected_splits = metadata.get("splits", {})
    actual_splits = _task_splits(task_dir, target_column)
    if any(actual_splits.get(name) != expected_splits.get(name) for name in ("train", "validation")):
        raise ValueError("Task directory or target column does not match the saved development inputs.")
    spec = {key: metadata[key] for key in ("task_description", "problem_type", "modality", "class_labels", "metric")}
    spec["resources"] = resources
    final_dir.mkdir(parents=True, exist_ok=True)
    marker = {
        "selected_candidate_id": candidate_id, "selected_solution_path": solution,
        "resources": resources, "mode": mode, "status": "started",
        "started_at": datetime.now(timezone.utc).isoformat(), "timeout_seconds": timeout_seconds,
    }
    marker_path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")
    started = time.monotonic()
    final_data = load_final_data(task_dir, target_column=target_column)
    remaining = timeout_seconds - int(time.monotonic() - started)
    if remaining <= 0:
        result = {"status": "time_exhausted"}
    else:
        result = finalize_candidate(source, run_directory, final_data, spec, prediction_column, remaining)
    marker.update(status=result["status"], elapsed_seconds=round(time.monotonic() - started, 4),
                  completed_at=datetime.now(timezone.utc).isoformat())
    marker_path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _finalize_saved(args: argparse.Namespace) -> int:
    run_directory = Path(args.run_directory)
    if not run_directory.is_absolute():
        run_directory = PROJECT_ROOT / run_directory
    run_directory = run_directory.resolve()
    search = json.loads((run_directory / "search_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_directory / "task_manifest.json").read_text(encoding="utf-8"))
    config_path = run_directory / "run_config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        config = yaml.safe_load((PROJECT_ROOT / "configs/default.yaml").read_text(encoding="utf-8")) or {}
    timeout = args.timeout_seconds
    if timeout is None:
        timeout = candidate_time_limit(config, search.get("selected_resources"))
    if timeout <= 0:
        raise ValueError("Finalization timeout must be positive.")
    target = args.target_column
    if target is None:
        target = metadata.get("splits", {}).get("train", {}).get("target_column")
    result = _finalize_selection(
        run_directory, Path(args.task_dir).resolve(), metadata, search,
        args.prediction_column, target, timeout, "finalize_only",
    )
    print(json.dumps({"run_directory": str(run_directory), "search": search, "final": result},
                     ensure_ascii=False, indent=2, default=str))
    return 0 if result["status"] == "success" else 1


def _run(args: argparse.Namespace) -> int:
    session_started = time.monotonic()
    defaults_path = PROJECT_ROOT / "configs" / "default.yaml"
    price_path = PROJECT_ROOT / "configs" / "model_prices.yaml"
    config = yaml.safe_load(defaults_path.read_text(encoding="utf-8")) or {}
    if getattr(args, "search_strategy", None):
        config["search_strategy"] = args.search_strategy
    if getattr(args, "time_limit_seconds", None):
        total_seconds = args.time_limit_seconds
        config["max_runtime_seconds"] = total_seconds
        config["finalization_reserve_seconds"] = min(
            int(config.get("finalization_reserve_seconds", 900)),
            max(int(config["candidate_timeout_seconds"]), total_seconds // 4),
        )
    if getattr(args, "max_steps", None) is not None:
        if args.max_steps < 0:
            raise ValueError("max-steps must be non-negative; use 0 for no step limit.")
        config["max_steps"] = args.max_steps or sys.maxsize
    if args.client == "aigc":
        api_config = yaml.safe_load((PROJECT_ROOT / "configs" / "aigc_api.yaml").read_text(encoding="utf-8")) or {}
        model = args.model or api_config["model"]
        config["model"] = model
        client = AIGCClient(
            api_config["base_url"], api_config.get("api_key_env", "AIGC_API_KEY"),
            int(api_config.get("timeout_seconds", 360)), config.get("max_output_tokens"),
            int(api_config.get("max_attempts", 5)),
        )
    else:
        client = MockLLMClient()
        if args.model:
            config["model"] = args.model
    task_dir = Path(args.task_dir).resolve()
    target_column = args.target_column
    data = load_development_data(task_dir, target_column=target_column)
    summary = summarize_development_data(data)
    metric_name = args.metric.lower().replace("-", "_")
    prediction_input = "probabilities" if metric_name in {"roc_auc", "log_loss"} else "labels"
    metric = {"name": metric_name, "direction": args.direction,
              "prediction_input": prediction_input, "parameters": {}}
    task = TaskBundle(
        task_id=args.task_id or task_dir.name,
        task_description=_read_description(task_dir, args.task_description),
        problem_type="classification",
        modality=args.modality or _infer_modality(summary),
        class_labels=_labels_from_train(data),
        metric=metric,
        splits=_task_splits(task_dir, target_column),
    )
    run_id = args.run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    run_directory = Path(args.run_directory) if args.run_directory else PROJECT_ROOT / "runs" / "local" / run_id
    if not run_directory.is_absolute():
        run_directory = (PROJECT_ROOT / run_directory).resolve()
    if run_directory.exists() and any(run_directory.iterdir()) and not (
        args.command == "search" and args.resume
    ):
        raise FileExistsError(f"Run directory already contains files: {run_directory}")
    original_started_at = time.time()
    if args.command == "search" and args.resume:
        original_started_at = _validate_resume(
            run_directory, task, int(config["max_runtime_seconds"])
        )
    config["_run_started_at_unix"] = original_started_at
    elapsed_before_session = max(0.0, time.time() - original_started_at)
    if args.command == "search":
        search = run_search_loop(task, data, client, run_directory, config, price_path,
                                 project_root=PROJECT_ROOT,
                                 started_at=session_started - elapsed_before_session)
        result = {"search": search, "final": None}
        if search["selected_solution_path"]:
            remaining = int(config["max_runtime_seconds"] - (
                elapsed_before_session + time.monotonic() - session_started
            ))
            if remaining <= 0:
                result["final"] = {"status": "time_exhausted"}
                print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
                return 1
            metadata = json.loads((run_directory / "task_manifest.json").read_text(encoding="utf-8"))
            result["final"] = _finalize_selection(
                run_directory, task_dir, metadata, search, args.prediction_column, target_column,
                min(candidate_time_limit(config, search.get("selected_resources")), remaining), "search",
            )
        success = search["selected_solution_path"] is not None and result["final"]["status"] == "success"
    else:
        result = run_single_round(task, data, client, run_directory, config, price_path,
                                  project_root=PROJECT_ROOT)
        success = result["status"] == "success"
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if success else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one proposal, candidate execution, and validation scoring pass.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    final = subparsers.add_parser("finalize", help="Generate final predictions from a saved selection without LLM calls or search.")
    final.add_argument("--run-directory", required=True, help="Existing run containing search_summary.json.")
    final.add_argument("--task-dir", required=True, help="The original task directory.")
    final.add_argument("--target-column", help="Defaults to the target column in the saved manifest.")
    final.add_argument("--prediction-column", default="prediction")
    final.add_argument("--timeout-seconds", type=int, help="Final-only execution timeout; defaults to the saved run configuration.")
    final.set_defaults(handler=_finalize_saved)
    for name, help_text in (
        ("run", "Run exactly one candidate round with Mock or HKUST(GZ) AIGC API."),
        ("search", "Run the autonomous AIDE-style search loop, then finalize and evaluate once on test data."),
    ):
        run = subparsers.add_parser(name, help=help_text)
        run.add_argument("--client", choices=("mock", "aigc"), default="mock",
                         help="mock is free and default; aigc sends paid requests using AIGC_API_KEY.")
        run.add_argument("--model", help="School API model name; must have a price entry in model_prices.yaml.")
        run.add_argument("--search-strategy", choices=("legacy", "adaptive"),
                         help="adaptive uses direction memory and bounded research; legacy reproduces init8 Top-3.")
        run.add_argument("--task-dir", required=True, help="Released task directory.")
        run.add_argument("--task-id", help="Logging identifier only; it does not select a solution.")
        run.add_argument("--task-description", help="Optional task text; test-specific sentences are filtered out.")
        run.add_argument("--target-column", help="Target column for table inputs; common label names are inferred.")
        run.add_argument("--modality", choices=("tabular", "text", "image", "mixed"))
        run.add_argument("--metric", default="accuracy")
        run.add_argument("--direction", choices=("maximize", "minimize"), default="maximize")
        run.add_argument("--run-id")
        run.add_argument("--run-directory", help="Run directory; defaults to runs/local/<run_id>.")
        if name == "search":
            run.add_argument("--time-limit-seconds", type=int,
                             help="Total run limit including finalization; defaults to 7200.")
            run.add_argument("--max-steps", type=int, help="Maximum candidate count; 0 removes the step limit.")
            run.add_argument("--prediction-column", default="prediction",
                             help="Single output column name for final predictions.csv.")
            run.add_argument("--resume", action="store_true",
                             help="Resume an interrupted search in --run-directory and restore logged budget.")
        run.set_defaults(handler=_run)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

