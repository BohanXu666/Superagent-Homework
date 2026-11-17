"""Finalize a selected candidate without feeding test results back into search."""
import json
import shutil
from pathlib import Path
from typing import Any

from superagent.contracts import FinalData, OutputSpec, PredictionOutput
from superagent.evaluation.scorer import score_predictions
from superagent.execution.runner import CandidateRunner
from superagent.tools.prediction_validator import write_predictions_csv


def finalize_candidate(
    solution_path: str | Path,
    run_directory: str | Path,
    data: FinalData,
    task_spec: dict[str, Any],
    prediction_column: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Retrain the selected solution on development data and predict the test split once."""
    run_root = Path(run_directory).resolve()
    final_dir = run_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    source = Path(solution_path)
    saved_solution = final_dir / "solution.py"
    if source.resolve() != saved_solution.resolve():
        shutil.copyfile(source, saved_solution)
    execution = CandidateRunner(timeout_seconds).run_final(
        saved_solution, run_root, data.train_features, data.train_labels, data.test_features, task_spec,
    )
    result: dict[str, Any] = {
        "status": execution.status,
        "execution": execution.__dict__,
        "prediction_path": None,
        "prediction_check": None,
        "test_evaluation": None,
    }
    if execution.status != "success" or execution.prediction_path is None:
        (final_dir / "final_evaluation.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        return result
    payload = json.loads((run_root / execution.prediction_path).read_text(encoding="utf-8"))
    output = PredictionOutput(payload["labels"], payload.get("probabilities"))
    prediction_path = final_dir / "predictions.csv"
    check = write_predictions_csv(
        prediction_path, output.labels, OutputSpec(prediction_column, tuple(task_spec["class_labels"]))
    )
    result["prediction_path"] = "final/predictions.csv"
    result["prediction_check"] = check
    if check["valid"] and data.test_labels is not None:
        metric = score_predictions(
            data.test_labels, output, task_spec["metric"], task_spec["class_labels"], split="test"
        )
        result["test_evaluation"] = metric.__dict__
    (final_dir / "final_evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return result

