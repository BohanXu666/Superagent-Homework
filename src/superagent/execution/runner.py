"""Timed subprocess runner for candidate classifiers."""
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from superagent.contracts import CandidateExecutionResult, DevelopmentData


_WORKER = r"""
import importlib.util, json, pickle, sys, traceback
from pathlib import Path
xfile, solution, outfile = map(Path, sys.argv[1:4])
try:
    with xfile.open("rb") as stream: data = pickle.load(stream)
    spec = importlib.util.spec_from_file_location("candidate_solution", solution)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = module.fit_predict(data["X_train"], data["y_train"], data["X_validation"], data["task_spec"])
    if isinstance(output, dict):
        labels, probabilities = output.get("labels"), output.get("probabilities")
    elif hasattr(output, "labels"):
        labels, probabilities = output.labels, getattr(output, "probabilities", None)
    else:
        raise TypeError("fit_predict must return PredictionOutput or a mapping with labels.")
    if labels is None:
        raise ValueError("PredictionOutput.labels is required.")
    if hasattr(labels, "tolist"): labels = labels.tolist()
    if probabilities is not None and hasattr(probabilities, "tolist"): probabilities = probabilities.tolist()
    if not isinstance(labels, (list, tuple)): labels = list(labels)
    expected = len(data["X_validation"])
    classes = data["task_spec"].get("class_labels", [])
    if not classes: raise ValueError("task_spec.class_labels is required.")
    if len(labels) != expected: raise ValueError(f"Expected {expected} labels, got {len(labels)}.")
    invalid = {str(value) for value in labels} - {str(value) for value in classes}
    if invalid: raise ValueError(f"Predictions contain labels outside class_labels: {sorted(invalid)[:10]}.")
    metric = data["task_spec"].get("metric", {})
    metric_name = metric.get("name", "accuracy") if isinstance(metric, dict) else str(metric)
    prediction_type = metric.get("prediction_input") if isinstance(metric, dict) else None
    needs_probabilities = prediction_type == "probabilities" or metric_name.lower().replace("-", "_") in {"roc_auc", "log_loss"}
    if needs_probabilities and probabilities is None:
        raise ValueError(f"Metric {metric_name!r} requires probabilities.")
    if probabilities is not None:
        if not isinstance(probabilities, (list, tuple)) or len(probabilities) != expected:
            raise ValueError("Probability matrix row count must match prediction rows.")
        if any(not isinstance(row, (list, tuple)) or len(row) != len(classes) for row in probabilities):
            raise ValueError("Probability matrix must have one column per class.")
    with outfile.open("w", encoding="utf-8") as stream:
        json.dump({"labels": labels, "probabilities": probabilities}, stream, default=lambda x: x.item())
except Exception:
    traceback.print_exc()
    raise
"""


def _candidate_environment() -> dict[str, str]:
    markers = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "ACCESS_KEY")
    env = {k: v for k, v in os.environ.items() if not any(m in k.upper() for m in markers)}
    source_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source_root, env.get("PYTHONPATH"))))
    return env


def _relative(run_root: Path, artifact: Path) -> str:
    return artifact.resolve().relative_to(run_root.resolve()).as_posix()


class CandidateRunner:
    def __init__(self, timeout_seconds: int = 300) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = timeout_seconds

    def run(self, candidate_id: str, solution_path: str | Path, run_directory: str | Path,
            data: DevelopmentData, task_spec: dict[str, Any]) -> CandidateExecutionResult:
        started = time.monotonic()
        run_root = Path(run_directory).resolve()
        folder = run_root / "candidates" / candidate_id
        folder.mkdir(parents=True, exist_ok=True)
        source, saved = Path(solution_path).resolve(), folder / "solution.py"
        if source != saved.resolve():
            shutil.copyfile(source, saved)
        input_path, prediction_path = folder / "execution_input.pkl", folder / "predictions.json"
        stdout_path, stderr_path = folder / "stdout.log", folder / "stderr.log"
        allowed_fields = ("task_description", "problem_type", "modality", "class_labels", "metric")
        safe_task_spec = {key: task_spec[key] for key in allowed_fields if key in task_spec}
        if "class_labels" not in safe_task_spec or "metric" not in safe_task_spec:
            raise ValueError("task_spec must include class_labels and metric.")
        with input_path.open("wb") as stream:
            pickle.dump({"X_train": data.train.features, "y_train": data.train.labels.to_numpy(),
                         "X_validation": data.validation.features, "task_spec": safe_task_spec}, stream)
        status, error = "success", None
        try:
            proc = subprocess.run([sys.executable, "-c", _WORKER, str(input_path), str(saved), str(prediction_path)],
                                  cwd=folder, capture_output=True, text=True, timeout=self.timeout_seconds,
                                  env=_candidate_environment())
            stdout_path.write_text(proc.stdout, encoding="utf-8")
            stderr_path.write_text(proc.stderr, encoding="utf-8")
            if proc.returncode:
                status, error = "error", proc.stderr[-4000:] or f"Exit code {proc.returncode}."
        except subprocess.TimeoutExpired as exc:
            status, error = "timeout", f"Candidate exceeded {self.timeout_seconds} seconds."
            stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout_path.write_text(stdout, encoding="utf-8")
            stderr_path.write_text(stderr, encoding="utf-8")
        result = CandidateExecutionResult(
            candidate_id, status, round(time.monotonic() - started, 4),
            _relative(run_root, prediction_path) if status == "success" else None,
            _relative(run_root, stdout_path), _relative(run_root, stderr_path), error)
        (folder / "execution.json").write_text(json.dumps(result.__dict__, indent=2), encoding="utf-8")
        return result
