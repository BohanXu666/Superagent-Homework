"""Predict using frozen model artifacts, without any further LLM calls or refitting."""
import json
from pathlib import Path
import shutil
import uuid

import pandas as pd

from superagent.evaluation.scorer import score_predictions
from superagent.execution.experiment import ExperimentRunner
from superagent.util import digest, dump, now


def predict_features(run_directory, features, timeout=180):
    root = Path(run_directory).resolve()
    final = root / "final"
    meta = json.loads((final / "metadata.json").read_text(encoding="utf-8"))
    runtime = root / "runtime"
    runtime_hash = digest("".join(p.relative_to(runtime).as_posix() + digest(p.read_bytes()) for p in sorted(runtime.rglob("*.py"))))
    if runtime_hash != meta["source_hash"]:
        raise ValueError("Frozen runtime source hash changed")
    code = (final / "solution.py").read_text(encoding="utf-8")
    if digest(code) != meta["solution_hash"] or digest((final / "model.joblib").read_bytes()) != meta["model_hash"]:
        raise ValueError("Frozen solution or model hash changed")
    folder = root / "inference" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    shutil.copy2(final / "model.joblib", folder / "model.joblib")
    result = ExperimentRunner(timeout, root / "runtime").run(folder, code, None, None, features,
                                                           meta["task_spec"], meta["seed"], predict_only=True)
    if result["status"] != "success":
        raise RuntimeError(result.get("error"))
    return result["predictions"]


def evaluate_test(task, run_directory):
    root = Path(run_directory)
    path = root / "test_evaluation.json"
    if path.exists():
        raise ValueError("This frozen run was already evaluated; preserve the original result")
    meta = json.loads((root / "final" / "metadata.json").read_text(encoding="utf-8"))
    split = task.split("test", final=True)
    predictions = predict_features(root, split.features)
    # Scorer is reused as a pure function; this is a separate final-only entry point.
    score = score_predictions(split.labels, predictions, meta["task_spec"]["metric"], meta["task_spec"]["class_labels"])
    pd.DataFrame({"prediction": predictions["labels"]}).to_csv(root / "test_predictions.csv", index=False)
    result = {"timestamp": now(), "phase": "final_test", "metric": score.metric_name,
              "score": score.metric_value, "samples": len(split.labels),
              "selected_candidate": meta["selected_candidate"], "source_hash": meta["source_hash"]}
    dump(path, result)
    return result

