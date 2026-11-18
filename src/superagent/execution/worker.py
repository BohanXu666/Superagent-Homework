"""Trusted worker: candidate sees training labels and prediction features only."""
import importlib.util
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from superagent.execution.guard import check_source, install_guard


def main():
    folder = Path(sys.argv[1]).resolve()
    mode = sys.argv[2]
    payload = joblib.load(folder / "input.joblib")
    solution = folder / "solution.py"
    check_source(solution.read_text(encoding="utf-8"))
    install_guard(folder)
    spec = importlib.util.spec_from_file_location("candidate_solution", solution)
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_solution"] = module
    spec.loader.exec_module(module)
    with threadpool_limits(limits=2):
        if mode == "fit":
            model = module.fit(payload["X_train"], payload["y_train"], payload["task_spec"], payload["seed"])
            if not callable(getattr(model, "predict", None)):
                raise TypeError("fit must return a fitted estimator exposing predict")
        else:
            model = joblib.load(folder / "model.joblib")
        labels = np.asarray(model.predict(payload["X_predict"]))
        probabilities = None
        if callable(getattr(model, "predict_proba", None)):
            p = np.asarray(model.predict_proba(payload["X_predict"]), dtype=float)
            source_classes = list(model.classes_)
            classes = payload["task_spec"]["class_labels"]
            probabilities = p[:, [source_classes.index(c) for c in classes]].tolist()
        result = {"labels": labels.tolist(), "probabilities": probabilities}
        # Serialize only after the model successfully predicts.
        if mode == "fit":
            joblib.dump(model, folder / "model.joblib")
        (folder / "predictions.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
