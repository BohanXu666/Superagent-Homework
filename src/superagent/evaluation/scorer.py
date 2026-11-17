"""Deterministic classification metrics for validation results."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from superagent.contracts import PredictionOutput, ValidationResult


_PROBABILITY_METRICS = {"roc_auc", "log_loss"}


def score_predictions(y_true, output, metric_spec, class_labels, split: str = "validation") -> ValidationResult:
    if split not in {"validation", "test"}:
        raise ValueError("Scoring is restricted to validation or final test evaluation.")
    if isinstance(metric_spec, str):
        metric_spec = {"name": metric_spec}
    name = metric_spec["name"].lower().replace("-", "_")
    params = dict(metric_spec.get("parameters", {}))
    prediction_type = metric_spec.get(
        "prediction_input",
        "probabilities" if name in _PROBABILITY_METRICS else "labels",
    )
    if isinstance(output, dict):
        output = PredictionOutput(output.get("labels"), output.get("probabilities"))
    elif not isinstance(output, PredictionOutput):
        output = PredictionOutput(output)
    truth = np.asarray(y_true)
    labels = np.asarray(output.labels)
    classes = list(class_labels)
    if truth.ndim != 1 or labels.ndim != 1 or not len(truth) or len(truth) != len(labels):
        raise ValueError("Validation labels and predictions must be one-dimensional, non-empty, and equal length.")
    if not classes or {str(v) for v in labels} - {str(v) for v in classes}:
        raise ValueError("Predictions contain labels outside task_spec.class_labels.")
    scores = None
    if output.probabilities is not None:
        scores = np.asarray(output.probabilities, dtype=float)
        if scores.shape != (len(truth), len(classes)):
            raise ValueError("Probability matrix must have shape (samples, classes).")
    if prediction_type == "probabilities" and scores is None:
        raise ValueError(f"Metric {name!r} requires probabilities.")
    if name == "accuracy":
        value = accuracy_score(truth, labels)
    elif name == "balanced_accuracy":
        value = balanced_accuracy_score(truth, labels)
    elif name in {"f1", "precision", "recall"}:
        average = params.pop("average", "binary" if len(classes) == 2 else "macro")
        if average == "binary":
            params.setdefault("pos_label", classes[1])
        function = {"f1": f1_score, "precision": precision_score, "recall": recall_score}[name]
        value = function(truth, labels, average=average, **params)
    elif name == "roc_auc":
        if len(classes) == 2:
            positive = params.pop("positive_label", classes[1])
            class_index = next(i for i, label in enumerate(classes) if str(label) == str(positive))
            value = roc_auc_score(truth == positive, scores[:, class_index], **params)
        else:
            params.setdefault("multi_class", "ovr")
            params.setdefault("average", "macro")
            value = roc_auc_score(truth, scores, labels=classes, **params)
    elif name == "log_loss":
        value = log_loss(truth, scores, labels=classes, **params)
    else:
        raise ValueError(f"Unsupported classification metric: {name}")
    return ValidationResult(split, name, float(value), prediction_type, "success", int(len(truth)))
