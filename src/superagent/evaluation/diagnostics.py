"""Validation-only classification diagnostics and parent comparisons."""
import numpy as np
from sklearn.metrics import confusion_matrix, recall_score


def validation_diagnostics(truth, predictions, class_labels, parent_predictions=None):
    truth = np.asarray(truth).astype(str)
    predictions = np.asarray(predictions).astype(str)
    classes = [str(value) for value in class_labels]
    correct = truth == predictions
    result = {
        "split": "validation", "class_labels": classes,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=classes).tolist(),
        "recall_per_class": recall_score(truth, predictions, labels=classes, average=None, zero_division=0).tolist(),
        "prediction_counts": {label: int(np.sum(predictions == label)) for label in classes},
        "correct_count": int(correct.sum()), "sample_count": len(truth),
    }
    if parent_predictions is not None:
        parent = np.asarray(parent_predictions).astype(str)
        if parent.shape == truth.shape:
            parent_correct = parent == truth
            result["parent_comparison"] = {
                "fixed_count": int((correct & ~parent_correct).sum()),
                "regressed_count": int((~correct & parent_correct).sum()),
                "prediction_disagreement_count": int((predictions != parent).sum()),
            }
    return result
