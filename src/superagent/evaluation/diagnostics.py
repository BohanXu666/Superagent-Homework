"""Small, task-agnostic development feedback. Never called on test data during search."""
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


def diagnose(X, truth, predictions, classes):
    y = np.asarray(truth)
    p = np.asarray(predictions["labels"])
    wrong = y != p
    result = {"error_count": int(wrong.sum()), "sample_count": len(y),
              "confusion_matrix": confusion_matrix(y, p, labels=classes).tolist(),
              "per_class": classification_report(y, p, labels=classes, output_dict=True, zero_division=0),
              "slices": {}}
    missing = X.isna().any(axis=1).to_numpy()
    for name, mask in [("has_missing", missing), ("no_missing", ~missing)]:
        if mask.sum():
            result["slices"][name] = {"n": int(mask.sum()), "error_rate": float(wrong[mask].mean())}
    text_columns = [c for c in X.select_dtypes(include=["object", "string"]) if X[c].fillna("").astype(str).str.len().mean() > 30]
    if text_columns:
        lengths = sum(X[c].fillna("").astype(str).str.len() for c in text_columns).to_numpy()
        median = np.median(lengths)
        for name, mask in [("short_text", lengths <= median), ("long_text", lengths > median)]:
            if mask.sum():
                result["slices"][name] = {"n": int(mask.sum()), "error_rate": float(wrong[mask].mean())}
    # Examples are saved for human development audit, not used as code-generation targets.
    result["examples"] = [{"row": int(i), "truth": y[i].item() if hasattr(y[i], "item") else y[i],
                           "prediction": p[i].item() if hasattr(p[i], "item") else p[i],
                           "features": {str(k): str(v)[:160] for k, v in X.iloc[i].items()}}
                          for i in np.flatnonzero(wrong)[:6]]
    return result
