"""Prediction CSV writer and format checker."""
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from superagent.contracts import OutputSpec


def validate_prediction_file(path: str | Path, expected_rows: int, spec: OutputSpec) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {"valid": False, "row_count": 0, "errors": ["Prediction file does not exist."]}
    try:
        frame = pd.read_csv(path, dtype={spec.prediction_column: str}, keep_default_na=False)
    except Exception as exc:
        return {"valid": False, "row_count": 0, "errors": [f"Could not read CSV: {exc}"]}
    errors = []
    if list(frame.columns) != [spec.prediction_column]:
        errors.append(f"Expected exactly one column named {spec.prediction_column!r}.")
    if len(frame) != expected_rows:
        errors.append(f"Expected {expected_rows} rows, found {len(frame)}.")
    column = frame.get(spec.prediction_column, pd.Series(dtype=object))
    if spec.allowed_labels:
        invalid = sorted({str(v) for v in column.dropna()} - {str(v) for v in spec.allowed_labels})
        if invalid:
            errors.append(f"Labels outside allowed set: {invalid[:10]}.")
    if column.isna().any() or column.eq("").any():
        errors.append("Prediction column contains missing values.")
    return {"valid": not errors, "row_count": int(len(frame)), "errors": errors}


def write_predictions_csv(path: str | Path, predictions: Iterable[Any], spec: OutputSpec) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = list(predictions)
    pd.DataFrame({spec.prediction_column: values}).to_csv(path, index=False)
    return validate_prediction_file(path, len(values), spec)
