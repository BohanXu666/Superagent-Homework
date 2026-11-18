"""Deterministic development-data summaries."""
from collections import Counter
from typing import Any

import pandas as pd

from superagent.contracts import DatasetSplit, DevelopmentData


def _plain(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, str):
        return value[:200]
    return value if isinstance(value, (int, float, bool)) or value is None else str(value)


def summarize_split(split: DatasetSplit) -> dict[str, Any]:
    x = split.features
    summary: dict[str, Any] = {
        "split": split.name,
        "sample_count": int(len(x)),
        "feature_count": int(x.shape[1]),
        "feature_columns": [str(c) for c in x.columns],
        "feature_types": {str(c): str(t) for c, t in x.dtypes.items()},
        "missing_values": {str(c): int(n) for c, n in x.isna().sum().items()},
        "label_distribution": dict(sorted(Counter(str(v) for v in split.labels).items())),
        "category_cardinality": {
            str(c): int(x[c].nunique(dropna=True))
            for c in x.select_dtypes(include=["object", "string", "category"]).columns
        },
    }
    text = {}
    for column in x.select_dtypes(include=["object", "string"]).columns:
        values = x[column].dropna()
        if len(values) and all(isinstance(v, str) for v in values.head(100)):
            lengths = values.astype(str).str.len()
            text[str(column)] = {"non_missing_count": int(len(values)), "mean_chars": round(float(lengths.mean()), 2), "max_chars": int(lengths.max())}
    summary["text_length"] = text
    if split.name == "train":
        summary["sample_rows"] = [
            {str(column): _plain(value) for column, value in row.items()}
            for row in x.head(3).to_dict(orient="records")
        ]
    return summary


def summarize_development_data(data: DevelopmentData) -> dict[str, Any]:
    return {"train": summarize_split(data.train), "validation": summarize_split(data.validation)}
