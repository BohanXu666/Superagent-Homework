"""Deterministic summaries of development data; image pixels and local paths stay private."""
from collections import Counter
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from superagent.contracts import DatasetSplit, DevelopmentData
from superagent.data.loader import IMAGE_SUFFIXES


_IMAGE_COLUMN_RE = re.compile(r"(image|img|photo|picture|file_path|filepath)", re.I)


def _plain(value: Any) -> Any:
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return str(value)[:200]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, str):
        return value[:200]
    return value if isinstance(value, (int, float, bool)) or value is None else str(value)


def _image_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for column in frame.columns:
        values = frame[column].dropna()
        if _IMAGE_COLUMN_RE.search(str(column)) or any(
            "://" not in str(value)
            and Path(str(value).replace("\\", "/")).suffix.lower() in IMAGE_SUFFIXES
            for value in values
        ):
            columns.append(str(column))
    return columns


def _image_summary(split: DatasetSplit) -> dict[str, Any]:
    features = split.features
    if isinstance(features, np.ndarray):
        return {
            "storage": "numpy_array",
            "sample_count": int(len(features)),
            "image_shape": [int(size) for size in features.shape[1:]],
            "dtype": str(features.dtype),
        }
    if not isinstance(features, pd.DataFrame):
        return {"storage": type(features).__name__, "sample_count": int(len(features))}
    columns = _image_columns(features)
    paths = []
    for column in columns:
        paths.extend(str(value) for value in features[column].dropna().tolist())
    formats = Counter(Path(path).suffix.lower().lstrip(".") or "unknown" for path in paths)
    sizes, modes, decode_failures = Counter(), Counter(), 0
    for path in paths[:20]:
        try:
            with Image.open(path) as image:
                sizes[f"{image.width}x{image.height}"] += 1
                modes[image.mode] += 1
        except (OSError, ValueError):
            decode_failures += 1
    return {
        "storage": "image_paths",
        "path_columns": columns,
        "image_count": len(paths),
        "format_counts": dict(sorted(formats.items())),
        "sampled_dimensions": dict(sorted(sizes.items())),
        "sampled_modes": dict(sorted(modes.items())),
        "sampled_decode_failures": decode_failures,
    }


def summarize_split(split: DatasetSplit) -> dict[str, Any]:
    x = split.features
    summary: dict[str, Any] = {
        "split": split.name,
        "modality": split.modality,
        "sample_count": int(len(x)),
        "label_distribution": dict(sorted(Counter(str(v) for v in split.labels).items())),
    }
    if isinstance(x, pd.DataFrame):
        image_columns = set(_image_columns(x))
        summary.update({
            "feature_count": int(x.shape[1]),
            "feature_columns": [str(c) for c in x.columns],
            "feature_types": {str(c): str(t) for c, t in x.dtypes.items()},
            "missing_values": {str(c): int(n) for c, n in x.isna().sum().items()},
            "category_cardinality": {
                str(c): int(x[c].nunique(dropna=True))
                for c in x.select_dtypes(include=["object", "string", "category"]).columns
                if str(c) not in image_columns
            },
        })
        text = {}
        for column in x.select_dtypes(include=["object", "string"]).columns:
            if str(column) in image_columns:
                continue
            values = x[column].dropna()
            if len(values) and all(isinstance(v, str) for v in values.head(100)):
                lengths = values.astype(str).str.len()
                text[str(column)] = {"non_missing_count": int(len(values)),
                                     "mean_chars": round(float(lengths.mean()), 2),
                                     "max_chars": int(lengths.max())}
        summary["text_length"] = text
        if split.name == "train":
            summary["sample_rows"] = [
                {str(column): ("<image file>" if str(column) in image_columns and not pd.isna(value)
                               else _plain(value))
                 for column, value in row.items()}
                for row in x.head(3).to_dict(orient="records")
            ]
    else:
        shape = getattr(x, "shape", ())
        summary.update({
            "feature_count": 1,
            "feature_columns": ["image"],
            "feature_types": {"image": str(getattr(x, "dtype", type(x).__name__))},
            "missing_values": {"image": 0},
            "category_cardinality": {},
            "text_length": {},
        })
        if shape:
            summary["feature_shape"] = [int(size) for size in shape]
    if split.modality in {"image", "mixed"}:
        summary["image"] = _image_summary(split)
    return summary


def summarize_development_data(data: DevelopmentData) -> dict[str, Any]:
    return {"train": summarize_split(data.train), "validation": summarize_split(data.validation)}
