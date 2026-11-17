"""Load common classification task layouts without opening the test split."""
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from superagent.contracts import DatasetSplit, DevelopmentData, FinalData


IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
TABLE_SUFFIXES = (".csv", ".tsv", ".jsonl", ".ndjson", ".json")
IMAGE_COLUMN_RE = re.compile(r"(image|img|photo|picture|file_path|filepath)", re.I)
TARGET_NAMES = ("label", "target", "target_label", "class_label", "class", "y")
SPLIT_NAMES = {"train": ("train",), "val": ("val", "validation"), "test": ("test",)}


def _feature_names(folder: Path, count: int) -> list[str]:
    for filename in ("README.md", "Readme.md"):
        path = folder / filename
        if path.exists():
            match = re.search(r"columns.*?are(.*?)\.", path.read_text(encoding="utf-8"), re.I | re.S)
            if match:
                names = re.findall(r"(?<=\x60)[^\x60]+(?=\x60)", match.group(1))
                if len(names) == count:
                    return names
    return [f"feature_{i}" for i in range(count)]


def _npy_paths(folder: Path, split: str) -> tuple[Path, Path] | None:
    variants = SPLIT_NAMES.get(split, (split,))
    for variant in variants:
        for feature_prefix in ("C", "X", "features"):
            features = folder / f"{feature_prefix}_{variant}.npy"
            for label_prefix in ("y", "labels"):
                labels = folder / f"{label_prefix}_{variant}.npy"
                if features.is_file() and labels.is_file():
                    return features, labels
    return None


def _npy_feature_path(folder: Path, split: str) -> Path | None:
    for variant in SPLIT_NAMES.get(split, (split,)):
        for feature_prefix in ("C", "X", "features"):
            path = folder / f"{feature_prefix}_{variant}.npy"
            if path.is_file():
                return path
    return None


def _npy_label_path(folder: Path, split: str) -> Path | None:
    for variant in SPLIT_NAMES.get(split, (split,)):
        for label_prefix in ("y", "labels"):
            path = folder / f"{label_prefix}_{variant}.npy"
            if path.is_file():
                return path
    return None


def _features_from_npy(folder: Path, path: Path) -> tuple[Any, str]:
    x = np.load(path, allow_pickle=True)
    if x.ndim == 2:
        return pd.DataFrame(x, columns=_feature_names(folder, x.shape[1])), "tabular"
    if x.ndim >= 3:
        return x, "image"
    if x.ndim == 1:
        first = x[0] if len(x) else None
        if isinstance(first, (np.ndarray, list, tuple)) and np.asarray(first).ndim >= 2:
            return x, "image"
        return pd.DataFrame(x.reshape(-1, 1), columns=_feature_names(folder, 1)), "tabular"
    raise ValueError(f"Unsupported NumPy feature shape: {x.shape}.")


def _npy_split(folder: Path, split: str, paths: tuple[Path, Path]) -> DatasetSplit:
    feature_path, label_path = paths
    y = np.asarray(np.load(label_path, allow_pickle=True)).reshape(-1)
    features, modality = _features_from_npy(folder, feature_path)
    if len(features) != len(y):
        raise ValueError(f"Invalid feature/label row count for {split}.")
    return DatasetSplit(split, features, pd.Series(y, name="label"), modality)


def _table_path(folder: Path, split: str) -> Path | None:
    for name in SPLIT_NAMES.get(split, (split,)):
        for suffix in TABLE_SUFFIXES:
            candidate = folder / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported table format: {path.suffix}")


def _resolve_target_column(frame: pd.DataFrame, target: str | None) -> str:
    if target is not None:
        if target not in frame.columns:
            raise ValueError(f"Target column {target!r} is missing from the training table.")
        return target
    by_lower = {str(column).lower(): str(column) for column in frame.columns}
    for name in TARGET_NAMES:
        if name in by_lower:
            return by_lower[name]
    suffix_matches = [column for column in frame.columns
                      if re.search(r"(^|_)(label|target|class|outcome)(_|$)", str(column), re.I)]
    if len(suffix_matches) == 1:
        return str(suffix_matches[0])
    raise ValueError("Could not infer the target column; pass --target-column.")


def _is_missing(value: Any) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    missing = pd.isna(value)
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _image_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for column in frame.columns:
        values = frame[column].dropna()
        named_as_image = bool(IMAGE_COLUMN_RE.search(str(column)))
        has_image_suffix = any(
            "://" not in str(value)
            and Path(str(value).replace("\\", "/")).suffix.lower() in IMAGE_SUFFIXES
            for value in values
        )
        if named_as_image or has_image_suffix:
            columns.append(str(column))
    return columns


def _resolve_image_paths(frame: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, list[str]]:
    result = frame.copy()
    image_columns = _image_columns(result)
    for column in image_columns:
        resolved = []
        missing = []
        for value in result[column].tolist():
            if _is_missing(value):
                resolved.append(None)
                continue
            raw_path = Path(str(value))
            path = raw_path if raw_path.is_absolute() else folder / raw_path
            path = path.resolve()
            if not path.is_file():
                missing.append(str(value))
            resolved.append(str(path))
        if missing:
            raise FileNotFoundError(
                f"Image files referenced by {column!r} are missing: {missing[:3]}."
            )
        result[column] = resolved
    return result, image_columns


def _csv_split(folder: Path, split: str, path: Path, target: str | None) -> DatasetSplit:
    frame = _read_table(path)
    target_name = _resolve_target_column(frame, target)
    labels = frame[target_name].reset_index(drop=True)
    features, image_columns = _resolve_image_paths(frame.drop(columns=[target_name]), folder)
    if image_columns:
        modality = "mixed" if len(image_columns) < len(features.columns) else "image"
    else:
        modality = "tabular"
    return DatasetSplit(split, features, labels, modality)


def _image_folder_split(folder: Path, split: str, split_dir: Path) -> DatasetSplit:
    rows = []
    labels = []
    for class_dir in sorted((path for path in split_dir.iterdir() if path.is_dir()), key=lambda p: p.name):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                rows.append(str(path.resolve()))
                labels.append(class_dir.name)
    if not rows:
        raise ValueError(f"No supported images found under {split_dir}.")
    return DatasetSplit(
        split,
        pd.DataFrame({"image_path": rows}),
        pd.Series(labels, name="label"),
        "image",
    )


def _image_split_dirs(folder: Path) -> tuple[Path, Path] | None:
    train_dir = folder / "train"
    validation_dir = next((folder / name for name in SPLIT_NAMES["val"] if (folder / name).is_dir()), None)
    if train_dir.is_dir() and validation_dir is not None:
        has_classes = any(path.is_dir() for path in train_dir.iterdir())
        if has_classes:
            return train_dir, validation_dir
    return None


def _test_image_features(test_dir: Path) -> tuple[pd.DataFrame, pd.Series | None]:
    class_dirs = [path for path in test_dir.iterdir() if path.is_dir()]
    if class_dirs:
        split = _image_folder_split(test_dir.parent, "test", test_dir)
        return split.features, split.labels
    paths = [str(path.resolve()) for path in sorted(test_dir.rglob("*"))
             if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    if not paths:
        raise ValueError(f"No supported images found under {test_dir}.")
    return pd.DataFrame({"image_path": paths}), None


def _combine_features(first: Any, second: Any) -> Any:
    if isinstance(first, pd.DataFrame) and isinstance(second, pd.DataFrame):
        return pd.concat([first, second], axis=0, ignore_index=True)
    if isinstance(first, np.ndarray) and isinstance(second, np.ndarray):
        return np.concatenate([first, second], axis=0)
    raise TypeError("Train and validation features use incompatible storage types.")


def load_final_data(task_dir: str | Path, target_column: str | None = None) -> FinalData:
    """Load final training data and test features after a candidate has been selected."""
    folder = Path(task_dir)
    development = load_development_data(folder, target_column)
    train_features = _combine_features(development.train.features, development.validation.features)
    train_labels = pd.concat([development.train.labels, development.validation.labels], ignore_index=True)
    test_feature_path = _npy_feature_path(folder, "test")
    if test_feature_path:
        test_features, _ = _features_from_npy(folder, test_feature_path)
        test_label_path = _npy_label_path(folder, "test")
        test_labels = (
            pd.Series(np.asarray(np.load(test_label_path, allow_pickle=True)).reshape(-1), name="label")
            if test_label_path else None
        )
    else:
        test_table = _table_path(folder, "test")
        if test_table:
            frame = _read_table(test_table)
            train_table = _table_path(folder, "train")
            if train_table is None:
                raise FileNotFoundError("Training table is required to identify the target column.")
            target = _resolve_target_column(_read_table(train_table), target_column)
            test_labels = frame[target].reset_index(drop=True) if target in frame.columns else None
            test_features, _ = _resolve_image_paths(
                frame.drop(columns=[target], errors="ignore"), folder
            )
        else:
            test_dir = folder / "test"
            if not test_dir.is_dir():
                raise FileNotFoundError(f"Could not find test features under {folder}.")
            test_features, test_labels = _test_image_features(test_dir)
    if test_labels is not None and len(test_labels) != len(test_features):
        raise ValueError("Test feature/label row count does not match.")
    return FinalData(train_features, train_labels, test_features, test_labels)


def load_development_data(task_dir: str | Path, target_column: str | None = None) -> DevelopmentData:
    """Return train and validation only; never open test files."""
    folder = Path(task_dir)
    train_npy, val_npy = _npy_paths(folder, "train"), _npy_paths(folder, "val")
    if train_npy and val_npy:
        return DevelopmentData(_npy_split(folder, "train", train_npy),
                               _npy_split(folder, "validation", val_npy))
    image_dirs = _image_split_dirs(folder)
    if image_dirs:
        return DevelopmentData(
            _image_folder_split(folder, "train", image_dirs[0]),
            _image_folder_split(folder, "validation", image_dirs[1]),
        )
    train_table, val_table = _table_path(folder, "train"), _table_path(folder, "val")
    if train_table and val_table:
        return DevelopmentData(
            _csv_split(folder, "train", train_table, target_column),
            _csv_split(folder, "validation", val_table, target_column),
        )
    raise FileNotFoundError(
        f"Unsupported task data layout: {folder}. Expected paired train/validation tables, "
        "paired NumPy feature/label files, or train/class and val/class image folders."
    )
