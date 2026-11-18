"""Load development splits only; test files are never opened here."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from superagent.contracts import DatasetSplit, DevelopmentData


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


def _npy_split(folder: Path, split: str) -> DatasetSplit:
    x = np.load(folder / f"C_{split}.npy", allow_pickle=True)
    y = np.load(folder / f"y_{split}.npy", allow_pickle=True)
    if x.ndim != 2 or len(x) != len(y):
        raise ValueError(f"Invalid feature/label shape for {split}.")
    return DatasetSplit(split, pd.DataFrame(x, columns=_feature_names(folder, x.shape[1])), pd.Series(y, name="label"))


def _csv_split(folder: Path, split: str, target: str) -> DatasetSplit:
    frame = pd.read_csv(folder / f"{split}.csv")
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is missing from {split}.csv.")
    return DatasetSplit(split, frame.drop(columns=[target]), frame[target].reset_index(drop=True))


def load_development_data(task_dir: str | Path, target_column: str = "label_pairwise") -> DevelopmentData:
    """Return train and validation only, each with features and labels."""
    folder = Path(task_dir)
    if (folder / "C_train.npy").exists():
        return DevelopmentData(_npy_split(folder, "train"), _npy_split(folder, "val"))
    if (folder / "train.csv").exists():
        return DevelopmentData(_csv_split(folder, "train", target_column), _csv_split(folder, "val", target_column))
    raise FileNotFoundError(f"Unsupported task data layout: {folder}")
