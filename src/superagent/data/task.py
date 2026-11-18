"""Manifest-based intake. Reading the test split requires an explicit final phase."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from superagent.contracts import DatasetSplit, DevelopmentData


@dataclass
class Task:
    config: dict
    base: Path

    @classmethod
    def read(cls, manifest):
        path = Path(manifest).resolve()
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key in ("description", "metric", "splits"):
            if key not in config:
                raise ValueError(f"Task manifest requires {key}")
        metric = config["metric"]
        if isinstance(metric, str):
            config["metric"] = {"name": metric}
        metric = config["metric"]
        metric.setdefault("direction", "minimize" if metric["name"] == "log_loss" else "maximize")
        if metric["direction"] not in {"maximize", "minimize"}:
            raise ValueError("Unknown metric direction")
        return cls(config, path.parent)

    def split(self, name, *, final=False, labels=True):
        if name == "test" and not final:
            raise PermissionError("Test data are unavailable during development")
        spec = self.config["splits"][name]
        if "table" in spec:
            frame = pd.read_csv(self.base / spec["table"])
            target = self.config["target"]
            y = frame.pop(target) if target in frame else None
            if "image_column" in self.config:
                column = self.config["image_column"]
                size = tuple(self.config.get("image_size", [32, 32]))
                image_root = self.base / self.config.get("image_root", ".")
                arrays = []
                for relative in frame[column]:
                    with Image.open(image_root / relative) as im:
                        arrays.append(np.asarray(im.convert("L").resize(size), dtype=float).ravel() / 255)
                frame = pd.DataFrame(np.stack(arrays))
        else:
            x = np.load(self.base / spec["features"], allow_pickle=bool(spec.get("allow_pickle", False)))
            if x.ndim > 2:
                x = x.reshape(len(x), -1)
            frame = pd.DataFrame(x, columns=self.config.get("feature_names"))
            y = np.load(self.base / spec["labels"], allow_pickle=False) if labels and "labels" in spec else None
        frame.columns = frame.columns.astype(str)
        if labels and y is None:
            raise ValueError(f"Missing labels for {name}")
        if y is not None and len(y) != len(frame):
            raise ValueError("Mismatched feature/label lengths")
        return DatasetSplit(name, frame.reset_index(drop=True), pd.Series(y).reset_index(drop=True) if labels else pd.Series(dtype=float))

    def development(self):
        train, val = self.split("train"), self.split("validation")
        if list(train.features.columns) != list(val.features.columns):
            raise ValueError("Train and validation feature schemas differ")
        if train.labels.isna().any() or val.labels.isna().any():
            raise ValueError("Missing development labels")
        if set(val.labels) - set(train.labels):
            raise ValueError("Validation contains a class absent from training")
        return DevelopmentData(train, val)

    def agent_spec(self, train):
        # Dataset identity and filesystem locations are deliberately absent.
        return {"task_description": self.config["description"],
                "problem_type": "classification", "modality": self.config.get("modality", "infer"),
                "class_labels": sorted(train.labels.unique().tolist()),
                "metric": self.config["metric"]}
