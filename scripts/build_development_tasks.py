"""Generate task-diverse development probes; no released-task/test inspection."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import load_breast_cancer, load_wine, load_iris, load_digits, make_classification
from sklearn.model_selection import train_test_split
import yaml


ROOT = Path(__file__).resolve().parents[1]


def write_task(name, X, y, description, modality="tabular", image=False):
    folder = ROOT / "data/development" / name
    folder.mkdir(parents=True, exist_ok=True)
    target = "outcome"
    frame = pd.DataFrame(X).copy()
    frame.columns = frame.columns.astype(str)
    frame[target] = y
    first, test = train_test_split(np.arange(len(frame)), test_size=.2, stratify=y, random_state=91)
    train, val = train_test_split(first, test_size=.25, stratify=np.asarray(y)[first], random_state=92)
    config = {"description": description, "modality": modality, "target": target,
              "metric": {"name": "accuracy", "direction": "maximize"}, "splits": {}}
    if image:
        config.update({"image_column": "image", "image_root": ".", "image_size": [8, 8]})
    for split, indices in [("train", train), ("validation", val), ("test", test)]:
        frame.iloc[indices].to_csv(folder / f"{split}.csv", index=False)
        config["splits"][split] = {"table": f"{split}.csv"}
    (folder / "task.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return {"task": name, "n": len(frame), "classes": len(np.unique(y)), "modality": modality,
            "manifest": str((folder / "task.yaml").relative_to(ROOT))}


def main():
    entries = []
    for name, loader in [("numeric_binary", load_breast_cancer), ("small_multiclass", load_wine), ("tiny_multiclass", load_iris)]:
        dataset = loader(as_frame=True)
        # String labels ensure the engine doesn't assume classes are integers 0/1.
        labels = [f"class_{i}" for i in dataset.target]
        entries.append(write_task(name, dataset.data, labels, "Predict the categorical outcome from measured numerical attributes."))
    rng = np.random.default_rng(713)
    x, y = make_classification(n_samples=900, n_features=12, n_informative=7, n_classes=3, random_state=713)
    mixed = pd.DataFrame(x)
    for c in [0, 2, 5, 8]:
        mixed[c] = pd.cut(mixed[c], 5, labels=["low", "lower", "middle", "upper", "high"]).astype(object)
    mixed.iloc[rng.choice(len(mixed), 80, replace=False), 2] = np.nan
    entries.append(write_task("mixed_missing", mixed, y * 3 + 2, "Predict a noncontiguous categorical outcome from mixed numeric and categorical attributes with missing values."))
    vocab = [["battery", "processor", "software", "device"], ["team", "match", "player", "season"], ["recipe", "flavor", "kitchen", "vegetable"]]
    texts, labels = [], []
    for i in range(600):
        label = i % 3
        words = list(rng.choice(vocab[label], 8)) + list(rng.choice(sum(vocab, []), 4))
        rng.shuffle(words)
        texts.append(" ".join(words) + " discussion and practical examples for today")
        labels.append(["technology", "sports", "food"][label])
    entries.append(write_task("synthetic_text", pd.DataFrame({"document": texts}), labels, "Classify a document into technology, sports or food using training examples.", "text"))
    digits = load_digits()
    folder = ROOT / "data/development/digits_image/images"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, pixels in enumerate(digits.images):
        Image.fromarray((pixels * 255 / 16).astype("uint8")).save(folder / f"{i}.png")
        paths.append(f"images/{i}.png")
    entries.append(write_task("digits_image", pd.DataFrame({"image": paths}), digits.target, "Recognize the digit 0 through 9 in a grayscale handwritten image.", "image", True))
    (ROOT / "data/development/index.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
