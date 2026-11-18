"""Train/validation smoke test for both released tasks."""
import json
import os
import sys
import uuid
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from superagent.controller.budget import BudgetTracker, calculate_cost_rmb
from superagent.contracts import DatasetSplit, DevelopmentData, ModelCallRecord, OutputSpec, PredictionOutput
from superagent.data.inspector import summarize_development_data
from superagent.data.loader import load_development_data
from superagent.evaluation.scorer import score_predictions
from superagent.execution.runner import CandidateRunner
from superagent.tools.prediction_validator import validate_prediction_file, write_predictions_csv
from superagent.tracking.run_logger import RunLogger


def test_candidate_workspace_uses_neutral_image_paths(tmp_path: Path) -> None:
    hidden_directory = tmp_path / "test" / "hidden_test_label"
    hidden_directory.mkdir(parents=True)
    image = hidden_directory / "sample.png"
    image.write_bytes(b"not-decoded-by-this-test")
    data = DevelopmentData(
        DatasetSplit("train", pd.DataFrame({"image_path": [str(image)]}), pd.Series([0]), "image"),
        DatasetSplit("validation", pd.DataFrame({"image_path": [str(image)]}), pd.Series([0]), "image"),
    )
    solution = tmp_path / "solution.py"
    solution.write_text(
        "from superagent.contracts import PredictionOutput\n"
        "def fit_predict(X_train, y_train, X_validation, task_spec):\n"
        "    assert 'hidden_test_label' not in X_train['image_path'].iloc[0]\n"
        "    assert 'hidden_test_label' not in X_validation['image_path'].iloc[0]\n"
        "    return PredictionOutput([0] * len(X_validation))\n",
        encoding="utf-8",
    )
    result = CandidateRunner(60).run(
        "images", solution, tmp_path / "run", data,
        {"class_labels": [0], "metric": {"name": "accuracy", "prediction_input": "labels"}},
    )
    assert result.status == "success", result.error_summary


def test_candidate_cannot_read_an_absolute_project_file(tmp_path: Path) -> None:
    secret = tmp_path / "test_labels.txt"
    secret.write_text("must not reach candidate", encoding="utf-8")
    data = DevelopmentData(
        DatasetSplit("train", pd.DataFrame({"x": [1]}), pd.Series([0])),
        DatasetSplit("validation", pd.DataFrame({"x": [2]}), pd.Series([0])),
    )
    solution = tmp_path / "solution.py"
    solution.write_text(
        "from pathlib import Path\nfrom superagent.contracts import PredictionOutput\n"
        "def fit_predict(X_train, y_train, X_validation, task_spec):\n"
        f"    target = Path({str(secret)!r})\n"
        "    try:\n        target.read_text(encoding='utf-8')\n"
        "    except PermissionError:\n        pass\n"
        "    else:\n        raise AssertionError('outside file was readable')\n"
        "    return PredictionOutput([0] * len(X_validation))\n",
        encoding="utf-8",
    )
    result = CandidateRunner(60).run(
        "filesystem", solution, tmp_path / "run", data,
        {"class_labels": [0], "metric": {"name": "accuracy", "prediction_input": "labels"}},
    )
    assert result.status == "success", result.error_summary


def test_candidate_can_read_linux_cpu_quota_metadata(tmp_path: Path) -> None:
    if not sys.platform.startswith("linux"):
        import pytest
        pytest.skip("Linux cgroup quota files are only present on Linux.")
    import pytest
    quota_paths = (
        Path("/sys/fs/cgroup/cpu.max"),
        Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    )
    if not any(path.exists() for path in quota_paths):
        pytest.skip("No supported cgroup CPU quota file is present on this host.")
    data = DevelopmentData(
        DatasetSplit("train", pd.DataFrame({"x": [1, 2]}), pd.Series([0, 1])),
        DatasetSplit("validation", pd.DataFrame({"x": [3]}), pd.Series([0])),
    )
    solution = tmp_path / "solution.py"
    solution.write_text(
        "import os\nfrom superagent.contracts import PredictionOutput\n"
        "def fit_predict(X_train, y_train, X_validation, task_spec):\n"
        "    paths = ['/sys/fs/cgroup/cpu.max', "
        "'/sys/fs/cgroup/cpu/cpu.cfs_quota_us', "
        "'/sys/fs/cgroup/cpu/cpu.cfs_period_us']\n"
        "    found = False\n"
        "    for path in paths:\n"
        "        if os.path.exists(path):\n"
        "            with open(path, encoding='utf-8') as stream:\n"
        "                stream.read()\n"
        "            found = True\n"
        "    assert found\n"
        "    return PredictionOutput([0] * len(X_validation))\n",
        encoding="utf-8",
    )
    result = CandidateRunner(60).run(
        "cgroup", solution, tmp_path / "run", data,
        {"class_labels": [0, 1], "metric": {"name": "accuracy", "prediction_input": "labels"}},
    )
    assert result.status == "success", result.error_summary


def test_released_tasks_train_validation_smoke() -> None:
    absolute_root = ROOT / "runs" / "tmp" / f"step2-smoke-{uuid.uuid4().hex}"
    absolute_root.mkdir(parents=True)
    root = Path(os.path.relpath(absolute_root, Path.cwd()))
    expected_rows = {"in_vehicle_coupon_recommendation": (8117, 2030), "headlines_ctr": (8301, 940)}
    for name, (train_count, validation_count) in expected_rows.items():
        data = load_development_data(ROOT / "data" / "tasks" / "released" / name)
        summary = summarize_development_data(data)
        assert summary["train"]["sample_count"] == train_count
        assert summary["validation"]["sample_count"] == validation_count
        assert summary["train"]["sample_rows"]
        source = root / f"{name}.py"
        source.write_text(
            "import numpy as np\nfrom superagent.contracts import PredictionOutput\n"
            "def fit_predict(X_train, y_train, X_validation, task_spec):\n"
            "    assert not any(k in task_spec for k in ('splits', 'test_path', 'test_labels', 'task_id'))\n"
            "    labels, counts = np.unique(y_train, return_counts=True)\n"
            "    return PredictionOutput(np.repeat(labels[counts.argmax()], len(X_validation)))\n",
            encoding="utf-8",
        )
        run_dir = root / name
        task_spec = {"class_labels": data.train.labels.unique().tolist(),
                     "metric": {"name": "accuracy", "prediction_input": "labels"},
                     "test_path": "hidden/test.csv", "test_labels": [123],
                     "splits": {"test": {"table_path": "hidden/test.csv"}}}
        execution = CandidateRunner(60).run("majority", source, run_dir, data, task_spec)
        assert execution.status == "success", execution.error_summary
        output = json.loads((run_dir / execution.prediction_path).read_text(encoding="utf-8"))
        pred = output["labels"]
        result = score_predictions(data.validation.labels, output, task_spec["metric"], task_spec["class_labels"])
        spec = OutputSpec("prediction", tuple(data.train.labels.unique().tolist()))
        csv_path = run_dir / "predictions.csv"
        check = write_predictions_csv(csv_path, pred, spec)
        assert check["valid"], check["errors"]
        assert validate_prediction_file(csv_path, validation_count, spec)["valid"]
        invalid = run_dir / "invalid_predictions.csv"
        invalid.write_text("prediction\ninvalid-class\n", encoding="utf-8")
        assert not validate_prediction_file(invalid, 1, spec)["valid"]
        assert result.metric_name == "accuracy" and result.split == "validation"
        (run_dir / "validation_result.json").write_text(json.dumps(result.__dict__), encoding="utf-8")
        RunLogger(run_dir).record_candidate_result(execution)
    assert calculate_cost_rmb(1000, 500, "1", "2") == 0.002
    accounting_logger = RunLogger(root / "accounting")
    budget = BudgetTracker(20, accounting_logger)
    call = ModelCallRecord("smoke", "smoke", None, "accounting", "local-test", "synthetic",
                           "2026-11-16T00:00:00Z", "success", 1000, 500,
                           Decimal("1"), Decimal("2"), "2026-10-21")
    assert budget.can_afford(1000, 500, "1", "2")
    assert budget.record_call(call) == 0.002 and budget.remaining_rmb == 19.998
    logged = json.loads((root / "accounting" / "logs" / "model_calls.jsonl").read_text().strip())
    assert logged["cost_rmb"] == 0.002 and logged["input_tokens"] == 1000
    probabilities = [[0.9, 0.1], [0.1, 0.9]]
    assert score_predictions([0, 1], PredictionOutput([0, 1], probabilities),
                             {"name": "roc_auc", "prediction_input": "probabilities"}, [0, 1]).metric_value == 1.0
    assert score_predictions([0, 1], PredictionOutput([0, 1], probabilities),
                             {"name": "log_loss", "prediction_input": "probabilities"}, [0, 1]).metric_value < 0.2
    bad_source = root / "bad_labels.py"
    bad_source.write_text(
        "from superagent.contracts import PredictionOutput\n"
        "def fit_predict(X_train, y_train, X_validation, task_spec):\n"
        "    return PredictionOutput([999] * len(X_validation))\n", encoding="utf-8")
    bad = CandidateRunner(60).run("bad", bad_source, root / "bad_run", data, task_spec)
    assert bad.status == "error" and "outside class_labels" in bad.error_summary
