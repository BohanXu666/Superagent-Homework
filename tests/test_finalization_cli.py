"""Finalize saved selections and model resources without repeating search."""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from superagent import cli


def prepare_selection(tmp_path, resource_format="string"):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "README.md").write_text("Predict the class from the input features.", encoding="utf-8")
    (task_dir / "train.csv").write_text("feature,label\n1,0\n2,1\n3,0\n", encoding="utf-8")
    (task_dir / "val.csv").write_text("feature,label\n4,0\n5,1\n", encoding="utf-8")
    (task_dir / "test.csv").write_text("feature,label\n6,0\n7,1\n8,0\n", encoding="utf-8")
    run_dir = tmp_path / "saved_run"
    (run_dir / "candidates" / "selected").mkdir(parents=True)
    resource = run_dir / "resources" / "models" / "encoder"
    resource.mkdir(parents=True)
    (resource / "config.json").write_text('{"fixture": true}', encoding="utf-8")
    code = (
        "from pathlib import Path\n"
        "from superagent.contracts import PredictionOutput\n"
        "def fit_predict(train_features, train_labels, predict_features, task_spec):\n"
        "    assert len(train_features) == 5\n"
        "    assert len(predict_features) == 3\n"
        "    assert 'label' not in predict_features.columns\n"
        "    assert (Path(task_spec['resources']['encoder']) / 'config.json').is_file()\n"
        "    return PredictionOutput([0] * len(predict_features))\n"
    )
    solution = "candidates/selected/solution.py"
    (run_dir / solution).write_text(code, encoding="utf-8")
    value = "resources/models/encoder"
    summary = {"run_id": run_dir.name, "status": "search_complete", "stop_reason": "time_reserve_reached",
               "selected_candidate_id": "selected", "selected_solution_path": solution,
               "selected_validation_metric": .8, "spent_rmb": .3,
               "selected_resources": {"encoder": {"path": value} if resource_format == "object" else value}}
    manifest = {"task_id": "fixture", "task_description": "Predict the class from the input features.",
                "problem_type": "classification", "modality": "tabular", "class_labels": [0, 1],
                "metric": {"name": "accuracy", "direction": "maximize", "prediction_input": "labels"},
                "splits": cli._task_splits(task_dir, "label")}
    settings = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    settings.update(max_runtime_seconds=86400, _run_started_at_unix=1)
    (run_dir / "run_config.json").write_text(json.dumps(settings), encoding="utf-8")
    (run_dir / "search_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "task_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "data_summary.json").write_text('{"saved": true}', encoding="utf-8")
    (run_dir / "logs").mkdir()
    for name in ("candidate_results.jsonl", "model_calls.jsonl", "decisions.jsonl"):
        (run_dir / "logs" / name).write_text('{"saved": true}\n', encoding="utf-8")
    return task_dir, run_dir, manifest, summary


def forbid_model_and_search(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Final-only execution must not call models or repeat search.")
    for name in ("AIGCClient", "MockLLMClient", "run_search_loop", "run_single_round"):
        monkeypatch.setattr(cli, name, forbidden)


@pytest.mark.parametrize("resource_format", ["string", "object"])
def test_final_only_uses_saved_resources_without_model_or_search(tmp_path, monkeypatch, resource_format):
    task_dir, run_dir, _, summary = prepare_selection(tmp_path, resource_format)
    originals = {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
    forbid_model_and_search(monkeypatch)
    monkeypatch.delenv("AIGC_API_KEY", raising=False)
    args = ["finalize", "--task-dir", str(task_dir), "--run-directory", str(run_dir)]
    assert cli.main(args) == 0
    final = json.loads((run_dir / "final/final_evaluation.json").read_text(encoding="utf-8"))
    assert final["status"] == "success" and final["prediction_check"]["row_count"] == 3
    assert final["test_evaluation"]["metric_value"] == pytest.approx(2 / 3)
    assert all(path.read_bytes() == contents for path, contents in originals.items())
    marker = json.loads((run_dir / "final/finalization.json").read_text(encoding="utf-8"))
    assert marker["mode"] == "finalize_only" and marker["selected_candidate_id"] == summary["selected_candidate_id"]
    assert marker["timeout_seconds"] == 1800
    completed = {p: p.read_bytes() for p in (run_dir / "final").rglob("*") if p.is_file()}
    monkeypatch.setattr(cli, "load_final_data", lambda *a, **k: pytest.fail("Completed predictions must be reused."))
    assert cli.main(args) == 0
    assert all(path.read_bytes() == contents for path, contents in completed.items())


def test_regular_search_finalizes_string_resources(tmp_path, monkeypatch):
    task_dir, run_dir, manifest, summary = prepare_selection(tmp_path)
    destination = tmp_path / "new_search"
    def saved_search(task, data, client, root, *args, **kwargs):
        import shutil
        shutil.copytree(run_dir, root)
        return summary
    monkeypatch.setattr(cli, "run_search_loop", saved_search)
    assert cli.main(["search", "--client", "mock", "--task-dir", str(task_dir), "--run-directory", str(destination)]) == 0
    assert (destination / "final/predictions.csv").is_file()


def test_final_only_marks_test_access_before_loading(tmp_path, monkeypatch):
    task_dir, run_dir, manifest, _ = prepare_selection(tmp_path)
    forbid_model_and_search(monkeypatch)
    def interrupted(*args, **kwargs):
        assert (run_dir / "final/finalization.json").is_file()
        raise RuntimeError("interrupted while reading final data")
    monkeypatch.setattr(cli, "load_final_data", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        cli.main(["finalize", "--task-dir", str(task_dir), "--run-directory", str(run_dir)])
    with pytest.raises(ValueError, match="finalization has begun"):
        cli._validate_resume(run_dir, None)


@pytest.mark.parametrize("problem", ["code", "resource", "task"])
def test_missing_inputs_fail_before_test_access(tmp_path, monkeypatch, problem):
    task_dir, run_dir, manifest, summary = prepare_selection(tmp_path)
    if problem == "code":
        summary["selected_solution_path"] = "candidates/missing/solution.py"
    elif problem == "resource":
        summary["selected_resources"]["encoder"] = "resources/models/missing"
    else:
        manifest["splits"]["train"]["table_path"] = "other_task/train.csv"
        (run_dir / "task_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "search_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(cli, "load_final_data", lambda *a, **k: pytest.fail("Do not load test data for invalid recovery inputs."))
    with pytest.raises(SystemExit) as error:
        cli.main(["finalize", "--task-dir", str(task_dir), "--run-directory", str(run_dir)])
    assert error.value.code == 2
    assert not (run_dir / "final").exists()


def test_final_only_rejects_candidate_change_after_test_access(tmp_path, monkeypatch):
    task_dir, run_dir, _, summary = prepare_selection(tmp_path)
    final = run_dir / "final"
    final.mkdir()
    (final / "finalization.json").write_text(json.dumps({
        "selected_candidate_id": "original", "selected_solution_path": "candidates/original/solution.py"}), encoding="utf-8")
    monkeypatch.setattr(cli, "load_final_data", lambda *a, **k: pytest.fail("Selection must remain locked."))
    with pytest.raises(SystemExit):
        cli.main(["finalize", "--task-dir", str(task_dir), "--run-directory", str(run_dir)])


def test_saved_selection_without_final_marker_cannot_resume_search(tmp_path):
    _, run_dir, _, _ = prepare_selection(tmp_path)
    assert not (run_dir / "final").exists()
    with pytest.raises(ValueError, match="use finalize"):
        cli._validate_resume(run_dir, None)
