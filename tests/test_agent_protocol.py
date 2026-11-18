"""Behavioral checks for leakage, budgeting, metric correctness and frozen inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superagent.controller.orchestrator import baseline_code, run_agent
from superagent.data.task import Task
from superagent.evaluation.scorer import score_predictions
from superagent.execution.experiment import ExperimentRunner
from superagent.execution.guard import check_source
from superagent.finalization.predictor import predict_features
from superagent.llm.client import BudgetExhausted, ModelClient, UsageUnresolved
from superagent.llm.prompts import parse_proposal
from superagent.tracking.run_logger import RunLogger


def config():
    return {"budget_rmb": 1, "candidate_timeout_seconds": 30, "model": "DeepSeek-V4-Pro",
            "max_output_tokens": 500, "max_steps": 1, "initial_drafts": 1, "shortlist_size": 1,
            "max_debug_depth": 1, "patience": 3, "search_fraction": .25, "seed": 42, "strategy": "evidence"}


PRICE = {"canonical_version": "DeepSeek-V4-Pro-0813", "release_date": "2026-08-13",
         "input_price_per_million": 4.5, "output_price_per_million": 13.5, "price_basis": "official_off_peak_cache_miss"}


def test_ledger_accounts_reasoning_and_cached_input_without_discounts(tmp_path):
    response = {"usage": {"prompt_tokens": 100, "completion_tokens": 200,
                          "prompt_tokens_details": {"cached_tokens": 80},
                          "completion_tokens_details": {"reasoning_tokens": 150}},
                "choices": [{"finish_reason": "stop", "message": {"content": "done"}}]}
    client = ModelClient(config(), PRICE, tmp_path, RunLogger(tmp_path), lambda _: response)
    assert client.generate([{"role": "user", "content": "hi"}], "c1") == "done"
    assert client.spent == pytest.approx(.00315)
    entry = json.loads((tmp_path / "logs/model_calls.jsonl").read_text())
    assert entry["usage"]["completion_tokens_details"]["reasoning_tokens"] == 150
    assert entry["input_tokens"] == 100


def test_missing_usage_stops_and_records_conservative_reservation(tmp_path):
    client = ModelClient(config(), PRICE, tmp_path, RunLogger(tmp_path), lambda _: {"choices": []})
    with pytest.raises(UsageUnresolved):
        client.generate([], "c")
    entry = json.loads((tmp_path / "logs/model_calls.jsonl").read_text())
    assert entry["input_tokens"] is None and entry["cost_rmb"] is None
    assert client.spent > 0


def test_over_budget_request_never_reaches_transport(tmp_path):
    calls = []
    cfg = dict(config(), budget_rmb=.000001)
    client = ModelClient(cfg, PRICE, tmp_path, RunLogger(tmp_path), lambda r: calls.append(r))
    with pytest.raises(BudgetExhausted):
        client.generate([], "c")
    assert not calls


def test_guard_and_duplicate_fingerprint():
    with pytest.raises(ValueError):
        check_source("import os\ndef fit(X,y,s,seed): return os.environ")
    code = baseline_code()
    assert check_source(code) == check_source("# irrelevant comment\n" + code)
    with pytest.raises(ValueError):
        parse_proposal('{"code":"pass"}')


@pytest.mark.parametrize("probabilities", [[[np.nan, .5]], [[-.1, 1.1]], [[.1, .1]]])
def test_reject_invalid_probability_outputs(probabilities):
    with pytest.raises(ValueError):
        score_predictions(["yes"], {"labels": ["yes"], "probabilities": probabilities}, "log_loss", ["no", "yes"])


def test_worker_does_not_receive_heldout_labels_and_blocks_outside_reads(tmp_path):
    X = pd.DataFrame({"x": range(20)})
    code = '''import numpy as np
def fit(X_train, y_train, task_spec, seed):
    np.load("../secret.npy")
'''
    result = ExperimentRunner(30).run(tmp_path / "candidate", code, X, np.arange(20) % 2, X,
                                    {"class_labels": [0, 1], "metric": {"name": "accuracy"}}, 42)
    assert result["status"] == "error"
    assert "Candidate file access" in result["error"]


def test_search_freezes_before_confirmation_and_model_reloads(tmp_path):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(160, 3)), columns=["a", "b", "c"])
    frame["outcome"] = np.where(frame.a > 0, "accept", "decline")
    frame.iloc[:120].to_csv(tmp_path / "train.csv", index=False)
    frame.iloc[120:].to_csv(tmp_path / "val.csv", index=False)
    task = Task({"description": "Classify a categorical outcome.", "target": "outcome", "metric": {"name": "accuracy", "direction": "maximize"},
                 "splits": {"train": {"table": "train.csv"}, "validation": {"table": "val.csv"},
                            "test": {"table": "must_not_exist.csv"}}}, tmp_path)
    with pytest.raises(PermissionError):
        task.split("test")
    result = run_agent(task, config(), tmp_path / "run")
    assert result["status"] == "success" and not result["test_evaluated"]
    assert (tmp_path / "run/search_frozen.json").exists()
    predictions = predict_features(tmp_path / "run", frame.iloc[120:].drop(columns="outcome"))
    assert len(predictions["labels"]) == 40
    assert np.mean(np.asarray(predictions["labels"]) == frame.outcome.iloc[120:]) > .8
    (tmp_path / "run/runtime/superagent/models.py").write_text("# tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="runtime source hash"):
        predict_features(tmp_path / "run", frame.iloc[120:].drop(columns="outcome"))
