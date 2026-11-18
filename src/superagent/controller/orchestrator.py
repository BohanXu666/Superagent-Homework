"""Autonomous draft/debug/improve loop, followed by a sealed validation selection phase."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from sklearn.model_selection import train_test_split

from superagent.contracts import DatasetSplit
from superagent.controller.search_policy import choose
from superagent.data.inspector import summarize_split
from superagent.evaluation.diagnostics import diagnose
from superagent.evaluation.scorer import score_predictions
from superagent.execution.experiment import ExperimentRunner, installed_packages
from superagent.execution.api_feedback import api_hint
from superagent.execution.guard import check_source
from superagent.llm.client import BudgetExhausted, UsageUnresolved
from superagent.llm.prompts import build_messages, parse_proposal
from superagent.search.journal import Journal
from superagent.tracking.run_logger import RunLogger
from superagent.util import digest, dump, now


def baseline_code(family="linear", **kwargs):
    return ("from superagent.models import make_baseline\n"
            "def fit(X_train, y_train, task_spec, seed):\n"
            f"    model = make_baseline({family!r}, seed=seed, **{kwargs!r})\n"
            "    return model.fit(X_train, y_train)\n")


def run_agent(task, config, run_dir, client=None):
    run_dir = Path(run_dir).resolve()
    if run_dir.exists() and any(p.name != "logs" or any(p.iterdir()) for p in run_dir.iterdir()):
        raise ValueError("Use a fresh run directory; existing evidence is never overwritten")
    run_dir.mkdir(parents=True, exist_ok=True)
    runtime = run_dir / "runtime"
    shutil.copytree(Path(__file__).resolve().parents[1], runtime / "superagent", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    logger = RunLogger(run_dir)
    packages = installed_packages()
    data = task.development()
    spec = task.agent_spec(data.train)
    classes, metric = spec["class_labels"], spec["metric"]
    seed = config["seed"]
    indices = np.arange(len(data.train.labels))
    fit_ids, search_ids = train_test_split(indices, test_size=config["search_fraction"], stratify=data.train.labels, random_state=seed)
    X_fit = data.train.features.iloc[fit_ids].reset_index(drop=True)
    y_fit = data.train.labels.iloc[fit_ids].reset_index(drop=True)
    X_search = data.train.features.iloc[search_ids].reset_index(drop=True)
    y_search = data.train.labels.iloc[search_ids].reset_index(drop=True)
    # Only training and internal-search data appear in LLM contexts.
    summary = summarize_split(DatasetSplit("train", X_fit, y_fit))
    dump(run_dir / "data_summary.json", summary)
    dump(run_dir / "split_indices.json", {"fit": fit_ids.tolist(), "search": search_ids.tolist()})
    source_hash = digest("".join(p.relative_to(runtime).as_posix() + digest(p.read_bytes()) for p in sorted(runtime.rglob("*.py"))))
    dump(run_dir / "provenance.json", {"started_at": now(), "python": sys.version, "packages": installed_packages(),
                                      "source_hash": source_hash, "config": config, "task_spec": spec, "task_directory": str(task.base),
                                      "training_hash": digest(data.train.features.to_csv(index=False) + data.train.labels.to_csv(index=False)),
                                      "backend": "live_llm" if client else "offline_control_no_llm"})
    journal = Journal(run_dir, metric["direction"])
    runner = ExperimentRunner(config["candidate_timeout_seconds"], runtime)
    fingerprints = set()

    def execute(proposal, action, parent, candidate_id):
        node = {"id": candidate_id, "parent": parent["id"] if parent else None, "action": action,
                **proposal, "score": None, "status": "error", "runtime_seconds": 0,
                "debug_depth": (parent.get("debug_depth", 0) + 1) if parent and action == "debug" else 0}
        try:
            fingerprint = check_source(proposal["code"])
            if fingerprint in fingerprints:
                raise ValueError("Duplicate executable AST; propose a genuinely different experiment")
            fingerprints.add(fingerprint)
            result = runner.run(run_dir / "candidates" / candidate_id, proposal["code"], X_fit, y_fit.to_numpy(), X_search, spec, seed)
            node.update({k: v for k, v in result.items() if k != "predictions"})
            if node["status"] == "success":
                scored = score_predictions(y_search, result["predictions"], metric, classes)
                node["score"] = scored.metric_value
                node["diagnostics"] = diagnose(X_search, y_search, result["predictions"], classes)
                dump(run_dir / "candidates" / candidate_id / "diagnostics.json", node["diagnostics"])
            else:
                node["repairable"] = True
                node["api_hint"] = api_hint(proposal["code"], result.get("error", ""))
        except Exception as exc:
            node.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "repairable": True})
        journal.append(node)
        logger.record_candidate_result({k: v for k, v in node.items() if k not in {"code", "diagnostics"}})
        print(json.dumps({k: node.get(k) for k in ["id", "action", "family", "status", "score", "runtime_seconds"]}), flush=True)
        return node

    execute({"hypothesis": "A generic linear pipeline provides a valid recoverable reference.",
             "change_summary": "Establish generic fallback", "family": "linear", "code": baseline_code()}, "fallback", None, "baseline")
    stop_reason, stalled = "step_limit", 0
    best_before = journal.rank()[0]["score"] if journal.rank() else None
    for step in range(config["max_steps"]):
        action, parent = choose(journal, config, step)
        candidate_id = f"cand_{step:03d}"
        logger.record_decision({"timestamp": now(), "phase": "search", "action": action,
                                "parent": parent["id"] if parent else None, "candidate_id": candidate_id})
        try:
            if client:
                parent_context = {k: parent[k] for k in ["id", "code", "hypothesis", "parameters", "error", "api_hint"] if k in parent} if parent else None
                cfg = dict(config, remaining_budget_rmb=config["budget_rmb"] - client.spent)
                proposal_mode = config.get("proposal_mode", "code")
                if proposal_mode == "hybrid":
                    # Establish diverse valid models, then spend a bounded amount on open code.
                    code_attempts = sum(n.get("proposal_mode") == "code" for n in journal.nodes)
                    proposal_mode = "code" if step >= config["initial_drafts"] and code_attempts < config.get("max_code_attempts", 2) else "portfolio"
                cfg["proposal_mode"] = proposal_mode
                content = client.generate(build_messages(spec, summary, journal.memory(config["strategy"] == "evidence"),
                                                         action, parent_context, packages, cfg), candidate_id,
                                          output_limit=config.get("code_output_tokens", config["max_output_tokens"]) if proposal_mode == "code" else config["max_output_tokens"])
                proposal = parse_proposal(content, proposal_mode)
                proposal["proposal_mode"] = proposal_mode
            else:
                family = ["extra_trees", "forest", "linear"][step % 3]
                params = {"C": 0.3 if step < 3 else 3.0} if family == "linear" else {"max_features": 12000, "min_samples_leaf": 1 + step // 3}
                proposal = {"hypothesis": "Offline generic control; not an LLM experiment.", "change_summary": str(params),
                            "family": family, "code": baseline_code(family, **params)}
            execute(proposal, action, parent, candidate_id)
        except (BudgetExhausted, UsageUnresolved) as exc:
            stop_reason = type(exc).__name__
            logger.record_decision({"phase": "search", "stop_reason": stop_reason, "detail": str(exc)})
            break
        except Exception as exc:
            journal.append({"id": candidate_id, "action": action, "parent": parent["id"] if parent else None,
                            "family": "invalid_proposal", "hypothesis": "", "status": "error", "score": None,
                            "runtime_seconds": 0, "error": f"{type(exc).__name__}: {exc}", "repairable": False})
            journal.nodes[-1]["proposal_mode"] = locals().get("proposal_mode", "offline")
            dump(run_dir / "journal.json", journal.nodes)
        best_now = journal.rank()[0]["score"] if journal.rank() else None
        improved = best_before is None or (best_now is not None and ((best_now > best_before) if metric["direction"] == "maximize" else (best_now < best_before)))
        stalled = 0 if improved else stalled + 1
        best_before = best_now
        if stalled >= config["patience"]:
            stop_reason = "no_progress"
            break
    # Candidate list is frozen before opening official validation to selection.
    shortlist = journal.rank()[:config["shortlist_size"]]
    dump(run_dir / "search_frozen.json", {"timestamp": now(), "stop_reason": stop_reason,
                                          "candidate_ids": [n["id"] for n in shortlist]})
    confirmed = []
    for node in shortlist:
        folder = run_dir / "confirmation" / node["id"]
        result = runner.run(folder, node["code"], data.train.features, data.train.labels.to_numpy(), data.validation.features, spec, seed)
        record = {"id": node["id"], "status": result["status"], "search_score": node["score"]}
        if result["status"] == "success":
            try:
                record["score"] = score_predictions(data.validation.labels, result["predictions"], metric, classes).metric_value
                dump(folder / "diagnostics.json", diagnose(data.validation.features, data.validation.labels, result["predictions"], classes))
                confirmed.append((record, node, folder))
            except Exception as exc:
                record.update({"status": "error", "error": str(exc)})
        else:
            record["error"] = result.get("error")
        logger.record_candidate_result(dict(record, phase="confirmation"))
    if not confirmed:
        dump(run_dir / "summary.json", {"status": "failed", "reason": "No valid confirmed candidate", "stop_reason": stop_reason})
        raise RuntimeError("No valid candidate survived validation confirmation; inspect journal.json")
    confirmed.sort(key=lambda v: v[0]["score"], reverse=metric["direction"] == "maximize")
    record, winner, folder = confirmed[0]
    final = run_dir / "final"
    final.mkdir()
    for name in ["solution.py", "model.joblib"]:
        shutil.copy2(folder / name, final / name)
    dump(final / "metadata.json", {"selected_candidate": winner["id"], "validation_score": record["score"],
                                    "task_spec": spec, "source_hash": source_hash,
                                    "solution_hash": digest(winner["code"]), "seed": seed,
                                    "model_hash": digest((final / "model.joblib").read_bytes())})
    summary_result = {"status": "success", "backend": "live_llm" if client else "offline_control_no_llm",
                      "autonomous_run_complete": bool(client and any(n["action"] != "fallback" for n in journal.rank()) and stop_reason != "UsageUnresolved"),
                      "selected_candidate": winner["id"], "validation_score": record["score"],
                      "metric": metric, "stop_reason": stop_reason, "experiments": len(journal.nodes),
                      "successful_experiments": len(journal.rank()), "model_calls": client.calls if client else 0,
                      "accounted_rmb": client.spent if client else 0,
                      "billing_resolved": stop_reason != "UsageUnresolved", "source_hash": source_hash,
                      "test_evaluated": False}
    dump(run_dir / "summary.json", summary_result)
    logger.record_decision({"timestamp": now(), "phase": "final_selection", **summary_result})
    return summary_result

