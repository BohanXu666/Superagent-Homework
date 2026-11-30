"""AIDE-style draft, debug, and top-three frontier selection rules."""
from collections import Counter
from typing import Any

from superagent.contracts import SearchDecision
from superagent.search.journal import ranked_candidates


def _action(record: dict[str, Any]) -> str | None:
    return record.get("action") or record.get("attempted_action")


def _parent_id(record: dict[str, Any]) -> str | None:
    return record.get("parent_candidate_id") or record.get("attempted_parent_candidate_id")


def _debug_branch_root(record: dict[str, Any],
                       records_by_id: dict[str, dict[str, Any]]) -> str | None:
    current = record
    while _action(current) == "debug":
        parent = records_by_id.get(_parent_id(current))
        if parent is None:
            break
        current = parent
    return current.get("candidate_id")


def choose_next_action(records: list[dict[str, Any]], metric: dict[str, Any],
                       config: dict[str, Any]) -> SearchDecision:
    if config.get("search_strategy") == "adaptive":
        from superagent.controller.adaptive_policy import choose_adaptive_action
        return choose_adaptive_action(records, metric, config)
    max_steps = int(config.get("max_steps", 12))
    if len(records) >= max_steps:
        return SearchDecision("stop", None, "max_steps_reached")
    drafts = [record for record in records if record.get("action") == "draft"]
    initial_drafts = int(config.get("initial_drafts", 8))
    if len(drafts) < initial_drafts:
        return SearchDecision("draft", None, "initial_diverse_drafts")
    max_debug_attempts = int(config.get("max_debug_attempts", 1))
    records_by_id = {
        record["candidate_id"]: record
        for record in records if record.get("candidate_id")
    }
    debug_branch_counts = Counter(
        _debug_branch_root(record, records_by_id)
        for record in records if _action(record) == "debug"
    )
    failed = [
        record for record in records
        if record.get("status") in {"error", "timeout", "prediction_invalid", "evaluation_error"}
        and record.get("solution_path")
        and debug_branch_counts[_debug_branch_root(record, records_by_id)] < max_debug_attempts
    ]
    if failed and max_debug_attempts > 0:
        failed.sort(key=lambda record: int(record.get("sequence", 0)))
        return SearchDecision("debug", failed[-1]["candidate_id"], "repair_unresolved_candidate")

    ranked = ranked_candidates(records, metric)
    if not ranked:
        return SearchDecision("draft", None, "recover_without_valid_candidate")

    patience = int(config.get("patience", 2))
    improvements = [record for record in records if record.get("action") == "improve"]
    if len(improvements) >= patience:
        latest = improvements[-patience:]
        values = [record.get("validation_metric_value") for record in latest]
        if all(value is not None for value in values) and len(set(values)) == 1:
            return SearchDecision("draft", None, "stagnation_diversification")

    beam_width = min(3, max(1, int(config.get("beam_width", 3))))
    frontier = ranked[:beam_width]
    expansion_counts = Counter(
        _parent_id(record)
        for record in records if _action(record) == "improve"
    )
    parent = min(frontier, key=lambda candidate: expansion_counts[candidate.get("candidate_id")])
    return SearchDecision("improve", parent["candidate_id"], "improve_top_three_frontier")
