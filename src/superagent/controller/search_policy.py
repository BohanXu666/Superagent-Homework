"""AIDE-style draft, debug, and improve selection rules."""
from collections import Counter
from typing import Any

from superagent.contracts import SearchDecision
from superagent.search.journal import best_candidate


def choose_next_action(records: list[dict[str, Any]], metric: dict[str, Any],
                       config: dict[str, Any]) -> SearchDecision:
    max_steps = int(config.get("max_steps", 12))
    if len(records) >= max_steps:
        return SearchDecision("stop", None, "max_steps_reached")
    drafts = [record for record in records if record.get("action") == "draft"]
    initial_drafts = int(config.get("initial_drafts", 3))
    if len(drafts) < initial_drafts:
        return SearchDecision("draft", None, "initial_diverse_drafts")
    max_debug_attempts = int(config.get("max_debug_attempts", 1))
    debug_counts = Counter(
        record.get("parent_candidate_id")
        for record in records if record.get("action") == "debug"
    )
    failed = [
        record for record in records
        if record.get("status") in {"error", "timeout", "prediction_invalid", "evaluation_error"}
        and record.get("solution_path")
        and debug_counts[record.get("candidate_id")] < max_debug_attempts
    ]
    if failed and max_debug_attempts > 0:
        failed.sort(key=lambda record: int(record.get("sequence", 0)))
        return SearchDecision("debug", failed[-1]["candidate_id"], "repair_unresolved_candidate")
    best = best_candidate(records, metric)
    if best is None:
        return SearchDecision("stop", None, "no_valid_candidate")
    patience = int(config.get("patience", 2))
    improvements = [record for record in records if record.get("action") == "improve"]
    if len(improvements) >= patience:
        latest = improvements[-patience:]
        values = [record.get("validation_metric_value") for record in latest]
        if all(value is not None for value in values) and len(set(values)) == 1:
            return SearchDecision("draft", None, "stagnation_diversification")
    return SearchDecision("improve", best["candidate_id"], "improve_current_best")

