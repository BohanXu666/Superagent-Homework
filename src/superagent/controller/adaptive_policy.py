"""Balance direction diversity, bounded repairs, and local improvements."""
from collections import Counter
from typing import Any

from superagent.contracts import SearchDecision
from superagent.search.experiment_memory import summarize_directions
from superagent.search.journal import ranked_candidates


def choose_adaptive_action(records: list[dict[str, Any]], metric: dict[str, Any],
                           config: dict[str, Any]) -> SearchDecision:
    if len(records) >= int(config.get("max_steps", 20)):
        return SearchDecision("stop", None, "max_steps_reached")
    drafts = [r for r in records if r.get("action") == "draft"]
    if len(drafts) < int(config.get("initial_drafts", 8)):
        return SearchDecision("draft", None, "initial_diverse_drafts")
    by_id = {r["candidate_id"]: r for r in records}

    def root(record):
        while (record.get("action") or record.get("attempted_action")) == "debug":
            parent = by_id.get(record.get("parent_candidate_id") or record.get("attempted_parent_candidate_id"))
            if parent is None:
                break
            record = parent
        return record["candidate_id"]

    repairs = Counter(root(r) for r in records
                      if (r.get("action") or r.get("attempted_action")) == "debug")
    children = {r.get("parent_candidate_id") for r in records
                if r.get("action") == "debug" and r.get("solution_path")}
    failed = [r for r in records if r.get("status") in {
        "error", "timeout", "prediction_invalid", "evaluation_error"}
        and r.get("solution_path") and r["candidate_id"] not in children
        and repairs[root(r)] < int(config.get("max_debug_attempts", 5))]
    consecutive_debug = 0
    for r in reversed(records):
        if (r.get("action") or r.get("attempted_action")) != "debug":
            break
        consecutive_debug += 1
    ranked = ranked_candidates(records, metric)
    if failed and (not ranked or consecutive_debug < int(config.get("max_consecutive_debug", 2))):
        return SearchDecision("debug", failed[-1]["candidate_id"], "repair_unresolved_candidate")
    if not ranked:
        return SearchDecision("draft", None, "recover_without_valid_candidate")

    memory = {m["direction_id"]: m for m in summarize_directions(records, metric)}
    frontier, seen = [], set()
    for candidate in ranked:
        key = candidate.get("direction_id") or candidate["candidate_id"]
        if key not in seen:
            seen.add(key)
            frontier.append(candidate)
        if len(frontier) >= min(3, max(1, int(config.get("beam_width", 3)))):
            break
    last_draft = max((i for i, r in enumerate(records) if r.get("action") == "draft"), default=-1)
    recent = records[last_draft + 1:]
    valid_improves = sum(r.get("action") == "improve" and r.get("status") == "success" for r in recent)
    patience = int(config.get("direction_patience", 5))
    stalled = {key for key, item in memory.items() if item["no_gain_count"] >= patience}
    if valid_improves >= int(config.get("diversification_cooldown", 3)) and any(
            (c.get("direction_id") or c["candidate_id"]) in stalled for c in frontier):
        return SearchDecision("draft", None, "direction_stagnation_diversification")
    counts = Counter(by_id.get(r.get("parent_candidate_id"), {}).get("direction_id")
                     or r.get("parent_candidate_id") for r in records
                     if (r.get("action") or r.get("attempted_action")) == "improve")
    eligible = [c for c in frontier if (c.get("direction_id") or c["candidate_id"]) not in stalled] or frontier
    parent = min(eligible, key=lambda c: counts[c.get("direction_id") or c["candidate_id"]])
    return SearchDecision("improve", parent["candidate_id"], "improve_diverse_top_three")
