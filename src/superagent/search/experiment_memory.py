"""Rebuild direction evidence from append-only candidate records."""
import re
from typing import Any


def direction_key(direction: dict[str, str]) -> str:
    return " | ".join(re.sub(r"\W+", " ", direction[key].casefold()).strip()
                      for key in ("family", "representation"))


def summarize_directions(records: list[dict[str, Any]], metric: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    maximize = metric.get("direction", "maximize") == "maximize"
    for record in records:
        if record.get("action") == "draft":
            for previous in groups.values():
                previous["no_gain_count"] = 0
        key = record.get("direction_id") or record.get("candidate_id")
        if not key or not record.get("action"):
            continue
        group = groups.setdefault(key, {
            "direction_id": key, "direction": record.get("direction"), "attempts": 0,
            "valid_experiments": 0, "best_metric": None, "best_candidate_id": None,
            "no_gain_count": 0, "recent_evidence": [],
        })
        group["attempts"] += 1
        value = record.get("validation_metric_value")
        valid = record.get("status") == "success" and value is not None
        if valid:
            group["valid_experiments"] += 1
            improved = group["best_metric"] is None or (
                value > group["best_metric"] if maximize else value < group["best_metric"])
            outcome = "new_direction_best" if improved else "no_direction_gain"
            if improved:
                group.update(best_metric=value, best_candidate_id=record["candidate_id"], no_gain_count=0)
            else:
                group["no_gain_count"] += 1
        else:
            outcome = "execution_failed"
        group["recent_evidence"].append({
            "candidate_id": record["candidate_id"], "action": record["action"],
            "change": str(record.get("change_summary", ""))[:400],
            "hypothesis": str(record.get("hypothesis", ""))[:400],
            "metric": value, "outcome": outcome,
            "error": str(record.get("error_summary") or "")[:500],
        })
        group["recent_evidence"] = group["recent_evidence"][-4:]
    return list(groups.values())
