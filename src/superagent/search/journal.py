"""Read append-only candidate records into a lightweight solution tree."""
import json
from pathlib import Path
from typing import Any


def load_candidates(run_directory: str | Path) -> list[dict[str, Any]]:
    path = Path(run_directory) / "logs" / "candidate_results.jsonl"
    if not path.is_file():
        return []
    records = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            record = json.loads(line)
            records.append({**record, "sequence": index})
    return records


def ranked_candidates(records: list[dict[str, Any]],
                      metric: dict[str, Any]) -> list[dict[str, Any]]:
    valid = [
        record for record in records
        if record.get("execution_status") == "success"
        and record.get("validation_metric_value") is not None
        and record.get("solution_path")
    ]
    maximize = metric.get("direction", "maximize") == "maximize"
    return sorted(
        valid,
        key=lambda record: (
            -float(record["validation_metric_value"]) if maximize else float(record["validation_metric_value"]),
            float(record.get("runtime_seconds", float("inf"))),
            int(record.get("sequence", 0)),
        ),
    )


def best_candidate(records: list[dict[str, Any]], metric: dict[str, Any]) -> dict[str, Any] | None:
    ranked = ranked_candidates(records, metric)
    return ranked[0] if ranked else None
