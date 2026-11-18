"""Append-only JSONL run logs."""
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


class RunLogger:
    def __init__(self, run_directory: str | Path) -> None:
        self.log_dir = Path(run_directory) / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _append(self, filename: str, record: Any) -> None:
        if is_dataclass(record):
            record = asdict(record)
        with (self.log_dir / filename).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def record_model_call(self, record: Any) -> None:
        self._append("model_calls.jsonl", record.to_dict() if hasattr(record, "to_dict") else record)

    def record_candidate_result(self, record: Any) -> None:
        self._append("candidate_results.jsonl", record)

    def record_decision(self, record: Any) -> None:
        self._append("decisions.jsonl", record)
