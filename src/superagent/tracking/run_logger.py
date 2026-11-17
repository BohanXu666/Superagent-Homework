"""Append-only JSONL run logs."""
import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


class RunLogger:
    def __init__(self, run_directory: str | Path) -> None:
        self.run_directory = Path(run_directory)
        self.log_dir = Path(run_directory) / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def save_model_exchange(self, call_id: str, request: Any, response: Any) -> tuple[str, str]:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", call_id)
        exchange_dir = self.log_dir / "model_calls" / safe_id
        exchange_dir.mkdir(parents=True, exist_ok=True)
        request_path = exchange_dir / "request.json"
        response_path = exchange_dir / "response.json"
        request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        response_path.write_text(json.dumps(response, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return request_path.relative_to(self.run_directory).as_posix(), response_path.relative_to(self.run_directory).as_posix()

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
