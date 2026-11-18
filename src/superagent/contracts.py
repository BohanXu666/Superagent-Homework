"""Shared data contracts."""
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any

import pandas as pd


@dataclass
class DatasetSplit:
    name: str
    features: pd.DataFrame
    labels: pd.Series


@dataclass
class DevelopmentData:
    train: DatasetSplit
    validation: DatasetSplit


@dataclass(frozen=True)
class PredictionOutput:
    labels: Any
    probabilities: Any | None = None


@dataclass(frozen=True)
class OutputSpec:
    prediction_column: str
    allowed_labels: tuple[Any, ...]

    def __post_init__(self) -> None:
        if not self.prediction_column or not self.allowed_labels:
            raise ValueError("Prediction column and allowed class labels are required.")


@dataclass(frozen=True)
class ValidationResult:
    split: str
    metric_name: str
    metric_value: float
    prediction_type: str
    status: str
    sample_count: int


@dataclass(frozen=True)
class CandidateExecutionResult:
    candidate_id: str
    status: str
    runtime_seconds: float
    prediction_path: str | None
    stdout_path: str
    stderr_path: str
    error_summary: str | None = None


@dataclass(frozen=True)
class ModelCallRecord:
    call_id: str
    run_id: str
    candidate_id: str | None
    purpose: str
    provider: str
    model: str
    timestamp: str
    status: str
    input_tokens: int
    output_tokens: int
    input_price_per_million: Decimal
    output_price_per_million: Decimal
    pricing_date: str
    request_path: str | None = None
    response_path: str | None = None

    def __post_init__(self) -> None:
        if min(self.input_tokens, self.output_tokens) < 0:
            raise ValueError("Token counts must be non-negative.")
        if min(self.input_price_per_million, self.output_price_per_million) < 0:
            raise ValueError("Prices must be non-negative.")

    @property
    def cost_rmb(self) -> float:
        cost = (self.input_tokens * self.input_price_per_million + self.output_tokens * self.output_price_per_million) / Decimal(1_000_000)
        return round(float(cost), 8)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["input_price_per_million"] = str(self.input_price_per_million)
        result["output_price_per_million"] = str(self.output_price_per_million)
        result["cost_rmb"] = self.cost_rmb
        return result
