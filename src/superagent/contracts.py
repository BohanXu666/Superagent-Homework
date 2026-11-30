"""Shared data contracts."""
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Literal

import pandas as pd


@dataclass
class DatasetSplit:
    name: str
    features: Any
    labels: pd.Series
    modality: str = "tabular"


@dataclass
class DevelopmentData:
    train: DatasetSplit
    validation: DatasetSplit


@dataclass
class FinalData:
    train_features: Any
    train_labels: pd.Series
    test_features: Any
    test_labels: pd.Series | None


@dataclass(frozen=True)
class SearchDecision:
    action: Literal["draft", "debug", "improve", "stop"]
    parent_candidate_id: str | None
    reason: str


@dataclass(frozen=True)
class TaskBundle:
    task_id: str
    task_description: str
    problem_type: str
    modality: str
    class_labels: tuple[Any, ...]
    metric: dict[str, Any]
    splits: dict[str, Any]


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
    dependency_install_seconds: float = 0.0
    dependency_install: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class LLMContext:
    task: dict[str, Any]
    data_summary: dict[str, Any]
    workspace_contract: dict[str, Any]
    available_tools: list[dict[str, str]]
    history_summary: list[dict[str, Any]]
    best_candidate: dict[str, Any] | None
    budget: dict[str, Any]


@dataclass(frozen=True)
class ExperimentProposal:
    action: Literal["draft", "debug", "improve"]
    parent_candidate_id: str | None
    hypothesis: str
    change_summary: str
    code: str
    resource_requests: list[dict[str, Any]] = field(default_factory=list)
    direction: dict[str, str] | None = None


@dataclass(frozen=True)
class ResearchRequest:
    action: Literal["research"]
    resource_requests: list[dict[str, Any]]


@dataclass(frozen=True)
class ModelUsage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class LLMResponse:
    content: str
    provider: str
    model: str
    status: str = "success"
    usage: ModelUsage | None = None
    error: str | None = None
    finish_reason: str | None = None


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
    input_tokens: int | None
    output_tokens: int | None
    input_price_per_million: Decimal | None
    output_price_per_million: Decimal | None
    pricing_date: str | None
    request_path: str | None = None
    response_path: str | None = None
    usage_status: str = "reported"

    def __post_init__(self) -> None:
        if self.usage_status not in {"reported", "unavailable", "mock"}:
            raise ValueError("usage_status must be reported, unavailable, or mock.")
        tokens = [value for value in (self.input_tokens, self.output_tokens) if value is not None]
        if any(value < 0 for value in tokens):
            raise ValueError("Token counts must be non-negative.")
        prices = [value for value in (self.input_price_per_million, self.output_price_per_million) if value is not None]
        if any(value < 0 for value in prices):
            raise ValueError("Prices must be non-negative.")
        if self.usage_status == "reported" and (
            self.input_tokens is None or self.output_tokens is None
            or self.input_price_per_million is None or self.output_price_per_million is None
        ):
            raise ValueError("Reported usage requires token counts and prices.")

    @property
    def cost_rmb(self) -> float | None:
        if self.usage_status != "reported":
            return None
        cost = (self.input_tokens * self.input_price_per_million + self.output_tokens * self.output_price_per_million) / Decimal(1_000_000)
        return round(float(cost), 8)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["input_price_per_million"] = str(self.input_price_per_million) if self.input_price_per_million is not None else None
        result["output_price_per_million"] = str(self.output_price_per_million) if self.output_price_per_million is not None else None
        result["cost_rmb"] = self.cost_rmb
        return result
