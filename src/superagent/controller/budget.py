"""Token cost calculation and per-run budget accounting."""
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from superagent.contracts import ModelCallRecord


def _cost_decimal(input_tokens: int, output_tokens: int, input_price_per_million, output_price_per_million) -> Decimal:
    if min(input_tokens, output_tokens) < 0:
        raise ValueError("Token counts must be non-negative.")
    total = Decimal(input_tokens) * Decimal(str(input_price_per_million)) + Decimal(output_tokens) * Decimal(str(output_price_per_million))
    return total / Decimal(1_000_000)


def calculate_cost_rmb(input_tokens: int, output_tokens: int, input_price_per_million, output_price_per_million) -> float:
    return round(float(_cost_decimal(input_tokens, output_tokens, input_price_per_million, output_price_per_million)), 8)


def load_model_price(config_path: str | Path, model: str) -> dict[str, Any]:
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    item = config.get("models", {}).get(model)
    if not item:
        raise KeyError(f"No official standard price configured for {model!r}.")
    return {"input_price_per_million": Decimal(str(item["input_price_per_million"])),
            "output_price_per_million": Decimal(str(item["output_price_per_million"])),
            "pricing_date": str(config["pricing_date"])}


class BudgetTracker:
    def __init__(self, limit_rmb, logger=None) -> None:
        self.limit_rmb = Decimal(str(limit_rmb))
        self.spent_rmb = Decimal("0")
        self.logger = logger

    @property
    def remaining_rmb(self) -> float:
        return float(self.limit_rmb - self.spent_rmb)

    def can_afford(self, input_tokens: int, output_tokens: int, input_price_per_million, output_price_per_million) -> bool:
        estimate = _cost_decimal(input_tokens, output_tokens, input_price_per_million, output_price_per_million)
        return self.spent_rmb + estimate <= self.limit_rmb

    def record_call(self, record: ModelCallRecord) -> float:
        self.spent_rmb += _cost_decimal(record.input_tokens, record.output_tokens,
                                        record.input_price_per_million, record.output_price_per_million)
        if self.logger:
            self.logger.record_model_call(record)
        return record.cost_rmb
