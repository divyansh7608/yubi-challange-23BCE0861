"""``reporting:`` section of the simulation config (copied into each run's settings.json)."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field


class ReportingConfig(BaseModel):
    """Parameters of the performance metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    risk_free_rate: Annotated[float, Field(ge=0.0, lt=1.0)]
    """Annual rate used by Sharpe and Sortino."""
    run_budget_seconds: Annotated[float, Field(ge=0.0)]
    """Time for the main run plus the report's comparisons; later comparisons are dropped."""


def reporting_config_from_mapping(data: dict[str, Any]) -> ReportingConfig:
    """Build the reporting config from a parsed simulation.yaml mapping."""
    if "reporting" not in data:
        raise ValueError("simulation config missing 'reporting' section")
    return ReportingConfig.model_validate(data["reporting"])
