"""``bench:`` section of the simulation config (``make bench`` and the report's comparisons)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BenchConfig(BaseModel):
    """Seeds, scenarios and time budget of the benchmark matrix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    first_seed: Annotated[int, Field(ge=0)]
    seeds: Annotated[int, Field(ge=1)]
    scenarios: dict[str, Path | None]
    """Name -> scenario file (None = no injected events)."""
    baseline_strategy_scenarios: tuple[str, ...]
    """Scenarios on which the baseline strategies also run (the time budget knob)."""
    timing_seeds: Annotated[int, Field(ge=0)]
    """Seeds per scenario that run one at a time, for latency percentiles."""
    max_workers: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _known_scenarios(self) -> Self:
        unknown = sorted(set(self.baseline_strategy_scenarios) - set(self.scenarios))
        if unknown:
            raise ValueError(f"baseline_strategy_scenarios not in scenarios: {unknown}")
        return self


def bench_config_from_mapping(data: dict[str, Any]) -> BenchConfig:
    """Build the bench config from a parsed simulation.yaml mapping."""
    if "bench" not in data:
        raise ValueError("simulation config missing 'bench' section")
    return BenchConfig.model_validate(data["bench"])
