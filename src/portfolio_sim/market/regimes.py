"""Market regimes (calm / volatile / crisis) driven by a seeded Markov chain."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

_PROB_TOL = 1e-9


class Regime(StrEnum):
    """Hidden market regime. Agents must infer it from prices; it is not in MarketState."""

    CALM = "calm"
    VOLATILE = "volatile"
    CRISIS = "crisis"


REGIMES: tuple[Regime, ...] = tuple(Regime)
"""Fixed code order: regime code ``k`` in arrays means ``REGIMES[k]``."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RegimeParams(_Frozen):
    """How a regime scales the factor model."""

    vol_multiplier: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    idio_multiplier: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    factor_drift: dict[str, Annotated[float, Field(allow_inf_nan=False)]] = Field(
        default_factory=dict
    )
    """Annualised mean of each factor in this regime (unlisted factors: 0)."""


class RegimeConfig(_Frozen):
    """Markov chain definition plus per-regime parameters."""

    initial: Regime
    transition: dict[Regime, dict[Regime, Annotated[float, Field(ge=0, le=1)]]]
    params: dict[Regime, RegimeParams]

    @model_validator(mode="after")
    def _complete_and_stochastic(self) -> Self:
        for name, table in (("transition", self.transition), ("params", self.params)):
            missing = set(Regime) - set(table)
            if missing:
                raise ValueError(f"regime {name} missing {sorted(missing)}")
        for src, row in self.transition.items():
            total = math.fsum(row.values())
            if abs(total - 1.0) > _PROB_TOL:
                raise ValueError(f"transition row {src} must sum to 1, got {total}")
        return self

    def transition_matrix(self) -> np.ndarray:
        """``(3, 3)`` row-stochastic matrix in :data:`REGIMES` order."""
        return np.array(
            [[self.transition[a].get(b, 0.0) for b in REGIMES] for a in REGIMES],
            dtype=np.float64,
        )


def simulate_regimes(cfg: RegimeConfig, n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate ``n_days`` regime codes (int8, :data:`REGIMES` order). Day 0 is ``cfg.initial``.

    Always draws exactly ``n_days`` uniforms, so the stream consumed depends only on ``n_days``.
    """
    if n_days < 1:
        raise ValueError("n_days must be >= 1")
    cum = np.cumsum(cfg.transition_matrix(), axis=1)
    cum[:, -1] = 1.0  # guard against float round-off in the last bucket
    uniforms = rng.random(n_days)
    codes = np.empty(n_days, dtype=np.int8)
    codes[0] = REGIMES.index(cfg.initial)
    for t in range(1, n_days):
        codes[t] = int(np.searchsorted(cum[codes[t - 1]], uniforms[t], side="right"))
    return codes
