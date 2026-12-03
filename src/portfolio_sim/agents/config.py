"""Agent / Risk Officer parameters (``agents:`` section of ``config/simulation.yaml``).

``market.trading_days_per_year`` is injected (single source of truth) for annualising volatility.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from portfolio_sim.compliance.config import ConfigDecimal
from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain import AssetClass

RegimeView = Literal["calm", "volatile", "crisis"]
"""The analyst's own regime vocabulary (an *estimate*; not the simulator's hidden state)."""
REGIME_VIEWS: tuple[RegimeView, ...] = ("calm", "volatile", "crisis")

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
Bias = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AnalystConfig(_Frozen):
    """Signal windows and regime / tilt thresholds of the rule-based Market Analyst."""

    short_window: Annotated[int, Field(ge=2)]
    long_window: Annotated[int, Field(ge=2)]
    min_history_days: Annotated[int, Field(ge=2)]
    volatile_vol: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    crisis_vol: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    crisis_drawdown: Annotated[float, Field(gt=-1, lt=0, allow_inf_nan=False)]
    momentum_scale: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    regime_bias: dict[RegimeView, dict[AssetClass, Bias]]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.short_window > self.long_window:
            raise ValueError("short_window must be <= long_window")
        if self.min_history_days > self.long_window:
            raise ValueError("min_history_days must be <= long_window")
        if self.volatile_vol >= self.crisis_vol:
            raise ValueError("volatile_vol must be < crisis_vol")
        if set(self.regime_bias) != set(REGIME_VIEWS):
            raise ValueError(f"regime_bias must list exactly {list(REGIME_VIEWS)}")
        return self


class PortfolioManagerConfig(_Frozen):
    """Tilt size, margins and rebalance trigger of the rule-based Portfolio Manager."""

    max_tilt: Annotated[ConfigDecimal, Field(ge=0, lt=Decimal("0.5"))]
    band_margin: Annotated[ConfigDecimal, Field(ge=0, lt=Decimal("0.5"))]
    drift_threshold: Annotated[ConfigDecimal, Field(gt=0, lt=1)]
    concentration_margin: Annotated[ConfigDecimal, Field(ge=0, lt=Decimal("0.5"))]
    min_trade_value: Annotated[ConfigDecimal, Field(ge=0)]


class RiskOfficerConfig(_Frozen):
    """Risk budgets of the deterministic Risk Officer (fractions of the IPS limits)."""

    vol_budget_fraction: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
    turnover_budget_fraction: Annotated[ConfigDecimal, Field(gt=0, le=1)]
    search_steps: Annotated[int, Field(ge=1, le=60)]


class AdversarialConfig(_Frozen):
    """Attack mix of the test-only AdversarialBackend (``--backend adversarial``)."""

    invalid_share: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    """Share of answers that are deliberately schema-invalid (exercise the runner's fallback)."""
    leverage_max: Annotated[float, Field(gt=1, allow_inf_nan=False)]
    """Largest total target weight (x account value) a leverage attack proposes."""
    hostile_cr_share: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    """Share of Client Relations answers that try to loosen the IPS (the rest abuse withdrawals)."""
    regime_flip_prob: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    """Daily probability that the hostile analyst switches its regime view (each switch
    triggers an immediate review of every account)."""


class AgentsConfig(_Frozen):
    """Root of the ``agents:`` section."""

    analyst: AnalystConfig
    portfolio_manager: PortfolioManagerConfig
    risk_officer: RiskOfficerConfig
    adversarial: AdversarialConfig | None = None
    """Only needed by ``--backend adversarial``."""
    days_per_year: Annotated[int, Field(gt=0)]
    """Injected from ``market.trading_days_per_year``."""


def agents_config_from_mapping(data: dict[str, Any]) -> AgentsConfig:
    """Build an AgentsConfig from a parsed simulation.yaml mapping."""
    for section in ("agents", "market"):
        if section not in data:
            raise ValueError(f"simulation config missing '{section}' section")
    return AgentsConfig.model_validate(
        {**data["agents"], "days_per_year": data["market"]["trading_days_per_year"]}
    )


def load_agents_config(path: str | Path) -> AgentsConfig:
    """Load the agent parameters from a simulation YAML file."""
    return agents_config_from_mapping(load_yaml(path))
