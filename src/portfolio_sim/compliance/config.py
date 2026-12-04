"""Compliance thresholds (``compliance:`` and ``execution:`` sections of ``config/simulation.yaml``).

Single sources of truth pulled in from other sections by :func:`load_compliance_config`:
``clients.concentration_exempt_sectors`` (B1/B2 exemption) and
``market.trading_days_per_year`` (annualising the B4 covariance).
Per-client limits (issuer/sector caps, bands, volatility ceiling, turnover cap) live in each
client's IPS, not here.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain import AssetClass, from_float


def _float_to_decimal(v: Any) -> Any:
    return from_float(v) if isinstance(v, float) else v


ConfigDecimal = Annotated[Decimal, BeforeValidator(_float_to_decimal)]
"""Decimal read from YAML (floats converted exactly via ``from_float``)."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RiskModelConfig(_Frozen):
    """Covariance estimator for B4: trailing sample covariance, config prior while history is short."""

    lookback_days: Annotated[int, Field(ge=2)]
    min_history_days: Annotated[int, Field(ge=2)]
    prior_vol: dict[AssetClass, Annotated[float, Field(ge=0, allow_inf_nan=False)]]
    """Annualised prior volatility per asset class."""
    prior_correlation: Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]
    """Single correlation between every pair of instruments in the prior (PSD for ρ in [0, 1))."""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.min_history_days > self.lookback_days:
            raise ValueError("min_history_days must be <= lookback_days")
        missing = set(AssetClass) - set(self.prior_vol)
        if missing:
            raise ValueError(f"prior_vol missing asset classes: {sorted(missing)}")
        return self


class VolTrendConfig(_Frozen):
    """Trend-aware B4 cure target (monitor only; never changes what the gate accepts).

    The trailing covariance estimate keeps rising while turbulent days enter its window, so a cure
    aimed just under the ceiling with today's estimate is back over it tomorrow. The corrective
    planner therefore aims ``extra`` lower, where
    ``extra = min(max_extra_margin, sensitivity * max(0, vol_now / vol_lagged - 1))`` for the
    account's current weights, with ``vol_lagged`` from the estimate of ``lag_days`` ago."""

    lag_days: Annotated[int, Field(ge=1)]
    sensitivity: Annotated[ConfigDecimal, Field(ge=0)]
    max_extra_margin: Annotated[ConfigDecimal, Field(ge=0, lt=Decimal("0.5"))]


class ExecutionCostConfig(_Frozen):
    """Estimated transaction costs (basis points of notional)."""

    cost_bps: Annotated[ConfigDecimal, Field(ge=0)]
    slippage_bps: Annotated[ConfigDecimal, Field(ge=0)]

    @property
    def total_bps(self) -> Decimal:
        """Cost + slippage in bps, charged on every trade's notional."""
        return self.cost_bps + self.slippage_bps


class ComplianceConfig(_Frozen):
    """Thresholds for the ComplianceGate and ComplianceMonitor."""

    adv_max_fraction: Annotated[ConfigDecimal, Field(gt=0, le=1)]
    """H7: firm-wide volume per (day, instrument) <= this fraction of average daily volume."""
    reserve_horizon_days: Annotated[int, Field(ge=0)]
    """H5: cash must cover withdrawals due in ``[t, t + reserve_horizon_days]``."""
    cure_window_days: Annotated[int, Field(ge=0)]
    """K: a passive breach must be cured within this many trading days."""
    days_per_month: Annotated[int, Field(gt=0)]
    """B5: turnover month index is ``day // days_per_month``."""
    price_buffer: Annotated[ConfigDecimal, Field(ge=0, lt=1)]
    """Cash projection: buys at close*(1+b), sells at close*(1-b) (fills are at the t+1 open)."""
    cure_margin: Annotated[ConfigDecimal, Field(ge=0, lt=Decimal("0.5"))]
    """Monitor aims corrective trades at ``limit - cure_margin``."""
    vol_tolerance: Annotated[ConfigDecimal, Field(ge=0)]
    """B4 float comparison tolerance (absolute, in annualised vol units)."""
    risk_ceiling_overrides_class_min: bool = False
    """IPS precedence: in ``review_forced`` only, a batch may worsen a B3 ``class:min`` measure
    if it strictly reduces the B4 measure and worsens nothing else (a *permitted deviation*)."""
    hard_cure_overrides_class_min: bool = False
    """IPS precedence: in ``review_forced`` only, a batch that reduces a holding breaching H1/H2
    may worsen the ``class:min`` measure of that holding's asset class (a permitted deviation)."""
    risk_model: RiskModelConfig
    vol_trend: VolTrendConfig | None = None
    """None = no trend adjustment (cure target ``ceiling * (1 - cure_margin)``)."""
    execution: ExecutionCostConfig
    concentration_exempt_sectors: frozenset[str] = frozenset()
    """Sectors exempt from B1/B2 (injected from ``clients:``)."""
    days_per_year: Annotated[int, Field(gt=0)]
    """Trading days per year (injected from ``market:``), used to annualise covariance."""


def compliance_config_from_mapping(data: dict[str, Any]) -> ComplianceConfig:
    """Build a ComplianceConfig from a parsed simulation.yaml mapping."""
    for section in ("compliance", "execution", "clients", "market"):
        if section not in data:
            raise ValueError(f"simulation config missing '{section}' section")
    return ComplianceConfig.model_validate(
        {
            **data["compliance"],
            "execution": data["execution"],
            "concentration_exempt_sectors": data["clients"].get(
                "concentration_exempt_sectors", []
            ),
            "days_per_year": data["market"]["trading_days_per_year"],
        }
    )


def load_compliance_config(path: str | Path) -> ComplianceConfig:
    """Load the compliance thresholds from a simulation YAML file."""
    return compliance_config_from_mapping(load_yaml(path))
