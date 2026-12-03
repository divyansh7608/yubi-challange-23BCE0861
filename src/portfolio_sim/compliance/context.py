"""Inputs the compliance rules need besides the portfolios themselves.

* :class:`MarketContext` — the as-of-day :class:`~portfolio_sim.market.state.MarketState` (prices
  and the risk_score / rating / status **in force on day t**) plus the B4 covariance estimated
  from history up to t. Built once per day and shared by all accounts.
* :class:`AccountContext` — per-account facts that live outside the portfolio: month-to-date
  purchases and sales (B5) and accepted withdrawal requests not yet paid (H5).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from portfolio_sim.domain import Client, LiquidityNeed, NonNegMoney, to_money
from portfolio_sim.domain.money import ZERO
from portfolio_sim.market.state import MarketState, PriceHistory

from .config import ComplianceConfig
from .risk_model import Covariance, estimate_covariance


@dataclass(frozen=True, eq=False)
class MarketContext:
    """Everything market-side a rule may read on day ``state.day``."""

    state: MarketState
    covariance: Covariance
    lagged_covariance: Covariance | None = None
    """The estimate as it was ``vol_trend.lag_days`` ago (data <= t; None if not configured or
    too early). Used only by the corrective planner to anticipate a rising estimate."""

    def __post_init__(self) -> None:
        missing = set(self.state.assets) - set(self.covariance.ids)
        if missing:
            raise ValueError(f"covariance missing instruments: {sorted(missing)}")

    @property
    def day(self) -> int:
        """The decision day."""
        return self.state.day

    @classmethod
    def build(
        cls, state: MarketState, history: PriceHistory, cfg: ComplianceConfig
    ) -> MarketContext:
        """Context for ``state.day``; ``history`` must end on the same day (no look-ahead)."""
        if history.day != state.day:
            raise ValueError(f"history ends on day {history.day}, state is day {state.day}")
        cov = estimate_covariance(history, state.assets, cfg.risk_model, cfg.days_per_year)
        lagged = None
        if cfg.vol_trend is not None and history.day >= cfg.vol_trend.lag_days:
            lagged = estimate_covariance(history.upto(history.day - cfg.vol_trend.lag_days),
                                         state.assets, cfg.risk_model, cfg.days_per_year)
        return cls(state=state, covariance=cov, lagged_covariance=lagged)


class AccountContext(BaseModel):
    """Per-account inputs that are not part of the Portfolio."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    month_buy_notional: NonNegMoney = ZERO
    """Non-forced purchases already executed this turnover month (from the ledger)."""
    month_sell_notional: NonNegMoney = ZERO
    """Non-forced sales already executed this turnover month (from the ledger)."""
    pending_withdrawals: tuple[LiquidityNeed, ...] = ()
    """Accepted withdrawal requests not yet paid; ``day`` is the due day."""


def reserve_required(
    client: Client, day: int, account: AccountContext, cfg: ComplianceConfig
) -> Decimal:
    """H5 reserve: IPS liquidity needs + pending requests due in ``[day, day + horizon]``."""
    horizon = cfg.reserve_horizon_days
    ips_part = client.ips.reserve_required(day, horizon)
    pending = sum(
        (w.amount for w in account.pending_withdrawals if day <= w.day <= day + horizon), ZERO
    )
    return to_money(ips_part + pending)
