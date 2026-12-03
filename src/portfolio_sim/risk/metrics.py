"""Projected risk metrics of a proposal (deterministic; analytics floats, Decimal for money).

Uses exactly the same building blocks as the compliance rules so the Risk Officer and the gate
measure the same thing: the cost-free valuation projection, the day-t covariance (data <= t) for
volatility (B4), and the B5 definition of monthly turnover.
"""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from portfolio_sim.compliance.config import ComplianceConfig
from portfolio_sim.compliance.context import AccountContext, MarketContext
from portfolio_sim.compliance.projection import (
    ProjectedState,
    batch_notional,
    instrument_weights,
    project,
)
from portfolio_sim.compliance.risk_model import portfolio_volatility
from portfolio_sim.compliance.rules import deltas
from portfolio_sim.domain import Order
from portfolio_sim.domain.money import ZERO


class RiskMetrics(BaseModel):
    """Metrics of the account state projected after a batch of orders."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    volatility: float
    """Annualised portfolio volatility after the batch."""
    month_turnover: Decimal
    """B5 measure after the batch: min(month buys, month sells) / total value."""
    gross_notional: Decimal
    """Sum of |order value| at the day-t close."""


def month_turnover(before: ProjectedState, after: ProjectedState, market: MarketContext,
                   account: AccountContext) -> Decimal:
    """Month-to-date turnover including the move ``before -> after`` (rule B5's definition)."""
    close = market.state.close
    buys = sells = ZERO
    for iid, d in deltas(before, after).items():
        if d > 0:
            buys += close[iid] * d
        else:
            sells += close[iid] * -d
    traded = min(account.month_buy_notional + buys, account.month_sell_notional + sells)
    total = before.valuation.total
    return traded / total if total > ZERO else ZERO


def projected_metrics(
    orders: Iterable[Order],
    before: ProjectedState,
    market: MarketContext,
    account: AccountContext,
    config: ComplianceConfig,
) -> RiskMetrics:
    """Risk metrics of ``before`` after ``orders`` (sells first, at the day-t close)."""
    batch = list(orders)
    after = project(before, batch, market.state, config)
    vol = portfolio_volatility(instrument_weights(after.valuation), market.covariance)
    return RiskMetrics(
        volatility=vol,
        month_turnover=month_turnover(before, after, market, account),
        gross_notional=batch_notional(batch, market.state),
    )
