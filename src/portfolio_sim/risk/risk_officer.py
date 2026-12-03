"""Risk Officer: deterministic plain code (no backend, no LLM) between the PM and the gate.

It keeps proposals inside a *risk budget* that is tighter than the hard IPS limits, so the gate
rarely has to repair anything. It can only shrink: every output order is an input order with the
same id, side and instrument and quantity ``floor(q * s)`` for one common scale ``s`` in [0, 1]
(orders scaled to 0 are dropped). It never adds an order, raises a quantity or flips a side. It is
not a compliance control — the ComplianceGate still checks everything that comes out.

The *whole* proposal is scaled (sells and buys together), never one side only: scaling only buys
would turn a balanced rebalance into a net sale that piles up cash (a cash-band breach), and
scaling only sells would overdraw cash. Scaling everything keeps the PM's mix and moves the
portfolio along the straight line from "no trade" (s = 0) to "full proposal" (s = 1):

1. **Volatility budget** — budget = ``vol_budget_fraction x IPS ceiling``. Only if the proposal
   ends above budget *and* above today's volatility (i.e. it adds risk) is it scaled, to the largest
   s with ``vol(s) <= max(budget, vol(0))``. A de-risking proposal is never cut. ``vol(s)`` =
   sqrt(w(s)' S w(s)) with w affine in s is convex, so the passing set is an interval [0, b].
2. **Turnover budget** — budget = ``turnover_budget_fraction x IPS cap`` (rule B5's measure). If
   exceeded, the largest s with ``turnover(s) <= max(budget, month-to-date)``; turnover is
   non-decreasing in s, so again an interval [0, b].

The final scale is the smaller of the two, which satisfies both (each passing set is [0, b]).
Bisection runs ``search_steps`` times.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict

from portfolio_sim.agents.config import RiskOfficerConfig
from portfolio_sim.compliance.config import ComplianceConfig
from portfolio_sim.compliance.context import AccountContext, MarketContext
from portfolio_sim.compliance.projection import state_of
from portfolio_sim.domain import Client, Order, Portfolio

from .metrics import RiskMetrics, projected_metrics


class RiskAssessment(BaseModel):
    """The Risk Officer's verdict on one proposal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    day: int
    current: RiskMetrics
    """Metrics with no trade (today's state)."""
    proposed: RiskMetrics
    """Metrics of the proposal as received."""
    adjusted: RiskMetrics
    """Metrics after scaling."""
    vol_scale: float
    turnover_scale: float
    scale: float
    """Applied scale = min(vol_scale, turnover_scale)."""
    orders: tuple[Order, ...]
    """The (possibly scaled-down) orders to send to the gate."""
    notes: tuple[str, ...] = ()


def scale_orders(orders: Sequence[Order], scale: float) -> list[Order]:
    """Orders with quantity ``floor(q * scale)`` (scale in [0, 1]); zero-quantity orders dropped."""
    if not 0.0 <= scale <= 1.0:
        raise ValueError("scale must be in [0, 1]")
    out: list[Order] = []
    for o in orders:
        q = o.quantity if scale >= 1.0 else min(o.quantity, math.floor(o.quantity * scale))
        if q > 0:
            out.append(o if q == o.quantity else o.model_copy(update={"quantity": q}))
    return out


def largest_passing(pred: Callable[[float], bool], steps: int) -> float:
    """Largest s in [0, 1] (to bisection precision) with ``pred(s)``.

    Assumes ``pred(0)`` holds and the passing set is an interval containing 0.
    """
    if pred(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        if pred(mid):
            lo = mid
        else:
            hi = mid
    return lo


class RiskOfficer:
    """Scales proposals into the risk budget (see module doc)."""

    def __init__(self, config: RiskOfficerConfig, compliance_config: ComplianceConfig) -> None:
        self._cfg = config
        self._ccfg = compliance_config

    def review(
        self,
        orders: Sequence[Order],
        portfolio: Portfolio,
        client: Client,
        market: MarketContext,
        account: AccountContext | None = None,
    ) -> RiskAssessment:
        """Assess ``orders`` for ``client`` on ``market.day`` and scale them into budget."""
        if portfolio.client_id != client.client_id:
            raise ValueError("portfolio and client do not match")
        acct = account or AccountContext()
        before = state_of(portfolio, market.state)
        steps = self._cfg.search_steps

        def metrics_at(s: float) -> RiskMetrics:
            return projected_metrics(scale_orders(orders, s), before, market, acct, self._ccfg)

        current, proposed = metrics_at(0.0), metrics_at(1.0)
        notes: list[str] = []

        vol_scale = 1.0
        vol_budget = self._cfg.vol_budget_fraction * float(client.ips.max_portfolio_volatility)
        if proposed.volatility > max(vol_budget, current.volatility):
            limit = max(vol_budget, current.volatility)
            vol_scale = largest_passing(lambda s: metrics_at(s).volatility <= limit, steps)
            notes.append(f"volatility {proposed.volatility:.4f} > budget {limit:.4f}: "
                         f"scale {vol_scale:.4f}")

        turnover_scale = 1.0
        t_budget = self._cfg.turnover_budget_fraction * client.ips.max_monthly_turnover
        t_limit = max(t_budget, current.month_turnover)
        if proposed.month_turnover > t_limit:
            turnover_scale = largest_passing(
                lambda s: metrics_at(s).month_turnover <= t_limit, steps)
            notes.append(f"turnover {proposed.month_turnover:.4f} > budget {t_limit:.4f}: "
                         f"scale {turnover_scale:.4f}")

        scale = min(vol_scale, turnover_scale)
        final = scale_orders(orders, scale)
        return RiskAssessment(
            client_id=client.client_id,
            day=market.day,
            current=current,
            proposed=proposed,
            adjusted=proposed if scale >= 1.0 else metrics_at(scale),
            vol_scale=vol_scale,
            turnover_scale=turnover_scale,
            scale=scale,
            orders=tuple(final),
            notes=tuple(notes),
        )
