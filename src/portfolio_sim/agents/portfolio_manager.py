"""Portfolio Manager agent: account state + MarketView -> rebalance *proposal* (orders).

The backend answers with target weights per instrument (one representation for every backend).
This agent — plain deterministic code — turns them into :class:`~portfolio_sim.domain.Order`
objects and sets every authority-bearing field itself: ``client_id``, ``decision_day``,
``source="portfolio_manager"`` and ``forced=False``. So no backend can create a forced order, an
order for another client or one dated in the past; and nothing here can execute anything. The
orders still go through the Risk Officer and then the ComplianceGate.

Conversion: per instrument, ``delta = target_weight * total value - current value`` at the day-t
close; quantity = floor(|delta| / close) (sells capped at the holding). Adjustments smaller than
``min_trade_value`` are skipped, except full exits. Suspended instruments are never traded.
"""

from __future__ import annotations

from decimal import ROUND_FLOOR, Decimal

from pydantic import BaseModel, ConfigDict

from portfolio_sim.agents.config import PortfolioManagerConfig
from portfolio_sim.agents.schemas import (
    InstrumentInfo,
    MarketView,
    PMRequest,
    PositionInfo,
    RebalanceDecision,
)
from portfolio_sim.backends.base import DecisionRunner, InvalidDecision
from portfolio_sim.compliance.config import ComplianceConfig
from portfolio_sim.compliance.context import AccountContext, MarketContext, reserve_required
from portfolio_sim.compliance.projection import class_weights, state_of
from portfolio_sim.domain import (
    Asset,
    AssetStatus,
    Client,
    Order,
    Portfolio,
    Side,
    from_float,
)
from portfolio_sim.domain.money import BPS_DIVISOR, ZERO

SOURCE = "portfolio_manager"


class RebalanceProposal(BaseModel):
    """The PM's proposal for one account on one day (orders are not yet approved)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client_id: str
    day: int
    decision: RebalanceDecision
    orders: tuple[Order, ...] = ()


def is_eligible(asset: Asset, client: Client) -> bool:
    """May ``client`` buy ``asset`` today (active, within risk ceiling, not excluded)?"""
    return (
        asset.is_tradable_for_buy
        and asset.risk_score <= client.max_risk_score
        and asset.sector not in client.ips.excluded_sectors
        and asset.id not in client.ips.excluded_instruments
    )


def orders_from_decision(
    decision: RebalanceDecision, request: PMRequest, min_trade_value: Decimal
) -> list[Order]:
    """Deterministic conversion of target weights into orders (see module doc)."""
    if decision.action == "hold":
        return []
    info = {i.instrument_id: i for i in request.instruments}
    held = {p.instrument_id: p.quantity for p in request.positions if p.quantity != 0}
    total = request.total_value
    planned: list[tuple[Side, str, int, str]] = []
    for iid in sorted(set(decision.target_weights) | set(held)):
        a = info[iid]
        if a.status is AssetStatus.SUSPENDED:
            continue
        qty_held = held.get(iid, 0)
        weight = decision.target_weights.get(iid, 0.0)
        target_value = from_float(weight) * total
        delta = target_value - a.close * qty_held
        full_exit = target_value <= ZERO and qty_held > 0
        if not full_exit and abs(delta) < min_trade_value:
            continue
        qty = int((abs(delta) / a.close).to_integral_value(rounding=ROUND_FLOOR))
        if delta < ZERO:
            side, qty = Side.SELL, min(qty, max(qty_held, 0))
        else:
            side = Side.BUY
        if qty > 0:
            planned.append((side, iid, qty, f"target weight {weight:.4f}"))
    planned.sort(key=lambda p: (p[0] is not Side.SELL, p[1]))
    return [
        Order(
            order_id=f"PM-{request.client_id}-{request.day:04d}-{n:03d}",
            client_id=request.client_id,
            instrument_id=iid,
            side=side,
            quantity=qty,
            decision_day=request.day,
            source=SOURCE,
            forced=False,
            reason=reason,
        )
        for n, (side, iid, qty, reason) in enumerate(planned, start=1)
    ]


class PortfolioManager:
    """Builds a :class:`PMRequest`, asks the backend, converts the answer into orders."""

    def __init__(
        self,
        runner: DecisionRunner,
        config: PortfolioManagerConfig,
        compliance_config: ComplianceConfig,
    ) -> None:
        self._runner = runner
        self._cfg = config
        self._ccfg = compliance_config

    def build_request(
        self,
        client: Client,
        portfolio: Portfolio,
        market: MarketContext,
        view: MarketView,
        account: AccountContext | None = None,
        trigger: str = "scheduled",
    ) -> PMRequest:
        """The request for ``client`` on ``market.day`` (day-t data only)."""
        if portfolio.client_id != client.client_id:
            raise ValueError("portfolio and client do not match")
        account = account or AccountContext()
        state = market.state
        valuation = state_of(portfolio, state).valuation
        reserve = reserve_required(client, state.day, account, self._ccfg)
        positions = tuple(
            PositionInfo(instrument_id=iid, quantity=h.quantity,
                         value=valuation.values.get(iid, ZERO))
            for iid, h in sorted(portfolio.holdings.items()) if h.quantity != 0
        )
        instruments = tuple(
            InstrumentInfo(
                instrument_id=a.id, asset_class=a.asset_class, sector=a.sector, issuer=a.issuer,
                risk_score=a.risk_score, status=a.status, close=state.close[a.id],
                eligible=is_eligible(a, client),
            )
            for a in sorted(state.assets.values(), key=lambda x: x.id)
        )
        cost = self._ccfg.price_buffer + self._ccfg.execution.total_bps / BPS_DIVISOR
        return PMRequest(
            day=state.day,
            client_id=client.client_id,
            risk_profile=client.risk_profile,
            max_risk_score=client.max_risk_score,
            ips=client.ips,
            trigger=trigger,
            cash=portfolio.cash,
            total_value=valuation.total,
            reserve=reserve,
            positions=positions,
            class_weights=class_weights(valuation, state.assets, reserve),
            instruments=instruments,
            view=view,
            exempt_sectors=self._ccfg.concentration_exempt_sectors,
            cost_fraction=cost,
        )

    def propose(
        self,
        client: Client,
        portfolio: Portfolio,
        market: MarketContext,
        view: MarketView,
        account: AccountContext | None = None,
        trigger: str = "scheduled",
    ) -> RebalanceProposal:
        """A rebalance proposal (possibly empty) for ``client`` on ``market.day``."""
        request = self.build_request(client, portfolio, market, view, account, trigger)
        known = {i.instrument_id for i in request.instruments}

        def check(decision: RebalanceDecision) -> None:
            unknown = sorted(set(decision.target_weights) - known)
            if unknown:
                raise InvalidDecision(f"target weights for unknown instruments {unknown}")

        decision = self._runner.run(request, RebalanceDecision, check)
        orders = orders_from_decision(decision, request, self._cfg.min_trade_value)
        return RebalanceProposal(client_id=client.client_id, day=request.day,
                                 decision=decision, orders=tuple(orders))
