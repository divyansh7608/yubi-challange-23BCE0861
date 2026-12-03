"""Shared helpers for execution tests."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from functools import cache
from itertools import count

from portfolio_sim.compliance import ExecutionCostConfig
from portfolio_sim.domain import ApprovedOrder, Asset, AssetStatus, Order, Side
from portfolio_sim.execution import ExecutionEngine, Ledger, load_execution_config
from portfolio_sim.market import MarketState
from tests.unit.client_factories import SIM_YAML
from tests.unit.market_factories import universe

D = Decimal


@cache
def costs() -> ExecutionCostConfig:
    """Shipped execution cost config."""
    return load_execution_config(SIM_YAML)


class PermissiveVerifier:
    """Test double that vouches for every ApprovedOrder.

    Lets hostile orders (oversized buys, sells above the holding, buys of suspended instruments)
    reach the engine, so the engine's own fill-time checks are exercised directly.
    """

    def verify(self, approved: ApprovedOrder) -> bool:
        """Always True."""
        return True


def permissive_engine() -> ExecutionEngine:
    """Engine with a permissive verifier and a fresh ledger."""
    return ExecutionEngine(PermissiveVerifier(), Ledger(), costs())


_IDS = count(1)


def approval(
    iid: str,
    side: Side | str,
    qty: int,
    *,
    day: int,
    client_id: str = "C1",
    oid: str | None = None,
    aid: str | None = None,
) -> ApprovedOrder:
    """A hand-made ApprovedOrder (only meaningful with a permissive verifier)."""
    n = next(_IDS)
    order = Order(order_id=oid or f"O{n:06d}", client_id=client_id, instrument_id=iid,
                  side=Side(side), quantity=qty, decision_day=day, source="test")
    return ApprovedOrder(order=order, approval_id=aid or f"APR-T-{n:06d}", approved_day=day)


def market_state(
    day: int,
    open_: Mapping[str, Decimal] | None = None,
    close: Mapping[str, Decimal] | None = None,
    status: Mapping[str, AssetStatus] | None = None,
    ids: tuple[str, ...] | None = None,
) -> MarketState:
    """A MarketState over the shipped universe (or ``ids``), default price 100."""
    assets: dict[str, Asset] = {}
    for iid, a in universe().assets.items():
        if ids is not None and iid not in ids:
            continue
        if status and iid in status:
            a = Asset.model_validate({**a.model_dump(), "status": status[iid]})
        assets[iid] = a
    op = {i: (open_ or {}).get(i, D(100)) for i in assets}
    cl = {i: (close or {}).get(i, D(100)) for i in assets}
    return MarketState(day=day, assets=assets, open=op, close=cl)
