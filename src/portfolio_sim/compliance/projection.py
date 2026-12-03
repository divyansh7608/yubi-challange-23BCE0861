"""Project a batch of orders onto a portfolio, and measure the projected state.

Two projections of the same batch, each fit for its purpose:

* **Cash projection** (``ProjectedState.cash`` / ``quantities``) — for the cash and quantity rules
  H3/H4/H5. Conservative: fills happen at the unknown t+1 open, so buys are priced at
  ``close * (1 + price_buffer)`` and sells at ``close * (1 - price_buffer)``, and every trade pays
  ``cost_bps + slippage_bps``. Rounded to the paisa like the ledger.
* **Valuation projection** (``ProjectedState.valuation``) — for the band rules B1-B5. Cost-free, at
  the day-t close, with **exact** (unrounded) Decimal values ``price * quantity``. Trading at the
  close moves value between cash and a position without changing the total, so the total ``T`` is
  conserved exactly: a key no order touches keeps exactly the same weight. (With costs or paisa
  rounding, every trade would shrink ``T`` slightly, nudge every other weight up and block
  legitimate cures while some other key is already in breach. The few-bps weight drift that costs
  really cause is treated as passive drift, watched by the monitor.)

Sells are applied before buys (:func:`canonical_order`), so proceeds of a sale can fund a buy in the
same batch, and a batch is always projected as a whole: two orders that pass individually but
breach together are seen together.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from portfolio_sim.domain import Asset, AssetClass, Order, Portfolio, Side, bps_cost, to_money
from portfolio_sim.domain.money import ONE, ZERO
from portfolio_sim.market.state import MarketState

from .config import ComplianceConfig


@dataclass(frozen=True, eq=False)
class Valuation:
    """Exact (unrounded) valuation at one set of prices."""

    cash: Decimal
    values: Mapping[str, Decimal]
    """Value of each non-zero position (negative if the position is short)."""

    @property
    def total(self) -> Decimal:
        """Cash plus all position values."""
        return self.cash + sum(self.values.values(), ZERO)


@dataclass(frozen=True, eq=False)
class ProjectedState:
    """A real or projected account state as the rules see it."""

    cash: Decimal
    """Paisa cash after costs and price buffer (cash projection)."""
    quantities: Mapping[str, int]
    """Units per instrument (non-zero entries only)."""
    valuation: Valuation
    """Exact, cost-free valuation at the day-t close (valuation projection)."""

    def quantity(self, instrument_id: str) -> int:
        """Units of ``instrument_id`` (0 if none)."""
        return self.quantities.get(instrument_id, 0)


def value_exact(cash: Decimal, quantities: Mapping[str, int], prices: Mapping[str, Decimal]
                ) -> Valuation:
    """Exact valuation; raises ValueError if a held instrument has no price."""
    values: dict[str, Decimal] = {}
    for iid, q in quantities.items():
        if q == 0:
            continue
        if iid not in prices:
            raise ValueError(f"no price for held instrument {iid!r}")
        values[iid] = prices[iid] * q
    return Valuation(cash=cash, values=values)


def state_of(portfolio: Portfolio, market: MarketState) -> ProjectedState:
    """The rules' view of an actual portfolio at day-t close prices."""
    qty = {iid: h.quantity for iid, h in portfolio.holdings.items() if h.quantity != 0}
    return ProjectedState(
        cash=portfolio.cash, quantities=qty, valuation=value_exact(portfolio.cash, qty, market.close)
    )


def canonical_order(orders: Iterable[Order]) -> list[Order]:
    """Sells before buys; then by instrument id, order id and quantity. Input order is irrelevant."""
    return sorted(
        orders,
        key=lambda o: (o.side is not Side.SELL, o.instrument_id, o.order_id, o.quantity),
    )


def project(
    before: ProjectedState,
    orders: Iterable[Order],
    market: MarketState,
    cfg: ComplianceConfig,
) -> ProjectedState:
    """Apply ``orders`` (sells first) to ``before``. Every instrument must have a price."""
    buffer, bps = cfg.price_buffer, cfg.execution.total_bps
    cash = before.cash
    vcash = before.valuation.cash
    qty = dict(before.quantities)
    values = dict(before.valuation.values)
    for o in canonical_order(orders):
        close = market.close[o.instrument_id]
        exact = close * o.quantity
        if o.side is Side.SELL:
            notional = to_money(close * (ONE - buffer) * o.quantity)
            cash = cash + notional - bps_cost(notional, bps)
            qty[o.instrument_id] = qty.get(o.instrument_id, 0) - o.quantity
            values[o.instrument_id] = values.get(o.instrument_id, ZERO) - exact
            vcash += exact
        else:
            notional = to_money(close * (ONE + buffer) * o.quantity)
            cash = cash - notional - bps_cost(notional, bps)
            qty[o.instrument_id] = qty.get(o.instrument_id, 0) + o.quantity
            values[o.instrument_id] = values.get(o.instrument_id, ZERO) + exact
            vcash -= exact
    qty = {k: v for k, v in qty.items() if v != 0}
    values = {k: v for k, v in values.items() if k in qty}
    return ProjectedState(cash=cash, quantities=qty, valuation=Valuation(cash=vcash, values=values))


def batch_notional(orders: Iterable[Order], market: MarketState) -> Decimal:
    """Gross traded notional at the day-t close (exact)."""
    return sum((market.close[o.instrument_id] * o.quantity for o in orders), ZERO)


# --- weights ------------------------------------------------------------------------------


def _grouped(
    val: Valuation,
    assets: Mapping[str, Asset],
    key: Callable[[Asset], str],
    exempt_sectors: Collection[str],
) -> dict[str, Decimal]:
    total = val.total
    if total <= ZERO:
        return {}
    sums: dict[str, Decimal] = {}
    for iid, v in val.values.items():
        a = assets[iid]
        if a.sector in exempt_sectors:
            continue
        k = key(a)
        sums[k] = sums.get(k, ZERO) + v
    return {k: s / total for k, s in sums.items()}


def issuer_weights(
    val: Valuation, assets: Mapping[str, Asset], exempt_sectors: Collection[str]
) -> dict[str, Decimal]:
    """Weight per issuer of positions outside exempt sectors (B1). Empty if total <= 0."""
    return _grouped(val, assets, lambda a: a.issuer, exempt_sectors)


def sector_weights(
    val: Valuation, assets: Mapping[str, Asset], exempt_sectors: Collection[str]
) -> dict[str, Decimal]:
    """Weight per non-exempt sector (B2). Empty if total <= 0."""
    return _grouped(val, assets, lambda a: a.sector, exempt_sectors)


def earmarked_amount(val: Valuation, reserve: Decimal) -> Decimal:
    """Cash set aside for the H5 reserve: ``min(reserve, max(cash, 0))``."""
    return min(reserve, max(val.cash, ZERO))


def class_weights(
    val: Valuation, assets: Mapping[str, Asset], reserve: Decimal
) -> dict[AssetClass, Decimal]:
    """Weight per asset class with the H5 reserve earmarked (B3).

    The earmarked cash is removed from both the CASH numerator and the total, so holding the
    legally required reserve never counts against the cash band. Uninvested cash counts as CASH.
    Every class is a key; empty if the investable total is <= 0.
    """
    earmarked = earmarked_amount(val, reserve)
    investable = val.total - earmarked
    if investable <= ZERO:
        return {}
    sums = dict.fromkeys(AssetClass, ZERO)
    sums[AssetClass.CASH] = val.cash - earmarked
    for iid, v in val.values.items():
        sums[assets[iid].asset_class] += v
    return {cls: s / investable for cls, s in sums.items()}


def instrument_weights(val: Valuation) -> dict[str, float]:
    """Float weight of each position in the total (for B4). Empty if total <= 0."""
    total = val.total
    if total <= ZERO:
        return {}
    return {iid: float(v / total) for iid, v in val.values.items()}
