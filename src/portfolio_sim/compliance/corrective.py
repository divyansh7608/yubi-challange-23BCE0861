"""Deterministic corrective-order builder used by the ComplianceMonitor.

Forced orders get **no** special treatment from the gate except the B5 turnover waiver, so a cure
must not create or worsen any other breach. The builder therefore plans value moves on an exact
working copy of the portfolio (at the day-t close) in priority order, reinvesting proceeds so the
asset-class bands stay put, and only then converts the net value change per instrument into one
order per instrument (so G4 "both sides" can never trigger):

1. **H1/H2** (holding excluded or above the client's risk ceiling): sell the whole position;
   reinvest the proceeds in the same class up to its target, the rest into underweight classes.
2. **H5** (cash below the withdrawal reserve): sell **pro-rata** across all tradable positions.
   Selling the same fraction of everything is exactly neutral for the earmarked B3 weights and
   only lowers issuer/sector weights and volatility. The amount includes the price buffer, costs
   and the cure margin.
3. **B1/B2** (issuer/sector over the limit): sell the excess down to ``limit - cure_margin``,
   largest position first; reinvest in the same class, avoiding that issuer/sector.
4. **B3**: class over max -> sell the excess pro-rata (or, for CASH, spend it) and allocate to
   classes below target. Class under min -> buy eligible instruments in that class, funded by cash
   above the cash target, then by classes above target.
5. **B4** (volatility over the ceiling): shift a fraction of the highest-volatility class into the
   lowest-volatility class with room, choosing the smallest fraction on a fixed grid that reaches
   ``ceiling * (1 - cure_margin)`` (best effort = the largest fraction).

Buys pick eligible instruments (ACTIVE, risk_score within the client's ceiling, not excluded)
sorted by (risk_score, current issuer weight, id) and stay within issuer/sector/class headroom.
Positions in SUSPENDED instruments are never traded. Whatever this plans, the gate checks it like
any other batch; if the IPS makes a complete cure impossible (e.g. a crisis volatility ceiling vs
the equity band minimum) the improving part is approved and the breach stays open and reported.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from portfolio_sim.domain import Asset, AssetClass, AssetStatus, Client, Order, Side, from_float
from portfolio_sim.domain.money import BPS_DIVISOR, ONE, ZERO

from .projection import (
    ProjectedState,
    Valuation,
    class_weights,
    earmarked_amount,
    instrument_weights,
)
from .risk_model import portfolio_volatility
from .rules import RuleContext

_B4_GRID = tuple(Decimal(k) / 10 for k in range(1, 11))


class _Working:
    """Exact, mutable working copy of positions and cash at the day-t close."""

    def __init__(self, cash: Decimal, values: Mapping[str, Decimal]) -> None:
        self.cash = cash
        self.values = {k: v for k, v in values.items() if v > ZERO}
        self.delta: dict[str, Decimal] = defaultdict(lambda: ZERO)
        self.reasons: dict[str, list[str]] = defaultdict(list)

    def copy(self) -> _Working:
        w = _Working(self.cash, self.values)
        w.delta = defaultdict(lambda: ZERO, self.delta)
        w.reasons = defaultdict(list, {k: list(v) for k, v in self.reasons.items()})
        return w

    def valuation(self) -> Valuation:
        return Valuation(cash=self.cash, values=dict(self.values))

    @property
    def total(self) -> Decimal:
        return self.cash + sum(self.values.values(), ZERO)

    def sell(self, iid: str, amount: Decimal, why: str) -> Decimal:
        amt = min(amount, self.values.get(iid, ZERO))
        if amt <= ZERO:
            return ZERO
        self.values[iid] -= amt
        if self.values[iid] <= ZERO:
            del self.values[iid]
        self.cash += amt
        self.delta[iid] -= amt
        self.reasons[iid].append(why)
        return amt

    def buy(self, iid: str, amount: Decimal, why: str) -> Decimal:
        amt = min(amount, self.cash)
        if amt <= ZERO:
            return ZERO
        self.values[iid] = self.values.get(iid, ZERO) + amt
        self.cash -= amt
        self.delta[iid] += amt
        self.reasons[iid].append(why)
        return amt


class CorrectivePlanner:
    """Plans forced corrective orders for one client on one day (see module doc)."""

    def __init__(self, state: ProjectedState, client: Client, ctx: RuleContext) -> None:
        self.client = client
        self.ctx = ctx
        self.assets: Mapping[str, Asset] = ctx.market.state.assets
        self.prices = ctx.market.state.close
        self.ips = client.ips
        self.margin = ctx.config.cure_margin
        self.exempt = ctx.config.concentration_exempt_sectors
        self.held_qty = dict(state.quantities)
        self.w = _Working(state.valuation.cash, state.valuation.values)

    # --- eligibility & headroom -----------------------------------------------------------

    def _tradable(self, iid: str) -> bool:
        return self.assets[iid].status is not AssetStatus.SUSPENDED

    def _eligible_buy(self, a: Asset) -> bool:
        ips = self.ips
        return (
            a.status is AssetStatus.ACTIVE
            and a.risk_score <= self.client.max_risk_score
            and a.sector not in ips.excluded_sectors
            and a.id not in ips.excluded_instruments
        )

    def _group_value(self, w: _Working, pred: Callable[[Asset], bool]) -> Decimal:
        return sum((v for i, v in w.values.items() if pred(self.assets[i])), ZERO)

    def _investable(self, w: _Working) -> Decimal:
        return w.total - earmarked_amount(w.valuation(), self.ctx.reserve)

    def _class_weights(self, w: _Working) -> dict[AssetClass, Decimal]:
        return class_weights(w.valuation(), self.assets, self.ctx.reserve)

    def _class_value(self, w: _Working, cls: AssetClass) -> Decimal:
        if cls is AssetClass.CASH:
            cash_ex = w.cash - earmarked_amount(w.valuation(), self.ctx.reserve)
            return cash_ex + self._group_value(w, lambda a: a.asset_class is cls)
        return self._group_value(w, lambda a: a.asset_class is cls)

    def _headroom(self, w: _Working, a: Asset) -> Decimal:
        total, investable = w.total, self._investable(w)
        room = (self.ips.bands[a.asset_class].max - self.margin) * investable
        room -= self._class_value(w, a.asset_class)
        if a.sector not in self.exempt:
            issuer = (self.ips.max_issuer_weight - self.margin) * total
            issuer -= self._group_value(
                w, lambda x: x.issuer == a.issuer and x.sector not in self.exempt)
            sector = (self.ips.max_sector_weight - self.margin) * total
            sector -= self._group_value(w, lambda x: x.sector == a.sector)
            room = min(room, issuer, sector)
        return max(room, ZERO)

    # --- building blocks --------------------------------------------------------------------

    def _buy_into_class(
        self, w: _Working, cls: AssetClass, amount: Decimal, why: str,
        skip_issuer: str | None = None, skip_sector: str | None = None,
    ) -> Decimal:
        """Spend up to ``amount`` on eligible instruments of ``cls`` within headroom."""
        if cls is AssetClass.CASH or amount <= ZERO:
            return ZERO  # cash simply stays cash
        total = w.total

        def rank(a: Asset) -> tuple[int, Decimal, str]:
            issuer_value = self._group_value(w, lambda x: x.issuer == a.issuer)
            return a.risk_score, issuer_value / total if total > ZERO else ZERO, a.id

        cands = sorted(
            (a for a in self.assets.values()
             if a.asset_class is cls and self._eligible_buy(a)
             and a.issuer != skip_issuer and a.sector != skip_sector),
            key=rank,
        )
        spent = ZERO
        for a in cands:
            left = amount - spent
            if left <= ZERO:
                break
            spent += w.buy(a.id, min(left, self._headroom(w, a)), why)
        return spent

    def _allocate_underweight(
        self, w: _Working, amount: Decimal, why: str, exclude: frozenset[AssetClass] = frozenset()
    ) -> Decimal:
        """Spend up to ``amount`` on non-cash classes below target, biggest shortfall first."""
        weights = self._class_weights(w)
        if not weights:
            return ZERO
        investable = self._investable(w)
        gaps = sorted(
            ((self.ips.bands[c].target - weights[c], c) for c in AssetClass
             if c is not AssetClass.CASH and c not in exclude),
            key=lambda g: (-g[0], list(AssetClass).index(g[1])),
        )
        spent = ZERO
        for gap, cls in gaps:
            if gap <= ZERO or spent >= amount:
                break
            spent += self._buy_into_class(w, cls, min(amount - spent, gap * investable), why)
        return spent

    def _reinvest(
        self, w: _Working, cls: AssetClass, amount: Decimal, why: str,
        skip_issuer: str | None = None, skip_sector: str | None = None,
    ) -> None:
        """Proceeds of a sale in ``cls``: back into ``cls`` up to its target, rest underweight."""
        weights = self._class_weights(w)
        if weights:
            gap = (self.ips.bands[cls].target - weights[cls]) * self._investable(w)
            amount -= self._buy_into_class(
                w, cls, min(amount, max(gap, ZERO)), why, skip_issuer, skip_sector)
        self._allocate_underweight(w, amount, why, exclude=frozenset({cls}))

    def _sell_pro_rata(self, w: _Working, iids: list[str], amount: Decimal, why: str) -> Decimal:
        pool = [i for i in sorted(iids) if i in w.values and self._tradable(i)]
        base = sum((w.values[i] for i in pool), ZERO)
        if base <= ZERO or amount <= ZERO:
            return ZERO
        frac = min(ONE, amount / base)
        return sum((w.sell(i, w.values[i] * frac, why) for i in pool), ZERO)

    # --- cure steps -------------------------------------------------------------------------

    def _cure_holdings(self, w: _Working) -> None:
        ips = self.ips
        for iid in sorted(w.values):
            a = self.assets[iid]
            excluded = iid in ips.excluded_instruments or a.sector in ips.excluded_sectors
            over_risk = a.risk_score > self.client.max_risk_score
            if (excluded or over_risk) and self._tradable(iid):
                why = "H1 excluded holding" if excluded else "H2 holding above risk ceiling"
                self._reinvest(w, a.asset_class, w.sell(iid, w.values[iid], why), why)

    def _cure_reserve(self, w: _Working) -> None:
        shortfall = self.ctx.reserve - w.cash
        if shortfall <= ZERO:
            return
        cfg = self.ctx.config
        gross_up = ONE + cfg.price_buffer + cfg.execution.total_bps / BPS_DIVISOR + self.margin
        self._sell_pro_rata(w, list(w.values), shortfall * gross_up, "H5 cash reserve")

    def _cure_concentration(self, w: _Working, by_issuer: bool) -> None:
        limit = self.ips.max_issuer_weight if by_issuer else self.ips.max_sector_weight
        rule = "B1 issuer" if by_issuer else "B2 sector"
        key_of = (lambda a: a.issuer) if by_issuer else (lambda a: a.sector)
        keys = sorted({key_of(self.assets[i]) for i in w.values
                       if self.assets[i].sector not in self.exempt})
        for key in keys:
            total = w.total
            members = [i for i in w.values if key_of(self.assets[i]) == key
                       and self.assets[i].sector not in self.exempt]
            value = sum((w.values[i] for i in members), ZERO)
            if total <= ZERO or value / total <= limit:
                continue
            excess = value - (limit - self.margin) * total
            why = f"{rule} {key} over limit"
            for iid in sorted(members, key=lambda i: (-w.values[i], i)):
                if excess <= ZERO:
                    break
                if not self._tradable(iid):
                    continue
                sold = w.sell(iid, excess, why)
                excess -= sold
                a = self.assets[iid]
                self._reinvest(
                    w, a.asset_class, sold, why,
                    skip_issuer=a.issuer if by_issuer else None,
                    skip_sector=None if by_issuer else a.sector,
                )

    def _cure_bands(self, w: _Working) -> None:
        bands = self.ips.bands
        for cls in AssetClass:
            weights = self._class_weights(w)
            if not weights or weights[cls] <= bands[cls].max:
                continue
            why = f"B3 {cls} over max"
            excess = (weights[cls] - (bands[cls].max - self.margin)) * self._investable(w)
            if cls is AssetClass.CASH:
                self._allocate_underweight(w, excess, why)
            else:
                members = [i for i in w.values if self.assets[i].asset_class is cls]
                sold = self._sell_pro_rata(w, members, excess, why)
                self._allocate_underweight(w, sold, why, exclude=frozenset({cls}))
        for cls in AssetClass:
            weights = self._class_weights(w)
            if not weights or weights[cls] >= bands[cls].min:
                continue
            why = f"B3 {cls} under min"
            investable = self._investable(w)
            deficit = ((bands[cls].min + self.margin) - weights[cls]) * investable
            cash_free = (weights[AssetClass.CASH] - bands[AssetClass.CASH].target) * investable
            need = deficit if cls is AssetClass.CASH else deficit - max(cash_free, ZERO)
            for donor in sorted(
                (c for c in AssetClass if c is not cls and c is not AssetClass.CASH),
                key=lambda c: (-(weights[c] - bands[c].target), list(AssetClass).index(c)),
            ):
                if need <= ZERO:
                    break
                over = (weights[donor] - bands[donor].target) * investable
                if over <= ZERO:
                    continue
                members = [i for i in w.values if self.assets[i].asset_class is donor]
                need -= self._sell_pro_rata(w, members, min(need, over), why)
            self._buy_into_class(w, cls, deficit, why)

    def _volatility(self, w: _Working) -> float:
        return portfolio_volatility(instrument_weights(w.valuation()), self.ctx.market.covariance)

    def _cure_volatility(self) -> None:
        ceiling = self.ips.max_portfolio_volatility
        if from_float(self._volatility(self.w)) <= ceiling:
            return
        target = float(ceiling * (ONE - self.margin))
        cov = self.ctx.market.covariance
        held = [c for c in AssetClass if c is not AssetClass.CASH
                and any(self.assets[i].asset_class is c for i in self.w.values)]
        if not held:
            return

        def class_var(c: AssetClass) -> float:
            ids = [i for i in self.assets if self.assets[i].asset_class is c]
            return max(float(cov.matrix[cov.index(i), cov.index(i)]) for i in ids)

        source = max(held, key=lambda c: (class_var(c), -list(AssetClass).index(c)))
        sinks = sorted((c for c in AssetClass if c is not AssetClass.CASH and c is not source),
                       key=lambda c: (class_var(c), list(AssetClass).index(c)))
        why = f"B4 volatility over ceiling (shift out of {source})"
        weights = self._class_weights(self.w)
        if not weights:
            return
        # Never push the source class below its band minimum (+ margin): that would be a new
        # B3 breach and the gate would refuse the batch.
        floor = self.ips.bands[source].min + self.margin
        max_shift = max(ZERO, (weights[source] - floor) * self._investable(self.w))
        best: _Working | None = None
        for f in _B4_GRID:
            trial = self._shift(source, sinks, f * max_shift, why)
            best = trial
            if self._volatility(trial) <= target:
                break
        if best is not None:
            self.w = best

    def _shift(
        self, source: AssetClass, sinks: Sequence[AssetClass], amount: Decimal, why: str
    ) -> _Working:
        """Sell ``amount`` of ``source`` pro-rata and buy ``sinks`` with it, selling only what the
        sinks can absorb (unspent proceeds would push cash over its band max)."""
        for _ in range(2):
            trial = self.w.copy()
            members = [i for i in trial.values if self.assets[i].asset_class is source]
            sold = self._sell_pro_rata(trial, members, amount, why)
            bought = ZERO
            for sink in sinks:
                bought += self._buy_into_class(trial, sink, sold - bought, why)
            if sold - bought <= ONE:  # absorbed (within a rupee)
                return trial
            amount = bought  # retry selling only what the sinks took
        return trial

    # --- entry point ------------------------------------------------------------------------

    def plan(self) -> _Working:
        """Run every cure step in priority order on the working copy."""
        self._cure_holdings(self.w)
        self._cure_reserve(self.w)
        self._cure_concentration(self.w, by_issuer=True)
        self._cure_concentration(self.w, by_issuer=False)
        self._cure_bands(self.w)
        self._cure_volatility()
        return self.w


def corrective_orders(state: ProjectedState, client: Client, ctx: RuleContext) -> list[Order]:
    """Forced orders (``source="monitor"``) that move the portfolio toward compliance."""
    planner = CorrectivePlanner(state, client, ctx)
    w = planner.plan()
    day = ctx.market.day
    orders: list[Order] = []
    for iid in sorted(w.delta):
        dv = w.delta[iid]
        price = planner.prices[iid]
        if dv < ZERO:
            qty = int((-dv / price).to_integral_value(rounding=ROUND_CEILING))
            qty = min(qty, planner.held_qty.get(iid, 0))
            side = Side.SELL
        else:
            qty = int((dv / price).to_integral_value(rounding=ROUND_FLOOR))
            side = Side.BUY
        if qty <= 0:
            continue
        orders.append(Order(
            order_id=f"FRC-{client.client_id}-{day:04d}-{len(orders) + 1:03d}",
            client_id=client.client_id,
            instrument_id=iid,
            side=side,
            quantity=qty,
            decision_day=day,
            source="monitor",
            forced=True,
            reason="; ".join(dict.fromkeys(w.reasons[iid])),
        ))
    return orders
