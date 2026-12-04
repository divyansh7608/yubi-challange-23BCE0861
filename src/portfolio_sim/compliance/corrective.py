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
   classes below target (skipped if that would push volatility over
   ``max(ceiling * (1 - cure_margin), current vol)``). Whatever would still leave cash over its
   band goes into the least volatile classes, up to their band maximum.
   A cash-class excess held in a liquid fund is redeemed first. Class under min -> buy eligible
   instruments in that class, funded by cash above the cash target, then by classes above target;
   if their issuers' room is used up by holdings in other classes, those are swapped to other
   issuers first. Under the IPS precedence policy
   (``risk_ceiling_overrides_class_min``) the refill stops where volatility would exceed that same
   limit: the risk ceiling wins. Before capping, it makes room by rotating within classes to less
   volatile instruments; a capped refill is recorded in :attr:`CorrectivePlanner.conflicts`.
5. **B4** (volatility over the ceiling): shift a fraction of the highest-volatility class into the
   lowest-volatility classes with room (CASH included: proceeds kept as cash up to its band max),
   choosing the smallest fraction on a fixed grid that reaches the target
   ``ceiling * (1 - cure_margin - trend margin)`` (best effort = the largest fraction). The trend
   margin (``compliance.vol_trend``) grows with the recent rise of the volatility estimate. The
   shift first stays above the source class's band minimum; under the precedence policy it may
   continue below it (the gate records a permitted deviation), but only if B4 is breached before
   any planned trade — the same condition the gate applies.
Before conversion to orders, buys are scaled down if the gate's cash projection (price buffer and
costs) would otherwise take raw cash below the reserve.

Buys pick eligible instruments (ACTIVE, risk_score within the client's ceiling, not excluded)
sorted by (risk_score, current issuer weight, id) and stay within issuer/sector/class headroom.
Positions in SUSPENDED instruments are never traded. Whatever this plans, the gate checks it like
any other batch; if the IPS makes a complete cure impossible (e.g. a crisis volatility ceiling vs
the equity band minimum with the precedence policy off) the improving part is approved and the
breach stays open and reported.

These steps fix one breach at a time and can miss a cure that exists. So if the planned batch would
fail a rule, leave a breach or fall short of its targets, :func:`plan_corrective` asks :mod:`.optimiser` for the compliant
portfolio closest to today's and uses it only if the rule code confirms it is compliant.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from portfolio_sim.domain import Asset, AssetClass, AssetStatus, Client, Order, Side, from_float
from portfolio_sim.domain.money import BPS_DIVISOR, ONE, ZERO

from .gate import BatchEvaluator, banned_holdings
from .optimiser import CureProblem
from .projection import (
    ProjectedState,
    Valuation,
    class_weights,
    earmarked_amount,
    instrument_weights,
)
from .risk_model import portfolio_volatility
from .rules import BandRule, HardRule, RuleContext, default_rules

_B4_GRID = tuple(Decimal(k) / 10 for k in range(1, 11))
_SCALE_STEPS = 12  # bisection steps when capping a class-min refill by the volatility ceiling
_ABSORB_ATTEMPTS = 3  # sell-then-buy passes before a shift / rotation gives up (no change)
_DUST = 1e-5  # optimiser weight changes below this are solver noise, not trades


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

    def assign(self, other: _Working) -> None:
        """Take over ``other``'s state (commit a trial copy in place)."""
        self.cash, self.values = other.cash, other.values
        self.delta, self.reasons = other.delta, other.reasons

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
        self.start_cash = state.valuation.cash
        self.starts_over_ceiling = (
            from_float(self._volatility(self.w)) > self.ips.max_portfolio_volatility)
        """Is B4 breached before any planned trade? Only then may a cure use the IPS precedence
        (go below a class minimum): the gate permits that deviation only for a batch that reduces
        an actual B4 breach."""
        self.trend_margin = self._trend_margin()
        self.conflicts: set[tuple[str, str]] = set()
        """``(rule_id, key)`` of breaches whose cure today was limited by the IPS itself (a
        class-minimum refill capped by the volatility ceiling; a volatility cure that cannot reach
        ``ceiling * (1 - cure_margin)`` within the bands). Reporting only."""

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
            limit = max(self._vol_target(), self._volatility(w))
            members = [i for i in w.values if self.assets[i].asset_class is cls]
            if cls is not AssetClass.CASH:
                excess = self._sell_pro_rata(w, members, excess, why)
            else:  # part of the cash class may sit in a liquid fund: redeem what is missing
                free = max(ZERO, w.cash - earmarked_amount(w.valuation(), self.ctx.reserve))
                self._sell_pro_rata(w, members, excess - free, why)
            self._redeploy(w, cls, excess, why, limit)
        for cls in AssetClass:
            weights = self._class_weights(w)
            if not weights or weights[cls] >= bands[cls].min:
                continue
            if not self.ctx.config.risk_ceiling_overrides_class_min:
                self._raise_class(w, cls, ONE)
                continue
            # Precedence policy: the risk ceiling wins over the class minimum, so refill the class
            # only as far as volatility stays <= max(target, current) (avoids buy/sell churn
            # around the ceiling while a permitted deviation is open).
            limit = max(self._vol_target(), self._volatility(w))
            full = w.copy()
            self._raise_class(full, cls, ONE)
            if self._volatility(full) <= limit:
                w.assign(full)
                continue
            # Make room first: rotate within classes to their least volatile eligible instruments
            # (class weights, hence B3, unchanged), then refill on top of that if it helped.
            base = w
            roomy = self._rotate(w, ONE)
            if self._volatility(roomy) < self._volatility(w):
                base = roomy
                full = roomy.copy()
                self._raise_class(full, cls, ONE)
                if self._volatility(full) <= limit:
                    w.assign(full)
                    continue
            lo, hi, best = ZERO, ONE, None
            for _ in range(_SCALE_STEPS):
                mid = (lo + hi) / 2
                trial = base.copy()
                self._raise_class(trial, cls, mid)
                if self._volatility(trial) <= limit:
                    lo, best = mid, trial
                else:
                    hi = mid
            self.conflicts.add(("B3", f"{cls}:min"))
            if best is not None:
                w.assign(best)
            elif base is not w:
                w.assign(base)

    def _redeploy(
        self, w: _Working, cls: AssetClass, amount: Decimal, why: str, limit: float
    ) -> None:
        """Invest the proceeds of a class-over-max cure without creating a volatility breach:
        first into the underweight classes (up to target) if volatility stays <= ``limit``; then
        whatever would still leave cash over its band goes into the least volatile classes, up to
        their band maximum (a class between target and maximum still has room)."""
        trial = w.copy()
        spent = self._allocate_underweight(trial, amount, why, exclude=frozenset({cls}))
        if self._volatility(trial) <= limit:
            w.assign(trial)
            amount -= spent
        cash_cap = (self.ips.bands[AssetClass.CASH].max - self.margin) * self._investable(w)
        amount = max(ZERO, min(amount, self._class_value(w, AssetClass.CASH) - cash_cap))
        order = list(AssetClass).index
        buy_var = {c: v for c in AssetClass if c is not cls and c is not AssetClass.CASH
                   and (v := self._buy_var(c)) is not None}
        for sink in sorted(buy_var, key=lambda c: (buy_var[c], order(c))):
            amount -= self._buy_into_class(w, sink, amount, why)

    def _raise_class(self, w: _Working, cls: AssetClass, scale: Decimal) -> None:
        """Buy ``scale`` x the deficit of a class below its minimum (+ margin), funded by cash
        above the cash target, then by classes above target."""
        bands = self.ips.bands
        weights = self._class_weights(w)
        why = f"B3 {cls} under min"
        investable = self._investable(w)
        deficit = ((bands[cls].min + self.margin) - weights[cls]) * investable * scale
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
        short = deficit - self._buy_into_class(w, cls, deficit, why)
        if short > ONE:
            self._buy_after_making_room(w, cls, short, why)

    def _buy_after_making_room(
        self, w: _Working, cls: AssetClass, amount: Decimal, why: str
    ) -> None:
        """When the eligible instruments of ``cls`` have no issuer / sector headroom left because
        the same issuer or sector is held in *other* classes (e.g. its bonds use up the room its
        shares need), free that room (:meth:`_free_room`), then buy."""
        candidates = sorted(
            (a for a in self.assets.values() if a.asset_class is cls and self._eligible_buy(a)
             and a.sector not in self.exempt),
            key=lambda a: (a.risk_score, a.id),
        )
        for a in candidates:
            if amount <= ONE:
                return
            blockers = sorted(
                (i for i in w.values if self._tradable(i) and self.assets[i].asset_class is not cls
                 and self.assets[i].sector not in self.exempt
                 and (self.assets[i].issuer == a.issuer or self.assets[i].sector == a.sector)),
                key=lambda i: (self.assets[i].issuer != a.issuer, -w.values[i], i),
            )
            for iid in blockers:
                missing = amount - self._headroom(w, a)
                if missing <= ONE:
                    break
                self._free_room(w, iid, a, missing, why)
            amount -= w.buy(a.id, min(amount, self._headroom(w, a)), why)

    def _free_room(
        self, w: _Working, iid: str, wanted: Asset, amount: Decimal, why: str
    ) -> None:
        """Sell up to ``amount`` of ``iid``, which uses issuer / sector room ``wanted`` needs.

        The proceeds go to other issuers and sectors of the same class where there is room (class
        weights unchanged). What cannot be placed there is sold only while that class stays at or
        above its band minimum (+ margin), and funds the purchase of ``wanted``."""
        if iid not in w.values:
            return
        cls = self.assets[iid].asset_class

        def replace(trial: _Working, budget: Decimal) -> Decimal:
            return self._buy_into_class(
                trial, cls, budget, why, skip_issuer=wanted.issuer, skip_sector=wanted.sector)

        probe = w.copy()
        placeable = replace(probe, probe.sell(iid, amount, why))
        floor = (self.ips.bands[cls].min + self.margin) * self._investable(w)
        spare = max(ZERO, self._class_value(w, cls) - floor)
        trial = w.copy()
        sold = trial.sell(iid, min(amount, placeable + spare), why)
        replace(trial, min(placeable, sold))
        if self._headroom(trial, wanted) > self._headroom(w, wanted):
            w.assign(trial)

    def _volatility(self, w: _Working) -> float:
        return portfolio_volatility(instrument_weights(w.valuation()), self.ctx.market.covariance)

    def _vol_target(self, anticipate: bool = False) -> float:
        """``ceiling * (1 - cure_margin)``; with ``anticipate`` (the B4 cure) also minus the
        trend margin. The class-minimum refill cap does not anticipate: lowering it would stop
        the refill while volatility is still under the ceiling and prolong the B3 breach."""
        extra = self.trend_margin if anticipate else ZERO
        return float(self.ips.max_portfolio_volatility * (ONE - self.margin - extra))

    def _trend_margin(self) -> Decimal:
        """Extra cure margin anticipating a rising volatility estimate (see
        :class:`~portfolio_sim.compliance.config.VolTrendConfig`), fixed for the whole plan from
        the account's starting weights. 0 without config, without a lagged estimate, or while
        either estimate is still the prior (a prior-to-sample switch is not a trend)."""
        cfg = self.ctx.config.vol_trend
        market = self.ctx.market
        lagged = market.lagged_covariance
        if (cfg is None or lagged is None or lagged.source != "sample"
                or market.covariance.source != "sample"):
            return ZERO
        weights = instrument_weights(self.w.valuation())
        now = portfolio_volatility(weights, market.covariance)
        before = portfolio_volatility(weights, lagged)
        if before <= 0.0 or now <= before:
            return ZERO
        rise = from_float(now / before - 1.0)
        return min(cfg.max_extra_margin, cfg.sensitivity * rise)

    def _held_var(self, w: _Working, c: AssetClass) -> float | None:
        """Value-weighted variance of the tradable positions held in class ``c`` (None: none)."""
        pos = [(i, v) for i, v in w.values.items()
               if self.assets[i].asset_class is c and self._tradable(i)]
        total = sum((v for _, v in pos), ZERO)
        if total <= ZERO:
            return None
        return sum(float(v / total) * self._var(i) for i, v in pos)

    def _buy_var(self, c: AssetClass) -> float | None:
        """Mean variance of the instruments a buy into ``c`` could use (CASH kept as cash: 0)."""
        if c is AssetClass.CASH:
            return 0.0
        ids = [a.id for a in self.assets.values() if a.asset_class is c and self._eligible_buy(a)]
        return sum(self._var(i) for i in ids) / len(ids) if ids else None

    def _var(self, iid: str) -> float:
        cov = self.ctx.market.covariance
        k = cov.index(iid)
        return float(cov.matrix[k, k])

    def _cure_volatility(self) -> None:
        """B4 cure in stages of increasing intrusiveness; each stage searches the smallest grid
        fraction reaching the target on top of the previous stage's fullest result:

        A. shift the most volatile class into lower-volatility classes (cash included), keeping
           the source class at or above its band minimum (+ margin);
        B. rotate *within* each class from more to less volatile eligible instruments (e.g. long
           to short G-Secs) — class weights, hence B3, are unchanged;
        C. only under the IPS precedence policy: continue the class shift below the source's band
           minimum (the gate records a permitted deviation).
        """
        start_vol = self._volatility(self.w)
        if from_float(start_vol) <= self.ips.max_portfolio_volatility:
            return
        held_var = {c: v for c in AssetClass if c is not AssetClass.CASH
                    and (v := self._held_var(self.w, c)) is not None}
        if not held_var or not self._class_weights(self.w):
            return
        order = list(AssetClass).index
        source = max(held_var, key=lambda c: (held_var[c], -order(c)))
        # Sinks: classes whose buyable instruments are less volatile than what is sold, lowest
        # first; CASH (proceeds kept as cash, up to its band max) has zero variance.
        buy_var = {c: v for c in AssetClass if c is not source
                   and (v := self._buy_var(c)) is not None and v < held_var[source]}
        sinks = sorted(buy_var, key=lambda c: (buy_var[c], order(c)))
        why = f"B4 volatility over ceiling (shift out of {source})"
        floor = self.ips.bands[source].min + self.margin

        def in_band(base: _Working, f: Decimal) -> _Working:
            room = max(ZERO, (self._class_weights(base)[source] - floor) * self._investable(base))
            return self._shift(base, source, sinks, f * room, why)

        def below_min(base: _Working, f: Decimal) -> _Working:
            value = self._class_value(base, source)
            return self._shift(base, source, sinks, f * value, why)

        stages: list[Callable[[_Working, Decimal], _Working]] = [in_band, self._rotate]
        if self.ctx.config.risk_ceiling_overrides_class_min and self.starts_over_ceiling:
            stages.append(below_min)
        target = self._vol_target(anticipate=True)
        base = self.w
        best, best_vol = self.w, start_vol  # best effort: never worse than doing nothing
        for stage in stages:
            for f in _B4_GRID:
                trial = stage(base, f)
                vol = self._volatility(trial)
                if vol <= target:
                    self.w = trial
                    self._note_b4_conflict(vol)
                    return
                if vol < best_vol:
                    best, best_vol = trial, vol
            base = trial  # f = 1: the fullest version of this stage
        self.w = best
        self._note_b4_conflict(best_vol)

    def _note_b4_conflict(self, vol: float) -> None:
        if vol > self._vol_target():  # not even the plain target is reachable within the bands
            self.conflicts.add(("B4", "portfolio"))

    def _rotate(self, base: _Working, frac: Decimal) -> _Working:
        """Within each held class (most volatile first), sell ``frac`` of every position more
        volatile than the class's least volatile eligible instrument and buy the least volatile
        eligible instruments of the same class (within headroom), selling only what they absorb."""
        trial = base.copy()
        order = list(AssetClass).index
        held_var = {c: v for c in AssetClass if c is not AssetClass.CASH
                    and (v := self._held_var(trial, c)) is not None}
        for cls in sorted(held_var, key=lambda c: (-held_var[c], order(c))):
            sinks = sorted((a for a in self.assets.values()
                            if a.asset_class is cls and self._eligible_buy(a)),
                           key=lambda a: (self._var(a.id), a.id))
            if not sinks:
                continue
            floor_var = self._var(sinks[0].id)
            sources = [i for i in sorted(trial.values) if self.assets[i].asset_class is cls
                       and self._tradable(i) and self._var(i) > floor_var]
            if not sources:
                continue
            least_source_var = min(self._var(i) for i in sources)
            targets = [a for a in sinks if self._var(a.id) < least_source_var]
            why = f"B4 volatility over ceiling (rotate {cls} to lower volatility)"
            amount = frac * sum((trial.values[i] for i in sources), ZERO)
            for _ in range(_ABSORB_ATTEMPTS):
                attempt = trial.copy()
                sold = self._sell_pro_rata(attempt, sources, amount, why)
                bought = ZERO
                for a in targets:
                    bought += attempt.buy(a.id, min(sold - bought, self._headroom(attempt, a)),
                                          why)
                if sold - bought <= ONE:  # absorbed (within a rupee)
                    trial = attempt
                    break
                amount = bought  # retry selling only what the targets took
            # not absorbed: leave this class unchanged (stray proceeds would push cash over max)
        return trial

    def _shift(
        self, base: _Working, source: AssetClass, sinks: Sequence[AssetClass], amount: Decimal,
        why: str,
    ) -> _Working:
        """Sell ``amount`` of ``source`` pro-rata and buy ``sinks`` with it, selling only what the
        sinks can absorb (unspent proceeds would push cash over its band max). The CASH sink
        absorbs proceeds by keeping them, up to its band max (- margin)."""
        bands = self.ips.bands
        cash_room = max(ZERO, (bands[AssetClass.CASH].max - self.margin) * self._investable(base)
                        - self._class_value(base, AssetClass.CASH))
        for _ in range(_ABSORB_ATTEMPTS):
            trial = base.copy()
            members = [i for i in trial.values if self.assets[i].asset_class is source]
            sold = self._sell_pro_rata(trial, members, amount, why)
            bought = ZERO
            for sink in sinks:
                if sink is AssetClass.CASH:
                    bought += min(sold - bought, cash_room)
                else:
                    bought += self._buy_into_class(trial, sink, sold - bought, why)
            if sold - bought <= ONE:  # absorbed (within a rupee)
                return trial
            amount = bought  # retry selling only what the sinks took
        return base.copy()  # not absorbed: no shift (stray proceeds would push cash over max)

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


def _affordable(planner: CorrectivePlanner, delta: Mapping[str, Decimal]) -> dict[str, Decimal]:
    """Value moves with the buys scaled down, if needed, so that the gate's cash projection
    (sells at ``close * (1 - buffer)``, buys at ``close * (1 + buffer)``, plus costs) does not
    take raw cash below the reserve (or below today's cash, if that is already lower)."""
    cfg = planner.ctx.config
    cost = cfg.execution.total_bps / BPS_DIVISOR
    sells = sum((-v for v in delta.values() if v < ZERO), ZERO)
    buys = sum((v for v in delta.values() if v > ZERO), ZERO)
    floor = min(planner.start_cash, planner.ctx.reserve)
    available = planner.start_cash - floor + sells * (ONE - cfg.price_buffer) * (ONE - cost)
    needed = buys * (ONE + cfg.price_buffer) * (ONE + cost)
    if needed <= available:
        return dict(delta)
    scale = max(ZERO, available) / needed
    return {i: v * scale if v > ZERO else v for i, v in delta.items()}


def corrective_orders(state: ProjectedState, client: Client, ctx: RuleContext) -> list[Order]:
    """Forced orders (``source="monitor"``) that move the portfolio toward compliance."""
    return plan_corrective(state, client, ctx)[0]


def _to_orders(
    planner: CorrectivePlanner, moves: Mapping[str, Decimal], reasons: Mapping[str, list[str]]
) -> list[Order]:
    """One forced order per instrument from its net value change."""
    client, day = planner.client, planner.ctx.market.day
    orders: list[Order] = []
    for iid, dv in sorted(_affordable(planner, moves).items()):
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
            reason="; ".join(dict.fromkeys(reasons[iid])),
        ))
    return orders


def relaxable_classes(planner: CorrectivePlanner, state: ProjectedState) -> frozenset[AssetClass]:
    """Classes whose minimum the IPS precedence lets today's cure go below: all of them while B4
    is breached, and the classes of tradable holdings that breach H1 / H2."""
    cfg = planner.ctx.config
    out: set[AssetClass] = set()
    if cfg.risk_ceiling_overrides_class_min and planner.starts_over_ceiling:
        out |= set(AssetClass)
    if cfg.hard_cure_overrides_class_min:
        banned = banned_holdings(state, planner.client, planner.ctx, default_rules())
        out |= {planner.assets[i].asset_class for i in banned if planner._tradable(i)}
    return frozenset(out)


def _only_minimums(remaining: set[tuple[str, str]], relaxed: frozenset[AssetClass]) -> bool:
    return all(r == "B3" and k in {f"{c}:min" for c in relaxed} for r, k in remaining)


def batch_outcome(
    state: ProjectedState, client: Client, ctx: RuleContext, orders: Sequence[Order]
) -> tuple[bool, set[tuple[str, str]]]:
    """``(passes, remaining)``: whether the whole batch passes the gate's rules (H7 apart: the
    gate clips order sizes itself) and the ``(rule_id, key)`` breaches left after it, judged by
    the same rule code the gate and monitor use."""
    evaluator = BatchEvaluator(
        state, client, ctx.market, ctx.account, ctx.config, default_rules(), {}, True)
    passes = all(v.rule_id == "H7" for v in evaluator.violations(orders))
    after = evaluator.project(orders)
    assets = ctx.market.state.assets
    remaining: set[tuple[str, str]] = set()
    for rule in evaluator.rules:
        if isinstance(rule, HardRule):
            remaining |= {(rule.rule_id, v.key) for v in rule.passive(after, client, evaluator.ctx)
                          if v.key not in assets
                          or assets[v.key].status is not AssetStatus.SUSPENDED}
        elif isinstance(rule, BandRule):
            tol = rule.tolerance(evaluator.ctx)
            remaining |= {(rule.rule_id, k) for k, m
                          in rule.measures(after, client, evaluator.ctx).items() if m > tol}
    return passes, remaining


def _fallback_orders(
    planner: CorrectivePlanner, state: ProjectedState, relaxable: frozenset[AssetClass]
) -> list[Order] | None:
    """Orders reaching a fully compliant portfolio found by :mod:`.optimiser`, or None.

    Attempts, in order of preference, each as (limit margin, volatility target): the planner's own
    targets (cure margin and trend margin); the same without the trend margin; and, only if no
    portfolio has that much room, a quarter of the margin. At each level all bands are tried
    first, then below the class minimums in ``relaxable`` (IPS precedence). Each
    candidate is verified with the rule code before it is used."""
    client, ctx = planner.client, planner.ctx
    ips, margin = client.ips, planner.margin
    total = state.valuation.total
    if total <= ZERO:
        return None  # nothing to allocate (e.g. an emptied account with a withdrawal due)
    thin = margin / 4
    levels = ((margin, planner._vol_target(anticipate=True)),
              (margin, planner._vol_target()),
              (thin, float(ips.max_portfolio_volatility * (ONE - thin))))
    choices = (frozenset(), relaxable) if relaxable else (frozenset(),)
    attempts = [(m, target, relax) for m, target in dict.fromkeys(levels) for relax in choices]
    for m, vol_target, relax in attempts:
        problem = CureProblem(state, client, ctx, float(m), relax)
        x = problem.closest(vol_target)
        if x is None:
            continue
        moves: dict[str, Decimal] = {}
        for iid, new, old in zip(problem.ids, x, problem.w0, strict=False):
            held = state.valuation.values.get(iid, ZERO)
            if new <= _DUST and old > 0:
                moves[iid] = -held  # sell out completely
            elif abs(new - old) > _DUST:
                moves[iid] = from_float(float(new - old)) * total
        reasons = {i: ["cure: closest compliant portfolio"] for i in moves}
        orders = _to_orders(planner, moves, reasons)
        passes, remaining = batch_outcome(state, client, ctx, orders)
        if passes and _only_minimums(remaining, relax):
            return orders
    return None


def plan_corrective(
    state: ProjectedState, client: Client, ctx: RuleContext
) -> tuple[list[Order], frozenset[tuple[str, str]]]:
    """Forced orders plus the planner's IPS-conflict keys (see ``CorrectivePlanner.conflicts``).

    The step-by-step plan is used if its whole batch passes, leaves no breach (class minimums
    given up under the IPS precedence apart) and reached its intended targets (no recorded conflict: a
    capped refill that only just clears a limit is undone by the next price move). Otherwise a
    compliant target is searched for; if none is found the step-by-step plan stands and the gate
    approves what it can."""
    planner = CorrectivePlanner(state, client, ctx)
    w = planner.plan()
    orders = _to_orders(planner, w.delta, w.reasons)
    passes, remaining = batch_outcome(state, client, ctx, orders)
    relaxable = relaxable_classes(planner, state)
    if passes and not planner.conflicts and _only_minimums(remaining, relaxable):
        return orders, frozenset(planner.conflicts)
    better = _fallback_orders(planner, state, relaxable)
    if better is not None:
        return better, frozenset()  # a full cure exists: today's limit was not the IPS
    return orders, frozenset(planner.conflicts)
