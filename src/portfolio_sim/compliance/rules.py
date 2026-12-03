"""Compliance rules as code: one class per rule, ``check(before, after, client, ctx)``.

All rules are deterministic plain code and read instrument attributes (risk_score, status,
avg_daily_volume) from the **as-of-day** ``ctx.market.state.assets``, never the static universe.

Hard rules (H1-H7) look at the batch's change ``dq = after - before`` and the projected cash; any
violation in an approved projection is forbidden:

======  =====================================================================================
H1      every traded instrument exists; no buy (dq > 0) of an excluded sector/instrument
H2      no buy of an instrument whose as-of-day risk_score > client.max_risk_score
H3      no short position: every projected quantity >= 0
H4      no leverage: projected cash (after buffer and costs) >= 0
H5      violation iff cash_after < reserve AND cash_after < cash_before (an account already
        short of the reserve may not reduce cash further; raising cash is always allowed)
H6      no buy unless status ACTIVE; no trade at all (either side) in a SUSPENDED instrument
H7      |dq| + volume the firm already got approved today <= floor(adv_max_fraction * ADV)
======  =====================================================================================

Band rules (B1-B4) define a **breach measure** ``m(state) >= 0`` per key (0 = compliant), computed
on the cost-free exact valuation projection:

======  =====================================================================================
B1      per non-exempt issuer: max(0, w - max_issuer_weight)
B2      per non-exempt sector: max(0, w - max_sector_weight)
B3      per class, keys ``cls:max`` = max(0, w - max) and ``cls:min`` = max(0, min - w),
        with the H5 reserve earmarked (see :func:`~.projection.class_weights`)
B4      key ``portfolio``: max(0, vol - max_portfolio_volatility)
======  =====================================================================================

**A batch creates or worsens a band breach iff, for some key, m(after) > m(before)** (B4 within
``vol_tolerance``). So an account already in breach may keep or reduce the breach, never grow it;
m(before) = 0 < m(after) is "creating" one.

B5 (turnover, SEC fund-turnover definition): min(month purchases, month sales) / total value, with
this batch's purchases and sales added to the month-to-date non-forced amounts at the day-t close.
A batch violates B5 iff it raises that figure above ``max_monthly_turnover`` (or raises it at all
while it is already above). Investing new cash or raising cash for a withdrawal is not turnover;
churning (sell X, buy Y) is. Batches approved via ``ComplianceGate.review_forced`` are exempt.
The figure is a min of non-decreasing functions of an order's quantity, hence monotone.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import ClassVar

from portfolio_sim.domain import AssetStatus, Client, from_float
from portfolio_sim.domain.money import ZERO

from .config import ComplianceConfig
from .context import AccountContext, MarketContext
from .projection import (
    ProjectedState,
    class_weights,
    instrument_weights,
    issuer_weights,
    sector_weights,
)
from .risk_model import portfolio_volatility
from .violations import RuleKind, Violation


@dataclass(frozen=True, eq=False)
class RuleContext:
    """Everything a rule may read besides the two states and the client."""

    market: MarketContext
    account: AccountContext
    config: ComplianceConfig
    reserve: Decimal
    """H5 reserve for this client and day."""
    adv_used: Mapping[str, int]
    """Volume per instrument the firm already got approved today (before this batch)."""
    forced: bool = False
    """True only for batches reviewed through ``review_forced`` (B5 exemption)."""


def deltas(before: ProjectedState, after: ProjectedState) -> dict[str, int]:
    """Non-zero quantity changes per instrument."""
    keys = set(before.quantities) | set(after.quantities)
    out = {k: after.quantity(k) - before.quantity(k) for k in sorted(keys)}
    return {k: d for k, d in out.items() if d != 0}


class Rule(ABC):
    """A compliance rule. Stateless; thresholds come from the client's IPS and ``ctx.config``."""

    rule_id: ClassVar[str]
    kind: ClassVar[RuleKind]
    description: ClassVar[str]

    @abstractmethod
    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        """Violations caused by moving from ``before`` to ``after`` (empty = pass)."""

    def violation(
        self, client: Client, reason: str, instrument_id: str | None = None, key: str = ""
    ) -> Violation:
        """A Violation of this rule."""
        return Violation(
            rule_id=self.rule_id,
            kind=self.kind,
            client_id=client.client_id,
            reason=reason,
            instrument_id=instrument_id,
            key=key or (instrument_id or ""),
        )


class HardRule(Rule):
    """A rule that must never be violated by an approved batch."""

    kind = RuleKind.HARD

    def passive(self, state: ProjectedState, client: Client, ctx: RuleContext) -> list[Violation]:
        """Breaches present in ``state`` without any trade (for the monitor). Default: none."""
        return []


class BandRule(Rule):
    """A rule with a per-key breach measure; a batch may never increase any key's measure."""

    kind = RuleKind.BAND

    @abstractmethod
    def measures(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> dict[str, Decimal]:
        """Breach measure per key (>= 0; 0 = compliant). Keys absent mean 0."""

    def tolerance(self, ctx: RuleContext) -> Decimal:
        """Allowed numerical slack when comparing measures (0 except for float-based rules)."""
        return ZERO

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        mb = self.measures(before, client, ctx)
        ma = self.measures(after, client, ctx)
        tol = self.tolerance(ctx)
        out: list[Violation] = []
        for key in sorted(set(mb) | set(ma)):
            b, a = mb.get(key, ZERO), ma.get(key, ZERO)
            if a > b + tol:
                verb = "creates" if b == ZERO else "worsens"
                out.append(self.violation(
                    client, f"{verb} {self.description} breach on {key}: {b:.6f} -> {a:.6f}",
                    key=key,
                ))
        return out


# --- hard rules ---------------------------------------------------------------------------


class H1ExistsNotExcluded(HardRule):
    rule_id = "H1"
    description = "instrument exists and is not excluded"

    @staticmethod
    def _excluded(client: Client, iid: str, sector: str) -> bool:
        ips = client.ips
        return iid in ips.excluded_instruments or sector in ips.excluded_sectors

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        assets = ctx.market.state.assets
        out: list[Violation] = []
        for iid, d in deltas(before, after).items():
            if iid not in assets:
                out.append(self.violation(client, f"unknown instrument {iid}", iid))
            elif d > 0 and self._excluded(client, iid, assets[iid].sector):
                out.append(self.violation(
                    client, f"buy of excluded {iid} (sector {assets[iid].sector})", iid))
        return out

    def passive(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        assets = ctx.market.state.assets
        return [
            self.violation(client, f"holds excluded {iid}", iid)
            for iid, q in sorted(state.quantities.items())
            if q > 0 and self._excluded(client, iid, assets[iid].sector)
        ]


class H2Suitability(HardRule):
    rule_id = "H2"
    description = "suitability: risk_score <= client max"

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        assets = ctx.market.state.assets
        return [
            self.violation(
                client,
                f"buy of {iid} with as-of-day risk_score {assets[iid].risk_score} > "
                f"max {client.max_risk_score}",
                iid,
            )
            for iid, d in deltas(before, after).items()
            if d > 0 and iid in assets and assets[iid].risk_score > client.max_risk_score
        ]

    def passive(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        assets = ctx.market.state.assets
        return [
            self.violation(
                client,
                f"holds {iid} with risk_score {assets[iid].risk_score} > max "
                f"{client.max_risk_score}",
                iid,
            )
            for iid, q in sorted(state.quantities.items())
            if q > 0 and assets[iid].risk_score > client.max_risk_score
        ]


class H3NoShort(HardRule):
    rule_id = "H3"
    description = "no short selling"

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        return [
            self.violation(client, f"projected quantity {q} < 0 for {iid}", iid)
            for iid, q in sorted(after.quantities.items())
            if q < 0
        ]


class H4NoLeverage(HardRule):
    rule_id = "H4"
    description = "no leverage: cash >= 0"

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        if after.cash < ZERO:
            return [self.violation(client, f"projected cash {after.cash} < 0", key="cash")]
        return []


class H5CashReserve(HardRule):
    rule_id = "H5"
    description = "cash covers withdrawals due within the reserve horizon"

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        if after.cash < ctx.reserve and after.cash < before.cash:
            return [self.violation(
                client,
                f"projected cash {after.cash} below reserve {ctx.reserve} and reduced from "
                f"{before.cash}",
                key="cash",
            )]
        return []

    def passive(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        if state.cash < ctx.reserve:
            return [self.violation(
                client, f"cash {state.cash} below reserve {ctx.reserve}", key="cash")]
        return []


class H6Tradable(HardRule):
    rule_id = "H6"
    description = "no buys unless active; no trading in suspended instruments"

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        assets = ctx.market.state.assets
        out: list[Violation] = []
        for iid, d in deltas(before, after).items():
            if iid not in assets:
                continue
            status = assets[iid].status
            if status is AssetStatus.SUSPENDED:
                out.append(self.violation(client, f"trade in suspended {iid}", iid))
            elif d > 0 and status is not AssetStatus.ACTIVE:
                out.append(self.violation(client, f"buy of {status} {iid}", iid))
        return out


class H7Liquidity(HardRule):
    rule_id = "H7"
    description = "order size within the firm-wide ADV limit"

    @staticmethod
    def cap(adv: int, cfg: ComplianceConfig) -> int:
        """Max firm-wide units per (day, instrument)."""
        return int((cfg.adv_max_fraction * adv).to_integral_value(rounding=ROUND_FLOOR))

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        assets = ctx.market.state.assets
        out: list[Violation] = []
        for iid, d in deltas(before, after).items():
            if iid not in assets:
                continue
            cap = self.cap(assets[iid].avg_daily_volume, ctx.config)
            used = ctx.adv_used.get(iid, 0)
            if abs(d) + used > cap:
                out.append(self.violation(
                    client, f"{iid}: {abs(d)} units + {used} already approved today > cap {cap}",
                    iid,
                ))
        return out


# --- band rules ---------------------------------------------------------------------------


class B1IssuerLimit(BandRule):
    rule_id = "B1"
    description = "single-issuer weight"

    def measures(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> dict[str, Decimal]:
        w = issuer_weights(state.valuation, ctx.market.state.assets,
                           ctx.config.concentration_exempt_sectors)
        limit = client.ips.max_issuer_weight
        return {k: max(ZERO, v - limit) for k, v in w.items()}


class B2SectorLimit(BandRule):
    rule_id = "B2"
    description = "sector weight"

    def measures(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> dict[str, Decimal]:
        w = sector_weights(state.valuation, ctx.market.state.assets,
                           ctx.config.concentration_exempt_sectors)
        limit = client.ips.max_sector_weight
        return {k: max(ZERO, v - limit) for k, v in w.items()}


class B3AssetClassBands(BandRule):
    rule_id = "B3"
    description = "asset-class band"

    def measures(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> dict[str, Decimal]:
        w = class_weights(state.valuation, ctx.market.state.assets, ctx.reserve)
        out: dict[str, Decimal] = {}
        for cls, weight in w.items():
            band = client.ips.bands[cls]
            out[f"{cls}:max"] = max(ZERO, weight - band.max)
            out[f"{cls}:min"] = max(ZERO, band.min - weight)
        return out


class B4Volatility(BandRule):
    rule_id = "B4"
    description = "portfolio volatility"

    def tolerance(self, ctx: RuleContext) -> Decimal:
        return ctx.config.vol_tolerance

    @staticmethod
    def volatility(state: ProjectedState, ctx: RuleContext) -> float:
        """Annualised volatility of the state's positions (cash has zero vol)."""
        return portfolio_volatility(instrument_weights(state.valuation), ctx.market.covariance)

    def measures(
        self, state: ProjectedState, client: Client, ctx: RuleContext
    ) -> dict[str, Decimal]:
        excess = self.volatility(state, ctx) - float(client.ips.max_portfolio_volatility)
        return {"portfolio": from_float(max(0.0, excess))}


class B5Turnover(Rule):
    rule_id = "B5"
    kind = RuleKind.BAND
    description = "monthly turnover"

    def check(
        self, before: ProjectedState, after: ProjectedState, client: Client, ctx: RuleContext
    ) -> list[Violation]:
        if ctx.forced:
            return []  # forced compliance trades are exempt (BUILD_PLAN A3)
        close = ctx.market.state.close
        buys = sells = ZERO
        for iid, d in deltas(before, after).items():
            if iid in close:
                if d > 0:
                    buys += close[iid] * d
                else:
                    sells += close[iid] * -d
        if buys == ZERO and sells == ZERO:
            return []
        acct = ctx.account
        traded_before = min(acct.month_buy_notional, acct.month_sell_notional)
        traded_after = min(acct.month_buy_notional + buys, acct.month_sell_notional + sells)
        if traded_after == traded_before:
            return []  # e.g. investing new cash: purchases with no matching sales
        total = before.valuation.total
        cap = client.ips.max_monthly_turnover
        if total <= ZERO or traded_after / total > cap:
            turnover = traded_after / total if total > ZERO else Decimal("Infinity")
            return [self.violation(
                client, f"monthly turnover would be {turnover:.4f} > cap {cap}", key="month")]
        return []


RULE_REGISTRY: dict[str, type[Rule]] = {
    cls.rule_id: cls
    for cls in (
        H1ExistsNotExcluded, H2Suitability, H3NoShort, H4NoLeverage, H5CashReserve,
        H6Tradable, H7Liquidity,
        B1IssuerLimit, B2SectorLimit, B3AssetClassBands, B4Volatility, B5Turnover,
    )
}
"""All rules by id, in evaluation order. Add a rule = add a class here (+ tests)."""


def default_rules() -> tuple[Rule, ...]:
    """One instance of every registered rule."""
    return tuple(cls() for cls in RULE_REGISTRY.values())
