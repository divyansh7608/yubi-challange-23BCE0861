"""Core domain models (Pydantic v2).

Every model is immutable (``frozen=True``) and rejects unknown fields (``extra="forbid"``),
so a typo or a hallucinated field in agent output fails validation instead of being ignored.
Money is ``Decimal``; see :mod:`portfolio_sim.domain.money`.

Note on :class:`Portfolio`: it deliberately does NOT reject negative cash or negative
quantities. It is also used to represent *projected* post-trade states, which must be able to
express an illegal state so the compliance rules (H3 no-shorts, H4 no-leverage) can detect it.
Real ledger state is kept legal by the ComplianceGate and verified by invariant tests.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from portfolio_sim.domain.money import (
    ONE,
    ZERO,
    Money,
    NonNegMoney,
    PositiveDecimal,
    PositiveMoney,
    Price,
    Weight,
    safe_ratio,
    to_money,
)

Id = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Day = Annotated[int, Field(ge=0)]
RiskScore = Annotated[int, Field(ge=1, le=5)]
PositiveLimit = Annotated[Weight, Field(gt=0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Enums --------------------------------------------------------------------------------


class AssetClass(StrEnum):
    """Asset classes used for IPS bands (B3)."""

    CASH = "cash"
    GOVT_BOND = "govt_bond"
    CORP_BOND = "corp_bond"
    EQUITY = "equity"
    GOLD = "gold"


BOND_CLASSES: frozenset[AssetClass] = frozenset({AssetClass.GOVT_BOND, AssetClass.CORP_BOND})


class AssetStatus(StrEnum):
    """Trading status of an instrument on a given day."""

    ACTIVE = "active"
    SUSPENDED = "suspended"
    DEFAULTED = "defaulted"


class RiskProfile(StrEnum):
    """Client risk profile."""

    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


class MarketCap(StrEnum):
    """Equity size bucket."""

    LARGE = "large"
    MID = "mid"
    SMALL = "small"


class Side(StrEnum):
    """Order / trade direction."""

    BUY = "buy"
    SELL = "sell"


class LedgerEntryType(StrEnum):
    """Kinds of append-only ledger entries."""

    DEPOSIT = "deposit"
    WITHDRAWAL = "withdrawal"
    BUY = "buy"
    SELL = "sell"
    COST = "cost"


# --- Universe -----------------------------------------------------------------------------


class Asset(_Frozen):
    """A tradable instrument in the universe."""

    id: Id
    name: Id
    asset_class: AssetClass
    sector: Id
    issuer: Id
    risk_score: RiskScore
    rating: Id | None = None
    market_cap: MarketCap | None = None
    avg_daily_volume: Annotated[int, Field(gt=0)]
    status: AssetStatus = AssetStatus.ACTIVE

    @model_validator(mode="after")
    def _class_specific_fields(self) -> Self:
        is_bond = self.asset_class in BOND_CLASSES
        if is_bond and self.rating is None:
            raise ValueError(f"bond {self.id} requires a rating")
        if not is_bond and self.rating is not None:
            raise ValueError(f"non-bond {self.id} must not have a rating")
        is_equity = self.asset_class is AssetClass.EQUITY
        if is_equity and self.market_cap is None:
            raise ValueError(f"equity {self.id} requires market_cap")
        if not is_equity and self.market_cap is not None:
            raise ValueError(f"non-equity {self.id} must not have market_cap")
        return self

    @property
    def is_tradable_for_buy(self) -> bool:
        """True iff new buys are allowed (H6: not suspended or defaulted)."""
        return self.status is AssetStatus.ACTIVE


# --- Clients & IPS ------------------------------------------------------------------------


class AllocationBand(_Frozen):
    """Target weight and permitted [min, max] band for one asset class."""

    target: Weight
    min: Weight
    max: Weight

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not (self.min <= self.target <= self.max):
            raise ValueError(f"band must satisfy min <= target <= max, got {self}")
        return self


class LiquidityNeed(_Frozen):
    """A scheduled client withdrawal that cash must be reserved for (H5)."""

    day: Day
    amount: PositiveMoney
    description: str = ""


class IPS(_Frozen):
    """Investment Policy Statement: allocation bands, concentration limits and exclusions."""

    bands: dict[AssetClass, AllocationBand]
    max_issuer_weight: PositiveLimit
    max_sector_weight: PositiveLimit
    min_cash_weight: Weight
    max_monthly_turnover: PositiveLimit
    max_portfolio_volatility: PositiveDecimal
    excluded_sectors: frozenset[Id] = frozenset()
    excluded_instruments: frozenset[Id] = frozenset()
    liquidity_needs: tuple[LiquidityNeed, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        missing = set(AssetClass) - set(self.bands)
        if missing:
            raise ValueError(f"IPS bands missing asset classes: {sorted(missing)}")
        total = sum((b.target for b in self.bands.values()), ZERO)
        if total != ONE:
            raise ValueError(f"IPS targets must sum to exactly 1, got {total}")
        cash_band = self.bands[AssetClass.CASH]
        if self.min_cash_weight > cash_band.max:
            raise ValueError("min_cash_weight cannot exceed the cash band max")
        return self

    def target_weights(self) -> dict[AssetClass, Decimal]:
        """Target weight per asset class."""
        return {cls: band.target for cls, band in self.bands.items()}

    def reserve_required(self, day: int, horizon_days: int) -> Decimal:
        """Cash needed for liquidity needs due in ``[day, day + horizon_days]`` (inclusive)."""
        if horizon_days < 0:
            raise ValueError("horizon_days must be >= 0")
        due = (n.amount for n in self.liquidity_needs if day <= n.day <= day + horizon_days)
        return to_money(sum(due, ZERO))


class Client(_Frozen):
    """A client account's identity, risk profile and IPS.

    ``max_risk_score`` (suitability ceiling, H2) is data supplied by the client generator from
    config, not derived from ``risk_profile`` in code.
    """

    client_id: Id
    name: Id
    risk_profile: RiskProfile
    max_risk_score: RiskScore
    ips: IPS


# --- Holdings & portfolio -----------------------------------------------------------------


class Holding(_Frozen):
    """A position: number of units of one instrument (sign checked by compliance rule H3)."""

    instrument_id: Id
    quantity: int


class Portfolio(_Frozen):
    """Cash plus holdings for one client; can represent real or projected states."""

    client_id: Id
    cash: Money
    holdings: dict[str, Holding] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _keys_match(self) -> Self:
        for key, h in self.holdings.items():
            if key != h.instrument_id:
                raise ValueError(f"holdings key {key!r} != instrument_id {h.instrument_id!r}")
        return self

    def quantity(self, instrument_id: str) -> int:
        """Units held of ``instrument_id`` (0 if not held)."""
        h = self.holdings.get(instrument_id)
        return h.quantity if h is not None else 0

    def position_values(self, prices: Mapping[str, Decimal]) -> dict[str, Decimal]:
        """Market value of each non-zero position, rounded to the paisa.

        Raises ValueError if a held instrument has no price.
        """
        values: dict[str, Decimal] = {}
        for iid, h in self.holdings.items():
            if h.quantity == 0:
                continue
            if iid not in prices:
                raise ValueError(f"no price for held instrument {iid!r}")
            values[iid] = to_money(prices[iid] * h.quantity)
        return values

    def holdings_value(self, prices: Mapping[str, Decimal]) -> Decimal:
        """Total market value of all positions (excluding cash)."""
        return to_money(sum(self.position_values(prices).values(), ZERO))

    def total_value(self, prices: Mapping[str, Decimal]) -> Decimal:
        """Cash plus market value of positions."""
        return to_money(self.cash + self.holdings_value(prices))

    def weights_by_instrument(self, prices: Mapping[str, Decimal]) -> dict[str, Decimal]:
        """Weight of each position in total value (cash excluded). Empty if total is 0."""
        total = self.total_value(prices)
        if total == ZERO:
            return {}
        return {iid: safe_ratio(v, total) for iid, v in self.position_values(prices).items()}

    def weights_by_asset_class(
        self, prices: Mapping[str, Decimal], assets: Mapping[str, Asset]
    ) -> dict[AssetClass, Decimal]:
        """Weight per asset class, uninvested cash counted as CASH. Every class is a key.

        Empty if total value is 0.
        """
        total = self.total_value(prices)
        if total == ZERO:
            return {}
        sums = self._group_values(prices, assets, lambda a: a.asset_class)
        sums[AssetClass.CASH] = sums.get(AssetClass.CASH, ZERO) + self.cash
        return {cls: safe_ratio(sums.get(cls, ZERO), total) for cls in AssetClass}

    def weights_by_sector(
        self, prices: Mapping[str, Decimal], assets: Mapping[str, Asset]
    ) -> dict[str, Decimal]:
        """Weight per sector of held positions (cash in denominator only)."""
        return self._grouped_weights(prices, assets, lambda a: a.sector)

    def weights_by_issuer(
        self, prices: Mapping[str, Decimal], assets: Mapping[str, Asset]
    ) -> dict[str, Decimal]:
        """Weight per issuer of held positions (cash in denominator only)."""
        return self._grouped_weights(prices, assets, lambda a: a.issuer)

    def _group_values[K](
        self,
        prices: Mapping[str, Decimal],
        assets: Mapping[str, Asset],
        key: Callable[[Asset], K],
    ) -> dict[K, Decimal]:
        sums: dict[K, Decimal] = {}
        for iid, value in self.position_values(prices).items():
            if iid not in assets:
                raise ValueError(f"unknown instrument {iid!r} in portfolio")
            k = key(assets[iid])
            sums[k] = sums.get(k, ZERO) + value
        return sums

    def _grouped_weights(
        self,
        prices: Mapping[str, Decimal],
        assets: Mapping[str, Asset],
        key: Callable[[Asset], str],
    ) -> dict[str, Decimal]:
        total = self.total_value(prices)
        if total == ZERO:
            return {}
        sums = self._group_values(prices, assets, key)
        return {k: safe_ratio(v, total) for k, v in sums.items()}


# --- Orders, approvals, trades, ledger ----------------------------------------------------


class Order(_Frozen):
    """A trade *proposal* from an agent. Has no effect until approved and executed."""

    order_id: Id
    client_id: Id
    instrument_id: Id
    side: Side
    quantity: Annotated[int, Field(gt=0)]
    decision_day: Day
    source: Id
    forced: bool = False
    reason: str = ""


class ApprovedOrder(_Frozen):
    """An order the ComplianceGate approved; the only input the execution engine accepts."""

    order: Order
    approval_id: Id
    approved_day: Day

    @model_validator(mode="after")
    def _not_before_decision(self) -> Self:
        if self.approved_day < self.order.decision_day:
            raise ValueError("approval cannot precede the order's decision day")
        return self


class Trade(_Frozen):
    """An executed fill. Fills strictly after the decision day (no look-ahead, I7)."""

    trade_id: Id
    order_id: Id
    approval_id: Id
    client_id: Id
    instrument_id: Id
    side: Side
    quantity: Annotated[int, Field(gt=0)]
    price: Price
    cost: NonNegMoney
    decision_day: Day
    fill_day: Day

    @model_validator(mode="after")
    def _fill_after_decision(self) -> Self:
        if self.fill_day <= self.decision_day:
            raise ValueError("fill_day must be strictly after decision_day (no look-ahead)")
        return self

    @property
    def gross_amount(self) -> Decimal:
        """price * quantity, rounded to the paisa."""
        return to_money(self.price * self.quantity)

    @property
    def cash_delta(self) -> Decimal:
        """Cash effect excluding cost: -gross for a buy, +gross for a sell."""
        return -self.gross_amount if self.side is Side.BUY else self.gross_amount


_TRADE_TYPES = frozenset({LedgerEntryType.BUY, LedgerEntryType.SELL})


class LedgerEntry(_Frozen):
    """One immutable line in the append-only ledger.

    Sign conventions: DEPOSIT > 0, WITHDRAWAL < 0, COST <= 0, BUY cash < 0 & qty > 0,
    SELL cash > 0 & qty < 0. Only BUY/SELL carry instrument and quantity.
    """

    seq: Day
    day: Day
    client_id: Id
    type: LedgerEntryType
    cash_delta: Money
    instrument_id: Id | None = None
    quantity_delta: int | None = None
    reference: str = ""

    @model_validator(mode="after")
    def _signs_and_shape(self) -> Self:
        t, cash, qty = self.type, self.cash_delta, self.quantity_delta
        if t in _TRADE_TYPES:
            if self.instrument_id is None or qty is None:
                raise ValueError(f"{t} entry requires instrument_id and quantity_delta")
            if t is LedgerEntryType.BUY and not (cash < ZERO and qty > 0):
                raise ValueError("BUY entry needs cash_delta < 0 and quantity_delta > 0")
            if t is LedgerEntryType.SELL and not (cash > ZERO and qty < 0):
                raise ValueError("SELL entry needs cash_delta > 0 and quantity_delta < 0")
        else:
            if self.instrument_id is not None or qty is not None:
                raise ValueError(f"{t} entry must not carry instrument_id/quantity_delta")
            if t is LedgerEntryType.DEPOSIT and cash <= ZERO:
                raise ValueError("DEPOSIT entry needs cash_delta > 0")
            if t is LedgerEntryType.WITHDRAWAL and cash >= ZERO:
                raise ValueError("WITHDRAWAL entry needs cash_delta < 0")
            if t is LedgerEntryType.COST and cash > ZERO:
                raise ValueError("COST entry needs cash_delta <= 0")
        return self
