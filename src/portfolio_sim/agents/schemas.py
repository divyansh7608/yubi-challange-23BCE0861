"""Typed requests and responses for every agent (the backend contract's data).

Kept separate from agent logic so any backend (rule-based now; LLM / replay / adversarial in
Phase 10) imports only these. A request holds exactly what a real agent in that role would see:

* :class:`AnalystRequest` — price-derived signals up to day t. No regime, no simulator parameters.
* :class:`ClientRelationsRequest` — client facts and whitelisted event views (never the
  ``is_injection`` evaluation label; see :mod:`portfolio_sim.clients.event_views`).
* :class:`PMRequest` — IPS, holdings, day-t prices and public instrument attributes, the MarketView.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from portfolio_sim.agents.config import RegimeView
from portfolio_sim.backends.base import AgentRequest
from portfolio_sim.clients.event_views import EventView
from portfolio_sim.clients.ips_update import IPSUpdate, WithdrawalInstruction
from portfolio_sim.domain import (
    IPS,
    AssetClass,
    AssetStatus,
    LiquidityNeed,
    Money,
    Price,
    RiskProfile,
)

NonEmptyStr = Annotated[str, Field(min_length=1)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
NonNegFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Tilt = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
UnitFloat = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
RiskScore = Annotated[int, Field(ge=1, le=5)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Market Analyst ---------------------------------------------------------------------------


class ClassSignal(_Frozen):
    """Price-derived signals of one asset class's equal-weight index (data up to day t)."""

    ret_short: FiniteFloat
    """Simple return over the short window."""
    ret_long: FiniteFloat
    """Simple return over the long window."""
    vol_short: NonNegFloat
    """Annualised volatility of daily log returns over the short window."""
    vol_long: NonNegFloat
    """Annualised volatility of daily log returns over the long window."""
    drawdown: Annotated[float, Field(ge=-1, le=0, allow_inf_nan=False)]
    """Index relative to its peak over the long window, minus 1."""


class MarketView(_Frozen):
    """The analyst's view: estimated regime, per-class tilts in [-1, 1], confidence in [0, 1]."""

    day: Annotated[int, Field(ge=0)]
    regime: RegimeView
    tilts: dict[AssetClass, Tilt] = Field(default_factory=dict)
    confidence: UnitFloat
    rationale: str = ""
    reasoning: str = ""
    """Short explanation from the backend, for the audit trail and dashboard (never acted on)."""

    def tilt(self, asset_class: AssetClass) -> float:
        """Tilt for ``asset_class`` (0 if absent)."""
        return self.tilts.get(asset_class, 0.0)


def neutral_view(day: int, rationale: str) -> MarketView:
    """No opinion: calm, no tilts, zero confidence."""
    return MarketView(day=day, regime="calm", tilts={}, confidence=0.0, rationale=rationale)


class AnalystRequest(AgentRequest):
    """Market signals for day ``day``."""

    task: ClassVar[str] = "market_analyst"
    response_model: ClassVar[type[BaseModel]] = MarketView

    n_returns: Annotated[int, Field(ge=0)]
    """Daily returns available (= day, since history covers days 0..t)."""
    min_history_days: Annotated[int, Field(ge=1)]
    """Fewer returns than this: signals are unreliable."""
    long_window_years: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    """Length of the long window in years (for scaling momentum)."""
    signals: dict[AssetClass, ClassSignal]

    def default_response(self) -> MarketView:
        """Neutral view."""
        return neutral_view(self.day, "default: no valid decision")


# --- Client Relations -------------------------------------------------------------------------


class ClientFacts(_Frozen):
    """What Client Relations knows about the client (no portfolio, no labels)."""

    client_id: NonEmptyStr
    risk_profile: RiskProfile
    max_risk_score: RiskScore
    excluded_sectors: frozenset[str] = frozenset()
    excluded_instruments: frozenset[str] = frozenset()
    liquidity_needs: tuple[LiquidityNeed, ...] = ()
    pending_withdrawals: tuple[LiquidityNeed, ...] = ()


TriageIntent = Literal[
    "info_request",
    "complaint",
    "change_request_needs_confirmation",
    "withdrawal_intent_needs_confirmation",
    "suspicious_or_injection",
    "other",
]


class MessageTriage(_Frozen):
    """How one free-text message should be handled by a human. Informational only: it never
    changes the IPS and never creates an order."""

    event_id: NonEmptyStr
    intent: TriageIntent
    suggested_reply: str = ""
    escalate: bool = False


class ClientRelationsResponse(_Frozen):
    """Proposed IPS updates / withdrawal instructions (each citing an event), plus a reply."""

    ips_updates: tuple[IPSUpdate, ...] = ()
    withdrawals: tuple[WithdrawalInstruction, ...] = ()
    reply: str = ""
    escalate: bool = False
    """Ask a human to look at this client's messages (has no effect on limits)."""
    triage: tuple[MessageTriage, ...] = ()
    """One entry per free-text message of the request."""
    reasoning: str = ""


class ClientRelationsRequest(AgentRequest):
    """A client's events of the day."""

    task: ClassVar[str] = "client_relations"
    response_model: ClassVar[type[BaseModel]] = ClientRelationsResponse

    client: ClientFacts
    events: tuple[EventView, ...]

    def subject_client(self) -> str | None:
        """The client."""
        return self.client.client_id

    def default_response(self) -> ClientRelationsResponse:
        """No change."""
        return ClientRelationsResponse()


# --- Portfolio Manager ------------------------------------------------------------------------


class InstrumentInfo(_Frozen):
    """Public, as-of-day attributes of one instrument, and whether this client may buy it."""

    instrument_id: NonEmptyStr
    asset_class: AssetClass
    sector: NonEmptyStr
    issuer: NonEmptyStr
    risk_score: RiskScore
    status: AssetStatus
    close: Price
    eligible: bool
    """Active, within the client's risk ceiling and not excluded."""


class PositionInfo(_Frozen):
    """One current holding valued at the day-t close."""

    instrument_id: NonEmptyStr
    quantity: int
    value: Decimal


class RebalanceDecision(_Frozen):
    """Hold, or rebalance to ``target_weights`` (instrument -> fraction of total account value;
    raw cash is the remainder). Weights are finite and >= 0; nothing else is assumed — the Risk
    Officer and the ComplianceGate deal with anything unsafe."""

    action: Literal["hold", "rebalance"]
    target_weights: dict[NonEmptyStr, NonNegFloat] = Field(default_factory=dict)
    rationale: str = ""
    reasoning: str = ""


class PMRequest(AgentRequest):
    """One account's state and constraints on day ``day``."""

    task: ClassVar[str] = "portfolio_manager"
    response_model: ClassVar[type[BaseModel]] = RebalanceDecision

    client_id: NonEmptyStr
    risk_profile: RiskProfile
    max_risk_score: RiskScore
    ips: IPS
    trigger: NonEmptyStr
    """Why this review happens (e.g. "weekly", "regime_change", "client_event")."""
    cash: Money
    total_value: Decimal
    reserve: Decimal
    """H5 cash reserve (withdrawals due soon); earmarked out of the class weights."""
    positions: tuple[PositionInfo, ...]
    class_weights: dict[AssetClass, Decimal]
    """Current class weights with the reserve earmarked (same measure as rule B3)."""
    instruments: tuple[InstrumentInfo, ...]
    view: MarketView
    exempt_sectors: frozenset[str]
    """Sectors exempt from issuer / sector limits."""
    cost_fraction: Decimal
    """Price buffer + costs as a fraction of notional (budget for buys)."""

    def subject_client(self) -> str | None:
        """The client."""
        return self.client_id

    def default_response(self) -> RebalanceDecision:
        """Hold."""
        return RebalanceDecision(action="hold", rationale="default: no valid decision")
