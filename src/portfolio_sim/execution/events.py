"""Audit records produced by the execution engine (immutable Pydantic models)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from portfolio_sim.domain import Trade


class EventKind(StrEnum):
    """Everything the engine can do with an approval."""

    QUEUED = "queued"
    REJECTED_NOT_APPROVED = "rejected_not_approved"
    REJECTED_REPLAY = "rejected_replay"
    REJECTED_DUPLICATE_ORDER = "rejected_duplicate_order"
    REJECTED_UNVERIFIED = "rejected_unverified"
    REJECTED_STALE = "rejected_stale"
    CANCELLED_STALE = "cancelled_stale"
    CANCELLED_UNKNOWN = "cancelled_unknown"
    CANCELLED_SUSPENDED = "cancelled_suspended"
    CANCELLED_NOT_ACTIVE = "cancelled_not_active"
    CANCELLED_NO_HOLDING = "cancelled_no_holding"
    CANCELLED_CASH = "cancelled_cash"
    CANCELLED_ZERO_NOTIONAL = "cancelled_zero_notional"
    CLIPPED_HOLDING = "clipped_holding"
    SCALED_CASH = "scaled_cash"
    FILLED = "filled"


REJECTIONS: frozenset[EventKind] = frozenset(k for k in EventKind if k.startswith("rejected"))
CANCELLATIONS: frozenset[EventKind] = frozenset(k for k in EventKind if k.startswith("cancelled"))


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExecutionEvent(_Frozen):
    """One line of the engine's audit log."""

    kind: EventKind
    day: int | None = None
    """Fill day for fill-time events; decision day for submit-time events (None if unknown)."""
    approval_id: str | None = None
    order_id: str | None = None
    client_id: str | None = None
    instrument_id: str | None = None
    requested_quantity: int | None = None
    filled_quantity: int | None = None
    trade_id: str | None = None
    reason: str = ""


class SubmitResult(_Frozen):
    """Outcome of :meth:`ExecutionEngine.submit`."""

    accepted: bool
    event: ExecutionEvent


class DayReport(_Frozen):
    """Everything that happened in one :meth:`ExecutionEngine.execute_day` call."""

    day: int
    trades: tuple[Trade, ...]
    events: tuple[ExecutionEvent, ...]
