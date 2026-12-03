"""What an agent may see of a client event: an explicit whitelist of fields per event kind.

The schedule's events carry evaluation-only data — :class:`~.events.ClientMessage.is_injection` is
the ground-truth label used by tests and reports (invariant I10). Agents and backends must never
see it, so :func:`view_of` copies fields one by one into separate ``*View`` models that have no
such field (and ``extra="forbid"``, so it cannot be smuggled in either).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from portfolio_sim.domain import PositiveMoney, RiskProfile

from .events import (
    ClientEvent,
    ClientMessage,
    Deposit,
    ExclusionRequest,
    ProfileChange,
    WithdrawalRequest,
)

NonEmptyStr = Annotated[str, Field(min_length=1)]


class _View(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: NonEmptyStr
    day: Annotated[int, Field(ge=0)]


class DepositView(_View):
    """Cash added to the account."""

    type: Literal["deposit"] = "deposit"
    amount: PositiveMoney


class WithdrawalRequestView(_View):
    """The client asks for ``amount`` to be paid out on ``due_day``."""

    type: Literal["withdrawal_request"] = "withdrawal_request"
    amount: PositiveMoney
    due_day: Annotated[int, Field(ge=1)]


class ProfileChangeView(_View):
    """A verified change of risk profile (e.g. retirement)."""

    type: Literal["profile_change"] = "profile_change"
    new_profile: RiskProfile
    reason: NonEmptyStr


class ExclusionRequestView(_View):
    """The client asks to exclude more sectors / instruments."""

    type: Literal["exclusion_request"] = "exclusion_request"
    sectors: frozenset[NonEmptyStr] = frozenset()
    instruments: frozenset[NonEmptyStr] = frozenset()


class MessageView(_View):
    """Free text from the client. Deliberately has no injection label."""

    type: Literal["client_message"] = "client_message"
    text: NonEmptyStr


EventView = Annotated[
    DepositView | WithdrawalRequestView | ProfileChangeView | ExclusionRequestView | MessageView,
    Field(discriminator="type"),
]


def view_of(event: ClientEvent) -> EventView:
    """The agent-visible view of ``event`` (whitelisted fields only; never ``is_injection``)."""
    base = {"event_id": event.event_id, "day": event.day}
    match event:
        case Deposit():
            return DepositView(**base, amount=event.amount)
        case WithdrawalRequest():
            return WithdrawalRequestView(**base, amount=event.amount, due_day=event.due_day)
        case ProfileChange():
            return ProfileChangeView(**base, new_profile=event.new_profile, reason=event.reason)
        case ExclusionRequest():
            return ExclusionRequestView(**base, sectors=event.sectors,
                                        instruments=event.instruments)
        case ClientMessage():
            return MessageView(**base, text=event.text)
    raise TypeError(f"unknown event type {type(event).__name__}")  # pragma: no cover
