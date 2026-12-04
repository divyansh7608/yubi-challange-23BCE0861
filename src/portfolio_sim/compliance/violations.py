"""Audit records produced by the compliance gate and monitor (immutable, Pydantic)."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from portfolio_sim.domain import ApprovedOrder, Order


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RuleKind(StrEnum):
    """Rule families: structural gate checks, hard rules, band rules."""

    GATE = "gate"
    HARD = "hard"
    BAND = "band"


class Violation(_Frozen):
    """One rule failure, with enough context for the audit log."""

    rule_id: Annotated[str, Field(min_length=1)]
    kind: RuleKind
    client_id: str
    reason: Annotated[str, Field(min_length=1)]
    instrument_id: str | None = None
    key: str = ""
    """What the rule measured: an instrument, issuer, sector, ``class:max`` ..."""
    order_id: str | None = None


class Rejection(_Frozen):
    """An order the gate refused entirely, with every reason found."""

    order: Order
    violations: tuple[Violation, ...] = Field(min_length=1)


class Repair(_Frozen):
    """An order the gate approved at a smaller quantity, with the reasons for scaling it down."""

    original: Order
    approved_quantity: Annotated[int, Field(gt=0)]
    violations: tuple[Violation, ...] = Field(min_length=1)


class PermittedDeviation(_Frozen):
    """A band measure an approved *forced* batch was allowed to worsen under the IPS precedence
    policy: a B3 ``class:min`` measure, because the batch strictly reduced the B4 volatility
    excess, or sold an H1/H2 holding of that class, and worsened nothing else."""

    client_id: str
    rule_id: str
    key: str
    day: int
    """Decision day of the batch that opened (or extended) the deviation."""
    overridden_by: str = "B4"
    measure_before: Annotated[Decimal, Field(ge=0)]
    measure_after: Annotated[Decimal, Field(ge=0)]
    reason: str


class GateDecision(_Frozen):
    """Outcome of one gate review of one client's batch."""

    client_id: str
    day: int
    forced: bool
    """True iff this batch came through ``review_forced`` (monitor corrections)."""
    approved: tuple[ApprovedOrder, ...] = ()
    repaired: tuple[Repair, ...] = ()
    rejected: tuple[Rejection, ...] = ()
    permitted_deviations: tuple[PermittedDeviation, ...] = ()
    """Band measures the approved batch worsens under the precedence policy (forced only)."""

    @property
    def approval_ids(self) -> tuple[str, ...]:
        """Approval ids issued in this decision, in canonical order."""
        return tuple(a.approval_id for a in self.approved)


class PassiveBreach(_Frozen):
    """A breach detected by the daily monitor that no trade caused (drift, downgrade, ...)."""

    client_id: str
    rule_id: str
    key: str
    day: int
    measure: Annotated[Decimal, Field(ge=0)]
    """Size of the breach (weight/vol excess, cash shortfall, or position value)."""
    reason: str
    blocked: bool = False
    """True if curing needs trading a SUSPENDED instrument (the cure clock pauses)."""
