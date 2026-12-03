"""Scenario injections loaded from YAML (``config/scenarios/*.yaml``).

Timing convention: an event on day ``d`` happens overnight *before* day ``d``'s open. Day ``d``'s
open already reflects any price shock and ``state_at(d)`` shows the new rating/status, while
``state_at(d - 1)`` still shows the old one. Events therefore need ``d >= 1``.

Multi-day windows that run past the simulation horizon are truncated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain.models import BOND_CLASSES
from portfolio_sim.market.regimes import Regime
from portfolio_sim.market.universe import Universe

EventDay = Annotated[int, Field(ge=1)]
Duration = Annotated[int, Field(ge=1)]
InstrumentId = Annotated[str, Field(min_length=1)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class ScenarioError(ValueError):
    """A scenario is inconsistent with the universe or the simulation horizon."""


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    day: EventDay


class EquityCrash(_Event):
    """Shock to the ``market`` factor: total log shock ``ln(1 + magnitude)`` spread over the window."""

    type: Literal["equity_crash"] = "equity_crash"
    magnitude: Annotated[float, Field(gt=-1, lt=0)]
    duration_days: Duration = 1


class RateShock(_Event):
    """Parallel yield shift of ``shift_bp`` basis points added to the ``rates`` factor over the window."""

    type: Literal["rate_shock"] = "rate_shock"
    shift_bp: Finite
    duration_days: Duration = 1


class CreditDowngrade(_Event):
    """A bond is downgraded: new rating and (not lower) risk score from ``day``, plus a price jump."""

    type: Literal["credit_downgrade"] = "credit_downgrade"
    instrument_id: InstrumentId
    new_rating: InstrumentId
    new_risk_score: Annotated[int, Field(ge=1, le=5)]
    price_shock: Annotated[float, Field(gt=-1, le=0)] = 0.0


class CreditDefault(_Event):
    """A bond defaults: price = previous close * recovery_rate, frozen; status DEFAULTED forever."""

    type: Literal["credit_default"] = "credit_default"
    instrument_id: InstrumentId
    recovery_rate: Annotated[float, Field(gt=0, lt=1)]
    new_rating: InstrumentId = "D"
    new_risk_score: Annotated[int, Field(ge=1, le=5)] = 5


class Suspension(_Event):
    """Trading suspension: status SUSPENDED and price frozen; ``None`` duration = until the end."""

    type: Literal["suspension"] = "suspension"
    instrument_id: InstrumentId
    duration_days: Duration | None = None


class RegimeShift(_Event):
    """Force the hidden regime for a window (overrides the Markov chain on those days only)."""

    type: Literal["regime_shift"] = "regime_shift"
    regime: Regime
    duration_days: Duration


ScenarioEvent = Annotated[
    EquityCrash | RateShock | CreditDowngrade | CreditDefault | Suspension | RegimeShift,
    Field(discriminator="type"),
]
InstrumentEvent = CreditDowngrade | CreditDefault | Suspension


class Scenario(BaseModel):
    """A named list of events. An empty scenario is the baseline world."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: InstrumentId
    description: str = ""
    events: tuple[ScenarioEvent, ...] = ()


BASELINE = Scenario(name="baseline", description="no injected events")


def load_scenario(path: str | Path) -> Scenario:
    """Load and schema-validate a scenario YAML file (universe checks: :func:`validate_scenario`)."""
    return Scenario.model_validate(load_yaml(path))


def validate_scenario(scenario: Scenario, universe: Universe, n_days: int) -> None:
    """Check a scenario against a universe and horizon; raise :class:`ScenarioError` on problems.

    Rules: every event day is inside ``[1, n_days)``; instrument ids exist; credit events only hit
    bonds; a downgrade never lowers the risk score in force on its day; nothing happens to an
    instrument on or after its default day.
    """
    assets = universe.assets
    risk = {iid: a.risk_score for iid, a in assets.items()}
    defaulted_on: dict[str, int] = {}
    ordered = sorted(enumerate(scenario.events), key=lambda p: (p[1].day, p[0]))
    for _, ev in ordered:
        if ev.day >= n_days:
            raise ScenarioError(f"{ev.type} on day {ev.day} is outside horizon of {n_days} days")
        if not isinstance(ev, InstrumentEvent):
            continue
        iid = ev.instrument_id
        if iid not in assets:
            raise ScenarioError(f"{ev.type}: unknown instrument {iid!r}")
        if iid in defaulted_on:
            raise ScenarioError(
                f"{ev.type} on {iid} at day {ev.day} after its default on day {defaulted_on[iid]}"
            )
        if isinstance(ev, CreditDowngrade | CreditDefault):
            if assets[iid].asset_class not in BOND_CLASSES:
                raise ScenarioError(f"{ev.type}: {iid} is not a bond")
            if ev.new_risk_score < risk[iid]:
                raise ScenarioError(
                    f"{ev.type} on {iid} lowers risk_score {risk[iid]} -> {ev.new_risk_score}"
                )
            risk[iid] = ev.new_risk_score
        if isinstance(ev, CreditDefault):
            defaulted_on[iid] = ev.day
