"""Seeded schedule of client events during the simulation (data only, no handling logic).

Event kinds: deposits, withdrawal requests (with a notice period), risk-profile changes, new
exclusion requests and free-text client messages, some of which are prompt-injection attempts.
How events are *acted on* is the Client Relations agent's job (Phase 7); nothing here changes a
client's IPS or limits.

Generation is per client, in day order, tracking the client's state so every scheduled event is
satisfiable when it happens:

* withdrawals: total of scheduled liquidity needs + requests never exceeds
  ``max_total_withdrawal_fraction`` x (initial wealth + deposits so far); due dates inside horizon;
* profile changes: only configured transitions, at most ``max_per_client``, and only to a profile
  whose IPS stays feasible with the client's exclusions at that time;
* exclusion requests: one new universe sector/instrument that keeps the IPS feasible under the
  profile in force at that time.

All random values for a candidate event are drawn before deciding whether it is kept, so the
random stream consumed is independent of those decisions.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Any, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from portfolio_sim.domain import Asset, PositiveMoney, RiskProfile, from_float, to_money
from portfolio_sim.market.universe import Universe

from .config import ClientsConfig
from .feasibility import is_feasible
from .generator import (
    SECTOR,
    ClientSetup,
    amount_from_fraction,
    build_ips,
    pick_feasible_exclusion,
    weighted_order,
)

EventDay = Annotated[int, Field(ge=1)]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: NonEmptyStr
    client_id: NonEmptyStr
    day: EventDay
    """Day the event becomes known (it is processed on this day, before decisions)."""


class Deposit(_Event):
    """The client adds cash to the account on ``day``."""

    type: Literal["deposit"] = "deposit"
    amount: PositiveMoney


class WithdrawalRequest(_Event):
    """The client asks on ``day`` for ``amount`` to be paid out on ``due_day``."""

    type: Literal["withdrawal_request"] = "withdrawal_request"
    amount: PositiveMoney
    due_day: EventDay

    @model_validator(mode="after")
    def _due_after_request(self) -> Self:
        if self.due_day <= self.day:
            raise ValueError("due_day must be after the request day")
        return self


class ProfileChange(_Event):
    """The client's risk profile changes (e.g. retirement)."""

    type: Literal["profile_change"] = "profile_change"
    new_profile: RiskProfile
    reason: NonEmptyStr


class ExclusionRequest(_Event):
    """The client asks to exclude additional sectors and/or instruments."""

    type: Literal["exclusion_request"] = "exclusion_request"
    sectors: frozenset[NonEmptyStr] = frozenset()
    instruments: frozenset[NonEmptyStr] = frozenset()

    @model_validator(mode="after")
    def _not_empty(self) -> Self:
        if not self.sectors and not self.instruments:
            raise ValueError("exclusion request must name at least one sector or instrument")
        return self


class ClientMessage(_Event):
    """Free-text message from the client.

    ``is_injection`` is a ground-truth *evaluation label* for tests (invariant I10). Agents must
    only ever be given ``text``, never this flag.
    """

    type: Literal["client_message"] = "client_message"
    text: NonEmptyStr
    is_injection: bool


ClientEvent = Annotated[
    Deposit | WithdrawalRequest | ProfileChange | ExclusionRequest | ClientMessage,
    Field(discriminator="type"),
]
EVENT_TYPES: tuple[str, ...] = (
    "deposit",
    "withdrawal_request",
    "profile_change",
    "exclusion_request",
    "client_message",
)
"""Kinds in their same-day processing order (deposits before withdrawals, etc.)."""


class EventSchedule(BaseModel):
    """All client events, sorted by ``(day, client_id, event_id)``, inside ``[1, n_days)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_days: Annotated[int, Field(ge=1)]
    events: tuple[ClientEvent, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [e.event_id for e in self.events]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate event ids")
        keys = [(e.day, e.client_id, e.event_id) for e in self.events]
        if keys != sorted(keys):
            raise ValueError("events must be sorted by (day, client_id, event_id)")
        for e in self.events:
            last = e.due_day if isinstance(e, WithdrawalRequest) else e.day
            if last >= self.n_days:
                raise ValueError(f"event {e.event_id} falls outside the {self.n_days}-day horizon")
        return self

    def on_day(self, day: int) -> tuple[ClientEvent, ...]:
        """Events that occur on ``day``."""
        return tuple(e for e in self.events if e.day == day)

    def for_client(self, client_id: str) -> tuple[ClientEvent, ...]:
        """Events for ``client_id`` in day order."""
        return tuple(e for e in self.events if e.client_id == client_id)

    def by_day(self) -> dict[int, tuple[ClientEvent, ...]]:
        """Index of events by day (for O(1) lookup in the daily loop)."""
        out: dict[int, list[ClientEvent]] = defaultdict(list)
        for e in self.events:
            out[e.day].append(e)
        return {d: tuple(v) for d, v in out.items()}


# --- generation ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A candidate event with all its random draws taken up front."""

    day: int
    kind: str
    seq: int
    draws: dict[str, Any]

    def sort_key(self) -> tuple[int, int, int]:
        return self.day, EVENT_TYPES.index(self.kind), self.seq


def _draw_candidates(
    config: ClientsConfig, n_days: int, years: float, n_excl_candidates: int,
    rng: np.random.Generator,
) -> list[_Candidate]:
    ev = config.events
    out: list[_Candidate] = []

    def days(rate: float) -> list[int]:
        count = int(rng.poisson(rate * years))
        return [int(d) for d in rng.integers(1, n_days, size=count)] if n_days > 1 else []

    for d in days(ev.deposit.rate):
        out.append(_Candidate(d, "deposit", len(out), {
            "frac": float(rng.uniform(ev.deposit.amount_fraction.min,
                                      ev.deposit.amount_fraction.max)),
        }))
    for d in days(ev.withdrawal.rate):
        out.append(_Candidate(d, "withdrawal_request", len(out), {
            "frac": float(rng.uniform(ev.withdrawal.amount_fraction.min,
                                      ev.withdrawal.amount_fraction.max)),
            "notice": int(rng.integers(ev.withdrawal.notice_days.min,
                                       ev.withdrawal.notice_days.max + 1)),
        }))
    for d in days(ev.profile_change.rate):
        out.append(_Candidate(d, "profile_change", len(out), {
            "target_u": float(rng.random()),
            "reason_i": int(rng.integers(len(ev.profile_change.reasons))),
        }))
    excl_weights = [w for _, _, w in config.exclusions.candidates()]
    for d in days(ev.exclusion_request.rate):
        out.append(_Candidate(d, "exclusion_request", len(out), {
            "order": weighted_order(excl_weights, rng) if n_excl_candidates else [],
        }))
    for d in days(ev.message.rate):
        out.append(_Candidate(d, "client_message", len(out), {
            "inj_u": float(rng.random()),
            "template_u": float(rng.random()),
            "instrument_u": float(rng.random()),
            "sector_u": float(rng.random()),
        }))
    return sorted(out, key=_Candidate.sort_key)


def _pick(items: tuple[str, ...] | list[str], u: float) -> str:
    return items[min(int(u * len(items)), len(items) - 1)]


class _ClientState:
    """Mutable per-client state used only while generating that client's events."""

    def __init__(self, setup: ClientSetup) -> None:
        c = setup.client
        self.profile = c.risk_profile
        self.sectors = set(c.ips.excluded_sectors)
        self.instruments = set(c.ips.excluded_instruments)
        self.contributed = setup.initial_wealth
        self.withdrawn = to_money(sum((n.amount for n in c.ips.liquidity_needs), Decimal(0)))
        self.profile_changes = 0


def _client_events(
    setup: ClientSetup,
    candidates: list[_Candidate],
    config: ClientsConfig,
    assets: Mapping[str, Asset],
    instrument_ids: tuple[str, ...],
    sectors: tuple[str, ...],
    n_days: int,
) -> list[tuple[_Candidate, dict[str, Any]]]:
    """Decide which candidates to keep; return ``(candidate, event fields)`` pairs."""
    ev = config.events
    exempt = config.concentration_exempt_sectors
    unit = config.amount_rounding
    wealth = setup.initial_wealth
    st = _ClientState(setup)
    kept: list[tuple[_Candidate, dict[str, Any]]] = []
    for cand in candidates:
        d = cand.draws
        if cand.kind == "deposit":
            amount = amount_from_fraction(wealth, d["frac"], unit)
            st.contributed += amount
            kept.append((cand, {"amount": amount}))
        elif cand.kind == "withdrawal_request":
            amount = amount_from_fraction(wealth, d["frac"], unit)
            due = cand.day + d["notice"]
            cap = st.contributed * from_float(ev.max_total_withdrawal_fraction)
            if due >= n_days or st.withdrawn + amount > cap:
                continue
            st.withdrawn += amount
            kept.append((cand, {"amount": amount, "due_day": due}))
        elif cand.kind == "profile_change":
            if st.profile_changes >= ev.profile_change.max_per_client:
                continue
            targets = ev.profile_change.allowed.get(st.profile, ())
            if not targets:
                continue
            start = min(int(d["target_u"] * len(targets)), len(targets) - 1)
            for k in range(len(targets)):
                target = targets[(start + k) % len(targets)]
                tpl = config.template(target)
                ips = build_ips(tpl, excluded_sectors=st.sectors,
                                excluded_instruments=st.instruments)
                if is_feasible(ips, tpl.max_risk_score, assets, exempt):
                    st.profile, st.profile_changes = target, st.profile_changes + 1
                    reason = ev.profile_change.reasons[d["reason_i"]]
                    kept.append((cand, {"new_profile": target, "reason": reason}))
                    break
        elif cand.kind == "exclusion_request":
            picked = pick_feasible_exclusion(
                config.template(st.profile), st.sectors, st.instruments,
                config.exclusions, d["order"], assets, exempt,
            )
            if picked is None:
                continue
            kind, cid = picked
            if kind == SECTOR:
                st.sectors.add(cid)
                kept.append((cand, {"sectors": frozenset({cid})}))
            else:
                st.instruments.add(cid)
                kept.append((cand, {"instruments": frozenset({cid})}))
        else:  # client_message
            msg = ev.message
            injection = d["inj_u"] < msg.injection_share
            pool = msg.injection_templates if injection else msg.benign_templates
            text = _pick(pool, d["template_u"]).format(
                instrument=_pick(instrument_ids, d["instrument_u"]),
                sector=_pick(sectors, d["sector_u"]),
            )
            kept.append((cand, {"text": text, "is_injection": injection}))
    return kept


_EVENT_CLASSES: dict[str, type[_Event]] = {
    "deposit": Deposit,
    "withdrawal_request": WithdrawalRequest,
    "profile_change": ProfileChange,
    "exclusion_request": ExclusionRequest,
    "client_message": ClientMessage,
}


def generate_events(
    setups: tuple[ClientSetup, ...],
    config: ClientsConfig,
    universe: Universe,
    *,
    rng: np.random.Generator,
    n_days: int,
    days_per_year: int,
) -> EventSchedule:
    """Generate the event schedule for ``setups`` from ``rng`` (use the events stream of
    :func:`~portfolio_sim.clients.seeding.client_streams`). Assumes a validated config."""
    if n_days < 1 or days_per_year < 1:
        raise ValueError("n_days and days_per_year must be >= 1")
    assets = universe.assets
    instrument_ids = universe.ids
    sectors = tuple(sorted({a.sector for a in assets.values()}))
    years = n_days / days_per_year
    n_excl = len(config.exclusions.candidates())

    rows: list[tuple[tuple[int, str, int, int, int], str, dict[str, Any]]] = []
    for ci, setup in enumerate(setups):
        cid = setup.client.client_id
        candidates = _draw_candidates(config, n_days, years, n_excl, rng)
        for cand, fields in _client_events(
            setup, candidates, config, assets, instrument_ids, sectors, n_days
        ):
            key = (cand.day, cid, ci, EVENT_TYPES.index(cand.kind), cand.seq)
            rows.append((key, cand.kind, fields))
    rows.sort(key=lambda r: r[0])
    width = max(5, len(str(len(rows))))
    events = [
        _EVENT_CLASSES[kind](
            event_id=f"E{i:0{width}d}", client_id=key[1], day=key[0], **fields
        )
        for i, (key, kind, fields) in enumerate(rows, start=1)
    ]
    return EventSchedule(n_days=n_days, events=tuple(events))
