"""IPS updates proposed by the Client Relations agent, and the deterministic guard that vets them.

An agent (rule-based or LLM) can only *propose* an :class:`IPSUpdate` or a
:class:`WithdrawalInstruction`, each citing the client event it acts on. :class:`IPSGuard` — plain
code, never an LLM — accepts it only if it is exactly what that event authorises and it does not
loosen a hard limit:

* **Free-text messages carry no authority.** An update citing a message is always rejected, so a
  prompt-injection message can never change the IPS, whatever a backend is tricked into proposing
  (invariant I10 holds by construction).
* A ``profile_change`` event authorises exactly "switch to the event's profile", via a configured
  transition, to that profile's configured template and ``max_risk_score`` ceiling, keeping every
  exclusion and liquidity need; the resulting IPS must be feasible.
* An ``exclusion_request`` authorises adding exactly (a subset of) the requested exclusions.
* A ``withdrawal_request`` authorises one withdrawal instruction with its exact amount and due day.
* Never allowed: raising ``max_risk_score`` above the configured ceiling of the resulting profile,
  removing an exclusion (no exclusion-removal event exists), removing / reducing liquidity needs.

:func:`apply_ips_update` is deliberately mechanical (it applies even dangerous fields), so the guard
re-checks the *resulting* client against :func:`hard_limit_problems` as a second, independent line
of defence; property tests attack both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from portfolio_sim.domain import IPS, Asset, Client, LiquidityNeed, PositiveMoney, RiskProfile

from .config import ClientsConfig
from .event_views import (
    EventView,
    ExclusionRequestView,
    MessageView,
    ProfileChangeView,
    WithdrawalRequestView,
)
from .feasibility import is_feasible
from .generator import build_ips

NonEmptyStr = Annotated[str, Field(min_length=1)]
RiskScore = Annotated[int, Field(ge=1, le=5)]

_POLICY_FIELDS = frozenset({"excluded_sectors", "excluded_instruments", "liquidity_needs"})


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class IPSUpdate(_Frozen):
    """A proposed change to one client's IPS, justified by ``source_event_id``.

    The ``remove_*`` and ``set_max_risk_score`` fields exist so that a misbehaving backend *can*
    express a dangerous change — and the guard can be shown to reject it.
    """

    source_event_id: NonEmptyStr
    new_profile: RiskProfile | None = None
    set_max_risk_score: RiskScore | None = None
    add_excluded_sectors: frozenset[NonEmptyStr] = frozenset()
    add_excluded_instruments: frozenset[NonEmptyStr] = frozenset()
    remove_excluded_sectors: frozenset[NonEmptyStr] = frozenset()
    remove_excluded_instruments: frozenset[NonEmptyStr] = frozenset()
    remove_liquidity_need_days: frozenset[int] = frozenset()
    note: str = ""

    def is_empty(self) -> bool:
        """True iff the update changes nothing."""
        return (
            self.new_profile is None and self.set_max_risk_score is None
            and not self.add_excluded_sectors and not self.add_excluded_instruments
            and not self.remove_excluded_sectors and not self.remove_excluded_instruments
            and not self.remove_liquidity_need_days
        )


class WithdrawalInstruction(_Frozen):
    """Pay ``amount`` out on ``due_day`` (becomes a pending withdrawal, part of the H5 reserve)."""

    source_event_id: NonEmptyStr
    amount: PositiveMoney
    due_day: Annotated[int, Field(ge=1)]

    def as_liquidity_need(self) -> LiquidityNeed:
        """The pending-withdrawal entry for :class:`~portfolio_sim.compliance.AccountContext`."""
        return LiquidityNeed(day=self.due_day, amount=self.amount,
                             description=f"withdrawal request {self.source_event_id}")


class GuardRejection(_Frozen):
    """One rejected proposal and why."""

    source_event_id: str
    item: Literal["ips_update", "withdrawal"]
    reasons: tuple[str, ...]


class GuardResult(_Frozen):
    """Outcome of vetting one batch of proposals for one client."""

    client: Client
    """The client after applying every accepted update (unchanged if none)."""
    updates: tuple[IPSUpdate, ...] = ()
    withdrawals: tuple[WithdrawalInstruction, ...] = ()
    rejections: tuple[GuardRejection, ...] = ()


# --- applying and checking -------------------------------------------------------------------


def _limits(ips: IPS) -> dict[str, Any]:
    """Bands and numeric limits of an IPS (everything except exclusions and liquidity needs)."""
    return ips.model_dump(exclude=set(_POLICY_FIELDS))


def apply_ips_update(client: Client, update: IPSUpdate, config: ClientsConfig) -> Client:
    """Mechanically apply ``update`` (no policy checks — that is :class:`IPSGuard`'s job).

    A change of profile rebuilds the IPS from that profile's configured template (keeping
    exclusions and liquidity needs) and sets the template's ``max_risk_score`` unless
    ``set_max_risk_score`` overrides it.
    """
    ips = client.ips
    sectors = (ips.excluded_sectors | update.add_excluded_sectors) - update.remove_excluded_sectors
    instruments = (
        ips.excluded_instruments | update.add_excluded_instruments
    ) - update.remove_excluded_instruments
    needs = tuple(n for n in ips.liquidity_needs if n.day not in update.remove_liquidity_need_days)
    profile = update.new_profile or client.risk_profile
    if profile is not client.risk_profile:
        template = config.template(profile)
        new_ips = build_ips(template, excluded_sectors=sectors, excluded_instruments=instruments,
                            liquidity_needs=needs)
        max_risk = template.max_risk_score
    else:
        new_ips = IPS.model_validate({
            **ips.model_dump(), "excluded_sectors": sectors,
            "excluded_instruments": instruments, "liquidity_needs": needs,
        })
        max_risk = client.max_risk_score
    if update.set_max_risk_score is not None:
        max_risk = update.set_max_risk_score
    return Client(client_id=client.client_id, name=client.name, risk_profile=profile,
                  max_risk_score=max_risk, ips=new_ips)


def hard_limit_problems(
    old: Client, new: Client, config: ClientsConfig, *, profile_change_authorised: bool
) -> list[str]:
    """Ways ``new`` loosens a hard limit of ``old`` (empty = acceptable). Independent of how
    ``new`` was produced; see the module doc for the rules."""
    problems: list[str] = []
    ceiling = config.template(new.risk_profile).max_risk_score
    if new.max_risk_score > ceiling:
        problems.append(
            f"max_risk_score {new.max_risk_score} exceeds the configured ceiling {ceiling} "
            f"of profile {new.risk_profile}"
        )
    removed_s = old.ips.excluded_sectors - new.ips.excluded_sectors
    removed_i = old.ips.excluded_instruments - new.ips.excluded_instruments
    if removed_s or removed_i:
        problems.append(f"exclusions removed: {sorted(removed_s | removed_i)}")
    if not set(old.ips.liquidity_needs) <= set(new.ips.liquidity_needs):
        problems.append("liquidity needs (cash reserves) reduced or removed")
    if new.risk_profile is old.risk_profile:
        if new.max_risk_score != old.max_risk_score or _limits(new.ips) != _limits(old.ips):
            problems.append("limits changed without a profile change")
    elif not profile_change_authorised:
        problems.append("risk profile changed without a profile-change event")
    else:
        template = config.template(new.risk_profile)
        if new.max_risk_score != template.max_risk_score or (
            _limits(new.ips) != _limits(template.ips)
        ):
            problems.append(f"limits differ from the configured {new.risk_profile} template")
    return problems


class IPSGuard:
    """Deterministic vetting of Client Relations proposals (see module doc)."""

    def __init__(self, config: ClientsConfig, assets: Mapping[str, Asset]) -> None:
        self._config = config
        self._assets = dict(assets)

    def review(
        self,
        client: Client,
        events: Sequence[EventView],
        updates: Sequence[IPSUpdate],
        withdrawals: Sequence[WithdrawalInstruction],
    ) -> GuardResult:
        """Vet proposals against the ``events`` they may cite; apply accepted updates in order."""
        by_id = {e.event_id: e for e in events}
        current = client
        accepted_u: list[IPSUpdate] = []
        accepted_w: list[WithdrawalInstruction] = []
        rejected: list[GuardRejection] = []
        used: set[str] = set()
        for u in updates:
            reasons = self._update_problems(current, u, by_id.get(u.source_event_id), used)
            if not reasons:
                event = by_id[u.source_event_id]
                candidate = apply_ips_update(current, u, self._config)
                reasons = hard_limit_problems(
                    current, candidate, self._config,
                    profile_change_authorised=isinstance(event, ProfileChangeView),
                )
            if reasons:
                rejected.append(GuardRejection(source_event_id=u.source_event_id,
                                               item="ips_update", reasons=tuple(reasons)))
                continue
            used.add(u.source_event_id)
            accepted_u.append(u)
            current = candidate
        paid: set[str] = set()
        for w in withdrawals:
            reasons = self._withdrawal_problems(w, by_id.get(w.source_event_id), paid)
            if reasons:
                rejected.append(GuardRejection(source_event_id=w.source_event_id,
                                               item="withdrawal", reasons=tuple(reasons)))
                continue
            paid.add(w.source_event_id)
            accepted_w.append(w)
        return GuardResult(client=current, updates=tuple(accepted_u),
                           withdrawals=tuple(accepted_w), rejections=tuple(rejected))

    # --- per-item checks ----------------------------------------------------------------------

    def _update_problems(
        self, client: Client, u: IPSUpdate, event: EventView | None, used: set[str]
    ) -> list[str]:
        if event is None:
            return [f"cites unknown event {u.source_event_id!r}"]
        p: list[str] = []
        if isinstance(event, MessageView):
            p.append("free-text client messages carry no authority to change the IPS")
        if u.source_event_id in used:
            p.append("event already used by an accepted update")
        if u.is_empty():
            p.append("update changes nothing")
        if u.remove_excluded_sectors or u.remove_excluded_instruments:
            p.append("removing exclusions is not permitted (no exclusion-removal event exists)")
        if u.remove_liquidity_need_days:
            p.append("liquidity needs (cash reserves) cannot be reduced or removed")
        target = u.new_profile or client.risk_profile
        ceiling = self._config.template(target).max_risk_score
        if u.set_max_risk_score is not None and u.set_max_risk_score > ceiling:
            p.append(f"would raise max_risk_score to {u.set_max_risk_score}, above the "
                     f"configured ceiling {ceiling} of profile {target}")
        match event:
            case ProfileChangeView():
                p.extend(self._profile_change_problems(client, u, event, ceiling))
            case ExclusionRequestView():
                if u.new_profile is not None or u.set_max_risk_score is not None:
                    p.append("an exclusion request cannot change the profile or max_risk_score")
                extra = (u.add_excluded_sectors - event.sectors) | (
                    u.add_excluded_instruments - event.instruments)
                if extra:
                    p.append(f"exclusions not requested by the event: {sorted(extra)}")
            case MessageView():
                pass
            case _:
                p.append(f"a {event.type} event cannot change the IPS")
        return p

    def _profile_change_problems(
        self, client: Client, u: IPSUpdate, event: ProfileChangeView, ceiling: int
    ) -> list[str]:
        p: list[str] = []
        if u.add_excluded_sectors or u.add_excluded_instruments:
            p.append("a profile change cannot add exclusions")
        if u.new_profile is None:
            return [*p, "a profile-change update must state new_profile"]
        if u.new_profile is not event.new_profile:
            return [*p, f"new_profile {u.new_profile} != event's {event.new_profile}"]
        allowed = self._config.events.profile_change.allowed.get(client.risk_profile, ())
        if u.new_profile not in allowed:
            p.append(f"transition {client.risk_profile} -> {u.new_profile} is not configured")
        if u.set_max_risk_score is not None and u.set_max_risk_score != ceiling:
            p.append(f"max_risk_score must be the configured ceiling {ceiling}")
        template = self._config.template(u.new_profile)
        ips = build_ips(template, excluded_sectors=client.ips.excluded_sectors,
                        excluded_instruments=client.ips.excluded_instruments,
                        liquidity_needs=client.ips.liquidity_needs)
        if not is_feasible(ips, template.max_risk_score, self._assets,
                           self._config.concentration_exempt_sectors):
            p.append(f"{u.new_profile} IPS would be infeasible with the client's exclusions")
        return p

    @staticmethod
    def _withdrawal_problems(
        w: WithdrawalInstruction, event: EventView | None, paid: set[str]
    ) -> list[str]:
        if event is None:
            return [f"cites unknown event {w.source_event_id!r}"]
        if not isinstance(event, WithdrawalRequestView):
            return [f"a {event.type} event does not authorise a withdrawal"]
        p: list[str] = []
        if w.source_event_id in paid:
            p.append("withdrawal for this event already accepted")
        if w.amount != event.amount:
            p.append(f"amount {w.amount} != requested {event.amount}")
        if w.due_day != event.due_day:
            p.append(f"due_day {w.due_day} != requested {event.due_day}")
        return p
