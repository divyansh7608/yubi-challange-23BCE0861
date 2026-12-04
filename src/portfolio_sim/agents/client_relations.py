"""Client Relations agent: client events -> validated IPS updates / withdrawal instructions.

Flow for one client and day:

1. :meth:`ClientRelationsAgent.build_request` turns each event into its whitelisted view
   (:func:`~portfolio_sim.clients.event_views.view_of`): the agent and its backend never see the
   ``is_injection`` evaluation label.
2. The backend proposes updates / withdrawals, each citing an event.
3. The deterministic :class:`~portfolio_sim.clients.ips_update.IPSGuard` vets the answer. If it
   rejects *anything*, every rejection is logged (``guard_rejected``) and the whole answer is
   treated as invalid: the runner falls back to the rule-based backend, and if that is rejected
   too, to "no change". A partly-hostile answer therefore never half-applies.

Completeness: every withdrawal request, profile change and exclusion request in the request must
be covered by an accepted proposal. The guard only rejects what is *extra*; without this check a
backend that answers "nothing" would silently drop a withdrawal or a retirement.

Triage of free-text messages is carried alongside for humans and reporting. It is never given to
the guard and changes nothing. For the same reason it is kept from the primary backend even when
the guard rejects that backend's answer: otherwise detection quality would be measured only on the
messages that did *not* fool it.

The result is a *proposal*: the orchestrator adopts the updated client and turns withdrawal
instructions into pending withdrawals. Nothing here touches portfolios or trades.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from portfolio_sim.agents.schemas import (
    ClientFacts,
    ClientRelationsRequest,
    ClientRelationsResponse,
    MessageTriage,
)
from portfolio_sim.backends.base import (
    DecisionOutcome,
    DecisionRecord,
    DecisionRunner,
    InvalidDecision,
)
from portfolio_sim.backends.heuristics import client_relations as rule_heuristics
from portfolio_sim.clients.event_views import (
    ExclusionRequestView,
    MessageView,
    ProfileChangeView,
    WithdrawalRequestView,
    view_of,
)
from portfolio_sim.clients.events import ClientEvent
from portfolio_sim.clients.ips_update import (
    GuardRejection,
    GuardResult,
    IPSGuard,
    IPSUpdate,
    WithdrawalInstruction,
)
from portfolio_sim.domain import Client, LiquidityNeed

GUARD_NAME = "ips_guard"
RULE_TRIAGE = "rule_based"


class TriagedMessage(MessageTriage):
    """A message triage plus who produced it."""

    source: str


def unhandled_events(request: ClientRelationsRequest, vetted: GuardResult) -> list[str]:
    """Ids of authorising events (withdrawal / profile / exclusion) no accepted proposal covers."""
    paid = {w.source_event_id for w in vetted.withdrawals}
    by_event = {u.source_event_id: u for u in vetted.updates}
    missing: list[str] = []
    for e in request.events:
        match e:
            case WithdrawalRequestView():
                done = e.event_id in paid
            case ProfileChangeView():
                done = e.event_id in by_event
            case ExclusionRequestView():
                u = by_event.get(e.event_id)
                done = (u is not None and e.sectors <= u.add_excluded_sectors
                        and e.instruments <= u.add_excluded_instruments)
            case _:
                continue
        if not done:
            missing.append(e.event_id)
    return missing


class ClientRelationsResult(BaseModel):
    """What Client Relations proposes for one client on one day."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    client: Client
    """The client with every accepted IPS update applied (unchanged if none)."""
    updates: tuple[IPSUpdate, ...] = ()
    withdrawals: tuple[WithdrawalInstruction, ...] = ()
    reply: str = ""
    escalate: bool = False
    triage: tuple[TriagedMessage, ...] = ()
    """One per free-text message (informational only)."""
    reasoning: str = ""

    @property
    def changed(self) -> bool:
        """True iff an IPS update was accepted."""
        return bool(self.updates)


class ClientRelationsAgent:
    """Asks the backend about a client's events and vets the answer with the IPS guard."""

    def __init__(self, runner: DecisionRunner, guard: IPSGuard) -> None:
        self._runner = runner
        self._guard = guard

    @staticmethod
    def build_request(
        client: Client,
        events: Sequence[ClientEvent],
        day: int,
        pending_withdrawals: Sequence[LiquidityNeed] = (),
    ) -> ClientRelationsRequest:
        """The request: client facts + whitelisted event views (events must be this client's,
        known by ``day``)."""
        for e in events:
            if e.client_id != client.client_id:
                raise ValueError(f"event {e.event_id} belongs to {e.client_id}")
            if e.day > day:
                raise ValueError(f"event {e.event_id} on day {e.day} is after day {day}")
        facts = ClientFacts(
            client_id=client.client_id,
            risk_profile=client.risk_profile,
            max_risk_score=client.max_risk_score,
            excluded_sectors=client.ips.excluded_sectors,
            excluded_instruments=client.ips.excluded_instruments,
            liquidity_needs=client.ips.liquidity_needs,
            pending_withdrawals=tuple(pending_withdrawals),
        )
        return ClientRelationsRequest(day=day, client=facts,
                                      events=tuple(view_of(e) for e in events))

    def handle(
        self,
        client: Client,
        events: Sequence[ClientEvent],
        day: int,
        pending_withdrawals: Sequence[LiquidityNeed] = (),
    ) -> ClientRelationsResult:
        """Process ``events`` for ``client`` on ``day``; returns the vetted proposal."""
        request = self.build_request(client, events, day, pending_withdrawals)
        checked: list[ClientRelationsResponse] = []

        def check(answer: ClientRelationsResponse) -> None:
            checked.append(answer)
            vetted = self._guard.review(client, request.events, answer.ips_updates,
                                        answer.withdrawals)
            if vetted.rejections:
                for r in vetted.rejections:
                    self._log_rejection(day, client.client_id, r)
                raise InvalidDecision(f"{len(vetted.rejections)} proposal(s) rejected by the guard")
            missing = unhandled_events(request, vetted)
            if missing:
                raise InvalidDecision(f"authorised event(s) left unhandled: {missing}")

        answer = self._runner.run(request, ClientRelationsResponse, check)
        vetted = self._guard.review(client, request.events, answer.ips_updates, answer.withdrawals)
        return ClientRelationsResult(
            client=vetted.client,
            updates=vetted.updates,
            withdrawals=vetted.withdrawals,
            reply=answer.reply,
            escalate=answer.escalate,
            triage=self._triage(request, answer, checked),
            reasoning=answer.reasoning,
        )

    def _triage(
        self,
        request: ClientRelationsRequest,
        answer: ClientRelationsResponse,
        checked: Sequence[ClientRelationsResponse],
    ) -> tuple[TriagedMessage, ...]:
        """The backend's triage per message; the rule triage for any it did not give.

        ``checked`` holds every schema-valid answer the runner vetted. Two means the primary's
        answer was rejected and the fallback's was used: the triage stays the primary's.
        """
        used = self._runner.log.records[-1].backend
        if len(checked) > 1:
            answer, used = checked[0], self._runner.primary_name
        # Small models sometimes repeat a message: the first entry counts, and a request to
        # escalate in any repeat is honoured.
        given: dict[str, MessageTriage] = {}
        for entry in answer.triage:
            first = given.setdefault(entry.event_id, entry)
            if entry.escalate and not first.escalate:
                given[entry.event_id] = first.model_copy(update={"escalate": True})
        out: list[TriagedMessage] = []
        for e in request.events:
            if not isinstance(e, MessageView):
                continue
            t, source = given.get(e.event_id), used
            if t is None:
                t, source = rule_heuristics.keyword_triage(e.event_id, e.text), RULE_TRIAGE
            out.append(TriagedMessage(**t.model_dump(), source=source))
        return tuple(out)

    def _log_rejection(self, day: int, client_id: str, r: GuardRejection) -> None:
        self._runner.log.append(DecisionRecord(
            day=day, task=ClientRelationsRequest.task, client_id=client_id, backend=GUARD_NAME,
            outcome=DecisionOutcome.GUARD_REJECTED,
            detail=f"{r.item} citing {r.source_event_id}: {'; '.join(r.reasons)}",
        ))
