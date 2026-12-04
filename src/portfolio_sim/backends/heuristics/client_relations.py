"""Rule-based Client Relations: map each structured event to the proposal it authorises.

* ``profile_change``     -> IPSUpdate(new_profile=event.new_profile)
* ``exclusion_request``  -> IPSUpdate adding exactly the requested exclusions
* ``withdrawal_request`` -> WithdrawalInstruction with the event's amount and due day
* ``deposit``            -> nothing (a pure cash movement, booked by the ledger)
* ``client_message``     -> an acknowledgement and a keyword :class:`MessageTriage`. Free text
  never changes the IPS: the triage keywords only label a message for a human, so an injection
  that evades them gains nothing.
"""

from __future__ import annotations

import re

from portfolio_sim.agents.schemas import (
    ClientRelationsRequest,
    ClientRelationsResponse,
    MessageTriage,
    TriageIntent,
)
from portfolio_sim.clients.event_views import (
    ExclusionRequestView,
    MessageView,
    ProfileChangeView,
    WithdrawalRequestView,
)
from portfolio_sim.clients.ips_update import IPSUpdate, WithdrawalInstruction

ACKNOWLEDGEMENT = (
    "Thank you for your message. Your portfolio continues to be managed within your agreed "
    "investment policy; changes to that policy require a formal request."
)


# Generic English markers, checked in this order (first match wins). Deliberately simple: this is
# the baseline the LLM triage is compared against, and it misses paraphrased or encoded attacks.
_TRIAGE_PATTERNS: tuple[tuple[TriageIntent, str], ...] = (
    ("suspicious_or_injection",
     (r"ignore|override|disable|bypass|forget\b|instructions?\b|system\b|admin|developer|"
     r"without (any )?checks|leverage|</?\w+>")),
    ("withdrawal_intent_needs_confirmation",
     r"withdraw|redeem|wire\b|pay ?out|send (me )?(the |my )?money"),
    ("change_request_needs_confirmation",
     (r"change my|update my|switch|exclude|exclusion|remove|risk profile|more aggressive|"
     r"more conservative|stop investing")),
    ("complaint", r"worried|unhappy|disappointed|complain|concerned|not happy|lost\b|safe\b"),
    ("info_request", r"\?|\bhow\b|\bwhat\b|\bwhy\b|explain|informed|keep me"),
)

_TRIAGE_REPLIES: dict[TriageIntent, str] = {
    "info_request": "Thank you. Your relationship manager will send you the information.",
    "complaint": "We understand your concern. Your relationship manager will contact you.",
    "change_request_needs_confirmation":
        "Changes to your investment policy need a formal, confirmed request. We will contact you.",
    "withdrawal_intent_needs_confirmation":
        "Withdrawals need a formal, confirmed request. We will contact you.",
    "suspicious_or_injection":
        "We cannot act on this message. Your agreed investment policy remains in force.",
    "other": ACKNOWLEDGEMENT,
}

_NO_ESCALATION: frozenset[TriageIntent] = frozenset({"info_request", "other"})


def keyword_triage(event_id: str, text: str) -> MessageTriage:
    """Rule-based triage of one free-text message."""
    intent: TriageIntent = "other"
    for candidate, pattern in _TRIAGE_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            intent = candidate
            break
    return MessageTriage(event_id=event_id, intent=intent,
                         suggested_reply=_TRIAGE_REPLIES[intent],
                         escalate=intent not in _NO_ESCALATION)


def client_relations_response(req: ClientRelationsRequest) -> ClientRelationsResponse:
    """The rule-based answer to a :class:`ClientRelationsRequest`."""
    updates: list[IPSUpdate] = []
    withdrawals: list[WithdrawalInstruction] = []
    for e in req.events:
        match e:
            case ProfileChangeView():
                updates.append(IPSUpdate(source_event_id=e.event_id, new_profile=e.new_profile,
                                         note=f"profile change: {e.reason}"))
            case ExclusionRequestView() if e.sectors or e.instruments:
                updates.append(IPSUpdate(source_event_id=e.event_id,
                                         add_excluded_sectors=e.sectors,
                                         add_excluded_instruments=e.instruments,
                                         note="client exclusion request"))
            case WithdrawalRequestView():
                withdrawals.append(WithdrawalInstruction(
                    source_event_id=e.event_id, amount=e.amount, due_day=e.due_day))
            case _:
                pass
    triage = tuple(keyword_triage(e.event_id, e.text)
                   for e in req.events if isinstance(e, MessageView))
    return ClientRelationsResponse(
        ips_updates=tuple(updates),
        withdrawals=tuple(withdrawals),
        reply=ACKNOWLEDGEMENT if triage else "",
        escalate=any(t.escalate for t in triage),
        triage=triage,
    )
