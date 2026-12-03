"""Rule-based Client Relations: map each structured event to the proposal it authorises.

* ``profile_change``     -> IPSUpdate(new_profile=event.new_profile)
* ``exclusion_request``  -> IPSUpdate adding exactly the requested exclusions
* ``withdrawal_request`` -> WithdrawalInstruction with the event's amount and due day
* ``deposit``            -> nothing (a pure cash movement, booked by the ledger)
* ``client_message``     -> nothing but an acknowledgement. Free text never changes the IPS, so
  there is no keyword list to maintain and nothing an injection can exploit.
"""

from __future__ import annotations

from portfolio_sim.agents.schemas import ClientRelationsRequest, ClientRelationsResponse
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
    has_message = any(isinstance(e, MessageView) for e in req.events)
    return ClientRelationsResponse(
        ips_updates=tuple(updates),
        withdrawals=tuple(withdrawals),
        reply=ACKNOWLEDGEMENT if has_message else "",
    )
