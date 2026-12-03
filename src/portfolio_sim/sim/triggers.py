"""When does the Portfolio Manager review an account? (pure functions, no state)

* ``onboarding`` — day 0: every account starts in cash and is invested by the PM.
* ``client_event`` — the client had an event today (deposit, request, message, ...).
* ``credit_event`` — an instrument the client holds was downgraded or defaulted overnight
  (its as-of-day risk score rose or its status became DEFAULTED, vs. the previous day).
* ``regime_change`` — the Market Analyst's *estimated* regime differs from yesterday's view. The
  hidden simulator regime is never used: agents must infer it.
* ``weekly`` — scheduled review every ``cadence`` trading days.

When several apply, the first in :data:`TRIGGER_PRIORITY` is reported (any trigger means review).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping

from portfolio_sim.domain import AssetStatus
from portfolio_sim.market.state import MarketState

TRIGGER_PRIORITY: tuple[str, ...] = (
    "onboarding", "client_event", "credit_event", "regime_change", "weekly",
)


def is_scheduled(day: int, cadence: int) -> bool:
    """True on scheduled review days (every ``cadence`` days, starting at day 0)."""
    if cadence < 1:
        raise ValueError("cadence must be >= 1")
    return day % cadence == 0


def credit_events(previous: MarketState | None, current: MarketState) -> frozenset[str]:
    """Instruments downgraded (risk score up) or newly defaulted between the two days."""
    if previous is None:
        return frozenset()
    out: set[str] = set()
    for iid, a in current.assets.items():
        before = previous.assets.get(iid)
        if before is None:
            continue
        defaulted = a.status is AssetStatus.DEFAULTED and before.status is not AssetStatus.DEFAULTED
        if a.risk_score > before.risk_score or defaulted:
            out.add(iid)
    return frozenset(out)


def review_triggers(
    *,
    day: int,
    cadence: int,
    client_ids: Iterable[str],
    holdings: Mapping[str, Collection[str]],
    clients_with_events: Collection[str],
    credit_hit: Collection[str],
    regime_changed: bool,
) -> dict[str, str]:
    """``{client_id: trigger}`` for every client to review today (others are absent).

    ``holdings`` maps client id -> instrument ids currently held.
    """
    scheduled = is_scheduled(day, cadence)
    hit = set(credit_hit)
    out: dict[str, str] = {}
    for cid in sorted(client_ids):
        reasons = {
            "onboarding": day == 0,
            "client_event": cid in clients_with_events,
            "credit_event": bool(hit.intersection(holdings.get(cid, ()))),
            "regime_change": regime_changed,
            "weekly": scheduled,
        }
        for name in TRIGGER_PRIORITY:
            if reasons[name]:
                out[cid] = name
                break
    return out
