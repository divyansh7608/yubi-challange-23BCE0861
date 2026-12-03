"""Review triggers: schedule, onboarding, client events, credit events, regime change."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from portfolio_sim.domain import Asset, AssetStatus
from portfolio_sim.market import MarketState
from portfolio_sim.sim.triggers import (
    TRIGGER_PRIORITY,
    credit_events,
    is_scheduled,
    review_triggers,
)
from tests.unit.execution_factories import market_state

IDS = ("C1", "C2", "C3")


def triggers(**kw: object) -> dict[str, str]:
    base: dict[str, object] = {"day": 3, "cadence": 5, "client_ids": IDS, "holdings": {},
                               "clients_with_events": set(), "credit_hit": set(),
                               "regime_changed": False}
    base.update(kw)
    return review_triggers(**base)  # type: ignore[arg-type]


def with_asset(state: MarketState, iid: str, **changes: object) -> MarketState:
    assets = dict(state.assets)
    assets[iid] = Asset.model_validate({**assets[iid].model_dump(), **changes})
    return state.model_copy(update={"assets": assets})


def test_schedule() -> None:
    assert [d for d in range(12) if is_scheduled(d, 5)] == [0, 5, 10]
    assert all(is_scheduled(d, 1) for d in range(5))
    with pytest.raises(ValueError):
        is_scheduled(1, 0)


def test_no_trigger_no_review() -> None:
    assert triggers() == {}


def test_onboarding_reviews_everyone_on_day_0() -> None:
    assert triggers(day=0) == dict.fromkeys(IDS, "onboarding")


def test_weekly_reviews_everyone() -> None:
    assert triggers(day=10) == dict.fromkeys(IDS, "weekly")


def test_client_event_only_that_client() -> None:
    assert triggers(clients_with_events={"C2"}) == {"C2": "client_event"}


def test_credit_event_only_holders() -> None:
    t = triggers(holdings={"C1": {"AA_CORP_1"}, "C2": {"GSEC_5Y"}}, credit_hit={"AA_CORP_1"})
    assert t == {"C1": "credit_event"}


def test_regime_change_reviews_everyone() -> None:
    assert triggers(regime_changed=True) == dict.fromkeys(IDS, "regime_change")


def test_priority_and_sorted_order() -> None:
    t = triggers(day=5, clients_with_events={"C3"}, regime_changed=True,
                 holdings={"C2": {"X"}}, credit_hit={"X"})
    assert t == {"C1": "regime_change", "C2": "credit_event", "C3": "client_event"}
    assert list(t) == sorted(t)
    assert TRIGGER_PRIORITY[0] == "onboarding"


def test_credit_events_detects_downgrade_and_default_only() -> None:
    prev = market_state(4)
    assert credit_events(None, prev) == frozenset()
    assert credit_events(prev, market_state(5)) == frozenset()
    a = prev.assets["AA_CORP_1"]
    cur = with_asset(market_state(5), "AA_CORP_1", risk_score=a.risk_score + 1, rating="BBB")
    cur = with_asset(cur, "BBB_CORP_1", status=AssetStatus.DEFAULTED)
    cur = with_asset(cur, "BANKCO_EQ", status=AssetStatus.SUSPENDED)  # not a credit event
    assert credit_events(prev, cur) == frozenset({"AA_CORP_1", "BBB_CORP_1"})
    # a default that already happened is not a new event
    assert credit_events(cur, cur) == frozenset()


@given(day=st.integers(0, 600), cadence=st.integers(1, 30),
       events=st.sets(st.sampled_from(IDS)), regime=st.booleans())
def test_every_reviewed_client_has_a_valid_reason(day: int, cadence: int, events: set[str],
                                                  regime: bool) -> None:
    t = triggers(day=day, cadence=cadence, clients_with_events=events, regime_changed=regime)
    for cid, why in t.items():
        assert why in TRIGGER_PRIORITY
        assert cid in IDS
    expected_all = day == 0 or regime or day % cadence == 0
    assert set(t) == (set(IDS) if expected_all else events)
