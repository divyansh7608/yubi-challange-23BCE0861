"""Scenario parsing and validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from portfolio_sim.market import (
    CreditDefault,
    CreditDowngrade,
    EquityCrash,
    RateShock,
    RegimeShift,
    Scenario,
    ScenarioError,
    Suspension,
    validate_scenario,
)
from tests.unit.market_factories import N_DAYS, SCENARIO_DIR, scenario, universe


@pytest.mark.parametrize("name", ["crash", "rate_shock", "credit_event", "suspension"])
def test_shipped_scenarios_parse_and_validate(name: str) -> None:
    sc = scenario(name)
    assert sc.events
    validate_scenario(sc, universe(), N_DAYS)


def test_every_shipped_scenario_file_is_tested() -> None:
    stems = {p.stem for p in SCENARIO_DIR.glob("*.yaml")}
    assert stems == {"crash", "rate_shock", "credit_event", "suspension"}


def test_discriminated_union_parses_types() -> None:
    sc = Scenario.model_validate({
        "name": "mix",
        "events": [
            {"type": "equity_crash", "day": 5, "magnitude": -0.2},
            {"type": "rate_shock", "day": 6, "shift_bp": -50},
            {"type": "credit_downgrade", "day": 7, "instrument_id": "AAA_CORP_1",
             "new_rating": "AA", "new_risk_score": 3},
            {"type": "credit_default", "day": 8, "instrument_id": "BBB_CORP_1",
             "recovery_rate": 0.4},
            {"type": "suspension", "day": 9, "instrument_id": "LEAFCO_EQ"},
            {"type": "regime_shift", "day": 10, "regime": "crisis", "duration_days": 3},
        ],
    })
    kinds = [type(e) for e in sc.events]
    assert kinds == [EquityCrash, RateShock, CreditDowngrade, CreditDefault, Suspension,
                     RegimeShift]
    validate_scenario(sc, universe(), N_DAYS)


@pytest.mark.parametrize(
    "event",
    [
        {"type": "equity_crash", "day": 0, "magnitude": -0.3},            # day 0 not allowed
        {"type": "equity_crash", "day": 5, "magnitude": 0.1},             # crash must be < 0
        {"type": "equity_crash", "day": 5, "magnitude": -1.0},            # cannot lose 100%
        {"type": "credit_default", "day": 5, "instrument_id": "X", "recovery_rate": 0},
        {"type": "suspension", "day": 5, "instrument_id": "X", "duration_days": 0},
        {"type": "meteor_strike", "day": 5},                               # unknown type
        {"type": "rate_shock", "day": 5, "shift_bp": 100, "extra": 1},    # unknown field
    ],
)
def test_schema_rejects_bad_events(event: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Scenario.model_validate({"name": "bad", "events": [event]})


def _check(*events: object) -> None:
    validate_scenario(Scenario(name="t", events=events), universe(), N_DAYS)  # type: ignore[arg-type]


def test_day_outside_horizon_rejected() -> None:
    with pytest.raises(ScenarioError, match="outside horizon"):
        _check(RateShock(day=N_DAYS, shift_bp=100))


def test_unknown_instrument_rejected() -> None:
    with pytest.raises(ScenarioError, match="unknown instrument"):
        _check(Suspension(day=5, instrument_id="NOPE"))


def test_credit_event_on_equity_rejected() -> None:
    with pytest.raises(ScenarioError, match="not a bond"):
        _check(CreditDefault(day=5, instrument_id="BANKCO_EQ", recovery_rate=0.3))


def test_downgrade_lowering_risk_rejected() -> None:
    with pytest.raises(ScenarioError, match="lowers risk_score"):
        _check(CreditDowngrade(day=5, instrument_id="BBB_CORP_1", new_rating="A",
                               new_risk_score=3))


def test_second_downgrade_checked_against_first() -> None:
    first = CreditDowngrade(day=5, instrument_id="AAA_CORP_1", new_rating="BBB", new_risk_score=4)
    second = CreditDowngrade(day=9, instrument_id="AAA_CORP_1", new_rating="AA", new_risk_score=3)
    with pytest.raises(ScenarioError, match="lowers risk_score"):
        _check(second, first)  # listed out of order: validation sorts by day


def test_event_after_default_rejected() -> None:
    dflt = CreditDefault(day=5, instrument_id="BBB_CORP_1", recovery_rate=0.3)
    with pytest.raises(ScenarioError, match="after its default"):
        _check(dflt, Suspension(day=5, instrument_id="BBB_CORP_1"))
