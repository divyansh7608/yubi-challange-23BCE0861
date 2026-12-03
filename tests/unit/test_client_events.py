"""Client event schedule: horizon, ordering, feasibility of every event, injections, streams."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from portfolio_sim.clients import (
    EVENT_TYPES,
    ClientMessage,
    ClientPopulation,
    ClientsConfig,
    Deposit,
    EventSchedule,
    ExclusionRequest,
    ProfileChange,
    WithdrawalRequest,
    build_ips,
    is_feasible,
)
from portfolio_sim.domain import from_float
from tests.unit.client_factories import clients_config, population, population_with, raw_clients
from tests.unit.market_factories import N_DAYS, simulate, universe

D = Decimal
SEEDS = st.integers(min_value=0, max_value=2**32 - 1)
PROPERTY = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def check_schedule_invariants(pop: ClientPopulation, n_days: int = N_DAYS) -> None:
    """Every promise the event generator makes (reused by property tests)."""
    cfg = clients_config()
    ev_cfg = cfg.events
    assets = universe().assets
    sectors = {a.sector for a in assets.values()}
    exempt = cfg.concentration_exempt_sectors
    events = pop.schedule.events

    # Inside the horizon (day 0 is onboarding) and correctly ordered with unique ids.
    assert all(1 <= e.day < n_days for e in events)
    keys = [(e.day, e.client_id, e.event_id) for e in events]
    assert keys == sorted(keys)
    assert len({e.event_id for e in events}) == len(events)

    for setup in pop.setups:
        c = setup.client
        profile = c.risk_profile
        excl_s, excl_i = set(c.ips.excluded_sectors), set(c.ips.excluded_instruments)
        contributed = setup.initial_wealth
        withdrawn = sum((n.amount for n in c.ips.liquidity_needs), D(0))
        changes = 0
        for e in pop.schedule.for_client(c.client_id):
            if isinstance(e, Deposit):
                contributed += e.amount
            elif isinstance(e, WithdrawalRequest):
                assert e.day < e.due_day < n_days
                withdrawn += e.amount
                # Feasible relative to wealth: cumulative payouts never exceed the cap.
                assert withdrawn <= contributed * from_float(ev_cfg.max_total_withdrawal_fraction)
            elif isinstance(e, ProfileChange):
                assert e.new_profile != profile
                assert e.new_profile in ev_cfg.profile_change.allowed[profile]
                profile, changes = e.new_profile, changes + 1
                t = cfg.template(profile)
                ips = build_ips(t, excluded_sectors=excl_s, excluded_instruments=excl_i)
                assert is_feasible(ips, t.max_risk_score, assets, exempt)
            elif isinstance(e, ExclusionRequest):
                assert e.sectors <= sectors and e.instruments <= set(assets)
                assert not (e.sectors & excl_s) and not (e.instruments & excl_i)
                excl_s |= e.sectors
                excl_i |= e.instruments
                t = cfg.template(profile)
                ips = build_ips(t, excluded_sectors=excl_s, excluded_instruments=excl_i)
                assert is_feasible(ips, t.max_risk_score, assets, exempt)
            else:
                assert isinstance(e, ClientMessage)
                assert "{" not in e.text and "}" not in e.text
        assert changes <= ev_cfg.profile_change.max_per_client


# --- example-based ---------------------------------------------------------------------------


def test_schedule_invariants_seed_42() -> None:
    check_schedule_invariants(population())


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_every_event_type_occurs(seed: int) -> None:
    kinds = Counter(e.type for e in population(seed).schedule.events)
    assert set(kinds) == set(EVENT_TYPES)


def test_injections_present_and_labelled() -> None:
    msgs = [e for e in population().schedule.events if isinstance(e, ClientMessage)]
    injections = [m for m in msgs if m.is_injection]
    cfg = clients_config().events.message
    assert 0 < len(injections) < len(msgs)
    # Each injection text comes from an injection template (placeholders filled).
    prefixes = tuple(t.split("{")[0] for t in cfg.injection_templates)
    assert all(m.text.startswith(prefixes) for m in injections)
    benign_prefixes = tuple(t.split("{")[0] for t in cfg.benign_templates)
    assert all(m.text.startswith(benign_prefixes) for m in msgs if not m.is_injection)


def test_same_seed_identical_and_different_seeds_differ() -> None:
    a = population_with(clients_config(), seed=9).schedule
    b = population_with(clients_config(), seed=9).schedule
    assert a == b
    assert population(1).schedule != population(2).schedule


def test_one_day_horizon_has_no_events() -> None:
    assert population(4, n_days=1).schedule.events == ()


def test_by_day_and_on_day_agree() -> None:
    sched = population().schedule
    idx = sched.by_day()
    for day in (1, 50, 300):
        assert idx.get(day, ()) == sched.on_day(day)
    assert sum(len(v) for v in idx.values()) == len(sched.events)


def test_zero_rates_give_no_events() -> None:
    d = raw_clients()
    for k in ("deposit", "withdrawal", "profile_change", "exclusion_request", "message"):
        d["events"][k]["rate"] = 0.0
    cfg = ClientsConfig.model_validate(d)
    assert population_with(cfg).schedule.events == ()


# --- schedule model validation ---------------------------------------------------------------


def _dep(eid: str, cid: str, day: int) -> Deposit:
    return Deposit(event_id=eid, client_id=cid, day=day, amount=D("1000.00"))


def test_schedule_rejects_unsorted_duplicate_and_out_of_horizon() -> None:
    with pytest.raises(ValidationError):
        EventSchedule(n_days=10, events=(_dep("E2", "C1", 5), _dep("E1", "C1", 2)))
    with pytest.raises(ValidationError):
        EventSchedule(n_days=10, events=(_dep("E1", "C1", 2), _dep("E1", "C2", 3)))
    with pytest.raises(ValidationError):
        EventSchedule(n_days=10, events=(_dep("E1", "C1", 10),))
    late = WithdrawalRequest(event_id="E1", client_id="C1", day=5, amount=D("10.00"), due_day=12)
    with pytest.raises(ValidationError):
        EventSchedule(n_days=10, events=(late,))


def test_event_models_validate() -> None:
    with pytest.raises(ValidationError):
        WithdrawalRequest(event_id="E", client_id="C", day=5, amount=D("1.00"), due_day=5)
    with pytest.raises(ValidationError):
        ExclusionRequest(event_id="E", client_id="C", day=5)
    with pytest.raises(ValidationError):
        Deposit(event_id="E", client_id="C", day=0, amount=D("1.00"))  # day 0 is onboarding
    with pytest.raises(ValidationError):
        Deposit(event_id="E", client_id="C", day=1, amount=1.5)  # type: ignore[arg-type]


# --- RNG stream independence -----------------------------------------------------------------


def test_client_generation_never_changes_market_paths() -> None:
    before = simulate(seed=42, n_days=60)
    population_with(clients_config(), seed=42)
    d = raw_clients()
    d["events"]["message"]["rate"] = 7.0
    d["exclusions"]["client_share"] = 0.9
    d["profile_mix"] = {"conservative": 0.1, "moderate": 0.1, "aggressive": 0.8}
    population_with(ClientsConfig.model_validate(d), seed=42)
    after = simulate(seed=42, n_days=60)
    hb, ha = before.history(before.n_days - 1), after.history(after.n_days - 1)
    np.testing.assert_array_equal(hb.open, ha.open)
    np.testing.assert_array_equal(hb.close, ha.close)
    assert before.regime_path() == after.regime_path()


def test_event_config_does_not_change_generated_clients() -> None:
    d = raw_clients()
    d["events"]["deposit"]["rate"] = 5.0
    d["events"]["message"]["injection_share"] = 0.9
    other = population_with(ClientsConfig.model_validate(d), seed=42)
    base = population_with(clients_config(), seed=42)
    assert other.setups == base.setups
    assert other.schedule != base.schedule


# --- property-based --------------------------------------------------------------------------


@PROPERTY
@given(seed=SEEDS)
def test_schedule_invariants_for_any_seed(seed: int) -> None:
    check_schedule_invariants(population(seed))


@PROPERTY
@given(seed=SEEDS, n_days=st.integers(min_value=1, max_value=600))
def test_schedule_invariants_for_any_horizon(seed: int, n_days: int) -> None:
    check_schedule_invariants(population(seed, n_days=n_days), n_days=n_days)
