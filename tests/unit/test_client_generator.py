"""Client generator: count, profile mix, IPS consistency, exclusions, liquidity, determinism."""

from __future__ import annotations

from decimal import Decimal
from itertools import pairwise

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from portfolio_sim.clients import ClientPopulation, ClientSetup, client_streams, is_feasible
from portfolio_sim.clients.generator import (
    amount_from_fraction,
    generate_clients,
    profile_counts,
    weighted_order,
)
from portfolio_sim.domain import AssetClass, RiskProfile, from_float
from tests.unit.client_factories import clients_config, population
from tests.unit.market_factories import N_DAYS, universe

D = Decimal
SEEDS = st.integers(min_value=0, max_value=2**32 - 1)
PROPERTY = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def check_population_invariants(pop: ClientPopulation, n_days: int = N_DAYS) -> None:
    """Every onboarding invariant the generator promises (reused by property tests)."""
    cfg = clients_config()
    assets = universe().assets
    sectors = {a.sector for a in assets.values()}
    unit = cfg.amount_rounding
    setups = pop.setups

    assert len(setups) == cfg.count
    assert len({s.client.client_id for s in setups}) == cfg.count
    counts = profile_counts(cfg.profile_mix, cfg.count)
    for p in RiskProfile:
        assert sum(s.client.risk_profile is p for s in setups) == counts[p]

    for s in setups:
        _check_setup(s, n_days, sectors, unit)
        c = s.client
        assert is_feasible(c.ips, c.max_risk_score, assets, cfg.concentration_exempt_sectors)


def _check_setup(s: ClientSetup, n_days: int, sectors: set[str], unit: Decimal) -> None:
    cfg = clients_config()
    c, ips = s.client, s.client.ips
    t = cfg.template(c.risk_profile)
    # Suitability ceiling comes straight from the profile's config entry.
    assert c.max_risk_score == t.max_risk_score
    # IPS internally consistent: every band contains its target, targets sum to exactly 100%.
    for band in ips.bands.values():
        assert band.min <= band.target <= band.max
    assert sum(b.target for b in ips.bands.values()) == D(1)
    assert ips.min_cash_weight <= ips.bands[AssetClass.CASH].max
    # Same bands/limits as the template (IPS derived from profile).
    assert ips.bands == t.ips.bands
    assert ips.max_issuer_weight == t.ips.max_issuer_weight
    # Wealth within range, whole multiple of the rounding unit.
    assert t.wealth.min <= s.initial_wealth <= t.wealth.max
    assert s.initial_wealth % unit == 0
    # Exclusions exist in the universe and come from the configured candidates.
    assert ips.excluded_sectors <= sectors
    assert ips.excluded_sectors <= set(cfg.exclusions.sectors)
    assert ips.excluded_instruments <= set(cfg.exclusions.instruments)
    assert ips.excluded_instruments <= set(universe().assets)
    assert len(ips.excluded_sectors) + len(ips.excluded_instruments) <= cfg.exclusions.max_per_client
    # Liquidity needs: inside horizon, spaced, sized as a feasible fraction of wealth.
    liq = cfg.liquidity_needs
    needs = ips.liquidity_needs
    assert len(needs) <= liq.max_count
    days = [n.day for n in needs]
    assert days == sorted(days)
    assert all(liq.earliest_day <= d < n_days for d in days)
    assert all(b - a >= liq.min_gap_days for a, b in pairwise(days))
    lo = amount_from_fraction(s.initial_wealth, liq.amount_fraction.min, unit)
    hi = amount_from_fraction(s.initial_wealth, liq.amount_fraction.max, unit)
    for n in needs:
        assert lo <= n.amount <= hi
        assert n.amount % unit == 0
    total = sum((n.amount for n in needs), D(0))
    cap = s.initial_wealth * from_float(cfg.events.max_total_withdrawal_fraction)
    assert total <= cap


# --- example-based ---------------------------------------------------------------------------


def test_exactly_fifty_clients_with_shipped_config() -> None:
    pop = population()
    assert len(pop.setups) == 50
    assert [s.client.client_id for s in pop.setups][:2] == ["C001", "C002"]


def test_population_invariants_seed_42() -> None:
    check_population_invariants(population())


def test_all_profiles_and_some_variety_present() -> None:
    setups = population().setups
    assert {s.client.risk_profile for s in setups} == set(RiskProfile)
    assert any(s.client.ips.excluded_sectors or s.client.ips.excluded_instruments for s in setups)
    assert any(s.client.ips.liquidity_needs for s in setups)
    assert any(not s.client.ips.liquidity_needs for s in setups)
    assert len({s.initial_wealth for s in setups}) > 40


def test_same_seed_identical() -> None:
    a = generate_clients(clients_config(), universe(), rng=client_streams(5)[0], n_days=N_DAYS)
    b = generate_clients(clients_config(), universe(), rng=client_streams(5)[0], n_days=N_DAYS)
    assert a == b


def test_different_seeds_differ() -> None:
    assert population(1).setups != population(2).setups


def test_short_horizon_has_no_needs_before_earliest_day() -> None:
    n_days = clients_config().liquidity_needs.earliest_day  # nothing fits in [earliest, n_days)
    pop = population(3, n_days=n_days)
    assert all(not s.client.ips.liquidity_needs for s in pop.setups)


def test_profile_counts_largest_remainder() -> None:
    mix = {RiskProfile.CONSERVATIVE: 1 / 3, RiskProfile.MODERATE: 1 / 3,
           RiskProfile.AGGRESSIVE: 1 / 3}
    counts = profile_counts(mix, 50)
    assert sum(counts.values()) == 50
    assert sorted(counts.values()) == [16, 17, 17]


def test_amount_from_fraction_rounds_to_unit() -> None:
    assert amount_from_fraction(D("1000000"), 0.0234, D(1000)) == D("23000.00")
    assert amount_from_fraction(D("1000000"), 0.0001, D(1000)) == D("1000.00")  # at least 1 unit


def test_weighted_order_is_a_permutation_favouring_weight() -> None:
    rng = np.random.default_rng(0)
    firsts = [weighted_order([100.0, 1.0, 1.0], rng)[0] for _ in range(300)]
    assert sorted(weighted_order([1.0, 2.0, 3.0], rng)) == [0, 1, 2]
    assert firsts.count(0) > 250


# --- property-based --------------------------------------------------------------------------


@PROPERTY
@given(seed=SEEDS)
def test_invariants_hold_for_any_seed(seed: int) -> None:
    check_population_invariants(population(seed))


@PROPERTY
@given(seed=SEEDS, n_days=st.integers(min_value=1, max_value=600))
def test_invariants_hold_for_any_horizon(seed: int, n_days: int) -> None:
    check_population_invariants(population(seed, n_days=n_days), n_days=n_days)
