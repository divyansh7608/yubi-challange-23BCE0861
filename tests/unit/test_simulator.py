"""Market simulator tests: determinism, sanity, scenario effects, as-of-day state, no look-ahead."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from portfolio_sim.domain import AssetStatus
from portfolio_sim.domain.money import PRICE_QUANTUM
from portfolio_sim.market import (
    BASELINE,
    CreditDefault,
    CreditDowngrade,
    EquityCrash,
    MarketConfig,
    MarketPath,
    MarketState,
    RateShock,
    Regime,
    RegimeShift,
    Scenario,
    Suspension,
)
from tests.unit.market_factories import (
    N_DAYS,
    equity_ids,
    market_config,
    scenario,
    simulate,
    universe,
)

SEEDS = st.integers(min_value=0, max_value=2**32 - 1)


def _all_events() -> Scenario:
    events = [e for n in ("crash", "rate_shock", "credit_event", "suspension")
              for e in scenario(n).events]
    return Scenario(name="all", events=tuple(events))


def _full(path: MarketPath) -> tuple[np.ndarray, np.ndarray]:
    h = path.history(path.n_days - 1)
    return h.open, h.close


# --- Determinism ----------------------------------------------------------------------------


def test_same_seed_identical_paths() -> None:
    a, b = simulate(seed=11, sc=_all_events()), simulate(seed=11, sc=_all_events())
    for x, y in zip(_full(a), _full(b), strict=True):
        assert np.array_equal(x, y)
    assert a.regime_path() == b.regime_path()
    for t in (0, 200, 320, N_DAYS - 1):
        assert a.state_at(t) == b.state_at(t)


def test_different_seeds_differ() -> None:
    a, b = simulate(seed=1), simulate(seed=2)
    assert not np.array_equal(_full(a)[1], _full(b)[1])
    # Day 0 is the configured initial price for every seed.
    assert np.array_equal(a.history(0).close, b.history(0).close)


def test_shape_and_ids() -> None:
    p = simulate()
    assert p.n_days == N_DAYS
    assert p.instrument_ids == universe().ids
    o, c = _full(p)
    assert o.shape == c.shape == (N_DAYS, 35)
    assert len(p.regime_path()) == N_DAYS


# --- Price sanity ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(seed=SEEDS)
def test_prices_finite_and_positive_for_any_seed(seed: int) -> None:
    for o_or_c in _full(simulate(seed=seed, sc=_all_events())):
        assert np.all(np.isfinite(o_or_c))
        assert np.all(o_or_c > 0)


def test_day0_is_initial_price() -> None:
    h = simulate().history(0)
    expected = [s.dynamics.price for s in universe().instruments]
    np.testing.assert_allclose(h.close[0], expected, rtol=1e-12)
    np.testing.assert_allclose(h.open[0], expected, rtol=1e-12)


def test_regime_starts_in_initial() -> None:
    assert simulate().regime_path()[0] is market_config().regimes.initial


# --- Scenario effects (counterfactual: same seed, base noise shared) --------------------------


def test_crash_reduces_equity_index_by_configured_amount() -> None:
    sc = scenario("crash")
    crash = next(e for e in sc.events if isinstance(e, EquityCrash))
    start, end = crash.day - 1, crash.day + crash.duration_days - 1
    for seed in (0, 1, 2, 3):
        with_c = simulate(seed=seed, sc=sc).history(end).equal_weight_index(equity_ids())
        without = simulate(seed=seed).history(end).equal_weight_index(equity_ids())
        ratio = (with_c[end] / with_c[start]) / (without[end] / without[start])
        # Equity betas average ~1, so the equal-weight index falls by ~the configured amount.
        assert ratio == pytest.approx(1 + crash.magnitude, abs=0.02)


def test_crash_then_forced_crisis_regime() -> None:
    sc = scenario("crash")
    shift = next(e for e in sc.events if isinstance(e, RegimeShift))
    regimes = simulate(sc=sc).regime_path()
    window = regimes[shift.day : shift.day + shift.duration_days]
    assert set(window) == {Regime.CRISIS}


def test_rate_shock_hits_bonds_by_duration() -> None:
    sc = scenario("rate_shock")
    shock = next(e for e in sc.events if isinstance(e, RateShock))
    start, end = shock.day - 1, shock.day + shock.duration_days - 1
    with_s, without = simulate(sc=sc).history(end), simulate().history(end)
    for iid in ("GSEC_10Y", "GSEC_2Y"):
        duration = -universe().instruments[universe().index_of(iid)].dynamics.loadings["rates"]
        cw, cb = with_s.column(iid), without.column(iid)
        log_ratio = math.log((cw[end] / cw[start]) / (cb[end] / cb[start]))
        assert log_ratio == pytest.approx(-duration * shock.shift_bp * 1e-4, abs=1e-9)


def test_downgrade_changes_risk_score_from_event_day() -> None:
    sc = scenario("credit_event")
    dg = next(e for e in sc.events if isinstance(e, CreditDowngrade))
    p = simulate(sc=sc)
    static = universe().assets[dg.instrument_id]
    before = p.state_at(dg.day - 1).assets[dg.instrument_id]
    assert (before.risk_score, before.rating) == (static.risk_score, static.rating)
    for t in (dg.day, dg.day + 1, N_DAYS - 1):
        a = p.state_at(t).assets[dg.instrument_id]
        assert (a.risk_score, a.rating) == (dg.new_risk_score, dg.new_rating)
        assert a.status is AssetStatus.ACTIVE
    # The static universe object is untouched (Asset is frozen; state is per day).
    assert universe().assets[dg.instrument_id].risk_score == static.risk_score


def test_downgrade_price_gap_lands_at_open() -> None:
    sc = scenario("credit_event")
    dg = next(e for e in sc.events if isinstance(e, CreditDowngrade))
    i = universe().index_of(dg.instrument_id)
    w, b = simulate(sc=sc).history(dg.day), simulate().history(dg.day)
    assert w.open[dg.day, i] / b.open[dg.day, i] == pytest.approx(1 + dg.price_shock, rel=1e-12)
    assert w.close[dg.day - 1, i] == b.close[dg.day - 1, i]


def test_default_is_absorbing_with_frozen_recovery_price() -> None:
    sc = scenario("credit_event")
    d = next(e for e in sc.events if isinstance(e, CreditDefault))
    p = simulate(sc=sc)
    i = universe().index_of(d.instrument_id)
    pre = p.state_at(d.day - 1).assets[d.instrument_id]
    assert pre.status is AssetStatus.ACTIVE and pre.is_tradable_for_buy
    h = p.history(N_DAYS - 1)
    recovered = h.close[d.day - 1, i] * d.recovery_rate
    np.testing.assert_allclose(h.close[d.day :, i], recovered, rtol=1e-12)
    np.testing.assert_allclose(h.open[d.day :, i], recovered, rtol=1e-12)
    for t in (d.day, d.day + 50, N_DAYS - 1):
        a = p.state_at(t).assets[d.instrument_id]
        assert a.status is AssetStatus.DEFAULTED
        assert not a.is_tradable_for_buy
        assert (a.risk_score, a.rating) == (d.new_risk_score, d.new_rating)


def test_suspension_freezes_then_resumes_at_latent_price() -> None:
    sc = scenario("suspension")
    s = next(e for e in sc.events if isinstance(e, Suspension))
    assert s.duration_days is not None
    end = s.day + s.duration_days
    i = universe().index_of(s.instrument_id)
    p, base = simulate(sc=sc), simulate()
    h, hb = p.history(N_DAYS - 1), base.history(N_DAYS - 1)
    frozen = h.close[s.day - 1, i]
    assert np.all(h.close[s.day : end, i] == frozen)
    assert np.all(h.open[s.day : end, i] == frozen)
    for t in (s.day, end - 1):
        a = p.state_at(t).assets[s.instrument_id]
        assert a.status is AssetStatus.SUSPENDED and not a.is_tradable_for_buy
    assert p.state_at(s.day - 1).assets[s.instrument_id].status is AssetStatus.ACTIVE
    assert p.state_at(end).assets[s.instrument_id].status is AssetStatus.ACTIVE
    # Reopens with a gap to the latent (unsuspended) price.
    assert h.open[end, i] == hb.open[end, i]
    assert h.close[end:, i].tolist() == hb.close[end:, i].tolist()


def test_open_ended_suspension_lasts_to_horizon() -> None:
    sc = Scenario(name="s", events=(Suspension(day=400, instrument_id="GOLD_ETF"),))
    p = simulate(sc=sc)
    for t in (400, N_DAYS - 1):
        assert p.state_at(t).assets["GOLD_ETF"].status is AssetStatus.SUSPENDED


def test_baseline_has_no_status_changes() -> None:
    p = simulate(sc=BASELINE)
    static = universe().assets
    for t in (0, 250, N_DAYS - 1):
        assert p.state_at(t).assets == static


# --- As-of-day state & no look-ahead -----------------------------------------------------------


def test_state_at_prices_are_decimal_and_match_history() -> None:
    p = simulate()
    st_ = p.state_at(123)
    h = p.history(123)
    for j, iid in enumerate(p.instrument_ids):
        for dec, flt in ((st_.close[iid], h.close[123, j]), (st_.open[iid], h.open[123, j])):
            assert isinstance(dec, Decimal)
            assert dec == dec.quantize(PRICE_QUANTUM)
            assert float(dec) == pytest.approx(flt, abs=1e-4)


def test_market_state_hides_regime() -> None:
    assert set(MarketState.model_fields) == {"day", "assets", "open", "close"}


def test_history_is_prefix_and_read_only() -> None:
    p = simulate()
    full_o, full_c = _full(p)
    for t in (0, 1, 250, N_DAYS - 1):
        h = p.history(t)
        assert h.close.shape == (t + 1, 35)
        assert np.array_equal(h.close, full_c[: t + 1])
        assert np.array_equal(h.open, full_o[: t + 1])
    with pytest.raises(ValueError):
        p.history(10).close[0, 0] = 1.0


@pytest.mark.parametrize("day", [-1, N_DAYS, N_DAYS + 10])
def test_out_of_range_day_raises(day: int) -> None:
    p = simulate()
    with pytest.raises(IndexError):
        p.state_at(day)
    with pytest.raises(IndexError):
        p.history(day)


_EVENT_BUILDERS = [
    lambda d: EquityCrash(day=d, magnitude=-0.3, duration_days=3),
    lambda d: RateShock(day=d, shift_bp=150, duration_days=2),
    lambda d: CreditDowngrade(day=d, instrument_id="AA_CORP_1", new_rating="BBB",
                              new_risk_score=4, price_shock=-0.05),
    lambda d: CreditDefault(day=d, instrument_id="BBB_CORP_2", recovery_rate=0.3),
    lambda d: Suspension(day=d, instrument_id="TECHSOFT_EQ", duration_days=5),
    lambda d: RegimeShift(day=d, regime=Regime.CRISIS, duration_days=30),
]


@settings(max_examples=40, deadline=None)
@given(
    seed=SEEDS,
    day=st.integers(min_value=1, max_value=N_DAYS - 1),
    kind=st.integers(min_value=0, max_value=len(_EVENT_BUILDERS) - 1),
)
def test_future_event_never_changes_the_past(seed: int, day: int, kind: int) -> None:
    """No look-ahead: an event on ``day`` leaves every state and history before ``day`` identical."""
    sc = Scenario(name="probe", events=(_EVENT_BUILDERS[kind](day),))
    with_e, without = simulate(seed=seed, sc=sc), simulate(seed=seed)
    hw, hb = with_e.history(day - 1), without.history(day - 1)
    assert np.array_equal(hw.close, hb.close)
    assert np.array_equal(hw.open, hb.open)
    for t in {0, day // 2, day - 1}:
        assert with_e.state_at(t) == without.state_at(t)
    assert with_e.regime_path()[:day] == without.regime_path()[:day]


def test_short_horizon_works() -> None:
    p = simulate(n_days=1)
    assert p.n_days == 1
    assert p.state_at(0).day == 0


@pytest.mark.parametrize(("seed", "n_days"), [(-1, 10), (0, 0)])
def test_invalid_arguments_rejected(seed: int, n_days: int) -> None:
    with pytest.raises(ValueError):
        simulate(seed=seed, n_days=n_days)


# --- Market config validation -------------------------------------------------------------


def _cfg_data() -> dict[str, Any]:
    return market_config().model_dump(mode="json")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["correlation"].__setitem__(0, [1.0, 0.9, 0.9, 0.9]),       # asymmetric
        lambda d: d.__setitem__("correlation", [[1.0, 1.0, 0, 0], [1.0, 1.0, 0, 0],
                                                [0, 0, 1.0, 2.0], [0, 0, 2.0, 1.0]]),  # not PD
        lambda d: d.__setitem__("correlation", [[1.0]]),                       # wrong shape
        lambda d: d["factor_vols"].pop("gold"),                                 # vols mismatch
        lambda d: d.__setitem__("factors", ["equities", "rates", "credit", "gold"]),  # no market
        lambda d: d["regimes"]["params"]["calm"]["factor_drift"].__setitem__("oil", 0.1),
        lambda d: d.__setitem__("overnight_share", 1.5),
    ],
)
def test_invalid_market_config_rejected(mutate: Any) -> None:
    data = _cfg_data()
    mutate(data)
    with pytest.raises(ValidationError):
        MarketConfig.model_validate(data)


def test_shipped_market_config_round_trips() -> None:
    assert MarketConfig.model_validate(_cfg_data()) == market_config()
