"""Market Analyst: sees only price history up to t; regime / tilt heuristics; fallback."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from portfolio_sim.agents import AnalystRequest, ClassSignal, MarketAnalyst, MarketView
from portfolio_sim.backends import DecisionLog, DecisionOutcome
from portfolio_sim.backends.heuristics.analyst import estimate_regime, market_view
from portfolio_sim.domain import AssetClass
from tests.unit.agent_factories import (
    StubBackend,
    agents_cfg,
    asset_classes,
    history_at,
    make_runner,
    synthetic_history,
)
from tests.unit.market_factories import scenario, simulate

CALM_DRIFT = {AssetClass.EQUITY: 0.0006, AssetClass.GOVT_BOND: 0.0002,
              AssetClass.CORP_BOND: 0.0003, AssetClass.GOLD: 0.0002, AssetClass.CASH: 0.0001}
CALM_VOL = {AssetClass.EQUITY: 0.006, AssetClass.GOVT_BOND: 0.002,
            AssetClass.CORP_BOND: 0.002, AssetClass.GOLD: 0.005, AssetClass.CASH: 0.0001}


def _analyst(primary: StubBackend | None = None, log: DecisionLog | None = None) -> MarketAnalyst:
    cfg = agents_cfg()
    return MarketAnalyst(make_runner(primary, log=log), asset_classes(), cfg.analyst,
                         cfg.days_per_year)


def test_request_exposes_no_hidden_state() -> None:
    """The analyst's request type has no regime / simulator-parameter field at all."""
    assert set(AnalystRequest.model_fields) == {
        "day", "n_returns", "min_history_days", "long_window_years", "signals"}
    assert set(ClassSignal.model_fields) == {
        "ret_short", "ret_long", "vol_short", "vol_long", "drawdown"}


def test_request_depends_only_on_data_up_to_t() -> None:
    """Rewriting every price after day t does not change the day-t request (no look-ahead)."""
    closes = synthetic_history(200, CALM_DRIFT, CALM_VOL, seed=1)
    altered = closes.copy()
    altered[121:] *= 0.3  # a future crash
    a = _analyst()
    assert a.build_request(history_at(closes, 120)) == a.build_request(history_at(altered, 120))


def test_request_from_simulator_history_matches_truncated_full_path() -> None:
    path = simulate(seed=3, n_days=150)
    a = _analyst()
    full = path.history(149)
    truncated = history_at(np.asarray(full.close), 90)
    assert a.build_request(path.history(90)) == a.build_request(truncated)


def test_insufficient_history_gives_neutral_view() -> None:
    closes = synthetic_history(10, CALM_DRIFT, CALM_VOL)
    view = _analyst().analyze(history_at(closes, 9))
    assert view.confidence == 0.0 and view.tilts == {} and view.regime == "calm"


def test_calm_rising_market_is_calm_with_positive_equity_tilt() -> None:
    closes = synthetic_history(130, CALM_DRIFT, CALM_VOL, seed=2)
    view = _analyst().analyze(history_at(closes, 129))
    assert view.regime == "calm"
    assert view.tilt(AssetClass.EQUITY) > 0
    assert view.confidence == 1.0
    assert AssetClass.CASH not in view.tilts


def test_crash_is_crisis_with_risk_off_tilts() -> None:
    closes = synthetic_history(130, CALM_DRIFT, CALM_VOL, seed=2,
                               shock=(120, 5, AssetClass.EQUITY, -0.35))
    view = _analyst().analyze(history_at(closes, 126))
    assert view.regime == "crisis"
    assert view.tilt(AssetClass.EQUITY) < 0
    assert view.tilt(AssetClass.GOVT_BOND) > view.tilt(AssetClass.EQUITY)


def test_high_volatility_without_drawdown_is_volatile() -> None:
    vol = {**CALM_VOL, AssetClass.EQUITY: 0.016}  # ~25% annualised
    drift = {**CALM_DRIFT, AssetClass.EQUITY: 0.002}
    closes = synthetic_history(130, drift, vol, seed=4)
    view = _analyst().analyze(history_at(closes, 129))
    assert view.regime == "volatile"


def test_simulated_crash_scenario_is_detected() -> None:
    path = simulate(seed=42, sc=scenario("crash"))
    a = _analyst()
    before = a.analyze(path.history(245))
    after = [a.analyze(path.history(d)).regime for d in range(252, 262)]
    assert before.regime != "crisis"
    assert "crisis" in after


def test_regime_thresholds() -> None:
    cfg = agents_cfg().analyst
    assert estimate_regime(cfg.volatile_vol - 0.01, 0.0, cfg) == "calm"
    assert estimate_regime(cfg.volatile_vol, 0.0, cfg) == "volatile"
    assert estimate_regime(cfg.crisis_vol, 0.0, cfg) == "crisis"
    assert estimate_regime(0.05, cfg.crisis_drawdown, cfg) == "crisis"


def test_wrong_day_from_backend_falls_back() -> None:
    log = DecisionLog()
    stub = StubBackend({"day": 0, "regime": "crisis", "confidence": 1.0})
    closes = synthetic_history(130, CALM_DRIFT, CALM_VOL, seed=2)
    view = _analyst(stub, log).analyze(history_at(closes, 129))
    assert view.day == 129 and view.regime == "calm"
    assert log.count(DecisionOutcome.FALLBACK) == 1


def test_analysis_is_deterministic() -> None:
    closes = synthetic_history(130, CALM_DRIFT, CALM_VOL, seed=5)
    h = history_at(closes, 129)
    assert _analyst().analyze(h) == _analyst().analyze(h)


_signal = st.builds(
    ClassSignal,
    ret_short=st.floats(-0.9, 5, allow_nan=False),
    ret_long=st.floats(-0.9, 5, allow_nan=False),
    vol_short=st.floats(0, 3, allow_nan=False),
    vol_long=st.floats(0, 3, allow_nan=False),
    drawdown=st.floats(-0.99, 0, allow_nan=False),
)


@settings(max_examples=200, deadline=None)
@given(
    signals=st.dictionaries(st.sampled_from(list(AssetClass)), _signal),
    n_returns=st.integers(0, 600),
    day=st.integers(0, 600),
)
def test_rule_based_view_is_always_valid(
    signals: dict[AssetClass, ClassSignal], n_returns: int, day: int
) -> None:
    """For any finite signals the heuristic returns a schema-valid view for the same day."""
    req = AnalystRequest(day=day, n_returns=n_returns, min_history_days=21,
                         long_window_years=0.25, signals=signals)
    view = market_view(req, agents_cfg().analyst)
    MarketView.model_validate(view.model_dump())
    assert view.day == day
    assert all(-1.0 <= t <= 1.0 for t in view.tilts.values())
    assert 0.0 <= view.confidence <= 1.0
