"""Regime Markov chain tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from portfolio_sim.market import REGIMES, Regime, RegimeConfig
from portfolio_sim.market.regimes import simulate_regimes
from tests.unit.market_factories import market_config


def _cfg_data() -> dict[str, Any]:
    p = {"vol_multiplier": 1.0, "idio_multiplier": 1.0}
    return {
        "initial": "calm",
        "transition": {
            "calm": {"calm": 0.9, "volatile": 0.08, "crisis": 0.02},
            "volatile": {"calm": 0.1, "volatile": 0.8, "crisis": 0.1},
            "crisis": {"calm": 0.05, "volatile": 0.15, "crisis": 0.8},
        },
        "params": {"calm": p, "volatile": p, "crisis": p},
    }


def test_valid_config_and_matrix() -> None:
    cfg = RegimeConfig.model_validate(_cfg_data())
    m = cfg.transition_matrix()
    assert m.shape == (3, 3)
    np.testing.assert_allclose(m.sum(axis=1), 1.0)


def test_row_not_summing_to_one_rejected() -> None:
    data = _cfg_data()
    data["transition"]["calm"]["calm"] = 0.95
    with pytest.raises(ValidationError, match="sum to 1"):
        RegimeConfig.model_validate(data)


def test_missing_regime_rejected() -> None:
    data = _cfg_data()
    del data["params"]["crisis"]
    with pytest.raises(ValidationError, match="missing"):
        RegimeConfig.model_validate(data)


def test_negative_probability_rejected() -> None:
    data = _cfg_data()
    data["transition"]["calm"] = {"calm": 1.1, "volatile": -0.1, "crisis": 0.0}
    with pytest.raises(ValidationError):
        RegimeConfig.model_validate(data)


def test_starts_in_initial_and_is_deterministic() -> None:
    cfg = market_config().regimes
    a = simulate_regimes(cfg, 504, np.random.default_rng(3))
    b = simulate_regimes(cfg, 504, np.random.default_rng(3))
    assert np.array_equal(a, b)
    assert REGIMES[a[0]] is cfg.initial


def test_all_regimes_visited_over_long_run() -> None:
    codes = simulate_regimes(market_config().regimes, 50_000, np.random.default_rng(0))
    assert set(codes.tolist()) == {0, 1, 2}


def test_absorbing_state_never_left() -> None:
    data = _cfg_data()
    data["transition"]["calm"] = {"calm": 1.0, "volatile": 0.0, "crisis": 0.0}
    codes = simulate_regimes(RegimeConfig.model_validate(data), 1000, np.random.default_rng(1))
    assert set(codes.tolist()) == {REGIMES.index(Regime.CALM)}


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**32 - 1), n=st.integers(min_value=1, max_value=600))
def test_codes_always_valid(seed: int, n: int) -> None:
    codes = simulate_regimes(market_config().regimes, n, np.random.default_rng(seed))
    assert codes.shape == (n,)
    assert codes.min() >= 0 and codes.max() < len(REGIMES)


def test_zero_days_rejected() -> None:
    with pytest.raises(ValueError):
        simulate_regimes(market_config().regimes, 0, np.random.default_rng(0))
