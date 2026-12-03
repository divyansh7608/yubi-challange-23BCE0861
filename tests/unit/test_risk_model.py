"""B4 risk model: prior vs trailing sample, no look-ahead, PSD, homogeneity."""

from __future__ import annotations

import numpy as np
import pytest

from portfolio_sim.compliance import (
    Covariance,
    estimate_covariance,
    portfolio_volatility,
    prior_covariance,
)
from portfolio_sim.domain import AssetClass
from portfolio_sim.market import PriceHistory
from tests.unit.compliance_factories import ccfg, real_market
from tests.unit.market_factories import simulate, universe


def _estimate(history: PriceHistory) -> Covariance:
    cfg = ccfg()
    return estimate_covariance(history, universe().assets, cfg.risk_model, cfg.days_per_year)


def test_prior_used_before_min_history() -> None:
    path = simulate(seed=1, n_days=60)
    n = ccfg().risk_model.min_history_days
    assert _estimate(path.history(n - 1)).source == "prior"
    assert _estimate(path.history(n)).source == "sample"


def test_prior_values() -> None:
    cfg = ccfg().risk_model
    cov = prior_covariance(universe().ids, universe().assets, cfg)
    i, j = cov.index("BANKCO_EQ"), cov.index("GSEC_5Y")
    eq, gov = cfg.prior_vol[AssetClass.EQUITY], cfg.prior_vol[AssetClass.GOVT_BOND]
    assert cov.matrix[i, i] == pytest.approx(eq**2)
    assert cov.matrix[i, j] == pytest.approx(cfg.prior_correlation * eq * gov)


def test_sample_matches_manual_computation() -> None:
    h = simulate(seed=2, n_days=200).history(150)
    cfg = ccfg()
    lb = cfg.risk_model.lookback_days
    rets = np.diff(np.log(h.close[-(lb + 1):]), axis=0)
    expected = np.cov(rets, rowvar=False) * cfg.days_per_year
    np.testing.assert_allclose(_estimate(h).matrix, expected)


def test_no_look_ahead_future_prices_irrelevant() -> None:
    # Two different paths that share history up to day t must give the same estimate at t:
    # build that by truncating the same path at t (history() never exposes rows after t).
    path = simulate(seed=3, n_days=300)
    a = _estimate(path.history(120))
    b = _estimate(simulate(seed=3, n_days=121).history(120))
    np.testing.assert_array_equal(a.matrix, b.matrix)


def test_estimates_are_psd() -> None:
    for day in (5, 30, 200):
        m = real_market(day).covariance.matrix
        assert np.linalg.eigvalsh(m).min() > -1e-12


def test_volatility_homogeneous_and_zero_for_cash() -> None:
    cov = real_market(100).covariance
    w = {"BANKCO_EQ": 0.3, "GSEC_5Y": 0.5, "GOLD_ETF": 0.1}
    v = portfolio_volatility(w, cov)
    assert v > 0
    assert portfolio_volatility({k: 0.5 * x for k, x in w.items()}, cov) == pytest.approx(v / 2)
    assert portfolio_volatility({}, cov) == 0.0


def test_covariance_shape_checked() -> None:
    with pytest.raises(ValueError):
        Covariance(ids=("A", "B"), matrix=np.eye(3), source="prior")
