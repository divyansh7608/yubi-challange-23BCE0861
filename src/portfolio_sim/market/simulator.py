"""Seeded factor-model market simulator with regime switching and scenario injection.

Daily log return of instrument ``i`` on day ``t`` (``dt = 1 / trading_days_per_year``)::

    R[t,i] = (drift_i + sum_k B[i,k] * mu_k(regime_t)) * dt
           + sum_k B[i,k] * f[t,k] * sqrt(dt)                       # correlated factor shocks
           + idio_vol_i * m_idio(regime_t) * eps[t,i] * sqrt(dt)     # idiosyncratic noise

with ``f[t] = vol_multiplier(regime_t) * diag(factor_vols) @ L @ z[t]``, ``L`` the Cholesky factor
of the factor correlation matrix. Open/close::

    log_open[t]  = log_close[t-1] + overnight_share * R_base[t] + R_scen[t]
    log_close[t] = log_close[t-1] +                   R_base[t] + R_scen[t]

Scenario shocks ``R_scen`` land entirely in the overnight gap (events happen before the open).
Determinism: one ``SeedSequence(seed)`` spawns independent streams for the regime chain, factor
shocks and idiosyncratic shocks. Scenarios are applied after the base draws and never consume
randomness, so the same seed with and without a scenario shares the same base noise.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain import AssetStatus
from portfolio_sim.market.regimes import REGIMES, RegimeConfig, simulate_regimes
from portfolio_sim.market.scenarios import (
    BASELINE,
    CreditDefault,
    CreditDowngrade,
    EquityCrash,
    RateShock,
    RegimeShift,
    Scenario,
    Suspension,
    validate_scenario,
)
from portfolio_sim.market.state import STATUSES, MarketPath
from portfolio_sim.market.universe import Universe

MARKET_FACTOR = "market"
RATES_FACTOR = "rates"
_BP = 1e-4
_CORR_TOL = 1e-9


class MarketConfig(BaseModel):
    """Factor model and regime parameters (``market:`` section of ``config/simulation.yaml``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trading_days_per_year: Annotated[int, Field(gt=0)]
    overnight_share: Annotated[float, Field(ge=0, le=1)]
    factors: tuple[str, ...] = Field(min_length=1)
    factor_vols: dict[str, Annotated[float, Field(ge=0, allow_inf_nan=False)]]
    """Annualised volatility per factor (rates/credit: in yield units, e.g. 0.008 = 80bp)."""
    correlation: tuple[tuple[float, ...], ...]
    regimes: RegimeConfig

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = self.factors
        if len(set(names)) != len(names):
            raise ValueError("duplicate factor names")
        for required in (MARKET_FACTOR, RATES_FACTOR):
            if required not in names:
                raise ValueError(f"factor {required!r} is required (used by scenarios)")
        if set(self.factor_vols) != set(names):
            raise ValueError("factor_vols must list exactly the configured factors")
        for regime, p in self.regimes.params.items():
            unknown = set(p.factor_drift) - set(names)
            if unknown:
                raise ValueError(f"regime {regime}: unknown factor(s) {sorted(unknown)}")
        corr = np.array(self.correlation, dtype=np.float64)
        k = len(names)
        if corr.shape != (k, k):
            raise ValueError(f"correlation must be {k}x{k}")
        if not np.all(np.isfinite(corr)):
            raise ValueError("correlation must be finite")
        if not np.allclose(corr, corr.T, atol=_CORR_TOL, rtol=0):
            raise ValueError("correlation must be symmetric")
        if not np.allclose(np.diag(corr), 1.0, atol=_CORR_TOL, rtol=0):
            raise ValueError("correlation diagonal must be 1")
        try:
            np.linalg.cholesky(corr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("correlation must be positive definite") from exc
        return self

    def cholesky(self) -> np.ndarray:
        """Lower-triangular Cholesky factor of the correlation matrix."""
        return np.linalg.cholesky(np.array(self.correlation, dtype=np.float64))


def load_market_config(path: str | Path) -> MarketConfig:
    """Load the ``market:`` section of a simulation YAML file."""
    data = load_yaml(path)
    if "market" not in data:
        raise ValueError(f"{path}: missing 'market' section")
    return MarketConfig.model_validate(data["market"])


def _window(day: int, duration: int | None, n_days: int) -> slice:
    end = n_days if duration is None else min(day + duration, n_days)
    return slice(day, end)


def simulate_market(
    universe: Universe,
    config: MarketConfig,
    *,
    seed: int,
    n_days: int,
    scenario: Scenario | None = None,
) -> MarketPath:
    """Simulate ``n_days`` of open/close prices and per-day instrument state.

    Raises ScenarioError for an inconsistent scenario and RuntimeError if any price is
    non-finite or non-positive.
    """
    if n_days < 1:
        raise ValueError("n_days must be >= 1")
    if seed < 0:
        raise ValueError("seed must be >= 0")
    scenario = scenario or BASELINE
    validate_scenario(scenario, universe, n_days)
    factors = config.factors
    universe.check_factors(factors)

    regime_ss, factor_ss, idio_ss = np.random.SeedSequence(seed).spawn(3)
    n_inst, n_fac = len(universe.instruments), len(factors)
    dt = 1.0 / config.trading_days_per_year
    sqrt_dt = math.sqrt(dt)

    # --- regimes (Markov chain, then scenario overrides; overrides consume no randomness) -----
    regimes = simulate_regimes(config.regimes, n_days, np.random.default_rng(regime_ss))
    for ev in scenario.events:
        if isinstance(ev, RegimeShift):
            regimes[_window(ev.day, ev.duration_days, n_days)] = REGIMES.index(ev.regime)

    params = [config.regimes.params[r] for r in REGIMES]
    vol_mult = np.array([p.vol_multiplier for p in params])[regimes]          # (T,)
    idio_mult = np.array([p.idio_multiplier for p in params])[regimes]        # (T,)
    factor_mu = np.array([[p.factor_drift.get(f, 0.0) for f in factors] for p in params])
    mu_t = factor_mu[regimes]                                                 # (T, K)

    # --- base returns ---------------------------------------------------------------------
    z = np.random.default_rng(factor_ss).standard_normal((n_days, n_fac))
    eps = np.random.default_rng(idio_ss).standard_normal((n_days, n_inst))
    sigma = np.array([config.factor_vols[f] for f in factors])
    shocks = (z @ config.cholesky().T) * sigma * vol_mult[:, None]            # (T, K) annual units
    loadings = universe.loadings_matrix(factors)                              # (N, K)
    drift = np.array([s.dynamics.drift for s in universe.instruments])
    idio_vol = np.array([s.dynamics.idio_vol for s in universe.instruments])
    base = (
        (drift[None, :] + mu_t @ loadings.T) * dt
        + (shocks @ loadings.T) * sqrt_dt
        + idio_vol[None, :] * idio_mult[:, None] * eps * sqrt_dt
    )
    base[0] = 0.0  # day 0 opens and closes at the configured initial price

    # --- scenario shocks (deterministic, additive, overnight) -----------------------------
    f_scen = np.zeros((n_days, n_fac))
    jumps = np.zeros((n_days, n_inst))
    k_mkt, k_rates = factors.index(MARKET_FACTOR), factors.index(RATES_FACTOR)
    for ev in scenario.events:
        if isinstance(ev, EquityCrash):
            w = _window(ev.day, ev.duration_days, n_days)
            f_scen[w, k_mkt] += math.log1p(ev.magnitude) / ev.duration_days
        elif isinstance(ev, RateShock):
            w = _window(ev.day, ev.duration_days, n_days)
            f_scen[w, k_rates] += ev.shift_bp * _BP / ev.duration_days
        elif isinstance(ev, CreditDowngrade) and ev.price_shock < 0:
            jumps[ev.day, universe.index_of(ev.instrument_id)] += math.log1p(ev.price_shock)
    scen = f_scen @ loadings.T + jumps

    init = np.log([s.dynamics.price for s in universe.instruments])
    log_close = init[None, :] + np.cumsum(base + scen, axis=0)
    prev_close = np.vstack([init[None, :], log_close[:-1]])
    log_open = prev_close + config.overnight_share * base + scen
    close, open_ = np.exp(log_close), np.exp(log_open)

    # --- per-day instrument state ---------------------------------------------------------
    assets = [s.asset for s in universe.instruments]
    risk = np.tile(np.array([a.risk_score for a in assets], dtype=np.int8), (n_days, 1))
    rating = np.empty((n_days, n_inst), dtype=object)
    rating[:] = [a.rating for a in assets]
    status = np.tile(
        np.array([STATUSES.index(a.status) for a in assets], dtype=np.int8), (n_days, 1)
    )
    suspended, defaulted = STATUSES.index(AssetStatus.SUSPENDED), STATUSES.index(
        AssetStatus.DEFAULTED
    )
    events = sorted(enumerate(scenario.events), key=lambda p: (p[1].day, p[0]))
    for _, ev in events:
        if isinstance(ev, CreditDowngrade):
            i = universe.index_of(ev.instrument_id)
            risk[ev.day :, i] = ev.new_risk_score
            rating[ev.day :, i] = ev.new_rating
    # Suspensions before defaults: a default's price references the *observed* prior close.
    for _, ev in events:
        if isinstance(ev, Suspension):
            i = universe.index_of(ev.instrument_id)
            w = _window(ev.day, ev.duration_days, n_days)
            frozen = close[ev.day - 1, i]
            open_[w, i] = frozen
            close[w, i] = frozen
            status[w, i] = suspended
    for _, ev in events:
        if isinstance(ev, CreditDefault):
            i = universe.index_of(ev.instrument_id)
            recovered = close[ev.day - 1, i] * ev.recovery_rate
            open_[ev.day :, i] = recovered
            close[ev.day :, i] = recovered
            status[ev.day :, i] = defaulted
            risk[ev.day :, i] = ev.new_risk_score
            rating[ev.day :, i] = ev.new_rating

    for name, arr in (("open", open_), ("close", close)):
        if not np.all(np.isfinite(arr)) or not np.all(arr > 0):
            raise RuntimeError(f"simulated {name} prices contain non-finite or non-positive values")

    return MarketPath(
        assets=assets,
        open_=open_,
        close=close,
        risk_score=risk,
        rating=rating,
        status=status,
        regimes=regimes,
    )
