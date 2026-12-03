"""Covariance estimate for rule B4 (portfolio volatility), using only data up to day t.

* At least ``min_history_days`` daily returns available: annualised sample covariance of daily log
  close-to-close returns over the trailing ``lookback_days`` window of
  :class:`~portfolio_sim.market.state.PriceHistory` (which by construction holds days ``0..t`` only,
  so look-ahead is impossible).
* Otherwise: a config prior. Each instrument gets its asset class's ``prior_vol``; every pair has
  correlation ``prior_correlation``. The simulator's true parameters are never read.

Floats are fine here: volatility is analytics, not ledger money. Raw (uninvested) cash has zero
volatility and is simply absent from the weight vector.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from portfolio_sim.domain import Asset
from portfolio_sim.market.state import PriceHistory

from .config import RiskModelConfig


@dataclass(frozen=True, eq=False)
class Covariance:
    """Annualised covariance matrix over ``ids`` (read-only)."""

    ids: tuple[str, ...]
    matrix: np.ndarray
    source: Literal["prior", "sample"]
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        n = len(self.ids)
        if self.matrix.shape != (n, n):
            raise ValueError(f"covariance shape {self.matrix.shape} != ({n}, {n})")
        m = np.array(self.matrix, dtype=np.float64, copy=True)
        m.setflags(write=False)
        object.__setattr__(self, "matrix", m)
        object.__setattr__(self, "_index", {iid: i for i, iid in enumerate(self.ids)})

    def index(self, instrument_id: str) -> int:
        """Row of ``instrument_id``; KeyError if unknown."""
        return self._index[instrument_id]


def prior_covariance(
    ids: tuple[str, ...], assets: Mapping[str, Asset], cfg: RiskModelConfig
) -> Covariance:
    """Equicorrelation prior: ``vol_i * vol_j * (rho if i != j else 1)``."""
    vols = np.array([cfg.prior_vol[assets[i].asset_class] for i in ids], dtype=np.float64)
    n = len(ids)
    corr = np.full((n, n), cfg.prior_correlation)
    np.fill_diagonal(corr, 1.0)
    return Covariance(ids=ids, matrix=corr * np.outer(vols, vols), source="prior")


def estimate_covariance(
    history: PriceHistory,
    assets: Mapping[str, Asset],
    cfg: RiskModelConfig,
    days_per_year: int,
) -> Covariance:
    """Covariance for decisions on day ``history.day`` (trailing sample, or prior if too short)."""
    ids = history.instrument_ids
    n_returns = history.close.shape[0] - 1
    if n_returns < cfg.min_history_days:
        return prior_covariance(ids, assets, cfg)
    window = min(cfg.lookback_days, n_returns)
    closes = history.close[-(window + 1) :]
    rets = np.diff(np.log(closes), axis=0)
    cov = np.atleast_2d(np.cov(rets, rowvar=False, ddof=1)) * days_per_year
    return Covariance(ids=ids, matrix=cov, source="sample")


def portfolio_volatility(weights: Mapping[str, float], cov: Covariance) -> float:
    """``sqrt(w' Σ w)`` for instrument weights (instruments absent from ``weights`` have w = 0)."""
    if not weights:
        return 0.0
    idx = [cov.index(i) for i in weights]
    w = np.array(list(weights.values()), dtype=np.float64)
    sub = cov.matrix[np.ix_(idx, idx)]
    return math.sqrt(max(0.0, float(w @ sub @ w)))
