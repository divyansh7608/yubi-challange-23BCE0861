"""Rule-based Market Analyst: regime from equity volatility / drawdown, tilts from momentum.

* Fewer than ``min_history_days`` returns, or no equity signal -> neutral view, confidence 0.
* Regime (equity index, short window): ``crisis`` if vol >= ``crisis_vol`` or drawdown <=
  ``crisis_drawdown``; else ``volatile`` if vol >= ``volatile_vol``; else ``calm``.
* Tilt per non-cash class: ``clip(momentum_scale * ret_long / (vol_long * sqrt(window years)), -1, 1)``
  (a risk-adjusted momentum score) plus the configured ``regime_bias`` for the estimated regime,
  clipped again to [-1, 1].
* Confidence: share of the long window actually covered by history (capped at 1).

Everything is a function of the request (price signals) and config thresholds only.
"""

from __future__ import annotations

import math

from portfolio_sim.agents.config import AnalystConfig, RegimeView
from portfolio_sim.agents.schemas import AnalystRequest, MarketView, neutral_view
from portfolio_sim.domain import AssetClass

_VOL_EPS = 1e-12
"""Numerical zero for volatility (not a tunable policy value): below it there is no momentum signal
and dividing by it could underflow to 0 or overflow."""


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def estimate_regime(vol_short: float, drawdown: float, cfg: AnalystConfig) -> RegimeView:
    """Regime estimate from the equity index's short-window volatility and drawdown."""
    if vol_short >= cfg.crisis_vol or drawdown <= cfg.crisis_drawdown:
        return "crisis"
    if vol_short >= cfg.volatile_vol:
        return "volatile"
    return "calm"


def market_view(req: AnalystRequest, cfg: AnalystConfig) -> MarketView:
    """The rule-based answer to an :class:`AnalystRequest`."""
    equity = req.signals.get(AssetClass.EQUITY)
    if req.n_returns < req.min_history_days or equity is None:
        return neutral_view(req.day, f"insufficient history ({req.n_returns} returns)")
    regime = estimate_regime(equity.vol_short, equity.drawdown, cfg)
    bias = cfg.regime_bias[regime]
    scale = math.sqrt(req.long_window_years)
    tilts: dict[AssetClass, float] = {}
    for cls, sig in sorted(req.signals.items()):
        if cls is AssetClass.CASH:
            continue
        momentum = 0.0
        denom = sig.vol_long * scale
        if denom > _VOL_EPS:
            momentum = _clip(cfg.momentum_scale * sig.ret_long / denom)
        tilts[cls] = _clip(momentum + bias.get(cls, 0.0))
    confidence = min(1.0, req.n_returns / cfg.long_window)
    return MarketView(
        day=req.day,
        regime=regime,
        tilts=tilts,
        confidence=confidence,
        rationale=(
            f"equity vol {equity.vol_short:.1%}, drawdown {equity.drawdown:.1%} -> {regime}"
        ),
    )
