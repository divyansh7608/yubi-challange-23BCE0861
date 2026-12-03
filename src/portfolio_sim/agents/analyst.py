"""Market Analyst agent: price history up to day t -> MarketView.

The agent sees only a :class:`~portfolio_sim.market.state.PriceHistory` (days ``0..t``; nothing
later is reachable from it) and the static asset-class label of each instrument. It never receives
the MarketPath, the hidden regime or any simulator parameter. It condenses the history into
per-class :class:`~portfolio_sim.agents.schemas.ClassSignal` values (deterministic numpy), and the
backend turns those into a view.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from portfolio_sim.agents.config import AnalystConfig
from portfolio_sim.agents.schemas import AnalystRequest, ClassSignal, MarketView
from portfolio_sim.backends.base import DecisionRunner, InvalidDecision
from portfolio_sim.domain import AssetClass
from portfolio_sim.market.state import PriceHistory


def _simple_return(index: np.ndarray, window: int) -> float:
    k = min(window, len(index) - 1)
    return float(index[-1] / index[-1 - k] - 1.0) if k > 0 else 0.0


def _annual_vol(log_returns: np.ndarray, window: int, days_per_year: int) -> float:
    tail = log_returns[-window:]
    return float(np.std(tail, ddof=1) * math.sqrt(days_per_year)) if len(tail) >= 2 else 0.0


def _drawdown(index: np.ndarray, window: int) -> float:
    recent = index[-(window + 1):]
    return float(min(0.0, index[-1] / recent.max() - 1.0))


def class_signals(
    history: PriceHistory,
    asset_classes: Mapping[str, AssetClass],
    cfg: AnalystConfig,
    days_per_year: int,
) -> dict[AssetClass, ClassSignal]:
    """Signals of each asset class's equal-weight close index over the history (days 0..t)."""
    out: dict[AssetClass, ClassSignal] = {}
    for cls in AssetClass:
        ids = [i for i in history.instrument_ids if asset_classes.get(i) is cls]
        if not ids:
            continue
        index = history.equal_weight_index(ids)
        log_returns = np.diff(np.log(index))
        out[cls] = ClassSignal(
            ret_short=_simple_return(index, cfg.short_window),
            ret_long=_simple_return(index, cfg.long_window),
            vol_short=_annual_vol(log_returns, cfg.short_window, days_per_year),
            vol_long=_annual_vol(log_returns, cfg.long_window, days_per_year),
            drawdown=_drawdown(index, cfg.long_window),
        )
    return out


class MarketAnalyst:
    """Builds an :class:`AnalystRequest` from price history and asks the backend for a view."""

    def __init__(
        self,
        runner: DecisionRunner,
        asset_classes: Mapping[str, AssetClass],
        config: AnalystConfig,
        days_per_year: int,
    ) -> None:
        self._runner = runner
        self._classes = dict(asset_classes)
        self._cfg = config
        self._days_per_year = days_per_year

    def build_request(self, history: PriceHistory) -> AnalystRequest:
        """The request for day ``history.day`` (uses only the given history)."""
        return AnalystRequest(
            day=history.day,
            n_returns=int(history.close.shape[0]) - 1,
            min_history_days=self._cfg.min_history_days,
            long_window_years=self._cfg.long_window / self._days_per_year,
            signals=class_signals(history, self._classes, self._cfg, self._days_per_year),
        )

    def analyze(self, history: PriceHistory) -> MarketView:
        """A validated MarketView for day ``history.day`` (falls back / defaults on bad output)."""
        request = self.build_request(history)

        def check(view: MarketView) -> None:
            if view.day != request.day:
                raise InvalidDecision(f"view is for day {view.day}, request is day {request.day}")

        return self._runner.run(request, MarketView, check)
