"""Read-only, as-of-day views of a simulated market path.

The full path is precomputed (markets are exogenous: our trades have no market impact, so
generating everything up front is equivalent to stepping day by day). No-look-ahead is enforced by
this API instead: the full arrays are private, and consumers only get

* :meth:`MarketPath.state_at` — one day's prices and the **as-of-day** Asset objects
  (risk_score / rating / status in force on that day), and
* :meth:`MarketPath.history` — read-only price arrays for days ``0..t`` only.

The true regime is deliberately absent from both (agents must infer it); it is exposed only via
:meth:`MarketPath.regime_path` for reporting and tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from portfolio_sim.domain import Asset, AssetStatus, Price, from_float, to_price
from portfolio_sim.market.regimes import REGIMES, Regime

STATUSES: tuple[AssetStatus, ...] = tuple(AssetStatus)
"""Fixed code order: status code ``k`` in arrays means ``STATUSES[k]``."""


class MarketState(BaseModel):
    """Everything about the market that is knowable on ``day`` (after that day's close).

    ``assets`` holds Asset objects re-validated with the risk_score, rating and status in force on
    ``day`` — use these, never the static universe config, for compliance decisions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: int
    assets: dict[str, Asset]
    open: dict[str, Price]
    close: dict[str, Price]

    @model_validator(mode="after")
    def _same_instruments(self) -> Self:
        if not (self.assets.keys() == self.open.keys() == self.close.keys()):
            raise ValueError("assets, open and close must cover the same instruments")
        for iid, a in self.assets.items():
            if a.id != iid:
                raise ValueError(f"assets key {iid!r} != asset id {a.id!r}")
        return self


@dataclass(frozen=True, slots=True)
class PriceHistory:
    """Float open/close prices for days ``0..day`` (inclusive), rows = days, cols = instruments.

    Arrays are read-only numpy views; nothing after ``day`` is reachable from this object.
    """

    day: int
    instrument_ids: tuple[str, ...]
    open: np.ndarray
    close: np.ndarray

    def column(self, instrument_id: str) -> np.ndarray:
        """Close-price series of one instrument (read-only)."""
        return self.close[:, self.instrument_ids.index(instrument_id)]

    def equal_weight_index(self, ids: Sequence[str], base: float = 100.0) -> np.ndarray:
        """Equal-weight index of close prices of ``ids``, rebased to ``base`` on day 0."""
        if not ids:
            raise ValueError("ids must be non-empty")
        cols = [self.instrument_ids.index(i) for i in ids]
        rel = self.close[:, cols] / self.close[0, cols]
        return base * rel.mean(axis=1)

    def upto(self, day: int) -> PriceHistory:
        """The history truncated to days ``0..day`` (``0 <= day <= self.day``): an earlier view."""
        if not 0 <= day <= self.day:
            raise IndexError(f"day {day} outside [0, {self.day}]")
        return PriceHistory(day=day, instrument_ids=self.instrument_ids,
                            open=self.open[: day + 1], close=self.close[: day + 1])


def _readonly(a: np.ndarray) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


class MarketPath:
    """A fully simulated market. Construct via :func:`portfolio_sim.market.simulate_market`."""

    __slots__ = ("_assets", "_close", "_ids", "_open", "_rating", "_regimes", "_risk", "_status")

    def __init__(
        self,
        *,
        assets: Sequence[Asset],
        open_: np.ndarray,
        close: np.ndarray,
        risk_score: np.ndarray,
        rating: np.ndarray,
        status: np.ndarray,
        regimes: np.ndarray,
    ) -> None:
        n_days, n_inst = close.shape
        for name, arr in (("open", open_), ("risk_score", risk_score), ("rating", rating),
                          ("status", status)):
            if arr.shape != (n_days, n_inst):
                raise ValueError(f"{name} has shape {arr.shape}, expected {(n_days, n_inst)}")
        if len(assets) != n_inst or regimes.shape != (n_days,):
            raise ValueError("assets / regimes do not match the price arrays")
        self._assets = tuple(assets)
        self._ids = tuple(a.id for a in assets)
        self._open = _readonly(open_)
        self._close = _readonly(close)
        self._risk = _readonly(risk_score)
        self._rating = _readonly(rating)
        self._status = _readonly(status)
        self._regimes = _readonly(regimes)

    @property
    def n_days(self) -> int:
        """Number of simulated trading days (valid days are ``0..n_days-1``)."""
        return int(self._close.shape[0])

    @property
    def instrument_ids(self) -> tuple[str, ...]:
        """Instrument ids in column order."""
        return self._ids

    def _check_day(self, day: int) -> None:
        if not 0 <= day < self.n_days:
            raise IndexError(f"day {day} outside [0, {self.n_days})")

    def state_at(self, day: int) -> MarketState:
        """Prices and as-of-day instrument attributes for ``day`` only."""
        self._check_day(day)
        assets: dict[str, Asset] = {}
        opens: dict[str, Decimal] = {}
        closes: dict[str, Decimal] = {}
        for i, base in enumerate(self._assets):
            risk = int(self._risk[day, i])
            rating = self._rating[day, i]
            status = STATUSES[int(self._status[day, i])]
            if (risk, rating, status) == (base.risk_score, base.rating, base.status):
                assets[base.id] = base
            else:
                assets[base.id] = Asset.model_validate(
                    {**base.model_dump(), "risk_score": risk, "rating": rating, "status": status}
                )
            opens[base.id] = to_price(from_float(float(self._open[day, i])))
            closes[base.id] = to_price(from_float(float(self._close[day, i])))
        return MarketState(day=day, assets=assets, open=opens, close=closes)

    def history(self, day: int) -> PriceHistory:
        """Read-only open/close arrays for days ``0..day`` inclusive."""
        self._check_day(day)
        return PriceHistory(
            day=day,
            instrument_ids=self._ids,
            open=self._open[: day + 1],
            close=self._close[: day + 1],
        )

    def regime_path(self) -> tuple[Regime, ...]:
        """True hidden regime per day. For reporting and tests only — never feed to agents."""
        return tuple(REGIMES[int(c)] for c in self._regimes)
