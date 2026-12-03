"""Instrument universe: static Asset definitions plus price-dynamics parameters.

Each instrument in ``config/universe.yaml`` is the :class:`~portfolio_sim.domain.Asset` fields plus a
``dynamics`` block used only by the market simulator. The Asset values here are the *initial* (day 0)
state; risk_score / rating / status can change during a simulation, and consumers must read the
as-of-day values from :meth:`portfolio_sim.market.state.MarketPath.state_at`, never from here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from portfolio_sim.config_io import load_yaml
from portfolio_sim.domain import Asset


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class InstrumentDynamics(_Frozen):
    """Simulator parameters for one instrument (annualised, log-return space).

    Prices are total-return NAVs: ``drift`` includes carry (bond yield / dividends reinvested).
    ``loadings`` maps factor name -> exposure; unlisted factors have loading 0. For bonds the
    ``rates`` loading is minus the modified duration (the rates factor is a yield change).
    """

    price: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    drift: Annotated[float, Field(allow_inf_nan=False)] = 0.0
    idio_vol: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    loadings: dict[str, Annotated[float, Field(allow_inf_nan=False)]] = Field(default_factory=dict)


class InstrumentSpec(_Frozen):
    """Static asset definition (day-0 state) plus its simulator dynamics."""

    asset: Asset
    dynamics: InstrumentDynamics


class Universe(_Frozen):
    """Ordered collection of instruments. Order defines the column order of price arrays."""

    instruments: tuple[InstrumentSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        seen: set[str] = set()
        for spec in self.instruments:
            iid = spec.asset.id
            if iid in seen:
                raise ValueError(f"duplicate instrument id {iid!r}")
            seen.add(iid)
        return self

    @property
    def ids(self) -> tuple[str, ...]:
        """Instrument ids in column order."""
        return tuple(s.asset.id for s in self.instruments)

    @property
    def assets(self) -> dict[str, Asset]:
        """Day-0 (initial) Asset objects keyed by id. Not the as-of-day state."""
        return {s.asset.id: s.asset for s in self.instruments}

    def index_of(self, instrument_id: str) -> int:
        """Column index of ``instrument_id``; KeyError if unknown."""
        for i, s in enumerate(self.instruments):
            if s.asset.id == instrument_id:
                return i
        raise KeyError(instrument_id)

    def check_factors(self, factor_names: Iterable[str]) -> None:
        """Raise ValueError if any instrument loads on a factor not in ``factor_names``."""
        known = set(factor_names)
        for s in self.instruments:
            unknown = set(s.dynamics.loadings) - known
            if unknown:
                raise ValueError(f"{s.asset.id}: unknown factor(s) {sorted(unknown)}")

    def loadings_matrix(self, factor_names: tuple[str, ...]) -> np.ndarray:
        """``(n_instruments, n_factors)`` float matrix of factor loadings."""
        self.check_factors(factor_names)
        return np.array(
            [[s.dynamics.loadings.get(f, 0.0) for f in factor_names] for s in self.instruments],
            dtype=np.float64,
        ).reshape(len(self.instruments), len(factor_names))


def universe_from_mapping(data: Mapping[str, object]) -> Universe:
    """Build a Universe from a parsed ``universe.yaml`` mapping (``instruments: [...]``)."""
    raw = data.get("instruments")
    if not isinstance(raw, list):
        raise TypeError("universe config needs an 'instruments' list")
    specs: list[InstrumentSpec] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise TypeError(f"instrument entry must be a mapping, got {entry!r}")
        fields = dict(entry)
        dynamics = fields.pop("dynamics", None)
        specs.append(InstrumentSpec.model_validate({"asset": fields, "dynamics": dynamics}))
    return Universe(instruments=tuple(specs))


def load_universe(path: str | Path, factor_names: Iterable[str] | None = None) -> Universe:
    """Load and validate ``universe.yaml``; optionally check loadings against known factors."""
    universe = universe_from_mapping(load_yaml(path))
    if factor_names is not None:
        universe.check_factors(factor_names)
    return universe
