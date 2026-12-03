"""Shared helpers for market tests: shipped-config loaders and a tiny synthetic universe."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from portfolio_sim.domain import AssetClass
from portfolio_sim.market import (
    MarketConfig,
    MarketPath,
    Scenario,
    Universe,
    load_market_config,
    load_scenario,
    load_universe,
    simulate_market,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
SCENARIO_DIR = CONFIG_DIR / "scenarios"
N_DAYS = 504


@cache
def market_config() -> MarketConfig:
    """Shipped market config (immutable, so caching is safe)."""
    return load_market_config(CONFIG_DIR / "simulation.yaml")


@cache
def universe() -> Universe:
    """Shipped 35-instrument universe."""
    return load_universe(CONFIG_DIR / "universe.yaml", market_config().factors)


@cache
def scenario(name: str) -> Scenario:
    """A shipped scenario file by stem, e.g. ``"crash"``."""
    return load_scenario(SCENARIO_DIR / f"{name}.yaml")


def simulate(seed: int = 7, sc: Scenario | None = None, n_days: int = N_DAYS) -> MarketPath:
    """Simulate the shipped world."""
    return simulate_market(universe(), market_config(), seed=seed, n_days=n_days, scenario=sc)


def equity_ids() -> list[str]:
    """Ids of all equities in the shipped universe."""
    return [i for i, a in universe().assets.items() if a.asset_class is AssetClass.EQUITY]


def tiny_universe_data() -> dict[str, Any]:
    """A 3-instrument universe mapping (copy and tweak to build invalid variants)."""
    return {
        "instruments": [
            {"id": "CASH_F", "name": "Cash", "asset_class": "cash", "sector": "CASH",
             "issuer": "AMC", "risk_score": 1, "avg_daily_volume": 1000,
             "dynamics": {"price": 10, "drift": 0.05, "idio_vol": 0.001}},
            {"id": "BOND_A", "name": "Bond", "asset_class": "corp_bond", "sector": "FIN",
             "issuer": "B", "risk_score": 2, "rating": "AAA", "avg_daily_volume": 1000,
             "dynamics": {"price": 100, "drift": 0.07, "idio_vol": 0.01,
                          "loadings": {"rates": -4.0}}},
            {"id": "EQ_A", "name": "Equity", "asset_class": "equity", "sector": "IT",
             "issuer": "E", "risk_score": 4, "market_cap": "mid", "avg_daily_volume": 1000,
             "dynamics": {"price": 50, "idio_vol": 0.3, "loadings": {"market": 1.0}}},
        ]
    }
