"""Shared helpers for client tests: shipped client config, raw-dict variants and populations."""

from __future__ import annotations

import copy
from functools import cache
from typing import Any

from portfolio_sim.clients import ClientPopulation, ClientsConfig, generate_population
from portfolio_sim.config_io import load_yaml
from tests.unit.market_factories import CONFIG_DIR, N_DAYS, market_config, universe

SIM_YAML = CONFIG_DIR / "simulation.yaml"


@cache
def _raw_clients() -> dict[str, Any]:
    return load_yaml(SIM_YAML)["clients"]


def raw_clients() -> dict[str, Any]:
    """A deep copy of the shipped ``clients:`` mapping (tweak it to build invalid variants)."""
    return copy.deepcopy(_raw_clients())


@cache
def clients_config() -> ClientsConfig:
    """Shipped client config (immutable, so caching is safe)."""
    return ClientsConfig.model_validate(_raw_clients())


def days_per_year() -> int:
    """Trading days per year from the shipped market config."""
    return market_config().trading_days_per_year


@cache
def population(seed: int = 42, n_days: int = N_DAYS) -> ClientPopulation:
    """Population generated from the shipped configs."""
    return generate_population(
        clients_config(), universe(), seed=seed, n_days=n_days, days_per_year=days_per_year()
    )


def population_with(cfg: ClientsConfig, seed: int = 42, n_days: int = N_DAYS) -> ClientPopulation:
    """Population generated from a custom client config."""
    return generate_population(
        cfg, universe(), seed=seed, n_days=n_days, days_per_year=days_per_year()
    )
