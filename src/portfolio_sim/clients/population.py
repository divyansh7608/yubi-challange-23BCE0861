"""Single entry point: validated config + universe + seed -> clients and their event schedule."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from portfolio_sim.market.universe import Universe

from .config import ClientsConfig, validate_clients_config
from .events import EventSchedule, generate_events
from .generator import ClientSetup, generate_clients
from .seeding import client_streams


class ClientPopulation(BaseModel):
    """The generated clients (with onboarding wealth) and their event schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    setups: tuple[ClientSetup, ...]
    schedule: EventSchedule

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [s.client.client_id for s in self.setups]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate client ids")
        unknown = {e.client_id for e in self.schedule.events} - set(ids)
        if unknown:
            raise ValueError(f"events for unknown clients: {sorted(unknown)}")
        return self


def generate_population(
    config: ClientsConfig,
    universe: Universe,
    *,
    seed: int,
    n_days: int,
    days_per_year: int,
) -> ClientPopulation:
    """Validate ``config`` against ``universe`` and generate the population for ``seed``.

    Uses the client RNG streams (:func:`~portfolio_sim.clients.seeding.client_streams`), never the
    market's. Raises ClientConfigError for a config inconsistent with the universe.
    """
    validate_clients_config(config, universe)
    gen_rng, events_rng = client_streams(seed)
    setups = generate_clients(config, universe, rng=gen_rng, n_days=n_days)
    schedule = generate_events(
        setups, config, universe, rng=events_rng, n_days=n_days, days_per_year=days_per_year
    )
    return ClientPopulation(setups=setups, schedule=schedule)
