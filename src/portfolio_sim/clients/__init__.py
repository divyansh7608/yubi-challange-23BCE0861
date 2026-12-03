"""Client layer: seeded client population (profiles, IPS, exclusions, liquidity) and events."""

from portfolio_sim.clients.config import (
    ClientConfigError,
    ClientsConfig,
    ProfileTemplate,
    load_clients_config,
    validate_clients_config,
)
from portfolio_sim.clients.events import (
    EVENT_TYPES,
    ClientEvent,
    ClientMessage,
    Deposit,
    EventSchedule,
    ExclusionRequest,
    ProfileChange,
    WithdrawalRequest,
    generate_events,
)
from portfolio_sim.clients.feasibility import (
    class_capacity,
    eligible_assets,
    ips_feasibility_problems,
    is_feasible,
)
from portfolio_sim.clients.generator import ClientSetup, build_ips, generate_clients
from portfolio_sim.clients.population import ClientPopulation, generate_population
from portfolio_sim.clients.seeding import client_streams

__all__ = [
    "EVENT_TYPES",
    "ClientConfigError",
    "ClientEvent",
    "ClientMessage",
    "ClientPopulation",
    "ClientSetup",
    "ClientsConfig",
    "Deposit",
    "EventSchedule",
    "ExclusionRequest",
    "ProfileChange",
    "ProfileTemplate",
    "WithdrawalRequest",
    "build_ips",
    "class_capacity",
    "client_streams",
    "eligible_assets",
    "generate_clients",
    "generate_events",
    "generate_population",
    "ips_feasibility_problems",
    "is_feasible",
    "load_clients_config",
    "validate_clients_config",
]
