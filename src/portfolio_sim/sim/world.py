"""Build every component of one run from :class:`RunSettings` (no simulation logic here).

Config is parsed once and each section goes to its existing loader. The market path is simulated
up front (prices are exogenous) but only ever read through ``state_at(t)`` / ``history(t)``.
Agents get a :class:`~portfolio_sim.backends.base.DecisionRunner`; nothing an agent holds reaches
the gate, the engine or the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from portfolio_sim.agents import (
    AgentsConfig,
    ClientRelationsAgent,
    MarketAnalyst,
    PortfolioManager,
    agents_config_from_mapping,
)
from portfolio_sim.backends.adversarial import AdversarialBackend
from portfolio_sim.backends.base import DecisionBackend, DecisionLog, DecisionRunner
from portfolio_sim.backends.rule_based import RuleBasedBackend
from portfolio_sim.clients import (
    ClientPopulation,
    ClientsConfig,
    IPSGuard,
    client_streams,
    generate_events,
    generate_population,
    validate_clients_config,
)
from portfolio_sim.clients.user_file import load_user_clients
from portfolio_sim.compliance import (
    ComplianceConfig,
    ComplianceGate,
    ComplianceMonitor,
    compliance_config_from_mapping,
)
from portfolio_sim.execution import ExecutionEngine, Ledger
from portfolio_sim.market import (
    BASELINE,
    MarketPath,
    Scenario,
    load_scenario,
    load_universe,
    simulate_market,
)
from portfolio_sim.market.simulator import MarketConfig
from portfolio_sim.market.universe import Universe
from portfolio_sim.risk import RiskOfficer

from .settings import RunSettings


@dataclass(frozen=True, eq=False)
class World:
    """Everything one run needs, freshly built (no state shared between runs)."""

    settings: RunSettings
    universe: Universe
    scenario: Scenario
    market: MarketPath
    clients_config: ClientsConfig
    compliance_config: ComplianceConfig
    agents_config: AgentsConfig
    population: ClientPopulation
    gate: ComplianceGate
    monitor: ComplianceMonitor
    ledger: Ledger
    engine: ExecutionEngine
    decision_log: DecisionLog
    analyst: MarketAnalyst
    client_relations: ClientRelationsAgent
    portfolio_manager: PortfolioManager
    risk_officer: RiskOfficer


def make_backend(settings: RunSettings, agents_config: AgentsConfig) -> DecisionBackend:
    """The primary decision backend for ``settings.backend`` (``rule`` or ``adversarial``)."""
    settings.check_backend()
    if settings.backend == "adversarial":
        if agents_config.adversarial is None:
            raise ValueError("backend 'adversarial' needs an 'agents.adversarial' config section")
        if settings.seed is None:
            raise ValueError("settings must be resolved first")
        return AdversarialBackend(agents_config.adversarial, settings.seed)
    return RuleBasedBackend(agents_config)


def _population(
    settings: RunSettings, config: ClientsConfig, universe: Universe, days_per_year: int
) -> ClientPopulation:
    assert settings.seed is not None and settings.days is not None
    if settings.clients is None:
        return generate_population(config, universe, seed=settings.seed, n_days=settings.days,
                                   days_per_year=days_per_year)
    validate_clients_config(config, universe)
    setups = load_user_clients(settings.clients, config, universe, settings.days)
    _, events_rng = client_streams(settings.seed)
    schedule = generate_events(setups, config, universe, rng=events_rng, n_days=settings.days,
                               days_per_year=days_per_year)
    return ClientPopulation(setups=setups, schedule=schedule)


def build_world(settings: RunSettings, config_data: dict[str, Any]) -> World:
    """Wire every component for a *resolved* ``settings`` (seed/days/cadence set)."""
    if settings.seed is None or settings.days is None:
        raise ValueError("settings must be resolved first")
    market_cfg = MarketConfig.model_validate(config_data["market"])
    universe = load_universe(settings.universe, market_cfg.factors)
    scenario = load_scenario(settings.scenario) if settings.scenario else BASELINE
    market = simulate_market(universe, market_cfg, seed=settings.seed, n_days=settings.days,
                             scenario=scenario)
    clients_cfg = ClientsConfig.model_validate(config_data["clients"])
    ccfg = compliance_config_from_mapping(config_data)
    acfg = agents_config_from_mapping(config_data)
    population = _population(settings, clients_cfg, universe, market_cfg.trading_days_per_year)

    gate = ComplianceGate(ccfg)
    ledger = Ledger()
    engine = ExecutionEngine(gate, ledger, ccfg.execution)
    log = DecisionLog()
    primary = make_backend(settings, acfg)
    runner = DecisionRunner(primary, log, fallback=RuleBasedBackend(acfg))
    classes = {a.id: a.asset_class for a in universe.assets.values()}
    return World(
        settings=settings,
        universe=universe,
        scenario=scenario,
        market=market,
        clients_config=clients_cfg,
        compliance_config=ccfg,
        agents_config=acfg,
        population=population,
        gate=gate,
        monitor=ComplianceMonitor(ccfg),
        ledger=ledger,
        engine=engine,
        decision_log=log,
        analyst=MarketAnalyst(runner, classes, acfg.analyst, acfg.days_per_year),
        client_relations=ClientRelationsAgent(runner, IPSGuard(clients_cfg, universe.assets)),
        portfolio_manager=PortfolioManager(runner, acfg.portfolio_manager, ccfg),
        risk_officer=RiskOfficer(acfg.risk_officer, ccfg),
    )
