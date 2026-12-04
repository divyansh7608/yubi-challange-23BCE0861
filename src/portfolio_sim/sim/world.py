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
from portfolio_sim.backends.baselines import BaselineBackend
from portfolio_sim.backends.llm import Budget, LLMBackend, ReplayBackend
from portfolio_sim.backends.llm_config import LLMConfig, LLMEndpoint, llm_config_from_mapping
from portfolio_sim.backends.llm_prompts import TEMPLATE_VERSIONS
from portfolio_sim.backends.llm_transport import HttpTransport, Transport
from portfolio_sim.backends.replay import RecordingTransport, ReplayFile, ReplayTransport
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
from portfolio_sim.reporting.config import ReportingConfig, reporting_config_from_mapping
from portfolio_sim.risk import RiskOfficer

from .settings import LLM_BACKENDS, RunSettings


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
    llm: LLMBackend | None = None
    """The primary backend when it is ``llm`` or ``replay`` (for call statistics)."""
    llm_config: LLMConfig | None = None
    reporting: ReportingConfig | None = None
    trading_days_per_year: int = 252


def record_meta(settings: RunSettings) -> dict[str, Any]:
    """Header of a record file: what replay needs to reproduce the recording."""
    return {
        "llm_model": settings.llm_model, "llm_clients": settings.llm_clients,
        "llm_days": settings.llm_days, "llm_max_calls": settings.llm_max_calls,
        "seed": settings.seed, "days": settings.days, "templates": dict(TEMPLATE_VERSIONS),
    }


def make_llm_backend(
    settings: RunSettings,
    agents_config: AgentsConfig,
    config: LLMConfig,
    client_ids: tuple[str, ...],
    transport: Transport | None = None,
) -> LLMBackend:
    """The llm or replay backend. ``transport`` replaces the model call (tests, planning)."""
    assert settings.cadence is not None and settings.llm_model is not None
    assert settings.llm_clients is not None and settings.llm_days is not None
    assert settings.llm_max_calls is not None
    kind: type[LLMBackend] = LLMBackend
    if settings.backend == "replay":
        assert settings.replay is not None
        kind = ReplayBackend
        transport = transport or ReplayTransport(ReplayFile.load(settings.replay))
    else:
        transport = transport or HttpTransport(LLMEndpoint.from_env(), config.timeout_seconds)
        if settings.record is not None:
            transport = RecordingTransport(transport, settings.record, record_meta(settings))
    budget = Budget(clients=frozenset(sorted(client_ids)[: settings.llm_clients]),
                    days=settings.llm_days, max_calls=settings.llm_max_calls,
                    cadence=settings.cadence)
    return kind(transport, settings.llm_model, budget, agents_config.analyst,
                config.max_output_tokens)


def make_backend(
    settings: RunSettings, agents_config: AgentsConfig, config_data: dict[str, Any]
) -> DecisionBackend:
    """The primary decision backend for ``rule`` (or a baseline strategy) or ``adversarial``."""
    if settings.backend == "adversarial":
        if agents_config.adversarial is None:
            raise ValueError("backend 'adversarial' needs an 'agents.adversarial' config section")
        if settings.seed is None:
            raise ValueError("settings must be resolved first")
        return AdversarialBackend(agents_config.adversarial, settings.seed)
    if settings.strategy != "agentic":
        period = compliance_config_from_mapping(config_data).days_per_month
        return BaselineBackend(agents_config, settings.strategy, period)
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


def build_world(
    settings: RunSettings, config_data: dict[str, Any], transport: Transport | None = None
) -> World:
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
    llm: LLMBackend | None = None
    llm_cfg: LLMConfig | None = None
    primary: DecisionBackend
    if settings.backend in LLM_BACKENDS:
        llm_cfg = llm_config_from_mapping(config_data)
        ids = tuple(s.client.client_id for s in population.setups)
        primary = llm = make_llm_backend(settings, acfg, llm_cfg, ids, transport)
    else:
        primary = make_backend(settings, acfg, config_data)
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
        llm=llm,
        llm_config=llm_cfg,
        reporting=reporting_config_from_mapping(config_data),
        trading_days_per_year=market_cfg.trading_days_per_year,
    )
