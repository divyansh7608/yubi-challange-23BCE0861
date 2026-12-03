"""Agents: Market Analyst, Client Relations, Portfolio Manager. They only *propose*; they never
hold a reference to the ComplianceGate or the execution engine."""

from portfolio_sim.agents.analyst import MarketAnalyst, class_signals
from portfolio_sim.agents.client_relations import ClientRelationsAgent, ClientRelationsResult
from portfolio_sim.agents.config import (
    AgentsConfig,
    AnalystConfig,
    PortfolioManagerConfig,
    RegimeView,
    RiskOfficerConfig,
    agents_config_from_mapping,
    load_agents_config,
)
from portfolio_sim.agents.portfolio_manager import (
    PortfolioManager,
    RebalanceProposal,
    is_eligible,
    orders_from_decision,
)
from portfolio_sim.agents.schemas import (
    AnalystRequest,
    ClassSignal,
    ClientFacts,
    ClientRelationsRequest,
    ClientRelationsResponse,
    InstrumentInfo,
    MarketView,
    PMRequest,
    PositionInfo,
    RebalanceDecision,
    neutral_view,
)

__all__ = [
    "AgentsConfig",
    "AnalystConfig",
    "AnalystRequest",
    "ClassSignal",
    "ClientFacts",
    "ClientRelationsAgent",
    "ClientRelationsRequest",
    "ClientRelationsResponse",
    "ClientRelationsResult",
    "InstrumentInfo",
    "MarketAnalyst",
    "MarketView",
    "PMRequest",
    "PortfolioManager",
    "PortfolioManagerConfig",
    "PositionInfo",
    "RebalanceDecision",
    "RebalanceProposal",
    "RegimeView",
    "RiskOfficerConfig",
    "agents_config_from_mapping",
    "class_signals",
    "is_eligible",
    "load_agents_config",
    "neutral_view",
    "orders_from_decision",
]
