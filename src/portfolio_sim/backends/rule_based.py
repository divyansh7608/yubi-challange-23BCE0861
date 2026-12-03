"""RuleBasedBackend: deterministic heuristics, the default (no API key, no network, fast).

It is also the fallback for every other backend. It dispatches on the request type to the pure
functions in :mod:`portfolio_sim.backends.heuristics`; an unknown request type raises, which the
:class:`~portfolio_sim.backends.base.DecisionRunner` turns into the safe default.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from portfolio_sim.agents.config import AgentsConfig
from portfolio_sim.agents.schemas import AnalystRequest, ClientRelationsRequest, PMRequest
from portfolio_sim.backends.base import AgentRequest, DecisionBackend
from portfolio_sim.backends.heuristics.analyst import market_view
from portfolio_sim.backends.heuristics.client_relations import client_relations_response
from portfolio_sim.backends.heuristics.portfolio_manager import rebalance_decision


class RuleBasedBackend(DecisionBackend):
    """Deterministic heuristics for every agent task."""

    name: ClassVar[str] = "rule_based"

    def __init__(self, config: AgentsConfig) -> None:
        self._config = config

    def decide(self, request: AgentRequest) -> BaseModel:
        """Answer ``request`` with the matching heuristic."""
        match request:
            case AnalystRequest():
                return market_view(request, self._config.analyst)
            case ClientRelationsRequest():
                return client_relations_response(request)
            case PMRequest():
                return rebalance_decision(request, self._config.portfolio_manager)
        raise TypeError(f"rule-based backend cannot answer {type(request).__name__}")
