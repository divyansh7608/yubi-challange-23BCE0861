"""Benchmark baselines as a decision backend, so they use the SAME pipeline as the agents.

Only the Portfolio Manager's answer differs. Client Relations, the Analyst, the Risk Officer, the
ComplianceGate, the ComplianceMonitor and the execution engine are exactly those of the rule-based
system, so a baseline is a *compliant* buy-and-hold / calendar rebalance: forced cures still trade
it. Neither baseline uses the market view (class targets are the plain IPS targets).

* ``buy_and_hold``: invest new cash (onboarding, deposits) towards the targets without selling
  eligible holdings; sell only what the account may no longer hold. Never rebalances.
* ``monthly_rebalance``: the same, plus a full rebalance to the targets every ``period_days``.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from portfolio_sim.agents.config import AgentsConfig
from portfolio_sim.agents.schemas import PMRequest, RebalanceDecision
from portfolio_sim.backends.base import AgentRequest
from portfolio_sim.backends.heuristics.portfolio_manager import (
    buy_only_allocation,
    ineligible_positions,
    target_allocation,
)
from portfolio_sim.backends.rule_based import RuleBasedBackend
from portfolio_sim.domain import AssetClass
from portfolio_sim.domain.money import ZERO


class BaselineBackend(RuleBasedBackend):
    """Rule-based backend with the Portfolio Manager replaced by a passive policy."""

    name: ClassVar[str] = "baseline"

    def __init__(self, config: AgentsConfig, strategy: str, period_days: int) -> None:
        super().__init__(config)
        if strategy not in ("buy_and_hold", "monthly_rebalance"):
            raise ValueError(f"unknown baseline strategy {strategy!r}")
        self._strategy = strategy
        self._period = period_days
        self._pm = config.portfolio_manager

    def decide(self, request: AgentRequest) -> BaseModel:
        """The baseline's answer to a PM request; every other request is answered by the rules."""
        if not isinstance(request, PMRequest):
            return super().decide(request)
        if request.total_value <= ZERO:
            return RebalanceDecision(action="hold", rationale="empty account")
        targets = request.ips.target_weights()
        if self._strategy == "monthly_rebalance" and request.day % self._period == 0:
            return RebalanceDecision(
                action="rebalance", rationale="monthly rebalance to IPS targets",
                target_weights=target_allocation(request, targets, self._pm))
        idle = (request.class_weights.get(AssetClass.CASH, ZERO)
                - targets[AssetClass.CASH]) > self._pm.drift_threshold
        if not idle and not ineligible_positions(request):
            return RebalanceDecision(action="hold", rationale="buy and hold")
        weights = buy_only_allocation(request, targets, self._pm)
        return RebalanceDecision(action="rebalance", rationale="invest cash / sell ineligible",
                                 target_weights=weights)
