"""Execution cost settings (``execution:`` section of ``config/simulation.yaml``).

The schema is :class:`~portfolio_sim.compliance.config.ExecutionCostConfig`, the same object the
ComplianceGate uses for its cash projection, so the gate and the engine can never disagree about
which costs apply. Fills happen at exactly the t+1 open; ``cost_bps + slippage_bps`` of the gross
notional is booked as one explicit COST ledger entry per trade.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from portfolio_sim.compliance.config import ExecutionCostConfig
from portfolio_sim.config_io import load_yaml


def execution_config_from_mapping(data: dict[str, Any]) -> ExecutionCostConfig:
    """Build the execution cost config from a parsed simulation.yaml mapping."""
    if "execution" not in data:
        raise ValueError("simulation config missing 'execution' section")
    return ExecutionCostConfig.model_validate(data["execution"])


def load_execution_config(path: str | Path) -> ExecutionCostConfig:
    """Load the execution cost config from a simulation YAML file."""
    return execution_config_from_mapping(load_yaml(path))
