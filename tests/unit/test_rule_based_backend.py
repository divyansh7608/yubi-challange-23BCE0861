"""RuleBasedBackend dispatch / determinism, and the agents config loader."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from portfolio_sim.agents import (
    AgentsConfig,
    AnalystRequest,
    ClientRelationsResponse,
    agents_config_from_mapping,
)
from portfolio_sim.backends import AgentRequest
from portfolio_sim.config_io import load_yaml
from tests.unit.agent_factories import agents_cfg, rule_backend
from tests.unit.client_factories import SIM_YAML


class _UnknownRequest(AgentRequest):
    task = "unknown"
    response_model = ClientRelationsResponse


def test_unknown_request_type_raises() -> None:
    with pytest.raises(TypeError):
        rule_backend().decide(_UnknownRequest(day=0))


def test_answers_are_deterministic_across_instances() -> None:
    req = AnalystRequest(day=5, n_returns=5, min_history_days=21, long_window_years=0.25,
                         signals={})
    assert rule_backend().decide(req) == rule_backend().decide(req)


def test_shipped_agents_config_loads() -> None:
    cfg = agents_cfg()
    assert isinstance(cfg, AgentsConfig)
    assert cfg.days_per_year == 252
    assert cfg.analyst.short_window <= cfg.analyst.long_window


def _raw() -> dict[str, Any]:
    return copy.deepcopy(load_yaml(SIM_YAML))


@pytest.mark.parametrize("path, value", [
    (("analyst", "short_window"), 100),            # > long_window
    (("analyst", "volatile_vol"), 0.5),            # >= crisis_vol
    (("analyst", "min_history_days"), 999),        # > long_window
    (("analyst", "crisis_drawdown"), 0.1),         # must be negative
    (("portfolio_manager", "max_tilt"), 0.7),
    (("portfolio_manager", "drift_threshold"), 0),
    (("risk_officer", "vol_budget_fraction"), 1.5),
    (("risk_officer", "search_steps"), 0),
])
def test_invalid_agents_config_is_rejected(path: tuple[str, str], value: object) -> None:
    raw = _raw()
    raw["agents"][path[0]][path[1]] = value
    with pytest.raises(ValidationError):
        agents_config_from_mapping(raw)


def test_regime_bias_must_cover_every_regime() -> None:
    raw = _raw()
    del raw["agents"]["analyst"]["regime_bias"]["crisis"]
    with pytest.raises(ValidationError):
        agents_config_from_mapping(raw)


def test_missing_section_is_reported() -> None:
    raw = _raw()
    del raw["agents"]
    with pytest.raises(ValueError, match="agents"):
        agents_config_from_mapping(raw)
