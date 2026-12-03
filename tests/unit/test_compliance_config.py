"""Compliance config: shipped values, injected cross-section values, validation errors."""

from __future__ import annotations

import copy
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from portfolio_sim.compliance import compliance_config_from_mapping
from portfolio_sim.config_io import load_yaml
from tests.unit.client_factories import SIM_YAML
from tests.unit.compliance_factories import ccfg


def _raw() -> dict[str, Any]:
    return copy.deepcopy(load_yaml(SIM_YAML))


def test_shipped_values() -> None:
    cfg = ccfg()
    assert cfg.adv_max_fraction == Decimal("0.1")
    assert cfg.reserve_horizon_days == 10
    assert cfg.cure_window_days == 3
    assert cfg.execution.total_bps == Decimal(15)
    assert isinstance(cfg.price_buffer, Decimal)


def test_cross_section_values_injected() -> None:
    cfg = ccfg()
    raw = _raw()
    assert cfg.concentration_exempt_sectors == frozenset(
        raw["clients"]["concentration_exempt_sectors"])
    assert cfg.days_per_year == raw["market"]["trading_days_per_year"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("compliance", "adv_max_fraction"), 0.0),
        (("compliance", "adv_max_fraction"), 1.5),
        (("compliance", "price_buffer"), 1.0),
        (("compliance", "reserve_horizon_days"), -1),
        (("compliance", "risk_model", "prior_correlation"), 1.0),
        (("compliance", "risk_model", "min_history_days"), 100),  # > lookback
        (("execution", "cost_bps"), -1),
    ],
)
def test_invalid_values_rejected(path: tuple[str, ...], value: Any) -> None:
    raw = _raw()
    node = raw
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    with pytest.raises(ValidationError):
        compliance_config_from_mapping(raw)


def test_prior_vol_must_cover_all_classes() -> None:
    raw = _raw()
    del raw["compliance"]["risk_model"]["prior_vol"]["gold"]
    with pytest.raises(ValidationError):
        compliance_config_from_mapping(raw)


def test_unknown_key_rejected() -> None:
    raw = _raw()
    raw["compliance"]["typo_limit"] = 1
    with pytest.raises(ValidationError):
        compliance_config_from_mapping(raw)


def test_missing_section() -> None:
    raw = _raw()
    del raw["execution"]
    with pytest.raises(ValueError, match="execution"):
        compliance_config_from_mapping(raw)
