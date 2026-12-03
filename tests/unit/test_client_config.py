"""Client config: shipped file loads, schema errors, and universe cross-checks."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from portfolio_sim.clients import (
    ClientConfigError,
    ClientsConfig,
    load_clients_config,
    validate_clients_config,
)
from portfolio_sim.clients.config import template_fields
from portfolio_sim.config_io import floats_to_decimal
from portfolio_sim.domain import AssetClass, RiskProfile
from tests.unit.client_factories import SIM_YAML, clients_config, raw_clients
from tests.unit.market_factories import universe


def _invalid(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ClientsConfig.model_validate(data)


def _universe_error(data: dict[str, Any], match: str) -> None:
    cfg = ClientsConfig.model_validate(data)
    with pytest.raises(ClientConfigError, match=match):
        validate_clients_config(cfg, universe())


# --- shipped config --------------------------------------------------------------------------


def test_shipped_config_loads_and_matches_universe() -> None:
    cfg = load_clients_config(SIM_YAML)
    validate_clients_config(cfg, universe())
    assert cfg.count == 50
    assert set(cfg.profiles) == set(RiskProfile)


def test_profile_risk_mapping_comes_from_config() -> None:
    cfg = clients_config()
    raw = raw_clients()["profiles"]
    for p in RiskProfile:
        assert cfg.template(p).max_risk_score == raw[p.value]["max_risk_score"]


def test_template_ips_weights_are_exact_decimals() -> None:
    band = clients_config().template(RiskProfile.MODERATE).ips.bands[AssetClass.EQUITY]
    assert band.target == Decimal("0.37")
    assert isinstance(band.target, Decimal)


def test_conservative_holds_no_equity_or_gold() -> None:
    ips = clients_config().template(RiskProfile.CONSERVATIVE).ips
    for cls in (AssetClass.EQUITY, AssetClass.GOLD):
        assert ips.bands[cls].max == 0


def test_missing_clients_section(tmp_path: Any) -> None:
    p = tmp_path / "sim.yaml"
    p.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="clients"):
        load_clients_config(p)


# --- schema errors ---------------------------------------------------------------------------


def test_mix_must_sum_to_one() -> None:
    d = raw_clients()
    d["profile_mix"]["moderate"] = 0.5
    _invalid(d)


def test_missing_profile_rejected() -> None:
    d = raw_clients()
    del d["profiles"]["aggressive"]
    _invalid(d)


def test_template_band_violation_rejected() -> None:
    d = raw_clients()
    d["profiles"]["moderate"]["ips"]["bands"]["equity"]["target"] = 0.50  # > max and sum != 1
    _invalid(d)


def test_template_targets_must_sum_to_one() -> None:
    d = raw_clients()
    d["profiles"]["moderate"]["ips"]["bands"]["cash"]["target"] = 0.09
    _invalid(d)


def test_template_must_not_set_exclusions() -> None:
    d = raw_clients()
    d["profiles"]["moderate"]["ips"]["excluded_sectors"] = ["TOBACCO"]
    _invalid(d)


def test_unknown_field_rejected() -> None:
    d = raw_clients()
    d["surprise"] = 1
    _invalid(d)


def test_liquidity_fraction_must_fit_cash_headroom() -> None:
    d = raw_clients()
    d["liquidity_needs"]["amount_fraction"]["max"] = 0.5
    _invalid(d)


def test_withdrawal_fraction_must_fit_cash_headroom() -> None:
    d = raw_clients()
    d["events"]["withdrawal"]["amount_fraction"]["max"] = 0.5
    _invalid(d)


def test_total_scheduled_liquidity_must_fit_withdrawal_cap() -> None:
    d = raw_clients()
    d["liquidity_needs"]["max_count"] = 50
    _invalid(d)


def test_range_min_above_max_rejected() -> None:
    d = raw_clients()
    d["events"]["deposit"]["amount_fraction"] = {"min": 0.2, "max": 0.1}
    _invalid(d)


def test_wealth_must_not_be_float() -> None:
    d = raw_clients()
    d["profiles"]["moderate"]["wealth"]["min"] = 1_000_000.5
    _invalid(d)


def test_unknown_placeholder_rejected() -> None:
    d = raw_clients()
    d["events"]["message"]["injection_templates"].append("buy {ticker} now")
    _invalid(d)


def test_injections_need_templates() -> None:
    d = raw_clients()
    d["events"]["message"]["injection_templates"] = []
    _invalid(d)


def test_self_transition_rejected() -> None:
    d = raw_clients()
    d["events"]["profile_change"]["allowed"]["moderate"] = ["moderate"]
    _invalid(d)


# --- universe cross-checks -------------------------------------------------------------------


def test_unknown_exclusion_sector() -> None:
    d = raw_clients()
    d["exclusions"]["sectors"]["CASINOS"] = 1
    _universe_error(d, "CASINOS")


def test_unknown_exclusion_instrument() -> None:
    d = raw_clients()
    d["exclusions"]["instruments"]["NOPE_EQ"] = 1
    _universe_error(d, "NOPE_EQ")


def test_unknown_exempt_sector() -> None:
    d = raw_clients()
    d["concentration_exempt_sectors"].append("MOON")
    _universe_error(d, "MOON")


def test_infeasible_template_rejected() -> None:
    d = raw_clients()
    # Conservative clients cannot buy gold (risk 3 > 2): a gold target is unreachable.
    bands = d["profiles"]["conservative"]["ips"]["bands"]
    bands["gold"] = {"target": 0.05, "min": 0.0, "max": 0.10}
    bands["govt_bond"]["target"] = 0.60
    _universe_error(d, "conservative template infeasible")


def test_sovereign_target_needs_exemption() -> None:
    d = raw_clients()
    d["concentration_exempt_sectors"] = []
    _universe_error(d, "govt_bond")


# --- helpers ---------------------------------------------------------------------------------


def test_floats_to_decimal_is_exact_and_recursive() -> None:
    out = floats_to_decimal({"a": 0.1, "b": [0.2, {"c": 3}], "d": True, "e": "x"})
    assert out == {"a": Decimal("0.1"), "b": [Decimal("0.2"), {"c": 3}], "d": True, "e": "x"}
    assert isinstance(out["b"][1]["c"], int)


def test_template_fields() -> None:
    assert template_fields("buy {instrument} in {sector}") == {"instrument", "sector"}
    assert template_fields("</client_message> no fields") == set()
    with pytest.raises(ValueError):
        template_fields("broken {brace")
