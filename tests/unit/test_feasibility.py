"""IPS feasibility check: eligibility, issuer/sector capacity and exemptions."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_sim.clients import (
    build_ips,
    class_capacity,
    eligible_assets,
    ips_feasibility_problems,
    is_feasible,
)
from portfolio_sim.domain import AssetClass, RiskProfile
from tests.unit.client_factories import clients_config
from tests.unit.market_factories import universe

D = Decimal


def _exempt() -> frozenset[str]:
    return clients_config().concentration_exempt_sectors


@pytest.mark.parametrize("profile", list(RiskProfile))
def test_shipped_templates_feasible(profile: RiskProfile) -> None:
    t = clients_config().template(profile)
    assert ips_feasibility_problems(t.ips, t.max_risk_score, universe().assets, _exempt()) == []


def test_eligibility_respects_risk_exclusions_and_instruments() -> None:
    t = clients_config().template(RiskProfile.AGGRESSIVE)
    ips = build_ips(t, excluded_sectors={"TOBACCO"}, excluded_instruments={"OILGAS_EQ"})
    ids = {a.id for a in eligible_assets(ips, 3, universe().assets)}
    assert "SMOKECO_EQ" not in ids and "LEAFCO_EQ" not in ids     # excluded sector
    assert "OILGAS_EQ" not in ids                                 # excluded instrument
    assert "CLOUDNINE_EQ" not in ids                              # risk 5 > 3
    assert "BANKCO_EQ" in ids


def test_conservative_excluding_energy_is_infeasible() -> None:
    # Conservative corp bonds: AAA_CORP_1 (FINANCIALS) + AAA_CORP_2/3 (ENERGY). Without ENERGY
    # only one issuer remains: capacity 0.10 < target 0.20.
    t = clients_config().template(RiskProfile.CONSERVATIVE)
    ips = build_ips(t, excluded_sectors={"ENERGY"})
    problems = ips_feasibility_problems(ips, t.max_risk_score, universe().assets, _exempt())
    assert len(problems) == 1 and problems[0].startswith("corp_bond")
    cap = class_capacity(ips, t.max_risk_score, universe().assets, _exempt(), AssetClass.CORP_BOND)
    assert cap == D("0.10")


def test_class_with_no_eligible_instruments_is_flagged() -> None:
    t = clients_config().template(RiskProfile.MODERATE)
    ips = build_ips(t, excluded_instruments={"GOLD_ETF"})  # moderate has a 5% gold target
    assert not is_feasible(ips, t.max_risk_score, universe().assets, _exempt())


def test_zero_target_classes_ignored() -> None:
    # Conservative equity/gold targets are 0 and no such instrument is eligible: still feasible.
    t = clients_config().template(RiskProfile.CONSERVATIVE)
    assert is_feasible(t.ips, t.max_risk_score, universe().assets, _exempt())


def test_sovereign_exemption_lifts_issuer_cap() -> None:
    t = clients_config().template(RiskProfile.CONSERVATIVE)
    assets = universe().assets
    with_ex = class_capacity(t.ips, 2, assets, _exempt(), AssetClass.GOVT_BOND)
    without = class_capacity(t.ips, 2, assets, frozenset(), AssetClass.GOVT_BOND)
    assert with_ex == D(1)
    assert without == D("0.20")  # two issuers (GOI, STATE_GOVTS) x 0.10
    assert not is_feasible(t.ips, 2, assets, frozenset())


def test_sector_cap_binds_before_issuer_sum() -> None:
    # Aggressive: ENERGY equities have 3 issuers x 0.10 = 0.30, sector cap 0.30; FINANCIALS
    # 3 issuers; capacity is a sum of per-sector min(sector cap, issuers x issuer cap) <= 1.
    t = clients_config().template(RiskProfile.AGGRESSIVE)
    cap = class_capacity(t.ips, 5, universe().assets, _exempt(), AssetClass.EQUITY)
    assert D(0) < cap <= D(1)
    only_tobacco_allowed = build_ips(
        t,
        excluded_sectors={"FINANCIALS", "IT", "ENERGY", "PHARMA", "FMCG", "AUTO", "METALS"},
    )
    cap_tob = class_capacity(only_tobacco_allowed, 5, universe().assets, _exempt(),
                             AssetClass.EQUITY)
    assert cap_tob == D("0.20")  # 2 tobacco issuers x 0.10, under the 0.30 sector cap
