"""User clients file (``--clients``): YAML / CSV loading and the full problem list."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from portfolio_sim.clients.generator import ClientSetup
from portfolio_sim.clients.user_file import ClientsFileError, load_user_clients
from portfolio_sim.domain import AssetClass, RiskProfile
from tests.unit.client_factories import clients_config
from tests.unit.market_factories import universe

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample_clients.yaml"
N_DAYS = 504


def load(path: Path, n_days: int = N_DAYS) -> tuple[ClientSetup, ...]:
    return load_user_clients(path, clients_config(), universe(), n_days)


def write_yaml(tmp_path: Path, clients: object) -> Path:
    p = tmp_path / "clients.yaml"
    p.write_text(yaml.safe_dump(clients), encoding="utf-8")
    return p


def problems(path: Path, n_days: int = N_DAYS) -> list[str]:
    with pytest.raises(ClientsFileError) as exc:
        load(path, n_days)
    return exc.value.problems


GOOD = {"id": "U1", "name": "A", "risk_profile": "moderate", "initial_wealth": 1000000}


def test_shipped_sample_file_loads() -> None:
    setups = load(SAMPLE)
    assert [s.client.client_id for s in setups] == ["U001", "U002", "U003", "U004"]
    u2 = setups[1].client
    assert "TOBACCO" in u2.ips.excluded_sectors
    assert u2.ips.max_portfolio_volatility == Decimal("0.09")
    assert setups[0].client.ips.liquidity_needs[0].day == 120


def test_max_risk_score_comes_from_profile_template(tmp_path: Path) -> None:
    (s,) = load(write_yaml(tmp_path, [{**GOOD, "risk_profile": "conservative"}]))
    t = clients_config().template(RiskProfile.CONSERVATIVE)
    assert s.client.max_risk_score == t.max_risk_score
    assert s.client.ips.bands == t.ips.bands


def test_clients_key_and_band_override(tmp_path: Path) -> None:
    band = {"target": 0.1, "min": 0.03, "max": 0.15}
    gold = {"target": 0.03, "min": 0.0, "max": 0.10}  # moderate: cash +0.02, gold -0.02
    spec = {**GOOD, "ips_overrides": {"bands": {"cash": band, "gold": gold}}}
    (s,) = load(write_yaml(tmp_path, {"clients": [spec]}))
    assert s.client.ips.bands[AssetClass.CASH].target == Decimal("0.1")


def test_csv_happy_path(tmp_path: Path) -> None:
    p = tmp_path / "c.csv"
    p.write_text(
        "id,name,risk_profile,initial_wealth,excluded_sectors,excluded_instruments,"
        "liquidity_needs,max_issuer_weight\n"
        "U2,B,aggressive,5000000,TOBACCO;ENERGY,,100:50000;300:20000.50,0.08\n"
        "U1,A,conservative,2000000,,,,\n",
        encoding="utf-8",
    )
    a, b = load(p)
    assert (a.client.client_id, b.client.client_id) == ("U1", "U2")
    assert b.client.ips.excluded_sectors == {"TOBACCO", "ENERGY"}
    assert [n.amount for n in b.client.ips.liquidity_needs] == [Decimal(50000),
                                                                Decimal("20000.50")]
    assert b.client.ips.max_issuer_weight == Decimal("0.08")


def test_every_problem_is_listed(tmp_path: Path) -> None:
    rows = [
        {"id": "X1", "name": "Bad", "risk_profile": "reckless", "initial_wealth": -5},
        {**GOOD, "id": "X2", "excluded_sectors": ["NOPE"], "excluded_instruments": ["ZZZ"],
         "liquidity_needs": [{"day": 9999, "amount": 10}]},
        {**GOOD, "id": "X2", "risk_profile": "conservative",
         "ips_overrides": {"max_issuer_weight": 0.01}},
        {**GOOD, "id": "X4", "colour": "blue"},
        {**GOOD, "id": "X5", "liquidity_needs": [{"day": 50, "amount": 900000}]},
        {**GOOD, "id": "X6", "ips_overrides": {"min_cash_weight": 0.9}},
    ]
    found = "\n".join(problems(write_yaml(tmp_path, rows)))
    for expected in ("X1): risk_profile", "X1): initial_wealth", "sector 'NOPE'",
                     "instrument 'ZZZ'", "day 9999 is outside", "duplicate id",
                     "exceeds reachable capacity", "X4): colour", "exceeds the cash headroom",
                     "X6): IPS"):
        assert expected in found, expected


def test_file_level_errors(tmp_path: Path) -> None:
    assert problems(tmp_path / "missing.yaml") == ["file not found"]
    (tmp_path / "x.txt").write_text("hi", encoding="utf-8")
    assert "unsupported file type" in problems(tmp_path / "x.txt")[0]
    assert "no clients" in problems(write_yaml(tmp_path, []))[0]
    assert "expected a list" in problems(write_yaml(tmp_path, {"a": 1}))[0]
    bad = tmp_path / "bad.yaml"
    bad.write_text("clients: [", encoding="utf-8")
    assert "invalid YAML" in problems(bad)[0]
    csv_ = tmp_path / "c.csv"
    csv_.write_text("id,name\nU1,A\n", encoding="utf-8")
    assert "missing column" in problems(csv_)[0]


def test_liquidity_needs_respect_shorter_horizon(tmp_path: Path) -> None:
    p = write_yaml(tmp_path, [{**GOOD, "liquidity_needs": [{"day": 100, "amount": 1000}]}])
    load(p, n_days=504)
    assert any("outside the 60-day horizon" in m for m in problems(p, n_days=60))
