"""Universe loading tests: shipped universe.yaml composition and validation failures."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from portfolio_sim.domain import AssetClass, AssetStatus
from portfolio_sim.domain.models import BOND_CLASSES
from portfolio_sim.market import load_universe, universe_from_mapping
from tests.unit.market_factories import CONFIG_DIR, tiny_universe_data, universe


def test_shipped_universe_composition() -> None:
    u = universe()
    assets = u.assets
    assert len(u.instruments) == 35
    assert len(set(u.ids)) == 35
    classes = {a.asset_class for a in assets.values()}
    assert classes == set(AssetClass)
    equities = [a for a in assets.values() if a.asset_class is AssetClass.EQUITY]
    assert len(equities) == 20
    sectors = {a.sector for a in equities}
    assert len(sectors) >= 8
    assert {"TOBACCO", "ENERGY"} <= sectors
    assert {a.market_cap for a in equities} == {"large", "mid", "small"}
    assert {"LIQUID_FUND", "GSEC_5Y", "GSEC_10Y", "GOLD_ETF"} <= set(assets)


def test_shipped_universe_attributes_are_sane() -> None:
    for spec in universe().instruments:
        a = spec.asset
        assert a.status is AssetStatus.ACTIVE
        assert (a.rating is not None) == (a.asset_class in BOND_CLASSES)
        assert spec.dynamics.price > 0
    # Risk scores follow BUILD_PLAN A2 ranges per class.
    ranges = {
        AssetClass.CASH: {1}, AssetClass.GOVT_BOND: {1, 2}, AssetClass.CORP_BOND: {2, 3, 4},
        AssetClass.EQUITY: {3, 4, 5}, AssetClass.GOLD: {3},
    }
    for a in universe().assets.values():
        assert a.risk_score in ranges[a.asset_class], a.id


def test_index_of_and_loadings_matrix() -> None:
    u = universe_from_mapping(tiny_universe_data())
    assert u.ids == ("CASH_F", "BOND_A", "EQ_A")
    assert u.index_of("EQ_A") == 2
    with pytest.raises(KeyError):
        u.index_of("NOPE")
    m = u.loadings_matrix(("market", "rates"))
    assert m.shape == (3, 2)
    assert m[1].tolist() == [0.0, -4.0]
    assert m[2].tolist() == [1.0, 0.0]


def test_unknown_factor_rejected(tmp_path: Path) -> None:
    path = tmp_path / "u.yaml"
    path.write_text(yaml.safe_dump(tiny_universe_data()), encoding="utf-8")
    assert len(load_universe(path, ["market", "rates"]).instruments) == 3
    with pytest.raises(ValueError, match="unknown factor"):
        load_universe(path, ["market"])


def test_duplicate_id_rejected() -> None:
    data = tiny_universe_data()
    data["instruments"].append(copy.deepcopy(data["instruments"][0]))
    with pytest.raises(ValidationError, match="duplicate"):
        universe_from_mapping(data)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("extra_field",), 1),                     # unknown Asset field
        (("dynamics", "typo"), 1),                 # unknown dynamics field
        (("dynamics", "price"), 0),                # non-positive price
        (("dynamics", "idio_vol"), -0.1),          # negative vol
        (("risk_score",), 6),                      # risk score out of 1..5
        (("rating",), "AAA"),                      # equity with a rating
    ],
)
def test_invalid_instrument_rejected(path: tuple[str, ...], value: object) -> None:
    data = tiny_universe_data()
    target = data["instruments"][2]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        universe_from_mapping(data)


def test_missing_dynamics_rejected() -> None:
    data = tiny_universe_data()
    del data["instruments"][0]["dynamics"]
    with pytest.raises(ValidationError):
        universe_from_mapping(data)


def test_non_mapping_yaml_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        load_universe(path)


def test_shipped_file_exists() -> None:
    assert (CONFIG_DIR / "universe.yaml").is_file()
