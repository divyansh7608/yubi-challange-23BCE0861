"""Portfolio valuation and weight tests (hand-computed cases + Hypothesis properties)."""

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from portfolio_sim.domain import AssetClass, Holding, Portfolio
from tests.unit.domain_factories import make_assets

D = Decimal
ASSETS = make_assets()
PRICES = {
    "LIQUID_FUND": D("10"),
    "GSEC_10Y": D("100"),
    "AAA_CORP_1": D("1000"),
    "BANK_EQ": D("500"),
    "TOBACCO_EQ": D("250"),
}


def _pf(cash: str, **qty: int) -> Portfolio:
    return Portfolio(
        client_id="C",
        cash=D(cash),
        holdings={iid: Holding(instrument_id=iid, quantity=q) for iid, q in qty.items()},
    )


# Total = cash 1000 + LF 100*10=1000 + GSEC 30*100=3000 + CORP 2*1000=2000
#       + BANK 4*500=2000 + TOBACCO 4*250=1000  = 10_000
PF = _pf("1000.00", LIQUID_FUND=100, GSEC_10Y=30, AAA_CORP_1=2, BANK_EQ=4, TOBACCO_EQ=4)


def test_values() -> None:
    assert PF.holdings_value(PRICES) == D("9000.00")
    assert PF.total_value(PRICES) == D("10000.00")


def test_weights_by_asset_class_counts_cash() -> None:
    w = PF.weights_by_asset_class(PRICES, ASSETS)
    assert set(w) == set(AssetClass)
    assert w[AssetClass.CASH] == D("0.2")  # 1000 cash + 1000 liquid fund
    assert w[AssetClass.GOVT_BOND] == D("0.3")
    assert w[AssetClass.CORP_BOND] == D("0.2")
    assert w[AssetClass.EQUITY] == D("0.3")
    assert w[AssetClass.GOLD] == D("0")
    assert sum(w.values()) == D("1")


def test_weights_by_sector() -> None:
    w = PF.weights_by_sector(PRICES, ASSETS)
    assert w == {
        "CASH": D("0.1"),
        "SOVEREIGN": D("0.3"),
        "FINANCIALS": D("0.4"),  # corp bond 2000 + bank equity 2000
        "TOBACCO": D("0.1"),
    }


def test_weights_by_issuer_groups_across_asset_classes() -> None:
    w = PF.weights_by_issuer(PRICES, ASSETS)
    assert w["BANKCO"] == D("0.4")  # bond + equity of the same issuer
    assert w["GOI"] == D("0.3")
    assert w["SMOKECO"] == D("0.1")


def test_weights_by_instrument() -> None:
    w = PF.weights_by_instrument(PRICES)
    assert w["BANK_EQ"] == D("0.2")
    assert "cash" not in w


def test_zero_quantity_positions_ignored() -> None:
    p = _pf("100.00", BANK_EQ=0)
    assert p.weights_by_sector(PRICES, ASSETS) == {}
    assert p.weights_by_asset_class(PRICES, ASSETS)[AssetClass.CASH] == D("1")


def test_empty_portfolio_has_no_weights() -> None:
    p = _pf("0")
    assert p.total_value(PRICES) == D("0.00")
    assert p.weights_by_asset_class(PRICES, ASSETS) == {}
    assert p.weights_by_sector(PRICES, ASSETS) == {}
    assert p.weights_by_issuer(PRICES, ASSETS) == {}
    assert p.weights_by_instrument(PRICES) == {}


def test_missing_price_raises() -> None:
    with pytest.raises(ValueError, match="no price"):
        _pf("0", BANK_EQ=1).total_value({})


def test_unknown_asset_raises() -> None:
    p = _pf("0", MYSTERY=1)
    with pytest.raises(ValueError, match="unknown instrument"):
        p.weights_by_sector({"MYSTERY": D("1")}, ASSETS)


def test_position_value_rounded_to_paisa() -> None:
    p = _pf("0", BANK_EQ=3)
    assert p.total_value({"BANK_EQ": D("0.3333")}) == D("1.00")  # 0.9999 -> 1.00


# --- properties ---------------------------------------------------------------------------

_qty = st.integers(min_value=0, max_value=100_000)
_price = st.decimals(min_value=D("0.01"), max_value=D("100000"), places=4)


@given(
    cash=st.decimals(min_value=D("0"), max_value=D("1e9"), places=2),
    qtys=st.fixed_dictionaries({iid: _qty for iid in ASSETS}),
    prices=st.fixed_dictionaries({iid: _price for iid in ASSETS}),
)
def test_weights_sum_to_one_and_are_in_unit_interval(
    cash: Decimal, qtys: dict[str, int], prices: dict[str, Decimal]
) -> None:
    p = Portfolio(client_id="C", cash=cash,
                  holdings={i: Holding(instrument_id=i, quantity=q) for i, q in qtys.items()})
    total = p.total_value(prices)
    by_class = p.weights_by_asset_class(prices, ASSETS)
    if total == 0:
        assert by_class == {}
        return
    tol = D("1e-20")
    assert abs(sum(by_class.values()) - 1) < tol
    assert all(D("0") <= w <= 1 + tol for w in by_class.values())
    # Sector/issuer weights cover only invested value, so they sum to 1 - cash share.
    invested = 1 - p.cash / total
    assert abs(sum(p.weights_by_sector(prices, ASSETS).values()) - invested) < tol
    assert abs(sum(p.weights_by_issuer(prices, ASSETS).values()) - invested) < tol
