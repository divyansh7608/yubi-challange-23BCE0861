"""Batch projection: sells before buys, costs and buffer, exact value conservation, weights."""

from __future__ import annotations

from decimal import Decimal

from portfolio_sim.compliance import canonical_order, class_weights, project, state_of
from portfolio_sim.domain import AssetClass, Side, bps_cost, to_money
from tests.unit.compliance_factories import (
    base_portfolio,
    ccfg,
    make_portfolio,
    order,
    toy_market,
)

D = Decimal


def test_canonical_order_sells_first_and_input_order_irrelevant() -> None:
    a = order("TECHSOFT_EQ", "buy", 1, oid="b2")
    b = order("BANKCO_EQ", "buy", 1, oid="b1")
    c = order("GSEC_5Y", "sell", 1, oid="s1")
    assert [o.order_id for o in canonical_order([a, b, c])] == ["s1", "b1", "b2"]
    assert canonical_order([c, a, b]) == canonical_order([b, c, a])


def test_cash_projection_buffer_and_costs() -> None:
    m = toy_market()
    before = state_of(make_portfolio(100_000, {"GSEC_5Y": 100}), m.state)
    after = project(before, [order("BANKCO_EQ", "buy", 10), order("GSEC_5Y", "sell", 10)],
                    m.state, ccfg())
    bps = ccfg().execution.total_bps
    sell = to_money(D(100) * D("0.98") * 10)
    buy = to_money(D(100) * D("1.02") * 10)
    expected = D(100_000) + sell - bps_cost(sell, bps) - buy - bps_cost(buy, bps)
    assert after.cash == expected
    assert after.quantity("GSEC_5Y") == 90 and after.quantity("BANKCO_EQ") == 10


def test_sell_funds_buy_in_same_batch() -> None:
    m = toy_market()
    before = state_of(make_portfolio(0, {"GSEC_5Y": 1000}), m.state)
    after = project(before, [order("BANKCO_EQ", Side.BUY, 400), order("GSEC_5Y", Side.SELL, 500)],
                    m.state, ccfg())
    assert after.cash > 0


def test_valuation_projection_conserves_total_exactly() -> None:
    m = toy_market(prices={"BANKCO_EQ": D("1234.5678"), "GOLD_ETF": D("61.0101")})
    before = state_of(base_portfolio(), m.state)
    after = project(before, [order("BANKCO_EQ", "sell", 333), order("GOLD_ETF", "buy", 777)],
                    m.state, ccfg())
    assert after.valuation.total == before.valuation.total
    # untouched positions keep exactly the same value
    assert after.valuation.values["TECHSOFT_EQ"] == before.valuation.values["TECHSOFT_EQ"]


def test_oversell_projects_negative_quantity_for_h3_to_catch() -> None:
    m = toy_market()
    before = state_of(make_portfolio(0, {"GSEC_5Y": 5}), m.state)
    after = project(before, [order("GSEC_5Y", "sell", 7)], m.state, ccfg())
    assert after.quantity("GSEC_5Y") == -2


def test_class_weights_earmark_reserve() -> None:
    m = toy_market()
    # 180k cash + 820k invested; 100k reserved -> cash weight (180-100)/(1000-100)
    pf = make_portfolio(180_000, {"GSEC_5Y": 8200})
    val = state_of(pf, m.state).valuation
    w = class_weights(val, m.state.assets, D(100_000))
    assert w[AssetClass.CASH] == D(80_000) / D(900_000)
    assert w[AssetClass.GOVT_BOND] == D(820_000) / D(900_000)
    assert abs(sum(w.values(), D(0)) - 1) < D("1e-20")
    # reserve larger than cash: only the cash is earmarked
    w2 = class_weights(val, m.state.assets, D(500_000))
    assert w2[AssetClass.CASH] == 0 and w2[AssetClass.GOVT_BOND] == 1
