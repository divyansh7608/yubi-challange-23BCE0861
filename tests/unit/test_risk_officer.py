"""Risk Officer: shrink-only, whole-proposal scaling into volatility / turnover budgets."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from portfolio_sim.compliance import AccountContext
from portfolio_sim.domain import Order, RiskProfile, Side, to_money
from portfolio_sim.risk import RiskOfficer, largest_passing, scale_orders
from tests.unit.agent_factories import agents_cfg
from tests.unit.compliance_factories import (
    base_portfolio,
    ccfg,
    make_client,
    make_portfolio,
    order,
    toy_market,
)
from tests.unit.market_factories import universe

RO_CFG = agents_cfg().risk_officer


def _ro() -> RiskOfficer:
    return RiskOfficer(RO_CFG, ccfg())


def test_within_budget_is_unchanged() -> None:
    orders = [order("GSEC_5Y", "sell", 100), order("GSEC_2Y", "buy", 100)]
    a = _ro().review(orders, base_portfolio(), make_client(), toy_market())
    assert a.orders == tuple(orders) and a.scale == 1.0 and a.notes == ()


def test_risk_adding_proposal_is_scaled_into_the_vol_budget() -> None:
    client = make_client(RiskProfile.MODERATE)
    orders = [order("GSEC_5Y", "sell", 3000), order("TECHSOFT_EQ", "buy", 1500),
              order("PHARMACO_EQ", "buy", 1400)]
    a = _ro().review(orders, base_portfolio(), client, toy_market())
    budget = RO_CFG.vol_budget_fraction * float(client.ips.max_portfolio_volatility)
    assert a.proposed.volatility > budget > a.current.volatility  # precondition
    assert 0.0 < a.vol_scale < 1.0
    assert a.adjusted.volatility <= budget + 1e-9
    # whole proposal scaled: sells shrink too, so the rebalance stays roughly cash-neutral
    sells = {o.instrument_id: o.quantity for o in a.orders if o.side is Side.SELL}
    assert sells["GSEC_5Y"] < 3000


def test_de_risking_proposal_is_never_cut() -> None:
    """Already over the ceiling (e.g. after a vol spike): a trade that lowers vol passes as is."""
    client = make_client(RiskProfile.MODERATE)
    pf = make_portfolio(50_000, {"TECHSOFT_EQ": 3000, "BANKCO_EQ": 3000, "OILGAS_EQ": 3500})
    orders = [order("TECHSOFT_EQ", "sell", 1000), order("GSEC_5Y", "buy", 1000)]
    a = _ro().review(orders, pf, client, toy_market())
    assert a.current.volatility > float(client.ips.max_portfolio_volatility)
    assert a.proposed.volatility < a.current.volatility
    assert a.scale == 1.0 and a.orders == tuple(orders)


def test_turnover_budget_scales_churn() -> None:
    client = make_client(RiskProfile.MODERATE)  # cap 0.20 -> budget 0.18
    acct = AccountContext(month_buy_notional=to_money(150_000),
                          month_sell_notional=to_money(150_000))
    orders = [order("GSEC_5Y", "sell", 1000), order("GSEC_2Y", "buy", 1000)]
    a = _ro().review(orders, base_portfolio(), client, toy_market(), acct)
    budget = RO_CFG.turnover_budget_fraction * client.ips.max_monthly_turnover
    assert a.proposed.month_turnover > budget
    assert 0.0 < a.turnover_scale < 1.0
    assert a.adjusted.month_turnover <= budget


def test_investing_new_cash_is_not_turnover() -> None:
    client = make_client(RiskProfile.MODERATE)
    acct = AccountContext(month_buy_notional=to_money(0), month_sell_notional=to_money(190_000))
    orders = [order("GSEC_2Y", "buy", 500)]
    a = _ro().review(orders, make_portfolio(1_000_000), client, toy_market(), acct)
    assert a.turnover_scale == 1.0


def test_mismatched_portfolio_is_rejected() -> None:
    with pytest.raises(ValueError):
        _ro().review([], make_portfolio(1, client_id="X"), make_client(), toy_market())


def test_scale_orders_bounds() -> None:
    with pytest.raises(ValueError):
        scale_orders([], 1.5)
    o = order("GSEC_2Y", "buy", 10)
    assert scale_orders([o], 0.0) == []
    assert scale_orders([o], 0.55)[0].quantity == 5


@settings(max_examples=200, deadline=None)
@given(b=st.floats(0, 1, allow_nan=False), steps=st.integers(1, 40))
def test_largest_passing_finds_threshold(b: float, steps: int) -> None:
    s = largest_passing(lambda x: x <= b, steps)
    assert s <= b and b - s <= 2.0 ** -steps


_orders = st.lists(
    st.tuples(st.sampled_from(universe().ids), st.sampled_from([Side.BUY, Side.SELL]),
              st.integers(1, 20_000)),
    max_size=8,
)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(raw=_orders, profile=st.sampled_from(list(RiskProfile)),
       month=st.integers(0, 300_000))
def test_risk_officer_only_ever_shrinks(raw: list[tuple[str, Side, int]], profile: RiskProfile,
                                        month: int) -> None:
    """For ANY proposal: output = input orders (same id/side/instrument) with qty <= input."""
    orders: list[Order] = [order(iid, side, q, oid=f"P{k}") for k, (iid, side, q) in enumerate(raw)]
    acct = AccountContext(month_buy_notional=Decimal(month), month_sell_notional=Decimal(month))
    a = _ro().review(orders, base_portfolio(), make_client(profile), toy_market(), acct)
    by_id = {o.order_id: o for o in orders}
    assert 0.0 <= a.scale <= 1.0
    for out in a.orders:
        src = by_id[out.order_id]
        assert (out.side, out.instrument_id, out.client_id, out.forced) == (
            src.side, src.instrument_id, src.client_id, src.forced)
        assert 1 <= out.quantity <= src.quantity
    assert len({o.order_id for o in a.orders}) == len(a.orders)
