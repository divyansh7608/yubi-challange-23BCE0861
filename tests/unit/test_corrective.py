"""Corrective planner regressions found by the Phase 9 adversarial runs: portfolios a hostile
agent can steer into, where the planner left a curable breach open for many days.

All use ``toy_market`` (every price 100) and a 1,000,000 account, so 100 units = 1%.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from portfolio_sim.compliance import ComplianceGate, ComplianceMonitor, MarketContext
from portfolio_sim.domain import Client, Order, Portfolio, Side
from tests.unit.compliance_factories import (
    apply_orders,
    ccfg,
    make_client,
    make_portfolio,
    toy_market,
)


def _cure(client: Client, pf: Portfolio, market: MarketContext
          ) -> tuple[Portfolio, list[Order], Any]:
    orders = ComplianceMonitor(ccfg()).corrective_orders(pf, client, market)
    decision = ComplianceGate(ccfg()).review_forced(orders, pf, client, market)
    return apply_orders(pf, [a.order for a in decision.approved], market), orders, decision


def _keys(client: Client, pf: Portfolio, market: MarketContext) -> set[str]:
    return {b.key for b in ComplianceMonitor(ccfg()).detect(pf, client, market)}


def _holdings(weights_pct: Mapping[str, float]) -> dict[str, int]:
    return {iid: round(w * 100) for iid, w in weights_pct.items()}


_EQUITY_37 = {"TECHSOFT_EQ": 7, "PHARMACO_EQ": 7, "OILGAS_EQ": 6, "INSURECO_EQ": 6,
              "STEELCO_EQ": 6, "AUTOMAKER_EQ": 5}


def test_cash_over_max_uses_classes_with_room_up_to_their_maximum() -> None:
    """The only underweight classes have no room (gold excluded, the two allowed corporate
    issuers full): the excess goes to a class between its target and maximum."""
    client = make_client(excluded_instruments={
        "GOLD_ETF", "AAA_CORP_1", "AA_CORP_1", "AA_CORP_2", "AA_CORP_3",
        "BBB_CORP_1", "BBB_CORP_2", "BBB_CORP_3"})
    holdings = _holdings({"GSEC_5Y": 32, "AAA_CORP_2": 7, "AAA_CORP_3": 7, "TECHSOFT_EQ": 7,
                          "PHARMACO_EQ": 7, "INSURECO_EQ": 7, "STEELCO_EQ": 6,
                          "AUTOMAKER_EQ": 5, "CONSUMERCO_EQ": 5})
    pf, market = make_portfolio(170_000, holdings), toy_market()
    assert _keys(client, pf, market) == {"cash:max"}
    after, _, _ = _cure(client, pf, market)
    assert _keys(client, after, market) == set()


def test_cash_class_excess_held_in_the_liquid_fund_is_redeemed() -> None:
    client = make_client()
    holdings = {**_holdings({"LIQUID_FUND": 20, "GSEC_5Y": 28, "AAA_CORP_2": 7,
                             "AA_CORP_3": 7}), **_holdings(_EQUITY_37)}
    pf, market = make_portfolio(10_000, holdings), toy_market()
    assert _keys(client, pf, market) == {"cash:max"}
    after, orders, _ = _cure(client, pf, market)
    assert any(o.instrument_id == "LIQUID_FUND" and o.side is Side.SELL for o in orders)
    assert _keys(client, after, market) == set()


def test_buys_are_affordable_under_the_gate_cash_projection() -> None:
    """Almost no raw cash: reinvesting 100% of the sale proceeds would fail the gate's price
    buffer + cost projection (H4) and the repair would drop the sale that cures the breach."""
    client = make_client()
    holdings = _holdings({"LIQUID_FUND": 8, "GSEC_5Y": 31.9, "AAA_CORP_2": 7, "AAA_CORP_3": 7,
                          "AA_CORP_3": 6, "TECHSOFT_EQ": 15, "PHARMACO_EQ": 7,
                          "INSURECO_EQ": 7, "STEELCO_EQ": 6, "AUTOMAKER_EQ": 5})
    pf, market = make_portfolio(1_000, holdings), toy_market()
    assert _keys(client, pf, market) == {"TECHSOFT"}
    after, _, decision = _cure(client, pf, market)
    assert decision.rejected == ()
    assert after.cash >= 0
    assert "TECHSOFT" not in _keys(client, after, market)


def test_issuer_room_is_freed_to_replace_an_unsuitable_bond() -> None:
    """AA_CORP_2 is downgraded above the client's ceiling. The only eligible corporate issuers
    are the same companies whose *shares* already fill their 8% issuer limit, so the shares must
    be swapped into other issuers; otherwise selling the bond breaches corp_bond:min, the gate
    refuses and a hard rule (H2) stays breached."""
    client = make_client(excluded_sectors={"FINANCIALS"})
    market = toy_market(overrides={"AA_CORP_2": {"risk_score": 4}})
    holdings = _holdings({"GSEC_5Y": 39, "AA_CORP_2": 7, "AA_CORP_3": 4, "CONSUMERCO_EQ": 3,
                          "POWERGRID_EQ": 7, "OILGAS_EQ": 7, "TECHSOFT_EQ": 7,
                          "PHARMACO_EQ": 7, "STEELCO_EQ": 6, "GOLD_ETF": 5})
    pf = make_portfolio(80_000, holdings)
    assert _keys(client, pf, market) == {"AA_CORP_2"}
    after, _, _ = _cure(client, pf, market)
    assert _keys(client, after, market) == set()


def test_bonds_of_the_same_issuer_are_moved_to_make_room_for_replacement_stock() -> None:
    """Phase 11.1 (seed 1019, C026): an excluded stock must be replaced by other equity, but the
    eligible issuers' 8% room is used up by their own *bonds*, with no other corporate issuer to
    swap into. The bonds must be sold (corp_bond stays above its minimum); without that the sale
    breaches equity:min, the gate refuses it and H1 stayed breached for over 100 days."""
    client = make_client(excluded_sectors={"FINANCIALS", "METALS", "TOBACCO"})
    holdings = _holdings({"GSEC_5Y": 31, "AA_CORP_2": 6, "AA_CORP_3": 6, "AAA_CORP_2": 5.5,
                          "AAA_CORP_3": 5.5, "STEELCO_EQ": 7, "PHARMACO_EQ": 7, "TECHSOFT_EQ": 7,
                          "AUTOMAKER_EQ": 1, "CONSUMERCO_EQ": 1, "OILGAS_EQ": 2,
                          "POWERGRID_EQ": 2, "GOLD_ETF": 5})
    pf, market = make_portfolio(140_000, holdings), toy_market()
    assert _keys(client, pf, market) == {"STEELCO_EQ"}
    after, orders, decision = _cure(client, pf, market)
    assert _keys(client, after, market) == set()
    assert decision.rejected == () and decision.repaired == ()
    assert any(o.side is Side.SELL and "CORP" in o.instrument_id for o in orders)
    assert not any("closest compliant" in o.reason for o in orders)  # the planner itself


@pytest.mark.parametrize("raw_cash", [1_000, 80_000])
def test_corrective_batches_never_spend_below_zero(raw_cash: int) -> None:
    client = make_client()
    holdings = _holdings({"LIQUID_FUND": 8, "GSEC_5Y": 20, "TECHSOFT_EQ": 40,
                          "PHARMACO_EQ": 20})
    pf, market = make_portfolio(raw_cash, holdings), toy_market()
    after, _, _ = _cure(client, pf, market)
    assert after.cash >= 0
