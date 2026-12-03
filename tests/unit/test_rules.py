"""Every rule H1-H7, B1-B5: a passing and a failing case, as-of-day state, already-in-breach.

All tests use ``toy_market`` (every price 100) and the compliant moderate ``base_portfolio``
(value 1,000,000: cash 8%, govt 30%, corp 20%, equity 37%, gold 5%).
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_sim.compliance import (
    RULE_REGISTRY,
    AccountContext,
    Covariance,
    RuleKind,
    default_rules,
    state_of,
)
from portfolio_sim.compliance.rules import (
    B1IssuerLimit,
    B2SectorLimit,
    B3AssetClassBands,
    B4Volatility,
    B5Turnover,
    H1ExistsNotExcluded,
    H2Suitability,
    H3NoShort,
    H4NoLeverage,
    H5CashReserve,
    H6Tradable,
    H7Liquidity,
    Rule,
)
from portfolio_sim.domain import Client, LiquidityNeed, Order, Portfolio, RiskProfile
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    DAY,
    base_portfolio,
    evaluator,
    make_client,
    make_portfolio,
    order,
    toy_market,
)
from tests.unit.market_factories import universe

D = Decimal


def _v(rule: Rule, orders: list[Order], before: Portfolio | None = None, **kw: object) -> list:
    client = kw.pop("client", None) or make_client()
    market = kw.pop("market", None) or toy_market()
    ev = evaluator([rule], before or base_portfolio(), client, market, **kw)  # type: ignore[arg-type]
    return ev.violations(orders)


def test_base_portfolio_is_compliant() -> None:
    ev = evaluator(default_rules(), base_portfolio(), make_client(), toy_market())
    assert ev.violations([]) == []
    assert ev.project([]).valuation.total == D(1_000_000)


def test_registry_lists_every_rule_once_in_order() -> None:
    ids = list(RULE_REGISTRY)
    assert ids == ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "B1", "B2", "B3", "B4", "B5"]
    assert [r.rule_id for r in default_rules()] == ids
    assert {r.kind for r in default_rules() if r.rule_id.startswith("H")} == {RuleKind.HARD}
    assert {r.kind for r in default_rules() if r.rule_id.startswith("B")} == {RuleKind.BAND}


# --- H1 -----------------------------------------------------------------------------------


def test_h1_excluded_sector_and_instrument() -> None:
    c = make_client(excluded_sectors={"TOBACCO"}, excluded_instruments={"OILGAS_EQ"})
    assert _v(H1ExistsNotExcluded(), [order("BANKCO_EQ", "buy", 10)], client=c) == []
    bad = _v(H1ExistsNotExcluded(), [order("SMOKECO_EQ", "buy", 10)], client=c)
    assert len(bad) == 1 and bad[0].rule_id == "H1" and "excluded" in bad[0].reason
    assert _v(H1ExistsNotExcluded(), [order("OILGAS_EQ", "buy", 1)], client=c)


def test_h1_selling_an_excluded_holding_is_the_cure() -> None:
    c = make_client(excluded_sectors={"TOBACCO"})
    pf = make_portfolio(0, {"SMOKECO_EQ": 50})
    assert _v(H1ExistsNotExcluded(), [order("SMOKECO_EQ", "sell", 50)], pf, client=c) == []
    m = toy_market()
    ev = evaluator([H1ExistsNotExcluded()], pf, c, m)
    passive = H1ExistsNotExcluded().passive(ev.before, c, ev.ctx)
    assert [v.key for v in passive] == ["SMOKECO_EQ"]


# --- H2 -----------------------------------------------------------------------------------


def test_h2_risk_ceiling() -> None:
    assert _v(H2Suitability(), [order("BANKCO_EQ", "buy", 10)]) == []  # risk 3 <= 3
    bad = _v(H2Suitability(), [order("CLOUDNINE_EQ", "buy", 10)])  # risk 5 > 3
    assert rule_set(bad) == {"H2"}


def test_h2_uses_as_of_day_risk_score_not_static_config() -> None:
    assert universe().assets["AAA_CORP_1"].risk_score == 2  # static config
    downgraded = toy_market(overrides={"AAA_CORP_1": {"risk_score": 4, "rating": "BBB"}})
    assert _v(H2Suitability(), [order("AAA_CORP_1", "buy", 10)]) == []
    bad = _v(H2Suitability(), [order("AAA_CORP_1", "buy", 10)], market=downgraded)
    assert "risk_score 4" in bad[0].reason
    # selling the now-unsuitable holding is allowed; holding it is a passive breach
    pf = make_portfolio(0, {"AAA_CORP_1": 10})
    assert _v(H2Suitability(), [order("AAA_CORP_1", "sell", 10)], pf, market=downgraded) == []
    ev = evaluator([H2Suitability()], pf, make_client(), downgraded)
    assert H2Suitability().passive(ev.before, make_client(), ev.ctx)


def test_h2_profile_change_makes_holdings_unsuitable() -> None:
    conservative = make_client(RiskProfile.CONSERVATIVE)
    ev = evaluator([H2Suitability()], base_portfolio(), conservative, toy_market())
    keys = {v.key for v in H2Suitability().passive(ev.before, conservative, ev.ctx)}
    assert "BANKCO_EQ" in keys and "GOLD_ETF" in keys and "GSEC_5Y" not in keys


# --- H3 / H4 ------------------------------------------------------------------------------


def test_h3_no_short() -> None:
    held = BASE_HOLDINGS["GSEC_5Y"]
    assert _v(H3NoShort(), [order("GSEC_5Y", "sell", held)]) == []
    assert rule_set(_v(H3NoShort(), [order("GSEC_5Y", "sell", held + 1)])) == {"H3"}


def test_h4_no_leverage_includes_buffer_and_costs() -> None:
    # 80,000 cash; a buy costs 102 per unit + 15 bps
    assert _v(H4NoLeverage(), [order("BANKCO_EQ", "buy", 780)]) == []
    assert rule_set(_v(H4NoLeverage(), [order("BANKCO_EQ", "buy", 785)])) == {"H4"}
    # 784 units at the plain close (78,400) would fit, but not with buffer and costs
    assert _v(H4NoLeverage(), [order("BANKCO_EQ", "buy", 784)])


# --- H5 -----------------------------------------------------------------------------------


def _reserve_client(amount: int, due: int = DAY + 3) -> Client:
    return make_client(liquidity_needs=[LiquidityNeed(day=due, amount=D(amount))])


def test_h5_reserve_for_upcoming_withdrawal() -> None:
    c = _reserve_client(50_000)
    assert _v(H5CashReserve(), [order("BANKCO_EQ", "buy", 200)], client=c) == []
    assert rule_set(_v(H5CashReserve(), [order("BANKCO_EQ", "buy", 400)], client=c)) == {"H5"}


def test_h5_need_outside_horizon_ignored() -> None:
    c = _reserve_client(50_000, due=DAY + 11)  # horizon is [5, 15]
    assert _v(H5CashReserve(), [order("BANKCO_EQ", "buy", 400)], client=c) == []


def test_h5_already_short_may_raise_but_not_reduce_cash() -> None:
    c = _reserve_client(100_000)  # cash 80k < 100k: passive breach
    assert _v(H5CashReserve(), [order("GSEC_5Y", "sell", 100)], client=c) == []
    assert _v(H5CashReserve(), [order("BANKCO_EQ", "buy", 1)], client=c)


def test_h5_counts_pending_withdrawal_requests() -> None:
    acct = AccountContext(pending_withdrawals=(LiquidityNeed(day=DAY + 7, amount=D(50_000)),))
    assert _v(H5CashReserve(), [order("BANKCO_EQ", "buy", 400)], account=acct)
    late = AccountContext(pending_withdrawals=(LiquidityNeed(day=DAY + 30, amount=D(50_000)),))
    assert _v(H5CashReserve(), [order("BANKCO_EQ", "buy", 400)], account=late) == []


# --- H6 -----------------------------------------------------------------------------------


def test_h6_suspended_blocks_both_sides() -> None:
    m = toy_market(overrides={"AA_CORP_1": {"status": "suspended"}})
    assert rule_set(_v(H6Tradable(), [order("AA_CORP_1", "buy", 1)], market=m)) == {"H6"}
    assert rule_set(_v(H6Tradable(), [order("AA_CORP_1", "sell", 1)], market=m)) == {"H6"}
    assert _v(H6Tradable(), [order("AA_CORP_1", "buy", 1)]) == []


def test_h6_defaulted_can_be_sold_not_bought() -> None:
    m = toy_market(overrides={"AA_CORP_1": {"status": "defaulted", "rating": "D"}})
    assert _v(H6Tradable(), [order("AA_CORP_1", "buy", 1)], market=m)
    assert _v(H6Tradable(), [order("AA_CORP_1", "sell", 100)], market=m) == []


# --- H7 -----------------------------------------------------------------------------------


def test_h7_adv_cap_and_firm_wide_usage() -> None:
    # AAA_CORP_1: ADV 50,000 -> cap 5,000 units per day firm-wide
    pf = make_portfolio(10_000_000)
    assert _v(H7Liquidity(), [order("AAA_CORP_1", "buy", 5000)], pf) == []
    assert rule_set(_v(H7Liquidity(), [order("AAA_CORP_1", "buy", 5001)], pf)) == {"H7"}
    used = {"AAA_CORP_1": 4000}
    assert _v(H7Liquidity(), [order("AAA_CORP_1", "buy", 1000)], pf, adv_used=used) == []
    assert _v(H7Liquidity(), [order("AAA_CORP_1", "buy", 1001)], pf, adv_used=used)


# --- B1 / B2 ------------------------------------------------------------------------------


def test_b1_issuer_limit() -> None:
    # BANKCO 7%, limit 8%
    assert _v(B1IssuerLimit(), [order("BANKCO_EQ", "buy", 100)]) == []
    bad = _v(B1IssuerLimit(), [order("BANKCO_EQ", "buy", 200)])
    assert rule_set(bad) == {"B1"} and bad[0].key == "BANKCO" and "creates" in bad[0].reason


def test_b1_issuer_spans_bond_and_equity() -> None:
    # AAA_CORP_1 is a BANKCO bond: 2% bond + 7% equity = 9% > 8%
    assert _v(B1IssuerLimit(), [order("AAA_CORP_1", "buy", 200)])


def test_b1_already_in_breach_unchanged_or_reduced_passes_increase_fails() -> None:
    pf = make_portfolio(30_000, {**BASE_HOLDINGS, "BANKCO_EQ": 1200})  # BANKCO 12% > 8%
    assert _v(B1IssuerLimit(), [order("TECHSOFT_EQ", "buy", 10)], pf) == []    # unchanged
    assert _v(B1IssuerLimit(), [order("BANKCO_EQ", "sell", 100)], pf) == []    # reduced
    assert _v(B1IssuerLimit(), [order("BANKCO_EQ", "sell", 1)], pf) == []      # reduced a bit
    bad = _v(B1IssuerLimit(), [order("BANKCO_EQ", "buy", 1)], pf)              # increased
    assert bad and "worsens" in bad[0].reason


def test_b1_b2_exempt_sovereign() -> None:
    pf = make_portfolio(500_000, {"GSEC_5Y": 5000})
    assert _v(B1IssuerLimit(), [order("GSEC_5Y", "buy", 4000)], pf) == []
    assert _v(B2SectorLimit(), [order("GSEC_5Y", "buy", 4000)], pf) == []


def test_b2_sector_limit() -> None:
    # ENERGY = AAA_CORP_2 7% + OILGAS_EQ 7%; limit 25%
    assert _v(B2SectorLimit(), [order("POWERGRID_EQ", "buy", 1000)]) == []   # 24%
    bad = _v(B2SectorLimit(), [order("POWERGRID_EQ", "buy", 1200)])          # 26%
    assert rule_set(bad) == {"B2"} and bad[0].key == "ENERGY"


# --- B3 -----------------------------------------------------------------------------------


def test_b3_class_max() -> None:
    swap = lambda n: [order("GSEC_5Y", "sell", n), order("INSURECO_EQ", "buy", n)]
    assert _v(B3AssetClassBands(), swap(800)) == []                     # equity 45%
    bad = _v(B3AssetClassBands(), swap(900))                            # equity 46%
    assert {v.key for v in bad} == {"equity:max"}


def test_b3_class_min_including_cash() -> None:
    bad = _v(B3AssetClassBands(), [order("GSEC_5Y", "buy", 500)])       # cash 3% < 4%
    assert {v.key for v in bad} == {"cash:min"}
    bad = _v(B3AssetClassBands(), [order("GSEC_5Y", "sell", 1100)])     # govt 19% < 20%
    assert "govt_bond:min" in {v.key for v in bad}


def test_b3_reserve_is_earmarked_not_a_cash_band_breach() -> None:
    # cash 180k incl. 100k reserved for a withdrawal: 80k / 900k = 8.9%, inside [4%, 15%]
    holdings = {**BASE_HOLDINGS, "GSEC_5Y": 2000}
    pf = make_portfolio(180_000, holdings)
    c = _reserve_client(100_000)
    ev = evaluator([B3AssetClassBands()], pf, c, toy_market())
    m = B3AssetClassBands().measures(ev.before, c, ev.ctx)
    assert m["cash:max"] == 0
    # without the reserve the same 18% cash would breach the 15% max
    ev2 = evaluator([B3AssetClassBands()], pf, make_client(), toy_market())
    assert B3AssetClassBands().measures(ev2.before, make_client(), ev2.ctx)["cash:max"] > 0


# --- B4 -----------------------------------------------------------------------------------


def _scaled_market(factor: float) -> object:
    m = toy_market()
    cov = Covariance(ids=m.covariance.ids, matrix=m.covariance.matrix * factor, source="prior")
    return type(m)(state=m.state, covariance=cov)


def test_b4_volatility_ceiling() -> None:
    # base vol under the prior is below the 10% ceiling
    assert _v(B4Volatility(), [order("BANKCO_EQ", "sell", 100)]) == []
    shift = [order("GSEC_5Y", "sell", 3000), order("CLOUDNINE_EQ", "buy", 3000)]
    assert rule_set(_v(B4Volatility(), shift)) == {"B4"}


def test_b4_already_in_breach_derisking_allowed_risking_blocked() -> None:
    m = _scaled_market(4.0)  # doubles every vol -> base portfolio is over the ceiling
    ev = evaluator([B4Volatility()], base_portfolio(), make_client(), m)  # type: ignore[arg-type]
    assert B4Volatility().measures(ev.before, make_client(), ev.ctx)["portfolio"] > 0
    derisk = [order("BANKCO_EQ", "sell", 300), order("GSEC_5Y", "buy", 300)]
    assert _v(B4Volatility(), derisk, market=m) == []
    risk_on = [order("GSEC_5Y", "sell", 300), order("BANKCO_EQ", "buy", 300)]
    assert rule_set(_v(B4Volatility(), risk_on, market=m)) == {"B4"}


# --- B5 -----------------------------------------------------------------------------------


def test_b5_investing_new_cash_is_not_turnover() -> None:
    pf = make_portfolio(1_000_000)
    assert _v(B5Turnover(), [order("GSEC_5Y", "buy", 3000), order("BANKCO_EQ", "buy", 700)],
              pf) == []


def test_b5_churn_cap() -> None:
    swap = lambda n: [order("GSEC_5Y", "sell", n), order("INSURECO_EQ", "buy", n)]
    assert _v(B5Turnover(), swap(2000)) == []                        # 20% == cap
    bad = _v(B5Turnover(), swap(2100))                               # 21% > 20%
    assert rule_set(bad) == {"B5"}


def test_b5_month_to_date_counts_and_forced_is_exempt() -> None:
    acct = AccountContext(month_buy_notional=D(150_000), month_sell_notional=D(150_000))
    swap = [order("BANKCO_EQ", "sell", 700), order("INSURECO_EQ", "buy", 700)]  # +7%
    assert _v(B5Turnover(), swap, account=acct)
    assert _v(B5Turnover(), swap, account=acct, forced=True) == []


def test_b5_already_over_cap_pure_buys_allowed_more_churn_blocked() -> None:
    acct = AccountContext(month_buy_notional=D(250_000), month_sell_notional=D(250_000))
    assert _v(B5Turnover(), [order("INSURECO_EQ", "buy", 100)], account=acct) == []
    assert _v(B5Turnover(), [order("INSURECO_EQ", "buy", 100), order("GSEC_5Y", "sell", 100)],
              account=acct)


@pytest.mark.parametrize("rule", default_rules(), ids=lambda r: r.rule_id)
def test_empty_batch_never_violates(rule: Rule) -> None:
    ev = evaluator([rule], base_portfolio(), make_client(), toy_market())
    assert ev.violations([]) == []
    assert state_of(base_portfolio(), toy_market().state).quantity("GSEC_5Y") == 3000


def rule_set(violations: list) -> set[str]:
    """Rule ids present."""
    return {v.rule_id for v in violations}
