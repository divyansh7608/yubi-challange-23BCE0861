"""ComplianceMonitor: passive-breach detection, forced corrections through the gate, cure clock."""

from __future__ import annotations

from decimal import Decimal

from portfolio_sim.compliance import (
    AccountContext,
    ComplianceGate,
    ComplianceMonitor,
    Covariance,
    GateDecision,
    MarketContext,
    PassiveBreach,
)
from portfolio_sim.domain import Client, LiquidityNeed, Portfolio, RiskProfile, Side
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    DAY,
    apply_orders,
    base_portfolio,
    ccfg,
    make_client,
    make_portfolio,
    real_market,
    toy_market,
)

D = Decimal


def _keys(breaches: tuple[PassiveBreach, ...], rule: str | None = None) -> set[str]:
    return {b.key for b in breaches if rule is None or b.rule_id == rule}


def _cure(
    pf: Portfolio, client: Client, market: MarketContext, account: AccountContext | None = None
) -> tuple[tuple[PassiveBreach, ...], tuple[PassiveBreach, ...], GateDecision]:
    """Detect, build corrective orders, run them through review_forced, apply, detect again."""
    mon, gate = ComplianceMonitor(ccfg()), ComplianceGate(ccfg())
    before = mon.detect(pf, client, market, account)
    orders = mon.corrective_orders(pf, client, market, account)
    assert orders and all(o.forced and o.source == "monitor" for o in orders)
    d = gate.review_forced(orders, pf, client, market, account)
    after_pf = apply_orders(pf, [a.order for a in d.approved], market)
    return before, mon.detect(after_pf, client, market, account), d


def _measure(breaches: tuple[PassiveBreach, ...], rule: str, key: str) -> Decimal:
    return next((b.measure for b in breaches if b.rule_id == rule and b.key == key), D(0))


def test_compliant_portfolio_has_no_breaches_and_no_orders() -> None:
    mon = ComplianceMonitor(ccfg())
    assert mon.detect(base_portfolio(), make_client(), toy_market()) == ()
    assert mon.corrective_orders(base_portfolio(), make_client(), toy_market()) == []


def test_profile_change_makes_holdings_unsuitable_and_monitor_sells_them() -> None:
    conservative = make_client(RiskProfile.CONSERVATIVE)
    before, after, d = _cure(base_portfolio(), conservative, toy_market())
    unsuitable = _keys(before, "H2")
    assert {"BANKCO_EQ", "GOLD_ETF", "AA_CORP_1"} <= unsuitable and "GSEC_5Y" not in unsuitable
    assert _keys(after, "H2") == set()            # every unsuitable holding sold
    assert d.rejected == ()
    assert all(a.order.side is Side.SELL for a in d.approved
               if a.order.instrument_id in unsuitable)


def test_downgrade_from_credit_event_scenario_detected_from_its_day() -> None:
    client = make_client()
    holdings = {k: v for k, v in BASE_HOLDINGS.items() if k != "AA_CORP_3"} | {"AA_CORP_2": 600}
    pf = make_portfolio(80_000, holdings)
    mon = ComplianceMonitor(ccfg())
    day_before = real_market(199, scenario_name="credit_event")
    day_of = real_market(200, scenario_name="credit_event")
    assert "AA_CORP_2" not in _keys(mon.detect(pf, client, day_before), "H2")
    assert "AA_CORP_2" in _keys(mon.detect(pf, client, day_of), "H2")
    _, after, d = _cure(pf, client, day_of)
    assert "AA_CORP_2" not in _keys(after, "H2")
    assert any(a.order.instrument_id == "AA_CORP_2" and a.order.side is Side.SELL
               for a in d.approved)


def test_new_exclusion_holding_sold() -> None:
    holdings = {k: v for k, v in BASE_HOLDINGS.items() if k != "STEELCO_EQ"} | {"SMOKECO_EQ": 300}
    client = make_client(excluded_sectors={"TOBACCO"})
    before, after, _ = _cure(make_portfolio(80_000, holdings), client, toy_market())
    assert _keys(before, "H1") == {"SMOKECO_EQ"}
    assert _keys(after, "H1") == set()
    assert _keys(after) == set()  # proceeds reinvested in equity: no band breach left behind


def test_withdrawal_request_raises_cash_pro_rata() -> None:
    acct = AccountContext(pending_withdrawals=(LiquidityNeed(day=DAY + 3, amount=D(150_000)),))
    before, after, d = _cure(base_portfolio(), make_client(), toy_market(), acct)
    assert _keys(before, "H5") == {"cash"}
    assert _keys(after, "H5") == set()
    assert all(a.order.side is Side.SELL for a in d.approved)
    assert _keys(after, "B3") == set()  # pro-rata selling is neutral for earmarked class weights


def test_issuer_drift_cured() -> None:
    m = toy_market(prices={"BANKCO_EQ": D(160)})  # BANKCO 112k / 1.042M = 10.7% > 8%
    before, after, _ = _cure(base_portfolio(), make_client(), m)
    assert _keys(before, "B1") == {"BANKCO"}
    assert _keys(after, "B1") == set()


def test_cash_over_max_invested_into_underweight_classes() -> None:
    pf = make_portfolio(300_000, BASE_HOLDINGS)  # cash 300k / 1.22M = 24.6% > 15%
    before, after, _ = _cure(pf, make_client(), toy_market())
    assert "cash:max" in _keys(before, "B3")
    assert _measure(after, "B3", "cash:max") < _measure(before, "B3", "cash:max")
    assert "cash:max" not in _keys(after, "B3")


def test_class_under_min_bought_back() -> None:
    holdings = {**BASE_HOLDINGS, "GSEC_5Y": 1500}  # govt 15% < 20%; cash 23% > 15%
    before, after, _ = _cure(make_portfolio(230_000, holdings), make_client(), toy_market())
    assert "govt_bond:min" in _keys(before, "B3")
    assert "govt_bond:min" not in _keys(after, "B3")


def test_volatility_over_ceiling_reduced_without_breaking_bands() -> None:
    m0 = toy_market()
    cov = Covariance(ids=m0.covariance.ids, matrix=m0.covariance.matrix * 4.0, source="prior")
    m = MarketContext(state=m0.state, covariance=cov)
    before, after, d = _cure(base_portfolio(), make_client(), m)
    assert _keys(before, "B4") == {"portfolio"}
    # Fully curing needs equity below its 25% band minimum: under the shipped IPS precedence
    # policy the risk ceiling wins and the only band left breached is the permitted deviation
    # (policy off: see test_precedence.test_policy_off_keeps_the_class_minimum).
    assert _measure(after, "B4", "portfolio") < _measure(before, "B4", "portfolio")
    assert _keys(after, "B3") == {p.key for p in d.permitted_deviations} == {"equity:min"}


# --- cure clock ---------------------------------------------------------------------------


def _excluded_setup() -> tuple[Portfolio, Client]:
    holdings = {k: v for k, v in BASE_HOLDINGS.items() if k != "STEELCO_EQ"} | {"SMOKECO_EQ": 300}
    return make_portfolio(80_000, holdings), make_client(excluded_sectors={"TOBACCO"})


def test_tracker_cure_time_and_overdue_after_k() -> None:
    pf, client = _excluded_setup()
    mon = ComplianceMonitor(ccfg())
    for day in range(5, 10):
        mon.scan(pf, client, toy_market(day=day))
    assert [b.key for b in mon.overdue(8)] == []          # age 3 == K: not overdue yet
    assert [b.key for b in mon.overdue(9)] == ["SMOKECO_EQ"]
    mon.scan(base_portfolio(), client, toy_market(day=10))  # cured
    assert mon.open_breaches() == ()
    (rec,) = mon.cure_records
    assert (rec.rule_id, rec.key, rec.opened_day, rec.cured_day, rec.cure_days) == (
        "H1", "SMOKECO_EQ", 5, 10, 5)


def test_suspended_holding_blocks_and_pauses_the_clock() -> None:
    pf, client = _excluded_setup()
    mon = ComplianceMonitor(ccfg())
    suspended = {"SMOKECO_EQ": {"status": "suspended"}}
    for day in range(5, 10):
        found = mon.scan(pf, client, toy_market(day=day, overrides=suspended))
        assert all(b.blocked for b in found if b.key == "SMOKECO_EQ")
    assert mon.overdue(9) == ()
    (b,) = mon.open_breaches()
    assert b.blocked_days == 4 and b.age(9) == 0
    # the monitor never proposes trading the suspended instrument
    orders = mon.corrective_orders(pf, client, toy_market(day=9, overrides=suspended))
    assert all(o.instrument_id != "SMOKECO_EQ" for o in orders)


def test_breaches_of_other_clients_untouched_by_scan() -> None:
    pf, client = _excluded_setup()
    mon = ComplianceMonitor(ccfg())
    mon.scan(pf, client, toy_market())
    other = make_client(client_id="C2")
    mon.scan(base_portfolio("C2"), other, toy_market())
    assert [b.client_id for b in mon.open_breaches()] == ["C1"]


# --- B4 cure: cash sink and intra-class rotation ---------------------------------------------


def _long_bonds_volatile(factor: float = 3.0) -> MarketContext:
    """Prior covariance with the 10Y G-Sec / SDL rows scaled (long duration in a rates shock)."""
    import numpy as np

    m = toy_market()
    ids = m.covariance.ids
    d = np.array([factor if i in ("GSEC_10Y", "SDL_10Y") else 1.0 for i in ids])
    return MarketContext(state=m.state, covariance=Covariance(
        ids=ids, matrix=np.diag(d) @ m.covariance.matrix @ np.diag(d), source="prior"))


def test_conservative_b4_cure_uses_cash_and_rotates_to_short_bonds() -> None:
    m, client = _long_bonds_volatile(), make_client(RiskProfile.CONSERVATIVE)
    pf = make_portfolio(170_000, {"GSEC_10Y": 3500, "SDL_10Y": 3000, "AAA_CORP_1": 900,
                                  "AAA_CORP_2": 900})  # govt 65%, corp 18%, cash 17%
    before, after, d = _cure(pf, client, m)
    assert _keys(before) == {"portfolio"}
    assert _keys(after) == set()                        # cured, no band breach created
    assert d.rejected == () and d.permitted_deviations == ()
    sides = {a.order.instrument_id: a.order.side for a in d.approved}
    assert sides["GSEC_10Y"] is Side.SELL and sides["GSEC_2Y"] is Side.BUY
    assert any("rotate govt_bond" in a.order.reason for a in d.approved)
    bought = sum(a.order.quantity for a in d.approved if a.order.side is Side.BUY)
    sold = sum(a.order.quantity for a in d.approved if a.order.side is Side.SELL)
    assert sold > bought  # part of the proceeds kept as cash (the lowest-volatility sink)


def test_b4_source_class_is_ranked_by_the_holdings_not_the_whole_universe() -> None:
    """A very volatile instrument the client neither holds nor may buy (BBB_CORP_3 after a
    default, say) must not make its class the B4 source: the cure sells what is volatile in the
    portfolio (equity here), never the client's low-volatility corporate bonds."""
    import numpy as np

    m = toy_market()
    ids = m.covariance.ids
    d = np.array([10.0 if i == "BBB_CORP_3" else 2.0 for i in ids])
    hot = MarketContext(state=m.state, covariance=Covariance(
        ids=ids, matrix=np.diag(d) @ m.covariance.matrix @ np.diag(d), source="prior"))
    before, after, dec = _cure(base_portfolio(), make_client(), hot)
    assert _keys(before, "B4") == {"portfolio"}
    assert _measure(after, "B4", "portfolio") < _measure(before, "B4", "portfolio")
    sold = {a.order.instrument_id for a in dec.approved if a.order.side is Side.SELL}
    assert "BANKCO_EQ" in sold
    assert not any("shift out of corp_bond" in a.order.reason for a in dec.approved)
