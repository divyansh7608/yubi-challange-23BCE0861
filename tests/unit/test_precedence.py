"""IPS precedence policy (``risk_ceiling_overrides_class_min``): the B4 risk ceiling overrides a
B3 class minimum, only for the monitor's forced cures, recorded as a permitted deviation."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from portfolio_sim.compliance import (
    ComplianceConfig,
    ComplianceGate,
    ComplianceMonitor,
    Covariance,
    GateDecision,
    MarketContext,
    PermittedDeviation,
    default_rules,
)
from portfolio_sim.domain import Client, Order, Portfolio
from tests.oracle.rules import Cov, Situation, batch_violations
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    DAY,
    apply_orders,
    base_portfolio,
    ccfg,
    evaluator,
    make_client,
    make_portfolio,
    order,
    rule_ids,
    toy_market,
)

D = Decimal


def hot_market(scale: float = 4.0, day: int = DAY) -> MarketContext:
    """Toy market with the prior covariance scaled up: the base portfolio is over its B4 ceiling."""
    m = toy_market(day=day)
    return MarketContext(state=m.state, covariance=Covariance(
        ids=m.covariance.ids, matrix=m.covariance.matrix * scale, source="prior"))


def policy(on: bool) -> ComplianceConfig:
    return ccfg().model_copy(update={"risk_ceiling_overrides_class_min": on})


def equity_to_bonds(forced: bool) -> list[Order]:
    """Equity 37% -> 24% (below its 25% minimum) into govt / AAA bonds; cash unchanged."""
    kw = {"forced": forced, "source": "monitor" if forced else "agent"}
    return [order("BANKCO_EQ", "sell", 700, **kw), order("TECHSOFT_EQ", "sell", 600, **kw),
            order("GSEC_5Y", "buy", 900, **kw), order("AAA_CORP_1", "buy", 400, **kw)]


def b3_keys(pf: Portfolio, market: MarketContext, cfg: ComplianceConfig) -> set[str]:
    return {b.key for b in ComplianceMonitor(cfg).detect(pf, make_client(), market)
            if b.rule_id == "B3"}


def b4_open(pf: Portfolio, market: MarketContext) -> bool:
    return any(b.rule_id == "B4" for b in ComplianceMonitor(ccfg()).detect(pf, make_client(),
                                                                          market))


def test_shipped_config_enables_the_policy() -> None:
    assert ccfg().risk_ceiling_overrides_class_min is True


def test_forced_b4_cure_may_go_below_class_min() -> None:
    m, client, pf = hot_market(), make_client(), base_portfolio()
    mon, gate = ComplianceMonitor(ccfg()), ComplianceGate(ccfg())
    assert b4_open(pf, m)
    d = gate.review_forced(mon.corrective_orders(pf, client, m), pf, client, m)
    after = apply_orders(pf, [a.order for a in d.approved], m)
    assert not b4_open(after, m)                       # B4 fully cured
    assert b3_keys(after, m, ccfg()) == {"equity:min"}  # ... by going below the equity minimum
    (dev,) = d.permitted_deviations
    assert (dev.rule_id, dev.key, dev.overridden_by, dev.day) == ("B3", "equity:min", "B4", DAY)
    assert dev.measure_before == 0 < dev.measure_after
    assert "risk ceiling (B4) overrides class minimum" in dev.reason


def test_policy_off_keeps_the_class_minimum() -> None:
    m, client, pf = hot_market(), make_client(), base_portfolio()
    cfg = policy(False)
    mon, gate = ComplianceMonitor(cfg), ComplianceGate(cfg)
    d = gate.review_forced(mon.corrective_orders(pf, client, m), pf, client, m)
    after = apply_orders(pf, [a.order for a in d.approved], m)
    assert d.permitted_deviations == ()
    assert b3_keys(after, m, cfg) == set()             # no band breach created ...
    assert b4_open(after, m)                            # ... so B4 can only be reduced


def test_agent_review_can_never_go_below_class_min() -> None:
    m, client, pf = hot_market(), make_client(), base_portfolio()
    agent = ComplianceGate(ccfg()).review(equity_to_bonds(forced=False), pf, client, m)
    assert agent.permitted_deviations == ()
    assert "B3" in rule_ids(v for r in (*agent.repaired, *agent.rejected) for v in r.violations)
    assert "equity:min" not in b3_keys(apply_orders(pf, [a.order for a in agent.approved], m), m,
                                       ccfg())
    # the very same trades as a forced cure are approved in full, with the deviation recorded
    forced = ComplianceGate(ccfg()).review_forced(equity_to_bonds(forced=True), pf, client, m)
    assert len(forced.approved) == 4 and not forced.repaired and not forced.rejected
    assert [p.key for p in forced.permitted_deviations] == ["equity:min"]


def test_forced_batch_below_class_min_without_b4_breach_is_refused() -> None:
    m, client, pf = toy_market(), make_client(), base_portfolio()  # calm: B4 measure 0
    assert not b4_open(pf, m)
    d = ComplianceGate(ccfg()).review_forced(equity_to_bonds(forced=True), pf, client, m)
    assert d.permitted_deviations == ()
    assert "B3" in rule_ids(v for r in (*d.repaired, *d.rejected) for v in r.violations)
    assert "equity:min" not in b3_keys(apply_orders(pf, [a.order for a in d.approved], m), m,
                                       ccfg())


def test_forced_batch_below_class_min_that_does_not_reduce_b4_is_refused() -> None:
    m, client, pf = hot_market(), make_client(), base_portfolio()
    # govt 30% -> 19% (below its 20% minimum) into equity: B4 gets worse, not better
    orders = [order("GSEC_5Y", "sell", 1100, forced=True, source="monitor"),
              order("INSURECO_EQ", "buy", 700, forced=True, source="monitor")]
    ev = evaluator(default_rules(), pf, client, m, forced=True)
    violations, permitted = ev.assess(orders)
    assert rule_ids(violations) == {"B3", "B4"} and permitted == []
    d = ComplianceGate(ccfg()).review_forced(orders, pf, client, m)
    assert d.permitted_deviations == ()
    assert "govt_bond:min" not in b3_keys(apply_orders(pf, [a.order for a in d.approved], m), m,
                                          ccfg())


def test_class_max_is_never_permitted() -> None:
    m, client, pf = hot_market(), make_client(), base_portfolio()
    # equity sold into cash: cash 8% -> 21% breaks cash:max (15%) although B4 falls
    orders = [order("BANKCO_EQ", "sell", 700, forced=True, source="monitor"),
              order("TECHSOFT_EQ", "sell", 600, forced=True, source="monitor")]
    violations, permitted = evaluator(default_rules(), pf, client, m, forced=True).assess(orders)
    assert permitted == [] and "cash:max" in {v.key for v in violations}


def _deviation(key: str = "equity:min", day: int = DAY) -> PermittedDeviation:
    return PermittedDeviation(client_id="C1", rule_id="B3", key=key, day=day,
                              measure_before=D(0), measure_after=D("0.01"), reason="test")


def test_deviation_is_tracked_not_a_passive_breach_and_closes_back_in_band() -> None:
    m, client, pf = hot_market(), make_client(), base_portfolio()
    mon, gate = ComplianceMonitor(ccfg()), ComplianceGate(ccfg())
    d: GateDecision = gate.review_forced(mon.corrective_orders(pf, client, m), pf, client, m)
    mon.record_deviations(d.permitted_deviations)
    after = apply_orders(pf, [a.order for a in d.approved], m)
    found = mon.scan(after, client, hot_market(day=DAY + 1))
    assert {(b.rule_id, b.key) for b in found} == {("B3", "equity:min")}  # still detected ...
    assert mon.open_breaches() == ()                                     # ... but not passive
    (open_dev,) = mon.open_deviations()
    assert (open_dev.key, open_dev.opened_day, open_dev.closed_day) == ("equity:min", DAY, None)
    mon.scan(after, client, hot_market(day=DAY + 2))                     # still below the min
    assert len(mon.open_deviations()) == 1
    mon.scan(base_portfolio(), client, toy_market(day=DAY + 3))         # class back in band
    assert mon.open_deviations() == () and mon.open_breaches() == ()
    (closed,) = mon.deviation_records
    assert (closed.opened_day, closed.closed_day, closed.days_open(99)) == (DAY, DAY + 3, 3)
    assert mon.cure_records == ()


def test_open_passive_breach_is_taken_over_by_a_deviation() -> None:
    # equity 24% < 25%, proceeds in govt (39%) and AAA (24% corp): only equity:min breached
    low_equity = make_portfolio(80_000, {**BASE_HOLDINGS, "BANKCO_EQ": 0, "TECHSOFT_EQ": 100,
                                         "GSEC_5Y": 3900, "AAA_CORP_1": 400})
    mon = ComplianceMonitor(ccfg())
    mon.scan(low_equity, make_client(), toy_market(day=DAY))
    assert [(b.rule_id, b.key) for b in mon.open_breaches()] == [("B3", "equity:min")]
    mon.record_deviations([_deviation(day=DAY + 2)])
    mon.record_deviations([_deviation(day=DAY + 3)])  # already open: the first day stands
    assert mon.open_breaches() == ()
    (rec,) = mon.cure_records
    assert (rec.resolution, rec.opened_day, rec.cured_day) == ("permitted_deviation", DAY,
                                                               DAY + 2)
    (dev,) = mon.open_deviations()
    assert (dev.opened_day, dev.superseded_breach_opened_day) == (DAY + 2, DAY)


@pytest.mark.parametrize("scale", [4.0, 9.0, 25.0])
def test_forced_cure_with_policy_never_worsens_b4_or_creates_other_breaches(scale: float) -> None:
    m, client, pf = hot_market(scale), make_client(), base_portfolio()
    mon, gate = ComplianceMonitor(ccfg()), ComplianceGate(ccfg())
    before = {(b.rule_id, b.key): b.measure for b in mon.detect(pf, client, m)}
    d = gate.review_forced(mon.corrective_orders(pf, client, m), pf, client, m)
    after_pf = apply_orders(pf, [a.order for a in d.approved], m)
    after = {(b.rule_id, b.key): b.measure for b in mon.detect(after_pf, client, m)}
    assert after.get(("B4", "portfolio"), D(0)) < before[("B4", "portfolio")]
    allowed = {("B3", p.key) for p in d.permitted_deviations}
    assert set(after) - set(before) <= allowed | {("B4", "portfolio")}


@settings(max_examples=40, deadline=None)
@given(scale=st.floats(1.0, 30.0), sold=st.integers(1, 1400))
def test_permission_requires_b4_breach_and_strict_b4_reduction(scale: float, sold: int) -> None:
    """Whatever the batch, a permitted deviation implies: forced review, account in B4 breach,
    only B3 class-min worsenings, and B4 strictly reduced."""
    m, client, pf = hot_market(scale), make_client(), base_portfolio()
    n_bank = min(sold, 700)
    orders = [order("BANKCO_EQ", "sell", n_bank, forced=True, source="monitor")]
    if sold > n_bank:
        orders.append(order("TECHSOFT_EQ", "sell", sold - n_bank, forced=True, source="monitor"))
    orders.append(order("GSEC_5Y", "buy", sold, forced=True, source="monitor"))
    ev = evaluator(default_rules(), pf, client, m, forced=True)
    violations, permitted = ev.assess(orders)
    if permitted:
        assert violations == []
        assert all(v.rule_id == "B3" and v.key.endswith(":min") for v in permitted)
        b4 = next(r for r in default_rules() if r.rule_id == "B4")
        mb = b4.measures(ev.before, client, ev.ctx)["portfolio"]  # type: ignore[attr-defined]
        ma = b4.measures(ev.project(orders), client, ev.ctx)["portfolio"]  # type: ignore[attr-defined]
        assert mb > 0 and ma < mb
    agent = evaluator(default_rules(), pf, client, m, forced=False)
    assert agent.assess([o.model_copy(update={"forced": False, "source": "agent"})
                         for o in orders])[1] == []


# --- the same precedence for hard-rule cures (``hard_cure_overrides_class_min``) ---------------

BANNED = {"BANKCO_EQ", "TECHSOFT_EQ"}  # selling both takes equity 37% -> 24% (minimum 25%)


def _hard_review(client: Client, forced: bool = True, cfg: ComplianceConfig | None = None,
                 market: MarketContext | None = None) -> GateDecision:
    gate = ComplianceGate(cfg or ccfg())
    review = gate.review_forced if forced else gate.review
    return review(equity_to_bonds(forced), base_portfolio(), client, market or toy_market())


def _oracle_says(client: Client, orders: list[Order], market: MarketContext) -> tuple[list, list]:
    """The independent oracle's verdict on the same batch."""
    st_ = Situation(
        cfg=ccfg(), client=client, day=DAY, assets=market.state.assets, close=market.state.close,
        cov=Cov(ids=market.covariance.ids, matrix=market.covariance.matrix),
        qty=dict(BASE_HOLDINGS), cash=D(80_000))
    permitted: list[str] = []
    return batch_violations(st_, orders, {}, True, permitted), permitted


def test_forced_h1_cure_may_take_its_own_class_below_minimum() -> None:
    client = make_client(excluded_instruments=BANNED)
    d = _hard_review(client)
    assert d.rejected == () and d.repaired == ()
    (dev,) = d.permitted_deviations
    assert (dev.key, dev.overridden_by) == ("equity:min", "H1")
    assert _oracle_says(client, equity_to_bonds(True), toy_market()) == ([], ["B3 equity:min"])


def test_forced_h2_cure_may_take_its_own_class_below_minimum() -> None:
    market = toy_market(overrides={i: {"risk_score": 5} for i in BANNED})
    d = _hard_review(make_client(), market=market)
    assert [(p.key, p.overridden_by) for p in d.permitted_deviations] == [("equity:min", "H2")]


@pytest.mark.parametrize("case", ["agent review", "policy off", "banned holding elsewhere",
                                  "nothing banned"])
def test_h1_precedence_is_narrow(case: str) -> None:
    excluded = {"banned holding elsewhere": {"GOLD_ETF"}, "nothing banned": set()}.get(
        case, BANNED)
    client = make_client(excluded_instruments=excluded)
    cfg = (ccfg().model_copy(update={"hard_cure_overrides_class_min": False})
           if case == "policy off" else None)
    d = _hard_review(client, forced=case != "agent review", cfg=cfg)
    assert d.permitted_deviations == ()
    after = apply_orders(base_portfolio(), [a.order for a in d.approved], toy_market())
    assert "equity:min" not in b3_keys(after, toy_market(), ccfg())  # the gate held the minimum
    if case in ("banned holding elsewhere", "nothing banned"):
        problems, permitted = _oracle_says(client, equity_to_bonds(True), toy_market())
        assert problems == ["worsened B3 equity:min"] and permitted == []


# --- evidence for market-move overruns ----------------------------------------------------------


def test_only_a_complete_cure_attempt_is_counted_and_a_cancelled_fill_revokes_it() -> None:
    client = make_client(excluded_instruments={"STEELCO_EQ"})
    m, pf = toy_market(), base_portfolio()
    mon, gate = ComplianceMonitor(ccfg()), ComplianceGate(ccfg())
    mon.scan(pf, client, m)
    decision = gate.review_forced(mon.corrective_orders(pf, client, m), pf, client, m)
    mon.record_decision(decision.model_copy(update={"approved": decision.approved[:-1]}))
    assert mon.open_breaches()[0].full_cure_days == 0  # not the whole planned batch
    mon.record_decision(decision)
    mon.record_decision(decision)  # counted once per day
    assert mon.open_breaches()[0].full_cure_days == 1
    mon.record_cancelled_fill(client.client_id, DAY)
    assert mon.open_breaches()[0].full_cure_days == 0
