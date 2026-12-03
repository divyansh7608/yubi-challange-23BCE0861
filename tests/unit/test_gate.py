"""ComplianceGate: batch projection, repair, structural checks, anti-spoofing, registry, audit."""

from __future__ import annotations

import random
from collections.abc import Callable
from decimal import Decimal

import pytest

from portfolio_sim.compliance import (
    AccountContext,
    ComplianceGate,
    GateDecision,
    MarketContext,
    RuleKind,
    default_rules,
)
from portfolio_sim.domain import ApprovedOrder, Client, Order, Portfolio
from tests.unit.compliance_factories import (
    BASE_HOLDINGS,
    DAY,
    base_portfolio,
    ccfg,
    make_client,
    make_portfolio,
    order,
    rule_ids,
    toy_market,
)

D = Decimal
HARD_ONLY = tuple(r for r in default_rules() if r.kind is RuleKind.HARD)
"""For tests that isolate one mechanism from the (legitimately interfering) band rules."""


def _review(orders: list[Order], before: Portfolio | None = None, client: Client | None = None,
            market: MarketContext | None = None, account: AccountContext | None = None,
            gate: ComplianceGate | None = None, forced: bool = False) -> GateDecision:
    gate = gate or ComplianceGate(ccfg())
    fn = gate.review_forced if forced else gate.review
    return fn(orders, before or base_portfolio(), client or make_client(), market or toy_market(),
              account)


def _approved(d: GateDecision) -> dict[str, int]:
    return {a.order.instrument_id: a.order.quantity for a in d.approved}


def _rejected_rules(d: GateDecision) -> dict[str, set[str]]:
    return {r.order.order_id: rule_ids(r.violations) for r in d.rejected}


# --- batch-level projection ---------------------------------------------------------------


def test_compliant_batch_approved_unchanged() -> None:
    d = _review([order("BANKCO_EQ", "sell", 100), order("INSURECO_EQ", "buy", 100)])
    assert _approved(d) == {"BANKCO_EQ": 100, "INSURECO_EQ": 100}
    assert d.repaired == () and d.rejected == ()


def test_individually_ok_but_together_exceed_cash_h4() -> None:
    pf = make_portfolio(100_000)
    hard = lambda: ComplianceGate(ccfg(), HARD_ONLY)
    a, b = order("GSEC_5Y", "buy", 600), order("GSEC_2Y", "buy", 600)
    for single in (a, b):  # each alone is fine
        d1 = _review([single], pf, gate=hard())
        assert not d1.rejected and not d1.repaired
    d = _review([a, b], pf, gate=hard())
    assert _approved(d)["GSEC_2Y"] == 600          # canonical order: GSEC_2Y first
    assert _approved(d)["GSEC_5Y"] < 600           # scaled down for cash
    assert "H4" in rule_ids(d.repaired[0].violations)


def test_individually_ok_but_together_breach_issuer_b1() -> None:
    # BANKCO issuer: 7% equity; +0.5% bond and +0.5% equity each fine; together +1.0% is OK at
    # 8% exactly, but +0.6% each = 8.2% > 8% must be caught.
    a, b = order("AAA_CORP_1", "buy", 60), order("BANKCO_EQ", "buy", 60)
    assert not _review([a]).repaired and not _review([b]).repaired
    d = _review([a, b])
    assert _approved(d) == {"AAA_CORP_1": 60, "BANKCO_EQ": 40}
    assert "B1" in rule_ids(d.repaired[0].violations)


def test_firm_wide_adv_across_two_clients_h7() -> None:
    gate = ComplianceGate(ccfg(), HARD_ONLY)
    c1, c2 = make_client(client_id="A"), make_client(client_id="B")
    pa, pb = make_portfolio(1_000_000, client_id="A"), make_portfolio(1_000_000, client_id="B")
    m = toy_market()
    d1 = gate.review([order("AAA_CORP_1", "buy", 4000, client_id="A")], pa, c1, m)
    d2 = gate.review([order("AAA_CORP_1", "buy", 4000, client_id="B")], pb, c2, m)
    assert _approved(d1) == {"AAA_CORP_1": 4000}
    assert _approved(d2) == {"AAA_CORP_1": 1000}  # cap 5,000 per day firm-wide
    assert rule_ids(d2.repaired[0].violations) == {"H7"}
    assert gate.adv_used(DAY) == {"AAA_CORP_1": 5000}
    # next day the allowance resets
    d3 = gate.review([order("AAA_CORP_1", "buy", 4000, client_id="B", day=DAY + 1)], pb, c2,
                     toy_market(day=DAY + 1))
    assert _approved(d3) == {"AAA_CORP_1": 4000}


def test_sells_fund_buys() -> None:
    pf = make_portfolio(0, {"GSEC_5Y": 1000})
    d = _review([order("BANKCO_EQ", "buy", 400), order("GSEC_5Y", "sell", 500)], pf,
                gate=ComplianceGate(ccfg(), HARD_ONLY))
    assert _approved(d)["GSEC_5Y"] == 500 and _approved(d)["BANKCO_EQ"] > 0
    assert not any("H4" in rule_ids(r.violations) for r in d.rejected)


# --- already in breach --------------------------------------------------------------------


def test_already_in_breach_blocks_worsening_allows_cure_and_other_trades() -> None:
    pf = make_portfolio(80_000, {**BASE_HOLDINGS, "BANKCO_EQ": 1200, "TECHSOFT_EQ": 200})
    d = _review([order("BANKCO_EQ", "buy", 10)], pf)
    assert d.approved == () and "B1" in rule_ids(d.rejected[0].violations)
    d = _review([order("BANKCO_EQ", "sell", 300)], pf)
    assert _approved(d) == {"BANKCO_EQ": 300}
    d = _review([order("TECHSOFT_EQ", "buy", 100)], pf)  # other issuer, within its limit
    assert _approved(d) == {"TECHSOFT_EQ": 100}


# --- repair -------------------------------------------------------------------------------


def test_clip_repairs_recorded() -> None:
    # holds 3,000: clipped to 3,000 (H3), then scaled until cash hits its 15% max (B3): 700
    d = _review([order("GSEC_5Y", "sell", 5000)])
    (rep,) = d.repaired
    assert rep.original.quantity == 5000 and rep.approved_quantity == 700
    assert {"H3", "B3"} <= rule_ids(rep.violations)


def test_greedy_rejects_order_that_cannot_be_scaled() -> None:
    c = make_client(excluded_sectors={"TOBACCO"})
    d = _review([order("SMOKECO_EQ", "buy", 10), order("INSURECO_EQ", "buy", 10)], client=c)
    assert _approved(d) == {"INSURECO_EQ": 10}
    assert list(_rejected_rules(d).values()) == [{"H1"}]


def test_every_rejection_has_rule_order_and_reason() -> None:
    orders = [order("NOPE_EQ", "buy", 1), order("CLOUDNINE_EQ", "buy", 5),
              order("BANKCO_EQ", "buy", 10**9)]
    d = _review(orders)
    assert {r.order.instrument_id for r in d.rejected} == {"NOPE_EQ", "CLOUDNINE_EQ"}
    for r in d.rejected:
        assert r.order in orders
        assert r.violations and all(v.rule_id and v.reason for v in r.violations)
    # the 10^9 buy is not rejected but repaired down: ADV clip (H7), then the issuer limit (B1)
    (rep,) = d.repaired
    assert rep.original.quantity == 10**9 and rep.approved_quantity == 100
    assert {"H7", "B1"} <= rule_ids(rep.violations)


def test_same_input_same_decision_on_fresh_gate() -> None:
    orders = [order("GSEC_5Y", "sell", 2500), order("INSURECO_EQ", "buy", 900),
              order("GOLD_ETF", "buy", 10**6), order("CLOUDNINE_EQ", "buy", 7)]
    assert _review(orders) == _review(orders)


def test_input_order_irrelevant() -> None:
    orders = [order("GSEC_5Y", "sell", 2500), order("INSURECO_EQ", "buy", 900),
              order("GOLD_ETF", "buy", 10**6), order("CLOUDNINE_EQ", "buy", 7),
              order("NOPE_EQ", "sell", 3)]
    base = _review(orders)
    rng = random.Random(0)
    for _ in range(5):
        shuffled = orders[:]
        rng.shuffle(shuffled)
        assert _review(shuffled) == base


def test_input_order_irrelevant_with_duplicate_ids_differing_only_in_source() -> None:
    """Regression (found by the slow Hypothesis run): rejections that tie on every field but
    ``source`` must still be listed in a canonical order."""
    a = order("BBB_CORP_3", "sell", 1, oid="O1")
    b = order("AA_CORP_2", "buy", 1, oid="O1", client_id="EVIL")
    c = order("BBB_CORP_3", "sell", 1, oid="O1", source="monitor")
    base = _review([a, b, c])
    assert base.approved == () and len(base.rejected) == 3
    for perm in ([c, b, a], [b, a, c], [c, a, b]):
        assert _review(perm) == base


# --- structural checks G1-G6 --------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "rule"),
    [
        (lambda: [order("GSEC_5Y", "buy", 1, client_id="OTHER")], "G1"),
        (lambda: [order("GSEC_5Y", "buy", 1, oid="dup"), order("GSEC_2Y", "buy", 1, oid="dup")],
         "G2"),
        (lambda: [order("GSEC_5Y", "buy", 1, day=DAY - 1)], "G3"),
        (lambda: [order("GSEC_5Y", "buy", 1), order("GSEC_5Y", "sell", 1)], "G4"),
        (lambda: [order("GSEC_5Y", "buy", 1, forced=True)], "G6"),
    ],
)
def test_structural_rules(make: Callable[[], list[Order]], rule: str) -> None:
    d = _review(make())
    assert d.approved == ()
    assert all(rule in rule_ids(r.violations) for r in d.rejected)


def test_g2_order_id_already_approved_earlier() -> None:
    gate = ComplianceGate(ccfg())
    o = order("GSEC_5Y", "buy", 1, oid="X1")
    assert _review([o], gate=gate).approved
    d = _review([o], gate=gate)
    assert d.approved == () and _rejected_rules(d) == {"X1": {"G2"}}


def test_g5_non_forced_order_in_forced_review() -> None:
    d = _review([order("GSEC_5Y", "buy", 1)], forced=True)
    assert d.approved == () and _rejected_rules(d) == {d.rejected[0].order.order_id: {"G5"}}


# --- anti-spoofing ------------------------------------------------------------------------


def test_spoofed_forced_flag_rejected_by_review() -> None:
    spoof = [order("GSEC_5Y", "sell", 100, forced=True, source="monitor"),
             order("INSURECO_EQ", "buy", 100, forced=True, source="monitor")]
    d = _review(spoof)
    assert d.approved == ()
    assert all(rule_ids(r.violations) == {"G6"} for r in d.rejected)


def test_b5_cannot_be_bypassed_with_forced_flag() -> None:
    acct = AccountContext(month_buy_notional=D(150_000), month_sell_notional=D(150_000))
    churn = lambda forced: [
        order("BANKCO_EQ", "sell", 700, forced=forced, source="monitor" if forced else "agent"),
        order("INSURECO_EQ", "buy", 700, forced=forced, source="monitor" if forced else "agent"),
    ]
    agent = _review(churn(False), account=acct)            # B5 scales the buy to 500 (20%)
    assert _approved(agent) == {"BANKCO_EQ": 700, "INSURECO_EQ": 500}
    assert "B5" in rule_ids(agent.repaired[0].violations)
    spoofed = _review(churn(True), account=acct)            # forced flag via agent entry point
    assert spoofed.approved == ()
    forced = _review(churn(True), account=acct, forced=True)  # orchestrator's forced path
    assert _approved(forced) == {"BANKCO_EQ": 700, "INSURECO_EQ": 700}
    assert forced.forced and not agent.forced


# --- registry & audit ---------------------------------------------------------------------


def test_registry_verifies_only_issued_approvals() -> None:
    gate = ComplianceGate(ccfg())
    d = _review([order("GSEC_5Y", "buy", 10), order("GOLD_ETF", "buy", 5)], gate=gate)
    assert gate.issued_count == 2
    for a in d.approved:
        assert gate.verify(a) and gate.lookup(a.approval_id) == a
    a = d.approved[0]
    altered = ApprovedOrder(order=a.order.model_copy(update={"quantity": 999}),
                            approval_id=a.approval_id, approved_day=a.approved_day)
    forged = ApprovedOrder(order=a.order, approval_id="APR-9999-999999", approved_day=DAY)
    assert not gate.verify(altered) and not gate.verify(forged)
    other = ComplianceGate(ccfg())
    foreign = _review([order("TECHSOFT_EQ", "buy", 1)], gate=other).approved[0]
    assert not gate.verify(foreign)


def test_audit_log_appends_every_decision() -> None:
    gate = ComplianceGate(ccfg())
    d1 = _review([order("GSEC_5Y", "buy", 10)], gate=gate)
    d2 = _review([order("NOPE_EQ", "buy", 1)], gate=gate)
    assert gate.audit_log == (d1, d2)
    assert d1.approval_ids == ("APR-0005-000001",)


def test_portfolio_client_mismatch_is_a_programming_error() -> None:
    with pytest.raises(ValueError):
        _review([], make_portfolio(0, client_id="ZZ"))
