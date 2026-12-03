"""Unit tests for the execution engine (fill-time re-checks, rejection paths, real gate)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_sim.compliance import ComplianceGate
from portfolio_sim.domain import ApprovedOrder, AssetStatus, Side, bps_cost, to_money
from portfolio_sim.execution import (
    EventKind,
    ExecutionEngine,
    Ledger,
    buy_outlay,
    max_affordable,
)
from tests.unit.compliance_factories import DAY, ccfg, make_client, order, toy_market
from tests.unit.execution_factories import approval, costs, market_state, permissive_engine

D = Decimal
BPS = costs().total_bps


def kinds(engine: ExecutionEngine) -> list[EventKind]:
    return [e.kind for e in engine.audit_log]


def funded(cash: int = 1_000_000, holdings: dict[str, int] | None = None) -> ExecutionEngine:
    """Permissive engine; C1 funded on day 0 and holding ``holdings`` after the day-1 open."""
    eng = permissive_engine()
    eng.ledger.deposit("C1", 0, D(cash))
    if holdings:
        for iid, q in holdings.items():
            assert eng.submit(approval(iid, Side.BUY, q, day=0)).accepted
        eng.execute_day(market_state(1))
    return eng


# --- config -----------------------------------------------------------------------------------


def test_costs_come_from_the_shipped_execution_config() -> None:
    assert costs().cost_bps == D(10) and costs().slippage_bps == D(5)
    assert costs() == ccfg().execution


# --- submit: only verified, unused approvals ---------------------------------------------------


@pytest.mark.parametrize("junk", [
    order("GSEC_5Y", "buy", 10),
    {"order": "x", "approval_id": "APR-0005-000001", "approved_day": 5},
    None,
    "APR-0005-000001",
])
def test_anything_but_an_approved_order_is_rejected(junk: object) -> None:
    eng = permissive_engine()
    r = eng.submit(junk)
    assert not r.accepted and r.event.kind is EventKind.REJECTED_NOT_APPROVED
    assert eng.pending_count == 0


def test_replayed_approval_rejected_before_and_after_fill() -> None:
    eng = funded()
    ao = approval("GSEC_5Y", Side.BUY, 10, day=1)
    assert eng.submit(ao).accepted
    assert eng.submit(ao).event.kind is EventKind.REJECTED_REPLAY
    eng.execute_day(market_state(2))
    assert eng.submit(ao).event.kind is EventKind.REJECTED_REPLAY
    eng.execute_day(market_state(3))
    assert len(eng.trades) == 1


def test_same_order_id_under_a_second_approval_is_rejected() -> None:
    eng = funded()
    a1 = approval("GSEC_5Y", Side.BUY, 10, day=1, oid="DUP")
    a2 = approval("GSEC_5Y", Side.BUY, 10, day=1, oid="DUP")
    assert eng.submit(a1).accepted
    assert eng.submit(a2).event.kind is EventKind.REJECTED_DUPLICATE_ORDER


def test_stale_submission_rejected() -> None:
    eng = funded()
    eng.execute_day(market_state(5))
    r = eng.submit(approval("GSEC_5Y", Side.BUY, 1, day=4))
    assert r.event.kind is EventKind.REJECTED_STALE


def test_queued_order_whose_fill_day_was_skipped_is_cancelled() -> None:
    eng = funded()
    eng.submit(approval("GSEC_5Y", Side.BUY, 1, day=3))
    report = eng.execute_day(market_state(6))
    assert report.trades == () and eng.pending_count == 0
    assert [e.kind for e in report.events] == [EventKind.CANCELLED_STALE]


def test_executing_a_day_twice_or_backwards_raises() -> None:
    eng = funded()
    eng.execute_day(market_state(4))
    with pytest.raises(ValueError):
        eng.execute_day(market_state(4))
    with pytest.raises(ValueError):
        eng.execute_day(market_state(3))


# --- real gate: verify() is the only door -------------------------------------------------------


def _gate_approvals() -> tuple[ComplianceGate, ExecutionEngine, list[ApprovedOrder]]:
    gate = ComplianceGate(ccfg())
    led = Ledger()
    led.deposit("C1", 0, D(1_000_000))
    eng = ExecutionEngine(gate, led, costs())
    orders = [order("GSEC_5Y", "buy", 500), order("BANKCO_EQ", "buy", 300)]
    decision = gate.review(orders, led.portfolio("C1"), make_client(), toy_market())
    assert decision.approved, decision.rejected
    return gate, eng, list(decision.approved)


def test_real_gate_approvals_execute_at_next_open() -> None:
    gate, eng, approved = _gate_approvals()
    for ao in approved:
        assert eng.submit(ao).accepted
    nxt = market_state(DAY + 1, open_={"GSEC_5Y": D("101.2345"), "BANKCO_EQ": D("98.5")})
    report = eng.execute_day(nxt)
    assert len(report.trades) == len(approved)
    for t in report.trades:
        ao = gate.lookup(t.approval_id)
        assert ao is not None and gate.verify(ao)
        assert t.fill_day == DAY + 1 and t.price == nxt.open[t.instrument_id]
    eng.ledger.check_integrity()


@pytest.mark.parametrize("tamper", ["quantity", "approval_id", "client_id"])
def test_forged_or_altered_approval_is_rejected(tamper: str) -> None:
    _, eng, approved = _gate_approvals()
    ao = approved[0]
    if tamper == "quantity":
        forged = ao.model_copy(update={"order": ao.order.model_copy(update={"quantity": 99_999})})
    elif tamper == "approval_id":
        forged = ao.model_copy(update={"approval_id": "APR-9999-999999"})
    else:
        forged = ao.model_copy(update={"order": ao.order.model_copy(update={"client_id": "C9"})})
    r = eng.submit(forged)
    assert not r.accepted and r.event.kind is EventKind.REJECTED_UNVERIFIED
    assert eng.pending_count == 0
    # the genuine approval still works (the forgery did not consume it)
    assert eng.submit(ao).accepted


def test_approval_from_another_gate_is_rejected() -> None:
    _, _, approved = _gate_approvals()
    other_engine = ExecutionEngine(ComplianceGate(ccfg()), Ledger(), costs())
    assert other_engine.submit(approved[0]).event.kind is EventKind.REJECTED_UNVERIFIED


# --- fill-time re-checks against the t+1 market state ------------------------------------------


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_suspended_at_t_plus_1_is_cancelled(side: Side) -> None:
    eng = funded(holdings={"BANKCO_EQ": 100})
    before = len(eng.ledger)
    eng.submit(approval("BANKCO_EQ", side, 10, day=1))
    report = eng.execute_day(market_state(2, status={"BANKCO_EQ": AssetStatus.SUSPENDED}))
    assert report.trades == ()
    assert report.events[-1].kind is EventKind.CANCELLED_SUSPENDED
    assert len(eng.ledger) == before


def test_buy_of_defaulted_instrument_cancelled_but_sell_fills() -> None:
    eng = funded(holdings={"AA_CORP_1": 100})
    eng.submit(approval("AA_CORP_1", Side.BUY, 10, day=1))
    eng.submit(approval("AA_CORP_1", Side.SELL, 40, day=1))
    report = eng.execute_day(market_state(2, status={"AA_CORP_1": AssetStatus.DEFAULTED}))
    assert [t.side for t in report.trades] == [Side.SELL]
    assert EventKind.CANCELLED_NOT_ACTIVE in [e.kind for e in report.events]
    assert eng.ledger.quantity("C1", "AA_CORP_1") == 60


def test_sell_above_holding_is_clipped_and_without_holding_cancelled() -> None:
    eng = funded(holdings={"GOLD_ETF": 30})
    eng.submit(approval("GOLD_ETF", Side.SELL, 50, day=1))
    eng.submit(approval("GSEC_5Y", Side.SELL, 5, day=1))
    report = eng.execute_day(market_state(2))
    assert [(t.instrument_id, t.quantity) for t in report.trades] == [("GOLD_ETF", 30)]
    ks = [e.kind for e in report.events]
    assert EventKind.CLIPPED_HOLDING in ks and EventKind.CANCELLED_NO_HOLDING in ks
    assert eng.ledger.quantity("C1", "GOLD_ETF") == 0


def test_buy_scaled_to_largest_affordable_quantity() -> None:
    eng = funded(cash=10_000)
    eng.submit(approval("GSEC_5Y", Side.BUY, 200, day=1))
    report = eng.execute_day(market_state(2))
    (t,) = report.trades
    # 100 * q * (1 + 15bp) <= 10,000  ->  q = 99 (9,900 + 14.85)
    assert t.quantity == 99 and t.cost == D("14.85")
    assert eng.ledger.cash("C1") == D("85.15")
    assert buy_outlay(D(100), 100, BPS) > D(10_000)
    assert EventKind.SCALED_CASH in [e.kind for e in report.events]


def test_buy_with_no_cash_is_cancelled() -> None:
    eng = funded(cash=50)
    eng.submit(approval("GSEC_5Y", Side.BUY, 5, day=1))
    report = eng.execute_day(market_state(2))
    assert report.trades == () and report.events[-1].kind is EventKind.CANCELLED_CASH
    assert eng.ledger.cash("C1") == D(50)


def test_sells_fill_before_buys_and_fund_them() -> None:
    eng = funded(cash=10_000, holdings={"GOLD_ETF": 90})  # leaves ~986 cash
    cash_before = eng.ledger.cash("C1")
    eng.submit(approval("GSEC_5Y", Side.BUY, 80, day=1))  # needs ~8,012
    eng.submit(approval("GOLD_ETF", Side.SELL, 90, day=1))
    report = eng.execute_day(market_state(2))
    assert [t.side for t in report.trades] == [Side.SELL, Side.BUY]
    assert report.trades[1].quantity == 80
    assert cash_before < buy_outlay(D(100), 80, BPS)


def test_cost_is_separate_entry_of_cost_plus_slippage_bps() -> None:
    eng = funded()
    eng.submit(approval("GSEC_5Y", Side.BUY, 333, day=1))
    eng.execute_day(market_state(2, open_={"GSEC_5Y": D("101.2345")}))
    (t,) = eng.trades
    gross = to_money(D("101.2345") * 333)
    assert t.cost == bps_cost(gross, D(15))
    main, cost = eng.ledger.entries()[-2:]
    assert main.cash_delta == -gross and cost.cash_delta == -t.cost
    assert cost.reference == main.reference == t.trade_id


@pytest.mark.parametrize("cash", ["0", "0.01", "100.14", "100.15", "1000", "123456.78"])
def test_max_affordable_is_exact(cash: str) -> None:
    c = D(cash)
    q = max_affordable(D(100), 10_000, c, BPS)
    assert buy_outlay(D(100), q, BPS) <= c if q else True
    assert buy_outlay(D(100), q + 1, BPS) > c
