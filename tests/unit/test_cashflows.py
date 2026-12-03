"""Withdrawal payments: due-date selection, partial payment and shortfall, cash never < 0."""

from __future__ import annotations

from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from portfolio_sim.domain import LiquidityNeed
from portfolio_sim.execution import Ledger
from portfolio_sim.sim.cashflows import due_withdrawals, pay_withdrawal
from tests.unit.compliance_factories import make_client

D = Decimal


def need(day: int, amount: str, desc: str = "x") -> LiquidityNeed:
    return LiquidityNeed(day=day, amount=D(amount), description=desc)


def test_due_withdrawals_combines_ips_needs_and_requests() -> None:
    c = make_client()
    ips = c.ips.model_copy(update={"liquidity_needs": (need(10, "100"), need(20, "50"))})
    c = c.model_copy(update={"ips": ips})
    pending = [need(10, "7", "req"), need(11, "8", "req")]
    due = due_withdrawals(c, pending, 10)
    assert [(s, n.amount) for s, n in due] == [
        ("ips_liquidity_need", D(100)), ("withdrawal_request", D(7))]
    assert due_withdrawals(c, pending, 12) == []


def test_full_payment() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(1000))
    p = pay_withdrawal(led, "C1", 5, "withdrawal_request", need(5, "300"))
    assert (p.paid, p.shortfall) == (D(300), D(0))
    assert led.cash("C1") == D(700)


def test_partial_payment_reports_shortfall() -> None:
    led = Ledger()
    led.deposit("C1", 0, D("250.50"))
    p = pay_withdrawal(led, "C1", 5, "ips_liquidity_need", need(5, "300"))
    assert (p.paid, p.shortfall) == (D("250.50"), D("49.50"))
    assert led.cash("C1") == D(0)


def test_no_cash_pays_nothing_and_appends_nothing() -> None:
    led = Ledger()
    p = pay_withdrawal(led, "C1", 5, "withdrawal_request", need(5, "300"))
    assert (p.paid, p.shortfall) == (D(0), D(300))
    assert len(led) == 0


paisa = st.integers(1, 10**9).map(lambda k: D(k).scaleb(-2))


@settings(max_examples=200, deadline=None)
@given(cash=st.one_of(st.just(None), paisa), amounts=st.lists(paisa, min_size=1, max_size=6))
def test_paid_plus_shortfall_is_requested_and_cash_never_negative(
    cash: Decimal | None, amounts: list[Decimal]
) -> None:
    led = Ledger()
    if cash is not None:
        led.deposit("C1", 0, cash)
    for i, amt in enumerate(amounts, start=1):
        before = led.cash("C1")
        p = pay_withdrawal(led, "C1", i, "withdrawal_request", need(i, str(amt)))
        assert p.paid + p.shortfall == amt
        assert p.paid == min(amt, before)
        assert led.cash("C1") == before - p.paid >= 0
    led.check_integrity()
