"""Unit tests for the append-only ledger."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from portfolio_sim.domain import LedgerEntryType, Side, Trade
from portfolio_sim.execution import Ledger, LedgerError

D = Decimal


def trade(side: Side, qty: int, price: str = "100", cost: str = "1.50", *, tid: str = "T1",
          day: int = 2, client_id: str = "C1", iid: str = "GSEC_5Y") -> Trade:
    return Trade(trade_id=tid, order_id=f"O-{tid}", approval_id=f"A-{tid}", client_id=client_id,
                 instrument_id=iid, side=side, quantity=qty, price=D(price), cost=D(cost),
                 decision_day=day - 1, fill_day=day)


def test_deposit_and_withdraw_signs() -> None:
    led = Ledger()
    d = led.deposit("C1", 0, D("1000.50"), "onboarding")
    w = led.withdraw("C1", 1, D("200.25"))
    assert d.type is LedgerEntryType.DEPOSIT and d.cash_delta == D("1000.50")
    assert w.type is LedgerEntryType.WITHDRAWAL and w.cash_delta == D("-200.25")
    assert led.cash("C1") == D("800.25")
    assert [e.seq for e in led.entries()] == [0, 1]


@pytest.mark.parametrize("bad", [D(0), D(-5), D("1.001"), "abc"])
def test_deposit_rejects_bad_amounts(bad: object) -> None:
    led = Ledger()
    with pytest.raises((ValueError, ArithmeticError)):
        led.deposit("C1", 0, bad)  # type: ignore[arg-type]
    assert len(led) == 0


def test_float_amount_rejected() -> None:
    with pytest.raises(TypeError):
        Ledger().deposit("C1", 0, 10.5)  # type: ignore[arg-type]


def test_overdraw_raises_and_appends_nothing() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(100))
    with pytest.raises(LedgerError):
        led.withdraw("C1", 0, D("100.01"))
    assert len(led) == 1 and led.cash("C1") == D(100)


def test_record_trade_writes_trade_and_cost_entries() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(10_000))
    main, cost = led.record_trade(trade(Side.BUY, 50))
    assert main.type is LedgerEntryType.BUY and main.cash_delta == D(-5000)
    assert main.quantity_delta == 50 and main.reference == "T1"
    assert cost.type is LedgerEntryType.COST and cost.cash_delta == D("-1.50")
    assert cost.reference == "T1"
    assert led.cash("C1") == D("4998.50") and led.quantity("C1", "GSEC_5Y") == 50
    led.record_trade(trade(Side.SELL, 20, tid="T2", day=3))
    assert led.quantity("C1", "GSEC_5Y") == 30
    assert led.cash("C1") == D("4998.50") + D(2000) - D("1.50")
    led.check_integrity()


def test_trade_that_overdraws_cash_is_refused_atomically() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(5000))
    with pytest.raises(LedgerError):
        led.record_trade(trade(Side.BUY, 50))  # 5000 + 1.50 cost > 5000
    assert len(led) == 1 and led.quantity("C1", "GSEC_5Y") == 0


def test_short_sale_is_refused() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(100))
    with pytest.raises(LedgerError):
        led.record_trade(trade(Side.SELL, 1))
    assert len(led) == 1


def test_duplicate_trade_id_is_refused() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(100_000))
    led.record_trade(trade(Side.BUY, 1))
    with pytest.raises(LedgerError):
        led.record_trade(trade(Side.BUY, 1))
    assert len(led) == 3


def test_days_cannot_go_backwards() -> None:
    led = Ledger()
    led.deposit("C1", 5, D(100))
    led.deposit("C2", 5, D(100))
    with pytest.raises(LedgerError):
        led.deposit("C1", 4, D(100))


def test_no_mutation_api_and_entries_are_immutable() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(100))
    entries = led.entries()
    assert isinstance(entries, tuple)
    with pytest.raises(ValidationError):
        entries[0].cash_delta = D(1_000_000)  # type: ignore[misc]
    public = {n for n in dir(led) if not n.startswith("_")}
    assert public.isdisjoint({"update", "delete", "remove", "pop", "clear", "set_cash", "edit"})
    assert led.cash("C1") == D(100)


def test_portfolio_and_filters() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(10_000))
    led.deposit("C2", 0, D(50))
    led.record_trade(trade(Side.BUY, 10))
    led.record_trade(trade(Side.SELL, 10, tid="T2", day=3))
    p = led.portfolio("C1")
    assert p.holdings == {} and p.cash == led.cash("C1")
    assert len(led.entries("C2")) == 1
    assert led.clients == ("C1", "C2")


def test_replay_matches_running_balances() -> None:
    led = Ledger()
    led.deposit("C1", 0, D(10_000))
    led.record_trade(trade(Side.BUY, 30))
    cash, qty = led.replay_balances()
    assert cash == {"C1": led.cash("C1")}
    assert qty == {"C1": {"GSEC_5Y": 30}}
    led.check_integrity()
