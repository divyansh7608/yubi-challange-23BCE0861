"""Month-to-date non-forced turnover notional feeding rule B5."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from portfolio_sim.domain import LiquidityNeed, Side, Trade
from portfolio_sim.sim.accounting import MonthToDate

D = Decimal


def trade(n: int, side: str, qty: int, price: str, fill_day: int, cid: str = "C1") -> Trade:
    return Trade(trade_id=f"T{n}", order_id=f"O{n}", approval_id=f"A{n}", client_id=cid,
                 instrument_id="GSEC_5Y", side=Side(side), quantity=qty, price=D(price),
                 cost=D(0), decision_day=fill_day - 1, fill_day=fill_day)


def test_sums_by_month_and_client_and_skips_forced() -> None:
    m = MonthToDate(21)
    m.record([trade(1, "buy", 10, "100", 5), trade(2, "sell", 3, "50", 6),
              trade(3, "buy", 99, "100", 7), trade(4, "buy", 1, "100", 22),
              trade(5, "buy", 2, "100", 8, cid="C2")],
             [False, False, True, False, False])
    a = m.account("C1", 20)
    assert (a.month_buy_notional, a.month_sell_notional) == (D(1000), D(150))
    b = m.account("C1", 21)
    assert (b.month_buy_notional, b.month_sell_notional) == (D(100), D(0))
    assert m.account("C2", 9).month_buy_notional == D(200)


def test_pending_withdrawals_passed_through() -> None:
    p = (LiquidityNeed(day=9, amount=D(5)),)
    assert MonthToDate(21).account("C1", 3, p).pending_withdrawals == p


def test_length_mismatch_and_bad_month_rejected() -> None:
    with pytest.raises(ValueError):
        MonthToDate(21).record([trade(1, "buy", 1, "1", 1)], [])
    with pytest.raises(ValueError):
        MonthToDate(0)


@given(st.lists(st.tuples(st.sampled_from(["buy", "sell"]), st.integers(1, 1000),
                          st.integers(1, 200), st.booleans()), max_size=30))
def test_month_totals_equal_sum_of_non_forced_trades(rows: list[tuple[str, int, int, bool]]
                                                     ) -> None:
    m = MonthToDate(21)
    trades = [trade(i, s, q, "10", d) for i, (s, q, d, _) in enumerate(rows)]
    m.record(trades, [f for *_, f in rows])
    for month in range(10):
        a = m.account("C1", month * 21)
        sel = [(t, f) for t, (*_, f) in zip(trades, rows, strict=True)
               if t.fill_day // 21 == month and not f]
        assert a.month_buy_notional == sum((t.gross_amount for t, _ in sel
                                            if t.side is Side.BUY), D(0))
        assert a.month_sell_notional == sum((t.gross_amount for t, _ in sel
                                             if t.side is Side.SELL), D(0))
