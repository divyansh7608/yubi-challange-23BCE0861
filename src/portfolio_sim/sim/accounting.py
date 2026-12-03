"""Month-to-date traded notional per account (input to rule B5) from executed trades.

B5 caps *voluntary* turnover: purchases and sales from forced monitor corrections are excluded
(the gate waives B5 for them). Whether a trade was forced is read from its approval in the gate's
registry, never from anything an agent controls. The turnover month of a trade is
``fill_day // days_per_month`` (the day the cash actually moved).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal

from portfolio_sim.compliance.context import AccountContext
from portfolio_sim.domain import LiquidityNeed, Side, Trade
from portfolio_sim.domain.money import ZERO


class MonthToDate:
    """Accumulates non-forced buy / sell notional per (client, month)."""

    def __init__(self, days_per_month: int) -> None:
        if days_per_month < 1:
            raise ValueError("days_per_month must be >= 1")
        self._dpm = days_per_month
        self._buys: dict[tuple[str, int], Decimal] = defaultdict(lambda: ZERO)
        self._sells: dict[tuple[str, int], Decimal] = defaultdict(lambda: ZERO)

    def month(self, day: int) -> int:
        """Turnover month index of ``day``."""
        return day // self._dpm

    def record(self, trades: Iterable[Trade], forced: Iterable[bool]) -> None:
        """Add executed trades; ``forced[i]`` says whether trade i came from a forced approval."""
        for t, is_forced in zip(trades, forced, strict=True):
            if is_forced:
                continue
            key = (t.client_id, self.month(t.fill_day))
            if t.side is Side.BUY:
                self._buys[key] += t.gross_amount
            else:
                self._sells[key] += t.gross_amount

    def account(
        self, client_id: str, day: int, pending: Iterable[LiquidityNeed] = ()
    ) -> AccountContext:
        """The :class:`AccountContext` of ``client_id`` on ``day``."""
        key = (client_id, self.month(day))
        return AccountContext(
            month_buy_notional=self._buys.get(key, ZERO),
            month_sell_notional=self._sells.get(key, ZERO),
            pending_withdrawals=tuple(pending),
        )
