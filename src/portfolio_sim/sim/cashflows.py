"""Paying withdrawals: scheduled IPS liquidity needs and accepted withdrawal requests.

Withdrawals due on day ``t`` are paid at the **end** of day ``t``, after that day's decisions. Until
then they are part of the H5 reserve (``[t, t + horizon]`` includes ``t``), so the gate keeps the
cash for them when approving day-t orders; from day ``t + 1`` they drop out of the reserve.

If cash is short when a withdrawal is due, what is available is paid and the unpaid remainder is
reported as a shortfall; the request is then closed (not carried forward). Cash never goes below 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from portfolio_sim.domain import Client, LiquidityNeed, to_money
from portfolio_sim.domain.money import ZERO
from portfolio_sim.execution.ledger import Ledger


class WithdrawalPayment(BaseModel):
    """Outcome of one due withdrawal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: int
    client_id: str
    source: str
    """``ips_liquidity_need`` or ``withdrawal_request``."""
    description: str
    requested: Decimal
    paid: Decimal
    shortfall: Decimal


def due_withdrawals(
    client: Client, pending: Iterable[LiquidityNeed], day: int
) -> list[tuple[str, LiquidityNeed]]:
    """``(source, need)`` for every IPS liquidity need and pending request due on ``day``."""
    due: list[tuple[str, LiquidityNeed]] = [
        ("ips_liquidity_need", n) for n in client.ips.liquidity_needs if n.day == day
    ]
    due += [("withdrawal_request", n) for n in pending if n.day == day]
    return due


def pay_withdrawal(
    ledger: Ledger, client_id: str, day: int, source: str, need: LiquidityNeed
) -> WithdrawalPayment:
    """Pay ``min(cash, amount)``; report the rest as a shortfall. Never makes cash negative."""
    amount = to_money(need.amount)
    cash = ledger.cash(client_id)
    paid = to_money(min(amount, max(cash, ZERO)))
    if paid > ZERO:
        ledger.withdraw(client_id, day, paid, reference=f"{source}: {need.description}")
    return WithdrawalPayment(
        day=day, client_id=client_id, source=source, description=need.description,
        requested=amount, paid=paid, shortfall=to_money(amount - paid),
    )
