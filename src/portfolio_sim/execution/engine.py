"""The execution engine: the only component that trades (deterministic plain code, no LLM).

Two steps, so a decision on day t can only ever be filled with day t+1 prices (I7):

* :meth:`ExecutionEngine.submit` (day t) — accepts an object only if it is an
  :class:`~portfolio_sim.domain.ApprovedOrder` that the gate verifies. Each approval id and each
  order id is **consumed** here, at submit time, so a replayed approval is rejected whether it
  comes before or after the fill, and a cancelled approval cannot be retried (I6). Rejections are
  returned and logged, never raised.
* :meth:`ExecutionEngine.execute_day` (day t+1) — fills the orders queued for that day at the
  day's **open**, after re-checking against the t+1 MarketState:

  - suspended instrument (either side) -> cancelled; buy of an instrument that is not ACTIVE
    (e.g. defaulted overnight) -> cancelled. Sells of a defaulted instrument still fill;
  - sell above the current holding -> clipped to the holding (cancelled if nothing is held);
  - buy whose gross + cost exceeds cash -> scaled down to the largest affordable quantity
    (cancelled if none).

  Per client, sells are filled before buys (same canonical order as the gate), so sale proceeds
  fund purchases. Each fill is booked as a BUY/SELL entry plus a separate COST entry of
  ``cost_bps + slippage_bps`` on the gross notional; the fill price is exactly the open.

Cash and quantities therefore never go negative (I4); the ledger also refuses any append that
would, as a second line of defence.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from decimal import Decimal
from typing import Protocol

from portfolio_sim.compliance.config import ExecutionCostConfig
from portfolio_sim.compliance.projection import canonical_order
from portfolio_sim.domain import ApprovedOrder, AssetStatus, Side, Trade, bps_cost, to_money
from portfolio_sim.domain.money import ZERO
from portfolio_sim.market.state import MarketState

from .events import CANCELLATIONS, REJECTIONS, DayReport, EventKind, ExecutionEvent, SubmitResult
from .ledger import Ledger

logger = logging.getLogger(__name__)


class ApprovalVerifier(Protocol):
    """Anything that can confirm it issued an approval (the ComplianceGate)."""

    def verify(self, approved: ApprovedOrder) -> bool:
        """True iff ``approved`` was issued, unchanged, by this verifier."""
        ...


def buy_outlay(price: Decimal, quantity: int, bps: Decimal) -> Decimal:
    """Cash a buy of ``quantity`` at ``price`` consumes: gross (to the paisa) plus cost."""
    gross = to_money(price * quantity)
    return gross + bps_cost(gross, bps)


def max_affordable(price: Decimal, quantity: int, cash: Decimal, bps: Decimal) -> int:
    """Largest q in [0, quantity] with ``buy_outlay(price, q) <= cash``.

    ``buy_outlay`` is non-decreasing in q (rounding is monotone), so binary search is exact.
    """
    if buy_outlay(price, quantity, bps) <= cash:
        return quantity
    lo, hi = 0, quantity  # lo fits, hi does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if buy_outlay(price, mid, bps) <= cash:
            lo = mid
        else:
            hi = mid
    return lo


class ExecutionEngine:
    """Fills gate-approved orders at the next day's open and books them in the ledger."""

    def __init__(self, verifier: ApprovalVerifier, ledger: Ledger,
                 costs: ExecutionCostConfig) -> None:
        self._verifier = verifier
        self._ledger = ledger
        self._bps = costs.total_bps
        self._consumed_approvals: set[str] = set()
        self._consumed_orders: set[str] = set()
        self._queue: dict[int, list[ApprovedOrder]] = defaultdict(list)
        self._trades: list[Trade] = []
        self._audit: list[ExecutionEvent] = []
        self._last_day: int | None = None
        self._trade_seq = 0

    # --- reads ----------------------------------------------------------------------------

    @property
    def ledger(self) -> Ledger:
        """The ledger this engine books into."""
        return self._ledger

    @property
    def trades(self) -> tuple[Trade, ...]:
        """Every trade executed, in execution order."""
        return tuple(self._trades)

    @property
    def audit_log(self) -> tuple[ExecutionEvent, ...]:
        """Every submit / cancel / fill event, in order (append-only)."""
        return tuple(self._audit)

    @property
    def pending_count(self) -> int:
        """Orders queued but not yet filled or cancelled."""
        return sum(len(v) for v in self._queue.values())

    @property
    def last_executed_day(self) -> int | None:
        """The last day passed to :meth:`execute_day` (None before the first)."""
        return self._last_day

    # --- submit (day t) -------------------------------------------------------------------

    def submit(self, item: object) -> SubmitResult:
        """Queue a verified ApprovedOrder for the t+1 open; reject (and log) anything else."""
        if not isinstance(item, ApprovedOrder):
            return self._reject(EventKind.REJECTED_NOT_APPROVED, None,
                                f"not an ApprovedOrder: {type(item).__name__}")
        o = item.order
        if item.approval_id in self._consumed_approvals:
            return self._reject(EventKind.REJECTED_REPLAY, item,
                                f"approval {item.approval_id} already used")
        if o.order_id in self._consumed_orders:
            return self._reject(EventKind.REJECTED_DUPLICATE_ORDER, item,
                                f"order {o.order_id} already submitted")
        if not self._verifier.verify(item):
            return self._reject(EventKind.REJECTED_UNVERIFIED, item,
                                "approval not issued by the gate (forged or altered)")
        fill_day = o.decision_day + 1
        if self._last_day is not None and fill_day <= self._last_day:
            return self._reject(EventKind.REJECTED_STALE, item,
                                f"fill day {fill_day} already executed (last {self._last_day})")
        self._consumed_approvals.add(item.approval_id)
        self._consumed_orders.add(o.order_id)
        self._queue[fill_day].append(item)
        event = self._event(EventKind.QUEUED, item, o.decision_day,
                            reason=f"queued for day {fill_day} open")
        return SubmitResult(accepted=True, event=event)

    # --- execute (day t+1) ----------------------------------------------------------------

    def execute_day(self, state: MarketState) -> DayReport:
        """Fill every order queued for ``state.day`` at that day's open.

        Raises ValueError if ``state.day`` is not after the last executed day.
        """
        day = state.day
        if self._last_day is not None and day <= self._last_day:
            raise ValueError(f"day {day} already executed (last {self._last_day})")
        self._last_day = day
        start_trades, start_events = len(self._trades), len(self._audit)

        for stale_day in sorted(d for d in self._queue if d < day):
            for ao in self._queue.pop(stale_day):
                self._event(EventKind.CANCELLED_STALE, ao, day,
                            reason=f"fill day {stale_day} was never executed")

        due = self._queue.pop(day, [])
        by_client: dict[str, dict[str, ApprovedOrder]] = defaultdict(dict)
        for ao in due:
            by_client[ao.order.client_id][ao.order.order_id] = ao
        for cid in sorted(by_client):
            approvals = by_client[cid]
            for o in canonical_order(a.order for a in approvals.values()):
                self._fill(approvals[o.order_id], state)

        return DayReport(day=day, trades=tuple(self._trades[start_trades:]),
                         events=tuple(self._audit[start_events:]))

    # --- internals ------------------------------------------------------------------------

    def _fill(self, ao: ApprovedOrder, state: MarketState) -> None:
        o, day = ao.order, state.day
        cid, iid = o.client_id, o.instrument_id
        asset = state.assets.get(iid)
        if asset is None:
            self._event(EventKind.CANCELLED_UNKNOWN, ao, day, reason=f"{iid} not in market")
            return
        if asset.status is AssetStatus.SUSPENDED:
            self._event(EventKind.CANCELLED_SUSPENDED, ao, day, reason=f"{iid} suspended")
            return
        if o.side is Side.BUY and asset.status is not AssetStatus.ACTIVE:
            self._event(EventKind.CANCELLED_NOT_ACTIVE, ao, day,
                        reason=f"buy of {iid} with status {asset.status}")
            return

        price, qty = state.open[iid], o.quantity
        if o.side is Side.SELL:
            held = self._ledger.quantity(cid, iid)
            if held <= 0:
                self._event(EventKind.CANCELLED_NO_HOLDING, ao, day, reason=f"no {iid} held")
                return
            if qty > held:
                self._event(EventKind.CLIPPED_HOLDING, ao, day, filled=held,
                            reason=f"sell {qty} > held {held}; clipped")
                qty = held
        else:
            cash = self._ledger.cash(cid)
            affordable = max_affordable(price, qty, cash, self._bps)
            if affordable == 0:
                self._event(EventKind.CANCELLED_CASH, ao, day,
                            reason=f"cash {cash} cannot fund one unit at {price}")
                return
            if affordable < qty:
                self._event(EventKind.SCALED_CASH, ao, day, filled=affordable,
                            reason=f"cash {cash} funds {affordable} of {qty} at {price}")
                qty = affordable

        gross = to_money(price * qty)
        if gross == ZERO:
            self._event(EventKind.CANCELLED_ZERO_NOTIONAL, ao, day,
                        reason="notional rounds to 0 paisa")
            return
        self._trade_seq += 1
        trade = Trade(
            trade_id=f"TRD-{day:04d}-{self._trade_seq:06d}",
            order_id=o.order_id,
            approval_id=ao.approval_id,
            client_id=cid,
            instrument_id=iid,
            side=o.side,
            quantity=qty,
            price=price,
            cost=bps_cost(gross, self._bps),
            decision_day=o.decision_day,
            fill_day=day,
        )
        self._ledger.record_trade(trade)
        self._trades.append(trade)
        self._event(EventKind.FILLED, ao, day, filled=qty, trade_id=trade.trade_id,
                    reason=f"{o.side} {qty} {iid} @ {price}")

    def _reject(self, kind: EventKind, ao: ApprovedOrder | None, reason: str) -> SubmitResult:
        day = ao.order.decision_day if ao is not None else None
        return SubmitResult(accepted=False, event=self._event(kind, ao, day, reason=reason))

    def _event(
        self,
        kind: EventKind,
        ao: ApprovedOrder | None,
        day: int | None,
        *,
        filled: int | None = None,
        trade_id: str | None = None,
        reason: str = "",
    ) -> ExecutionEvent:
        o = ao.order if ao is not None else None
        event = ExecutionEvent(
            kind=kind,
            day=day,
            approval_id=ao.approval_id if ao is not None else None,
            order_id=o.order_id if o is not None else None,
            client_id=o.client_id if o is not None else None,
            instrument_id=o.instrument_id if o is not None else None,
            requested_quantity=o.quantity if o is not None else None,
            filled_quantity=filled,
            trade_id=trade_id,
            reason=reason,
        )
        self._audit.append(event)
        if kind in REJECTIONS or kind in CANCELLATIONS:
            logger.warning("execution %s: %s", kind, event.model_dump_json(exclude_none=True))
        else:
            logger.debug("execution %s: %s", kind, event.model_dump_json(exclude_none=True))
        return event
