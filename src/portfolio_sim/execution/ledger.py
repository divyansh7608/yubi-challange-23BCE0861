"""Append-only ledger: the single source of truth for cash and holdings.

Every change to an account is a :class:`~portfolio_sim.domain.LedgerEntry` appended here:
DEPOSIT, WITHDRAWAL, BUY/SELL (gross notional) and COST. There is no update or delete method;
:meth:`Ledger.entries` returns an immutable tuple of frozen entries.

Defence in depth for invariant I4 (cash >= 0, quantities >= 0): before appending anything, the
ledger computes the resulting balances and refuses (``LedgerError``, nothing appended) if any would
go negative. The execution engine already scales or cancels orders so this never fires in normal
operation; it guards against a future bug in the engine or the orchestrator.

Running balances are kept for O(1) reads; :meth:`Ledger.check_integrity` recomputes them from the
entries alone and compares.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from portfolio_sim.domain import (
    Holding,
    LedgerEntry,
    LedgerEntryType,
    Portfolio,
    Side,
    Trade,
    to_money,
)
from portfolio_sim.domain.money import ZERO


class LedgerError(ValueError):
    """An append that would break an invariant (negative balance, time going backwards, ...)."""


def _positive_money(amount: Decimal | int | str) -> Decimal:
    """Validate a paisa-exact, strictly positive amount (floats are rejected)."""
    if isinstance(amount, float):
        raise TypeError("floats are not accepted for money; use from_float() explicitly")
    d = Decimal(amount)
    if not d.is_finite() or d != to_money(d):
        raise ValueError(f"amount must be finite with at most 2 decimals, got {amount!r}")
    if d <= ZERO:
        raise ValueError(f"amount must be > 0, got {amount!r}")
    return d


Balances = tuple[dict[str, Decimal], dict[str, dict[str, int]]]


class Ledger:
    """Append-only record of every cash and position change, per client."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._cash: dict[str, Decimal] = {}
        self._qty: dict[str, dict[str, int]] = {}
        self._trade_ids: set[str] = set()
        self._last_day = 0

    # --- reads ----------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self, client_id: str | None = None) -> tuple[LedgerEntry, ...]:
        """All entries in append order, optionally only those of ``client_id``."""
        if client_id is None:
            return tuple(self._entries)
        return tuple(e for e in self._entries if e.client_id == client_id)

    @property
    def clients(self) -> tuple[str, ...]:
        """Client ids with at least one entry, sorted."""
        return tuple(sorted(self._cash))

    def cash(self, client_id: str) -> Decimal:
        """Current cash of ``client_id`` (0 if unknown)."""
        return self._cash.get(client_id, ZERO)

    def quantity(self, client_id: str, instrument_id: str) -> int:
        """Units of ``instrument_id`` held by ``client_id`` (0 if none)."""
        return self._qty.get(client_id, {}).get(instrument_id, 0)

    def portfolio(self, client_id: str) -> Portfolio:
        """Current portfolio of ``client_id`` (zero positions omitted)."""
        holdings = {
            iid: Holding(instrument_id=iid, quantity=q)
            for iid, q in sorted(self._qty.get(client_id, {}).items())
            if q != 0
        }
        return Portfolio(client_id=client_id, cash=self.cash(client_id), holdings=holdings)

    # --- writes ---------------------------------------------------------------------------

    def deposit(self, client_id: str, day: int, amount: Decimal | int | str,
                reference: str = "") -> LedgerEntry:
        """Append a DEPOSIT of ``amount`` (> 0, paisa-exact)."""
        amt = _positive_money(amount)
        self._check_day(day)
        return self._append(client_id, day, LedgerEntryType.DEPOSIT, amt, reference=reference)

    def withdraw(self, client_id: str, day: int, amount: Decimal | int | str,
                 reference: str = "") -> LedgerEntry:
        """Append a WITHDRAWAL of ``amount``. Raises LedgerError if cash would go below 0."""
        amt = _positive_money(amount)
        self._check_day(day)
        if self.cash(client_id) - amt < ZERO:
            raise LedgerError(
                f"withdrawal of {amt} exceeds cash {self.cash(client_id)} for {client_id}")
        return self._append(client_id, day, LedgerEntryType.WITHDRAWAL, -amt, reference=reference)

    def record_trade(self, trade: Trade) -> tuple[LedgerEntry, LedgerEntry]:
        """Append the BUY/SELL entry (gross) and its COST entry, atomically.

        Raises LedgerError (appending nothing) on a duplicate trade id or if cash or the position
        would go below 0.
        """
        if trade.trade_id in self._trade_ids:
            raise LedgerError(f"trade {trade.trade_id} already recorded")
        day, cid, iid = trade.fill_day, trade.client_id, trade.instrument_id
        self._check_day(day)
        dq = trade.quantity if trade.side is Side.BUY else -trade.quantity
        new_cash = self.cash(cid) + trade.cash_delta - trade.cost
        new_qty = self.quantity(cid, iid) + dq
        if new_cash < ZERO:
            raise LedgerError(f"trade {trade.trade_id} would make cash negative ({new_cash})")
        if new_qty < 0:
            raise LedgerError(f"trade {trade.trade_id} would make {iid} negative ({new_qty})")
        kind = LedgerEntryType.BUY if trade.side is Side.BUY else LedgerEntryType.SELL
        main = self._append(cid, day, kind, trade.cash_delta, iid, dq, trade.trade_id)
        cost = self._append(cid, day, LedgerEntryType.COST, -trade.cost, reference=trade.trade_id)
        self._trade_ids.add(trade.trade_id)
        return main, cost

    # --- integrity ------------------------------------------------------------------------

    def replay_balances(self) -> Balances:
        """Cash and quantities recomputed from the entries alone."""
        cash: dict[str, Decimal] = defaultdict(lambda: ZERO)
        qty: dict[str, dict[str, int]] = defaultdict(dict)
        for e in self._entries:
            cash[e.client_id] += e.cash_delta
            if e.instrument_id is not None and e.quantity_delta is not None:
                pos = qty[e.client_id]
                pos[e.instrument_id] = pos.get(e.instrument_id, 0) + e.quantity_delta
        return dict(cash), {c: dict(p) for c, p in qty.items()}

    def check_integrity(self) -> None:
        """Raise LedgerError unless replayed balances equal running balances and are >= 0."""
        cash, qty = self.replay_balances()
        if cash != self._cash:
            raise LedgerError("replayed cash differs from running balances")
        running = {c: p for c, p in self._qty.items() if p}
        if qty != running:
            raise LedgerError("replayed quantities differ from running balances")
        if any(v < ZERO for v in cash.values()):
            raise LedgerError("negative cash in ledger")
        if any(q < 0 for p in qty.values() for q in p.values()):
            raise LedgerError("negative quantity in ledger")
        seqs = [e.seq for e in self._entries]
        if seqs != list(range(len(seqs))):
            raise LedgerError("ledger sequence numbers are not contiguous")

    # --- internals ------------------------------------------------------------------------

    def _check_day(self, day: int) -> None:
        if day < self._last_day:
            raise LedgerError(f"day {day} is before the last ledger day {self._last_day}")

    def _append(
        self,
        client_id: str,
        day: int,
        kind: LedgerEntryType,
        cash_delta: Decimal,
        instrument_id: str | None = None,
        quantity_delta: int | None = None,
        reference: str = "",
    ) -> LedgerEntry:
        entry = LedgerEntry(
            seq=len(self._entries),
            day=day,
            client_id=client_id,
            type=kind,
            cash_delta=cash_delta,
            instrument_id=instrument_id,
            quantity_delta=quantity_delta,
            reference=reference,
        )
        self._entries.append(entry)
        self._last_day = day
        self._cash[client_id] = self.cash(client_id) + cash_delta
        if instrument_id is not None and quantity_delta is not None:
            pos = self._qty.setdefault(client_id, {})
            pos[instrument_id] = pos.get(instrument_id, 0) + quantity_delta
        else:
            self._qty.setdefault(client_id, {})
        return entry
