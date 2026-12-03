"""Execution layer: the only component that trades. Accepts only gate-verified ApprovedOrders,
fills them at the t+1 open and books everything in an append-only Decimal ledger.
Deterministic plain code — never an LLM."""

from portfolio_sim.execution.config import execution_config_from_mapping, load_execution_config
from portfolio_sim.execution.engine import (
    ApprovalVerifier,
    ExecutionEngine,
    buy_outlay,
    max_affordable,
)
from portfolio_sim.execution.events import (
    CANCELLATIONS,
    REJECTIONS,
    DayReport,
    EventKind,
    ExecutionEvent,
    SubmitResult,
)
from portfolio_sim.execution.ledger import Ledger, LedgerError

__all__ = [
    "CANCELLATIONS",
    "REJECTIONS",
    "ApprovalVerifier",
    "DayReport",
    "EventKind",
    "ExecutionEngine",
    "ExecutionEvent",
    "Ledger",
    "LedgerError",
    "SubmitResult",
    "buy_outlay",
    "execution_config_from_mapping",
    "load_execution_config",
    "max_affordable",
]
