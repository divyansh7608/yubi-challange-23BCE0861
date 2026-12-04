"""Dashboard pages. Each page is ``render(ctx: Context) -> None`` and only reads artifacts
(through :class:`~portfolio_sim.dashboard.data.RunView`) or calls the runner."""

from __future__ import annotations

from collections.abc import Callable

from . import agents, attack, clients, compliance, market, overview, setup
from .common import Context, run_label

PAGES: dict[str, Callable[[Context], None]] = {
    "Run Setup": setup.render,
    "Overview": overview.render,
    "Client Explorer": clients.render,
    "Compliance Center": compliance.render,
    "Agents": agents.render,
    "Market": market.render,
    "Attack Lab": attack.render,
}

__all__ = ["PAGES", "Context", "run_label"]
