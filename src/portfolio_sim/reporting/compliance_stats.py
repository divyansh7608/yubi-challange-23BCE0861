"""Compliance statistics of one run, from its counters and breach artifacts."""

from __future__ import annotations

from typing import Any

from .loader import RunData

_KEYS = (
    "active_breaches", "unsuitable_trades", "passive_breaches", "passive_breaches_cured",
    "passive_breaches_open_at_end", "mean_cure_days", "max_cure_days", "overdue_cures",
    "overdue_market_move",
    "cure_window_days", "proposals", "orders_proposed", "orders_approved", "orders_repaired",
    "orders_rejected", "blocked_by_rule", "capacity_limited_rejected",
    "capacity_limited_repaired", "forced_orders_approved", "forced_orders_rejected",
    "forced_blocked_by_rule", "trades", "permitted_deviations",
    "permitted_deviations_open_at_end",
)


def slow_reason(row: dict[str, Any]) -> str:
    """Why a passive breach was slow or is still open, using only what the monitor recorded."""
    parts = []
    if row.get("conflict_days"):
        parts.append(f"rule conflict on {row['conflict_days']} day(s): curing it would have "
                     "breached another limit")
    if row.get("blocked_days"):
        parts.append(f"instrument not tradable for {row['blocked_days']} day(s) (not counted "
                     "against the window)")
    if row.get("status") == "open_at_end":
        parts.append("still open when the simulation ended")
    return "; ".join(parts) or "no recorded reason"


def compliance_stats(run: RunData) -> dict[str, Any]:
    """Headline counters, cure times, and every overdue / still-open breach with its reason."""
    out: dict[str, Any] = {k: run.summary[k] for k in _KEYS}
    rows = run.passive_breaches
    out["cure_days"] = [r["cure_days"] for r in rows if r.get("cure_days") is not None]
    out["slow_cures"] = [
        {**r, "reason": slow_reason(r)}
        for r in rows if r.get("overdue") or r.get("status") == "open_at_end"
    ]
    out["deviation_reasons"] = sorted({
        f"{d['rule_id']} {d['key']} overridden by {d.get('overridden_by', '?')}"
        for d in run.deviations
    })
    return out
