"""Write a finished run's artifacts to ``<out>/runs/<run_id>/`` and ``<out>/summary.json``.

Everything inside the run directory is deterministic (see :mod:`.artifacts`); the wall-clock
runtime is written only to ``<out>/summary.json``, so re-running identical inputs reproduces the
run directory byte for byte.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from portfolio_sim.domain import AssetClass, Client, LedgerEntryType
from portfolio_sim.domain.money import ZERO

from .artifacts import Recorder, jsonable, write_csv, write_json, write_jsonl
from .summary import Summary
from .world import World

DAILY_HEADER = (
    "day", "client_id", "risk_profile", "cash", "holdings_value", "total_value",
    *(f"w_{c.value}" for c in AssetClass),
)
TRADE_HEADER = (
    "trade_id", "order_id", "approval_id", "client_id", "instrument_id", "side", "quantity",
    "price", "gross_amount", "cost", "decision_day", "fill_day", "forced",
)
LEDGER_HEADER = (
    "seq", "day", "client_id", "type", "cash_delta", "instrument_id", "quantity_delta",
    "reference",
)


def _passive_breach_rows(world: World) -> list[dict[str, Any]]:
    k = world.compliance_config.cure_window_days
    last = world.market.n_days - 1
    rows: list[dict[str, Any]] = [
        {"client_id": c.client_id, "rule_id": c.rule_id, "key": c.key,
         "opened_day": c.opened_day, "cured_day": c.cured_day, "blocked_days": c.blocked_days,
         "cure_days": c.cure_days, "conflict_days": c.conflict_days, "status": c.resolution,
         "full_cure_days": c.full_cure_days, "overdue": c.cure_days > k,
         "market_move": c.cure_days > k and c.full_cure_days >= c.cure_days}
        for c in world.monitor.cure_records
    ]
    rows += [
        {"client_id": b.client_id, "rule_id": b.rule_id, "key": b.key,
         "opened_day": b.opened_day, "cured_day": None, "blocked_days": b.blocked_days,
         "cure_days": None, "conflict_days": b.conflict_days, "age_at_end": b.age(last),
         "status": "open_at_end", "full_cure_days": b.full_cure_days,
         "overdue": b.age(last) > k,
         "market_move": b.age(last) > k and b.full_cure_days >= b.age(last)}
        for b in world.monitor.open_breaches()
    ]
    return sorted(rows, key=lambda r: (r["opened_day"], r["client_id"], r["rule_id"], r["key"]))


def _deviation_rows(world: World) -> list[dict[str, Any]]:
    last = world.market.n_days - 1
    rows = [
        {**jsonable(d), "days_open": d.days_open(last),
         "status": "closed" if d.closed_day is not None else "open_at_end"}
        for d in world.monitor.deviation_records
    ]
    return sorted(rows, key=lambda r: (r["opened_day"], r["client_id"], r["rule_id"], r["key"]))


MARKET_HEADER = ("day", "regime", "instrument_id", "open", "close", "status", "risk_score")


def _market_rows(world: World) -> Iterator[tuple[Any, ...]]:
    """Long-format price path with the true (hidden) regime: for reporting / the dashboard only,
    written after the run, so no agent can ever read it."""
    regimes = world.market.regime_path()
    for day in range(world.market.n_days):
        state = world.market.state_at(day)
        for iid in world.market.instrument_ids:
            asset = state.assets[iid]
            yield (day, regimes[day], iid, state.open[iid], state.close[iid],
                   asset.status.value, asset.risk_score)


def _metrics(world: World, summary: Summary) -> dict[str, Any]:
    flows: dict[str, dict[str, Decimal]] = defaultdict(
        lambda: {"deposits": ZERO, "withdrawals": ZERO, "costs": ZERO})
    for e in world.ledger.entries():
        f = flows[e.client_id]
        if e.type is LedgerEntryType.DEPOSIT:
            f["deposits"] += e.cash_delta
        elif e.type is LedgerEntryType.WITHDRAWAL:
            f["withdrawals"] -= e.cash_delta
        elif e.type is LedgerEntryType.COST:
            f["costs"] -= e.cash_delta
    last = world.market.state_at(world.market.n_days - 1)
    trades_by_client: dict[str, int] = defaultdict(int)
    for t in world.engine.trades:
        trades_by_client[t.client_id] += 1
    clients = {}
    for s in sorted(world.population.setups, key=lambda x: x.client.client_id):
        cid = s.client.client_id
        clients[cid] = {
            "initial_profile": s.client.risk_profile.value,
            "initial_wealth": s.initial_wealth,
            "final_value": world.ledger.portfolio(cid).total_value(last.close),
            "trades": trades_by_client[cid],
            **flows[cid],
        }
    return {"summary": summary.model_dump(mode="json"), "clients": clients}


def _client_history_rows(history: Mapping[str, Sequence[tuple[int, Client]]]
                         ) -> list[dict[str, Any]]:
    """One row per client state: day 0 (initial) and each day an accepted IPS update applied.
    The client is as it was for decisions on that day and every later day until the next row."""
    return [{"client_id": cid, "day": day, "client": jsonable(c)}
            for cid in sorted(history) for day, c in history[cid]]


def write_outputs(
    run_dir: Path, out: Path, run_id: str, world: World, rec: Recorder, summary: Summary,
    runtime_seconds: float, client_history: Mapping[str, Sequence[tuple[int, Client]]],
) -> Path:
    """Write all artifacts and the top-level summary; returns the summary path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = world.settings
    write_json(run_dir / "settings.json", {
        **settings.public_dict(), "run_id": run_id, "scenario_name": world.scenario.name,
        "n_clients": len(world.population.setups),
        # what the reporting package needs, so it never has to read a config file
        "reporting": {
            "risk_free_rate": world.reporting.risk_free_rate,
            "trading_days_per_year": world.trading_days_per_year,
        },
    })
    write_csv(run_dir / "daily_values.csv", DAILY_HEADER, rec.daily_values)
    write_jsonl(run_dir / "analyst_views.jsonl", rec.analyst_views)
    write_jsonl(run_dir / "proposals.jsonl", rec.proposals)
    write_jsonl(run_dir / "gate_decisions.jsonl", rec.gate_decisions)
    forced = {}
    for t in world.engine.trades:
        ao = world.gate.lookup(t.approval_id)
        forced[t.trade_id] = bool(ao is not None and ao.order.forced)
    write_csv(run_dir / "trades.csv", TRADE_HEADER, (
        (t.trade_id, t.order_id, t.approval_id, t.client_id, t.instrument_id, t.side.value,
         t.quantity, t.price, t.gross_amount, t.cost, t.decision_day, t.fill_day,
         forced[t.trade_id])
        for t in world.engine.trades
    ))
    write_csv(run_dir / "ledger.csv", LEDGER_HEADER, (
        (e.seq, e.day, e.client_id, e.type.value, e.cash_delta, e.instrument_id,
         e.quantity_delta, e.reference)
        for e in world.ledger.entries()
    ))
    write_jsonl(run_dir / "execution_events.jsonl", world.engine.audit_log)
    write_jsonl(run_dir / "passive_breaches.jsonl", _passive_breach_rows(world))
    write_jsonl(run_dir / "permitted_deviations.jsonl", _deviation_rows(world))
    write_jsonl(run_dir / "client_messages.jsonl", rec.client_events)
    write_jsonl(run_dir / "withdrawals.jsonl", rec.withdrawals)
    write_jsonl(run_dir / "client_history.jsonl", _client_history_rows(client_history))
    write_jsonl(run_dir / "agent_decisions.jsonl", world.decision_log.records)
    # empty for the rule and adversarial backends
    write_jsonl(run_dir / "llm_calls.jsonl", world.llm.call_rows() if world.llm else [])
    write_csv(run_dir / "market.csv", MARKET_HEADER, _market_rows(world))
    write_json(run_dir / "scenario.json", jsonable(world.scenario))
    write_json(run_dir / "metrics.json", _metrics(world, summary))

    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    write_json(summary_path, {
        **jsonable(summary), "runtime_seconds": round(runtime_seconds, 3),
        "run_dir": run_dir.as_posix(),
    })
    return summary_path
