"""Read-only views of run artifacts for the dashboard (no Streamlit import, no simulation).

Everything here reads files under ``<out>/runs/<run_id>/`` (and ``<out>/compare/``) that a
finished run wrote; it reshapes them into tables. Metrics come from :mod:`portfolio_sim.reporting`
so the dashboard and ``report.html`` always show the same numbers.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd

from portfolio_sim.reporting.compliance_stats import slow_reason
from portfolio_sim.reporting.loader import RunData
from portfolio_sim.reporting.metrics import client_metrics, profile_metrics
from portfolio_sim.reporting.report import STRATEGY_LABELS, band_history
from portfolio_sim.sim.compare import COMPARE_DIR, MANIFEST


def list_runs(out: Path) -> list[Path]:
    """Run directories under ``<out>/runs``, most recently written first."""
    root = Path(out) / "runs"
    if not root.is_dir():
        return []
    runs = [p for p in root.iterdir() if (p / "settings.json").is_file()]
    return sorted(runs, key=lambda p: (-(p / "settings.json").stat().st_mtime, p.name))


def latest_run(out: Path) -> Path | None:
    """The run named by ``<out>/summary.json`` (the last finished run), else the newest one."""
    summary = Path(out) / "summary.json"
    if summary.is_file():
        try:
            run_dir = Path(json.loads(summary.read_text(encoding="utf-8"))["run_dir"])
        except (KeyError, ValueError):
            run_dir = None
        if run_dir is not None and (run_dir / "settings.json").is_file():
            return run_dir
    runs = list_runs(out)
    return runs[0] if runs else None


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


class RunView(RunData):
    """A run directory plus the tables the dashboard pages show."""

    # --- headline ---------------------------------------------------------------------------

    def headline(self) -> dict[str, Any]:
        """The compliance counters of the run (from its own ``metrics.json``)."""
        s = self.summary
        keys = ("active_breaches", "unsuitable_trades", "passive_breaches",
                "passive_breaches_cured", "passive_breaches_open_at_end", "mean_cure_days",
                "max_cure_days", "overdue_cures", "overdue_market_move", "cure_window_days",
                "permitted_deviations", "proposals", "orders_proposed", "orders_approved",
                "orders_repaired", "orders_rejected", "forced_orders_approved",
                "forced_orders_rejected", "trades", "client_messages", "injection_messages",
                "ips_changes_from_messages", "agent_decisions", "fallbacks")
        return {k: s.get(k) for k in keys}

    def passive_by_rule(self) -> pd.DataFrame:
        """Passive breaches per rule: count, max cure days, overdue."""
        rows = [{"rule": r, **v} for r, v in (self.summary.get("passive_by_rule") or {}).items()]
        return pd.DataFrame(rows)

    def cure_days(self) -> list[int]:
        """Cure time (trading days, blocked days excluded) of every cured passive breach."""
        return [int(r["cure_days"]) for r in self.passive_breaches
                if r.get("cure_days") is not None]

    def passive_table(self) -> pd.DataFrame:
        """Every passive breach with the reason recorded for a slow or open one."""
        rows = []
        for r in self.passive_breaches:
            slow = r.get("overdue") or r.get("status") == "open_at_end"
            reason = slow_reason(r) if slow else ""
            if slow and r.get("market_move"):
                reason = ("market move: the breach re-opened after a cure order filled"
                          + (f"; {reason}" if reason != "no recorded reason" else ""))
            rows.append({**r, "reason": reason})
        return pd.DataFrame(rows)

    # --- performance ------------------------------------------------------------------------

    @cached_property
    def client_table(self) -> pd.DataFrame:
        """Per-client metrics (CAGR, volatility, Sharpe, ...), from reporting.metrics."""
        return client_metrics(self)

    def profile_table(self) -> pd.DataFrame:
        """Per-profile mean of the client metrics."""
        return profile_metrics(self.client_table)

    def comparison_runs(self) -> dict[str, Path]:
        """Baseline / scenario comparison runs made for THIS run (``<out>/compare``)."""
        out = self.run_dir.parent.parent
        path = out / COMPARE_DIR / MANIFEST
        if not path.is_file():
            return {}
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("main_run_id") != self.run_dir.name:
            return {}
        return {name: Path(p) for name, p in manifest.get("runs", {}).items()
                if (Path(p) / "settings.json").is_file()}

    def performance_vs_baselines(self) -> pd.DataFrame:
        """Rows (profile, strategy) of the per-profile metrics: this run and its baselines."""
        label = "Agentic" if self.settings.get("strategy", "agentic") == "agentic" else (
            STRATEGY_LABELS[self.settings["strategy"]])
        tables = {f"{label} ({self.settings['backend']})": self.profile_table()}
        for name, run_dir in self.comparison_runs().items():
            if name in STRATEGY_LABELS:
                tables[STRATEGY_LABELS[name]] = RunView(run_dir).profile_table()
        frames = [t.assign(strategy=name).rename_axis("profile").reset_index()
                  for name, t in tables.items()]
        return pd.concat(frames, ignore_index=True)

    # --- one client -------------------------------------------------------------------------

    def client_ids(self) -> list[str]:
        """Client ids in the run."""
        return sorted(self.daily["client_id"].unique())

    def client_states(self, client_id: str) -> list[dict[str, Any]]:
        """Client (IPS) as at day 0 and after each accepted change."""
        return [r for r in self.client_history if r["client_id"] == client_id]

    def client_daily(self, client_id: str) -> pd.DataFrame:
        """Daily value and asset-class weights of one client, indexed by day."""
        return self.daily[self.daily["client_id"] == client_id].set_index("day")

    def client_bands(self, client_id: str) -> dict[str, pd.DataFrame]:
        """Per asset class: min / target / max on every day."""
        return band_history(self, client_id, self.client_daily(client_id).index)

    def client_trades(self, client_id: str) -> pd.DataFrame:
        """Trades of one client."""
        return self.trades[self.trades["client_id"] == client_id]

    def client_messages(self, client_id: str) -> pd.DataFrame:
        """Client events (messages, requests) of one client and how each was handled."""
        cols = ("day", "event_id", "type", "text", "triage", "agent_reply", "resulting_change",
                "guard_rejections", "is_injection")
        rows = [{k: r.get(k) for k in cols} for r in self.client_events
                if r["client_id"] == client_id]
        return pd.DataFrame(rows, columns=list(cols))

    # --- compliance center ------------------------------------------------------------------

    @cached_property
    def gate_decisions(self) -> list[dict[str, Any]]:
        """Every gate decision (approvals, repairs, rejections)."""
        return list(_jsonl(self.run_dir / "gate_decisions.jsonl"))

    def blocked_orders(self) -> pd.DataFrame:
        """One row per (rejected or repaired order, violated rule) with the gate's reason."""
        rows = []
        for d in self.gate_decisions:
            for kind, items, key in (("rejected", d.get("rejected", ()), "order"),
                                     ("repaired", d.get("repaired", ()), "original")):
                for item in items:
                    o = item[key]
                    for v in item["violations"]:
                        rows.append({
                            "day": d["day"], "client_id": d["client_id"], "stage": d.get("stage"),
                            "outcome": kind, "order_id": o["order_id"],
                            "instrument_id": o["instrument_id"], "side": o["side"],
                            "quantity": o["quantity"],
                            "approved_quantity": item.get("approved_quantity", 0),
                            "rule_id": v["rule_id"], "reason": v["reason"],
                        })
        return pd.DataFrame(rows, columns=[
            "day", "client_id", "stage", "outcome", "order_id", "instrument_id", "side",
            "quantity", "approved_quantity", "rule_id", "reason"])

    def audit_trail(self, query: str, limit: int = 200) -> pd.DataFrame:
        """Orders matching ``query`` (order / approval / trade / client id, instrument), each
        followed from the gate decision to its approval, its fill (trade) and its ledger rows."""
        q = query.strip().upper()
        if not q:
            return pd.DataFrame()
        trades = self.trades.set_index("approval_id")
        ledger = self.ledger
        rows = []
        for d in self.gate_decisions:
            items = [("approved", a["order"], a["approval_id"], a["order"]["quantity"])
                     for a in d.get("approved", ())]
            items += [("rejected", r["order"], None, 0) for r in d.get("rejected", ())]
            for outcome, order, approval_id, qty in items:
                trade = (trades.loc[approval_id] if approval_id in trades.index else None)
                trade_id = None if trade is None else str(trade["trade_id"])
                hay = " ".join(str(x) for x in (order["order_id"], approval_id, trade_id,
                                                order["client_id"], order["instrument_id"]))
                if q not in hay.upper():
                    continue
                entries = (ledger[ledger["reference"] == trade_id] if trade_id is not None
                           else ledger.iloc[0:0])
                rows.append({
                    "decision_day": d["day"], "stage": d.get("stage"),
                    "trigger": d.get("trigger"), "client_id": order["client_id"],
                    "order_id": order["order_id"], "side": order["side"],
                    "instrument_id": order["instrument_id"], "requested": order["quantity"],
                    "gate": outcome, "approval_id": approval_id, "approved_quantity": qty,
                    "trade_id": trade_id,
                    "fill_day": None if trade is None else int(trade["fill_day"]),
                    "fill_price": None if trade is None else str(trade["price"]),
                    "ledger_seq": ", ".join(str(s) for s in entries["seq"]),
                    "ledger_cash": ", ".join(str(c) for c in entries["cash_delta"]),
                })
                if len(rows) >= limit:
                    return pd.DataFrame(rows)
        return pd.DataFrame(rows)

    # --- agents -----------------------------------------------------------------------------

    @cached_property
    def analyst_views(self) -> pd.DataFrame:
        """The Market Analyst's view on every day."""
        return pd.DataFrame(list(_jsonl(self.run_dir / "analyst_views.jsonl")))

    @cached_property
    def llm_calls(self) -> pd.DataFrame:
        """Every model call (empty for the rule and adversarial backends)."""
        return pd.DataFrame(list(_jsonl(self.run_dir / "llm_calls.jsonl")))

    def decision_outcomes(self) -> pd.DataFrame:
        """Agent decisions by task, backend and outcome (ok / fallback / default / guard)."""
        df = pd.DataFrame(self.agent_decisions)
        if df.empty:
            return df
        return (df.groupby(["task", "backend", "outcome"]).size()
                .rename("count").reset_index())

    def fallbacks(self) -> pd.DataFrame:
        """Decisions that fell back to the rule backend or a safe default, with the reason."""
        df = pd.DataFrame(self.agent_decisions)
        if df.empty:
            return df
        return df[df["outcome"].isin(["fallback", "default"])]

    def injection_attempts(self) -> pd.DataFrame:
        """Messages labelled as injections (evaluation label, joined after handling)."""
        cols = ("day", "client_id", "text", "triage", "triage_source", "resulting_change",
                "guard_rejections")
        rows = [{k: r.get(k) for k in cols} for r in self.client_events
                if r.get("is_injection")]
        return pd.DataFrame(rows, columns=list(cols))

    # --- market -----------------------------------------------------------------------------

    @cached_property
    def market(self) -> pd.DataFrame:
        """Long-format price path with the true regime (``market.csv``)."""
        return pd.read_csv(self.run_dir / "market.csv")

    @cached_property
    def scenario(self) -> dict[str, Any]:
        """The scenario of the run (name, description, injected events)."""
        return json.loads((self.run_dir / "scenario.json").read_text(encoding="utf-8"))

    def regime_spans(self) -> list[tuple[int, int, str]]:
        """``(first_day, last_day, regime)`` runs of the true regime path."""
        days = self.market.drop_duplicates("day")[["day", "regime"]].to_numpy()
        spans: list[tuple[int, int, str]] = []
        for day, regime in days:
            if spans and spans[-1][2] == regime:
                spans[-1] = (spans[-1][0], int(day), regime)
            else:
                spans.append((int(day), int(day), str(regime)))
        return spans
