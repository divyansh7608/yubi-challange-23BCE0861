"""Build the static, self-contained ``report.html`` from run directories only.

Nothing is simulated here and no run directory is written to. Comparison runs (baselines,
scenarios) are described by a manifest written by :mod:`portfolio_sim.sim.compare`; a comparison
that is missing or unreadable is reported as unavailable and never stops the report.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from . import charts
from .agent_stats import agent_stats
from .compliance_stats import compliance_stats
from .loader import RunData
from .metrics import (
    PROFILE_ORDER,
    client_metrics,
    initial_profiles,
    profile_index,
    profile_metrics,
    returns_table,
)

TEMPLATE_DIR = Path(__file__).parent / "templates"
ASSET_CLASSES: tuple[str, ...] = ("cash", "govt_bond", "corp_bond", "equity", "gold")
STRATEGY_LABELS = {"buy_and_hold": "Buy-and-hold", "monthly_rebalance": "Monthly rebalance"}
SCENARIO_PREFIX = "scenario_"
RULE_AGENTIC = "rule_agentic"
_PERCENT = ("cagr", "volatility", "max_drawdown", "turnover", "cost_rate")


def fmt(metric: str, value: Any) -> str:
    """Display form of one metric value ('-' if undefined)."""
    if value is None or pd.isna(value):
        return "-"
    if metric in _PERCENT:
        return f"{value:.2%}"
    if metric == "costs":
        return f"{value:,.0f}"
    if metric in ("trades", "forced_trades", "n_clients"):
        return f"{value:,.0f}"
    return f"{value:.2f}"


COLUMNS: tuple[tuple[str, str], ...] = (
    ("cagr", "CAGR"), ("volatility", "Volatility"), ("sharpe", "Sharpe"),
    ("sortino", "Sortino"), ("max_drawdown", "Max drawdown"), ("turnover", "Turnover /yr"),
    ("cost_rate", "Costs /yr"), ("trades", "Trades"), ("forced_trades", "Forced trades"),
)


def _performance_rows(tables: Mapping[str, pd.DataFrame]) -> list[dict[str, Any]]:
    rows = []
    for profile in PROFILE_ORDER:
        for label, table in tables.items():
            if profile in table.index:
                rows.append({"profile": profile, "label": label,
                             "cells": [fmt(k, table.loc[profile, k]) for k, _ in COLUMNS]})
    return rows


def _band_history(run: RunData, client_id: str, days: pd.Index) -> dict[str, pd.DataFrame]:
    """Per asset class: min / target / max on every day (IPS changes take effect on their day)."""
    states = sorted((r for r in run.client_history if r["client_id"] == client_id),
                    key=lambda r: r["day"])
    out = {}
    for cls in ASSET_CLASSES:
        rows = []
        for state in states:
            band = state["client"]["ips"]["bands"][cls]
            rows.append({"day": state["day"],
                         **{k: float(band[k]) for k in ("min", "target", "max")}})
        table = pd.DataFrame(rows).drop_duplicates("day", keep="last").set_index("day")
        out[cls] = table.reindex(days, method="ffill")
    return out


def _allocation_chart(run: RunData) -> tuple[str, list[str]]:
    profiles = initial_profiles(run)
    chosen = [min(profiles[profiles == p].index) for p in PROFILE_ORDER
              if (profiles == p).any()]
    samples = []
    for cid in chosen:
        daily = run.daily[run.daily["client_id"] == cid].set_index("day")
        samples.append((f"{cid} {profiles[cid]}", daily, _band_history(run, cid, daily.index)))
    return charts.allocation_vs_bands(samples, ASSET_CLASSES), chosen


def _load_comparisons(manifest: Mapping[str, Any] | None
                      ) -> tuple[dict[str, tuple[RunData, pd.DataFrame]], dict[str, str]]:
    loaded: dict[str, tuple[RunData, pd.DataFrame]] = {}
    failures = dict(manifest.get("failures", {})) if manifest else {}
    for name, run_dir in (manifest or {}).get("runs", {}).items():
        try:
            run = RunData(Path(run_dir))
            loaded[name] = (run, profile_metrics(client_metrics(run)))
        except Exception as exc:  # noqa: BLE001 - a broken comparison must not break the report
            failures[name] = f"{type(exc).__name__}: {exc}"
    return loaded, failures


def _scenario_rows(main: RunData, main_table: pd.DataFrame,
                   others: Mapping[str, tuple[RunData, pd.DataFrame]]) -> list[dict[str, Any]]:
    """The agentic system with the rule backend, per scenario."""
    entries: list[tuple[str, RunData, pd.DataFrame]] = []
    if RULE_AGENTIC in others:
        entries.append((main.summary["scenario"], *others[RULE_AGENTIC]))
    elif main.summary["backend"] == "rule" and main.settings.get("strategy") == "agentic":
        entries.append((main.summary["scenario"], main, main_table))
    entries += [(run.summary["scenario"], run, table) for name, (run, table) in others.items()
                if name.startswith(SCENARIO_PREFIX)]
    if len(entries) < 2:
        return []
    rows = []
    for scenario, run, table in entries:
        s = run.summary
        for profile in table.index:
            rows.append({
                "scenario": scenario, "profile": profile,
                "cagr": fmt("cagr", table.loc[profile, "cagr"]),
                "volatility": fmt("volatility", table.loc[profile, "volatility"]),
                "max_drawdown": fmt("max_drawdown", table.loc[profile, "max_drawdown"]),
                "active": s["active_breaches"], "passive": s["passive_breaches"],
                "overdue": s["overdue_cures"],
            })
    return rows


def report_context(run_dir: Path, manifest: Mapping[str, Any] | None,
                   unavailable: str | None, runtime_seconds: float | None) -> dict[str, Any]:
    """Everything the template shows."""
    main = RunData(run_dir)
    per_client = client_metrics(main)
    main_table = profile_metrics(per_client)
    others, failures = _load_comparisons(manifest)

    strategy = main.settings.get("strategy", "agentic")
    main_label = ("Agentic" if strategy == "agentic" else STRATEGY_LABELS[strategy])
    main_label += f" ({main.summary['backend']} backend)"
    tables = {main_label: main_table}
    indexes = {main_label: profile_index(main)}
    for name, label in STRATEGY_LABELS.items():
        if name in others:
            tables[label] = others[name][1]
            indexes[label] = profile_index(others[name][0])

    compliance = compliance_stats(main)
    baseline_compliance = [
        {"label": STRATEGY_LABELS[n], **{k: others[n][0].summary[k] for k in (
            "active_breaches", "unsuitable_trades", "passive_breaches", "overdue_cures",
            "forced_orders_approved", "trades")}}
        for n in STRATEGY_LABELS if n in others
    ]
    allocation, sample_clients = _allocation_chart(main)
    if unavailable is None and not manifest:
        unavailable = "no comparison runs were made for this run"
    return {
        "run_id": main.settings["run_id"],
        "settings": main.settings,
        "summary": main.summary,
        "runtime_seconds": runtime_seconds,
        "compliance": compliance,
        "baseline_compliance": baseline_compliance,
        "columns": [title for _, title in COLUMNS],
        "performance": _performance_rows(tables),
        "scenarios": _scenario_rows(main, main_table, others),
        "unavailable": unavailable,
        "failures": failures,
        "agents": agent_stats(main),
        "sample_clients": sample_clients,
        "images": {
            "accounts": charts.account_curves(returns_table(main), initial_profiles(main),
                                              PROFILE_ORDER),
            "strategies": charts.strategy_curves(indexes),
            "allocation": allocation,
            "blocked": charts.bars(compliance["blocked_by_rule"],
                                   "Agent orders rejected, by rule"),
            "forced_blocked": charts.bars(compliance["forced_blocked_by_rule"],
                                          "Forced (monitor) orders rejected, by rule"),
            "cures": charts.cure_histogram(compliance["cure_days"],
                                           compliance["cure_window_days"]),
        },
    }


def build_report(run_dir: Path, out_path: Path, *, manifest: Mapping[str, Any] | None = None,
                 unavailable: str | None = None, runtime_seconds: float | None = None) -> Path:
    """Render the report of ``run_dir`` to ``out_path``."""
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR),
                      autoescape=select_autoescape(["html", "j2"]))
    env.filters["pct"] = lambda v: "-" if v is None else f"{v:.0%}"
    env.filters["ratio"] = lambda v: "-" if v is None else f"{v:.2f}"
    html = env.get_template("report.html.j2").render(
        **report_context(run_dir, manifest, unavailable, runtime_seconds))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    return out_path
