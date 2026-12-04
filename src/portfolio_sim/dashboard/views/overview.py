"""Page 2 - Overview: breaches (active must be 0), passive breaches and cure times,
performance by profile vs the baselines."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from portfolio_sim.reporting.report import COLUMNS, fmt

from .common import Context, load_run, run_caption


def _metric_table(df: pd.DataFrame) -> pd.DataFrame:
    shown = df[["profile", "strategy", *[k for k, _ in COLUMNS if k in df.columns]]].copy()
    for key, _ in COLUMNS:
        if key in shown.columns:
            shown[key] = [fmt(key, v) for v in shown[key]]
    return shown.rename(columns=dict(COLUMNS)).sort_values(["profile", "strategy"])


def render(ctx: Context) -> None:
    """Draw the page."""
    st.title("Overview")
    run = load_run(ctx)
    if run is None:
        return
    run_caption(run)
    h = run.headline()
    c = st.columns(4)
    c[0].metric("Active breaches", h["active_breaches"])
    c[1].metric("Unsuitable trades", h["unsuitable_trades"])
    c[2].metric("Passive breaches", h["passive_breaches"])
    c[3].metric(f"Overdue cures (> K={h['cure_window_days']} days)", h["overdue_cures"])
    if h["active_breaches"] == 0 and h["unsuitable_trades"] == 0:
        st.success("Zero active breaches and zero unsuitable trades: no executed trade created "
                   "or worsened a violation.")
    else:
        st.error("Active breaches found - see Compliance Center.")
    c = st.columns(4)
    mean = h["mean_cure_days"]
    c[0].metric("Mean cure time (days)", "-" if mean is None else f"{mean:.2f}")
    c[1].metric("Max cure time (days)", "-" if h["max_cure_days"] is None else h["max_cure_days"])
    c[2].metric("Overdue after a market move", h["overdue_market_move"])
    c[3].metric("Permitted deviations (IPS precedence)", h["permitted_deviations"])
    c = st.columns(4)
    c[0].metric("Proposals", h["proposals"])
    c[1].metric("Orders approved / repaired / rejected",
                f"{h['orders_approved']} / {h['orders_repaired']} / {h['orders_rejected']}")
    c[2].metric("Forced (monitor) orders approved", h["forced_orders_approved"])
    c[3].metric("Trades", h["trades"])

    st.subheader("Passive breaches by rule")
    by_rule = run.passive_by_rule()
    if by_rule.empty:
        st.write("No passive breaches.")
    else:
        st.dataframe(by_rule, hide_index=True)
    cures = run.cure_days()
    if cures:
        fig = px.histogram(x=cures, nbins=max(cures) + 1,
                           labels={"x": "cure time (trading days, blocked days excluded)"},
                           title="Cure-time distribution")
        fig.add_vline(x=h["cure_window_days"] + 0.5, line_dash="dash",
                      annotation_text=f"K = {h['cure_window_days']}")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Performance by profile vs baselines")
    perf = run.performance_vs_baselines()
    if not run.comparison_runs():
        st.info("No baseline runs for this run. Tick 'Also run the baselines' on Run Setup "
                "(`make run` makes them for the default run).")
    st.dataframe(_metric_table(perf), hide_index=True)
    st.caption("Baselines run through the same gate, monitor and execution engine; only the "
               "Portfolio Manager decision differs.")
