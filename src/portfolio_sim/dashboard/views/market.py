"""Page 6 - Market: prices with (true) regime shading and the scenario's injected events."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from .common import Context, load_run, run_caption

REGIME_COLORS = {"calm": "rgba(0,0,0,0)", "volatile": "rgba(255,170,0,0.15)",
                 "crisis": "rgba(220,40,40,0.18)"}
DEFAULT_SHOWN = 5
"""Instruments plotted before the user picks (the first ids in sorted order)."""


def render(ctx: Context) -> None:
    """Draw the page."""
    st.title("Market")
    run = load_run(ctx)
    if run is None:
        return
    run_caption(run)
    market = run.market
    ids = sorted(market["instrument_id"].unique())
    chosen = st.multiselect("Instruments", ids, default=ids[:DEFAULT_SHOWN], key="mkt_ids")
    rebase = st.checkbox("Rebase to 100 on day 0", value=True, key="mkt_rebase")
    fig = go.Figure()
    for start, end, regime in run.regime_spans():
        if regime != "calm":
            fig.add_vrect(x0=start - 0.5, x1=end + 0.5, fillcolor=REGIME_COLORS[regime],
                          line_width=0, layer="below")
    for iid in chosen:
        rows = market[market["instrument_id"] == iid]
        y = rows["close"].astype(float)
        if rebase:
            y = 100 * y / y.iloc[0]
        fig.add_scatter(x=rows["day"], y=y, name=iid, mode="lines")
    for event in run.scenario.get("events", []):
        fig.add_vline(x=event["day"], line_dash="dash", line_color="black",
                      annotation_text=event["type"], annotation_position="top left")
    fig.update_layout(height=500, xaxis_title="trading day",
                      yaxis_title="close (rebased)" if rebase else "close")
    st.plotly_chart(fig, width="stretch")
    st.caption("Shading: true hidden regime (orange = volatile, red = crisis). Agents never see "
               "it; it is written to market.csv after the run for reporting only.")
    sc = run.scenario
    st.subheader(f"Scenario: {sc.get('name')}")
    if sc.get("description"):
        st.write(sc["description"])
    if sc.get("events"):
        st.dataframe(sc["events"], hide_index=True)
    else:
        st.write("No injected events (baseline).")
    status = market[market["status"] != "active"]
    if not status.empty:
        st.subheader("Instruments not active")
        st.dataframe(status.groupby(["instrument_id", "status"])["day"].agg(["min", "max"])
                     .rename(columns={"min": "first day", "max": "last day"}).reset_index(),
                     hide_index=True)
