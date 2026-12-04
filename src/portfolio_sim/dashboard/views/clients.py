"""Page 3 - Client Explorer: IPS, value over time, allocation vs bands, trades, messages."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from portfolio_sim.reporting.report import ASSET_CLASSES

from .common import Context, load_run, run_caption


def _ips_rows(client: dict) -> list[dict]:
    ips = client["ips"]
    rows = [{"asset class": cls, "min": b["min"], "target": b["target"], "max": b["max"]}
            for cls, b in ips["bands"].items()]
    return rows


def render(ctx: Context) -> None:
    """Draw the page."""
    st.title("Client Explorer")
    run = load_run(ctx)
    if run is None:
        return
    run_caption(run)
    cid = st.selectbox("Client", run.client_ids(), key="client_id")
    states = run.client_states(cid)
    current = states[-1]["client"]
    ips = current["ips"]
    c = st.columns(4)
    c[0].metric("Profile (now)", current["risk_profile"])
    c[1].metric("Max risk score (H2)", current["max_risk_score"])
    c[2].metric("IPS changes", len(states) - 1)
    daily = run.client_daily(cid)
    c[3].metric("Final value (INR)", f"{float(daily['total_value'].iloc[-1]):,.0f}")

    st.subheader("Investment Policy Statement (current)")
    left, right = st.columns([3, 2])
    left.dataframe(_ips_rows(current), hide_index=True)
    right.json({k: v for k, v in ips.items() if k != "bands"}, expanded=False)
    if len(states) > 1:
        with st.expander("IPS history"):
            for s in states:
                st.markdown(f"**day {s['day']}**: profile {s['client']['risk_profile']}, max risk "
                            f"{s['client']['max_risk_score']}")

    st.subheader("Value over time")
    fig = go.Figure(go.Scatter(x=daily.index, y=daily["total_value"].astype(float),
                               name="total value"))
    fig.add_scatter(x=daily.index, y=daily["cash"].astype(float), name="cash")
    fig.update_layout(xaxis_title="trading day", yaxis_title="INR", height=350)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Allocation vs IPS bands")
    bands = run.client_bands(cid)
    cls = st.selectbox("Asset class", ASSET_CLASSES, key="alloc_class")
    band = bands[cls]
    fig = go.Figure()
    fig.add_scatter(x=band.index, y=band["max"], name="band max", line={"dash": "dot"})
    fig.add_scatter(x=band.index, y=band["min"], name="band min", line={"dash": "dot"},
                    fill="tonexty", fillcolor="rgba(120,160,220,0.15)")
    fig.add_scatter(x=band.index, y=band["target"], name="target", line={"dash": "dash"})
    fig.add_scatter(x=daily.index, y=daily[f"w_{cls}"], name="weight")
    fig.update_layout(xaxis_title="trading day", yaxis_title="weight", height=350)
    st.plotly_chart(fig, width="stretch")
    stacked = go.Figure([go.Scatter(x=daily.index, y=daily[f"w_{c}"], name=c, stackgroup="w")
                         for c in ASSET_CLASSES])
    stacked.update_layout(title="All asset classes", height=300, yaxis_title="weight")
    st.plotly_chart(stacked, width="stretch")

    st.subheader("Trades")
    st.dataframe(run.client_trades(cid), hide_index=True)
    st.subheader("Messages and requests, and how each was handled")
    msgs = run.client_messages(cid)
    if msgs.empty:
        st.write("No client events.")
    else:
        st.dataframe(msgs.astype(str), hide_index=True)
