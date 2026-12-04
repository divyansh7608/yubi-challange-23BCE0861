"""Page 4 - Compliance Center: blocked orders by rule with reasons, passive breaches (overdue ones
with their recorded reasons), and a searchable audit trail decision -> approval -> trade -> ledger.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from .common import Context, load_run, run_caption


def render(ctx: Context) -> None:
    """Draw the page."""
    st.title("Compliance Center")
    run = load_run(ctx)
    if run is None:
        return
    run_caption(run)
    st.write("The gate checks the projected post-trade portfolio of every batch. A rejected or "
             "repaired (scaled-down) order never reaches the execution engine in its "
             "original form.")

    st.subheader("Blocked orders by rule")
    blocked = run.blocked_orders()
    if blocked.empty:
        st.success("The gate did not need to reject or repair any order in this run.")
    else:
        counts = (blocked.groupby(["rule_id", "stage", "outcome"]).size()
                  .rename("orders").reset_index())
        fig = px.bar(counts, x="rule_id", y="orders", color="outcome", barmode="group",
                     facet_col="stage", title="Rejected / repaired orders by violated rule")
        st.plotly_chart(fig, width="stretch")
        rules = sorted(blocked["rule_id"].unique())
        chosen = st.multiselect("Rules", rules, default=rules, key="blocked_rules")
        st.dataframe(blocked[blocked["rule_id"].isin(chosen)], hide_index=True)

    st.subheader("Passive breaches")
    st.caption("Market drift or a downgrade, not a trade. The monitor forces a corrective batch "
               "(through the gate) and the breach must be cured within K trading days; days on "
               "which the instrument could not be traded are not counted.")
    passive = run.passive_table()
    if passive.empty:
        st.write("No passive breaches.")
    else:
        only_slow = st.checkbox("Only overdue or still open", value=False, key="only_slow")
        shown = passive[passive["overdue"] | (passive["status"] == "open_at_end")] if (
            only_slow) else passive
        st.dataframe(shown, hide_index=True)
    deviations = run.deviations
    if deviations:
        with st.expander(f"Permitted deviations ({len(deviations)}): IPS precedence"):
            st.dataframe(deviations, hide_index=True)

    st.subheader("Audit trail")
    query = st.text_input("Search by order id, approval id, trade id, client id or instrument",
                          key="audit_query", placeholder="e.g. C001 or APR-0000-000001")
    if query.strip():
        trail = run.audit_trail(query)
        if trail.empty:
            st.write("No matching order.")
        else:
            st.caption(f"{len(trail)} matching orders (first 200): gate decision -> approval "
                       "-> trade (t+1 open) -> ledger rows.")
            st.dataframe(trail, hide_index=True)
