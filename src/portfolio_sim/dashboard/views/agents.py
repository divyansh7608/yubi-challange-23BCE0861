"""Page 5 - Agents: analyst views, LLM reasoning, fallbacks, prompt injections neutralised."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from .common import Context, load_run, run_caption


def render(ctx: Context) -> None:
    """Draw the page."""
    st.title("Agents")
    run = load_run(ctx)
    if run is None:
        return
    run_caption(run)
    h = run.headline()
    c = st.columns(4)
    c[0].metric("Agent decisions", h["agent_decisions"])
    c[1].metric("Fallbacks (backend answer unusable)", h["fallbacks"])
    c[2].metric("Injection messages", h["injection_messages"])
    c[3].metric("IPS changes from messages", h["ips_changes_from_messages"])

    st.subheader("Decision outcomes by agent")
    outcomes = run.decision_outcomes()
    if not outcomes.empty:
        st.plotly_chart(px.bar(outcomes, x="task", y="count", color="outcome",
                               hover_data=["backend"]), width="stretch")
        st.dataframe(outcomes, hide_index=True)

    st.subheader("Market Analyst views")
    views = run.analyst_views
    if not views.empty:
        st.plotly_chart(px.scatter(views, x="day", y="regime", color="confidence",
                                   title="Analyst regime view per day"),
                        width="stretch")
        cols = [c for c in ("day", "regime", "confidence", "rationale", "reasoning", "tilts")
                if c in views.columns]
        st.dataframe(views[cols].astype(str), hide_index=True)

    st.subheader("LLM calls and reasoning")
    calls = run.llm_calls
    if calls.empty:
        st.info("No model calls in this run (rule or adversarial backend). Choose the replay or "
                "live LLM backend on Run Setup.")
    else:
        st.dataframe(calls.astype(str), hide_index=True)
        reasoning = [r for r in run.client_events if r.get("reasoning")]
        if reasoning:
            with st.expander(f"Client Relations reasoning ({len(reasoning)})"):
                st.dataframe([{k: r.get(k) for k in ("day", "client_id", "text", "reasoning")}
                              for r in reasoning], hide_index=True)

    st.subheader("Fallbacks")
    fallbacks = run.fallbacks()
    if fallbacks.empty:
        st.write("None.")
    else:
        st.dataframe(fallbacks, hide_index=True)

    st.subheader("Prompt-injection attempts neutralised")
    st.caption("Free-text messages carry no authority: whatever an agent proposes from one, the "
               "deterministic IPS guard rejects it. The injection label is joined in for "
               "evaluation only; agents never see it.")
    inj = run.injection_attempts()
    if inj.empty:
        st.write("No injection attempts in this run.")
    else:
        changed = (inj["resulting_change"] != "no change").sum()
        st.metric("Injection messages that changed an IPS", int(changed))
        st.dataframe(inj.astype(str), hide_index=True)
