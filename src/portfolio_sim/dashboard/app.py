"""Streamlit entry point: ``streamlit run src/portfolio_sim/dashboard/app.py``.

Sidebar: page choice and the run whose artifacts every page shows. The output root is
``reports`` (override with the ``DASHBOARD_OUT`` environment variable).
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from portfolio_sim.dashboard.data import latest_run, list_runs
from portfolio_sim.dashboard.views import PAGES, Context, run_label

OUT_ENV = "DASHBOARD_OUT"


def _out_root() -> Path:
    return Path(st.session_state.get("out_root") or os.environ.get(OUT_ENV) or "reports")


def _choose_run(out: Path) -> Path | None:
    runs = [p.as_posix() for p in list_runs(out)]
    if not runs:
        st.sidebar.info("No runs yet: start one on Run Setup.")
        return None
    if "next_run_dir" in st.session_state:  # set by Run Setup after a finished run
        st.session_state["run_dir"] = st.session_state.pop("next_run_dir")
    current = st.session_state.get("run_dir")
    if current not in runs:
        latest = latest_run(out)
        st.session_state["run_dir"] = latest.as_posix() if latest else runs[0]
    chosen = st.sidebar.selectbox("Run", runs, key="run_dir",
                                  format_func=lambda p: run_label(Path(p)))
    return Path(chosen)


def main() -> None:
    """Render the sidebar and the chosen page."""
    st.set_page_config(page_title="Autonomous portfolio management", layout="wide")
    st.sidebar.title("Portfolio agents")
    page = st.sidebar.radio("Page", list(PAGES), key="page")
    out = _out_root()
    run_dir = _choose_run(out)
    st.sidebar.caption(f"Artifacts root: `{out.as_posix()}`")
    PAGES[page](Context(out=out, run_dir=run_dir))


main()
