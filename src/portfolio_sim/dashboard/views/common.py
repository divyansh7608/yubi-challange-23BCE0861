"""Shared helpers of the dashboard pages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from portfolio_sim.dashboard.data import RunView


@dataclass(frozen=True)
class Context:
    """What every page gets: the output root and the selected run (None if there is none)."""

    out: Path
    run_dir: Path | None


def run_label(run_dir: Path) -> str:
    """``<run_id> - <scenario>, <backend>, seed <s>, <days>d`` for the run picker."""
    try:
        s = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return run_dir.name
    strategy = s.get("strategy", "agentic")
    extra = "" if strategy == "agentic" else f", {strategy}"
    return (f"{run_dir.name} - {s.get('scenario_name', '?')}, {s.get('backend', '?')}{extra}, "
            f"seed {s.get('seed')}, {s.get('days')}d, {s.get('n_clients')} clients")


@st.cache_resource(max_entries=8, show_spinner=False)
def _load(run_dir: str, stamp: float) -> RunView:
    return RunView(Path(run_dir))


def load_run(ctx: Context) -> RunView | None:
    """The selected run (cached per run directory and its ``metrics.json`` timestamp)."""
    if ctx.run_dir is None:
        st.info("No run selected. Start one on **Run Setup** (or run `make run`).")
        return None
    metrics = ctx.run_dir / "metrics.json"
    stamp = metrics.stat().st_mtime if metrics.is_file() else 0.0
    return _load(ctx.run_dir.as_posix(), stamp)


def run_caption(run: RunView) -> None:
    """One line naming the run every page shows."""
    st.caption(run_label(run.run_dir))
