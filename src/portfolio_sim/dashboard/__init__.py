"""Streamlit dashboard (``make dashboard`` / ``python -m portfolio_sim dashboard``).

The dashboard has no business logic: it collects inputs, calls
:func:`portfolio_sim.orchestrator.run_simulation` with a progress callback, and reads the run's
artifacts from ``reports/runs/<run_id>/``. Streamlit is imported only by :mod:`.app` and the
views, and only when the dashboard is launched, so the CLI and the tests never pay for it.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

APP_PATH = Path(__file__).with_name("app.py")
DEFAULT_PORT = 8501


def streamlit_command(port: int = DEFAULT_PORT, address: str | None = None,
                      extra: Sequence[str] = ()) -> list[str]:
    """The ``streamlit run`` command line for the dashboard."""
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP_PATH),
           "--server.port", str(port), "--server.headless", "true",
           "--browser.gatherUsageStats", "false"]
    if address:
        cmd += ["--server.address", address]
    return cmd + list(extra)


def launch(port: int = DEFAULT_PORT, address: str | None = None) -> int:
    """Start the dashboard server in the foreground; returns its exit code."""
    return subprocess.call(streamlit_command(port, address))
