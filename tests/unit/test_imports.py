"""Modules import on their own: in a fresh interpreter, so an import cycle cannot be hidden by
whatever the test session imported earlier."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", [
    "portfolio_sim.agents",
    "portfolio_sim.backends.heuristics.client_relations",
    "portfolio_sim.reporting.report",
    "portfolio_sim.dashboard.data",
    "portfolio_sim.dashboard.runner",
    "portfolio_sim.sim.injection_probe",
])
def test_module_imports_on_its_own(module: str) -> None:
    subprocess.run([sys.executable, "-c", f"import {module}"], check=True)


def test_cli_does_not_import_streamlit() -> None:
    """The dashboard is optional at runtime: ``make run`` / the CLI never import Streamlit."""
    code = ("import sys, portfolio_sim.cli, portfolio_sim.dashboard, portfolio_sim.dashboard.data;"
            "assert 'streamlit' not in sys.modules and 'plotly' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)