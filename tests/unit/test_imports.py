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
])
def test_module_imports_on_its_own(module: str) -> None:
    subprocess.run([sys.executable, "-c", f"import {module}"], check=True)
